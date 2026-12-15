# Native Multi-Token Prediction

Qwen4 从输出混合前的四路 residual 生成候选，见[Qwen4 草稿层](../models/qwen4-drafts.md#四路输入如何生成草稿)。

Qwen3.8-27B 的文本 checkpoint 自带一层 Multi-Token Prediction（MTP）。生成时，MTP 每步提出一个候选，可以连续提议多步。目标模型（Qwen 主干加输出头）一次验证这些候选，决定本轮交付哪些 token。草稿可以是上下文中从未出现过的 token。[草稿层](../../myvllm/models/mtp.py) · [目标模型验证](speculative-decoding.md)

## 从 hidden state 到下一个 token

假设主干刚读到位置 9 的 token `A`。沿着这一行，可以看到三种不同的量。

| 量 | 单个位置的形状 | 含义 |
|---|---|---|
| `embedding(A)` | `[hidden_size]` | 用 A 的 token ID 查表得到输入向量。同一组权重下，相同 ID 查到相同的向量。 |
| `H[9]` | `[hidden_size]` | Hidden state 是某层在某个位置算出的向量。本文的 `H[9]` 特指主干最后一层经过最终 RMSNorm 的输出。它依赖截至 A 的上下文，前文变化时，即使 A 相同，向量也可能变化。 |
| `lm_head(H[9])` | `[vocab_size]` | 输出头把向量投影成下一位置的 logits，每个词表项对应一个分数。greedy 在有效 token 中取最高分的 ID。 |

因果语言模型用位置 `p+1` 的 token 监督位置 `p` 的输出。因此，读完 A 后，位置 9 的 logits 预测位置 10。假设主模型选了 `B`。此时已有 `H[9]` 和 B 的 ID，主干还没处理 B，所以 `H[10]` 要到下一次主干 forward 才能得到。[主干与输出头](../../myvllm/models/qwen_text.py)

用训练序列 `A B C` 可以理解 MTP 的学习目标。主模型从 A 预测 B；草稿层拿到 `H[9]` 和真实后继 B 的 embedding，学习预测再后一个 token C。推理时，以主模型刚选出的 B 作为后继输入。这样就能在主干算出 `H[10]` 之前提出 C。[MTP 训练目标](https://arxiv.org/html/2412.19437v2#S2.SS2)

## 从 Engine.step 到第一条 MTP 草稿的调用链

沿上例跟踪单条 greedy 请求。最后一块 prompt 以 A 结尾，输出预算允许下一轮提出草稿。

1. `Engine.step()` 调用 `TorchRunner.execute(batch)`。后端进入 `_execute_batch()`，由 `_forward_batch()` 调用 `self.model(...)`，即 `QwenText.forward()`。主干返回 `(hidden, state)`，其中 `hidden[-1]` 就是 A 的最终 hidden state。Runner 把 `hidden` 保存在本轮的 `mtp_rows` 中，并用 `lm_head(hidden[-1])` 算出下一位置的 logits。[Engine](../../myvllm/engine/core.py) · [主干](../../myvllm/models/qwen_text.py) · [Runner](../../myvllm/runner.py)
2. `_execute_batch()` 调用 `Sampler.sample(...)` 得到 B 的 ID，再把采样结果和该请求的 hidden 行传给 `_advance_mtp()`。后者把 B 放在后继 token 序列 `shifted` 的末尾，调用 `self.model.embed_tokens(shifted)` 查表。此时两组张量的最后一行正好配成 `(H[9], embedding(B))`。[Sampler](../../myvllm/sampling/sampler.py) · [移位与查表](../../myvllm/runner.py)
3. `_advance_mtp()` 调用 `NativeMTP.extend()` 算出草稿 hidden，Runner 在本轮成功后按请求存入 `_mtp_states`。Engine 本轮向调用方交付 B。下一次调度该请求做草稿验证时，Runner 取回草稿 hidden 并调用 `NativeMTP.propose()`。它用共享的 `lm_head` 和 `argmax` 得到候选 C，再将候选交给目标模型验证。[草稿层](../../myvllm/models/mtp.py) · [调度与验证](../../myvllm/runner.py)

## 一层怎样提出多个候选

本项目使用的权重含 15 个 `mtp.*` 张量，配置指定一层 Full Attention 并共享 embedding。启用 MTP 时加载器按名称、形状和 dtype 检查这些参数；普通生成和 n-gram 可以单独加载文本主干。[权重索引](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/model.safetensors.index.json) · [加载器](../../myvllm/models/loader.py)

在代码中，B 的 embedding 和 `H[9]` 各保留一行，形状都是 `[1, hidden_size]`。两者分别经过各自的 RMSNorm，再按 **embedding 在前、hidden 在后** 拼接。线性层 `mtp.fc` 把两倍宽度投影回原宽度。接下来执行位置 9 的 gated Full Attention、MLP 和 MTP 最终 RMSNorm，得到草稿 hidden。共享的 lm_head 用它预测位置 11 的 C。这里 token 输入已左移一位，RoPE 位置仍与提供 hidden 的行对齐。[单步公式参考](https://github.com/vllm-project/vllm/blob/7aa7b7898170826ea07a326e255637aa4d7b8f17/vllm/model_executor/models/qwen3_5_mtp.py) · [位置约定](https://github.com/vllm-project/vllm/blob/7aa7b7898170826ea07a326e255637aa4d7b8f17/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py)

| 要预测的位置 | MTP 的位置 | 输入 token | 输入 hidden |
|---|---:|---|---|
| 11，候选 C | 9 | 已选的 B（位置 10） | 主干的 H[9] |
| 12，候选 D | 10 | 草稿 C（位置 11） | 上一步的 MTP hidden |

第二行依赖第一行选出的 C，所以两个候选依次产生。每次只经过一层 MTP 和共享输出头。调度器用实际剩余的 token 预算、输出名额和页池容量限制草稿行数。随机采样请求保留逐请求 RNG，走普通生成。[调度器](../../myvllm/engine/scheduler.py) · [提议与验证](../../myvllm/runner.py)

## 为什么验证两个候选可以交付三个 token

主干已经缓存到 A。现在 B 已经选定，C、D 是草稿。把 `[B, C, D]` 一起送进目标模型，因果约束保证每一行只依赖截至该位置的前缀。一次 forward 得到三行 hidden state，形状为 `[3, hidden_size]`。每行 logits 都预测其输入位置的下一个 token。

| 输入行 | 该行能看到的前缀 | 该行 logits 的用途 |
|---|---|---|
| B | … A B | 验证位置 11 的 C。 |
| C | … A B C | 若 C 命中，验证位置 12 的 D。 |
| D | … A B C D | 若 C、D 都命中，直接选出位置 13 的 E。 |

全命中且输出预算允许时，本轮交付 `[C, D, E]`。E 来自目标模型在 D 行已经算出的 logits，所以无须再跑一次主干来选 E。如果 C 命中、D 被拒绝，而 C 行选的是 Y，本轮只交付 `[C, Y]`。此时 D 行依赖的前缀与已确认序列不同，这一行的结果随 D 一起丢弃。[greedy 验证与回滚](speculative-decoding.md)

## 为什么 MTP 也需要自己的 KV

MTP 层有自己的投影权重，产生自己的 K/V。Paged 模式为该层单独分配缓冲区，与主模型共享请求的物理块编号、块表和申请事务。自动页池容量把草稿层的每 token 字节数也计入预算。生成多步草稿时，暂时写入已预留的尾部位置；旧的已提交位置仍可用于重试。[页池与子区间](../../myvllm/cache/paged_kv.py)

沿用拒绝 D 的例子。交付 C、Y 后，主干保留已处理的输入 B、C，对应位置 10、11。多余的 KV 页归还，GDN 恢复至处理完 C 的边界。MTP 用真实的两对输入重建尾部，位置 10 对应 `(H[10], C)`，位置 11 对应 `(H[11], Y)`。即使猜对 C，继续提议时用的草稿 hidden 也可能偏离真正的主干 hidden，因此必须用目标行校正草稿层的缓存。下一步从 Y 开始验证。[缓存与拒绝续算测试](../../tests/integration/test_mtp.py)

Prompt 的中间块也能取得后一位 token，因为整段 prompt 已知。这些位置只计算后续需要读取的 MTP K/V，跳过 query、MLP 和词表投影。Prefix Caching 有一处额外边界：两条请求的前 `e` 个 token 相同，它们的目标层缓存能共享，而 MTP 位置 `e-1` 的 K/V 还依赖 token `e`。checkpoint 记住这个后继 token，MTP 请求命中时同时检查它。后继不同则尝试较短的 checkpoint。这样可以沿用同一张块表，代价是 MTP 请求有时会少命中一段前缀。[前缀检查](../../myvllm/cache/prefix.py)

同一前缀只保留一种后继。普通请求先发布的 checkpoint 可以被后续请求用带 MTP KV 的版本升级；正在读取旧块的请求继续持有自己的引用。已有 MTP 版本时，其他后继走较短前缀或从头计算。

## 数值验证与回放

```bash
python -m unittest tests.integration.test_mtp -v
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 python scripts/compare_mtp_logits.py "$MODEL_DIR"
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 python benchmarks/bench_speculative.py "$MODEL_DIR" --method mtp
python -m myvllm.generate "$MODEL_DIR" 'The capital of France is' --max-new-tokens 6 --draft-method mtp --draft-tokens 2
```

Python 入口通过 `load_text_model(path, load_mtp=True)` 加载权重，然后创建 `Engine(runner, token_budget=32, draft_method="mtp", draft_tokens=2)`。草稿数为 0 时普通生成仍可使用原来的接口。

单步参考计算把相同权重交给 Transformers 的 Qwen Full Attention decoder，显式拼出移位后的整段输入和因果 mask，然后读取最后一行 logits。该对照验证 MTP 层的计算与位置对齐，共用主干输出和权重。Qwen3.8-27B BF16、Intel Xeon Silver 4216、16 线程上，对 `The capital of France is` 的首个草稿，248077 个有效词表位置的最大绝对误差为 0.0625，平均为 0.003764，两者 argmax 都是 13。FP32 小模型测试额外核对三步草稿、拒绝第二个候选后的状态、混合请求、前缀命中与失败重试。[独立单步对照](../../scripts/compare_mtp_logits.py)

同一目标模型在 BF16 下做多行验证和逐行 decode 时，运算形状可能改变舍入。当候选接近并列时，这会改变输出。对于 `Question: Why is the sky blue? Answer:`，第 5 个输出在逐行路径上 ID 1521 和 4016 的 logits 同为 22.0，argmax 取 1521；整段验证时两者分别为 21.875 和 22.0，取 4016。此输入未通过逐 token 一致性检查。基准保留这个检查，可使用 `--prompt` 复现差异。

固定同一组候选、只加载目标模型再次验证，仍能复现第 5 个输出。两轮候选分别为 `[12515, 369, 6105]` 和 `[6105, 1521, 314]`，目标模型分别返回 `[12515, 7701]` 和 `[6105, 4016]`。这把上述差异定位到了目标模型的验证路径。

同一台机器、同一份 BF16 权重，单请求输入 `red blue red blue red blue red blue red blue`，greedy 生成 10 个 token。首个 token 在 prefill 结束时产生，计时从此处开始，覆盖余下 9 个 token；prefill 期间建立 MTP 缓存的耗时也在计时范围之外。两种模式交替运行，预热一轮，取后三轮中位数。这个输入的两组输出逐 token 相同。[回放脚本](../../benchmarks/bench_speculative.py)

| MyVLLM 模式 | 目标模型 decode 调用 | 接受 / 提议 | decode 耗时中位数 |
|---|---:|---:|---:|
| 普通 greedy | 9 | — | 11.838 s |
| Native MTP，每轮至多 3 个候选 | 3 | 6 / 6 | 6.857 s |

在这段重复文本上，6 个命中的候选省下了 6 次目标模型调用。接受率下降时，草稿层和被拒绝位置仍会消耗计算。当前实现按请求分别生成草稿，CUDA 路径每个请求把候选 ID 读回主机一次，再构造目标模型输入。GPU 多请求吞吐和正式 vLLM 对照仍待实测。
