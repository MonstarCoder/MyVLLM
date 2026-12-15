# Qwen4 CPU 前缀复用与投机解码

相同的提示词第二次到达时，能省掉多少 prefill？主干一次检查三枚候选，第二枚就猜错，下一轮该从哪里继续？这两件事都要求模型能从准确的 token 边界恢复。

## 如何启用

从仓库根目录运行，使用[本地官方 FP8 checkpoint 和依赖](qwen4-text.md#本地运行)。下面的离线例子在 CPU 上得到 ` Paris. The capital`。

```bash
export MODEL_DIR=/root/.cache/myvllm/Qwen4-35B-A3B-FP8/96ea0a8503cae69ab63ba4710bce595e50d2998e
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python -m myvllm.generate "$MODEL_DIR" 'The capital of France is' --draft-method mtp --draft-tokens 2 --max-new-tokens 4
```

[generate](../../myvllm/generate.py)、[chat](../../myvllm/chat.py) 和 [serve](../../myvllm/serve.py) 均接受 `--draft-method ngram` 或 `--draft-method mtp`。用 `--draft-tokens 3` 设置每轮最多三个候选，默认 0 关闭。MTP 开启时加载同一 checkpoint 的 `mtp.*`。Qwen4 暂不支持 DFlash2。[Engine](../../myvllm/engine/core.py) 仅对 greedy、每步预算大于 1 且输出上限大于 2 的请求启用草稿。每轮还受剩余长度、页容量和其他请求占用的预算限制。

[会话参数](../../myvllm/checkpoint.py)中，`--prefix-cache-entries` 指缓存的检查点上限。chat 默认 1，serve 默认 0。开启后同一进程内的请求共享检查点，不按用户划分。Qwen4 的 `--prefix-interval` 默认 16 个 token，须为 16 的正整数倍。单请求离线命令没有后续请求，热缓存实验直接复用一个 Engine。

## 前缀恢复

位置 p 表示已经处理了前 p 个输入，下一行下标为 p。[调度器](../../myvllm/engine/scheduler.py)在检查点边界切开 prefill。[PrefixCache](../../myvllm/cache/prefix.py)按精度和 token 块逐块计算链式哈希，选择最长匹配并留下至少一行生成首个输出。检查点有三个部分。

1. 完整 KV 块由页池按引用计数保留。新请求挂接这些页，后续写入独立块。缓存按最近最少使用顺序淘汰，已挂接的请求仍持有自己的引用。
2. [Qwen4Runner](../../myvllm/qwen4_runner.py)保留各层 GDN 卷积历史与递推矩阵、PLE 的 token 和卷积历史，以及 QSA 已完成组的 key 和未完成尾组。GDN 与 PLE 续算产生新状态。共享的 [QSA 索引](../../myvllm/models/qwen4_qsa.py)把可写容量限制到 p。读者首次追加时复制有效索引，避免两个分支写入同一个组。
3. MTP 还需要自己的 KV、索引和第 p 个零基 token 的值。比如已缓存 `[3, 1, 4, 1]`，最后一行配的是下一个 token `5`。新请求若在相同位置接 `7`，草稿层最后一行就会不同。MTP 必须退到更短的兼容前缀，普通请求可以直接用这四行主干状态。每个前缀哈希只保留一个 MTP 后继。已有后继 `5` 时，后续多次接 `7` 也不会替换它。该条目淘汰前，接 `7` 的请求会持续错过这个边界，影响命中率。

间隔短能增加命中机会，也会增加切块和保留状态的开销。一次只保留一个检查点时，新边界会淘汰旧边界。没有共同前缀的请求仍要执行完整 prefill。

## 主干验证

[n-gram](../../myvllm/engine/ngram.py)从本请求已知 token 中找最长重复后缀，默认匹配 2 至 5 个 token，再取历史后继作候选。模型本身的 [PLE](qwen4-ple.md) 负责查 embedding，两者各自维护历史。

假设上次输出 A，候选是 B、C、D。主干一次读入 `[A, B, C, D]`。若前两行分别预测 B、X，且 X 与 C 不同，[greedy 验证](../../myvllm/runner.py)输出 `[B, X]`。只提交 A、B 对应的两行，X 留给下次输入。全部猜中时可多输出最后一行的预测，遇到 EOS 立即停。

验证期间，[主干](../../myvllm/models/qwen4_text.py)保留各层输入 residual 的引用。拒绝后裁短页表，只用保留的输入行重建 PLE、GDN 和 QSA 索引。已写好的有效 K/V 继续使用，无需重跑主注意力、历史组排序和 MoE。代价是验证期间保留中间张量，猜错时还要重算部分状态。批内任一请求失败，所有请求撤销本轮页预留，仍从原状态重试。

## 四路输入如何生成草稿

原生 Multi-Token Prediction（MTP）使用主干最后一层输出混合前的四路 residual。若只保存 LM head 接收的单路向量，就无法还原四路输入。具体的数据流可对照 [SGLang 的 Qwen4 MTP](https://github.com/sgl-project/sglang/blob/32129ac985f9c6f48f06060928eada7bc97a246e/python/sglang/srt/models/qwen4_exp_mtp.py) 和 [MyVLLM 实现](../../myvllm/models/qwen4_mtp.py)。

1. 对 T 行输入，位置 i 的 residual 配位置 i+1 的 token。prefill 分块末行从调度器取得下一个 prompt token。最后一个 prompt token 配主干的首个输出。
2. 对 `[T, 8192]` 整行做 RMSNorm，再将四路分别投影到 2048 维。共享 embedding 的 `[T, 2048]` 单独做 RMSNorm 和投影，广播相加，得到四路输入。
3. 草稿层使用自己的 QSA、MoE 和输出 mixer，与主干共用 RoPE、embedding 和 LM head。每个位置只写一份草稿 KV，与主干共用物理块编号，数据放在不同缓冲区。无需预测的前面各行只更新 KV 和索引。末行用 mixer 生成单路向量，截去词表填充位置后取 logits 的 argmax。
4. 首枚候选直接读取上次的末行输出，无需复制历史索引。提议 N 枚只需预留 N−1 行临时索引。连续提议时将草稿层混合前的 residual 和刚猜出的 token 反馈给同一层。验证后用主干确认的配对覆盖临时写入。例如上例提交 A、B 两个位置，草稿层重新配对 `(residual_A, B)` 和 `(residual_B, X)`。直接保留草稿 residual 会让下一轮基于错误历史继续推理。

## 数值对照与冷启动、热启动

Intel Xeon Silver 4216，4 线程，PyTorch 2.15.0+cpu，官方 FP8 revision `96ea0a85`，BF16 KV。主干走默认 CPU 路径。应用使用 Transformers 5.22.1，独立草稿层参考使用含 Qwen4 的 5.27.0，参考包已安装在当前环境时可省略 `PYTHONPATH`。

```bash
REF=/root/.cache/myvllm/qwen4-experiment/ref
PYTHONPATH="$REF" python -m scripts.compare_qwen4_mtp "$MODEL_DIR"
python -m scripts.compare_qwen4_drafts "$MODEL_DIR"
python -m scripts.compare_qwen4_drafts "$MODEL_DIR" --prompt '1, 2, 1, 2, 1, 2,'
python -m unittest tests.integration.test_qwen4_text -v
```

[草稿层对照](../../scripts/compare_qwen4_mtp.py)从权重单独计算输入融合，使用 Transformers 的 RMSNorm、eager QSA decoder 和输出 mixer 组成参考。该版本没有直接调用完整 MTP 的接口。固定种子 13，输入五行随机 BF16 residual 和已移位的 ID `[7, 13, 5, 19, 7]`，先分 2、3 行处理，再反馈两步。零基位置 1、4、5、6 的 top-1 分别为 220、37、8、37。各位置 residual 与完整 logits 的最大逐行相对 L2 误差均为 0，通过零容差比较。将草稿 KV 退回第 5 行结束处，直接调用 `propose`，三枚候选 `(37, 8, 37)` 与参考逐步预测相同。这项检查在主干纠错前完成。

[整模对照](../../scripts/compare_qwen4_drafts.py)为每个模式新建一个 Engine，连续提交两次相同请求。块长和检查点间隔均为 4，最多 4 个检查点，每步预算 16，输出上限 7，草稿窗口 3。首个输出来自 prefill。表中轮数只计主干 decode，额外输出指每轮超出首个输出的 token 数之和。冷、热两次的 decode 计数相同。

| 提示词 | 模式 | prefill 行数，冷 → 热 | 主干轮数 | 提议数 | 额外输出 |
| --- | --- | --- | ---: | ---: | ---: |
| `1, 2, 3, 4, 5, 6,` | greedy | 17 → 1 | 6 | 0 | 0 |
| 同上 | n-gram | 17 → 1 | 6 | 5 | 0 |
| 同上 | MTP | 17 → 1 | 2 | 4 | 4 |
| `1, 2, 1, 2, 1, 2,` | greedy | 17 → 1 | 6 | 0 | 0 |
| 同上 | n-gram | 17 → 1 | 2 | 4 | 4 |
| 同上 | MTP | 17 → 1 | 2 | 4 | 4 |

递增序列输出 `[220, 22, 11, 220, 23, 11, 220]`，重复序列输出 `[220, 16, 11, 220, 17, 11, 220]`。每个提示词的三种模式输出一致。递增序列中 n-gram 猜错还要付出额外验证开销，重复序列中则省了四轮主干调用。MTP 也需执行额外的草稿层和输出投影。这里统计执行行数和调用次数，未测端到端耗时或相对 vLLM 的吞吐收益。

[小型 FP8 集成测试](../../tests/integration/test_qwen4_text.py)将索引组长设为 2、选择预算设为 4，使短输入也能触发稀疏选择。测试在 9 行处让两个请求共享前缀后分叉，淘汰检查点再继续写入。还会强制不同长度的拒绝、提前 EOS、MTP 后继不匹配以及同批第二条请求失败。预期有效 KV、GDN、PLE、QSA 和草稿续算状态与逐 token 执行一致，取消或淘汰后页池回收相应块。官方权重的两条短输入没有覆盖 2053 行稀疏筛选，长序列主干验证见[整模对照](qwen4-text.md#实测记录)。
