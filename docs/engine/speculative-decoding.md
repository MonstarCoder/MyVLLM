# Greedy Speculative Decoding

Qwen4 使用同一套 greedy 判定，拒绝后还要恢复 PLE 和 QSA。见[主干验证](../models/qwen4-drafts.md#主干验证)。

普通 greedy decode 的瓶颈之一是输入依赖：模型必须先选出 A，才能把 A 作为下一次 forward 的输入。MyVLLM 仍然只加载同一个 Qwen，完整 prompt 的 prefill 和已有历史的 KV 都照常使用。若能提前猜出几个输入，模型就有机会在一次 forward 中确认多个输出。[验证与输出选择](../../myvllm/runner.py)

## 为什么同一个模型能一次验证多个 token

设 H 是已经进入缓存的历史，X 是上轮刚生成、还没送入模型的 token。假设草稿猜接下来是 A、B、C。把 `[X, A, B, C]` 一起送入模型后，四个位置各产生一行 logits。Attention 的 causal mask 限制每行可以读取的位置，GDN 的状态也只沿序列向前递推。于是第一行预测时看不到 A、B、C，后面猜得再离谱也影响不到第一行。

| 行 | 该行做预测时可见的序列 | 该行的 greedy 输出能用来做什么 |
|---|---|---|
| 0 | H、X | 与草稿 A 比较 |
| 1 | H、X、A | 已确认 A 时，与 B 比较 |
| 2 | H、X、A、B | 已确认 A、B 时，与 C 比较 |
| 3 | H、X、A、B、C | 三个草稿全对时，再交付一个 token |

判断依据是**两条路径在这个位置是否拥有同样的前缀**。第 0 行的前缀和普通 decode 相同。若它也选 A，第 1 行就恰好拥有普通 decode 下一步会看到的前缀，所以可以继续比较。若第 1 行选 Y，可以立即交付 Y；第 2 行看到的却是 B，已经无法回答“接在 Y 后面的 token 是什么”。这就是只能接受连续匹配前缀的原因。[Attention 与 GDN 的因果计算](../../myvllm/models/qwen_text.py)

## 草稿从哪里来

请求把当前 token 序列的末尾当作查询条件。如果历史里出现过相同的连续 n 个 token，就能取那次出现之后的已知 token 作草稿。匹配越长，猜测依据的上下文越具体，但能匹配的机会越少。MyVLLM 优先使用范围内最长的匹配；同一长度有多次匹配时取最早的一次，它后面有最多的已知 token。目标模型仍逐位置验证每个候选。

| 参数 | 控制什么 |
|---|---|
| `--prompt-lookup-min`、`--prompt-lookup-max` | 匹配窗口 n 的闭区间。两项都省略时用 2–5，只给一项时固定为该值。设为 2–2 可复现原来的 bigram 选择。 |
| `--draft-tokens` | 命中后最多拿几个后续 token 作草稿。默认为 0，关闭提议。 |

例如历史为 `[1, 2, 9, 8, 1, 2, 7, 8, 1, 2]`，草稿最多取 2 个。末尾的 `[1, 2]` 最早接的是 `[9, 8]`；更长的后缀 `[8, 1, 2]` 曾接过 `[7, 8]`。长度 4 和 5 都找不到历史匹配。因此默认范围提议 `[7, 8]`，固定 n=2 提议 `[9, 8]`，而固定 n=4 就走普通 decode。窗口长度与草稿长度可以独立选择。

```python
from myvllm.engine.ngram import NgramHistory

history = NgramHistory((1, 2, 9, 8, 1, 2, 7, 8, 1, 2), minimum=2, maximum=5)
assert history.propose(limit=2) == (7, 8)
```

引擎接口使用同名参数，例如 `Engine(runner, token_budget=32, draft_tokens=3, prompt_lookup_min=2, prompt_lookup_max=5)`。每个启用提议的请求只为自己的 prompt 和已确认输出维护索引。索引按末尾两个 token 分组；允许 n=1 时改用末尾一个 token 分组。每组只登记已有后继的位置。检索只访问末尾相同的那组，再向前比较并保留最长匹配。例如范围 2–5 时，即使索引用两个 token 定位候选，也会继续检查第 3 至第 5 个 token。历史中每个位置最多登记一次，索引空间随历史长度线性增长。随机采样继续使用逐请求生成器。[n-gram 索引](../../myvllm/engine/ngram.py)

例如 8000 个 token 全在重复同一对词时，宽窗口可能让相邻候选反复比较重叠的历史。实现给直接比较设置与历史长度相等的工作预算。用完预算时，将历史反转，原来的后缀变成前缀，再用 Z 算法计算每个偏移与前缀连续相等的长度。Z 算法复用已经匹配的区间，使一次查询在最坏情况下仍只需与历史长度成正比的工作。这条回退路径临时占用 O(T) 空间，T 为已确认历史长度；短窗口命中通常可以提前返回。

下面的小实验只计草稿查询。在 4000 个相同 token、窗口 2–4000 的输入上，逐候选比较耗时约 817 ms，引入线性回退后约 0.78 ms。此处查询只返回一个 token，因为最长可匹配前缀用了 3999 个 token，它后面只剩一个已知位置。

```python
from timeit import repeat
from myvllm.engine.ngram import NgramHistory

history = NgramHistory((0,) * 4000, minimum=2, maximum=4000)
assert history.propose(limit=3) == (0,)
seconds = min(repeat(lambda: history.propose(3), number=20, repeat=5)) / 20
print(f"{seconds * 1000:.2f} ms/query")
```

调度器先给 X 留一行，再从剩余 token 预算和剩余输出名额中划出草稿长度。还会检查页池最大可寻址位置，避免提前越过原本可以逐步运行的边界。Prefill 继续使用原有切块和采样规则。同一批可以包含普通 prefill、普通 decode 和草稿验证。Runner 对验证请求选择全部输入行做 lm_head，对普通采样只选末行。[预算分配](../../myvllm/engine/scheduler.py)

## 验证后保留什么

假设进入这一轮时 `computed=10`，验证输入为 `[X, A, B, C]`。X 是上轮的输出，现在首次作为输入。下表以普通 greedy 的逐位置 argmax 为准。

| 目标模型预测 | 本轮交付 | 实际保留的输入 | 新 computed |
|---|---|---|---:|
| A、B、C、D | A、B、C、D | X、A、B、C | 14 |
| A、Y，Y 与 B 不同 | A、Y | X、A | 12 |
| Y，Y 与 A 不同 | Y | X | 11 |
| A、EOS | A、EOS | X、A | 12，结束 |

例如第二行，第一个错误出现在预测 B 的位置。模型已经给出了正确的替代 Y。此时后面两行 logits 都依赖错误的 B，必须丢弃。下一轮从位置 12 输入 Y。每轮交付的最后一个 token 都还没作为确认的输入处理，只有下轮才会写入它的状态。整段接受时，最后一行 logits 可以直接多给一个 token。遇到 EOS 只交付到 EOS。Engine 为每个交付 token 返回独立的 TokenEvent。[处理进度和终止](../../myvllm/engine/core.py)

## 两种缓存怎样回到位置 12

- **Paged KV Cache** 已经写入位置 10 至 13 的 K/V。把请求的有效长度缩至 12，归还后面完整多出的块。若边界落在页内，旧字节在有效长度之外，下一轮追加时会覆盖。CUDA 块表按新的有效长度取前缀，后续分配会更新表尾。[物理块回收](../../myvllm/cache/block_pool.py) · [设备块表](../../myvllm/cache/paged_kv.py)
- **GDN** 的 recurrent state 已经混入四个输入，裁切张量不能撤回 B、C。本轮始终保留进入验证前的 GDN 状态，并暂存各 GDN 层已经算好的 key、value、decay、beta 和卷积输入窗口。若拒绝，从旧 memory 仅重做 X、A 的递推，再从窗口取这两步结束时的 conv history。这样可以复用已完成的投影和卷积，也省去为每个草稿位置保存一套完整 memory。全部接受时直接提交验证结束的状态。草稿越长，保留这些临时张量的开销越高。[GDNReplay 与 recurrence](../../myvllm/models/qwen_text.py)

所有确认结果仍处于 runner 的整批事务内。同批其他请求采样失败时，各请求保留上轮的逻辑位置和 GDN 活跃槽。测试在已经拒绝并修剪草稿之后，让同批另一条请求产生无效 logits，然后重试。[缓存边界与失败重试测试](../../tests/integration/test_speculative.py)

## 为什么有时更快，有时更慢

一次验证 3 个候选时，模型实际执行 4 行输入。整批可以让线性层在一次矩阵乘法中把同一组权重用于多行，减少逐 token 发起 forward 的次数。验证仍要为所有候选计算各层和 logits。若三项全对，同样的四个输出从四次串行 forward 缩到一次；若首项就错，只交付一个输出，另三行已经花了计算，还要修复 GDN 状态。[打包与词表投影](../../myvllm/runner.py)

所以要同时看**提议覆盖率**（能提出草稿的 decode 轮数 / 全部 decode 轮数）和**接受率**（接受的草稿 token 数 / 提议的草稿 token 数）。在配置范围内找不到重复 n-gram 时，这一轮仍有索引维护和查询开销，照常执行一个 decode token。即使接受率很高，若很少能提出草稿，整体收益也有限。最终可以用“decode 总耗时 / 交付的 decode token 数”判断同一负载是否受益。

下面记录此前固定 n=2（bigram）的两次单请求对照。两组均使用 Qwen3.8-27B BF16、16 个 CPU 线程，最多提议 3 个 token，固定生成 16 个 token。耗时仅计 prefill 之后的 15 个输出；每种配置每个输入各计一次，两种模式的输出逐 token 相同。

| 输入 | 提议轮数 / 总轮数 | 接受 / 提议 token | forward 次数（普通 → bigram） | 耗时（普通 → bigram） |
|---|---:|---:|---:|---:|
| 回答“晴天的天空为什么是蓝色的？” | 1 / 15 | 0 / 3 | 15 → 15 | 22.08 → 23.55 秒 |
| 原样复述 prompt 中的一句英文 | 3 / 6 | 9 / 9 | 15 → 6 | 21.85 → 13.12 秒 |

问答样例中，14 轮找不到草稿，唯一一次提议又在首个候选处出错，整次生成没有省下 forward。复述样例中，下一段输出可以直接从 prompt 找回，三个验证轮各接受三个候选，一共省下九次 forward。这两个样例说明负载为何重要。估计线上收益还需要代表实际请求分布的回放。

## 复现

```bash
python -m unittest tests.unit.test_speculative tests.integration.test_speculative -v
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 python benchmarks/bench_speculative.py "$MODEL_DIR"
```

数值测试使用同一组小模型权重生成普通 greedy 对照，再构造首个错误、部分匹配、全部匹配和 EOS。测试直接读取有效 K/V、conv history、recurrent memory，并再执行一步 decode，验证拒绝后能继续生成。不同的输入矩阵形状可能产生浮点舍入差异，两个候选 logits 极接近时，逐位置 argmax 的一致性仍需在具体设备、精度和负载上验证。

基准使用 Qwen3.8-27B BF16、Paged KV 和单请求重复文本。默认查询窗口为 2–5。两条路径都生成 10 个 token，首个 token 由 prefill 产生。计时从 prefill 返回开始，包含余下 9 个 token 的提议、调度、目标模型验证和交付。两种模式各预热一次，交替顺序各跑三次，取中位数。脚本逐 token 检查一致性，并统计 decode forward 次数和草稿命中数。[实验脚本](../../benchmarks/bench_speculative.py) · [权重版本](../models/cpu-model.md#实测记录)

Intel Xeon Silver 4216，16 线程，PyTorch 2.15.0+cpu。输入为 `red blue red blue red blue red blue red blue`。两种模式都生成 `[2438, 6105]` 重复五次。

| 每轮草稿上限 | decode forward 次数 | 接受 / 提议 | 9 个 decode 输出耗时中位数 |
|---|---:|---:|---:|
| 0 | 9 | 无提议 | 12.778 秒 |
| 3 | 3 | 6 / 6 | 6.537 秒 |

这个重复文本具有周期性，适合观察草稿连续命中的情况。对于缺少重复片段的文本，索引可能找不到草稿；若频繁猜错，会多算验证行并修复 GDN。GPU 和 vLLM 的性能对照仍待实测。
