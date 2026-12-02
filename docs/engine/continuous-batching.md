# Continuous Batching

请求 A 已经开始 decode，请求 B 在两次 `Engine.step()` 之间到达。下一轮可以同时为 A 算一个 token、为 B 算一段 prompt。调度器按轮决定批次成员，给每个成员独立的起始位置和 token 数。短请求一旦结束，本轮就释放其 KV 块和 GDN 槽。[调度器](../../myvllm/engine/scheduler.py) · [请求生命周期](../../myvllm/engine/core.py)

## 一轮预算怎么分

新请求加入队尾。引擎从队首依次分配 token 预算，每个请求在同轮至多拿一个片段。decode 拿一个 token。prefill 可拿到剩余预算，还要遵守单请求 chunk 上限（如配置）、prompt 末尾和 Prefix Caching 的 checkpoint 边界。执行成功后，完成的请求退出，本轮得到服务且仍在运行的请求移到队尾。预算已经用尽时，尚未服务的请求保留在队首。模型或采样抛错时，队列次序和逻辑进度都能从原处重试。[Chunked Prefill](chunked-prefill.md)

下面回放三个请求。每轮预算为 4，KV block size 为 2，池有 8 块，关闭 Prefix Caching。A、B、C 分别在第 1、2、3 轮开始前到达。三者的 prompt 长度为 3、5、1，最多生成 3、2、1 个 token。

| 轮次 | 实际执行的输入位置（含两端） | 采样并产生输出 | 轮末占用 KV 块 | 轮末活跃 GDN 请求 |
|---|---|---|---:|---:|
| 1 | A prefill 0–2 | A | 2 | 1 |
| 2 | A decode 3，B prefill 0–2 | A | 4 | 2 |
| 3 | A decode 4，B prefill 3–4，C prefill 0 | A、B、C；A 和 C 结束 | 3 | 1 |
| 4 | B decode 5 | B 结束 | 0 | 0 |

例如第 2 轮，B 的 3 个 token 写入缓存。它的 prompt 还有 2 个 token，当前 chunk 不做词表投影或采样。第 3 轮 B 拿到第一条输出，A 和 C 归还资源。表中 GDN 一列只计活跃请求，池仍保留可复用的空闲槽。

## 一个 batch 怎样进入模型

第 3 轮拼出 4 行 token。A 对应切片 `[0:1]`，B 对应 `[1:3]`，C 对应 `[3:4]`。绝对位置向量为 `[4, 3, 4, 0]`。RoPE 使用这个向量；若误用整个 batch 的行号，B 和 C 都会读到错误位置。[打包与采样行选择](../../myvllm/runner.py)

```mermaid
flowchart TD
    T["4 行 token 与绝对位置"] --> P["整批 embedding、归一化和线性投影"]
    P --> S["按请求切片读取各自 KV 或 GDN 状态"]
    S --> M["按原行序合并，执行输出投影及 MLP"]
    M --> L["最后一层选择第 0、2、3 行做 lm_head"]
    L --> R["按请求采样并提交状态"]
```

线性层对输入的每一行使用相同权重，可以把多个请求的行放在一次矩阵乘法里。PagedAttention 与 GDN recurrence 的计算依赖各请求自己的历史，当前按切片分别运行，context 按原顺序合并。不同请求之间没有 padding，也不会互相读写。需要采样的请求只取各自片段的末行，随机采样继续使用各自的 RNG。单请求直接走原有 forward。[模型执行](../../myvllm/models/qwen_text.py)

## 页不够时怎样继续

Paged KV 后端给调度器提供池的总块数和块大小。在第一次 prefill 前，引擎先计算请求最多会输入多少位置：`prompt 长度 + max_new_tokens − 1`。最后选出的 token 会直接返回，因此减 1。再按块大小向上取整，得到请求的块数预算。这个预算只参与准入判断，物理页仍在 forward 前按实际输入分配。首次成功执行时占用预算，EOS、长度上限或取消时归还。

例如，池有 2 块，每块容纳 2 个位置。两个请求各有 2 个 prompt token，各生成 2 个 token。每条请求最终会处理 3 个位置，需要 2 块。如果先让两条请求各占一块完成 prefill，下一轮两条 decode 都缺一块。按最大长度预算，第一条请求能先完成 decode 并释放两块，第二条随后进入。

队首先到的新请求若暂时放不下，后来的新请求也等待，已入场请求继续执行。引擎分别保存等待队列和运行队列，按入队或上次服务的先后顺序合并。等待队首放不下时，本轮就停止读取等待队列，剩余预算仍可用于运行队列。积压请求再多，也只检查第一个放不下的请求。检查发生在 Prefix Caching 查询之前，等待者不会提前绑定共享页。[准入与组批](../../myvllm/engine/scheduler.py) · [容量回归测试](../../tests/integration/test_continuous_batch.py)

这种策略给每条请求按完整长度计费。实际共享的 KV 块或提前遇到 EOS 会让物理占用更低，因此准入可能偏保守。单条请求声明的最大长度超过整个池时，可以独占预算运行，若实际上下文超过物理容量，仍会报告容量不足。GDN 状态与算子临时显存单独计量。

## 实测

```bash
python -m unittest tests.integration.test_continuous_batch -v
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 python benchmarks/bench_continuous_batch.py "$MODEL_DIR"
```

基准使用相同的到达轨迹、批次、权重与 greedy 采样。对照组逐请求调用模型，实验组按轮打包。使用 Qwen3.8-27B BF16、PyTorch 2.15.0+cpu、16 个线程。对照组的实际 forward 行数为 `[3, 1, 3, 1, 2, 1, 1]`，打包后为 `[3, 4, 4, 1]`。两组处理的输入总数都是 12，模型调用从 7 次降到 4 次。两组对 A、B、C 的输出 ID 分别为 `[279, 1528, 314]`、`[11751, 13]`、`[2614]`，资源轨迹均与表中一致。

两条路径各预热一次，随后交替顺序各运行 3 次，统计一次回放中 4 次 Engine.step 的耗时之和。CPU 中位数分别为 13.603 秒和 9.695 秒，计时包含模型、采样与调度，不含权重加载。GPU 端到端吞吐仍待同卡验证。[复现脚本](../../benchmarks/bench_continuous_batch.py) · [权重版本](../models/cpu-model.md#实测记录)
