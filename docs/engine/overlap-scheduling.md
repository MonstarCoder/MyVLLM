# Overlap Scheduling

同一请求的两次 decode 有 token 依赖。第 N 轮还没选出 B，第 N+1 轮就无法把 B 送入模型。不过，普通 decode 每次只消费一个输入、产生一个输出，因此 CPU 可以先确定下一轮的请求 ID、逻辑位置和 token 预算。MyVLLM 把这部分调度放到本轮 CUDA forward 提交之后、采样读取结果之前。两次 forward 仍按先后顺序执行。[Engine](../../myvllm/engine/core.py) · [Runner 回调位置](../../myvllm/runner.py)

## 一个 token 未知时怎样排下一批

假设请求 A 已处理到位置 7，本轮在位置 8 输入 X。假定还有输出名额，且本轮没有提前结束，下一次 decode 的位置就是 9。至于位置 9 的输入 token，要等位置 8 的 logits 经过采样才知道。

1. Runner 提交位置 8 的模型计算。此时 Python 可以继续执行，设备可能仍在运行已提交的 kernel。
2. CPU 在临时请求副本上将 A 的 `computed` 推进到 9，更新输出计数和服务顺序。只复制本轮选中的请求，其余请求继续使用原队列中的只读数据。用同一个 `plan_batch` 计算下一批，包含 chunk 切片和 KV 准入预算。需要等待采样的 decode 行用内部占位值标记。
3. Runner 按原流程采样，例如得到 B。Engine 校验按请求 ID 返回的结果，提交本轮进度，并向调用方交付 B。
4. 下一次 `step()` 从 A 的 `last_token` 取出 B，替换属于 A 的占位输入，再正常申请页和执行模型。占位值仅存在于下一批的元数据中。

```mermaid
sequenceDiagram
    participant E as Engine
    participant R as TorchRunner
    participant G as GPU
    E->>R: 执行第 N 批
    R->>G: 提交 forward 与输出投影
    par GPU 执行已提交的 kernel
        G->>G: 计算当前 logits
    and CPU 准备下一批
        R->>E: 回调 _plan_ahead
        E->>E: 计算请求顺序、位置、预算
    end
    R->>G: 采样并读取结果
    R-->>E: 按 request_id 返回 token
    E->>E: 提交或丢弃下一批计划
```

## 计划何时失效

| 事件 | 处理 |
|---|---|
| 请求达到输出上限 | 输出长度可预知。预排时已把请求移除，并在预算里计入它将释放的块。实际资源在本轮成功后释放。 |
| 请求提前遇到 EOS | 已确认的结果照常交付。丢弃预排批次，下轮按新的请求集合和剩余容量重排。 |
| 两次 step 之间接纳或取消请求 | 旧计划失效。取消按 ID 释放资源，新请求沿用 FIFO 准入。 |
| 模型或采样失败 | 当前请求仍在原位置。预排没有申请物理页、写 GDN 或推进 RNG，重试重新调度。 |

计划只在一次同步的 `Engine.step()` 中生成，并在本轮结果校验成功后保存。CPU 预排期间，下一批仍未提交执行。这个边界让取消、EOS 以及失败重试继续使用原有的请求生命周期。[批次一致性与失败测试](../../tests/unit/test_overlap.py) · [模型、RNG 和资源回收测试](../../tests/integration/test_overlap.py)

默认关闭。Python 使用 `Engine(runner, token_budget=16, overlap_scheduling=True)`。当前 CUDA 后端支持普通 greedy、随机采样和 Chunked Prefill。CPU 沿用同步调度。启用 Prefix Caching 时，前缀命中会绑定物理缓存；启用投机解码时，一轮确认长度还取决于验证结果，这两种配置均走原调度路径。[相关调度设计](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/)

## 怎样验证发生了重叠

```bash
python -m unittest tests.unit.test_overlap tests.integration.test_overlap -v
python -m myvllm.generate "$MODEL_DIR" 'The capital of France is' --device cuda --overlap-scheduling --max-new-tokens 8
python benchmarks/bench_overlap.py "$MODEL_DIR" --trace /tmp/myvllm-overlap.json --repeats 3
```

回放从两条请求开始，在两轮之间加入第三条请求，并取消一条已经开始生成的请求。基准逐轮比较开启和关闭时的请求 ID、输出 token 与 finished 标记；预热后交替测量整段回放的墙钟时间。单独采集一次 CUDA trace，统计 CPU 的 `MyVLLM.plan_next_batch` 区间与 GPU kernel 区间并集的交集，单位为微秒。重叠时间为零也是有效的测量结果。调度副本、重排和结果绑定都有成本，实际收益需要结合回放耗时判断。[计时与 trace 脚本](../../benchmarks/bench_overlap.py)

当前可复现的测试覆盖普通模型回放、随机采样、提前 EOS、请求交错加入与取消、容量限制和失败重试。CPU 上的回调测试检查排批与交付语义。CUDA 交集时间和开关前后的延迟仍待实测。

在 Qwen3.8-27B BF16 上，用同一组提示分别执行同步调度和 CPU 回调对照。每轮 token 预算为 16，prefill chunk 为 4，KV 页池为 16 页、每页 4 个位置。13 轮共交付 22 条相同的 TokenEvent，三个请求分别产生 12、2、8 个 token，第二个请求在取消前已输出两个。结束时 16 页全部归还。此回放只验证请求、token 和缓存归属。
