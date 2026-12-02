# Chunked Prefill

请求 A 已经在逐 token 输出，请求 B 带着一个长 prompt 加入。即使它们能进入同一个 batch，调用方也要等整轮 forward 完成才能拿到 A 的下一个 token。Chunked Prefill 把 B 的输入分到多轮处理，A 因而有机会在两个 chunk 之间交付输出。代价是 B 可能要多等几轮才能拿到自己的第一个 token。

## 一个 chunk 算多少 token

`Engine(runner, token_budget=33, prefill_chunk_size=8)` 设置两个上限。前者限制整轮所有请求的输入 token 总数。后者限制每条请求在一轮中能执行的 prefill token 数。省略后者时，单条 prompt 可以用完本轮剩余预算。每个请求每轮最多被选一次，剩余预算可供队列中后续请求使用。多个 prefill 仍可能用完整轮预算，因此单请求上限不能保证 decode 每轮都入选。[调度器](../../myvllm/engine/scheduler.py) · [Engine](../../myvllm/engine/core.py)

离线生成入口使用同一对参数。例如下面的命令让单请求每轮最多执行 2 个 prompt token：

```bash
python -m myvllm.generate "$MODEL_DIR" 'The capital of France is' --token-budget 8 --prefill-chunk-size 2 --max-new-tokens 1
```

以 B 的 32 个 prompt token 为例。A 已处理长度为 3 的 prompt，刚返回第一个输出，再生成 4 个 token 后结束。表中区间左闭右开。每轮 A 的 decode 使用一个输入位置。

| B 到达后的轮次 | A 的输入位置 | B 的 prefill 位置 | 调用方收到的 token |
|---|---:|---|---|
| 1 | 3 | `[0:8]` | A 的第 2 个 |
| 2 | 4 | `[8:16]` | A 的第 3 个 |
| 3 | 5 | `[16:24]` | A 的第 4 个 |
| 4 | 6 | `[24:32]` | A 的第 5 个、B 的第 1 个 |

第 2 轮打包后，A 占行 `[0:1]`，B 占行 `[1:9]`。B 的 RoPE 位置从 8 起。Attention 从 B 的块表读回位置 0 到 7 的 KV，GDN 从同一边界的 conv history 和 recurrent state 续算。每个中间块只更新状态。因为 B 的下一个 prompt token 已知，runner 跳过 B 的词表投影和采样。只有最后一块的末行需要产生 B 的首个输出。[打包与采样](../../myvllm/runner.py) · [逐层 forward](../../myvllm/models/qwen_text.py)

开启 Prefix Caching 时，先找已复用的前缀长度，再从该位置按剩余预算、单请求上限、下一个 checkpoint 边界和 prompt 末尾取最早终点。例如 prompt 长 9，命中前 4 个 token，chunk 上限为 3，checkpoint 间隔为 4。实际只执行 `[4:7]`、`[7:8]`、`[8:9]`。第二段只取 1 个位置，以便在位置 8 保存完整的 KV 和 GDN checkpoint。[Prefix Caching](../cache/prefix-caching.md)

## 验证切块的数值结果

```bash
python -m unittest tests.integration.test_chunked_prefill -v
```

测试将同一条 11-token prompt 交给带 Paged KV 的 Engine。全局预算固定为 8，分别把单请求上限设为 1、3、4、8、20 或省略。这样覆盖了单 token 切块、跨页、整页以及末尾短块。对照使用同一组小模型 FP32 权重，由 Transformers 一次处理完整上下文。逐元素核对两行 logits：末个 prompt token 的输出，以及把首个 greedy token 追加到上下文后的输出。前者能发现位置偏移，后者还能发现切块末尾留错缓存。两行均使用 `atol=2e-5, rtol=2e-4`。测试同时检查中间块没有输出事件，也没有调用 lm_head。[集成测试](../../tests/integration/test_chunked_prefill.py)

## 观察 decode 间隔和首 token 等待

```bash
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 python benchmarks/bench_chunked_prefill.py "$MODEL_DIR"
```

基准使用 Qwen3.8-27B BF16、Paged KV、greedy 采样和上表的到达轨迹。两组使用同一组权重和 token，整轮预算均为 33。第一组让 B 一轮处理全部 32 个 token，第二组每轮至多处理 8 个。A 的 inter-token latency（ITL）从上一次收到 A 的输出计到下一次收到输出；B 的 time to first token（TTFT）从提交 B 计到收到其首个输出，不包含模型加载。两条路径各预热一次，再交替顺序各运行三次，对每个输出间隔分别取中位数。脚本同时检查两组的输出 token ID 是否一致。[复现脚本](../../benchmarks/bench_chunked_prefill.py) · [权重版本](../models/cpu-model.md#实测记录)

实测环境为 Intel Xeon Silver 4216，16 个 PyTorch 线程，PyTorch 2.15.0+cpu。单位为秒。

| 单请求 prefill 上限 | A 第 1→2 个 token | A 第 2→3 个 | A 第 3→4 个 | A 第 4→5 个 | B 的 TTFT |
|---|---:|---:|---:|---:|---:|
| 未设置 | 28.610 | 1.389 | 1.300 | 1.340 | 28.610 |
| 8 | 7.982 | 8.614 | 8.021 | 8.033 | 32.515 |

两组都输出 A 的 `[279, 1528, 314, 58370, 369]` 和 B 的 `[760]`。整段 prefill 把等待集中在 A 的第一个间隔，此后三轮只处理 A。切成四块后，每轮都处理 A 和 B，A 更早获得第二个 token，后面三个间隔相应变长，B 的首 token 也更晚。表中数值只描述这条 CPU 回放。GPU 上的切块大小和延迟需要按设备、prompt 长度和并发负载实测。
