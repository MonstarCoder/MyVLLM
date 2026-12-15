# HTTP 请求怎样进入同一个推理批次

每个 HTTP 连接有独立的输入和返回通道，模型和 KV pool 由单个 Engine 持有。若每个 handler 独自调用 `Engine.step()`，一个连接可能取走另一个请求的 token，取消还可能打断正在执行的状态更新。服务让 EngineDriver 在 step 边界统一处理入队和取消，由一个工作线程执行同步的模型 step。HTTP 事件循环可以在 forward 期间接受下一条连接。[HTTP 入口](../../myvllm/serve.py) · [EngineDriver](../../myvllm/serving/driver.py)

## 启动与调用

```bash
python -m pip install -e '.[serve]'
python -m myvllm.serve "$MODEL_DIR" --model-name Qwen3.8-27B --context-limit 4096
```

省略 `--model-name` 时，[Qwen4 文本主干](../models/qwen4-text.md)使用 `Qwen4-35B-A3B`，Qwen3.8 使用 `Qwen3.8-27B`。Qwen4 仅支持 CPU，按请求分别执行同一调度批次。排查切块造成的数值差异时，可加 [`--qwen4-tokenwise`](../models/qwen4-text.md#逐行模式) 逐行计算。

默认关闭跨请求前缀共享。启动时加 `--prefix-cache-entries 4` 可让同一进程内的所有请求共享最多 4 个检查点。服务没有按用户隔离缓存，命中可能改变响应时间。可用 `--draft-method ngram --draft-tokens 3` 或 `--draft-method mtp --draft-tokens 3` 启用 greedy 投机解码。采样请求仍逐步执行。[Qwen4 参数与验证](../models/qwen4-drafts.md)

默认监听 `127.0.0.1:8000`，一个服务进程使用一个模型设备。请求的输入 token 数 P 和输出上限 N 必须满足 `P + N - 1 <= 有效位置上限`。上限同时受模型配置、CLI 参数及 Paged KV 实际容量约束。Engine 按其块预算接纳并发请求，默认每步总 token 预算为 256。

```bash
curl -s localhost:8000/v1/models
curl -s localhost:8000/generate -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_new_tokens":2}'
curl -N localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-27B","messages":[{"role":"user","content":"Reply with the capital of France only."}],"max_tokens":2,"stream":true}'
```

`/generate` 直接编码原始文本，非流式响应含 `text`、`token_ids` 和 `finish_reason`。聊天接口接受文本形式的 system、user、assistant 消息，客户端在每次调用中提供历史；服务使用 checkpoint 的 chat template 和与终端相同的关闭 thinking 设置。返回一个 choice；流式使用 SSE 的 `choices[0].delta.content`。两个 POST 接口均接受 `temperature`、`top_k`、`top_p`、`seed` 和 `stream`，默认 greedy。采到 EOS 时返回 `stop`，用尽输出上限时返回 `length`。聊天响应中的 completion token 数包含已采样的 EOS。

## 从连接到 token

1. handler 校验输入，创建一张 ticket，带着编码结果、采样参数、输出上限和专属队列交给 driver。
2. driver 为它领取 Engine 请求 ID。在下一轮调度中，请求可以与其他连接的 prefill 或 decode 组成同一批次。正在执行的 step 结束前不会改变 Engine 的成员。
3. Engine 事件携带 `request_id`。driver 把结果放到该 ID 对应的队列；完成时移除映射。每个 handler 只消费自己的队列。窗口尚未产生首 token 的 prefill 会继续推进。
4. 连接断开时，aiohttp 取消 handler。其 `finally` 移除待接纳的 ticket，或标记活动请求，由 driver 在下一个 step 边界调用 `cancel_request`。当前 forward 可以自然完成。该请求退出后，其 KV 和 GDN 槽位可供别的请求使用。

```mermaid
sequenceDiagram
    participant A as 连接 A
    participant D as EngineDriver
    participant E as Engine
    participant B as 连接 B
    A->>D: 提交 A
    D->>E: 运行 A 的 step
    B->>D: 提交 B
    E-->>D: A 的事件
    D-->>A: A 的 token
    D->>E: 调度 A 与 B
    E-->>D: 带请求 ID 的事件
    D-->>A: A 的 token
    D-->>B: B 的 token
```

## 为什么不能每来一个 token 就单独 decode

一个 UTF-8 字符的字节可能落在不同 token 中。例如「中」的三个字节是 E4、B8、AD。分别解码并拼接可能输出三个替换字符。每个流维护独立的 DecodeStream，等到字节组成可解码文本再发送增量。遇到长度截断时，服务用完整输出 ID 的最终 decode 补齐仍未发出的尾部。一次结束帧给出停止原因，随后发送 `[DONE]`。聊天请求可设置 `stream_options: {"include_usage": true}`，结束帧后会追加带 token 计数的空 choices 帧，随后发送 `[DONE]`。原始文本接口的 SSE 使用 `text` 传增量。每个请求最多积压其输出上限个 token 事件；当前入口没有全局连接数或排队配额。

## 验证

```bash
python -m unittest tests.integration.test_serve -v
```

测试通过实际 loopback HTTP 连接驱动小模型。它核对两条请求能进入同一批且输出与各自独立运行一致，验证 UTF-8 拆分和长度截断，并分别在 prefill 和 decode 中途关闭连接。另一连接继续完成，结束后全部 KV 块回到池中，GDN 活跃槽位清零，新请求能继续执行。[HTTP 集成测试](../../tests/integration/test_serve.py)

Qwen3.8-27B revision `37561816`，BF16、单进程、Paged KV、greedy。上面的原始文本请求生成 IDs `[11751,13]`，输出 ` Paris.`；聊天请求的流式内容拼接和非流式回答均为 `Paris`，停止原因为 `stop`。该回放检查端到端正确性。跨引擎在线吞吐和延迟另按固定负载测量。
