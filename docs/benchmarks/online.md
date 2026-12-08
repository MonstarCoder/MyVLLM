# HTTP 流式生成的同负载对测

怎么判断长 prefill 是否拖慢随后到达的短请求？同一个客户端向两套服务发送相同的消息、输出上限和到达计划，观测用户实际收到文本的时间。客户端走 `/v1/chat/completions`，使用 greedy 和 SSE，逐请求保存原始结果。[回放客户端](../../benchmarks/bench_online.py) · [固定负载](../../benchmarks/workloads/online.json)

| 场景 | 请求数及到达偏移 | 输入与输出 |
|---|---|---|
| `decode` | 1，0 ms | 短提示要求连续计数，最多生成 128 个 token |
| `mixed` | 4，依次为 0、50、100、150 ms | 一份长表格后接三个短问题，输出上限分别为 8、8、16、8 |

Qwen3.8-27B revision `37561816` 关闭 thinking 后，两个场景的实际模板输入分别为 34 个 token，以及 983、26、17、18 个 token。请求可因 EOS 提前结束。验收时核对两边报告的输入 token 数、输出文本、完成原因和实际输出 token 数；输出长度变化本身就会改变负载。

## 启动和回放

先在同一套设备上分别启动两个服务，每次只保留被测服务。使用同一份本地 checkpoint、模型名、BF16、TP=1、上下文上限、KV 预算与调度 token 预算。MyVLLM 当前 HTTP 入口使用单设备、eager、无 prefix sharing。vLLM 可按下列方式对齐主要参数；两边实际 KV 容量以及软件版本、启动参数仍须记录。客户端只观测 HTTP，无法核实服务进程的设备和配置。

```bash
python -m myvllm.serve "$MODEL_DIR" --model-name Qwen3.8-27B --context-limit 4096 --token-budget 256
# 结束上一个服务后使用同一设备启动 vLLM
vllm serve "$MODEL_DIR" --served-model-name Qwen3.8-27B --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 4096 --max-num-batched-tokens 256 --enforce-eager --no-enable-prefix-caching \
  --default-chat-template-kwargs '{"enable_thinking":false}'
```

每个服务就绪后，在仓库根目录用同一个客户端运行。客户端依赖 aiohttp，可用项目的 `serve` extra 安装。示例中的 `RUN` 分别取 `myvllm` 和 `vllm`；`--metadata` 可读取自备的 JSON 对象，随报告保存硬件、引擎版本或 commit、权重 revision、精度、并行度、KV 预算和完整启动命令。只验证协议时可省略。服务地址可通过 `--base-url` 更换。

```bash
python benchmarks/bench_online.py --base-url http://127.0.0.1:8000 --model Qwen3.8-27B \
  --warmups 1 --repeats 3 --metadata "$RUN-config.json" --output "$RUN-results.json"
```

每个场景先按完整到达轨迹预热，再独立重复回放。两轮之间等待上一轮所有请求结束。轮内定时从共同起点发起，各请求独立等待返回；即使长请求还在 prefill，短请求也按计划发出。报告保留 `scheduled_ms` 和开始调用 HTTP 的 `sent_ms`，可检查客户端是否滞后。工作负载原文及其文件 SHA-256 随结果保存。失败请求保留错误类别和已收到的文本，任何失败都会令脚本写完报告后以非零状态退出。

## 如何读指标

| 字段 | 测量边界 |
|---|---|
| `first_text_ms` | 从客户端发起 POST 到第一个非空 `delta.content`。role、usage 与结束帧均跳过。成功但输出为空的请求没有首文本延迟。 |
| `request_ms` | 从发起 POST 到收到 `[DONE]` 的成功请求延迟，含排队、服务执行和网络传输。 |
| `text_chunk_ms` / `text_chunk_gap_ms` | 原始记录保存每个非空文本片段的相对到达时间；差分给出相邻片段间隔。一次传输或解码可能合并多个 token，UTF-8 也可能跨 token。逐 token ITL 需要引擎侧时间戳。 |
| `output_tokens_per_s` | 全部正式轮次成功请求的 `usage.completion_tokens` 总和，除以各轮从共同起点到最后一个请求结束（含失败）的实际时长之和。 |
| `completion_rate` | 成功请求数除以全部正式请求数。HTTP/SSE 错误、超时、提前断流、缺少结束原因或最终 usage 均计失败。 |

客户端请求 `stream_options.include_usage=true`。服务在 `[DONE]` 前发送一个空 choices 的 usage 帧，包含实际采样 token 数（可含 EOS）。文本再分词可能改变边界，逐片段计数也遗漏隐藏的 EOS，因此两者都不能代替服务端计数。[MyVLLM HTTP 协议](../engine/http-serving.md)

p50/p95 使用 nearest rank（排序后第 ⌈p × n⌉ 个样本），同时报告样本数。三个正式轮次只适合检查流程。分析混合负载时，查看 `first_text_ms_by_id` 和逐请求原始值，避免用长短请求的混合分布推断短请求的尾延迟。判断长 prefill 的因果影响时，可另建对照负载，保持短请求到达偏移、输出预算和服务配置相同，移除长请求。

## 验证记录

两层随机权重的 Qwen 测试模型使用同一 tokenizer，经 MyVLLM HTTP 服务跑完两个固定场景：每个场景预热一次，正式重复两轮。单请求场景完成 2/2，混合场景完成 8/8。这次回放检验实际到达调度和报告生成。

使用 MyVLLM HTTP 服务、上述 27B BF16 权重、单设备 CPU，回放两条小请求，偏移为 0 和 100 ms，每条最多生成两个 token。两条请求均完成，分别输出 `Paris` 和 `7`；服务报告每条采样两个 token，但每条仅产生一个非空文本片段，本轮可计算的片段间隔数为零。该回放验证协议和计数。正式的 GPU 双引擎性能结果仍待测量。

```bash
python -m unittest tests.integration.test_online_benchmark tests.integration.test_serve -v
```

测试覆盖拆包的 SSE 帧、空文本、usage 计数，以及缺少 usage 或 `[DONE]` 的失败流。固定输入、输出上限和到达计划可以重复回放；本阶段尚未测量共享前缀冷热场景。
