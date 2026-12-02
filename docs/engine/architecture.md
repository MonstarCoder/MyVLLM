# 架构与模块边界

一次自回归生成同时要解决两个问题。引擎要记住每个请求算到了哪个位置，模型要根据已有上下文计算下一个 token 的分布。Engine 管理请求进度，通过 `ModelRunner.execute(batch)` 把本轮工作交给模型执行后端。后端负责模型前向、采样和逐请求的 KV/GDN 状态。后续 GPU 后端可以沿用这条接口，用同一批输入与 CPU 参考实现核对结果。

## 从 CLI 启动到生成文本

将 `MODEL_DIR` 指向含有 tokenizer、配置和权重分片的 Qwen3.8-27B 目录。当前 CLI 使用 CPU 参考实现。下图中 `ModelRunner` 表示 CLI 传给 Engine 的后端实例，图内展开了该实例如何执行一个请求。[安装与复现](../models/cpu-model.md#复现生成与数值验证)

```bash
python -m myvllm.generate "$MODEL_DIR" 'The capital of France is' --max-new-tokens 2 --token-budget 64
```

```mermaid
sequenceDiagram
    participant C as generate.main
    participant T as Tokenizer
    participant L as load_text_model
    participant E as Engine
    participant S as plan_batch
    participant R as ModelRunner
    participant M as QwenText
    participant P as Sampler
    C->>T: from_pretrained，encode(prompt)
    T-->>C: prompt token IDs
    C->>C: 读取 EOS 设置
    C->>L: 加载 checkpoint
    L->>M: 用 text_config 构造模型并绑定权重
    L-->>C: 可执行的 QwenText
    C->>R: 用已加载的模型和 tokenizer 词表大小初始化后端
    C->>E: Engine(runner)，add_request(tokens)
    E-->>C: request_id
    loop engine.has_requests
        C->>E: step()
        E->>S: 活跃请求与 token 预算
        S-->>E: BatchItem 序列
        E->>R: execute(batch)
        R->>M: forward(tokens, position, states)
        M-->>R: hidden states 与新 KV/GDN 状态
        opt item.sample
            R->>M: lm_head(hidden[-1])
            M-->>R: logits
            R->>P: logits，本请求的 SamplingParams 和 RNG
            P-->>R: token ID
        end
        R-->>E: 本轮采样结果
        E->>E: 更新 computed 和 generated
        opt 命中 EOS 或达到输出上限
            E->>R: release(request_id)
            E->>E: 移除请求
        end
        E-->>C: TokenEvent 列表
    end
    C->>T: decode(输出 token IDs)
    T-->>C: 生成文本
    C->>C: print(text)
```

**启动时加载一次。** CLI 先检查参数、编码 prompt，空输入可以在读取大权重前报错。随后读取 `generation_config.json` 中的 EOS 设置，缺省时使用 tokenizer 的 EOS。`load_text_model()` 用 `AutoConfig` 取文本配置，在 meta device 上建立 `QwenText` 的参数形状，再读取 safetensors 分片、校验参数并绑定权重。CLI 随后用模型初始化执行后端，将后端实例传给 Engine。[CLI 入口](../../myvllm/generate.py) · [权重加载](../../myvllm/models/loader.py) · [模型执行](../../myvllm/runner.py)

**每个请求入队一次，每个 step 只算本轮输入。** 上例的 prompt 有 5 个 token，预算 64 足够在第一轮完成 prefill。模型通过 embedding、decoder layers 和 final norm 得到 hidden states；runner 用最后一个位置预测出 token `11751`（` Paris`）。此时 cache 覆盖输入位置 0–4。第二轮才把 `11751` 放在位置 5，带上之前的状态做 decode，得到 token `13`（句点）。长 prompt 若被切块，中间轮仍会更新 cache，事件列表可以为空。[层内计算与缓存形状](../models/model-forward.md) · [分块示例](engine-step.md)

**结束时释放请求状态。** 第二个 token 触发输出上限，Engine 检查后端是否提供 `release` 钩子，本例通过 `runner.release(request_id)` 释放该请求的 KV/GDN 状态，返回带 `finished=True` 的事件。CLI 收集两轮输出的 `[11751, 13]`，调用 `tokenizer.decode(..., skip_special_tokens=True)`，打印 ` Paris.`。同一个 Engine 实例还可以接收后续请求，继续使用已加载的模型。[请求生命周期](../../myvllm/engine/core.py)

## 模块接口与状态归属

| 入口 | 输入 → 输出 | 状态归属 |
|---|---|---|
| [Engine.add_request](../../myvllm/engine/core.py) | prompt token ID、输出上限 → 请求 ID | 引擎保存 prompt 的不可变副本，分配单调递增的 ID。外部修改原始列表不会更改排队中的输入。 |
| [plan_batch](../../myvllm/engine/scheduler.py) | 活跃请求、每轮 token 预算 → 一组 BatchItem | 调度器只读请求。每个条目给出请求 ID、本轮 token、起始逻辑位置、阶段和采样标记。 |
| [ModelRunner.execute](../../myvllm/engine/core.py) | 整批 BatchItem → 按请求 ID 索引的采样结果 | 后端决定如何执行这一批 token，只为标记了 `sample` 的条目返回结果。普通采样返回一个 token ID。greedy 草稿验证返回本轮确认的有序 token 元组。Engine 按请求 ID 交付结果。 |
| [Engine.step](../../myvllm/engine/core.py) | 后端结果 → 零个或多个 TokenEvent | 引擎核对返回的请求集合，更新进度，在 EOS 或输出长度达到上限时移除请求。 |

这样划分有两个直接作用。第一，同一份批次计划可以用确定性后端检查位置、归属和终止条件，也可以交给模型做数值验证。第二，以请求 ID 关联结果，允许批次中只有部分请求需要采样。如果按返回列表的下标分配结果，未完成 prefill 的请求容易领到其他请求的 token。

## 同步批次怎样提交

一次 step 内先确定批次，后端完成执行后再更新请求。这给“已经算过多少 token”提供了唯一的提交位置。调度器按队列次序选择本轮的 prefill 与 decode。完成的请求退出队列，本轮已服务的活跃请求移到队尾。多请求共用一次模型 forward。[混合批次轨迹](continuous-batching.md)

调用方串行驱动引擎。返回空事件可能表示刚算完一个中间块，判断是否还有工作要读 `engine.has_requests`。后端若返回错误的请求集合，step 抛出异常，主机请求计数不会提前推进。参考实现也在整批计算成功后提交 KV/GDN 和采样状态，以便从原位置重试。

## 接入模型和缓存的位置

BatchItem 携带逻辑位置和请求 ID。执行后端用前者计算位置编码，用后者找到对应请求的逐层状态。full attention 需要历史 token 的 K/V，GDN 需要同一边界的 conv state 和 recurrent state。因此调度器应保留逻辑 token 位置，物理页号和状态槽交给缓存管理器。每次接入真实缓存都需要定义分配、执行成功后提交、失败处理和请求结束时释放的顺序。

Paged KV Cache 管理 K/V 的存储位置，PagedAttention 通过 block table 读取这些 K/V 来计算 attention。例如 block size 为 4、请求的 block table 为 `[7, 2]` 时，逻辑位置 5 位于物理块 2 的 offset 1。该位置的 query 读取块 7 的四个槽和块 2 的前两个槽。默认生成使用 Paged KV Cache。CUDA 后端将块表和有效前缀长度直接传入 FlashAttention。contiguous 路径可通过 `--kv-cache contiguous` 显式启用，逐位置对照相同输入的 logits。[参考实现](../../myvllm/models/qwen_text.py) · [PagedAttention 论文](https://arxiv.org/abs/2309.06180)

GDN State Pool 在每次 forward 中保留已提交槽位，把新状态写入备用槽位。同步调用方可以在两次 step 之间调用 `engine.cancel_request(request_id)`，立即回收该请求的 KV 块和 GDN 槽位。[状态池与提交边界](../cache/gdn-state-pool.md)

以 Prefix Caching 为例，同一个请求若有前 512 个 token 的 KV，却只有位置 384 的有效 GDN 快照，可从前 384 个 token 的共同边界恢复。下一步输入的零基位置是 384。恢复时若把较早的状态配上较晚的输入，形状通常依然合法，但后续 logits 会偏离完整重算。启用缓存后，调度器在首次选中请求时通过执行后端取得有效边界。每次前向只处理剩余输入。[完整调用与实测](../cache/prefix-caching.md)

当前可运行的状态轨迹见[推理循环](engine-step.md)。真实权重的加载、状态形状和 logits 对照实验见 [CPU 参考实现与数值验证](../models/cpu-model.md)。
