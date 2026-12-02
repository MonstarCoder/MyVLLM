# CPU 参考实现与数值验证

从 checkpoint 加载到生成第二个 token，CPU 参考实现使用 PyTorch 的普通张量算子执行 Qwen3.8-27B 的文本主干。第一步用整段 prompt 得到下一个 token；第二步只送入这个新 token，继续使用前一步的逐层状态。两步分别检验权重、位置和缓存。该实现为 PagedAttention 和 fused kernels 提供数值基线。

```mermaid
flowchart TD
    A["AutoConfig 读取文本配置"] --> B["在 meta 设备建立参数形状"]
    B --> C["映射 safetensors 文本权重"]
    D["AutoTokenizer 编码文本"] --> E["Engine 分配请求 ID 并组批"]
    E --> F["TorchRunner 按请求取出层状态"]
    C --> G["QwenText 计算本轮隐藏向量"]
    F --> G
    G --> H["默认把新 K/V 写入物理块，保存 GDN 状态"]
    G --> I["需要采样时投影末位置，交给 Sampler"]
    I --> J["Engine 发布 token，结束时释放请求状态"]
```

## 权重如何装入自己的模型

先通过 AutoConfig 取 text_config，其中 layer_types 决定每一层使用 GDN 还是 full attention。加载器先在 meta 设备建立模块，以参数名和形状描述模型，此时没有分配随机的 27B 权重。然后逐个打开 safetensors 分片，将 model.language_model 前缀下的参数映射到文本主干，并单独处理 lm_head.weight。启用 Native MTP 时，加载器额外绑定 checkpoint 内的草稿层参数。[MTP 权重与单步对照](../engine/native-mtp.md)

例如，`model.language_model.layers.0.linear_attn.A_log` 映射到 `layers.0.linear_attn.A_log`。先检查名称、形状及重复键，再以 strict=True、assign=True 绑定张量。这让缺少一层权重直接表现为加载错误，也避免为目标参数额外复制完整模型。[加载器](../../myvllm/models/loader.py) · [模型结构](../../myvllm/models/qwen_text.py)

## 两类层要保存什么

contiguous 对照路径为每条请求保存形状为 `[num_kv_heads, seq_len, head_dim]` 的 K 和 V。对于纯文本，三个 MRoPE 位置轴使用相同位置，可直接对每个头的旋转部分做一维 RoPE。假设旧 KV 有两个位置，本轮再输入两个 token，本轮第一个 query 位于位置 2，能看到键 0、1、2；第二个 query 可以再看到键 3。代码用 query 的绝对位置构造 causal mask。若直接对这个 2×4 矩阵取左上角下三角，会错误地遮住历史上下文。

GDN 保存两部分。conv state 保存最近 `kernel_size - 1` 个原始投影；新块与这段历史拼接后，跨块的第一个 token 也有完整左上下文。recurrent state S 使用 FP32，形状为 `[value 头数, key 维度, value 维度]`。对每个 token，先按学习到的衰减系数缩放 S，用 k 读取预测值，再以 beta 调节的预测误差更新 S，最后用 q 读取输出。拆成多个块时，两类状态都按请求 ID 传给下一步。

用 Python 装配这个后端时，文本生成使用 `TorchRunner(model, tokenizer_vocab_size=len(tokenizer))`，只处理模型 token ID 时可以省略词表大小，使用完整的输出行。

`TorchRunner` 在一轮内合并多条请求执行模型，收集各请求的新状态，再统一更新请求表。GDN 暂存新状态，Paged KV Cache 只写旧前缀之后的槽位。同批较晚的请求报错时，执行后端撤销块预留，较早的请求可以从原位置重试。中间 prefill 块保留状态并跳过输出投影，完整 prompt 的末位置和每次 decode 才投影到词表。得到的 logits 交给 [Sampler](../engine/sampling.md)，默认使用 greedy。Engine 判定 EOS 或达到输出上限时调用 release。[请求执行](../../myvllm/runner.py) · [请求结束](../../myvllm/engine/core.py)

## 复现生成与数值验证

先安装与系统匹配的 PyTorch；需要 CPU wheel 时，可在独立 Python 环境中执行以下命令。模型目录应包含官方 BF16 配置、tokenizer 和 safetensors 分片。命令中的 prompt 走原始文本补全路径。

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[model]'
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
export MODEL_DIR=/path/to/Qwen3.8-27B
python -m myvllm.generate "$MODEL_DIR" 'The capital of France is' --max-new-tokens 2
python scripts/compare_cpu_logits.py "$MODEL_DIR" --steps 3
python -m unittest discover -s tests -v
```

比对脚本先用 Transformers 的官方类运行，在每一步保存末位置的整词表 logits，再释放模型并加载 MyVLLM。两个后端使用相同的输入 token，即使某一步选出的 token 不同，也可以继续定位误差。脚本给出greedy decode 的结果以及逐词表元素的最大和平均绝对差。缩小配置的自动测试还逐位置比较分块结果与 Transformers 的整段重算，覆盖多 token chunk、连续 decode 和请求状态释放。[比对脚本](../../scripts/compare_cpu_logits.py) · [数值测试](../../tests/integration/test_generation.py)

## 实测记录

在官方 BF16 权重、PyTorch 2.15.0+cpu、Transformers 5.22.1、eager attention 和 16 个计算线程下，prompt `The capital of France is` 编码为 `[760, 6511, 314, 9338, 369]`。MyVLLM 通过 Engine 生成两个 token，文本为 ` Paris.`（含前导空格）。随后逐步对照官方模型，得到以下整词表误差。[权重 revision](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0)

| 步骤 | Transformers / MyVLLM 的 argmax | 最大绝对差 | 平均绝对差 |
|---|---|---:|---:|
| prefill，位置 0–4 | 11751 / 11751 | 0.125000 | 0.019474 |
| decode，位置 5 | 13 / 13 | 0.125000 | 0.018039 |
| decode，位置 6 | 198 / 198 | 0.125000 | 0.017827 |

三个位置的 greedy 选择一致，BF16 logits 存在可测的数值差异。本次记录覆盖单条短 prompt。FP32 小配置用严格容差检验公式及分块一致性；真实 BF16 数据用于追踪整个模型的累计误差。上述逐步对照脚本直接调用模型的 contiguous 路径，按请求串行执行，持续拼接 KV，并对 GDN 逐 token 递推。分页配置共用同一模型，使用物理槽位写入 K/V。[分页读写与对照](../cache/block-pool.md#一次-forward-怎样读写物理块)

## 怎样解读两种数值验证

| | FP32 小模型测试 | BF16 checkpoint 对照脚本 |
|---|---|---|
| 对齐输入 | 固定同一组权重和 7 个 token。Transformers 一次前向整段重算，MyVLLM 按 2、3、1、1 个 token 切块并复用状态。 | Transformers 先执行 prefill，再逐步使用自己的 greedy token 做 decode。脚本保存每轮输入和末位置 logits，MyVLLM 重放这组输入。 |
| 比较范围 | 比较全部 7 个位置，每个位置覆盖整个词表。 | 比较每轮最后一个输入位置的整行 logits。输出的 position 是这段输入的起点，prefill 打印 position=0 时，实际比较的是 prompt 的末位置。 |
| 怎样判断 | 每个元素满足 `abs(actual - expected) <= 2e-5 + 2e-4 * abs(expected)` 才通过。某个非最高分 token 超过容差，也会触发断言。 | 报告双方 argmax、整行绝对差的最大值和平均值。这是一次测量，脚本只打印指标；表中的误差值来自指定权重和输入。 |

例如表中的第一轮，两边都选中了 ID 11751，但至少有一个词表位置的分数相差 0.125。max_abs 能捕捉单个分数的偏移，mean_abs 描述整行平均偏移。仅凭这两个数无法确定是哪一层产生误差。回放参考模型的 token 很重要：一旦两边各自采样并把不同的 token 喂回去，下一轮的误差就同时包含输入差异。

排查时先找**第一个出现偏差的位置**。如果用小模型整段对齐，而同一输入切块后在第二块开头超出容差，可以从该位置的 RoPE、causal mask 和跨块传入的 KV/GDN 状态查起。一次固定输入的 logits 对照能复现这些问题；端到端生成的文本则额外依赖 Sampler 和终止条件。[小模型断言](../../tests/integration/test_generation.py) · [真实权重对照脚本](../../scripts/compare_cpu_logits.py) · [分块前向的可运行示例](model-forward.md#复现两次-forward)
