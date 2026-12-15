# Qwen Sparse Attention 怎样选择历史位置

Qwen4 每四层中的第四层使用 Qwen Sparse Attention（QSA）。主 Attention 要读取历史 token 的完整 K/V。indexer 用另一组较小的 Q/K 为当前 query 选择逻辑位置，随后主 Attention 可以在这些位置计算自己的注意力权重。一个位置这次落选，下一个 query 仍可选中它。Paged KV Cache 需要继续保存对应的历史。[官方模型配置](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/96ea0a8503cae69ab63ba4710bce595e50d2998e/config.json)

## 从四个 token 得到一个组分数

文本输入的形状是 `[T, 2048]`。indexer 有 4 个 query heads 和 1 个 key head，宽度都是 128。每 4 个连续 token 构成一个组，每组只保存一个 index key。

1. **写历史。** 对 4 个原始 index key 按特征取 FP32 平均，转回投影精度，做 RMSNorm，再用**组首**绝对位置施加部分 RoPE。若一个 chunk 只收到 A、B、C，先保留这三个原始 key。下一轮读到 D 时才生成 ABCD 的组 key，使用 A 的位置。
2. **读历史。** 对当前 token 的各个 index query 做 RMSNorm 和当前位置的 RoPE，与组 key 做点积。每个 head 的分数先取 ReLU，再沿 4 个 heads 求和并除以 `√128`。每个 query 只允许选择截至自身已经完整的组，同一个 prefill 里的后续 token 也遵守这个边界。
3. **返回位置。** 取分数最高的至多 512 个完整组，展开为每组对应的 4 个逻辑位置。已经可见但尚未成组的尾部最多有 3 个 token，额外列入。输出每行对应一个 query，使用从零起算的 int32 逻辑位置，空槽填 `-1`。[实现](../../myvllm/models/qwen4_qsa.py) · [Transformers 对照实现](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)

| 当前 query 已看见的 token 数（含自身） | 完整组数 | 当前 query 的选择 |
|---:|---:|---|
| 2048 | 512 | 全部 2048 个位置 |
| 2051 | 512 | 全部 2048 个组内位置，加尾部 2048、2049、2050 |
| 2052 | 513 | 首次需要筛选，513 组选 512 组，尾部为空 |
| 2053 | 513 | 选 512 组，再加位置 2052 |

## 状态如何跨轮使用

每个请求的每个 QSA 层分别持有一个 `QSAIndexState`。`new_state(max_tokens)` 为完整组和最多 3 个尾部 key 预留空间。`indexer(hidden, state, cos, sin)` 根据已提交长度推导本轮起点。两张文本 RoPE 表以位置零开头，包含截至本轮结尾的绝对位置。每次只追加新完成的组，并保留余下的原始 key。参考实现按 FP32 存放经过 BF16 归一化和旋转的组 key，打分时可直接读取，避免每个 decode 步骤重新转换整个前缀。容量为 N 时，单层组 key 缓冲区占 `floor(N/4) × 128 × 4` 字节。

只要完整组都在预算内，indexer 直接返回可见逻辑位置，并为后续请求步骤准备组 key。单层实验及原生对照在整个 chunk 都处于这个范围时只计算 K 投影。跨过边界后，只对确有筛选需要的 query 行打分。若第 512、513 名同分，固定优先选逻辑编号较小的组。PyTorch 默认 topk 的并列结果可能随候选轴的长度改变，使同一 query 在不同切块下读到不同的 K/V。当前参考实现用稳定排序确定并列顺序，代价是对候选组完整排序。indexer 的入口支持单请求连续追加。主 Attention 使用同一请求的分页视图，把返回的位置映射到实际 KV 槽。

[默认 CPU 整模](qwen4-text.md#默认批量模式)固定 Q/K 投影的输出宽度。输入块若恰好在第 2051 行结束，下一块再出现需要筛选的 query，前一块也会计算完整投影。这样一来，不会因只计算 K 改变 BF16 矩阵形状。多行同时需要打分时，每行只乘当时已完整的组。只在乘法后遮住未来组，无法排除矩阵列数变化带来的舍入差异。主 Attention 一次写入所有新 K/V，然后对每行调用 `pages.span(i, 1)`，按该行可见的长度选用 dense 或 selected 路径。跨越两条路径切换点时，同一个 query 使用的算法与分块方式无关。

## 复现

从仓库根目录运行。单元测试构造已知方向的 Q/K，检查跨组选择、尾部可见性、跨 chunk 的组首 RoPE、两个请求交错执行和超容量拒绝。第二条命令需要官方 checkpoint 和包含 Qwen4 的 Transformers，本次使用 5.27.0。

```bash
python -m unittest tests.integration.test_qwen4_indexer -v
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m scripts.compare_qwen4_indexer "$MODEL_DIR" --layer 3
```

使用官方 FP8 revision `96ea0a85` 中第 3 层（从零计数）的三个 BF16 indexer 权重张量，输入为固定种子的 2118 行 BF16 hidden states。整段 prefill，以及按 `[3, 2045, 4, 1, 64, 1]` 追加，两种执行的 2118 行位置集合直接对比一致，并逐行匹配启用相同 tie-break 的 Transformers（对照脚本为其选组函数指定 `deterministic=True`）。在相同权重和输入下，Transformers 默认 topk 对第 2052 个 token 曾因切块而选择不同的并列组。最终形成 529 个完整组，保留 2 个尾部 token。这次测量覆盖 indexer 自身的位置选择。[对照脚本](../../scripts/compare_qwen4_indexer.py) · [边界测试](../../tests/integration/test_qwen4_indexer.py)

## 主 Attention 如何读取分页 K/V

`load_qwen4_attention` 从同一层加载主 Attention 和 indexer。官方 FP8 checkpoint 第 3 层的这 9 个张量均为 BF16。一次调用传入一条请求本轮的 hidden states、该层 indexer 状态、`PagedKVCache.reserve` 返回的 `CPUPageView` 以及完整文本 RoPE 表。主投影为每个 token 生成 16 个 query head、2 个 KV head，以及每个 query head 的输出门。归一化后的 Q/K 使用 token 的绝对位置旋转。每 8 个 query head 共用一个 KV head。[单层入口](../../myvllm/models/qwen4_qsa.py) · [分页预留与视图](../../myvllm/cache/paged_kv.py)

每个输入 token 的 K/V 只写一次。总长度不超过两倍 indexer 预算时，按逻辑顺序读本请求的 K/V，物理地址连续时直接取视图。筛选前使用因果遮挡，筛选后按 indexer 的有效位置构造可见集。两者能在同一块中共存。例如第 2052 行只排除 4 列，按原顺序保留这些列并将其分数置为负无穷，能维持与 eager 相同的列布局，避免按得分重排 V 改变求和顺序。超过两倍预算时，筛选后的行只收集选中的 K/V，避免全量读取长前缀。

缩放点积保留 BF16，遮挡后用 FP32 做 softmax，再将概率转回 BF16 与 V 相乘。这条路径在 prefill 和单行 decode 时都临时按 query head 展开 K/V，维持 eager 的矩阵形状。这样会额外复制数据，分页池仍然只保存两个 KV head。稠密路径按 head 数和列数限制每块 query 行数，一次 FP32 概率张量最多约 320 MiB。对 16 个 head、2052 行、2052 列，一次约 257 MiB。将 query 固定切成 256 行虽可节省内存，在这组真实输入中却改变了位置 1843 的舍入结果，可能进一步影响 top-8 路由。这个上限仅约束单个张量，不代表进程峰值。

给定某个 query，主 Attention 在选中的 K 上计算缩放点积并做 softmax，用所得概率加权 V，最后计算 `o_proj(context × sigmoid(gate))`。indexer 的分数只决定哪些位置参与。

例如，逻辑位置 0–2 在物理槽 6–8，逻辑位置 3–5 在物理槽 0–2。若 indexer 返回 `[1, 4, -1]`，前两个位置映射到物理槽 7、1。最后一个位置为空槽，取数时复用该行首个有效地址，softmax 前将其分数置为负无穷，得到零权重。其他请求即使占据相邻页也不会进入结果。长前缀路径每次最多为 8 个稀疏 query 收集 K/V，以限制中间张量的大小。GPU 融合 kernel 和整模 logits 仍需单独验收。

单层输出投影成功后才提交 indexer 的长度与尾组。若本层在写入新槽后抛错，离开分页预留会恢复原块表；下次追加将覆盖未提交的写入。测试在两条请求交错占页时注入输出投影错误，随后重试，逐行对照逻辑顺序的 Attention，并检查另一条请求的 K/V。[隔离与重试测试](../../tests/integration/test_qwen4_attention.py)

### 单层输出复现

```bash
python -m unittest tests.integration.test_qwen4_attention -v
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m scripts.compare_qwen4_attention "$MODEL_DIR" --layer 3
```

在上述官方 FP8 revision 和 Transformers 5.27.0 上，固定 2062 行 BF16 hidden states，按**物理页逆序**放置逻辑上连续的 K/V。参考侧运行 Transformers eager Attention，双方采用相同的 indexer 同分规则。分别运行整段和 `[3, 2045, 4, 1, 8, 1]` 切块。逐 query 计算输出差值的 L2 范数除以参考向量的 L2 范数，并以 2% 作为这组单层实验的逐行阈值；同时检查分块与整段的逐行误差。BF16 的分页 Attention 与 eager 使用不同的累加顺序，保留误差记录可用于复测。[可复现实验](../../scripts/compare_qwen4_attention.py)

| 对照 Transformers eager 的输入 | 最大逐元素绝对误差 | 最大逐行相对 L2 误差 |
|---|---:|---:|
| 整段 2062 个 token | 0 | 0% |
| 分块及 decode，合计 2062 个 token | 0 | 0% |
| 最后一次单 token decode | 0 | 0% |
