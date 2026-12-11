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

只要完整组都在预算内，indexer 直接返回可见逻辑位置，并为后续请求步骤准备组 key。如果整个 chunk 都在这个范围，只计算 K 投影。跨过边界后，只对确有筛选需要的 query 行打分。若第 512、513 名同分，固定优先选逻辑编号较小的组。PyTorch 默认 topk 的并列结果可能随候选轴的长度改变，使同一 query 在不同切块下读到不同的 K/V。当前参考实现用稳定排序确定并列顺序，代价是对候选组完整排序。当前入口验证单请求连续追加，后续接入主 Attention 时还要将逻辑位置映射到实际 KV 页，并在计算前排除空槽。

## 复现

从仓库根目录运行。单元测试构造已知方向的 Q/K，检查跨组选择、尾部可见性、跨 chunk 的组首 RoPE、两个请求交错执行和超容量拒绝。第二条命令需要官方 checkpoint 和包含 Qwen4 的 Transformers，本次使用 5.27.0。

```bash
python -m unittest tests.integration.test_qwen4_indexer -v
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m scripts.compare_qwen4_indexer "$MODEL_DIR" --layer 3
```

使用官方 FP8 revision `96ea0a85` 中第 3 层（从零计数）的三个 BF16 indexer 权重张量，输入为固定种子的 2118 行 BF16 hidden states。整段 prefill，以及按 `[3, 2045, 4, 1, 64, 1]` 追加，两种执行的 2118 行位置集合直接对比一致，并逐行匹配启用相同 tie-break 的 Transformers（对照脚本为其选组函数指定 `deterministic=True`）。在相同权重和输入下，Transformers 默认 topk 对第 2052 个 token 曾因切块而选择不同的并列组。最终形成 529 个完整组，保留 2 个尾部 token。这次测量覆盖 indexer，主 Attention 输出、整模 logits 和 GPU 性能各自单独验收。[对照脚本](../../scripts/compare_qwen4_indexer.py) · [边界测试](../../tests/integration/test_qwen4_indexer.py)
