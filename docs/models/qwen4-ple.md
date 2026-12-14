# Qwen4 的 n-gram embedding 与跨块状态

Qwen4 在从零计数的第 1 层、进入 GDN 之前，使用 Per-Layer Embedding（PLE）更新四路 residual。单请求入口 `layer(residual, token_ids, state)` 接收本轮 T 个 token 的 ID 和 `[T, 8192]` 的 residual，返回相同形状的更新结果与续算状态。在本层内部，一个 token 的查表行号仅依赖它和前两个 token；这一行注入各 residual 分支的幅度还依赖进入本层的 hidden state。[官方模型配置](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/96ea0a8503cae69ab63ba4710bce595e50d2998e/config.json) · [MyVLLM 实现](../../myvllm/models/qwen4_ple.py)

## 从三个 token 找到 16 行 embedding

假设上一块是 `[A, B]`，下一块从 `C` 开始。以 C 结尾的 bigram 是 `[B, C]`，trigram 是 `[A, B, C]`。checkpoint 存了三个整数乘数、每个 head 的词表大小和起始行号。设乘数依次为 m0、m1、m2，计算 bigram 哈希时先做 `(C × m0) XOR (B × m1)`。trigram 复用这个结果，再与 `A × m2` 做 XOR。当前 token 对应 m0，调换乘数顺序会查到完全不同的行。

每种长度各有 8 个 head。每个 head 将对应哈希对自己的词表大小取余，再加起始行号，得到整表中的全局行号。16 行各有 128 个特征，按 bigram、trigram 的 head 顺序拼成 2048 维向量。序列开头缺少的位置用 EOS ID 填充。遇到 `[A, EOS, C]` 时，C 的 trigram 使用 `[EOS, EOS, C]`。EOS 自身所在位置仍可读取它之前的 token。

官方 FP8 checkpoint 按行把表拆成 128 个编号分片。加载器保留原分片，用累计行数将全局行号换算为分片号和局部行号。只收集命中行，按原 head 顺序放回输出。整表共用一个 BF16 标量 `weight_scale`，读取 E4M3 行后转为 BF16 再乘这个标量。BF16 checkpoint 可以走同一个查表入口，直接返回原始行。FP8 专家矩阵的 128 × 128 分块 scale 在 MoE 文档中单独说明。[官方权重索引](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/96ea0a8503cae69ab63ba4710bce595e50d2998e/model.safetensors.index.json) · [MoE 权重布局](qwen4-moe.md)

## 四路 residual 如何使用同一个查表结果

1. 将 embedding 投影为四路 key 和一份共享 value。各路 key 和 residual 分别做 RMSNorm，再沿 2048 个特征做点积并除以 `√2048`。点积分数保留符号、对绝对值取有下限的平方根，再过 sigmoid，得到每路自己的门。
2. 每路门乘共享 value 得到 `v`。将四路拼回 8192 维，归一化后送入 depthwise causal convolution。卷积宽度是 4，dilation 是 3，所以位置 t 读取 t−9、t−6、t−3 和 t，最后经过 SiLU。
3. 返回 `residual + (v + conv_output)`。跨块时保留最后 2 个 token ID 和最后 9 行归一化后的卷积输入。两种历史分别服务于哈希与卷积。EOS 限制 n-gram 回看；同一请求的卷积按连续位置推进。每次调用返回独立状态，因此从同一个前缀分叉时，两条分支可以复用传入状态。

例如在 `[A, B] | [C]` 处切块，保留 A、B 便能恢复 C 的查表行号。但若丢失卷积历史，在更长的请求里，即使查到了正确的行，层输出仍会出现偏差。[Transformers 参考实现](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)

## 如何复现

在仓库根目录运行。第一条使用小尺寸 BF16、FP8 分片表和手算行号，覆盖 EOS、分片边界、非单位 scale、前缀分叉和缺失 scale。第二条使用本地官方 checkpoint 的分片索引，需要带 Qwen4 的 Transformers，本次版本为 5.27.0。

```bash
python -m unittest tests.integration.test_qwen4_ple -v
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m scripts.compare_qwen4_ple "$MODEL_DIR"
```

在官方 FP8 revision `96ea0a85` 上，选取 15 个 token，包含重复片段和 EOS。本次按范围读取第 2 层投影、归一化、卷积、哈希参数与输入实际命中的表行，对照脚本为 Transformers 独立收集同一组行，省去拼接整个 embedding 表的内存开销。两种实现使用相同的固定种子 BF16 residual。逐位置检查哈希行号、返回的 token 历史、卷积历史和最终 residual，再直接比较两种切块方式的输出。[对照脚本](../../scripts/compare_qwen4_ple.py) · [边界测试](../../tests/integration/test_qwen4_ple.py)

| 调用方式 | 查表次数 | 不同行数 | 与 Transformers 的 residual 最大绝对误差 |
|---|---:|---:|---:|
| 整段 15 行 | 240 | 184 | 0 |
| 分块 `[1, 1, 3, 1, 2, 6, 1]` | 240 | 184 | 0 |

两种切法之间的 residual 最大绝对误差也为 0。此项覆盖纯文本、单请求的 PLE 参考路径；整模 logits 和 GPU 性能另行验收。
