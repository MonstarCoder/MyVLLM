# Qwen4 的 Gated Residual

Qwen4-35B-A3B 的文本主干给每个 token 保留 4 路 residual，每路 2048 维。每次 GDN、QSA 或 MoE 只接收一个 2048 维向量。Gated Residual 负责两次转换：读出时按特征混合 4 路输入，写回时按分支给同一份子层输出加权。最后一层之后的 output mixer 只读出一个向量，供 LM head 使用。[模型配置](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/main/config.json) · [Transformers 实现](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)

## 跟踪一个 token

把 residual 记为 `r`，最后一维按分支依次排列，长度为 `4 × 2048 = 8192`。以下运算彼此独立地作用在每个 token 上；一次可传入多行。

1. **按分支归一化。** 每路单独在 2048 个特征上计算 RMS，在 FP32 中乘上 `1 + hc_norm.weight` 后转回输入精度。若改为对 8192 维一起计算 RMS，某一路数值较大就会压低其他路的幅度。
2. **根据输入决定读哪些特征。** 将归一化结果送入降维投影（8192 到 256），除以 4 后做 SiLU，再升回 8192 并取 sigmoid。每一路的每个特征都有自己的读权重。将各路与读权重逐元素相乘，沿分支取平均，得到子层输入。
3. **向原始分支写回。** 用同一份归一化输入单独投影出 4 个数，除以 4 后计算 `2 × sigmoid`。每个数是一路的写门。假设子层在某一维输出 2，两路对应的门是 0.5 和 1.5，这两路原值就分别加 1 和 3。读出向量和读写门都使用归一化结果，写回时则在原始 residual 上做加法。
4. **合并最终输出。** output mixer 仍执行前两步，只加载归一化和读投影权重。Attention 与 MoE 各自有独立的读写参数。

单模块入口 `load_qwen4_residual` 接受 `attn`、`mlp`（指定层号）或 `output`。它从 checkpoint 索引定位该模块的张量。官方 FP8 checkpoint 的这些权重保留 BF16，因此可以独立于 FP8 GEMM 验证。子层调用方拿到 `mixed, gates = mixer(residual)` 后，用 `mixer.inject(residual, update, gates)` 写回。output mixer 返回的 gates 为 `None`。[实现](../../myvllm/models/qwen4_residual.py) · [官方权重索引](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/main/model.safetensors.index.json)

## 如何复现

从仓库根目录运行。第一条使用小尺寸分片 checkpoint，刻意给各分支设置不同的幅度，并给各 stage 设置不同权重，检查索引读取、逐分支 RMS 和写回。第二条要求本地官方 FP8 checkpoint 及带 Qwen4 的 Transformers（本次对照版本 5.27.0）。

```bash
python -m unittest tests.integration.test_qwen4_residual -v
python -m scripts.compare_qwen4_residual "$MODEL_DIR" --layer 0
```

在官方 FP8 revision `96ea0a85` 中读取第 0 层的 attn、mlp residual 以及最终 mixer，共 11 个 BF16 张量。测试使用固定种子、3 行 BF16 输入，顺序执行两次读写和一次最终读出。两个实现接收相同的模拟子层输出，以便单独比较 residual 运算。CPU 上的最大绝对误差如下。[对照脚本](../../scripts/compare_qwen4_residual.py) · [单元验证](../../tests/integration/test_qwen4_residual.py)

| 模块 | 混合向量 | 写门 | 写回结果 |
|---|---:|---:|---:|
| 第 0 层 attn residual | 0 | 0 | 0 |
| 第 0 层 mlp residual | 0 | 0 | 0 |
| 最终 output mixer | 0 | 无 | 无 |

完整 decoder 的数值验收还要接入真实的子层输出，并对照 prefill 与 decode logits。[整模验收条件](model-forward.md#qwen4-35b-a3b-接入计划)
