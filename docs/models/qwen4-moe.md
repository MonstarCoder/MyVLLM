# Qwen4 MoE 怎样为每个 token 选择 MLP

Qwen4-35B-A3B 每层有 256 个 routed experts 和一个 shared expert。对每个 token，router 决定用哪 8 个 routed experts，以及各自贡献多少。shared expert 处理所有 token，另有一道门控制它的贡献。整层输入和输出的最后一维都是 2048，因此 Gated Residual 可以用一次 MoE 的输出更新四路 residual。[模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B#model-overview) · [Gated Residual](qwen4-residual.md)

## 一次 forward 怎样执行

1. **路由。** 把本轮 token 排成 `[T, 2048]`，与 router 权重相乘得到 `[T, 256]`。每一行单独做 FP32 softmax，取最大的 8 项。官方配置沿用 `norm_topk_prob=True`，选中的概率再除以它们的和，最后转回 logits 的精度。生成 sampler 的 top-k 选择词表候选；这里选的是参与本层运算的专家。
2. **按 expert 收集输入。** 假设缩小模型的 top-2 路由是 `A → [0, 1]`、`B → [2, 1]`。展开后是四个分配项。按专家编号排序，专家 1 可以一次处理 A 和 B；专家 0 和 2 各处理一行。保存每项所属的 token 行号和权重，便于把结果送回原行。
3. **执行专家 MLP。** 每个命中的专家用一次投影同时得到 gate 和 up，分别有 512 维。计算 `SiLU(gate) × up`，再投影回 2048 维。将结果乘以该 token 对该专家的路由权重，用 `index_add_` 累加到原 token 行。A 与 B 即使使用了同一专家，也各自保留自己的输入、权重和输出。
4. **加入 shared expert。** 它用独立的 MLP 处理每一行。将输出乘以 `sigmoid(shared_expert_gate(x))`，再加到该行已经合并的 routed 输出上。shared expert 的门标量独立于上一步的 8 个路由权重。

当前单进程参考路径只执行命中的专家，代价是排序分配项并逐组调用 PyTorch。它提供核对 FP8 kernel 和 EP 分发所需的逐层参照。正式 GPU 路径还需避免 Python 遍历及把活跃专家列表搬回主机。[路由与执行实现](../../myvllm/models/qwen4_moe.py)

## 权重怎样映射

`load_qwen4_moe(directory, layer_index)` 仅读取这一层的 `model.language_model.layers.{i}.mlp.*` 参数。BF16 checkpoint 将 256 个专家的 gate/up 合存在 `experts.gate_up_proj`，形状是 `[256, 1024, 2048]`，down 则是 `[256, 2048, 512]`。切出某位专家后，须沿输出维把前 512 行交给 gate、后 512 行交给 up。交换二者也能通过形状检查，却会把 SiLU 用在错误的分支上。官方 FP8 checkpoint 按专家和投影分别存储权重及 scale，需要单独实现加载和计算。[BF16 索引](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/model.safetensors.index.json) · [FP8 索引](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/main/model.safetensors.index.json)

## 复现与实测

第一条命令使用小尺寸 checkpoint，覆盖两行共享同一专家、某个专家无输入、top-k 权重归一化开关，以及 shared expert 门控。第二条命令需要本地官方 **BF16** checkpoint 和带 Qwen4 的 Transformers（本次使用 5.27.0）。

```bash
python -m unittest tests.integration.test_qwen4_moe -v
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m scripts.compare_qwen4_moe "$MODEL_DIR" --layer 0
```

从 revision `c93e56b8` 读取第 0 层的 7 个真实权重张量。两个实现接收相同的固定种子 BF16 hidden states，在 CPU 上比较专家 ID、路由权重、routed 输出和最终输出。两个批次的 ID 与权重完全相同，最大绝对误差如下。[对照脚本](../../scripts/compare_qwen4_moe.py) · [边界测试](../../tests/integration/test_qwen4_moe.py)

| 输入 token 数 | 命中的不同 routed experts | routed 输出最大误差 | 最终输出最大误差 |
|---:|---:|---:|---:|
| 1 | 8 | 0 | 0 |
| 8 | 57 | 0 | 0 |

这项验收覆盖 BF16 单层数值计算。FP8 执行、整模 logits、跨卡 EP 和 GPU 性能分别验收。
