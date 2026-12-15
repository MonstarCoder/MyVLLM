# Qwen4 MoE 怎样为每个 token 选择 MLP

Qwen4-35B-A3B 每层有 256 个 routed experts 和一个 shared expert。对每个 token，router 决定用哪 8 个 routed experts，以及各自贡献多少。shared expert 处理所有 token，另有一道门控制它的贡献。整层输入和输出的最后一维都是 2048，因此 Gated Residual 可以用一次 MoE 的输出更新四路 residual。[模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B#model-overview) · [Gated Residual](qwen4-residual.md)

## 一次 forward 怎样执行

1. **路由。** 把本轮 token 排成 `[T, 2048]`，与 router 权重相乘得到 `[T, 256]`。每一行单独做 FP32 softmax，取最大的 8 项。官方配置沿用 `norm_topk_prob=True`，选中的概率再除以它们的和，最后转回 logits 的精度。生成 sampler 的 top-k 选择词表候选；这里选的是参与本层运算的专家。
2. **按 expert 收集输入。** 假设缩小模型的 top-2 路由是 `A → [0, 1]`、`B → [2, 1]`。展开后是四个分配项。先按 top-k 槽位、再按 token 行展开，最后按专家编号稳定排序。这样同一专家内的行顺序与 Transformers eager 一致，可避免 BF16 矩阵乘法的尾行落到不同 token。专家 1 可以一次处理 A 和 B；专家 0 和 2 各处理一行。保存每项所属的 token 行号和权重，便于把结果送回原行。
3. **执行专家 MLP。** BF16 checkpoint 把 gate 和 up 合成一次投影，再拆成两个 512 维向量。FP8 checkpoint 分别反量化 gate 和 up，各做一次投影。计算 `SiLU(gate) × up`，再投影回 2048 维。将结果乘以该 token 对该专家的路由权重，用 `index_add_` 累加到原 token 行。A 与 B 即使使用了同一专家，也各自保留自己的输入、权重和输出。
4. **加入 shared expert。** 它用独立的 MLP 处理每一行。将输出乘以 `sigmoid(shared_expert_gate(x))`，再加到该行已经合并的 routed 输出上。shared expert 的门标量独立于上一步的 8 个路由权重。

当前单进程参考路径只执行命中的专家，代价是排序分配项并逐组调用 PyTorch。它提供核对 FP8 kernel 和 EP 分发所需的逐层参照。正式 GPU 路径还需避免 Python 遍历及把活跃专家列表搬回主机。[路由与执行实现](../../myvllm/models/qwen4_moe.py)

## 权重怎样映射

`load_qwen4_moe(directory, layer_index)` 仅读取这一层的 `model.language_model.layers.{i}.mlp.*` 参数。BF16 checkpoint 将 256 个专家的 gate/up 合存在 `experts.gate_up_proj`，形状是 `[256, 1024, 2048]`，down 则是 `[256, 2048, 512]`。切出某位专家后，须沿输出维把前 512 行交给 gate、后 512 行交给 up。交换二者也能通过形状检查，却会把 SiLU 用在错误的分支上。同一入口也支持官方 FP8 checkpoint，按专家和投影读取权重及 scale。[BF16 索引](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/model.safetensors.index.json) · [FP8 索引](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/main/model.safetensors.index.json)

## 复现与实测

第一条命令使用小尺寸未量化和 FP8 checkpoint，覆盖两行共享同一专家、某个专家无输入、top-k 权重归一化开关，以及 shared expert 门控。第二条命令接受本地官方 BF16 或 FP8 checkpoint（FP8 的对照脚本读取官方分片索引） 和带 Qwen4 的 Transformers（本次使用 5.27.0）。

```bash
python -m unittest tests.integration.test_qwen4_moe -v
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m scripts.compare_qwen4_moe "$MODEL_DIR" --layer 0
```

从 revision `c93e56b8` 读取第 0 层的 7 个真实权重张量。两个实现接收相同的固定种子 BF16 hidden states，在 CPU 上比较专家 ID、路由权重、routed 输出和最终输出。两个批次的 ID 与权重完全相同，最大绝对误差如下。[对照脚本](../../scripts/compare_qwen4_moe.py) · [边界测试](../../tests/integration/test_qwen4_moe.py)

| 输入 token 数 | 命中的不同 routed experts | routed 输出最大误差 | 最终输出最大误差 |
|---:|---:|---:|---:|
| 1 | 8 | 0 | 0 |
| 8 | 57 | 0 | 0 |

## FP8 权重怎样还原为矩阵

官方 FP8 checkpoint 将每个 routed expert 的 gate、up、down 各自存成两个张量。以第 0 层某个 expert 的 gate 为例，`weight` 是形状为 `[512, 2048]` 的 E4M3 矩阵。`weight_scale_inv` 是 `[4, 16]` 的 FP32 网格，每个元素覆盖 128 行、128 列。第 130 行、第 256 列（从 0 起）落在网格的 `[1, 2]`。反量化时先用 FP32 计算 `float(weight[130, 256]) × weight_scale_inv[1, 2]`，再将结果转为 BF16。down 的矩阵形状为 `[2048, 512]`，其网格相应为 `[16, 4]`。[官方 FP8 配置](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/96ea0a8503cae69ab63ba4710bce595e50d2998e/config.json)

加载器通过完整参数名配对权重与 scale，并核对形状和 dtype。router 和 shared expert 保留 BF16。参考 forward 只为命中专家当前执行的投影临时还原 BF16 权重，常驻张量仍使用 checkpoint 精度。每次调用都会付出反量化和临时分配的代价，适合检查数值。GPU 原生 FP8 路径还需要在乘法前按输入动态量化 activation，再用对应的 scale 完成累加。[权重加载与计算](../../myvllm/models/qwen4_fp8.py)

用相同命令指向 FP8 revision `96ea0a85`，对照脚本独立读取第 0 层全部 256 个专家，调用 Transformers 5.27.0 的权重反量化实现，拼回 eager MoE 的 BF16 矩阵。单 token 命中 8 个专家，8 个 token 命中 57 个专家。两组的路由 ID 和权重都一致，routed 和最终输出的最大绝对误差均为 0。单元测试另外使用跨越 128 行与列的非整块矩阵，检查尾块、跨分片 scale、错误 dtype 和缺失 scale。[默认 CPU 整模](qwen4-text.md#默认批量模式)在同一块内复用反量化矩阵，按行计算投影。[整模 logits 实测](qwen4-text.md#实测记录)另行记录。GPU kernel 和 EP 仍待验收。
