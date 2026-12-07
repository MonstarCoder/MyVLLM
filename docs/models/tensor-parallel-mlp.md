# Tensor Parallelism：从一个 Qwen MLP 开始

Tensor Parallelism（TP）把同一层的矩阵乘法拆给多个进程。一个进程在通信组里的编号称为 rank。设两个 rank 都收到了相同的一组 token hidden states `X[T,H]`。这一节只执行一层 dense SwiGLU MLP，目标是每个 rank 持有一半权重，返回相同的完整输出 `Y[T,H]`。当前生成入口仍执行 TP=1。

## 为什么三个矩阵只需要一次通信

PyTorch 的 Linear 权重布局是 `[out_features, in_features]`。记 `H` 为 hidden size，`I` 为 MLP intermediate size。普通 Qwen MLP 的计算为：

```text
gate = X @ W_gate.T                     [T, I]
up   = X @ W_up.T                       [T, I]
z    = SiLU(gate) * up                  [T, I]
Y    = z @ W_down.T                     [T, H]
```

以 `I=6` 为例。rank 0 负责通道 0、1、2，rank 1 负责通道 3、4、5。SiLU 和乘法只用同一行、同一通道的值，因此同一 rank 的 gate 和 up 必须取相同区间。算出本地 `z` 以后，down 投影对这些通道做点积。完整点积等于两段点积之和，每个 rank 可以先得到形状为 `[T,H]` 的局部贡献，再用一次 `all_reduce(SUM)` 原地求和。两个 rank 都拿到完整 Y，下一层可以继续处理同一批 token。[普通 MLP](../../myvllm/models/qwen_text.py) · [TP 模块](../../myvllm/models/tp_mlp.py) · [Megatron-LM](https://arxiv.org/abs/1909.08053)

| Qwen3.8-27B 第 0 层 | 完整权重形状 | 每个 rank 的形状 | safetensors 切片 |
|---|---|---|---|
| gate_proj、up_proj（各自） | [17408, 5120] | [8704, 5120] | 按输出通道取行 |
| down_proj | [5120, 17408] | [5120, 8704] | 按同一区间取输入列 |

```mermaid
flowchart LR
    X["两个 rank 的相同输入 X"] --> A["rank 0：通道 0 至 8703"]
    X --> B["rank 1：通道 8704 至 17407"]
    A --> C["局部 SwiGLU 和 down 投影"]
    B --> D["局部 SwiGLU 和 down 投影"]
    C --> S["all_reduce SUM"]
    D --> S
    S --> Y["每个 rank 得到完整输出 Y"]
```

## 从权重到 forward

`torchrun` 启动两个进程。脚本创建 Gloo 或 NCCL 通信组。使用 CUDA 时，每个进程先按 `LOCAL_RANK` 绑定设备，再初始化通信。随后调用 `load_mlp_layer(directory, layer_index, group=dist.group.WORLD, device=device)`。[运行入口](../../scripts/compare_tp_mlp.py)

加载器用层号构造三个精确的权重名，按 safetensors 索引找出目标文件，再按组内 rank 计算半开区间。模块先在 meta device 上建立本地形状，`get_slice` 读取各自的分片，`assign=True` 绑定参数。有多个文件时，文件切分位置可以与 TP 通道切分位置不同。没有索引的 checkpoint 通过扫描文件头定位同一组参数。加载到 CPU 时，在绑定前把本地切片复制到独立的连续存储，避免长期持有底层完整权重映射和带原始行距的 down 权重。加载到 CUDA 时在传输中得到连续的本地分片。单独对照时省略 `group` 可加载完整的一层。[Safetensors 切片](https://huggingface.co/docs/safetensors/index)

这个 MLP 的每个 rank 持有 133,693,440 个参数，BF16 占 255 MiB，完整一层为 510 MiB。这是三份权重的大小；进程还需要激活、通信缓冲和运行时内存。对照脚本仅在 rank 0 额外加载完整 MLP。生产调用要求所有 rank 的 token 行顺序相同，并以相同顺序进入 collective，否则可能把不同请求的结果相加或出现等待。

每个 rank 只计算一半中间通道，三次矩阵乘法的本地乘加次数随之减半。代价是每层新增一次形状为 `[T,H]` 的 all-reduce。单行 decode 可能受集合通信的固定延迟支配；多行输入可以分摊启动开销，但通信量也随行数增加。实际加速比需要在目标双卡上计时。

## 复现与验收边界

在仓库根目录执行。CUDA 命令要求两张可见 GPU 和支持 NCCL 的 PyTorch。

```bash
python -m unittest tests.integration.test_tp_mlp -v
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 torchrun --standalone --nproc-per-node=2 scripts/compare_tp_mlp.py "$MODEL_DIR" --layer 0 --device cpu
torchrun --standalone --nproc-per-node=2 scripts/compare_tp_mlp.py "$MODEL_DIR" --layer 0 --device cuda
```

测试用独立的 FP32 权重逐项检查两个 rank 的权重切片，并与完整矩阵公式对照。真实 checkpoint 回放使用 Qwen3.8-27B revision `37561816`、第 0 层、BF16 和双进程 Gloo，固定种子 42。rank 0 广播相同随机 hidden 输入，两个 rank 分别检查结果。1 行和 8 行分别验证单行与多行矩阵形状；此回放没有执行 Attention、GDN 或输出词表投影。[双进程测试](../../tests/integration/test_tp_mlp.py)

| 输入行数 | 最大绝对误差 | 平均绝对误差 | 最大误差处的 TP=1 输出 |
|---:|---:|---:|---:|
| 1 | 0.015625 | 0.00056167 | −2.671875 |
| 8 | 0.5 | 0.00067528 | 110.5 |

8 行测试中的最大误差出现在 110.5 附近，对应的相对误差约为 0.45%。BF16 中，局部 down 点积会先舍入，再跨 rank 相加；完整 down 投影的累加顺序不同。脚本逐元素检查 `abs(actual-reference) <= 0.008 + 0.02 * abs(reference)`。FP32 小模型另外使用更严格的对照，防止 BF16 容差掩盖通道错配。双卡 NCCL、完整模型的 prefill/decode logits 和请求顺序仍待后续验收。
