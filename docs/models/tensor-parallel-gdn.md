# Tensor Parallel Gated DeltaNet

给两个 rank 相同的 hidden states `X[T,5120]`，每个 rank 只加载第 0 层的一半 GDN heads。要求每个 rank 都得到完整的层输出，同时能用自己的状态继续 decode。这里的 `T` 表示本轮输入 token 总数。每一行属于哪个请求，由调用方提供的 `spans` 决定。[TP 层入口](../../myvllm/models/tp_gdn.py) · [GDN forward](../../myvllm/models/qwen_text.py)

## 哪些计算能拆开

Qwen3.8-27B 有 16 个 key heads 和 48 个 value heads。每个 key head 的 Q 和 K 连续供三个 value heads 使用。以 value head 3 为例，它用 key head 1 的 Q/K，加上自己的 V、衰减因子、更新系数及上一个位置的 memory，算出新的 memory 和一行输出。这个更新沿 token 顺序依赖历史，同一位置的各个 value heads 可以独立更新。Depthwise conv 同样只访问本通道的历史。[GDN 递推和更新公式](model-forward.md)

因此 rank 0 可以持有 key heads 0–7 和 value heads 0–23；rank 1 持有 key heads 8–15 和 value heads 24–47。每个 rank 都有完整的本地更新所需数据。两个 rank 计算输出投影时，各取 `out_proj` 对应的输入列。完整点积等于两个部分点积之和，所以只在输出端做一次 `all_reduce(SUM)`。卷积和递推均复用原有 GDN forward。

## Checkpoint 的三段切片

Q 和 K 各有 `16 × 128 = 2048` 个通道，V 有 `48 × 128 = 6144` 个通道。`in_proj_qkv.weight` 按 Q、K、V 三段依次存放。以 rank 1 为例，行号采用左闭右开区间。

| 权重 | rank 1 读取的位置 | 原因 |
|---|---|---|
| `in_proj_qkv.weight`、`conv1d.weight` | Q 行 [1024,2048)，K 行 [3072,4096)，V 行 [7168,10240) | 投影与卷积必须使用相同通道顺序 |
| `in_proj_a.weight`、`in_proj_b.weight`、`A_log`、`dt_bias` | 行 [24,48) | 每个 value head 使用自己的衰减和更新参数 |
| `in_proj_z.weight`、`out_proj.weight` | 前者取行 [3072,6144)，后者取列 [3072,6144) | gate 与输出投影都依赖同一批 value 通道 |
| `norm.weight` | 全部 128 个元素 | 各 head 在自己的 128 个通道上归一化，共用这组参数 |

加载器将三段直接写入紧凑的本地权重。沿整个张量一刀切半，形状仍然正确，rank 1 却会拿到全是 V 的行。逐项验证权重切片可以直接查出这个错误。[切片加载器](../../myvllm/models/tp_weights.py)

## 从 prefill 走到下一轮 decode

1. 两个 rank 收到请求 A 的位置 0–3。每个 rank 为 A 保存两份状态。卷积核宽度为 4，因此 `history[5120,3]` 保存最近三行本地投影。FP32 的 `memory[24,128,128]` 保存本地 24 个 value heads 的 recurrent state。
2. 下一轮将 A 的位置 4 和新请求 B 的位置 0、1 打包，得到三个输入行。A 从上一轮的两份状态继续，B 从空状态开始。测试给 A 传入单独的目标缓冲，验证旧状态仍可读。两个 rank 必须对三行使用相同的请求顺序。
3. 两个 rank 各做一次输出 all-reduce，得到三个完整输出行。A 和 B 的新状态各自保留在本 rank。测试把每个请求的输出和两份状态逐项对照独立执行的 TP=1，再检查一次 collective 完成整批合并。[双进程测试](../../tests/integration/test_tp_gdn.py)

固定请求数和层数时，这一层每个请求的一份 FP32 memory 从 3 MiB 降到每个 rank 1.5 MiB，BF16 history 从 60 KiB 降到 30 KiB。复用目标槽和快照时，应按实际存活份数计算占用。每个 rank 还承担一次 `[T,5120]` 输出的集合通信。单行 decode 可能受通信延迟限制，实际加速比需在完整模型和目标设备上测量。

## 复现

在仓库根目录执行。小模型使用固定 FP32 权重，两张 CUDA 卡且具备 NCCL 时会运行双卡用例。第二条命令用指定的官方 checkpoint 运行第 0 层 BF16 双进程 Gloo 对照。

```bash
OMP_NUM_THREADS=2 python -m unittest tests.integration.test_tp_gdn -v
MYVLLM_TP_GDN_CHECKPOINT="$MODEL_DIR" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest tests.integration.test_tp_gdn.TensorParallelGDNTest.test_checkpoint_layer_0 -v
```

Qwen3.8-27B revision `37561816`，随机 hidden states 种子 42，两个 Gloo rank，PyTorch eager。下表使用相同权重与输入，比较局部输出求和后的结果与 TP=1 的完整输出。

| 请求 A | 最大绝对误差 | 平均绝对误差 |
|---|---:|---:|
| 4 行 prefill | 0.015625 | 0.0000747548 |
| 1 行 decode，与 B 的 2 行 prefill 同批 | 0.00390625 | 0.000270468 |

BF16 局部点积在求和前已经舍入。测试对 BF16 路径的输出和状态逐元素检查 `abs(error) <= 0.008 + 0.02 * abs(reference)`，另用 FP32 小模型执行 `1e-6 + 1e-4 * abs(reference)` 的检查。权重分片要求精确相等。整模型结果见[TP 生成验证](tensor-parallel-generation.md)。双卡性能仍待验收。
