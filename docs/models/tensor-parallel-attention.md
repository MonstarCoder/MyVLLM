# Tensor Parallel Attention 与本地 KV heads

第 3 层是 Qwen3.8-27B 的第一个 full attention 层（层号从 0 开始）。给两个 rank 相同的 hidden states `X[T,5120]` 和相同的位置，怎样让它们分担投影、attention 和 KV 存储，最终都得到完整的输出 `Y[T,5120]`？这一节运行单层，覆盖 prefill 和下一步 decode。[Attention 实现](../../myvllm/models/qwen_text.py) · [TP 单层入口](../../myvllm/models/tp_attention.py)

## 为什么能沿 head 切分

Grouped Query Attention（GQA）让若干 query heads 共用一个 KV head。本模型有 24 个 query heads、4 个 KV heads，每个 head 有 256 个通道。例如 query heads 0 到 5 的每一个 query 都只使用 KV head 0 的历史。Softmax 在历史 token 维度上计算，每个 head 能独立完成。因此每个 rank 可以持有完整的 GQA 组，独立做 Q/K 归一化、RoPE、causal attention 和输出门控。每个 rank 都需要本组的完整有效历史。

| TP=2 的分工 | rank 0 | rank 1 |
|---|---|---|
| query head 与配套的 gate | 0–11 | 12–23 |
| KV head | 0–1 | 2–3 |
| 输出投影取用的输入列 | 0–3071 | 3072–6143 |
| 每个 token 在这一层保存的 BF16 K 和 V | 2048 字节 | 2048 字节 |

`q_proj` 的 checkpoint 按 head 排列，每个 head 里面先放 256 个 query 通道，再放 256 个 gate 通道。加载器按整个 head 取连续的行。将所有 query 和所有 gate 分成两大段会让 head 和 gate 错配。`k_proj` 和 `v_proj` 按 KV head 取行；`q_norm` 和 `k_norm` 的权重形状都是 `[256]`，两个 rank 各读一份。[切片加载器](../../myvllm/models/tp_weights.py)

每个 rank 把自己的 12 个 gated context 拼成 `[T,3072]`，乘以本地的 `o_proj`，得到 `[T,5120]` 的局部贡献。完整输出投影的点积等于这两段点积之和。一次原地 `all_reduce(SUM)` 让两个 rank 都拿到完整输出。KV 留在产生它的 rank。所有 rank 必须用相同的请求行、位置和 collective 顺序进入 forward。

## 从四行 prefill 到一行 decode

1. 给这一层送入 4 行 hidden states，位置为 `[0,1,2,3]`。rank 1 投影后得到形状为 `[4,12,256]` 的 query 和 gate，两份 `[4,2,256]` 的 K 和 V。四行共享一次输出 all-reduce。
2. 下一次输入只有位置 4。rank 1 追加本地的两个 KV heads，读取位置 0–4，本轮只计算一行输出。rank 0 对另一半 heads 做相同计算。
3. 用 Paged KV 时，块表仍描述 token 的逻辑顺序。每个物理槽只需容纳本 rank 的 KV heads。测试把前四行写入槽 0–3，把 decode 行写入槽 5，检查 attention 结果和每个槽中的 K/V。若读到槽 4 的空洞，或将 rank 0 的 KV 当成 rank 1 的历史，decode 对照会失败。[Paged KV 读写](../../myvllm/cache/paged_kv.py) · [分布式对照测试](../../tests/integration/test_tp_attention.py)

固定 token 数时，TP=2 让每个 rank 的投影乘加量和该层 KV 占用各减半。每次 forward 增加一次输出 collective。单行 decode 的通信启动延迟可能抵消计算收益。这里的单层实现针对可整除的无偏置投影，双卡吞吐和端到端延迟需用完整生成链路测量。

## 复现

在仓库根目录运行。第一条命令用小模型的 FP32 权重检查 TP=2 的互补切片、每轮输出、局部 KV 与一次 all-reduce。有两张 CUDA 卡且支持 NCCL 时也运行 contiguous KV 的双卡对照。第二条命令读取官方 checkpoint 第 3 层，在两个 Gloo 进程上执行 BF16 对照。

```bash
OMP_NUM_THREADS=2 python -m unittest tests.integration.test_tp_attention -v
MYVLLM_TP_ATTENTION_CHECKPOINT="$MODEL_DIR" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest tests.integration.test_tp_attention.TensorParallelAttentionTest.test_checkpoint_layer_3 -v
```

官方权重 revision `37561816`，第 3 层，随机输入种子 42。下表是两进程 Gloo 的单层输出误差。对照组使用相同输入、权重和 KV 后端，执行 TP=1。

| KV 后端 | 输入 | 最大绝对误差 | 平均绝对误差 |
|---|---|---:|---:|
| Contiguous | 4 行 prefill | 0.25 | 0.00109029 |
| Contiguous | 1 行 decode | 0.015625 | 0.00088921 |
| Paged | 4 行 prefill | 0.25 | 0.00107861 |
| Paged | 1 行 decode | 0.015625 | 0.00090248 |

BF16 的局部输出投影先舍入，再跨 rank 求和，累加次序会影响结果。测试逐元素检查 `abs(error) <= 0.008 + 0.02 * abs(reference)`，同时逐个核对权重切片和各 rank 的 KV。Paged 与 contiguous 的 BF16 测试各选自己的 TP=1 对照，因为底层 attention kernel 的舍入也会造成差异。FP32 小模型额外用更紧的容差交叉检查两条路径。整模型结果见[TP 生成验证](tensor-parallel-generation.md)。双卡性能仍待验收。
