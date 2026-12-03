# CUDA PagedAttention 与 GDN kernels

Qwen3.8-27B 的两类层读取不同历史。Full Attention 用当前 query 读前缀 K/V，增长的是序列长度。Gated DeltaNet（GDN）把历史压入定长的 recurrent state，主要开销是逐 token 更新和读出矩阵。两者分别与 PyTorch 实现对照。当前默认使用 PyTorch GDN，CUDA PagedAttention 沿用 FlashAttention-2。GDN 可通过 `--gdn-backend fla` 选择 Flash Linear Attention（FLA）。[模型和后端入口](../../myvllm/generate.py)

## PagedAttention 怎样同时追加和读取

以页长 256、已处理 255 个 token 为例。本轮的 3 行输入占据逻辑位置 255、256、257，如块表为 `[0, 2]`，物理地址依次为第 0 页的槽 255、第 2 页的槽 0、1。Runner 将块表、已有长度 255 和这 3 行的新 Q/K/V 传给 `flash_attn_with_kvcache`。同一次调用追加新 K/V，并按块表读取可见前缀。因果边界对齐到右端，所以第一行看到截至 255，第三行看到截至 257。下一次 decode 从 258 继续。提前复制整段前缀会引入随上下文增长的数据搬运。[页视图](../../myvllm/cache/paged_kv.py) · [跨页与旁路请求隔离测试](../../tests/integration/test_paged_kv.py) · [FlashAttention-2 接口](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3/flash_attn/flash_attn_interface.py)

## GDN 怎样从多次 PyTorch 操作变成 kernel 调用

单个 value head 保存 FP32 矩阵 S，形状为 `[key_dim, value_dim]`。下面用归一化的 k、q 表示一个位置的数据，q 还包含 query 缩放。每个位置执行四步。

1. 用衰减系数乘 S，得到衰减后的历史 M。
2. 用 `k @ M` 读取当前 key 对应的预测值。用 `beta * (v - k @ M)` 算出要写回的修正量。
3. 把 k 与修正量的外积加到 M 上，得到新的 S。
4. 用 `q @ S` 产生当前输出。下一行继承这个 S。

PyTorch 路径逐 token 执行这些操作。FLA recurrent kernel 在一次调用内保留局部矩阵并完成递推，适合 decode 和短验证段。长 prefill 则通过 chunk kernel 把一块内的更新改写为分块矩阵运算，块间传递边界状态。当前按单请求本轮实际输入长度选择：少于 64 行用 recurrent，达到 64 行用 chunk。64 对应 FLA 0.6.0 的默认 chunk 宽度，最佳切换点仍待硬件测量。[调度适配](../../myvllm/models/gdn_kernel.py) · [recurrent 源码](https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/ops/gated_delta_rule/fused_recurrent.py) · [chunk 源码](https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/ops/gated_delta_rule/chunk.py)

## 一次验证的参数和状态

以一个请求验证 4 行为例。经过 depthwise causal convolution 和 SiLU 后，q、k 的形状均为 `[1, 4, 16, 128]`，v 为 `[1, 4, 48, 128]`。每 3 个 value head 共用一组 q、k。FLA 直接接收分组输入，负责 L2 归一化和 query 缩放。传给 FLA 的 g 是 `-exp(A_log) * softplus(a + dt_bias)`，kernel 内再取指数得到衰减系数。把已取指数的系数传入 g 会让状态错误增长。beta 传入 sigmoid 后的值。[从投影到递推](../../myvllm/models/qwen_text.py)

FLA 以旧 FP32 memory 为只读输入，返回输出行和新分配的 FP32 final state。Runner 保留该返回值，卷积历史复用空闲槽的缓冲区。若最终只保留前 2 行，回滚从**原来的** memory 重放 2 行，截取相同边界的卷积历史。下一轮即可续算。混批仍按请求切开 recurrence，每个请求使用自己的初始状态；投影沿用原有 packed batch。[事务与回滚测试](../../tests/integration/test_gdn_kernel.py)

## GPU 验收与计时边界

在带 CUDA 的 PyTorch 环境安装 `fla-core[cuda]==0.6.0` 及与其环境相容的 FlashAttention-2（flash-attn 2.x）。单独测试 GDN 时可用 contiguous KV 隔离 attention 后端。

```bash
python -m myvllm.generate "$MODEL_DIR" 'The capital of France is' --device cuda --gdn-backend fla --max-new-tokens 8
python -m unittest tests.integration.test_gdn_kernel tests.integration.test_paged_kv -v
python benchmarks/bench_cuda_kernels.py --prefill 257 --prefix 1024 --warmup 5 --repeats 20
```

基准使用 Qwen3.8-27B 的 head 数和宽度、固定随机种子和 BF16 输入，不依赖大模型权重。先比较 attention 输出和实际页内容，再比较 GDN 输出和 FP32 memory。分别测 cold prefill、带已有前缀或 memory 的单行 decode。每种运算预热后取 CUDA Event 耗时中位数，报告设备和库版本。耗时覆盖一次后端算子调用（chunk 路径可启动多个 kernel）。Attention 包含 K/V 追加，GDN 输入保留卷积输出转置再切分后的 stride，计时包含后端需要的连续化、归一化和状态写回；模型投影、卷积、采样、请求调度和首次编译均在计时范围之外。[基准源码](../../benchmarks/bench_cuda_kernels.py)

当前已通过可在 CPU 执行的接口与状态对照，覆盖 65 行 prefill、1 行 decode、4 行验证后回滚至 2 行，以及同批第二个请求报错后两条请求从原状态重试。接口测试用独立 PyTorch 公式代替 FLA 来检查形状、门值和状态归属。真实 CUDA 数值误差与耗时仍待设备实测，README 的验收项保留未勾选。
