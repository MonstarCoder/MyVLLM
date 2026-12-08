# 从分片权重到整模型 Tensor Parallel 生成

Qwen3.8-27B 有 64 个 decoder layers。对于相同的输入 token，每个 rank 都要在进入下一层之前得到完整的 residual stream。每一层内的 Attention 或 GDN 先计算局部输出投影，再 all-reduce 一次。随后各 rank 同时做残差相加、归一化、局部 MLP，MLP 的 down projection 再 all-reduce 一次。因此一次穿过 64 层的 forward 包含 128 次输出求和。计算量较小的单 token decode 对 collective 的启动延迟尤其敏感。双卡的实际延迟和吞吐需要实测。[DecoderLayer](../../myvllm/models/qwen_text.py) · [Attention](tensor-parallel-attention.md) · [GDN](tensor-parallel-gdn.md) · [MLP](tensor-parallel-mlp.md)

## 加载一次完整模型

`torchrun` 启动两个进程。每个进程初始化同一通信组，CUDA 上按 `LOCAL_RANK` 绑定设备。传给 `load_text_model(..., tp_group=group)` 的组决定各层的本地形状。模型先在 meta device 建立；加载器在每个进程内遍历一次 checkpoint 文件，每个参数按所在模块的切片规则读取。GDN 的打包投影分别取 Q、K、V 三段。Embedding、最终词表投影以及归一化参数在各 rank 保留完整形状，可用同一套模型 API 对照 logits。显存预算须计入这些复制参数。开启 Native MTP、drafting、共享前缀或 CUDA Graph 涉及其他状态或 collective 的生命周期，当前 TP 入口支持 eager 的常规 prefill 和 decode。[加载器](../../myvllm/models/loader.py) · [命令行入口](../../myvllm/generate.py)

## 一次带采样的 forward

以 token IDs `[760,6511,314,9338,369]` 请求生成两个 token 为例。每个 rank 创建相同的请求、使用同一份调度参数，按相同顺序运行 Engine。自动配置 Paged KV 时，各 rank 在启动阶段取块容量的最小值，这样即使显存余量不同，也会得到一致的调度预算。有一个 rank 无法容纳一块时，各进程都在取最小值后报错，一起退出初始化。显式配置应在各 rank 使用同样的值。

1. Prefill 输入五行，各 rank 使用本地 KV heads 和 GDN 状态计算。层末的 collective 产生相同的 residual。最后的 hidden row 已包含整层所有 heads 和 MLP 通道的贡献。
2. 组内 rank 0 用该行计算词表 logits 并选择一个 token。如果全批使用 greedy，它在设备上一次求出各采样行的 argmax，然后广播 token IDs。采用随机采样时，rank 0 持有各请求的 RNG 并运行 Sampler。其他 rank 接收相同的结果。广播的长度等于本批需交付 token 的请求数。Chunked Prefill 的中间块可能没有任何采样行，整批没有采样行时也省去广播。
3. 每个 Engine 将同一 token 挂到同一请求，下一轮只输入这个新 token。KV 和 GDN 状态继续留在各自的 rank。EOS 和长度上限也在各 rank 的同一步生效。CLI 只在组内 rank 0 打印文本。[Runner](../../myvllm/runner.py)

```mermaid
sequenceDiagram
    participant A as rank 0
    participant B as rank 1
    Note over A,B: 相同的请求顺序、token IDs 和绝对位置
    loop 每个 decoder layer
        A<<->>B: Attention 或 GDN 局部输出求和
        A<<->>B: MLP 局部输出求和
    end
    A->>A: LM head 和采样
    A->>B: 广播本轮选中的 token IDs
    Note over A,B: 更新请求并进入同一轮 decode
```

如果两个 rank 对同一批次采用不同的请求顺序，all-reduce 会把形状相同、归属不同的 hidden rows 相加。调用模型 API 的程序负责按相同顺序喂入数据。离线 CLI 通过相同输入和同步采样结果保持顺序；多客户端接入还需统一请求分发。rank 0 在计算 logits 之前预留小型 ID 广播张量。若输出投影或采样报告显存不足、无效 logits 或算子错误，它用负数标记失败。两个 rank 都回滚本次缓存预留，原请求可继续重试。这条恢复路径覆盖模型层 collective 全部结束后的输出阶段。[请求轨迹与失败重试测试](../../tests/integration/test_tp_model.py)

## 复现

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 torchrun --standalone --nproc-per-node=2 -m myvllm.generate "$MODEL_DIR" 'The capital of France is' --device cpu --tp-size 2 --max-new-tokens 2
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MYVLLM_TP_MODEL_CHECKPOINT="$MODEL_DIR" python -m unittest tests.integration.test_tp_model -v
```

CUDA 双卡可用相同的 torchrun 命令并指定 `--device cuda`，通信后端为 NCCL。默认 Paged KV 需要项目支持的分页 kernel；`--kv-cache contiguous` 可单独核对 eager 数值。[CUDA 后端说明](cuda-kernels.md)

小模型固定 FP32 权重，逐元素核对完整词表 logits，检查两个请求在切块、随机采样和结束时产生完全一致的事件序列，并覆盖采样失败后重试。27B 对照使用 revision `37561816` 的 BF16 权重、双进程 Gloo。先用 TP=1 保存 prefill 最后一行和一步增量 decode 的词表 logits，释放模型，再以相同 token 运行 TP=2。比较 top-1 及整行误差。相对 RMS 取误差向量 L2 范数除以参考向量 L2 范数；它反映全词表偏差，top-1 则检查实际 greedy 决策。

| 27B 的完整词表行 | TP=1 与 TP=2 的 top-1 ID | 最大绝对误差 | 相对 RMS |
|---|---:|---:|---:|
| Prefill 末行 | 11751 | 0.128906 | 0.008926 |
| 输入 11751 后的 decode | 13 | 0.125 | 0.012525 |

上述离线命令使用 Paged KV，输出为 ` Paris.`（含前导空格）；逐行 logits 用连续 KV 单独对照。这是固定 prompt 的数值验收。双卡 NCCL、GPU PagedAttention 和吞吐、延迟仍需在目标设备上验收。

## TP=1 与 TP=2 的同负载验收

把已经跑通的模型拆到两张卡后，短 decode 可能受每层集合通信延迟限制。要判断并行是否划算，应让两种配置处理相同的输入、执行相同数目的 forward，并记录每轮输出归属。长 prompt 的第一轮主要观察 prefill，后续每个请求每轮贡献一个生成 token，可单独观察 decode 的每步延迟。[验收脚本](../../benchmarks/bench_tensor_parallel.py)

```bash
torchrun --standalone --nproc-per-node=2 benchmarks/bench_tensor_parallel.py "$MODEL_DIR" --device cuda --decode-steps 8 --repeats 5 > tp-cuda.json
```

rank 0 先运行 TP=1，释放模型和缓存后，两个 rank 同时加载 TP=2。因此 CUDA 对照要求一张卡能容纳完整权重和本批运行所需显存，且两个进程都具备分页 attention 后端。rank 1 等待基线结果的通信超时默认 60 分钟，大规模回放用 `--timeout-minutes` 设为足以覆盖完整单卡基线的值。默认使用两个不同的 prompt，同时到达，greedy 采样。重复传入 `--prompt` 可改变输入长度与并发。每批预留的物理块数等于各请求最终缓存长度向上取整后的块数之和，短 prompt 也至少占一个块。TP 改变块内的本地 KV heads，两个配置使用相同的逻辑块预算。

两个模式各预热一轮完整生成，再复用 runner 重复回放。每次创建新 Engine，从空请求状态起步。一轮 prefill 产生每个请求的首 token，随后固定执行指定次数的 decode。这里按长度结束，避免 EOS 改变两个负载的测量边界。每轮核对请求 ID、token ID 和结束标记。两个 rank 以及各轮的完整事件都必须与 TP=1 的预热轨迹相同。若 BF16 的舍入差异改变 greedy 选择，脚本会报告第一个分歧步骤，便于返回上节的 logits 对照定位。

- **Prefill** 计时从全部请求入队后开始，包含调度、模型、采样和第一轮事件返回。输入 token 总数除以该耗时得到 prefill tokens/s。
- **Decode** 连续计完整段，在段末同步设备；每步延迟是段耗时除以步数，吞吐是所有请求在这段生成的 token 总数除以段耗时。模型加载、预热、跨 rank 轨迹核对均在计时区间外。
- **汇总** 对每次回放的每个阶段取各 rank 耗时最大值，再取多次回放的中位数。JSON 保留每轮每个 rank 的原始毫秒数、固定输入和输出事件、软件版本、设备和各 rank 的峰值显存。每次正式回放开始前重置峰值统计，结束后先读取峰值再核对跨 rank 轨迹。显存采用 PyTorch allocator 的 allocated bytes，包含常驻权重和 KV pool；NCCL 自行分配的缓冲区不计入此指标。

TP=1 和 TP=2 衡量同一引擎的并行效果。与 vLLM 的跨引擎性能验收另用项目清单中的固定基线。

**Gloo 回放**使用 Qwen3.8-27B revision `37561816`、BF16、PyTorch 2.15.0+cpu 和 Xeon Silver 4216。默认两条输入分别为 5 和 3 个 token，批大小为 2。每种配置预热一次，正式回放三次。每个进程使用 4 个计算线程，因此 TP=1 和 TP=2 分别有一个和两个计算进程。该结果只描述这个短输入 Gloo 负载。

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 torchrun --standalone --nproc-per-node=2 benchmarks/bench_tensor_parallel.py "$MODEL_DIR" --device cpu --decode-steps 2 --repeats 3 > tp-gloo.json
```

首轮和之后两个 decode 步中，请求 0 的 token IDs 为 `[11751,13,198]`，请求 1 为 `[220,15,29922]`。两个 rank 的请求顺序、每步输出和结束标记均与 TP=1 一致。

| 配置 | 三次 prefill（ms） | 三次两步 decode 总耗时（ms） | prefill 中位（ms） | decode 每步中位（ms） | decode 吞吐（token/s） |
|---|---|---|---:|---:|---:|
| TP=1 | 21074.6、20874.7、20928.5 | 7552.1、7406.1、7760.6 | 20928.5 | 3776.1 | 0.530 |
| TP=2 | 12100.5、12036.2、11700.7 | 6518.2、6450.0、5710.7 | 12036.2 | 3225.0 | 0.620 |

表中每轮使用该阶段最慢 rank 的耗时。这次独立回放中双进程配置的两个阶段均较快，每个 rank 的线程数相同，参与计算的总线程数也随 TP 改变。GPU 上的通信开销、显存占用和加速比需以 NCCL 实测为准。
