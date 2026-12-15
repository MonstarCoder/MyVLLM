# Qwen4 的 GDN decoder layer

Qwen4-35B-A3B 的第 2 层（`layer_index=1`）同时用到 Per-Layer Embedding（PLE）、Gated DeltaNet（GDN）和 Mixture of Experts（MoE）。这一层适合检验它们的连接顺序。入口接收一个请求本轮的 token ID，以及前一层为这些位置产生的 residual。出口返回下一层需要的 residual，还返回本请求下次进入**同一层**时需要的状态。[整层实现](../../myvllm/models/qwen4_decoder.py) · [模型配置](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/96ea0a8503cae69ab63ba4710bce595e50d2998e/config.json)

## 一次 forward 怎样读写四路 residual

设本轮有 T 个 token。每个 token 携带四路宽度为 2048 的 residual，按行打包成 `[T, 8192]`。PLE 层号在配置中从 1 开始计数，`ple_layer_ids=[2]` 指向 Python 索引 1。其余 GDN 层直接从 Attention 的 residual mixer 开始。

```mermaid
flowchart TD
    ids["本轮 token IDs"] --> ple["PLE 查表、卷积、注入"]
    input["前一层的四路 residual"] --> ple
    ple --> r1["PLE 更新后的四路 residual"]
    r1 --> read1["Attention mixer 读出 hidden 和写门"]
    read1 -->|hidden| gdn["GDN 更新 memory 并读出"]
    read1 -->|写门| inject1["按路写回 GDN 输出"]
    r1 --> inject1
    gdn --> inject1
    inject1 --> read2["MLP mixer 重新读出 hidden 和写门"]
    read2 -->|hidden| moe["MoE"]
    read2 -->|写门| inject2["按路写回 MoE 输出"]
    inject1 --> inject2
    moe --> inject2
    inject2 --> out["送入下一层的四路 residual"]
```

PLE 已经把更新加回 residual。Attention mixer 从更新后的四路中读出 `[T, 2048]`，同时计算 `[T, 4]` 的写门。GDN 返回一份 `[T, 2048]` 的更新，各路分别乘自己的门后加回。MoE 的输入和写门必须从这次写回后的 residual 重新计算。如果复用 Attention 的读出结果，MoE 就看不到当前 token 刚从 GDN 历史中读出的信息。[PLE](qwen4-ple.md) · [Gated Residual](qwen4-residual.md) · [MoE](qwen4-moe.md)

## GDN 为什么能跨 chunk 续算

GDN 从当前 hidden 投影出 Q、K、V。三者共用一个宽度为 4 的 depthwise causal convolution。16 个 Q/K head 和 32 个 V head 各宽 128，所以卷积有 `(16 + 16 + 32) × 128 = 8192` 个通道。每两个 value head 共用一个归一化的 Q/K head，各自维护一份 FP32 memory。对一个 value head，把 key k 和 value v 写作列向量，memory 的行对应 key 维度，列对应 value 维度。每个位置 t 按因果顺序执行以下计算。

1. 用当前 token 的衰减系数乘旧 memory，得到 M。用当前 key 在 M 中读出预测值 `Mᵀ k`。
2. 比较当前 value 与预测值，用更新门 β 控制纠正幅度。新 memory 为 `M + β k (v − Mᵀ k)ᵀ`。
3. 用缩放后的 query 从**更新后**的 memory 读出当前结果。经过 RMSNorm、输出门和输出投影后，返回 residual mixer。

卷积的激活用 SiLU。输出门来自独立投影 `in_proj_z`，这个 checkpoint 指定 sigmoid。两者混用会改变结果。例如门输入为零时，sigmoid 让归一化结果通过一半，SiLU 输出零。官方 FP8 checkpoint 中，本层 GDN 投影和卷积权重保留 BF16，递推使用 FP32。专家权重按 checkpoint 的 FP8 分块读取。[GDN 实现](../../myvllm/models/qwen_text.py) · [Transformers 对照实现](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)

| 下次进入这一层时带回的状态 | 实际形状 | 用途 |
|---|---|---|
| GDN 卷积历史 | `[8192, 3]` BF16 | 拼到新投影前，凑齐宽度为 4 的卷积窗口 |
| GDN recurrent memory | `[32, 128, 128]` FP32 | 从上一位置的最终 memory 开始递推 |
| PLE token 历史 | `[2]` int64 | 补齐新块开头的 bigram 和 trigram |
| PLE 卷积历史 | `[8192, 9]` BF16 | 接续 dilation 为 3、宽度为 4 的卷积 |

例如在 `[A, B, C, D] | [E]` 处切块，E 的 GDN 卷积读取 B、C、D、E 的投影，递推从处理完 D 的 memory 开始。调用者可以从同一份 D 状态分别续算 E 和 F。层内计算返回新状态，所以上层可等整层成功后再替换旧状态。MoE 即使在 GDN 更新后报错，调用者仍可使用 D 状态重试。状态须由调用者按请求、层和前缀保管。[分叉与失败重试测试](../../tests/integration/test_qwen4_gdn_layer.py)

## 整模怎样固定递推顺序

[默认 CPU 整模](qwen4-text.md#默认批量模式)在 [Qwen4GDNDecoderLayer](../../myvllm/models/qwen4_decoder.py) 中逐行调用 GDN。Transformers 逐 token 执行时，首行还没有 cache，调用一次 64 行补零的三角求解。后续行使用已有 memory 做单步更新。默认整模也只在冷启动时对第 1 行做这次求解。即使引擎一次交给模型 65 行，剩余 64 行也按位置依次更新。这样调度边界不会切换求解算法。

每行独立做输入投影、短卷积、激活、归一化、状态递推和输出投影。一次更新返回新的卷积历史和 FP32 memory，下一行读取这份返回值。若覆盖请求已提交的 memory，后层失败就无法从旧位置重试。运行 `python -m unittest tests.integration.test_qwen4_text.Qwen4TextTest.test_gdn_preserves_single_step_shapes_across_block_boundary -v`。69 行、三种切法的输出、卷积历史和 memory 应与 69 次单行调用逐元素一致，传入的 memory 保持不变。

一次中间实验只固定了递推和 BF16 投影。真实 2053 行对照中，`[2052, 1]` 和 `[2051, 1, 1]` 从位置 1158 起出现 logits 差异。给每层的模块挂 forward hook，用相同的前缀 residual 分别输入 2052 和 2051 行。第 10 层（从 0 计数）卷积输出相同，`linear_attn.norm` 的输出已出现 31 个元素差异。这个观察只能将偏差定位到两处观测点之间，无法判定是哪一个浮点运算引起。因此将固定形状的范围扩到整个 GDN，同时保留后续 MoE 的分组。修复前两种切法有 895 行 logits 不同，修复后 2053 行逐元素一致。[完整对照](qwen4-text.md#实测记录)

## 单层与原生对照为什么分成 64 行

[CPU 分块计算](../../myvllm/models/qwen4_gdn.py)与 Transformers 的 PyTorch 路径保持相同的计算次序。每个 token 先衰减旧 memory，再写入目标 value 与预测值之差。位置 i 的预测只受更早位置的写入影响，因此块内各次修正构成单位下三角线性系统。两次 FP32 三角求解分别算出 value 项和读取块首 memory 的 key 系数。两者相减得到各行修正，再计算输出和块末 memory。逐 token 递推在实数上等价，浮点舍入可能改变后续专家选择。

每次调用独立切成最多 64 行的小块。65 行分成 64 和 1，末块补零到 64 行。补行的 key、value 和对数衰减均为零，既不更新也不衰减状态。已有 memory 且只追加一行时直接执行递推，避免三角求解。冷启动的一行仍走分块路径。这个内部块长独立于引擎的 prefill 预算及 KV 页大小。

## 如何复现整层对照

从仓库根目录运行。第一条生成小型 BF16 checkpoint，覆盖带 PLE 和普通 GDN 两种布局。第二条读取本地带分片索引的官方 checkpoint，使用含 Qwen4 的 Transformers，本次版本为 5.27.0。

```bash
python -m unittest tests.integration.test_qwen4_gdn_layer -v
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m scripts.compare_qwen4_gdn_layer "$MODEL_DIR" --layer 1
```

本次使用官方 FP8 revision `96ea0a85` 的第 2 层权重，PLE 大表取输入实际命中的行。两边接收同一组含 EOS 的 15 个 token 和固定随机种子 42 的 BF16 residual。Transformers 独立从权重索引组装 decoder，使用 eager MoE 和 DynamicCache。每次调用后比较 residual、逐 head 的 memory，以及下次卷积要读的历史。Transformers 的 GDN 卷积缓存保存 4 列，其中最后 3 列是下一步需要的历史。[对照脚本](../../scripts/compare_qwen4_gdn_layer.py)

| 切块方式 | residual 最大绝对误差 | 最大逐 token 相对 L2 | memory 最大逐 head 相对 L2 |
|---|---:|---:|---:|
| 整段 15 个 token | 0 | 0 | 0 |
| 分成 1、1、3、1、2、6、1 个 token | 0 | 0 | 0 |

相对 L2 用差值的 L2 范数除以参考行或参考 head 的 L2 范数，分母下限为 10⁻¹²。GDN 的 3 列卷积历史和 PLE 两种历史在所有调用边界逐元素一致。MyVLLM 两种切法的 residual 之间，最大逐 token 相对 L2 为 0.00117047。切块会改变矩阵运算的形状，BF16 输出允许舍入差异。这组数据验证单请求的一层前向计算。整模 logits、GPU kernel 和吞吐各有独立验收条件。
