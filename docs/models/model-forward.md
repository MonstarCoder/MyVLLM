# 从 DecoderLayer 到下一轮的缓存

用同一个两层模型跟踪三个 token。先把 ID `[7, 13]` 作为 prefill 送入模型，再固定 ID `5` 为 decode 输入。这样可以直接将分块结果与一次送入 `[7, 13, 5]` 的结果比较。示例沿用测试的小尺寸配置，第一层为 Gated DeltaNet（GDN），第二层为 full attention。真实 checkpoint 从 `text_config.layer_types` 逐层选择对应计算。本例沿单请求 forward 处理一段连续输入。多请求走[无 padding 的打包路径](../engine/continuous-batching.md)。[模型结构](../../myvllm/models/qwen_text.py) · [测试配置](../../tests/integration/tiny_model.py)

## 一层 DecoderLayer 怎样改变 hidden states

T 表示本次送入的 token 数，H 是 hidden size，本例为 32。两个 token 经 embedding 后得到形状为 `[2, 32]` 的浮点张量。下图展开一层的运算，同一份网络权重会用于两个位置。

```mermaid
flowchart TD
    X["层输入 x · T × H"] --> N["input RMSNorm"]
    N --> M["按 layer_type 运行 GatedAttention 或 GatedDeltaNet"]
    S["本请求这一层的旧状态"] --> M
    M --> NS["保存这一层的新状态"]
    M --> A["第一次 residual 加法"]
    X --> A
    A --> P["post-attention RMSNorm"]
    P --> F["gated MLP"]
    A --> B["第二次 residual 加法"]
    F --> B
    B --> Y["层输出 · T × H"]
```

1. RMSNorm 在每个 token 的最后一维计算均方，用 `x / sqrt(mean(x²) + eps)` 控制输入尺度。本模型的普通 RMSNorm 在 FP32 中做归一化并乘以 `1 + weight`，再转回输入 dtype。attention 或 GDN 读入归一化后的向量，返回当前位置的更新量和该层的新状态。
2. 第一次 residual 将更新量加回原来的 x，得到 y。令 `u = post_attention_layernorm(y)`，把 u 送入 MLP。MLP 的两条投影都将 32 维映射到 48 维，计算 `SiLU(gate_proj(u)) * up_proj(u)`，再用 down projection 映回 32 维，加回 y。两次加法都保留了一条让已有表示直接流向下一层的路径。
3. 各层依次传递 hidden states。模型按层号另外收集新状态，下一轮把 `states[i]` 交还第 i 层。最后一层经过 final RMSNorm，得到 `[T, 32]`。需要生成时，执行后端只对末位置计算 `lm_head(hidden[-1])`，在本例中得到 96 个词表分数。这样中间 prefill chunk 可以跳过输出投影，数值测试也可以对所有位置投影并检查。[模型 forward 与 MLP](../../myvllm/models/qwen_text.py) · [输出投影调用位置](../../myvllm/runner.py)

## Full attention 怎样写入并读取 KV cache

本例有 4 个 query heads、2 个 KV heads，每个 head 为 16 维。Grouped Query Attention（GQA）让 Q head 0、1 共用 KV head 0，Q head 2、3 共用 KV head 1。这直接决定 cache 的容量。本页直接调用模型的 contiguous 对照路径，便于观察 scores、每头的形状及跨轮状态。默认生成使用 Paged KV Cache，物理布局见[分页读写](../cache/block-pool.md#一次-forward-怎样读写物理块)。

| 关键张量 | prefill，位置 0、1 | decode，位置 2 | 这一步做了什么 |
|---|---|---|---|
| 层输入、q_proj 输出 | `[2,32] → [2,128]` | `[1,32] → [1,128]` | 每个 Q head 投影出 16 维 query 和 16 维输出 gate。 |
| Q 和 gate，刚拆分时各自的形状 | `[2,4,16]` | `[1,4,16]` | Q 做每头 RMSNorm 和 partial RoPE。gate 经 sigmoid 后逐维控制每个 Q head 的 context 分量能传给输出投影多少。 |
| 写入后保存的 K、V，各自的形状 | `[2,2,16]` | `[2,3,16]` | 三个轴为 KV heads、累计长度、head dimension。K 已归一化并应用 RoPE，V 来自 v_proj。 |
| attention scores | `[4,2,2]` | `[4,1,3]` | 临时将 K/V 扩展到 4 个 Q heads，以 `Q @ Kᵀ / sqrt(16)` 算出每个 query 对各位置的分数。 |
| context、展平、o_proj 输出 | `[2,4,16] → [2,64] → [2,32]` | `[1,4,16] → [1,64] → [1,32]` | 对可见位置做 softmax 并加权读取 V，将得到的 context 逐元素乘以 sigmoid(gate)，展平后经 o_proj 回到 H。 |

**位置和可见范围。** 本配置的 partial rotary factor 为 0.5，每个 head 的前 8 维按绝对位置旋转，后 8 维原样保留。prefill 时，位置 0 只能看键 0，位置 1 可以看键 0、1。decode 的 query 虽然是本轮第 0 行，绝对位置却是 2，因此可以看到键 0、1、2。若用本轮行号构造 causal mask，它就只会看到键 0。

**真正留到下一轮的内容。** decode 时先把当前位置旋转好的 K 和投影后的 V 追加到各自的历史张量，再为本轮计算调用 `repeat_interleave`。返回的 `AttentionState(k, v)` 使用扩展前的两个 KV heads。若把扩展到 4 头的张量存回去，本例缓存元素数会翻倍，下一轮追加 2 头的新 K/V 时也会出现形状冲突。分页存储保留相同的值、逻辑位置和可见范围。[分页读写](../cache/block-pool.md#一次-forward-怎样读写物理块) · [GatedAttention 实现](../../myvllm/models/qwen_text.py)

### 27B 模型每个 token 的 KV 占多少空间？

按单个请求、完整模型计算。每个 full attention 层为每个已处理的 token 保存一份 K 和一份 V，各有 `num_key_value_heads × head_dim` 个元素。Qwen3.8-27B 的 64 层中有 16 层 full attention，其余 48 层使用 GDN。full attention 有 24 个 Q heads、4 个 KV heads，head dimension 为 256。沿用 checkpoint 的 BF16 精度，每个元素占 2 字节。[固定 revision 的 text_config](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/config.json)

| 范围 | 计算 | KV 数据量 |
|---|---|---:|
| 一个 token、一层 full attention | 2 个张量（K、V）× 4 个 KV heads × 256 维 × 2 字节 | 4 KiB |
| 一个 token、所有 full attention 层 | 16 层 × 4 KiB | 64 KiB |
| 一个请求已处理 4,096 个 token | 4,096 × 64 KiB | 256 MiB |

KiB 和 MiB 分别表示 2¹⁰ 和 2²⁰ 字节。将 Q heads 误填为 24 会把容量高估 6 倍。GDN 的定长状态、模型权重和 attention 临时张量另计。可将 `MODEL_DIR` 指向该 checkpoint，用下面的命令核对配置和容量，只需读取配置文件。

```bash
python - <<'PYKV'
import json
import os
from pathlib import Path

cfg = json.loads((Path(os.environ["MODEL_DIR"]) / "config.json").read_text())["text_config"]
layers = cfg["layer_types"].count("full_attention")
assert cfg["dtype"] == "bfloat16"
bytes_per_token = layers * 2 * cfg["num_key_value_heads"] * cfg["head_dim"] * 2
print(layers, bytes_per_token, 4096 * bytes_per_token // 2**20)
PYKV
```

预期输出为 `16 65536 256`。**容量增加和复制量是两笔账。** 从 4,096 到 4,097 个已处理 token，持久 KV 只增加 64 KiB。contiguous 对照路径每层分别用 `torch.cat` 为 K 和 V 建立新张量：旧 KV 的 256 MiB 需要读出并写入新张量，新 token 的 64 KiB 也写入其中。按源和目的分别计数，单是迁移这 256 MiB 历史数据就涉及 256 MiB 逻辑读取和 256 MiB 逻辑写入，合计 512 MiB。追加完成后，新张量合计承载 256 MiB + 64 KiB。这些数值按张量形状计算，实际设备带宽和峰值内存需要单独测量。[追加 K/V 的实现](../../myvllm/models/qwen_text.py)

连续逐 token decode 时，若起始长度为 L，再处理 N 个 token，第 j 步（从 0 起）要搬移 L+j 个历史位置，累计为 `64 KiB × (N × L + N × (N − 1) / 2)`。这解释了为什么适合用固定大小的块：新 K/V 写入空闲槽位，旧块保持原位。attention 计算仍需读取可见的历史 K/V，分页消除的是为了扩展存储而发生的整段复制。[分页寻址示例](../engine/architecture.md#接入模型和缓存的位置)

## GatedDeltaNet 怎样跨过 chunk 边界

GDN 先从 hidden states 投影出 Q/K/V 的原始通道。小配置有 2 个 key heads 和 4 个 value heads，key 和 value 的 head dimension 都是 8，因此原始投影有 `2 × 2 × 8 + 4 × 8 = 64` 个通道。下一轮要接着两种不同的计算继续。

| 状态 | 本例的形状 | 下一次 forward 怎样使用它 |
|---|---|---|
| `history` | `[64, 3]` | 卷积宽度为 4，各通道独立做 causal convolution，每个位置需要当前和之前三个原始投影。初始历史用零填充。设原始投影列为 r₀、r₁、r₂，prefill 后保存 `[0, r₀, r₁]`，decode 用 `[0, r₀, r₁, r₂]` 算出新位置的卷积结果。 |
| `memory` | `[4, 8, 8]`，FP32 | 每个 value head 保存一张 key 到 value 的状态矩阵 S。q 和 k 按 head 做 L2 归一化，并按 value heads 的分组扩展，q 再乘以 key dimension 的平方根倒数。每步在 FP32 中衰减和更新 S，以承接多步累积。 |

### 手算一个 head 的一次更新

只看 recurrence，将 key 和 value 的维度缩成 1，直接给定送入循环的数值。令旧 S 为 2，当前 k 和 q 均为 1，v 为 5，decay 和 beta 都为 0.5。实际模型由输入投影产生 decay 和 beta。

| 顺序 | 向量形式（q、k、v 为列向量） | 标量例子 |
|---|---|---|
| 衰减 | S′ = decay × S | 0.5 × 2 = 1 |
| 预测 value | prediction = S′ᵀ k | 1 |
| 计算修正量 | correction = beta × (v − prediction) | 0.5 × (5 − 1) = 2 |
| 写回 | S_new = S′ + k × correctionᵀ | 1 + 1 × 2 = 3 |
| 读取 | output = S_newᵀ q | 3 |

decay 控制旧信息保留多少，beta 控制当前 value 与预测值的差距要写入多少。循环读出的是**已写入当前 token** 的状态，随后还有按 head 的归一化、SiLU gate 和输出投影。若在 chunk 边界清空 memory，例子里从 S=0 开始，读出的值就会变成 2.5。若只清空 history，新块第一个 token 的卷积就可能改变，继而改变 q、k、v。两类遗漏的状态形状仍然可以完全合法，要用数值比较发现。[GatedDeltaNet 与 DeltaNorm](../../myvllm/models/qwen_text.py)

## BF16 和 FP32 怎样贯穿一次 forward

以本页固定 revision 的 BF16 文本权重为例。加载器保留 checkpoint 参数的 dtype。BF16 每个元素占 2 字节，适合保存大规模权重和随序列增长的 KV。FP32 每个元素占 4 字节，有更多有效位，代码在归一化、概率计算和反复累积的状态更新中显式采用它。下表追踪的是 PyTorch 张量的输入、输出和保存类型；矩阵乘法 kernel 的内部累加精度取决于后端。[参数加载](../../myvllm/models/loader.py) · [模型算子](../../myvllm/models/qwen_text.py)

| 路径 | dtype 怎样变化 | 结果用在哪里 |
|---|---|---|
| embedding、DecoderLayer、MLP | 整数 token ID 查 BF16 embedding。普通 RMSNorm 把输入和缩放权重转 FP32，算完均方、归一化和缩放后转回输入 dtype。线性投影和 residual 的输出为 BF16。 | BF16 hidden states 传给下一层。权重由各请求共用。 |
| full attention | Q/K 按 head 归一化。RoPE 的角度在 FP32 中计算，sin/cos 转回 Q/K 的 dtype。K/V 和 attention scores 为 BF16，mask 后的 softmax 显式输出 FP32 权重，再转回 V 的 dtype 做加权求和。 | 跨轮保存 BF16 K/V。softmax 权重只用于当前 forward。 |
| GDN 卷积与递推 | 原始投影和 conv history 为 BF16。卷积后 q/k 转 FP32 做 L2 归一化，v 也转 FP32。decay 在 FP32 中计算，beta 由投影结果先做 sigmoid 再转 FP32。衰减、预测和修正都在 FP32 memory 上执行。 | 跨轮同时保存 BF16 history 与 FP32 memory。保留更多有效位可以减少多次状态更新中的舍入误差。 |
| GDN 输出与 lm_head | 每步从 memory 读出的结果堆叠后转回 hidden dtype。DeltaNorm 内部用 FP32 归一化，转回后乘权重，再与 FP32 的 SiLU gate 相乘并转回 BF16。经输出投影、后续层及 final RMSNorm，末位置通过 lm_head 得到 BF16 logits。 | 对读出结果的转换保留了供下一轮使用的 FP32 memory。logits 交给 Sampler。 |
| Sampler | greedy 直接对 logits 取 argmax。随机路径通常在 FP32 中缩放分数，在极端 temperature 或输入为 FP64 时用 FP64 做缩放，随后以 FP32 做 softmax、累计概率和抽样权重计算。 | 返回一个整数 token ID。需要可复现的后续随机抽样时，由执行后端保存该请求的 RNG 状态。[采样实现](../../myvllm/sampling/sampler.py) |

## 复现两次 forward

从仓库根目录用安装了模型依赖的 Python 运行以下示例。这里直接初始化小尺寸模型，固定 decode 输入，分别检查缓存布局和分块前后的输出。测试套件另外用相同权重与 Transformers 比较。[独立数值对照的做法](cpu-model.md#怎样解读两种数值验证)

```python
import torch
from transformers import Qwen3_5TextConfig
from myvllm.models.qwen_text import QwenText

torch.manual_seed(7)
cfg = Qwen3_5TextConfig(
    vocab_size=96, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
    layer_types=["linear_attention", "full_attention"], num_attention_heads=4,
    num_key_value_heads=2, head_dim=16, linear_num_key_heads=2,
    linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
    linear_conv_kernel_dim=4, pad_token_id=0, eos_token_id=2,
    rope_parameters={"rope_type": "default", "rope_theta": 10000000.0,
                     "partial_rotary_factor": 0.5, "mrope_section": [1, 1, 2]},
)
model = QwenText(cfg).eval()
tokens = torch.tensor([7, 13, 5])
with torch.inference_mode():
    prefill, states = model(tokens[:2])
    delta, kv = states
    assert delta.history.shape == (64, 3)
    assert delta.memory.shape == (4, 8, 8) and delta.memory.dtype == torch.float32
    assert kv.keys.shape == kv.values.shape == (2, 2, 16)

    decode, (_, next_kv) = model(tokens[2:], position=2, states=states)
    assert next_kv.keys.shape == next_kv.values.shape == (2, 3, 16)
    whole, _ = model(tokens)
    chunk_logits = model.lm_head(torch.cat([prefill, decode]))
    torch.testing.assert_close(chunk_logits, model.lm_head(whole), atol=2e-5, rtol=2e-4)
    print(chunk_logits.shape)
```

预期输出为 `torch.Size([3, 96])`。最后的断言比较三个位置、每个位置的全部 96 个分数。即使最高分的 token 恰好相同，超出容差的 logits 偏差也会触发断言。

### 在同一小模型上检查 dtype

接着运行下面的代码，把上例模型转为 BF16，再从空状态做 prefill 和一次 decode。这样可以同时观察保留到下一轮的缓存和交给 Sampler 的 logits。小模型只有一层 full attention，每个 token 的 KV 数据量应为 `2 × 2 × 16 × 2 = 128` 字节。

```python
model = model.to(torch.bfloat16)
with torch.inference_mode():
    _, states = model(tokens[:2])
    hidden, (delta, kv) = model(tokens[2:], position=2, states=states)
    logits = model.lm_head(hidden[-1])
    assert model.embed_tokens.weight.dtype == hidden.dtype == logits.dtype == torch.bfloat16
    assert kv.keys.dtype == kv.values.dtype == delta.history.dtype == torch.bfloat16
    assert delta.memory.dtype == torch.float32
    print(kv.keys.nbytes + kv.values.nbytes, delta.history.dtype, delta.memory.dtype)
```

预期输出为 `384 torch.bfloat16 torch.float32`。384 字节对应三个已处理位置的有效 K/V 元素。若修改模型精度或缓存布局，可重新核对这些边界，并用逐位置 logits 对照检查数值影响。

## Qwen4-35B-A3B 接入计划

上面的 forward 描述当前 Qwen3.8-27B 路径。[已接入 CPU 参考实现](qwen4-text.md)的 Qwen4-35B-A3B 文本主干有 40 层，每组依次执行 3 层 GDN 和 1 层 QSA。每层都用 MoE 处理 Attention 或 GDN 的输出。两种模型在以下位置需要不同的计算或状态。[Qwen3.8 配置](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json) · [Qwen4 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B#model-overview) · [Qwen4 配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)

| 位置 | Qwen3.8-27B | Qwen4-35B-A3B |
|---|---|---|
| 输入特征 | Token embedding | 第 2 层额外用当前及前两个 token ID 查 bigram、trigram embedding，再经门控和短卷积注入 |
| 每组第 4 层 | Gated Attention 读取全部可见历史 | QSA indexer 按 4 个 token 分组，选最多 512 个完整组，再计入末尾未满组的可见 token |
| 前馈计算 | 同层所有 token 共用一个 dense MLP | 每个 token 从 256 个 routed experts 中选择 8 个，加权合并输出后加上门控的 shared expert 输出 |
| Residual | 将子层输出加回输入 | Gated Residual 混合 4 路 residual stream 作为子层输入，再将一次计算的结果按门控权重写回各路 |

**精度与显存。** Qwen4 计划用官方 FP8 checkpoint 在 96 GB 单卡上做整模验收。完整 checkpoint 的张量约占 56.0 GiB，运行时还要为 KV cache、GDN 状态和临时张量预留显存。加载时按 checkpoint 配置读取量化权重和对应的 scale，保留模型指定的高精度层。若加载时将全部权重展开为 BF16，就会失去 FP8 的显存优势。[FP8 配置](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/main/config.json) · [权重索引](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/main/model.safetensors.index.json)

**数值验收。** [默认 CPU 整模](qwen4-text.md#默认批量模式)固定每行投影和递推顺序，以 Transformers 逐 token 结果为基准。实验脚本另用 `--native` 保留双方采用相同批量形状时的对照。单模块保留 BF16 权重对照，用相同输入检查中间结果。整模固定同一份 FP8 checkpoint、BF16 KV cache 和输入 token，对照 Transformers 的整段 prefill 与逐 token decode logits。另将同一 prompt 拆成多个 chunk，分别覆盖两处容易被短输入掩盖的边界。

- 在 `[A, B]` 和 `[C, D]` 之间切块。处理 `C` 时仍须构造 `[B, C]` 和 `[A, B, C]`，并延续短卷积状态。比较切块与整段计算在 `C` 位置的 logits。
- 输入 2052 个 token，再追加一个 decode token。前 2052 个位置构成 513 个完整组，超过 indexer 的 512 组预算。对照参考实现检查所选逻辑位置、尾组可见性和 logits。Paged KV Cache 的物理页大小独立于 QSA 的四 token 分组。[QSA 与 n-gram embedding 原理](https://huggingface.co/blog/qwen4#what-is-new-with-qwen4)

**性能验收。** MyVLLM 与 vLLM 使用相同的 FP8 权重和 BF16 KV cache，记录 QSA indexer 缓存精度。先比较短上下文、单请求的 decode 延迟，再增加序列长度和并发，测量吞吐与峰值显存。
