# 从 DecoderLayer 到下一轮的缓存

用同一个两层模型跟踪三个 token。先把 ID `[7, 13]` 作为 prefill 送入模型，再固定 ID `5` 为 decode 输入。这样可以直接将分块结果与一次送入 `[7, 13, 5]` 的结果比较。示例沿用测试的小尺寸配置，第一层为 Gated DeltaNet（GDN），第二层为 full attention。真实 checkpoint 从 `text_config.layer_types` 逐层选择对应计算。每次 forward 处理一条无 padding 序列的连续片段。[模型结构](../myvllm/qwen_text.py) · [测试配置](../tests/test_cpu_model.py)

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
3. 各层依次传递 hidden states。模型按层号另外收集新状态，下一轮把 `states[i]` 交还第 i 层。最后一层经过 final RMSNorm，得到 `[T, 32]`。需要生成时，执行后端只对末位置计算 `lm_head(hidden[-1])`，在本例中得到 96 个词表分数。这样中间 prefill chunk 可以跳过输出投影，数值测试也可以对所有位置投影并检查。[模型 forward 与 MLP](../myvllm/qwen_text.py) · [输出投影调用位置](../myvllm/cpu_runner.py)

## Full attention 怎样写入并读取 KV cache

本例有 4 个 query heads、2 个 KV heads，每个 head 为 16 维。Grouped Query Attention（GQA）让 Q head 0、1 共用 KV head 0，Q head 2、3 共用 KV head 1。这直接决定 cache 的容量。下表的 head 维都按代码中对应步骤列出。

| 关键张量 | prefill，位置 0、1 | decode，位置 2 | 这一步做了什么 |
|---|---|---|---|
| 层输入、q_proj 输出 | `[2,32] → [2,128]` | `[1,32] → [1,128]` | 每个 Q head 投影出 16 维 query 和 16 维输出 gate。 |
| Q 和 gate，刚拆分时各自的形状 | `[2,4,16]` | `[1,4,16]` | Q 做每头 RMSNorm 和 partial RoPE。gate 经 sigmoid 后逐维控制每个 Q head 的 context 分量能传给输出投影多少。 |
| 写入后保存的 K、V，各自的形状 | `[2,2,16]` | `[2,3,16]` | 三个轴为 KV heads、累计长度、head dimension。K 已归一化并应用 RoPE，V 来自 v_proj。 |
| attention scores | `[4,2,2]` | `[4,1,3]` | 临时将 K/V 扩展到 4 个 Q heads，以 `Q @ Kᵀ / sqrt(16)` 算出每个 query 对各位置的分数。 |
| context、展平、o_proj 输出 | `[2,4,16] → [2,64] → [2,32]` | `[1,4,16] → [1,64] → [1,32]` | 对可见位置做 softmax 并加权读取 V，将得到的 context 逐元素乘以 sigmoid(gate)，展平后经 o_proj 回到 H。 |

**位置和可见范围。** 本配置的 partial rotary factor 为 0.5，每个 head 的前 8 维按绝对位置旋转，后 8 维原样保留。prefill 时，位置 0 只能看键 0，位置 1 可以看键 0、1。decode 的 query 虽然是本轮第 0 行，绝对位置却是 2，因此可以看到键 0、1、2。若用本轮行号构造 causal mask，它就只会看到键 0。

**真正留到下一轮的内容。** decode 时先把当前位置旋转好的 K 和投影后的 V 追加到各自的历史张量，再为本轮计算调用 `repeat_interleave`。返回的 `AttentionState(k, v)` 使用扩展前的两个 KV heads。若把扩展到 4 头的张量存回去，本例缓存元素数会翻倍，下一轮追加 2 头的新 K/V 时也会出现形状冲突。后续 Paged KV Cache 需要保留同样的值、逻辑位置和可见范围。[GatedAttention 实现](../myvllm/qwen_text.py)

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

decay 控制旧信息保留多少，beta 控制当前 value 与预测值的差距要写入多少。循环读出的是**已写入当前 token** 的状态，随后还有按 head 的归一化、SiLU gate 和输出投影。若在 chunk 边界清空 memory，例子里从 S=0 开始，读出的值就会变成 2.5。若只清空 history，新块第一个 token 的卷积就可能改变，继而改变 q、k、v。两类遗漏的状态形状仍然可以完全合法，要用数值比较发现。[GatedDeltaNet 与 DeltaNorm](../myvllm/qwen_text.py)

## 复现两次 forward

从仓库根目录用安装了模型依赖的 Python 运行以下示例。这里直接初始化小尺寸模型，固定 decode 输入，分别检查缓存布局和分块前后的输出。测试套件另外用相同权重与 Transformers 比较。[独立数值对照的做法](cpu-model.md#怎样解读两种数值验证)

```python
import torch
from transformers import Qwen3_5TextConfig
from myvllm.qwen_text import QwenText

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
