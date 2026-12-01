# 从 logits 选出下一个 token

## 为什么模型前向之后还需要 Sampler

假设 prompt 是「我想喝一杯」，教学用的小词表只有「茶」「咖啡」「水」三个 token。模型处理完 prompt 后，`lm_head(hidden[-1])` 输出形状为 `[vocab_size]` 的一行 logits。每个位置给出一个候选的分数。而下一轮 decode 需要一个具体的 token ID，才能查 embedding、接着计算。如果这轮选了「茶」，下一轮模型看到的上下文就是「我想喝一杯茶」。所以即使两次生成只在第一步选了不同的 token，后续每一步的分布也可能不同。

Sampler 在这两个步骤之间执行请求指定的选择策略。greedy 请求总取最高分；随机请求可以在模型认为合理的几个续写中按概率选一个。把策略放在独立模块，同一批请求就能复用模型权重、分别设置参数。要验证过滤是否正确，也只需给 Sampler 一行已知 logits。Engine 收到选中的 ID 后，再判断 EOS 和输出长度。下表中的数值是教学示例。[执行接口](../../myvllm/engine/core.py) · [采样实现](../../myvllm/sampling/sampler.py)

## 用同一组 logits 看三个参数

假设「茶」「咖啡」「水」的 logits 分别为 `ln(6)`、`ln(3)`、`ln(1)`。在 temperature 为 1 时，softmax 将它们变成比例 6∶3∶1，即 60%、30%、10%。

### temperature 控制候选之间的概率差距

对正的 temperature（记为 T），先把每个 logit 除以 T，再做 softmax。对这个例子，相当于把三个候选的权重分别算成 `6 ** (1/T)`、`3 ** (1/T)` 和 `1 ** (1/T)`，最后除以权重之和。下面关闭 top-k 和 top-p 过滤。

| temperature | 茶 | 咖啡 | 水 |
|---|---:|---:|---:|
| 0（greedy） | 100% | 0% | 0% |
| 0.5 | 78.3% | 19.6% | 2.2% |
| 1 | 60% | 30% | 10% |
| 2 | 47.3% | 33.4% | 19.3% |

为什么降温会让结果更集中？在 T=1 时，「茶」被选中的概率是「咖啡」的 2 倍；T=0.5 时，权重变成 36∶9∶1，两者的概率比变成 4 倍。正的 T 保留原始分数排名。MyVLLM 把 T=0 单独处理为 `argmax`，直接返回最高分 ID，跳过除法、softmax 和随机抽样。

### top-k 限制候选数量

固定 T=1，设置 `top_k=2`。排名最高的「茶」「咖啡」进入候选集，「水」的抽取概率变为 0。再按剩余权重抽一个 token，「茶」的概率是 6/9 ≈ 66.7%，「咖啡」是 3/9 ≈ 33.3%。每一步依然只输出一个 token。在 MyVLLM 中，k=1 走 greedy，k=0 或 −1 关闭这个过滤器。

### top-p 用累计概率确定候选数量

top-p 也称 nucleus sampling。从概率最高的候选开始依次累加，第一次达到或超过 p 就停止，保留截至那个位置的所有候选，再按它们的相对权重抽样。T=1、关闭 top-k、`top_p=0.75` 时，「茶」占 60%，加上「咖啡」达到 90%，因此这两个都保留。若只把 T 改为 0.5，「茶」一项就占约 78.3%，这一步只能抽到「茶」。同一个 p 会随分布的集中程度保留不同数量的候选。p=1 关闭该过滤器。

### 两种过滤同时启用时

回到 T=1，设置 `top_k=2, top_p=0.65`。top-k 先留下「茶」「咖啡」，此时「茶」在剩余候选里占 66.7%，单独就达到了 65% 的阈值，因此必选「茶」。如果关闭 top-k，只用同样的 top-p，原分布中「茶」占 60%，还要把「咖啡」留下。判断 top-p 时，分母取决于前一步有哪些候选。

### 候选有三个，为什么只返回一个 token？

仍以「茶」「咖啡」「水」的最终概率 60%、30%、10% 为例。可以把一次随机抽样理解为在 `[0, 1)` 内均匀取一个数：茶占 `[0, 0.6)`，咖啡占 `[0.6, 0.9)`，水占 `[0.9, 1)`。若取到 0.73，这轮就选「咖啡」。每个数恰好落入一个区间，落入每段的概率等于这段的长度。

MyVLLM 的随机路径在 `Sampler.sample()` 内调用 `torch.multinomial(weights, 1, generator=generator)`。第二个参数指定只抽一个索引，Sampler 将它映射回 token ID 并直接返回。调用方拿这个 ID 继续 decode。每条序列整段最多输出几个 token，由请求的 `max_new_tokens` 控制。[Sampler 实现](../../myvllm/sampling/sampler.py) · [请求结束条件](../../myvllm/engine/core.py)

## 如何调用

命令行接收文本。省略采样参数时沿用 greedy，与已有生成示例一致。下面的例子启用随机采样，其中 `MODEL_DIR` 指向包含权重和 tokenizer 的 checkpoint 目录。

```bash
python -m myvllm.generate "$MODEL_DIR" 'The capital of France is' \
  --max-new-tokens 2 --temperature 0.8 --top-k 40 --top-p 0.9 --seed 7
```

Python 调用可以直接传 token ID。假设 `engine` 是已经装配好的 Engine，下面两个请求可以共用同一个模型，各自使用自己的参数。

```python
from myvllm import SamplingParams

greedy_id = engine.add_request([760, 6511], max_new_tokens=4)
params = SamplingParams(temperature=0.8, top_k=40, top_p=0.9, seed=7)
random_id = engine.add_request([760, 6511], max_new_tokens=4, sampling_params=params)
while engine.has_requests:
    for event in engine.step():
        print(event.request_id, event.token_id, event.finished)
```

| 参数 | 默认值 | 语义 |
|---|---:|---|
| temperature | 0 | 有限非负数。0 直接取 argmax；正值对 logits 做 temperature scaling。 |
| top_k | 0 | 0 或 -1 关闭；正整数最多保留 k 个候选，超过词表大小时保留全部。1 等价于 greedy。 |
| top_p | 1 | 范围 (0, 1]。保留按概率降序排列、累计概率首次达到阈值的最短前缀。1 关闭过滤。 |
| seed | None | 可指定从 0 到 2⁶³−1 的整数；省略时为随机请求初始化独立的 RNG。 |

请求参数采用 vLLM 常用的 temperature、top-k、top-p 语义。MyVLLM 默认使用 greedy，CLI 和 Python API 显式指定的采样参数生效；模型目录中的 generation_config 目前只用于读取 EOS。Transformers 的生成 API 则用 do_sample 区分 greedy 与随机采样。[vLLM SamplingParams](https://docs.vllm.ai/en/latest/api/vllm/sampling_params/) · [Transformers GenerationConfig](https://huggingface.co/docs/transformers/en/main_classes/text_generation)

## 一行 logits 如何变成 token ID

Qwen3.8-27B 的 lm_head 输出 248320 项，tokenizer 定义的连续 ID 为 0 到 248076。CLI 初始化执行后端时传入包含 added tokens 的 `len(tokenizer)`。采样前，后端只把前 248077 项交给 Sampler，EOS 等有效 special token 仍在候选范围内。这样每个候选 ID 都有对应的 tokenizer 词条，完整 logits 也可用于数值对照。[文本生成入口](../../myvllm/generate.py)

1. 输入是一维浮点 Tensor，索引就是 token ID。负无穷表示屏蔽候选，至少需要一个有限分数；含 NaN、正无穷或全被屏蔽的行会报错。greedy 直接取 argmax，同分时选最小的 ID。
2. 启用过滤时，按原始分数稳定降序排序，top-k 保留前 k 项。同分时保持 token ID 的原顺序。对原始分数排序能避免极高 temperature 把不同分数舍入到同一个值，改变候选集合。
3. 随机路径使用 (logit − max) / temperature。减去共同常数保留 softmax 分布。先减再除能保留两个较大近邻分数的差值。若两个有限极值相减溢出，且 temperature 大于 1，则只对这些项先分别缩小两个数再相减。temperature 越低，分布越集中。在保留的候选上计算 softmax，top-p 因此使用 top-k 之后重新归一化的概率。
4. 对 top-p，只有**排在当前候选前面**的候选已经达到阈值，才将当前权重置零。torch.multinomial 按剩余权重抽取一个索引；经过排序时还要通过索引表映射回原始 token ID。[实现](../../myvllm/sampling/sampler.py) · [参数校验](../../myvllm/sampling/params.py)

当前实现是单行 logits 的正确性基线。greedy 只需扫描词表一次。启用 top-p 或有效的 top-k 时采用完整的稳定排序，便于检查累计概率和同分边界，排序成本随词表大小 V 约为 O(V log V)。

## GPU 上的批量采样

以 vLLM v0.10.2 的 V1 Sampler 为例。普通自回归 decode 中，设本轮需要采样的序列数为 B，词表大小为 V，logits 的形状为 `[B, V]`。每行带有自己的采样参数，返回的 token ID 形状为 `[B, 1]`。例如两条序列都得到上面的 60%、30%、10%，第一条用 greedy，第二条用随机采样，这轮完全可能分别得到「茶」和「咖啡」。[vLLM 批量输出](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/sample/sampler.py#L105-L115)

| 批次中的请求策略 | 这个版本怎样选出每行的 token |
|---|---|
| 全部 greedy | 对处理后的 logits 沿词表维取 `argmax` 并提前返回。softmax 保持分数排名，因此选最高分时可以省去它。 |
| 全部随机采样 | 按行应用 temperature 和启用的过滤器，从各行的候选分布抽取一个 ID。 |
| 两种策略混合 | 计算 greedy 和随机采样两组结果，再用 `torch.where` 按每行的 temperature 选用对应的 ID。 |

一次前向可以服务采样策略不同的请求。策略决定这一行最终采用哪个 ID，batch 大小决定一共返回多少行。[vLLM 分支与混合批次处理](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/sample/sampler.py#L124-L175)

### 为什么随机路径最后也可以用 argmax？

vLLM 这个版本的一条原生路径会给每个候选独立生成一个指数随机数 `eᵢ ~ Exp(1)`，计算 `argmaxᵢ(pᵢ / eᵢ)`。这里的 `pᵢ` 是过滤后候选的概率。每次抽样都会生成新的随机数，所以同一行概率可以选出不同的 ID。各候选的除法可以并行，最后沿词表维取一个索引。这段实现的工程动机是避开该版本直接调用 `torch.multinomial` 时产生的 CPU–GPU 同步。[vLLM 原生随机采样](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/sample/ops/topk_topp_sampler.py#L182-L202)

为什么这样仍按原概率抽样？对每个正权重候选，把 `eᵢ / pᵢ` 看作等待时间，它服从速率为 `pᵢ` 的指数分布。取等待时间最短的候选，等价于取 `pᵢ / eᵢ` 最大的候选。独立指数变量中，第 i 项最先到达的概率为 `pᵢ / Σpⱼ`。因此在 6∶3∶1 的例子中，「咖啡」有 30% 的机会胜出。

下面用 PyTorch 在同一组固定权重上独立抽取 10 万次。每行模拟一次抽样，打印的三个频率应接近 0.6、0.3、0.1。可以在已安装模型依赖的环境中直接运行。

```python
import torch

weights = torch.tensor([6., 3., 1.])
rng = torch.Generator().manual_seed(7)
noise = torch.empty(100_000, 3).exponential_(generator=rng)
ids = (weights / noise).argmax(dim=1)
print(torch.bincount(ids, minlength=3) / ids.numel())
```

### 怎样验证未来的 GPU Sampler？

MyVLLM 当前的单行 Sampler 提供正确性基线。验证 GPU 批量实现时，可先将相同的固定 logits 分别送入两条路径。greedy 逐行核对 token ID，覆盖最高分并列的情况。随机采样先检查过滤后的候选集合和权重，再从**同一行**反复抽样，确认被屏蔽的 ID 从未出现，其余 ID 的频率接近预期。用固定 logits 可以避免后续上下文随生成结果改变，进而干扰分布对照。不同算法即使用同一个 seed，也可能消耗不同的随机数并产生不同的 token 序列。[MyVLLM 采样测试](../../tests/unit/test_sampler.py) · [vLLM 对不同采样路径统计等价性的说明](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/sample/ops/topk_topp_sampler.py#L204-L220)

## RNG 和请求状态怎样配合

SamplingParams 随 Request 进入调度器，再随 BatchItem 传给 runner。中间 prefill chunk 的 sample 标记为假，跳过 lm_head 和采样；结束 prefill 或执行 decode 时才需要选 token。参考实现为每个随机请求在第一次抽样时初始化一个 `torch.Generator`。直接调用 Sampler.sample 时，带 seed 的随机策略需要显式传入已经初始化的 generator，连续抽样复用同一个实例。后续 step 使用该请求已提交的 RNG 状态副本，整批执行成功后与 KV/GDN 状态一起提交；请求结束时一并释放。这样同批另一个请求执行失败，重试不会悄悄跳过一次已提交请求的随机数。未指定 seed 且首次抽样就失败时，重试会重新初始化 RNG。[执行后端](../../myvllm/runner.py) · [调度器](../../myvllm/engine/scheduler.py)

固定 seed 可以重放相同 logits、实现和运行环境下的抽样序列。改变模型精度、后端或 PyTorch 版本时，logits 或随机算法可能变化。EOS 由 Engine 在选出 token 后检查；EOS 也计入输出 token 数。

## 怎样验证

从仓库根目录、安装模型依赖的 Python 环境运行：

```bash
python -m unittest discover -s tests -v
```

[Sampler 单元测试](../../tests/unit/test_sampler.py) 直接检查传入 multinomial 的权重及索引映射，覆盖刚好达到 top-p 阈值、同分和屏蔽候选等边界。[CPU 集成测试](../../tests/integration/test_generation.py) 用真实的小尺寸模型交错执行不同策略，并在抽样后注入同批失败，以单独运行的 seeded 序列核对重试结果。[请求测试](../../tests/unit/test_engine.py) 检查 EOS 和长度上限触发的结束事件。

在 [Qwen3.8-27B 实测配置](../models/cpu-model.md#实测记录) 上运行本页的 CLI 命令，seed 7 输出 ` Paris.`（含前导空格）。同一 prompt 的 greedy 输出也是 ` Paris.`。过滤是否正确可以通过上面的候选概率测试单独验证。
