# 从 logits 选出下一个 token

模型负责计算每个 token 的分数，Sampler 负责把一行分数变成一个 token ID。这个边界让采样算法可以直接用三项小词表测试。引擎的停止条件独立生效，包括刚采到的 EOS 和请求的输出长度上限。

## 如何调用

命令行接收文本。省略采样参数时沿用 greedy，与已有生成示例一致。下面的例子启用随机采样，使用与 CPU 模型章节相同的模型目录。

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

Qwen3.8-27B 的 lm_head 输出 248320 项，tokenizer 定义的连续 ID 为 0 到 248076。CLI 将包含 added tokens 的 `len(tokenizer)` 传给 CPURunner。runner 在采样前切出前 248077 项，保留 EOS 等有效 special token。直接用 Python 装配文本生成时同样传入 `CPURunner(model, tokenizer_vocab_size=len(tokenizer))`。只处理模型 token ID 时，构造函数默认使用整行。完整 logits 仍可用于数值对照。

1. 输入是一维浮点 Tensor，索引就是 token ID。负无穷表示屏蔽候选，至少需要一个有限分数；含 NaN、正无穷或全被屏蔽的行会报错。greedy 直接取 argmax，同分时选最小的 ID。
2. 启用过滤时，按原始分数稳定降序排序，top-k 保留前 k 项。同分时保持 token ID 的原顺序。对原始分数排序能避免极高 temperature 把不同分数舍入到同一个值，改变候选集合。
3. 随机路径使用 (logit − max) / temperature。减去共同常数保留 softmax 分布。先减再除能保留两个较大近邻分数的差值。若两个有限极值相减溢出，且 temperature 大于 1，则只对这些项先分别缩小两个数再相减。temperature 越低，分布越集中。在保留的候选上计算 softmax，top-p 因此使用 top-k 之后重新归一化的概率。
4. 对 top-p，只有**排在当前候选前面**的候选已经达到阈值，才将当前权重置零。torch.multinomial 按剩余权重抽取一个索引；经过排序时还要通过索引表映射回原始 token ID。[实现](../myvllm/sampler.py) · [参数校验](../myvllm/sampling_params.py)

当前实现是单行 logits 的正确性基线。greedy 只需扫描词表一次。启用 top-p 或有效的 top-k 时采用完整的稳定排序，便于检查累计概率和同分边界，排序成本随词表大小 V 约为 O(V log V)。

例如，词表 ID 0、1、2 在 temperature=1 时的概率依次为 0.1、0.6、0.3。取 top_p=0.8，降序累计为 0.6、0.9、1.0，因此会保留 ID 1 和 2，实际抽取概率是 2/3 和 1/3。若改用 top_k=2、top_p=0.65，top-k 后 ID 1 的概率已达 2/3，这次只会选到 ID 1。两例的差别说明了过滤顺序为何重要。

## RNG 和请求状态怎样配合

SamplingParams 随 Request 进入调度器，再随 BatchItem 传给 runner。中间 prefill chunk 的 sample 标记为假，跳过 lm_head 和采样；结束 prefill 或执行 decode 时才需要选 token。每个随机请求第一次抽样时初始化一个 torch.Generator。直接调用 Sampler.sample 时，带 seed 的随机策略需要显式传入已经初始化的 generator，连续抽样复用同一个实例。后续 step 使用该请求已提交的 RNG 状态副本，整批执行成功后与 KV/GDN 状态一起提交；请求结束时一并释放。这样同批另一个请求执行失败，重试不会悄悄跳过一次已提交请求的随机数。未指定 seed 且首次抽样就失败时，重试会重新初始化 RNG。[执行后端](../myvllm/cpu_runner.py) · [调度器](../myvllm/scheduler.py)

固定 seed 可以重放相同 logits、实现和运行环境下的抽样序列。改变模型精度、后端或 PyTorch 版本时，logits 或随机算法可能变化。EOS 由 Engine 在选出 token 后检查；EOS 也计入输出 token 数。

## 怎样验证

从仓库根目录、安装模型依赖的 Python 环境运行：

```bash
python -m unittest discover -s tests -v
```

[Sampler 单元测试](../tests/test_sampler.py) 直接检查传入 multinomial 的权重及索引映射，覆盖刚好达到 top-p 阈值、同分和屏蔽候选等边界。[CPU 集成测试](../tests/test_cpu_model.py) 用真实的小尺寸模型交错执行不同策略，并在抽样后注入同批失败，以单独运行的 seeded 序列核对重试结果。[请求测试](../tests/test_engine.py) 检查 EOS 和长度上限触发的结束事件。

在 [Qwen3.8-27B 实测配置](cpu-model.md#实测记录) 上运行本页的 CLI 命令，seed 7 输出 ` Paris.`（含前导空格）。同一 prompt 的 greedy 输出也是 ` Paris.`。过滤是否正确可以通过上面的候选概率测试单独验证。
