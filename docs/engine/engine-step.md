# 逐步运行一次推理循环

给定三个输入 token，每轮最多处理两个，生成两个输出。需要几轮模型执行？要回答这个问题，先分清两个计数。请求的 `computed` 表示已经作为模型**输入**处理的 token 数，`generated` 表示已经作为**输出**交给调用方的 token 数。采样出一个新 token 的瞬间，它还没有进入下一轮前向。位置从 0 开始。

## 运行这个例子

在仓库根目录运行下面的 Python 代码。执行后端用“末 token 加一”生成确定的返回值，使每个结果的来源都能用手核算。真实模型会在同一接口从 logits 采样。Python 包直接放在仓库根目录，可以直接运行本例。

```python
from myvllm import Engine

class TraceRunner:
    def execute(self, batch):
        for item in batch:
            print(item.phase.value, item.position, item.token_ids, item.sample)
        return {item.request_id: item.token_ids[-1] + 1 for item in batch if item.sample}

engine = Engine(TraceRunner(), token_budget=2)
engine.add_request([3, 4, 5], max_new_tokens=2)
while engine.has_requests:
    print(engine.step())
```

预期轨迹如下。最后一个布尔值表示当前位置是否需要采样。

```text
prefill 0 (3, 4) False
[]
prefill 2 (5,) True
[TokenEvent(request_id=0, token_id=6, finished=False)]
decode 3 (6,) True
[TokenEvent(request_id=0, token_id=7, finished=True)]
```

## 三轮中各发生了什么

```mermaid
flowchart TD
    A["接收 prompt：3、4、5"] --> B["Prefill · 位置 0、1<br/>输入 3、4"]
    B -->|"prompt 尚有 token 5，跳过采样"| C["Prefill · 位置 2<br/>输入 5"]
    C -->|"采样得到 6，作为下一轮输入"| D["Decode · 位置 3<br/>输入 6"]
    D -->|"采样得到 7，达到输出上限"| E["请求结束<br/>输出序列：6、7"]
```

| 轮次 | 为什么选择这段输入 | 完成后的状态 |
|---|---|---|
| 1 | prompt 尚有三个 token，本轮预算为二。调度器从位置 0 取出 3、4。此时 prompt 还有已知的后续输入 5，在这里采样会提前生成。 | computed=2，generated=0。返回空列表，请求仍然活跃。 |
| 2 | 从位置 2 取出 5。现在整个 prompt 都进入了计算，末位置的 logits 可用于生成第一个新 token 6。 | computed=3，generated=1，last_token=6。 |
| 3 | 请求进入 decode。输入是刚生成的 6，它的逻辑位置等于 computed，即 3。用这一位置的输出采样得到 7。 | computed=4，generated=2。达到输出上限，最后一个事件携带 finished=True，请求退出。 |

[调度器](../../myvllm/engine/scheduler.py)从预算里扣除本轮实际送入模型的 token 数。一条请求用完预算时，同轮停止组批；若仍有余额，可继续接纳后续请求的 prefill 或 decode。[引擎](../../myvllm/engine/core.py)只在收到本轮执行结果后增加 computed。若在“分配预算”和“执行完成”两个地方各加一次，第二轮就会跳过位置 2。这也是将组批设计为只读操作的原因。

## 自己验证两种边界

1. 把 `token_budget` 改为 3。第一轮即可得到 token 6，整次生成缩短为两轮，decode 的起始位置仍然是 3。改变切块策略应保留逻辑位置。
2. 给 Engine 增加 `eos_ids=[6]`。第二轮会产生结束事件，不再调度位置 3。终止条件应在输出产生后检查。

从根目录运行 `python -m unittest discover -s tests -v`。[控制流测试](../../tests/unit/test_engine.py)逐轮断言输入、位置、采样和结束事件，并检查交错到达的请求与 EOS。真实 logits 的数值验证见 [CPU 参考实现与数值验证](../models/cpu-model.md)。

## 两条请求怎样共享预算并提交状态

沿用上面的 TraceRunner。A 的 prompt 是 `[1, 2]`，B 的 prompt 是 `[3, 4]`，两条请求都只生成一个 token。每轮预算为 3，按初始到达顺序组批。以下示例可接在本页第一个代码块后运行。

```python
engine = Engine(TraceRunner(), token_budget=3)
a = engine.add_request([1, 2], max_new_tokens=1)
b = engine.add_request([3, 4], max_new_tokens=1)

assert [(e.request_id, e.token_id, e.finished) for e in engine.step()] == [(a, 3, True)]
assert [(e.request_id, e.token_id, e.finished) for e in engine.step()] == [(b, 5, True)]
assert not engine.has_requests
```

| 轮次 | 本轮输入、起始位置和 sample 标记 | Engine 成功处理结果后的状态 |
|---|---|---|
| 1 | A 取 `[1, 2]`，起点 0，sample=True。剩余一个 token 的预算给 B，取 `[3]`，起点 0，sample=False。 | A 收到 token 3，达到上限并结束。B 的 computed 从 0 变成 1，generated 仍为 0。 |
| 2 | B 从位置 1 取 `[4]`，sample=True。 | B 收到 token 5 并结束。 |

第一轮有两个 batch 条目，却只有一个输出事件。实际执行模型时，B 的 token 3 也已经更新它的逐层状态。第二轮必须从位置 1 接着计算。组批时的 `request_id` 贯穿执行和提交，因此可以把返回的 3 正确交给 A。[调度器](../../myvllm/engine/scheduler.py) · [双请求测试](../../tests/unit/test_engine.py)

**如果同批后一个请求出错。** 在参考后端中，先把各请求的新位置、KV/GDN 状态和随机数生成器暂存在本轮的更新表。已有随机请求在 RNG 副本上采样。若 B 在执行中抛错，后端还没提交更新表，Engine 也没收到结果，A 可以从已提交的位置和 RNG 状态重试。整批执行成功时，后端先提交自己的状态并返回结果。Engine 随后核对结果里的请求 ID 集合，推进 computed 和 generated，并对已结束的请求调用可用的 release 钩子。两处提交分属不同对象：若后端已经返回了错误的结果集合，Engine 的校验只能保护自己的进度，无法撤销后端已做的写入。[执行与提交](../../myvllm/runner.py) · [Engine.step](../../myvllm/engine/core.py)

从根目录运行下面两组测试。第一组覆盖双请求轨迹和错误结果集合，第二组在一次采样之后让同批下一次采样失败，并将重试后的 seeded 输出与独立运行对照。第二组需要模型依赖。[失败与重试测试](../../tests/integration/test_generation.py)

```bash
python -m unittest discover -s tests -p test_engine.py -v
python -m unittest discover -s tests -p test_generation.py -v
```
