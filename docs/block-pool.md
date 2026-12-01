# Paged KV Cache 的分配、寻址与回收

请求 A 的前 4 个位置恰好占满一块。如果紧邻的物理块已经分给 B，第 5 个位置可以写到哪里？BlockPool 给 A 分配另一块，将它的编号追加到 A 的 block table。A 的 token 在逻辑上依然连续，早先的 K/V 保持原位。当前实现可以独立运行，管理块号和槽位的所有权。模型前向目前仍使用 contiguous KV cache，后续再将这些地址接入 full attention。[块管理实现](../myvllm/block_pool.py) · [连续存储的复制成本](model-forward.md#27b-模型每个-token-的-kv-占多少空间)

## 一个位置对应哪个槽位

用 3 个物理块，每块 4 个 token 槽位。块号从 0 开始。设请求内的逻辑位置为 p，块大小为 S。先用 `divmod(p, S)` 得到逻辑块序号和块内偏移，再查该请求的 block table 得到物理块号。将两个物理维度展平，得到 `slot = physical_block * S + offset`。slot 的单位是 token 槽位。接入模型时，各 full attention 层可用相同的 slot 定位各自的 K 和 V，字节地址还取决于张量布局与 dtype。

```mermaid
flowchart LR
    A["请求 A · block table [0, 2]"] -->|"逻辑位置 0–3"| P0["物理块 0 · slot 0–3"]
    B["请求 B · block table [1]"] -->|"逻辑位置 0–1"| P1["物理块 1 · slot 4–7"]
    A -->|"逻辑位置 4"| P2["物理块 2 · slot 8–11"]
```

例如 A 的逻辑位置 4 对应逻辑块 1、偏移 0。A 的表在下标 1 处保存了块号 2，所以应写 slot 8。如果直接把逻辑位置 4 当成物理 slot，就会覆盖 B 的首个 token。块的尾部由同一请求独占；图中 A 仅使用块 2 的第一个槽位，后面三个留给它后续追加。

## 跟着两个请求运行一次

从仓库根目录运行以下 Python 示例。每次 append 的 position 是这批输入的起始逻辑位置，num_tokens 是本轮新输入的数量。返回的 slot mapping 按新 token 的输入顺序排列。

```python
from myvllm.block_pool import BlockPool

pool = BlockPool(num_blocks=3, block_size=4)
a, b, c = 0, 1, 2
assert pool.append(a, position=0, num_tokens=3) == (0, 1, 2)
assert pool.append(b, position=0, num_tokens=2) == (4, 5)
assert pool.append(a, position=3, num_tokens=1) == (3,)
assert pool.num_free_blocks == 1
assert pool.append(a, position=4, num_tokens=1) == (8,)
print(pool.block_table(a), pool.block_table(b), pool.num_free_blocks)

pool.release(a)
assert pool.append(c, position=0, num_tokens=6) == (0, 1, 2, 3, 8, 9)
print(pool.block_table(c), pool.slot_at(b, 1))
```

第一次打印 `(0, 2) (1,) 0`，对应图中的状态。A 从 3 个 token 增长到 4 个时用掉末块的空槽，增长到 5 个时才申请新块。第二次打印 `(0, 2) 5`：A 结束后，C 复用归还的两块，B 的位置 1 仍映射到 slot 5。release 会移除请求表，重复释放同一请求也只归还一次。以后写入 K/V 时，新请求只能读取自己已经写入的有效位置。

## 容量不足时怎样重试

每个请求保存两项信息：按逻辑顺序排列的块号，以及已预留的 token 数。后者既界定最后一块的有效范围，也用来核对下一次 append 的起点。池用 FIFO 队列管理空闲块，申请从队首取，归还到队尾。预留成功后只需为新位置生成 slot mapping；旧块号和旧位置的映射都继续有效。

一次追加先算出新总长度需要的块数 `ceil((position + num_tokens) / block_size)`，减去请求现有块数，再与空闲块数比较。例如 A 已有 3 个 token，B 占一块，池中只剩一块。A 想一次追加 6 个 token，总长 9，需要 3 块，已有 1 块，还差 2 块。append 会在分配前抛出 `MemoryError`。A 仍有 3 个有效位置，池中仍有一块空闲，B 的映射也保持有效。释放 B 后即可用相同 position 和 num_tokens 重试。容量足够时，池先查看将用到的空闲块并构造返回的 slot mapping，成功后才把块从空闲队列移到请求名下。这样即使构造映射时耗尽主机内存，也可以从原位置重试。

这里的容量检查以单次 append 为单位，调用者按同步执行顺序访问池。接入模型前向时，还需处理整批中较晚的请求失败、已预留槽位的提交与撤销，并用相同输入核对分页路径的 logits。[现有请求状态的提交边界](engine-step.md#两条请求怎样共享预算并提交状态)

```bash
python -m unittest discover -s tests -p test_block_pool.py -v
```

测试逐项核对长度 3、4、5 的边界、跨多个非连续物理块的一次追加、容量不足后的重试、请求回收以及越过有效长度的访问。[对应测试](../tests/test_block_pool.py)
