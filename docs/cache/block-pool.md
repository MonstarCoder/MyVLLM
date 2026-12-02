# Paged KV Cache 的分配、寻址与回收

请求 A 的前 4 个位置恰好占满一块。如果紧邻的物理块已经分给 B，第 5 个位置可以写到哪里？BlockPool 给 A 分配另一块，将它的编号追加到 A 的 block table。A 的 token 在逻辑上依然连续，早先的 K/V 保持原位。执行后端默认建立固定大小的 KV 池。BlockPool 管理地址，full attention 按地址写入和读取 K/V。显式启用 contiguous KV cache 可以对照同一输入的 logits。[块管理实现](../../myvllm/cache/block_pool.py) · [连续存储的复制成本](../models/model-forward.md#27b-模型每个-token-的-kv-占多少空间)

## 一个位置对应哪个槽位

用 3 个物理块，每块 4 个 token 槽位。块号从 0 开始。设请求内的逻辑位置为 p，块大小为 S。先用 `divmod(p, S)` 得到逻辑块序号和块内偏移，再查该请求的 block table 得到物理块号。将两个物理维度展平，得到 `slot = physical_block * S + offset`。slot 的单位是 token 槽位。各 full attention 层用相同的 slot 定位各自的 K 和 V，字节地址还取决于张量布局与 dtype。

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
from myvllm.cache.block_pool import BlockPool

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

第一次打印 `(0, 2) (1,) 0`，对应图中的状态。A 从 3 个 token 增长到 4 个时用掉末块的空槽，增长到 5 个时才申请新块。第二次打印 `(0, 2) 5`：A 结束后，C 复用归还的两块，B 的位置 1 仍映射到 slot 5。release 会移除请求表。独占块随即归还；有其他请求或前缀快照持有的完整块，在最后一个引用释放后归还。重复释放同一请求也只归还一次。这个例子显式查询 slot，生成路径只向分配器索取本轮新增的块号。

## 容量不足时怎样重试

每个请求保存两项信息：按逻辑顺序排列的块号，以及已预留的 token 数。后者既界定最后一块的有效范围，也用来核对下一次 append 的起点。池用 FIFO 队列管理空闲块，申请从队首取，归还到队尾。块分配器只返回本轮新增块号，原有映射继续有效。

一次追加先算出新总长度需要的块数 `ceil((position + num_tokens) / block_size)`，减去请求现有块数，再与空闲块数比较。例如 A 已有 3 个 token，B 占一块，池中只剩一块。A 想一次追加 6 个 token，总长 9，需要 3 块，已有 1 块，还差 2 块。append 会在分配前抛出 `MemoryError`。A 仍有 3 个有效位置，池中仍有一块空闲，B 的映射也保持有效。释放 B 后即可用相同 position 和 num_tokens 重试。容量足够时，池把新块追加到请求表。显式调用 append 的调用者还会得到新 token 的 slot mapping。如果构造映射或后续模型执行失败，预留会撤销。

这里的容量检查以单次 append 为单位。执行模型时，执行后端将同批请求的预留保留到本轮提交，具体顺序见下文。[现有请求状态的提交边界](../engine/engine-step.md#两条请求怎样共享预算并提交状态)

```bash
python -m unittest discover -s tests -p test_block_pool.py -v
```

测试逐项核对长度 3、4、5 的边界、跨多个非连续物理块的一次追加、容量不足后的重试、请求回收以及越过有效长度的访问。[对应测试](../../tests/unit/test_block_pool.py)

## 一次 forward 怎样读写物理块

以图中的 A 为例。执行位置 4 的 token 前，已经写好的前缀长度是 4。块表从 `[0]` 变为 `[0, 2]`。各 full attention 层共用这份地址信息，各自持有独立的 K、V 缓冲区。逻辑位置 4 写入块 2 的首槽。查询历史仍需要读取旧 K/V，额外开辟临时张量、把旧 K/V 复制到一起的开销可以省去。[分页实现](../../myvllm/cache/paged_kv.py) · [模型调用点](../../myvllm/models/qwen_text.py)

**CUDA 路径。** 每层 K 和 V 的形状都是 `[block 数, block size, KV heads, head_dim]`。每个请求有一份设备上的 int32 block table，跨块时只传新增块号。表的容量按需成倍扩展，只有扩容才搬移已有的块号。每个 chunk 为所有层准备一次追加前的有效长度。每层把新 Q/K/V、持久 KV、块表和长度交给 `flash_attn_with_kvcache`。一次 API 调用完成新 K/V 的原位写入和按块读取，直接处理 GQA 及 causal attention。多 token chunk 采用右下对齐的 causal mask，比如已有 4 个 token，本轮两个 query 分别能看到逻辑位置 0–4 和 0–5。[FlashAttention-2 接口](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3/flash_attn/flash_attn_interface.py#L1444-L1518)

vLLM V1 的 FlashAttention 后端同样将物理 KV、块表和长度直接交给 attention。在 v0.10.2 中，写入由独立的 cache 操作完成，MyVLLM 的单请求 forward 采用 FlashAttention-2 的合并入口。多请求共用投影，分页 attention 按请求切片读取各自的块表。[vLLM V1 后端](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/attention/backends/flash_attn.py#L445-L501)

**CPU 数值路径。** 相邻物理块合并为一个连续区间，新增 K/V 按区间直接写入。首次 prefill 已有新 K/V 投影可直接计算 causal attention。单 token decode 的历史和新槽若物理相邻，一次 attention 即可读取整个区间；同一 KV head 的多个 query head 共用这段 K/V。物理块被其他请求隔开时，各区间分别计算 attention。若两个区间的 softmax 分母分别为 `Z₁`、`Z₂`，整体输出就是两段归一化输出按 `Z₁/(Z₁+Z₂)`、`Z₂/(Z₁+Z₂)` 加权之和。代码用 kernel 返回的 log-sum-exp 在 FP32 中合并，避免还原大指数。多 token 续写只对本轮新 token 做 causal attention，整个历史对每个新 query 都可见。固定 BF16 权重和投影使用相同 dtype；CPU autocast 对照时，读出的区间按 query dtype 计算。[分段计算与合并](../../myvllm/cache/paged_kv.py)

### 同批后一个请求失败时

假设 A 已有 3 个 token，追加位置 3、4。写入涉及旧块的空槽和一块新分配的物理块。若 B 随后因容量不足或模型计算异常而失败，执行后端按分配的逆序撤销本批预留。A 的有效长度恢复为 3，新块归还到空闲队列头部。位置 3、4 的字节可以留在内存中，已提交的地址范围只允许读取位置 0–2。重试时先写新值，再读取本轮的可见前缀。这样只需恢复块表和长度，旧前缀中的 K/V 始终有效。GDN 和 RNG 的更新与请求进度一样，要等整批计算成功才提交。[预留与撤销](../../myvllm/cache/block_pool.py) · [批次执行](../../myvllm/runner.py)

### 复现分页路径与数值对照

离线入口默认选择 Paged KV Cache，有 CUDA 时选择 CUDA，也可用 `--device cpu` 或 `--device cuda` 指定。块数默认由两个上限共同决定：

- **单请求实际可能处理的位置数**为 `prompt 长度 + max_new_tokens − 1`。生成最后一个输出 token 后请求即结束，它无需再进入模型。将该长度按块大小向上取整。独立构建 runner 可传 `max_cache_tokens` 作为容量上限。多请求共享池，每个活跃请求的末块都要单独取整。
- **内存预算**除以一块的字节数，再向下取整。一块在 27B BF16 上占 `block size × 64 KiB`。CUDA 读取加载权重后的空闲显存，预留设备总显存的 10% 给执行临时量。这是容量估算，实际峰值还随负载变化。CPU 采用可用物理页估算值的一半，未提供 token 上限时再限制为 256 MiB。显式 `--kv-blocks N` 可以指定池容量。[容量计算](../../myvllm/cache/paged_kv.py) · [每 token 字节数推导](../models/model-forward.md#27b-模型每个-token-的-kv-占多少空间)

CPU 默认块大小 16。CUDA 采用 FlashAttention-2 的分页接口，块大小必须是 256 的倍数，默认 256。运行 CUDA 路径需预先安装与设备匹配的 CUDA PyTorch 和支持该架构的 FlashAttention-2，例如按上游说明构建 `flash-attn==2.8.3`。项目目标 checkpoint 使用 BF16。[上游安装说明](https://github.com/Dao-AILab/flash-attention/tree/v2.8.3#installation-and-features)

```bash
python -m myvllm.generate "$MODEL_DIR" 'The capital of France is' --max-new-tokens 2 --token-budget 3
python -m myvllm.generate "$MODEL_DIR" 'The capital of France is' --kv-cache contiguous
python -m unittest discover -s tests -p test_paged_kv.py -v
```

第一条命令在 CPU 上将 5 个 prompt token 分成 3、2 两段，接着处理一个 decode 输入，得到 ` Paris.`（含前导空格）。自动测试用块大小 4 构造被另一请求隔开的物理块，逐位置比较 FP32 整行 logits（atol=2e-5，rtol=2e-4），覆盖跨块续写、回收、脏尾槽重试和请求隔离。CUDA 条件测试使用块大小 256，在长度 255、258、259 处比较 attention 输出，同时逐元素核对新增物理槽位的 K/V 和另一请求物理块的哨兵值。无 CUDA 时该项跳过，仍可运行块表与 kernel 参数的接口测试。[模型集成测试](../../tests/integration/test_paged_kv.py)

在 27B BF16 权重上，把固定 token `[760, 6511, 314, 9338, 369, 11751]` 按 3、1、1、1 分块，两条路径共享权重，分页配置用 2 块、每块 4 个槽。CPU 上各位置整行 logits 的最大绝对差依次为 0、0.140625、0.09765625、0.125、0.125、0.125。6 个位置的 greedy ID 全部一致，依次为 2614、314、279、369、11751、13。[权重 revision 与环境](../models/cpu-model.md#实测记录)

### 单层 decode 的测量边界

以下脚本使用 BF16、24 个 Q heads、4 个 KV heads、head dimension 256，向 4,095 个历史位置追加 1 个 token。contiguous 基线执行拼接、GQA 展开、scores 和 softmax，单 token 可见全部历史。分页路径写入尾槽，直接对连续物理区间运行 attention。两者共用输入，比较输出后交替运行，预热 5 次，报告后续 30 次的中位数。计时覆盖一次 KV 写入与 attention，投影、调度、GDN 和采样另计。[可运行脚本](../../benchmarks/bench_cpu_kv.py)

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python benchmarks/bench_cpu_kv.py
```

Intel Xeon Silver 4216、PyTorch 2.15.0+cpu、4 个线程下，contiguous 为 28.323 ms，分页为 2.088 ms。这组数据同时包含 KV 布局和 attention 算子的变化，仅覆盖单个连续物理区间。CUDA 真机数值验证、prefill/decode 耗时以及与 vLLM 的同卡对测仍待完成。
