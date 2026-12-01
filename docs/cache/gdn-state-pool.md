# GDN State Pool

full attention 随序列增长而追加 K/V。Gated DeltaNet（GDN）在处理完第 1 个 token 和第 4,096 个 token 后，保留的状态形状相同。它只需要最近几个投影向量和截至当前位置的 recurrent state。因此可以用一个槽位承载一个请求在所有 GDN 层的状态，把槽位交给下一条请求复用。[GDN 递推公式与小模型示例](../models/model-forward.md#gateddeltanet-怎样跨过-chunk-边界)

## 一个槽位多大

一个槽位按模型层号索引。full attention 层的入口为空，GDN 层各保存两块张量。从 Qwen3.8-27B 的 BF16 文本配置可以算出每一项的大小。[固定 revision 的模型配置](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/config.json)

| 张量 | 27B 单个 GDN 层的形状 | dtype | 用途 |
|---|---|---|---|
| conv history | [10,240, 3]（10,240 个通道，3 个历史位置） | BF16 | 4 个位置的 causal convolution 需要保留最后 3 个原始投影。 |
| recurrent memory | [48, 128, 128] | FP32 | 每个 value head 保存一张 key 到 value 的状态矩阵。 |

conv 通道数为 `2 × 16 × 128 + 48 × 128 = 10,240`。合计 48 个 GDN 层，一个完整槽位需 `48 × (10,240 × 3 × 2 + 48 × 128 × 128 × 4) = 146.8125 MiB`。输入越长，固定槽位的尺寸仍然相同。CPU autocast 对照时，history 跟随当轮卷积输入窗口的 dtype。

## 沿一次 decode 看读写和提交

池保存活跃请求到已提交槽位的映射和一个空闲槽位栈。分配单位是一次整模型的 GDN 状态。首次需要某个槽位时，模型直接将该层算出的 history 和 memory 放入空入口。首次处理多 token chunk 时，整段递推也共用一个可写 memory，已有源状态时另行分配目的缓冲以保护源状态。复用时将新 history 写入目标缓冲，递推的衰减与更新直接写入目标 memory。[状态池](../../myvllm/cache/gdn_pool.py) · [模型写入](../../myvllm/models/qwen_text.py)

假设 A 和 B 已经各完成一次 prefill，分别持有槽位 0、1。下一轮两者一起 decode，空闲栈起初为空。

| 动作 | A | B | 何时可以复用旧槽 |
|---|---|---|---|
| 执行 A | 读 0，写 2 | 1 仍有效 | 0 仍是已提交状态 |
| 执行 B | 2 待提交 | 读 1，写 3 | 0 和 1 都要保留 |
| 整批成功 | 当前状态变为 2 | 当前状态变为 3 | 0、1 回到空闲栈 |
| 若 B 执行失败 | 从 0 重试 | 从 1 重试 | 2、3 回到空闲栈 |

GDN 的更新会覆盖整张 recurrent memory。若 A 原位写入 0，随后 B 抛错，A 的逻辑位置还在上一轮，但 0 中的数据已经前进了一步。因此每个在算的请求暂借一个目的槽，成功时只切换引用，无需复制整份已提交状态。稳定处理单请求会轮换两个槽；A 个已持有状态的请求中有 B 个进入本轮时，最多需要 A+B 个槽（若另有首次执行的请求，它们各需一个目的槽）。池按需增长，保留达到过的槽位以供复用，规划设备内存时需要计入这部分高水位和模型临时量。[整批执行与回滚](../../myvllm/runner.py)

### 带有旧值的槽位为什么安全

刚提交一个新请求时，没有可读的源状态。首个 chunk 从零 conv history 和零 recurrent memory 起步。每个 GDN 层完整写入目的槽位的两份状态。如果正在续写，则从该请求自己的已提交状态读取历史，第一次衰减就把整个结果写进目的 memory。这两种情况都允许 release 只回收所有权，省掉释放时对整块数据清零。即使有一层在失败前已经写过，重试仍按同样的规则覆盖。

EOS 和输出长度上限会触发释放。同步调用方也可在两次 step 之间调用 `engine.cancel_request(id)`，成功移除请求时返回 `True`，重复取消或 ID 不存在时返回 `False`。尚未执行的请求可以直接移除；已执行的请求同时释放 KV、GDN 和采样状态。客户端断开连接由后续服务层处理。[Engine 生命周期](../../myvllm/engine/core.py)

## 复现隔离、重试和复用

```bash
python -m unittest discover -s tests -p test_gdn_state.py -k gdn -v
python -m unittest discover -s tests -p test_engine.py -k cancel -v
```

测试让 A、B 交错解码，每轮对照相同输入从头计算得到的 logits、history 和 memory。A 正常结束或被取消后，测试让 C 复用 A 的实际张量地址，并与从空状态运行 C 的结果比较。失败用例让 A 先更新一个已经用过的目的槽，再由同批另一请求触发异常，逐元素确认 A 原有状态有效，换一组 token 重试后仍与整段重算对齐。[模型与状态测试](../../tests/integration/test_gdn_state.py) · [取消边界](../../tests/unit/test_engine.py)

## 单层实测

```bash
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 python benchmarks/bench_gdn_state.py "$MODEL_DIR"
```

在 Intel Xeon Silver 4216、PyTorch 2.15.0+cpu 上，用上述 revision 的第一个 GDN 层，固定输入为 token 760 经过 embedding 和该层 input RMSNorm 的结果，连续执行单 token decode。基线沿用按轮返回新状态的 forward，池化路径包含槽位申请和提交。两个实现交替执行，预热 5 轮，取后续 30 轮中位数。单层基线为 10.033 ms，池化为 9.343 ms。35 轮内池化路径只使用两对 history/memory 缓冲区，逐轮的层输出和两份状态与基线逐元素相等。计时覆盖 GDN 投影、卷积与递推；GPU 端到端吞吐需另行测量。[测量脚本](../../benchmarks/bench_gdn_state.py)
