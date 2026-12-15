# Prefix Caching

本章跟踪 Qwen3.8 的 GDN 槽位。Qwen4 还需保留 PLE 的历史和 QSA 索引，见[前缀恢复](../models/qwen4-drafts.md#前缀恢复)。

两个请求都以同一组 token 开头。第二个请求可以从哪个位置开始 forward？在 Qwen 的混合模型中，恢复点必须同时具备两项数据：所有 full attention 层到该位置的 KV blocks，以及所有 GDN 层在同一位置的 conv history 和 recurrent memory。位置是下一个输入 token 的零基下标。[KV 寻址](block-pool.md) · [GDN 槽位](gdn-state-pool.md)

## 从共享前缀到独立后缀

假设 block size 为 2，每 4 个 token 建一个 checkpoint。A 先输入 `[1, 2, 3, 4, 5]`，B 随后输入 `[1, 2, 3, 4, 9]`。

1. A 算完前 4 个 token，KV 在两个完整物理块中，GDN 槽位保存处理完 token 4 时的状态。整批成功后，缓存条目持有这两个块和该槽位的引用。A 继续执行时用另一个目的槽更新 GDN，所以已发布的快照保持只读。
2. B 首次进入调度时，引擎按 token ID 计算 block hash。每个 SHA-256 都纳入前一个 block 的摘要和本块按小端 int64 编码的 token ID。第一个摘要还区分模型执行精度；缓存归单个 runner 和固定权重所有。相同的后缀块出现在不同上文时会得到不同的键。
3. B 从最长候选边界往回查找。命中位置 4 时，B 的块表指向 A 的两个物理块，首次 GDN 更新读取同一个快照。只需复制块号、持有张量引用。B 把 token 9 的 KV 写入自己的新块，把新 GDN 状态写入自己的目的槽。采样使用 B 自己的参数和 RNG。
4. Engine 只向本轮预算扣除实际执行的 token 数。B 成功后把 computed 设为 `起始位置 + 新执行 token 数`，本例为 5。B 的输出分布来自自己的后缀。[前缀索引](../../myvllm/cache/prefix.py) · [调度](../../myvllm/engine/scheduler.py) · [后端](../../myvllm/runner.py)

## 哪些 token 能跳过

- **部分命中。** 若前 6 个 token 一样、快照间隔为 4，最长可用边界是 4，B 从位置 4 开始执行。
- **完整 prompt 相同。** 采样需要末位置的 logits。缓存持有 KV 和 GDN 状态，候选边界至多为 `len(prompt) - 1`。若 prompt 长度恰为 8、间隔为 4，即便位置 8 有快照，最多也只能跳过前 4 个 token。
- **到达顺序。** 首次调度只查已经提交的快照。同一冷批内同时开始的两个请求可能都需要计算前缀。请求运行途中，其已经提交的边界即可供后来请求复用。只从 prefill 发布 checkpoint。
- **生命周期。** 缓存按 LRU 淘汰。达到条目上限时先淘汰最久未使用的快照；新写入的 KV 块不足时，也会淘汰缓存引用。活跃请求继续持有它们正在读取的块与槽。最后一个引用释放后，物理资源才能回池。若活跃请求已经占满 KV 池，仍会报告容量不足。若恢复块表或模型执行遇到设备 OOM，先撤销本次绑定或本批写入，再淘汰一个快照、释放空闲 GDN 槽的张量并重试。每次重试消耗一个缓存条目，全部淘汰后仍不足则向调用方报告 OOM。
- **失败与重试。** 若整批 forward 或采样失败，本轮不会发布新快照，已有只读前缀仍可重试或取消。一次可选的快照插入遇到主机内存不足时，已成功计算的请求结果仍可提交。

## 控制快照成本

`TorchRunner(model, prefix_cache_entries=2, prefix_interval=256)` 开启共享，沿用默认的 Paged KV Cache。多个请求应使用同一个 Engine。默认条目数为 0，适合只执行一个 prompt。间隔的单位是 token，应为 KV block size 的正整数倍，省略时取一个块。启用后每个 prefill chunk 在下一个 checkpoint 边界或预算耗尽处结束，避免跨过需要保存的 GDN 状态。

27B 每份完整 GDN 状态约占 146.8 MiB。发布只读快照可以省去复制，但持有快照会延迟槽位回收。较密的快照也会把冷 prefill 切成更多次 forward。KV 块跨请求共享；相邻快照共享一条主机块号链，发布新快照时只登记新增块号。命中时才展开一次完整块表。条目数和间隔需要结合内存预算与前缀长度分布设置。[状态容量推导](gdn-state-pool.md)

## 复现实测

```bash
python -m unittest tests.integration.test_prefix_cache -v
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 python benchmarks/bench_prefix_cache.py "$MODEL_DIR"
```

在 Qwen3.8-27B BF16、PyTorch 2.15.0+cpu、16 个线程上，两条 prompt 长度均为 5，共享前 4 个 token。block size 为 2、token budget 为 4，两组都使用同一权重和 greedy 采样。计数器记录模型真正收到的位置和输入长度，每个请求只生成一个 token。[权重与环境](../models/cpu-model.md#实测记录) · [测量脚本](../../benchmarks/bench_prefix_cache.py)

| 配置 | A 实算 prefill token | B 实算 prefill token | A / B 输出 ID |
|---|---:|---:|---|
| 关闭缓存 | 5 | 5 | 11751 / 279 |
| 2 个条目，间隔 4 | 5 | 1 | 11751 / 279 |

本次命中省去 4 个模型输入位置。这个计数衡量省下的工作量。GPU 端到端耗时和吞吐仍需同卡实测。小模型测试还比较了分叉后各位置的 logits、seeded decode、淘汰、取消、失败重试及有效长度。[回归测试](../../tests/integration/test_prefix_cache.py)
