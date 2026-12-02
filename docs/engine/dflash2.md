# DFlash2 Block Drafting

DFlash2 用独立训练的草稿模型预测一个块，再由 Qwen 主模型验证。假设目标模型已经处理到位置 9，刚选出位置 10 的 token B。草稿模型用目标层在位置 0 到 9 的输出作为上下文，把 `[B, MASK, …, MASK]` 放在从 10 开始的新位置。官方 checkpoint 的块宽为 8，其中最多 7 个 MASK 对应待猜的位置。[草稿模型配置](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2/blob/50307d4c4cde6860d4eee73e2547cd786fe8e8a4/config.json)

## 为什么能一次猜一块

目标模型第 5、19、33、47、61 层（从 0 编号）的**层输出**提供不同深度的上下文特征。每个位置把五个 5120 维向量按配置顺序拼接，再经过草稿权重中的投影和 RMSNorm，得到一个 5120 维向量。五个草稿层分别把它投影成自己的 K/V。只有新确认的位置需要做这些投影。[目标层输出](../../myvllm/models/qwen_text.py) · [草稿模型](../../myvllm/models/dflash2.py)

草稿 forward 使用目标模型的 embedding 查出 B 和各个 MASK 的向量。每个草稿层通过 sliding-window attention 读取两组信息：已确认上下文的 K/V，以及当前块内各行的 K/V。块内允许双向读取，因为输入只有已知 B 和占位符。Attention 和 MLP 前后各有动态卷积，当前位置和块内前一个位置按学习到的系数混合。块首没有前一个块的卷积输入。[发布方的模型实现](https://github.com/z-lab/dflash/blob/07ebd93db9f472af339b644bb70221ad8428328a/dflash/model.py)

草稿输出的每个 MASK 行经共享 lm_head 产生词表 logits。每行保留 top-16 候选。Selector 先拿 B 作前驱，把当前行的词表分数加上前驱、当前 hidden 和候选三者的匹配分数，选出 C。下一行改用 C 作前驱。五层草稿主干对整个块只执行一次，最后这个小型选择器按位置依次决定 token。目标模型随后按因果顺序验证，仍由目标 logits 决定交付结果。[验证与采样边界](speculative-decoding.md)

## 一次部分接受怎样影响下一块

假设本轮提议 C、D，验证输入为 `[B, C, D]`。B 行确认 C，C 行把 D 改为 Y。引擎交付 C、Y，已处理的主干输入只有 B、C。Runner 取已执行批次中该请求的起始行和确认长度 2，只用 B、C 两行目标特征扩展草稿上下文。下一块从位置 12 以 Y 为 anchor。若把 D 行写进草稿上下文，下一块就会在位置 12 读到已拒绝的分支。[Runner](../../myvllm/runner.py) · [拒绝后对照整段重算测试](../../tests/integration/test_dflash2.py)

```mermaid
sequenceDiagram
    participant E as Engine
    participant R as TorchRunner
    participant T as QwenText
    participant D as DFlash2
    E->>R: 调度 anchor B 和草稿预算
    R->>D: propose（请求的上下文、位置、B）
    D-->>R: 候选 C 和 D
    R->>T: forward（B、C、D），采集配置指定的层
    T-->>R: hidden、层状态及各位置的目标特征
    R->>R: verify_greedy 确认 C，修正为 Y
    R->>D: extend_context 追加 B、C 的目标特征
    R-->>E: 交付 C 和 Y
```

每个请求独立保留最多 2047 个历史位置的草稿 K/V。窗口宽度 2048 包含 query 自身，块内较晚的行还会屏蔽更早的历史。实现先暂存更新，整批执行成功再发布。取消和结束都会释放草稿上下文。已有的共享前缀 checkpoint 只保存目标模型或 MTP 的状态，缺少 DFlash2 各层的历史 K/V，所以开启 DFlash2 的请求从 prompt 起点采集特征。普通请求继续使用已有前缀缓存。

## 复现

将 `MODEL_DIR` 指向 Qwen3.8-27B，`DRAFT_DIR` 指向上方配置对应的 DFlash2 权重目录。当前草稿验证用于 greedy 请求；每轮可用的 token 预算和剩余输出长度还会缩短草稿块。

```bash
python -m myvllm.generate "$MODEL_DIR" 'The capital of France is' \
  --draft-model "$DRAFT_DIR" --draft-method dflash2 --draft-tokens 7 --max-new-tokens 10
python -m unittest tests.integration.test_dflash2 -v
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 python benchmarks/bench_speculative.py "$MODEL_DIR" \
  --method dflash2 --draft-model "$DRAFT_DIR"
```

单块对照可将上方发布方实现的 checkout 路径设为 `DFLASH_SRC`。两套实现使用相同目标特征和相同权重，比较七个草稿位置的 logits 和 selector 选出的 token。

```bash
PYTHONPATH="$DFLASH_SRC" OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 \
  python scripts/compare_dflash2.py "$MODEL_DIR" "$DRAFT_DIR"
```

## 数值与性能实测

使用 Qwen3.8-27B BF16 目标权重（revision `37561816`）和 DFlash2 BF16 草稿权重（revision `50307d4c`）。输入 `The capital of France is`，首块 7 个位置各比较 248077 个有效词表 logits。MyVLLM 与发布方 PyTorch 实现的最大和平均绝对误差均为 0，selector 都选出 `[13, 271, 22916, 6970, 279, 6511, 314]`。此项比较共用相同的目标特征，衡量的是草稿路径。[独立对照脚本](../../scripts/compare_dflash2.py)

草稿缓存采用按请求保存的滑动窗口。该 checkpoint 的 5 层各有 8 个 KV head，每个 head 有 128 个 BF16 元素，保存一对 K/V 每个历史位置共需 20480 字节。2047 个位置约占 40 MiB。自动页池预算还为事务提交前同时存活的新旧缓冲区留出空间。当前草稿上下文采用连续张量，追加确认 K/V 和把块 K/V 接到上下文时都会复制窗口数据，长上下文与高并发的开销需要单独测量。[容量估算](../../myvllm/cache/paged_kv.py)

单请求回放使用 Intel Xeon Silver 4216、16 个线程。每条请求生成 10 个 token，计时从 prefill 交付首个 token 开始，包含随后 9 个输出的草稿、验证和状态更新。重复文本输入为 `red blue red blue red blue red blue red blue`，两种模式交替运行，预热一轮，再取三轮中位数。两种模式的 10 个输出逐 token 相同。

| 模式 | 目标 decode 调用 | 接受 / 提议 | decode 耗时中位数 |
|---|---:|---:|---:|
| 普通 greedy | 9 | — | 11.894 s |
| DFlash2，最多 7 个候选 | 2 | 7 / 7 | 5.616 s |

同配置下，`The capital of France is` 的单次回放得到相同的 10 个 token。DFlash2 只接受 20 个候选中的 4 个，目标 decode 调用从 9 次降为 5 次，但耗时从 11.914 s 增至 22.770 s。部分拒绝时，五层草稿 forward 和后来丢弃的目标行仍消耗计算。可以给上述基准追加 `--prompt 'The capital of France is'` 重复测量。GPU 吞吐和正式 vLLM 基线仍待验证。
