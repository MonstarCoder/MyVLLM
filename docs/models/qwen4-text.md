# Qwen4 单进程 CPU 文本推理

给定同一份 FP8 checkpoint 和一串 token ID，怎样让模型按请求续算，检查分块边界对 logits 的影响？这里用 Qwen4-35B-A3B 的 40 层文本主干。本章验证主干与普通采样。[前缀复用、n-gram 投机解码和可选 MTP](qwen4-drafts.md)另有实测。当前仅支持 CPU 与 Paged KV Cache，未接入视觉编码器、CUDA、TP 和 EP。

## 本地运行

官方 [FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e) 的 33 个权重分片合计约 56.03 GiB。下载前先检查目标盘剩余空间，另给分片校验、日志与系统运行留出余量。此工作区将模型及下载中的分片放在 `/root/.cache/myvllm/`。已有相同 revision 时直接复用。以下命令从仓库根目录运行，需要安装 model 依赖，服务还需 serve 依赖。

```bash
export MODEL_DIR=/root/.cache/myvllm/Qwen4-35B-A3B-FP8/96ea0a8503cae69ab63ba4710bce595e50d2998e
df -h /root/.cache/myvllm
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python -m myvllm.generate "$MODEL_DIR" 'The capital of France is' --device cpu --prefill-chunk-size 2 --max-new-tokens 2
printf 'Reply with the capital of France only.\n/exit\n' | python -m myvllm.chat "$MODEL_DIR" --device cpu --max-new-tokens 3
```

本次实测离线生成输出 ` Paris.`，终端对话回答 `Paris`。HTTP 入口另用小型 checkpoint 验证。

[入口选择](../../myvllm/checkpoint.py)读取 `text_config.model_type`。当值为 `qwen4_moe_text` 时优先从 `tokenizer-compat/` 读取 tokenizer 和对话模板，缺少该目录时使用 checkpoint 根目录。停止 ID 取自根目录的 `generation_config.json`。采样前截去 LM head 中超出 tokenizer 词表的填充行。交互式对话每轮重新渲染历史。HTTP 使用同一套加载逻辑，运行 `python -m myvllm.serve "$MODEL_DIR" --device cpu`，默认模型名为 `Qwen4-35B-A3B`。[HTTP 接口](../engine/http-serving.md)

## 一次请求经过哪些状态

以输入 `[7, 13, 5]`、每块最多 2 个 token、最多生成 2 个 token 为例。表中位置从 0 开始，假设首个生成结果不是 EOS。引擎总共要给这个请求预留 4 个计算位置。最后生成的 token 无须再送入模型。

| 轮次 | 位置与输入 | PLE 保留的两个 ID | 每层 QSA 已提交的历史 | 采样 |
|---|---|---|---|---|
| 首块 | 0、1，输入 7、13 | 7、13 | 尾组 2 行 | 跳过 |
| 末块 | 2，输入 5 | 13、5 | 尾组 3 行 | 从最后一行得到 X |
| decode | 3，输入 X | 5、X | 首组完整，尾组为空 | 得到 Y，释放请求 |

1. [Engine](../../myvllm/engine/core.py)决定本轮请求、逻辑起点与输入。每条请求分别进入 [Qwen4Runner](../../myvllm/qwen4_runner.py)。同一调度批次共享页池，CPU 逐请求执行。每个请求都有独立的状态、KV 块表和采样随机数生成器。续算要求层数及状态类型与模型匹配。若缺少 GDN 状态，需要拒绝续算，否则会丢失这层的历史。
2. [Qwen4Text](../../myvllm/models/qwen4_text.py)将 T 个 token 的 embedding 复制成四路，得到 `[T, 8192]` residual。纯文本的三个位置轴相同，所有 QSA 层共用按绝对位置生成的 RoPE 表。每组前三层保留各自的 [GDN](qwen4-gdn-decoder.md) 卷积尾部和 FP32 memory。第 2 层还保留 [PLE](qwen4-ple.md) 的 ID 及卷积历史。末块因此能查到 bigram `[13, 5]` 和 trigram `[7, 13, 5]`。
3. 每组第四层把新 K/V 写入预留的 BF16 页。[QSA](qwen4-qsa.md) 的完整组 key 用 FP32 存储，尾组投影保留 BF16。已提交的完整组只读，新组写到原长度之后。容量不足时扩容并复制有效前缀，容量够用时只复制可变的尾组。若直接覆盖原尾组，另一请求随后失败，重试就会从错误的组边界开始。
4. 每层通过 [Gated Residual](qwen4-residual.md) 写回两次，分别注入 GDN 或 QSA 更新和 [MoE](qwen4-moe.md) 输出。FP8 专家按需反量化到 BF16，PLE 只转换命中行。输出 mixer 把四路合为 `[T, 2048]`。普通生成只对需要采样的末行运行 LM head。数值实验投影全部行。
5. 整批采样成功后才更新请求字典。若第二条请求在 LM head 抛错，退出整批分页预留会回滚块表。首条请求也保留旧的 GDN、PLE、QSA 长度和随机数状态，重试会覆盖未提交槽。结束或取消后释放全部请求状态及页。

## 默认批量模式

同一行使用相同权重时，矩阵乘法的累加顺序仍可能随输入行数变化。一处 BF16 舍入差异就可能让第 8 和第 9 名专家交换位置。即使两套实现分别用相同切法得到一致结果，改动调度预算仍可能改变生成文本。[首组诊断](qwen4-qsa-decoder.md#四层串联的实测差异)

默认路径以 Transformers 冷启动一行、随后每次追加一行的结果为基准。调度器仍按块预留 KV、更新请求和采样。[模型加载器](../../myvllm/models/qwen4_text.py)只为当前模型选择计算方式，沿用原权重和 scale，不修改全局 PyTorch 后端。

1. [BF16 线性投影](../../myvllm/models/qwen4_linear.py)将输入 `[T, K]` 按行读取，每次让同一份 `[N, K]` 权重处理 `[1, K]`，拼成 `[T, N]`。这覆盖 Gated Residual、PLE、Attention、router、shared expert 和 LM head。多行 LM head 只用于对照实验。
2. [GDN](qwen4-gdn-decoder.md#整模怎样固定递推顺序)只在冷启动第一个位置执行补零求解。其余位置按顺序递推 FP32 memory。每行用相同形状完成整个 GDN 步骤，继续传递卷积历史和新 memory。旧前缀保持不变，失败后可从原位置重试。
3. [QSA](qwen4-qsa.md#状态如何跨轮使用)按块写 K/V。计算位置 i 的注意力时，只给该行可见的键和值，固定矩阵宽度。例如已有 5 行，本轮追加 3 行，`pages.span(1, 1)` 让第二行看到前缀 5 行、刚写入的第 1 行和自己。若此时抛错，整块撤销，下次从位置 5 开始。
4. [MoE](../../myvllm/models/qwen4_moe.py)沿用按专家分组的路由结果。[FP8 投影](../../myvllm/models/qwen4_fp8.py)先把命中的矩阵反量化一次，再依次处理分给它的行。一个专家在同一层同一块命中 3 行时，gate、up、down 共还原 3 个矩阵。逐 token 调用整个 decoder 则需还原 9 个矩阵。

在 4 个 CPU 线程上，用下文相同的 15 个 token 和权重，给前四层每个 `FP8Expert` 挂 forward pre-hook 计数。一次调用代表该专家的三次矩阵反量化。表中不包含 shared expert。默认模式减少重复反量化，逐行投影及逐 query Attention 增加了调用次数和拼接开销。这里没有把调用次数换算为吞吐收益。

| 计划 | 默认模式各层专家调用次数 | 默认合计 | 逐行模式合计 |
|---|---|---:|---:|
| 15 | 50、42、35、37 | 164 | 480 |
| 1、1、3、1、2、6、1 | 96、84、81、76 | 337 | 480 |

## 逐行模式

排查块内分组和状态问题时，可给 `generate`、`chat` 或 `serve` 加 `--qwen4-tokenwise`。此选项仅适用于 Qwen4 CPU。每层对每行单独运行整个 decoder，调度器仍按块预留和回滚，末块仍只采样一次。把调度器的 prefill 上限设为 1 则无法检验同一预留内多行续算和失败回滚。

```bash
python -m myvllm.generate "$MODEL_DIR" 'The capital of France is' --device cpu --prefill-chunk-size 2 --max-new-tokens 2 --qwen4-tokenwise
```

本次逐行模式离线输出 ` Paris.`。下方 `--tokenwise` 整模命令覆盖三种短序列切法，15 行 logits 与逐 token 参考的最大绝对误差均为 0。[集成测试](../../tests/integration/test_qwen4_text.py)在最后一层注入块内错误，检查回滚与重试。还用小型 checkpoint 比较跨稀疏边界、分页不连续时的 K/V、组索引、GDN、PLE、hidden 和 logits，并检查每个命中专家的投影在一个块内只反量化一次。

## 数值验收

本工作区的 `.venv` 使用 Transformers 5.22.1。整模对照使用含 `qwen4_moe` 的 Transformers 5.27.0 eager。这里仅对对照命令使用单独的参考包。已安装对应版本时可省略 `REF` 和 `PYTHONPATH`。

```bash
python -m unittest tests.integration.test_qwen4_text -v
REF=/root/.cache/myvllm/qwen4-experiment/ref
PYTHONPATH="$REF" python -m scripts.compare_qwen4_first_group "$MODEL_DIR"
PYTHONPATH="$REF" python -m scripts.compare_qwen4_first_group "$MODEL_DIR" --tokenwise
PYTHONPATH="$REF" python -m scripts.compare_qwen4_logits "$MODEL_DIR"
PYTHONPATH="$REF" python -m scripts.compare_qwen4_logits "$MODEL_DIR" --tokenwise
PYTHONPATH="$REF" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python -m scripts.compare_qwen4_logits "$MODEL_DIR" --sparse
```

[首组脚本](../../scripts/compare_qwen4_first_group.py)检查四层 residual 和 top-8 专家。[整模脚本](../../scripts/compare_qwen4_logits.py)固定权重和输入 ID，参考侧逐层加载反量化的专家。decode 也使用给定 ID，避免采样误差改变后续输入。每行相对 L2 用差值的范数除以参考范数，分母下限为 10⁻¹²。任一位置对参考误差超过 2% 即失败。默认模式还要求不同切法下全部 logits 逐元素相同。短输入另报原生 Transformers 每种切法与其逐 token 结果的差异，字段为 `hf_native_vs_single`。

长输入将同一序列重复至 2053 行。第 2052 行首次从 513 个完整组中筛选 512 个，下一行还要看到未满组里的自己。两边同分时都优先选较早位置。每种切法在这两行分别检查 10 层 QSA 的逻辑位置集合，包括填充槽。Transformers 会把 `full_attention` 归为 `indexed_attention`，因此参考侧按实际模块挂钩并以 MyVLLM 的层数校验捕获次数。

### 实测记录

CPU 为 Intel Xeon Silver 4216，PyTorch 2.15.0+cpu，权重 revision 为 `96ea0a85`，KV 使用 BF16。短序列 4 个线程，默认长序列 8 个线程。每组两边使用相同线程数。top-1 变化数比较完整 LM head 的 argmax。

| 默认模式计划 | 最大绝对误差 | 最大逐行相对 L2 | top-1 变化数 |
|---|---:|---:|---:|
| 15 | 0 | 0 | 0 |
| 13、1、1 | 0 | 0 | 0 |
| 2、11、1、1 | 0 | 0 | 0 |
| 2052、1 | 0 | 0 | 0 |
| 2051、1、1 | 0 | 0 | 0 |

长序列实测将两组 MyVLLM 计划和 Transformers 参考分别放在独立进程中运行，暂存完整 logits 和边界位置集合，按位置对齐后逐元素比较。两种计划的 `[2053, 248320]` logits 完全相同，各自对参考也完全相同。每种计划的 10 个 QSA 层各检查 2 行，20 组逻辑位置集合都与参考一致。上面的 `--sparse` 命令在同一进程中依次执行这些检查，预期打印四次 `matched_qsa_layers=10` 和一次 `matched_baseline_rows=2053`。完整参考需要逐层运行 2053 次单行计算，耗时较长。

三种短输入计划的 15 行 logits 均逐元素一致，包括位置 2 首次跨块的 trigram。按表中顺序，原生 Transformers 三种切法相对其逐 token 参考的最大逐行相对 L2 为 33.2758%、45.3805%、29.7380%。因此，默认结果与逐 token 参考一致，和原生批量参考仍有差异。实验只检查权重反量化后的 CPU 计算，未测 GPU 动态 FP8 activation。

### 原生批量算子对照

`--native` 让实验脚本恢复原生矩阵形状和 GDN 分块求解，Transformers 按相同切法运行。此参数仅供数值实验。

```bash
PYTHONPATH="$REF" python -m scripts.compare_qwen4_logits "$MODEL_DIR" --native
PYTHONPATH="$REF" OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 python -m scripts.compare_qwen4_logits "$MODEL_DIR" --native --sparse
```

原生路径的三种短输入计划及 10 线程的 `[2052, 1]` 长输入各自与同切法参考逐元素一致。长输入两次筛选的 20 组位置集合全部一致。但原生路径位置 2 在整段和 `[2, 11, 1, 1]` 间的 logits 相对 L2，MyVLLM 和 Transformers 均为 **20.4702%**。这解释了默认模式为什么固定一份逐 token 参考。原生路径没有通过跨切块验收。
