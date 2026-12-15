# Qwen4 的 QSA decoder 与首组四层

Qwen4-35B-A3B 的第 4 层（`layer_index=3`）接收前三个 GDN 层传下来的四路 residual。一次调用接收本轮的 `[T, 8192]`、本请求这一层的 indexer 状态、预留的 KV 页和从绝对位置 0 开始的文本 RoPE 表。输出仍是 `[T, 8192]`。token ID 只在前面的 PLE 层查表，QSA 层直接读取 residual。[整层入口](../../myvllm/models/qwen4_decoder.py) · [QSA 选组与分页寻址](qwen4-qsa.md)

## 为什么要等 MoE 成功才更新 indexer 长度

Attention mixer 从四路 residual 读出 `[T, 2048]`，并保留四路写门。QSA 把本轮 K/V 写入预留位置，读取选中的历史，返回 Attention 更新和待提交的尾组。更新按门写回四路。MLP mixer 从新 residual 重新读出 MoE 的输入，MoE 输出再按第二组门写回。两类 decoder 共用这两次写回的实现。[Gated Residual](qwen4-residual.md) · [MoE 路由](qwen4-moe.md)

```mermaid
sequenceDiagram
    participant C as 调用方
    participant P as PagedKVCache
    participant D as QSA decoder
    participant A as QSA Attention
    C->>P: reserve 本轮逻辑位置
    P-->>C: 本层的 CPUPageView
    C->>D: residual、state、pages、cos、sin
    D->>A: prepare 本轮 hidden
    A->>P: 写入新 K/V，读取可见位置
    A-->>D: Attention 更新、待提交尾组
    D->>D: 写回 Attention，计算并写回 MoE
    D->>D: 提交 indexer 尾组与长度
    D-->>C: 下一层的 residual
    C->>P: 正常退出 reserve
```

例如已处理 3 个 token，本轮追加第 4 个。第一组随之完整，QSA 可以把新的 group key 写到预留数组的第 0 行。若 MoE 随后抛错，旧长度仍为 3，旧尾组仍含前 3 个 token。第 0 行还不可见。分页预留遇异常回滚，重试只需覆盖本轮 group key 和 K/V 槽。提前把长度改为 4，会使 indexer 误以为第一组已经提交，与重试拿到的 3-token KV 前缀不一致。延后提交只暂存新尾组，无需复制整个前缀。这里的提交边界是一层；首组实验中，QSA 恰好位于最后一层。[状态更新](../../myvllm/models/qwen4_qsa.py) · [失败重试与请求隔离测试](../../tests/integration/test_qwen4_qsa_layer.py)

## 用第 2052 个 token 验证稀疏路径

对照固定官方 FP8 revision `96ea0a85` 的第 4 层，使用 Transformers 5.27.0 eager、固定随机种子 42 和 2053 行 BF16 residual。同分时两边都优先选较早的组。MyVLLM 每页 256 个位置，物理页顺序反转。第 2052 个 token 看到 513 个完整组，首次需要筛成 512 组。第 2053 个 token 单独 decode，还要看到自己所在的未满组。[实验脚本](../../scripts/compare_qwen4_qsa_layer.py) · [官方模型配置](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/96ea0a8503cae69ab63ba4710bce595e50d2998e/config.json)

脚本按物理地址取出每次新增的 K/V，按逻辑位置和 Transformers 的 KV 比较，同时核对完整 group keys、尾组和已提交长度。这些已提交的缓存内容在两种切法的每次调用后均逐元素相同。下表按 token 计算 residual 差值的 L2 范数与参考 residual 范数之比，对所有 token 取最大值。两种切法也直接互比，逐 token 阈值均为 2%。

| 执行方式 | 对照 Transformers 的最大绝对误差 | 对照 Transformers 的最大逐 token 相对 L2 |
|---|---:|---:|
| 整段 2053 个 token | 0 | 0% |
| 分块 3、2045、4、1 个 token | 0 | 0% |
| 最后一次单 token decode | 0 | 0% |

两种切法的整层输出之间，最大逐 token 相对 L2 为 1.64564%。表中误差衡量两条路径经过 Attention 和 MoE 后的最终 residual，不能据此单独确定某个子层的误差来源。

## 首组的状态由哪一层持有

输入 token 先查主 embedding 表，每行 2048 维。把同一行依次复制到四路作为初始 residual。之后只向下一层传 residual；token ID 随请求保留，供第 2 层 PLE 使用。每层跨 chunk 的状态则由原层续用。

| 层索引 | 当前层计算 | 同一请求下次带回的状态 |
|---|---|---|
| 0 | GDN → MoE | 第 0 层的卷积历史与 recurrent memory |
| 1 | PLE → GDN → MoE | 第 1 层的 GDN 状态，加 PLE token 与卷积历史 |
| 2 | GDN → MoE | 第 2 层的卷积历史与 recurrent memory |
| 3 | QSA → MoE | 第 3 层的 indexer 状态与该层分页 K/V |

首组实验从 checkpoint 读取实际 token embedding。两边各自把本层输出传给下一层，在每层出口比较 residual。这样后续层保留前面传下来的误差。15 个输入含重复片段和 EOS，也与 PLE 实验命中的表行一致。长上下文的选组边界由上面的 2053-token 实验覆盖。[首组对照脚本](../../scripts/compare_qwen4_first_group.py) · [GDN 整层与 PLE](qwen4-gdn-decoder.md)

### 四层串联的实测差异

用同一 FP8 revision、Transformers 5.27.0 eager 和 4 个 CPU 线程复测。先用 `--native` 复现原生批量算子的行为。整段 `[15]` 和分块 `[1, 1, 3, 1, 2, 6, 1]` 分别与参考实现采用相同切法。两种计划的四个出口相对 L2 都为 0，每层 top-8 专家集合变化数也为 0。相同入口的逐层重算结果一致，无需替换路由。

另一项检查固定实现，改变切块。MyVLLM 与 Transformers 的组末最大逐 token 相对 L2 **各为 10.4774%**。脚本同时给出 `matched_plan_passed=True` 和 `whole_vs_chunks_passed=False`，因第二项超过 2% 而返回非零。该结果只覆盖这组输入。整模对照见[逐 token logits](qwen4-text.md)。

#### 固定每次计算的行数

用上面两种切法，只比较 MyVLLM 各层出口。表中每行取 15 个位置中最大的相对 L2，路由变化数统计 top-8 专家集合不同的位置个数。默认批量模式与 `--tokenwise` 的结果相同。

| 层号从 0 开始 | 原生相对 L2 | 原生路由变化数 | 默认相对 L2 | 默认路由变化数 |
|---|---:|---:|---:|---:|
| 0 | 5.7168% | 1 | 0 | 0 |
| 1 | 5.8590% | 3 | 0 | 0 |
| 2 | 7.0482% | 3 | 0 | 0 |
| 3 | 10.4774% | 4 | 0 | 0 |

原生算子改变矩阵行数时，BF16 投影的舍入可能发生变化。诊断时对第 0 层的 `attn_hyper_connection.input_mix_weight_up` 注册 forward hook，按逻辑位置拼接输出后与整段比较，已有 14 个元素不同。再对 `mlp.experts` 注册 forward pre-hook，比较输入的专家 ID 集合，位置 2 首次换了专家。门控分数靠近 top-8 边界时，很小的差异也能改变参与加权的专家。

[首组脚本](../../scripts/compare_qwen4_first_group.py)默认在 MyVLLM 一侧保留块内专家分组，参考侧固定为 Transformers 逐 token 追加。这样每个位置都有唯一的参考值。两种切法都要对照这个参考，每层要求 top-8 集合相同、逐行相对 L2 不超过 2%。两次 MyVLLM 执行之间再逐元素比较每层 residual 和按路由顺序排列的专家 ID，任一不同都报错。实测四层均为 0，两个通过标志均为 True。加 `--tokenwise` 后每个 decoder 也只处理一行，可独立检查专家分组是否改变结果。[默认批量模式与整模实测](qwen4-text.md#默认批量模式)

`--native` 保留原生算子的同切法对照和跨切法 2% 检查，`--trace-router` 在这条路径上另做单层诊断。以下保留早期调整 [GDN 分块求解](qwen4-gdn-decoder.md)、[Attention 舍入](qwen4-qsa.md)和 [MoE 行顺序](qwen4-moe.md)之前的数据。

#### 调整前的四层实验

表中是每个出口的最大逐 token 相对 L2。“相同入口”让 MyVLLM 从 Transformers 的本层输入冷启动，独立重算该层。最后一行统计整段串联时，有多少 token 的 top-8 专家集合不同，忽略集合内的顺序。

| 对照 Transformers | 第 1 层 GDN | 第 2 层 PLE + GDN | 第 3 层 GDN | 第 4 层 QSA |
|---|---:|---:|---:|---:|
| 整段串联 | 0.252% | 4.406% | 10.031% | 11.746% |
| 分块串联 | 0.175% | 4.507% | 8.107% | 11.299% |
| 相同入口，逐层整段重算 | 0.252% | 4.665% | 0.096% | 4.566% |
| 整段串联中 top-8 集合不同的 token 数（共 15 个） | 0 | 1 | 2 | 4 |

top-8 路由有离散的选择边界。哪怕两个分数很接近，第 8 名和第 9 名交换也会改变参与加权的专家。相同入口重算后，第 3 层的最大误差从 10.031% 降至 0.096%，说明这一层的上游输入差异影响很大。第 2、4 层即使拿到同一输入，仍各有 1 个 token 的 top-8 集合不同。

为检验路由对误差的贡献，脚本用相同入口和全新状态再次运行这两层，只在 routed experts 入口替换为 Transformers 的专家 ID 和路由权重。第 2 层的误差从 4.665% 降到 **0.124%**，第 4 层从 4.566% 降到 **0.441%**。这说明路由决策及其权重放大了这组样本的偏差。下面沿这两个位置检查 router 输入和第 8、9 名的分数差。验收只使用两边各自算出的自然路由。

对同一个实现比较整段与分块，最后一层的最大逐 token 相对 L2 在 MyVLLM 是 13.340%，在 Transformers 是 10.477%。因此必须同时记录参考实现自身对切块的敏感度。这组真实 embedding 对照超出了单层实验沿用的 2% 阈值，首组保留为待验收。脚本输出两种切法及路由统计后返回非零。整模 logits 和生成质量仍需单独验证。

#### 调整前同一层入口为什么会选到不同的专家

“同一层入口”固定的是 decoder 开始时的四路 residual。router 实际读取的是 Attention 写回后、经过 MLP mixer 的 2048 维 hidden。为了区分两者，在同一条 15-token 整段输入上，分别记录两个实现自然产生的 hidden 和 logits，再交换 hidden 重跑两个 router。对第 2、4 层，无论输入取自哪边，全部 15 行的 logits、专家 ID 和归一化路由权重都逐元素相同。[追踪实现](../../scripts/qwen4_router_trace.py) · [MoE 路由](../../myvllm/models/qwen4_moe.py)

两处出现分歧的位置均从 0 计数。从开头到该位置，Attention mixer 的输入 residual、读出的 hidden 和四路写门逐元素相同。第一个观测到差异的边界在 Attention 写回后。下表的相对 L2 只计算发生分歧的那一行，最后两列使用进入 softmax 前的 BF16 logits。

| 层与 token | 写回后 residual 相对 L2 | router 输入相对 L2 | MyVLLM 第 8 / 9 名分数 | Transformers 第 8 / 9 名分数 |
|---|---:|---:|---|---|
| 第 2 层，位置 10，ID 29 | 0.00396% | 0.08005% | −4.34375 / −4.34375 | −4.34375 / −4.34375 |
| 第 4 层，位置 1，ID 13 | 0.14637% | 0.34322% | −4.46875 / −4.46875 | −4.46875 / −4.5 |

第 2 层已有 6 个专家分数更高，剩余 2 个名额由专家 12、109、222 并列竞争。两边都选了 12，MyVLLM 还选了 109，Transformers 选了 222。两边这一整行 logits 存在差异，边界处这三个分数却都相同。只看第 8 名的分数会漏掉这次换人。

第 4 层同样剩 2 个名额。专家 186 的 logit 在 MyVLLM 为 −4.46875，与 41、238 并列。在 Transformers 为 −4.5，低一个 BF16 间隔。两个实现都选了 238，另一个位置分别给了 186 和 41。路由先计算 BF16 logits，再用 FP32 做 softmax。已经相等的 logits 经过同一次 softmax 依然相等。

最后单独把这两行各自的 router hidden 和同一份 checkpoint 权重转成 FP32，重算线性投影。在第 2 层，两边的第 8、9 名变为 12、222。在第 4 层，两边的第 8、9 名为 41、186。两处的完整 top-8 集合在 FP32 投影下也分别一致。这个观测只覆盖这两行的 router 投影。上表和四层验收均使用原有 BF16 路由，差异最早出现在哪个 Attention 算子内部仍需单独检查。

## 复现

`MODEL_DIR` 指向含官方配置、权重分片及其索引的 checkpoint。真实权重实验使用 CPU 和 Transformers 5.27.0，参考包路径见[整模环境](qwen4-text.md#数值验收)。第一条测试使用小尺寸 checkpoint，注入 MoE 错误后更换输入重试，并检查相邻请求的输出。

```bash
python -m unittest tests.integration.test_qwen4_qsa_layer -v
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m scripts.compare_qwen4_qsa_layer "$MODEL_DIR" --layer 3
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m scripts.compare_qwen4_first_group "$MODEL_DIR"
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m scripts.compare_qwen4_first_group "$MODEL_DIR" --tokenwise
# 原生算子的跨切块检查预期返回非零
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m scripts.compare_qwen4_first_group "$MODEL_DIR" --trace-router
```
