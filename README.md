<h1><img src="assets/myvllm-logo.png" alt="" width="88" height="88" align="absmiddle"> MyVLLM</h1>

MyVLLM 是面向 **Qwen3.8-27B 纯文本生成**的推理引擎，以 GPU 为主要推理与性能优化目标。当前可运行的 CPU 参考实现用于验证模型和生成结果。Qwen3.8-27B 权重使用 BF16，Gated DeltaNet（GDN）的 recurrent state 按模型配置使用 FP32。[模型配置](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)

**Qwen4-35B-A3B** 已接入单进程 CPU 文本推理，支持官方 FP8 权重、离线生成、终端对话和 HTTP 服务。CPU 默认模式已通过短序列及 2053 行跨切块对照。GPU 验收与 Expert Parallelism（EP）单独跟踪。[加载、运行与限制](docs/models/qwen4-text.md) · [两种模型的 forward 差异](docs/models/model-forward.md#qwen4-35b-a3b-接入计划)

## 开发入口

首次阅读可从[模型加载到文本生成的完整调用链](docs/engine/architecture.md#从-cli-启动到生成文本)开始，再从[文档目录](docs/README.md)进入各模块。运行 `python -m unittest discover -s tests -v` 验证请求调度。关键改动的文档要求见[开发约定](AGENTS.md)。

| 从哪里开始 | 目录与职责 |
|---|---|
| 跟踪一次生成 | [生成入口](myvllm/generate.py) → [请求与调度](myvllm/engine/) → [模型执行](myvllm/runner.py) |
| 阅读推理实现 | [模型与权重](myvllm/models/) · [KV 与 GDN 缓存](myvllm/cache/) · [采样](myvllm/sampling/) |
| 验证结果 | [单元测试](tests/unit/) · [模型集成测试](tests/integration/) · [与 Transformers 对照](scripts/compare_cpu_logits.py) |
| 测量性能 | [推理与缓存基准](benchmarks/) |

## 功能清单

已勾选的功能附有对应的测试或实验结果。

### 模型与生成

- [x] **文本模型与权重加载** — 从官方 checkpoint 加载文本主干，用同一组输入 token 对照 Transformers 的 prefill logits，记录数值误差。[27B 实测](docs/models/cpu-model.md#实测记录)
- [x] **增量 decode** — 同一序列逐 token 解码与整段重算对齐，覆盖gated attention 和 GDN 的 conv state、recurrent state更新。[分块与整段对齐测试](tests/integration/test_generation.py)
- [ ] **Qwen4-35B-A3B 纯文本推理** — 加载官方 FP8 checkpoint 的文本主干，接入 GDN、Qwen Sparse Attention（QSA）、n-gram embedding、Gated Residual 和 MoE。用相同权重和 token 对照 Transformers 的整段 prefill、Chunked Prefill 和逐 token decode logits，记录数值误差。覆盖 n-gram 跨块以及 QSA 需要筛选历史分组的输入。[接入与验收说明](docs/models/model-forward.md#qwen4-35b-a3b-接入计划)
  - [x] **Gated Residual 模块** — 用官方 FP8 checkpoint 中保留的 BF16 权重，对照两类子层的读写门及最终 output mixer。[原理与实测](docs/models/qwen4-residual.md)
  - [x] **BF16 MoE 单层对照** — 用真实权重验证 top-8 路由、routed experts 合并及 shared expert 门控。[原理与实测](docs/models/qwen4-moe.md)
  - [x] **FP8 MoE 权重加载** — 按 128 × 128 分块读取专家权重与 scale，保留 router 和 shared expert 的 BF16 精度。验证第 0 层反量化后的输出。[权重布局与实测](docs/models/qwen4-moe.md#fp8-权重怎样还原为矩阵)
  - [x] **QSA indexer 单层对照** — 检查完整组选取、尾组可见性和跨 chunk 续算，逐 query 对照逻辑 token 位置。[选组原理与实测](docs/models/qwen4-qsa.md)
  - [x] **QSA 分页 Attention 单层对照** — 按逻辑位置从物理页读取 K/V，验证整段、跨筛选边界的分块及单 token decode 输出。[映射与数值误差](docs/models/qwen4-qsa.md#主-attention-如何读取分页-kv)
  - [x] **PLE 单层对照** — 按 bigram 和 trigram 查分片 embedding，验证跨 chunk 的哈希、短卷积状态与四路 residual 输出。[原理与实测](docs/models/qwen4-ple.md)
  - [x] **GDN decoder 整层对照** — 串联可选 PLE、GDN、两次 Gated Residual 读写和 MoE。用第 2 层真实权重验证整段、分块输出与续算状态。[调用链与实测](docs/models/qwen4-gdn-decoder.md)
  - [x] **QSA decoder 稀疏边界对照** — 用第 4 层真实权重、2053 行固定随机 residual 跨过 513 个完整组的筛选边界，验证分页 K/V、整层输出和单 token decode。[调用链与实测](docs/models/qwen4-qsa-decoder.md)
  - [x] **CPU 文本生成入口** — 用小型 FP8 checkpoint 验证分块、单 token decode、批次失败重试、取消回收、终端对话及 HTTP 请求。[测试](tests/integration/test_qwen4_text.py) · [调用与复现](docs/models/qwen4-text.md)
  - [x] **CPU Prefix Caching** — 同步恢复整块 KV、GDN、PLE 和 QSA 索引，验证命中、分叉与淘汰。官方权重下重复请求的预填充从 17 行降到 1 行。[恢复与实测](docs/models/qwen4-drafts.md#前缀恢复)
  - [x] **CPU n-gram 投机解码** — 主干一次验证多个候选，覆盖部分接受、纠错、EOS 与失败重试。[验证与状态回滚](docs/models/qwen4-drafts.md#主干验证)
  - [x] **CPU Native MTP** — 加载官方草稿层，对照四路 residual 和 logits，验证多步反馈、跨块配对与热缓存输出。[计算与实测](docs/models/qwen4-drafts.md#四路输入如何生成草稿)
  - [x] **CPU 原生算子同切法对照** — 官方 FP8 权重下，15 行短输入及 2052 行预填加单步解码的 logits 与同切法 Transformers 一致，覆盖 n-gram 跨块和 QSA 首次筛选。[原生对照](docs/models/qwen4-text.md#原生批量算子对照)
  - [x] **CPU 可选逐行模式** — `--qwen4-tokenwise` 保留按块调度和整批回滚。15 个真实输入 token 下，首组四层跨切块 residual 和专家 ID 一致，40 层 logits 在三种切法下均与 Transformers 逐 token 参考一致。[用法与实测](docs/models/qwen4-text.md#逐行模式)
  - [x] **CPU 默认模式整模跨切块对照** — 40 层官方 FP8 权重，15 行三种切法和 2053 行两种切法均与 Transformers 逐 token 参考完全一致。每种长序列切法的 20 组 QSA 位置集合全部匹配。[实测与复现](docs/models/qwen4-text.md#实测记录)
  - [x] **默认模式首组四层数值对照** — 固定 BF16 投影和 GDN 递推顺序，保留块内专家分组。15 个 token 的整段和分块结果逐元素一致，四层 top-8 专家 ID 不变。原生算子的跨切块误差仍为 10.477%。[分层实测](docs/models/qwen4-qsa-decoder.md#四层串联的实测差异) · [批量计算](docs/models/qwen4-text.md#默认批量模式)
- [x] **离线生成与采样** — 支持文本和 token ID 输入；验证 greedy、temperature、top-k、top-p，以及 EOS 和最大输出长度。[Sampler 原理与复现](docs/engine/sampling.md)

### 缓存

- [x] **Paged KV Cache** — 默认使用固定 block pool，按请求的 block table 定位 K/V。离线生成自动估算块数，`--kv-blocks` 可覆盖容量。在 block 边界及其前后各一个 token 的位置，对照 contiguous KV cache 验证输出。[块分配、模型读写与 logits 验证](docs/cache/block-pool.md)
- [x] **GDN State Pool** — 两个请求交错解码时分别与独立运行对齐；结束或取消后，复用槽位的新请求与从空状态启动的结果一致。[槽位生命周期与数值验证](docs/cache/gdn-state-pool.md)
- [x] **Prefix Caching** — 对混合模型按 block hash 查找共享前缀，从 KV 和 GDN 快照都有效的位置恢复。验证共享前缀后分叉、部分命中和淘汰，记录实际省去的 prefill token 数。[前缀恢复与 27B 实测](docs/cache/prefix-caching.md)

### 调度与执行

- [x] **Continuous Batching** — 活跃批次逐轮接纳新请求，完成的请求及时退出。回放长短请求交错到达的轨迹，核对输出、页数和槽位回收。[混合批次与 27B 实测](docs/engine/continuous-batching.md)
- [x] **Chunked Prefill** — 按每轮 token 预算推进长 prompt，中间块跳过采样；验证不同切块位置的最终 logits，并观察插入 decode 后的 token 间隔。[切块轨迹、logits 对照与 ITL 实测](docs/engine/chunked-prefill.md)
- [x] **Speculative Decoding（greedy）** — 按可配置窗口从请求历史选取最长匹配的 n-gram，提议后续 token，由 Qwen3.8 一次前向验证整段草稿。覆盖无草稿、全部接受、部分接受、首个即拒绝、EOS 和输出长度上限。逐 token 对照普通 greedy 解码，并验证 KV、GDN 的 conv state 与 recurrent state 都恢复到已确认且实际执行过的 token 边界。[验证、回滚与 27B 回放](docs/engine/speculative-decoding.md)
- [x] **Native MTP** — 加载 Qwen3.8-27B checkpoint 的 `mtp.*` 参数，使用目标模型的 hidden states 和已选 token 生成候选。先对齐单步草稿 logits，再验证多步提议与拒绝后的续算。复用 greedy 验证与状态回滚路径。[计算原理、logits 与边界实测](docs/engine/native-mtp.md) · [官方权重索引](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/model.safetensors.index.json)
- [x] **DFlash2 Block Drafting** — 接入与 Qwen3.8-27B 配套的独立草稿模型，按其配置采集目标层的 hidden states，并并行提议一块候选。覆盖部分接受后下一块的特征与缓存位置对齐，逐 token 对照普通 greedy 输出。[块提议、回滚与实测](docs/engine/dflash2.md) · [草稿模型配置](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2/blob/main/config.json)
- [ ] **PagedAttention 与 GDN kernels** — 验证 CUDA 分页 FlashAttention 后端，接入优化的 GDN kernel。对照现有 PyTorch 路径验证 attention 和 GDN 的数值误差，分别测量 prefill 和 decode 的 kernel 耗时。[后端实现与 GPU 验收入口](docs/models/cuda-kernels.md)
- [ ] **Decode CUDA Graph（已接入，待 GPU 验收）** — 普通单 token decode 支持分段重放。验收覆盖不同 batch 桶、eager 回退、填充行的状态隔离和开关前后的 decode 耗时。[分段捕获、填充隔离与测量入口](docs/engine/decode-cuda-graph.md)
- [ ] **Prefill CUDA Graph（后续支持）** — 计划按本轮 prefill 的总 token 数分桶，覆盖 Chunked Prefill，并对照 eager 验证输出和耗时。
- [ ] **Overlap Scheduling（已接入，待 GPU trace 验收）** — 在新请求加入、取消及结束时验证结果归属和资源回收，用 trace 检查 CPU 调度与 GPU 执行的重叠区间。[预排、失效与 trace 验收](docs/engine/overlap-scheduling.md)
- [ ] **Tensor Parallelism（TP）** — 在真实双卡上验证 TP=2 权重切分、集合通信和各 rank 的请求顺序，以 TP=1 输出为正确性参照。[双卡验收与测量入口](docs/models/tensor-parallel-generation.md#tp1-与-tp2-的同负载验收)
  - [x] **MLP 通道切分** — 两个进程从 checkpoint 加载互补分片，验证一次 all-reduce 后的层输出。[切分原理与 27B 单层对照](docs/models/tensor-parallel-mlp.md)
  - [x] **Attention head 切分** — 按 GQA 组切分 gated attention 权重和 KV heads，逐 rank 对照单层 prefill、增量 decode 输出及 KV 内容。[原理与单层验收](docs/models/tensor-parallel-attention.md)
  - [x] **GDN head 切分** — 两个 rank 分别保存本地 conv history 和 FP32 recurrent state。验证同批增量 decode、新请求 prefill 和单层输出。[切分原理与状态对照](docs/models/tensor-parallel-gdn.md)
  - [x] **整模型 TP 生成** — 离线入口支持 `--tp-size`，共享采样结果并保留 rank 本地状态。[完整调用链与 logits 对照](docs/models/tensor-parallel-generation.md)
- [ ] **Expert Parallelism（EP）** — 将 Qwen4-35B-A3B 每层的 256 个 routed experts 分布到多张 GPU。按每个 token 的 top-8 路由分发计算，将加权结果合并回原 token 位置，并计入一次 shared expert 的门控输出。在双卡上覆盖跨卡路由、某张卡本轮没有收到路由 token 和多请求批次。用相同权重和输入 token 对照 EP=1 的 prefill 与 decode logits，记录数值误差。

### 服务入口

- [x] **在线生成** — 验证 `/generate`、`/v1/models` 和 `/v1/chat/completions`；greedy 模式下，流式拼接结果与非流式输出一致。[HTTP 协议与 27B 回放](docs/engine/http-serving.md)
- [x] **请求取消** — 客户端在 prefill 或 decode 阶段断开后，请求退出调度，其他请求继续生成，资源可被下一条请求复用。[连接断开测试](tests/integration/test_serve.py)
- [x] **交互式对话** — `python -m myvllm.chat` 使用 checkpoint 的 chat template 进行多轮文本生成。验证后续轮次、前缀命中和 `/reset` 后的首轮结果。[终端入口与复现](docs/engine/chat.md)

### 性能评测

- [ ] **可复现实验** — Qwen3.8-27B 使用 BF16 权重，Qwen4-35B-A3B 使用官方 FP8 权重。首轮对测统一使用 BF16 KV cache。MyVLLM 与 vLLM 固定相同的权重 revision、硬件、并行度、显存预算和请求回放，记录引擎版本、启动参数、预热方式和逐轮原始结果。
- [ ] **离线对测** — 单请求短入长出测逐 token 延迟，多请求长入短出测 prefill 吞吐；分别报告 MyVLLM 与 vLLM 的结果。
- [ ] **在线对测** — 在相同到达率下回放长短混合请求和共享前缀冷、热负载，比较 p95 time to first token（TTFT）、p95 inter-token latency（ITL）及完成率。[固定到达回放与指标口径](docs/benchmarks/online.md)
- [ ] **性能追平** — 在预先固定的场景中逐项验证吞吐至少达到 vLLM、延迟至多等于 vLLM。记录重复测量的波动和未达标项，独立跟踪此项与对测完成状态。
- [ ] **消融实验** — 在相同请求序列下分别开关 prefix caching 和 overlap scheduling，记录吞吐、TTFT 和显存占用的变化。
- [ ] **Speculative Decoding 消融** — 在相同请求回放和输出预算下分别测量普通 decode、n-gram、MTP、DFlash2 四种模式。记录各草稿方案的提议耗时、验证耗时与接受率，以及各模式每次目标模型前向产出的输出 token 数、单请求生成延迟、聚合吞吐和峰值显存。分别报告低并发与高并发结果。
