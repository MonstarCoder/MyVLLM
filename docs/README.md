# MyVLLM 技术文档

| 章节 | 读完后可以验证的问题 |
|---|---|
| [架构与模块边界](engine/architecture.md) | 从 CLI 加载 checkpoint 到输出文本经过哪些调用？哪些对象只创建一次，哪些状态按请求释放？ |
| [HTTP 在线对测](benchmarks/online.md) | 如何固定请求到达时间，量出首个文本延迟并按真实生成 token 数计算吞吐？ |
| [HTTP 在线生成](engine/http-serving.md) | 多个连接怎样共享一个 Engine？断开后怎样回收状态？ |
| [终端多轮对话](engine/chat.md) | 第二轮怎样保留上文？重置历史与命中 Prefix Cache 怎样同时成立？ |
| [逐步运行一次推理循环](engine/engine-step.md) | 为什么一个三 token 的 prompt 可以执行两轮却只产生一个输出？多请求怎样共享预算、提交状态和重试？ |
| [Continuous Batching](engine/continuous-batching.md) | decode 与新到达的 prefill 怎样共享一轮预算和一次模型 forward？ |
| [Overlap Scheduling](engine/overlap-scheduling.md) | 下一个 token 尚未采样时，CPU 可以先准备哪些数据？取消和 EOS 怎样使计划失效？ |
| [Chunked Prefill](engine/chunked-prefill.md) | 每轮切多少 token？切块怎样影响已有请求的输出间隔和新请求的首 token 等待？ |
| [Greedy Speculative Decoding](engine/speculative-decoding.md) | 为什么验证三个草稿可以交付四个 token？拒绝后 KV 和 GDN 怎样回到同一位置？ |
| [Native MTP](engine/native-mtp.md) | 位置 p 的 hidden 配哪一个 token？猜错后怎样恢复草稿层的 KV？ |
| [DFlash2 Block Drafting](engine/dflash2.md) | 多个 MASK 怎样并行得到候选？部分拒绝后下一块读哪些目标层特征？ |
| [DecoderLayer、full attention 与 GDN](models/model-forward.md) | 一个 token 经过哪些运算？追加 KV 要搬多少字节？KV 和 GDN 的跨块状态各用什么精度？ |
| [Qwen4 CPU 文本推理](models/qwen4-text.md) | 如何运行 40 层文本主干、隔离请求状态，并验证不同切块下的 logits 和专家复用？ |
| [Qwen4 前缀复用与投机解码](models/qwen4-drafts.md) | MTP 如何读取四路 residual？草稿被拒后如何恢复 GDN、PLE 和 QSA？ |
| [Qwen4 Gated Residual](models/qwen4-residual.md) | 一个子层如何从四路 residual 读出一个向量，并把结果写回四路？ |
| [Qwen4 QSA indexer 与分页 Attention](models/qwen4-qsa.md) | 第 2052 个 token 怎样从 513 个完整组里选出 512 组，再从物理页读取 K/V？ |
| [Qwen4 n-gram embedding](models/qwen4-ple.md) | 跨 chunk 后怎样找到相同的 16 行 embedding，并延续短卷积？ |
| [Qwen4 GDN decoder layer](models/qwen4-gdn-decoder.md) | 第 2 层如何串起 PLE、GDN 和 MoE，跨 chunk 应带回哪些状态？ |
| [Qwen4 QSA decoder 与首组四层](models/qwen4-qsa-decoder.md) | QSA 应在何时提交缓存？同一请求的四层怎样逐块续算？ |
| [Qwen4 MoE](models/qwen4-moe.md) | 多个 token 怎样共用专家，并把加权结果合回原行？ |
| [Decode CUDA Graph](engine/decode-cuda-graph.md) | 哪些运算适合捕获？为什么填充行不会修改真实请求的缓存？ |
| [Tensor Parallel MLP](models/tensor-parallel-mlp.md) | 三个矩阵该沿哪一维切？为什么只需一次 all-reduce？ |
| [Tensor Parallel Attention](models/tensor-parallel-attention.md) | 哪些 query 共享 KV？两个 rank 怎样保留各自的 KV 并还原输出？ |
| [Tensor Parallel GDN](models/tensor-parallel-gdn.md) | 为什么 Q、K、V 要分三段切？哪些状态可以一直留在本 rank？ |
| [整模型 Tensor Parallel 生成](models/tensor-parallel-generation.md) | 谁计算 logits、谁采样，两个 rank 如何推进同一请求？ |
| [CUDA PagedAttention 与 GDN kernels](models/cuda-kernels.md) | 两类算子各自读取什么历史？怎样检查状态更新并测量 prefill、decode 耗时？ |
| [Paged KV Cache 的分配与模型读写](cache/block-pool.md) | 模型如何用非连续块读写同一请求的 K/V？一批请求失败后怎样恢复块表？ |
| [GDN State Pool](cache/gdn-state-pool.md) | 两条请求怎样共享一组槽位？复用时为什么可以保留旧字节？同批失败后怎样重试？ |
| [Prefix Caching](cache/prefix-caching.md) | 两个请求在哪个边界共享 KV 和 GDN？实际省去多少 prefill token？ |
| [CPU 参考实现与数值验证](models/cpu-model.md) | 权重如何映射？KV 和 GDN 状态怎样跨块传递？如何复现并解读两种 logits 对照？ |
| [Sampler 与逐请求采样](engine/sampling.md) | 一行 logits 怎样选出一个 token？GPU 如何批量执行不同策略？请求交错和重试会怎样影响 seed？ |

先读架构，再运行推理循环中的示例并对照逐轮记录。引擎章节覆盖请求从入队到采样的调用链，模型章节说明数值计算与权重验证，缓存章节说明跨轮状态的存储与回收。功能完成情况集中维护在[项目清单](../README.md)。
