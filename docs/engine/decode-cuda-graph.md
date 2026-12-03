# Decode CUDA Graph

普通 decode 的一条请求每轮只增加一个 token。即使输入和请求身份每轮都变，同一层的 RMSNorm、线性投影、SiLU 和逐元素加法仍按相同顺序执行。Eager 模式由主机逐个提交这些运算。CUDA Graph 把一次提交序列记录下来，下次从固定地址读取新数据，重放同一段工作。收益取决于主机提交开销占 decode 耗时的比例。[PyTorch CUDA Graph](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)

## 捕获哪段 forward

MyVLLM 使用分段捕获。Attention 或 GDN 先按真实请求计算 update。随后 `torch.add(x, update, out=residual[:active])` 直接把本层残差写入固定地址。捕获段读取 residual，执行 post-attention RMSNorm、MLP 的 gate/up 投影、SiLU、乘法、down 投影以及最后的残差加法。每层绑定自己的权重，每个 batch 桶有一组按层重放的图。输出的前 active 行交给下一层。词表投影、采样和状态提交沿用原有调用链。[DecoderLayer](../../myvllm/models/qwen_text.py) · [捕获与重放](../../myvllm/models/decode_graph.py)

分段边界由当前状态布局决定。KV 块表、卷积历史和 FP32 recurrent state 随活跃请求变化。如果把这些地址直接固定在图里，请求换位后可能误写其他请求的状态。把仅在 hidden 维度做运算的部分放进图，可以继续复用原来的缓存管理，也省去了为重放而搬运整个 GDN memory 的成本。代价是每层仍有一次 graph launch，且注意力和 GDN 的提交开销保留。[vLLM 的分段与整图设计](https://docs.vllm.ai/en/stable/design/cuda_graphs/)

## 三条请求怎样复用四行的图

以桶大小 1、2、4 为例。某轮有 A、B、C、D 四个请求，下一轮只有 C、A、B 运行。Runner 选最小的可容纳桶 4，依本轮顺序覆盖缓冲区的前 3 行。第 4 行可能留着上一轮的值。RMSNorm 在单行内归一化，MLP 按行独立计算，因此这行无法影响前三行。Runner 只返回三个有效输出。KV/GDN 在图外只接收 C、A、B，D 的位置、KV、卷积历史和 recurrent state 都保留在上一轮。[带空行的缓存隔离测试](../../tests/integration/test_decode_graph.py)

```mermaid
flowchart LR
    B["三个真实 decode token"] --> M["Attention 或 GDN 更新三个请求"]
    M --> R["残差写入四行桶的前三行"]
    R --> G["重放本层 RMSNorm、MLP、残差"]
    G --> S["取前三行进入下一层"]
```

首次命中一个桶时，Runner 在 side stream 上用私有缓冲区预热并捕获各层，之后在原执行 stream 上重放。各层共享桶的输入缓冲区和 graph memory pool，重放顺序与捕获顺序一致。桶越多，首次捕获开销和驻留显存越大；桶越稀疏，填充行消耗的 MLP 计算越多。默认关闭，Python 入口使用 `TorchRunner(model, decode_graph_buckets=(1, 2, 4))`。[Runner 入口](../../myvllm/runner.py)

当前仅普通单 token decode 可以命中。Prefill（含 Chunked Prefill）的分段捕获列为后续计划，当前走 eager。混合批次、投机验证、MTP/DFlash2 活跃请求和超过最大桶的批次也走 eager。CPU、CUDA autocast 和不同于首次重放的 stream 使用 eager 路径。某个桶因显存不足无法建立时，该桶后续回退 eager。调度预算和 RNG 仍由原请求管理。

## 验证和测量

```bash
python -m unittest tests.integration.test_decode_graph -v
python -m myvllm.generate "$MODEL_DIR" 'The capital of France is' --device cuda --decode-graph-buckets 1 2 4 --max-new-tokens 8
python benchmarks/bench_decode_graph.py "$MODEL_DIR" --batch 3 --buckets 1 2 4 --steps 8 --repeats 5
```

基准在同一模型、相同 token、相同 batch 和 KV 页预算下比较开关两种配置。两组各预热一轮，排除 prefill 和首次捕获，记录随后每次连续 decode 的墙钟时间，再除以 decode 轮数。计时包含主机提交、Runner 状态更新和采样，边界处同步 CUDA。逐请求检查 greedy 输出，并检查启用图的计时批次确实重放。BF16 在填充后可能因 GEMM 形状改变而产生舍入差异，基准会报告发生输出分歧的回放。[计时入口](../../benchmarks/bench_decode_graph.py)

当前在 CPU 上用真实模型和页池验证分桶、填充、请求释放与混合批次回退，图内运算用相同的 PyTorch 函数执行。CUDA 捕获、设备上的逐请求数值对齐和开关前后耗时仍待 GPU 实测。
