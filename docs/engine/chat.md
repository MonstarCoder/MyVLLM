# 终端多轮对话

`python -m myvllm.chat "$MODEL_DIR"` 加载一次文本模型。输入一行文字开始一轮，`/reset` 清空对话，`/exit` 或 EOF 退出。默认用 greedy 采样，每轮最多生成 128 个 token。终端在本轮完成后打印回答。[终端入口](../../myvllm/chat.py)

[Qwen4 CPU 路径](../models/qwen4-text.md)使用 checkpoint 的兼容 tokenizer 和对话模板。每轮重新渲染消息，默认保留一个检查点，间隔 16 个 token。命中时复用 KV、PLE、GDN 和 QSA 状态。可用 `--prefix-cache-entries 0` 关闭，或用 `--draft-method mtp --draft-tokens 3` 开启[原生草稿层](../models/qwen4-drafts.md)。排查切块造成的数值差异时，可加 [`--qwen4-tokenwise`](../models/qwen4-text.md#逐行模式) 逐行计算。

## 第二轮的输入从哪里来

假设用户先问「法国的首都是哪里？」，模型答「巴黎」，接着用户问「这座城市在哪个国家？」。第二条问题本身没有城市名。会话在内存中按顺序保存已完成轮次的 user 和 assistant 消息。第二次调用把前三条消息一起交给 checkpoint 自带的 chat template，由模板编码角色、消息边界和待生成回答的开头。直接拼接显示文本会丢失这些边界，模型看到的 token 序列也会改变。

每次调用都设置 `add_generation_prompt=True`、`enable_thinking=False`，让 Qwen 模板打开 assistant 回复并预填空思考段。Tokenizer 直接返回完整 token IDs。收到 EOS 或达到长度上限后，CLI 解码新生成的 IDs，过滤特殊 token，再把本轮问答一起写入历史。EOS 配置与离线生成共用同一读取函数。查看模板细节可直接打开 checkpoint 的 `chat_template.jinja`。[EOS 加载](../../myvllm/generate.py)

## 历史与缓存分别保存什么

每轮作为新的 Engine 请求执行。会话历史决定本轮的输入，Paged KV 和 GDN 快照决定可以略过多少重复计算。Qwen3.8 CLI 保留一个 Prefix Cache 检查点，边界为 256 个 token。只有本轮 token 前缀、KV 页和 GDN 状态都匹配，才能从该位置继续。每轮仍需渲染并编码消息。短对话可能达不到第一个边界，长对话也可能因模板重新编码或条目淘汰而少命中。缓存命中的价值是省去对应前缀的模型 forward。[前缀匹配与恢复](../cache/prefix-caching.md)

```mermaid
sequenceDiagram
    participant C as ChatSession
    participant T as Tokenizer
    participant E as Engine
    participant R as ModelRunner
    C->>T: 已完成问答和当前 user 消息
    T-->>C: 含 assistant 开头的 token IDs
    C->>E: 新请求与输出上限
    E->>R: 恢复匹配前缀，执行 prefill 和 decode
    R-->>E: 选中的 token ID
    E-->>C: 本轮 token 事件
    C->>C: 解码成功后保存本轮问答
```

`/reset` 清空消息列表。下一次模板渲染只含新问题，模型和缓存池继续复用。缓存只能恢复当前序列的相同前缀，因此即使重复输入上一次的问题，greedy 模式下也应得到与新会话相同的结果。生成中按 Ctrl-C 会先记录取消信号，在 Engine 的 step 边界取消当前请求并释放请求状态，用户可以继续输入；在输入提示处按 Ctrl-C 会退出终端。

## 长度与失败边界

设模板产生 P 个 token，输出上限为 N。首个输出来自 prefill 的最后一行，之后最多再执行 N−1 行 decode，因此本轮最多写入 P+N−1 个 KV 位置。例如 P=20、N=3 时预留 22 个位置。有效上限同时受 `--context-limit`（默认 4096）、模型的位置上限和已分配的 KV 容量约束。超限时，终端在提交请求前给出所需位置数，保留已完成的历史，可缩短输入或重置。

## 复现

```bash
python -m unittest tests.integration.test_chat -v
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python -m myvllm.chat "$MODEL_DIR" --device cpu --max-new-tokens 2 --context-limit 256 <<'END'
Reply with the capital of France only.
Which country is that city in?
/reset
Reply with the capital of France only.
/exit
END
```

集成测试用相同小模型分别运行启用缓存和冷算的会话，在更短的块边界上检查第二轮实际命中、输出相同和重置后的消息内容。另外在请求已经执行过一个 step 后注入中断，验证请求释放和下一轮重试。测试也覆盖 step 内收到真实 SIGINT，以及模板拒绝输入后继续下一轮。短输出上限便于复现实机小样本。[集成测试](../../tests/integration/test_chat.py)

在 Qwen3.8-27B 官方 BF16 权重 revision `37561816` 上按上述命令输入，第一轮输出 `Paris`，追问「这座城市在哪个国家」时输出 `France`。重置后重复首问，输出再次为 `Paris`。这组短输入验证模板与完整生成入口；前缀实际命中由上面的集成测试单独检查。
