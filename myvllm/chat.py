"""Run a multi-turn text conversation using the checkpoint's chat template."""
import argparse
import signal
from pathlib import Path

from jinja2.exceptions import TemplateError

from myvllm.engine import Engine
from myvllm.checkpoint import TextCheckpoint, add_session_args, checkpoint_eos_ids, session_runner


class ChatSession:
    def __init__(self, engine, tokenizer, context_limit, max_new_tokens):
        self.engine = engine
        self.tokenizer = tokenizer
        self.context_limit = context_limit
        self.max_new_tokens = max_new_tokens
        self.messages = []

    def reply(self, text, *, cancelled=None):
        user = {"role": "user", "content": text}
        try:
            tokens = self.tokenizer.apply_chat_template(
                [*self.messages, user], tokenize=True, return_dict=False,
                add_generation_prompt=True, enable_thinking=False,
            )
        except TemplateError as exc:
            raise ValueError(f"无法用当前 chat template 编码本轮输入：{exc}") from exc
        positions = len(tokens) + self.max_new_tokens - 1
        if positions > self.context_limit:
            raise ValueError(f"本轮需要 {positions} 个计算位置，上限为 {self.context_limit}。可缩短输入或使用 /reset。")

        request_id = self.engine.add_request(tokens, max_new_tokens=self.max_new_tokens)
        generated = []
        try:
            while self.engine.has_requests:
                if cancelled and cancelled():
                    raise KeyboardInterrupt
                generated.extend(event.token_id for event in self.engine.step())
            if cancelled and cancelled():
                raise KeyboardInterrupt
        except BaseException:
            self.engine.cancel_request(request_id)
            raise
        reply = self.tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        self.messages.extend((user, {"role": "assistant", "content": reply}))
        return reply


def console(session):
    print("输入 /reset 开始新对话，/exit 退出。")
    while True:
        try:
            line = input("你> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        command = line.strip()
        if command == "/exit":
            return
        if command == "/reset":
            session.messages.clear()
            print("已清空对话。")
        elif command:
            try:
                interrupted = False
                def mark_interrupted(signum, frame):
                    nonlocal interrupted
                    interrupted = True

                previous = signal.signal(signal.SIGINT, mark_interrupted)
                try:
                    answer = session.reply(line, cancelled=lambda: interrupted)
                finally:
                    signal.signal(signal.SIGINT, previous)
                print("模型>", answer)
            except ValueError as exc:
                print(exc)
            except KeyboardInterrupt:
                print("\n已取消本轮。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--qwen4-tokenwise", action="store_true",
                        help="run Qwen4 CPU one row at a time for chunk consistency checks (slow)")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--context-limit", type=int, default=4096, help="maximum cached positions per turn")
    add_session_args(parser, prefix_entries=1)
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= args.context_limit:
        parser.error("require 1 <= max-new-tokens <= context-limit")
    checkpoint = TextCheckpoint(args.model, tokenwise=args.qwen4_tokenwise)
    runner, tokenizer, limit = session_runner(checkpoint, args, parser)
    if args.max_new_tokens > limit:
        parser.error(f"max-new-tokens exceeds effective context limit {limit}")
    engine = Engine(runner, draft_method=args.draft_method, draft_tokens=args.draft_tokens,
                    token_budget=256, eos_ids=checkpoint_eos_ids(args.model, tokenizer))
    console(ChatSession(engine, tokenizer, limit, args.max_new_tokens))


if __name__ == "__main__":
    main()
