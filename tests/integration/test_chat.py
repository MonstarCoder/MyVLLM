from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from tests.integration.tiny_model import TinyModelTestCase


class FixtureTokenizer:
    """Encode roles and every character into the tiny model's 96-token vocabulary."""
    def apply_chat_template(self, messages, *, tokenize, return_dict, add_generation_prompt, enable_thinking):
        if not tokenize or return_dict or not add_generation_prompt or enable_thinking:
            raise AssertionError("unexpected template options")
        ids = []
        for message in messages:
            ids.append(1 if message["role"] == "user" else 2)
            ids.extend(4 + ord(c) % 64 for c in message["content"])
            ids.append(3)
        return ids + [2]

    def decode(self, ids, **kwargs):
        return "".join(chr(65 + i % 26) for i in ids)


class ChatTest(TinyModelTestCase):
    def session(self, cached):
        from myvllm.chat import ChatSession
        from myvllm.engine import Engine
        from myvllm.runner import TorchRunner
        runner = TorchRunner(self.model, block_size=2, kv_blocks=64, prefix_cache_entries=int(cached))
        return ChatSession(Engine(runner, token_budget=8), FixtureTokenizer(), 128, 3), runner

    def test_followup_reuses_exact_prefix_and_reset_matches_new_session(self):
        from myvllm.chat import console
        chat, runner = self.session(True)
        cold, _ = self.session(False)
        queries = ["question one", "question two"]
        starts = []
        def observe(request, prompt, precision, **kwargs):
            result = original(request, prompt, precision, **kwargs)
            starts.append(result[0])
            return result
        original = runner.prefix_cache.prepare
        with patch.object(runner.prefix_cache, "prepare", side_effect=observe), patch.object(
            chat.tokenizer, "apply_chat_template", wraps=chat.tokenizer.apply_chat_template
        ) as render:
            for q in queries:
                self.assertEqual(chat.reply(q), cold.reply(q))
        self.assertEqual(render.call_args_list[1].args[0], [
            {"role": "user", "content": queries[0]},
            {"role": "assistant", "content": cold.messages[1]["content"]},
            {"role": "user", "content": queries[1]},
        ])
        self.assertEqual(starts[0], 0)
        self.assertGreater(starts[1], 0)
        self.assertEqual([m["role"] for m in chat.messages], ["user", "assistant"] * 2)
        with redirect_stdout(StringIO()), patch("builtins.input", side_effect=["/reset", "", queries[0], "/exit"]):
            console(chat)
        self.assertEqual(chat.messages, cold.messages[:2])
        self.assertFalse(chat.engine.has_requests)
        self.assertFalse(runner._requests)

    def test_sigint_during_forward_cancels_at_engine_boundary(self):
        import signal
        from myvllm.chat import console
        chat, runner = self.session(True)
        original = runner.execute
        interrupted = False
        def signal_inside_forward(batch):
            nonlocal interrupted
            if not interrupted:
                interrupted = True
                signal.raise_signal(signal.SIGINT)
            return original(batch)
        previous = signal.getsignal(signal.SIGINT)
        with patch.object(runner, "execute", side_effect=signal_inside_forward), \
             patch("builtins.input", side_effect=["interrupt", "retry", "/exit"]), redirect_stdout(StringIO()):
            console(chat)
        self.assertIs(signal.getsignal(signal.SIGINT), previous)
        self.assertEqual([m for m in chat.messages if m["role"] == "user"], [{"role": "user", "content": "retry"}])
        self.assertFalse(chat.engine.has_requests)
        self.assertFalse(runner._requests)

    def test_template_error_keeps_terminal_open(self):
        from jinja2.exceptions import TemplateError
        from myvllm.chat import console
        chat, _ = self.session(False)
        with patch.object(chat.tokenizer, "apply_chat_template", side_effect=[TemplateError("invalid turn"), [1, 2]]), \
             patch("builtins.input", side_effect=["rejected", "accepted", "/exit"]), redirect_stdout(StringIO()):
            console(chat)
        self.assertEqual(chat.messages[0], {"role": "user", "content": "accepted"})
        self.assertEqual(len(chat.messages), 2)

    def test_rejected_and_interrupted_turns_leave_history_and_request_state_clean(self):
        chat, runner = self.session(True)
        chat.reply("first")
        history = chat.messages.copy()
        with self.assertRaisesRegex(ValueError, "/reset"):
            chat.reply("x" * 128)
        original = runner.execute
        calls = 0
        def interrupt(batch):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise KeyboardInterrupt()
            return original(batch)
        with patch.object(runner, "execute", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            chat.reply("second")
        self.assertEqual(chat.messages, history)
        self.assertFalse(chat.engine.has_requests)
        self.assertFalse(runner._requests)
        cold, _ = self.session(False)
        cold.reply("first")
        self.assertEqual(chat.reply("second"), cold.reply("second"))
