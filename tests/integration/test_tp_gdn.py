import os
import tempfile
from datetime import timedelta
from pathlib import Path
from unittest import skipUnless
from unittest.mock import patch

from tests.integration.tiny_model import TinyModelTestCase


def check_rank(rank, directory, rendezvous, use_cuda):
    import torch
    import torch.distributed as dist
    from myvllm.cache.gdn_pool import DeltaState
    from myvllm.models.tp_gdn import load_gdn_layer

    device = torch.device("cuda", rank) if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if use_cuda else "gloo", rank=rank, world_size=2,
                            init_method=Path(rendezvous).as_uri(), timeout=timedelta(seconds=120))
    try:
        layer = load_gdn_layer(Path(directory), 0, group=dist.group.WORLD, device=device)
        dense = load_gdn_layer(Path(directory), 0, device=device)
        # Build an oracle from global head IDs, independent of the loader's interval arithmetic.
        heads = torch.arange(dense.key_heads, device=device).chunk(2)[rank]
        values = torch.arange(dense.value_heads, device=device).chunk(2)[rank]
        q_rows = (heads[:, None] * dense.key_dim + torch.arange(dense.key_dim, device=device)).flatten()
        v_rows = (values[:, None] * dense.value_dim + torch.arange(dense.value_dim, device=device)).flatten()
        key_size = dense.key_heads * dense.key_dim
        rows = torch.cat((q_rows, q_rows + key_size, v_rows + 2 * key_size))
        expected_weights = {
            "in_proj_qkv.weight": (0, rows), "conv1d.weight": (0, rows),
            "in_proj_z.weight": (0, v_rows), "in_proj_a.weight": (0, values),
            "in_proj_b.weight": (0, values), "A_log": (0, values), "dt_bias": (0, values),
            "out_proj.weight": (1, v_rows),
        }
        full = dict(dense.named_parameters())
        for name, param in layer.named_parameters():
            expected = full[name]
            if name in expected_weights:
                expected = expected.index_select(*expected_weights[name])
            torch.testing.assert_close(param, expected, rtol=0, atol=0)
            if not param.is_contiguous() or param.untyped_storage().nbytes() != param.numel() * param.element_size():
                raise AssertionError(f"noncompact shard for {name}")

        weight = layer.in_proj_qkv.weight
        x = torch.randn(7, weight.shape[1], generator=torch.Generator().manual_seed(42)).to(weight)
        bf16 = weight.dtype == torch.bfloat16
        def check(actual, expected):
            torch.testing.assert_close(actual, expected, rtol=0.02 if bf16 else 1e-4,
                                       atol=0.008 if bf16 else 1e-6)

        def check_state(state, reference):
            check(state.history, reference.history.index_select(0, rows))
            if state.memory.dtype != torch.float32:
                raise AssertionError("expected FP32 recurrent state")
            check(state.memory, reference.memory.index_select(0, values))

        with torch.inference_mode(), patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce:
            positions = torch.arange(4, device=device)
            expected, reference = dense(x[:4], positions, None)
            actual, local = layer(x[:4], positions, None)
            check(actual, expected)
            check_state(local, reference)
            if bf16 and rank == 0:
                error = (actual.float() - expected.float()).abs()
                print(f"prefill max_abs={error.max().item():.8g} mean_abs={error.mean().item():.8g}", flush=True)

            # Request A decodes at position 4. Request B starts a two-token prefill in the same call.
            positions = torch.tensor([4, 0, 1], device=device)
            expected_a, ref_a = dense(x[4:5], positions[:1], reference)
            expected_b, ref_b = dense(x[5:], positions[1:], None)
            dest = DeltaState(torch.empty_like(local.history), torch.empty_like(local.memory))
            actual, (state_a, state_b) = layer(x[4:], positions, [local, None], [dest, None],
                                                spans=[slice(0, 1), slice(1, 3)])
            check(actual[:1], expected_a)
            check(actual[1:], expected_b)
            check_state(state_a, ref_a)
            check_state(state_b, ref_b)
            check_state(local, reference)
            if state_a is not dest or reduce.call_count != 2:
                raise AssertionError("expected caller-owned state and one collective per batch")
            if bf16 and rank == 0:
                error = (actual[:1].float() - expected_a.float()).abs()
                print(f"decode max_abs={error.max().item():.8g} mean_abs={error.mean().item():.8g}", flush=True)
    finally:
        dist.destroy_process_group()


class TensorParallelGDNTest(TinyModelTestCase):
    def compare(self, directory, use_cuda):
        import torch
        import torch.distributed as dist
        if use_cuda and (torch.cuda.device_count() < 2 or not dist.is_nccl_available()):
            self.skipTest("requires two CUDA devices and NCCL")
        if not use_cuda and not dist.is_gloo_available():
            self.skipTest("requires Gloo")
        with tempfile.TemporaryDirectory() as tmp:
            torch.multiprocessing.spawn(check_rank, args=(directory, str(Path(tmp) / "init"), use_cuda),
                                        nprocs=2, join=True)

    def tiny(self, use_cuda):
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.ref.config.get_text_config().save_pretrained(path)
            prefix = "model.language_model.layers.0.linear_attn."
            save_file({prefix + k: v for k, v in self.model.layers[0].linear_attn.state_dict().items()},
                      path / "tiny.safetensors")
            self.compare(tmp, use_cuda)

    def test_gloo_packed_prefill_decode(self):
        self.tiny(False)

    def test_nccl_packed_prefill_decode(self):
        self.tiny(True)

    def test_reject_wrong_layer_and_partial_head_group(self):
        from myvllm.models.tp_gdn import TensorParallelGDN, load_gdn_layer
        cfg = self.ref.config.get_text_config()
        with tempfile.TemporaryDirectory() as tmp:
            cfg.save_pretrained(tmp)
            with self.assertRaisesRegex(ValueError, "linear_attention"):
                load_gdn_layer(Path(tmp), 1)
        with patch("torch.distributed.get_world_size", return_value=4):
            with self.assertRaisesRegex(ValueError, "divide evenly"):
                TensorParallelGDN(cfg, object())

    @skipUnless(os.environ.get("MYVLLM_TP_GDN_CHECKPOINT"), "requires Qwen3.8-27B weights")
    def test_checkpoint_layer_0(self):
        self.compare(os.environ["MYVLLM_TP_GDN_CHECKPOINT"], False)
