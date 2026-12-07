import os
import tempfile
from datetime import timedelta
from pathlib import Path
from unittest import skipUnless
from unittest.mock import patch

from tests.integration.tiny_model import TinyModelTestCase


def check_rank(rank, directory, index, rendezvous, use_cuda):
    import torch
    import torch.distributed as dist
    from myvllm.cache.paged_kv import CPUPageView
    from myvllm.models.tp_attention import load_attention_layer

    device = torch.device("cuda", rank) if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if use_cuda else "gloo", rank=rank, world_size=2,
                            init_method=Path(rendezvous).as_uri(), timeout=timedelta(seconds=120))
    try:
        path = Path(directory)
        layer = load_attention_layer(path, index, group=dist.group.WORLD, device=device)
        dense = load_attention_layer(path, index, device=device)
        dense_params = dict(dense.named_parameters())
        for name, param in layer.named_parameters():
            expected = dense_params[name]
            if "proj" in name:
                axis = 1 if name == "o_proj.weight" else 0
                expected = expected.chunk(2, dim=axis)[rank]
            torch.testing.assert_close(param, expected, rtol=0, atol=0)
            if param.untyped_storage().nbytes() != param.numel() * param.element_size():
                raise AssertionError(f"{name} must own compact storage")

        weight = layer.q_proj.weight
        x = torch.randn(5, weight.shape[1], generator=torch.Generator().manual_seed(42)).to(weight)
        heads = layer.k_proj.out_features // layer.head_dim
        local_heads = slice(rank * heads, (rank + 1) * heads)
        bf16 = weight.dtype == torch.bfloat16
        atol, rtol = (0.008, 0.02) if bf16 else (1e-6, 1e-4)
        local = reference = None
        if device.type == "cpu":
            buffers = [weight.new_empty((6, heads, layer.head_dim)) for _ in range(2)]
            full_buffers = [weight.new_empty((6, 2 * heads, layer.head_dim)) for _ in range(2)]
        with torch.inference_mode():
            for start, end in ((0, 4), (4, 5)):
                positions = torch.arange(start, end, device=device)
                expected, reference = dense(x[start:end], positions, reference)
                with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce:
                    actual, local = layer(x[start:end], positions, local)
                    reduce.assert_called_once()
                torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
                for sharded, full in ((local.keys, reference.keys), (local.values, reference.values)):
                    torch.testing.assert_close(sharded, full[local_heads], atol=atol, rtol=rtol)
                if bf16 and rank == 0:
                    error = (actual.float() - expected.float()).abs()
                    print(f"rows={end-start} max_abs={error.max().item():.8g} "
                          f"mean_abs={error.mean().item():.8g}", flush=True)
                if device.type == "cpu":
                    # Physical slot 4 separates the old KV from the new decode write.
                    view = CPUPageView(*buffers, ((0, 4),) if start else (),
                                       ((5, 1),) if start else ((0, 4),))
                    paged, state = layer(x[start:end], positions, view)
                    if state is not None:
                        raise AssertionError("paged KV belongs to the external pool")
                    dense_view = CPUPageView(*full_buffers, view.prefix, view.writes)
                    expected_paged, _ = dense(x[start:end], positions, dense_view)
                    torch.testing.assert_close(paged, expected_paged, atol=atol, rtol=rtol)
                    if not bf16:
                        torch.testing.assert_close(paged, expected, atol=atol, rtol=rtol)
                    if bf16 and rank == 0:
                        error = (paged.float() - expected_paged.float()).abs()
                        print(f"paged rows={end-start} max_abs={error.max().item():.8g} "
                              f"mean_abs={error.mean().item():.8g}", flush=True)
                    slot = 5 if start else 0
                    for buf, full in zip(buffers, (reference.keys, reference.values)):
                        written = buf.narrow(0, slot, end - start)
                        torch.testing.assert_close(written, full[local_heads, start:end].transpose(0, 1),
                                                   atol=atol, rtol=rtol)
    finally:
        dist.destroy_process_group()


class TensorParallelAttentionTest(TinyModelTestCase):
    def compare(self, directory, index, use_cuda):
        import torch
        import torch.distributed as dist
        if use_cuda and (torch.cuda.device_count() < 2 or not dist.is_nccl_available()):
            self.skipTest("requires two CUDA devices and NCCL")
        if not use_cuda and not dist.is_gloo_available():
            self.skipTest("requires Gloo")
        with tempfile.TemporaryDirectory() as tmp:
            torch.multiprocessing.spawn(check_rank, args=(directory, index, str(Path(tmp) / "init"), use_cuda),
                                        nprocs=2, join=True)

    def tiny(self, use_cuda):
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.ref.config.get_text_config().save_pretrained(path)
            prefix = "model.language_model.layers.1.self_attn."
            save_file({prefix + k: v for k, v in self.model.layers[1].self_attn.state_dict().items()},
                      path / "tiny.safetensors")
            self.compare(tmp, 1, use_cuda)

    def test_gloo_local_heads_and_paged_kv(self):
        self.tiny(False)

    def test_nccl_local_heads(self):
        self.tiny(True)

    def test_reject_gdn_and_indivisible_heads(self):
        from myvllm.models.tp_attention import TensorParallelAttention, load_attention_layer
        cfg = self.ref.config.get_text_config()
        with tempfile.TemporaryDirectory() as tmp:
            cfg.save_pretrained(tmp)
            with self.assertRaisesRegex(ValueError, "full_attention"):
                load_attention_layer(Path(tmp), 0)
        with patch("torch.distributed.get_world_size", return_value=4):
            with self.assertRaisesRegex(ValueError, "divide evenly"):
                TensorParallelAttention(cfg, object())

    @skipUnless(os.environ.get("MYVLLM_TP_ATTENTION_CHECKPOINT"), "requires Qwen3.8-27B weights")
    def test_checkpoint_layer_3(self):
        self.compare(os.environ["MYVLLM_TP_ATTENTION_CHECKPOINT"], 3, False)
