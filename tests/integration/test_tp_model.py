import os
import tempfile
from datetime import timedelta
from pathlib import Path
from unittest import skipUnless
from unittest.mock import patch

from tests.integration.tiny_model import TinyModelTestCase


def compare_ranks(rank, directory, rendezvous, use_cuda, official):
    import torch
    import torch.distributed as dist
    from myvllm import BatchItem, Engine, Phase, SamplingParams
    from myvllm.models.loader import load_text_model
    from myvllm.runner import TorchRunner

    device = torch.device("cuda", rank) if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if use_cuda else "gloo", rank=rank, world_size=2,
                            init_method=Path(rendezvous).as_uri(), timeout=timedelta(minutes=10))
    try:
        path = Path(directory)
        prompt = [760, 6511, 314, 9338, 369] if official else [2, 7, 9]
        with torch.inference_mode():
            # Keep only two vocab rows of the reference before allocating the TP shards.
            if rank == 0:
                dense = load_text_model(path, device=device)
                hidden, state = dense(torch.tensor(prompt, device=device))
                first = dense.lm_head(hidden[-1])
                hidden, state = dense(first.argmax().view(1), len(prompt), state)
                reference = torch.stack((first, dense.lm_head(hidden[-1])))
                del dense, hidden, state
            dist.barrier()
            model = load_text_model(path, device=device, tp_group=dist.group.WORLD)
            if rank != 0:
                reference = model.lm_head.weight.new_empty((2, model.lm_head.out_features))
            dist.broadcast(reference, src=0)
            hidden, state = model(torch.tensor(prompt, device=device))
            for step in range(2):
                logits = model.lm_head(hidden[-1])
                expected = reference[step]
                if official:
                    error = logits.float() - expected.float()
                    rel_rms = error.norm() / expected.float().norm()
                    if rank == 0:
                        print(f"step={step} max_abs={error.abs().max().item():.6g} "
                              f"relative_rms={rel_rms.item():.6g} top1={logits.argmax().item()}", flush=True)
                    if rel_rms > 0.05 or not torch.isfinite(rel_rms):
                        raise AssertionError("whole-vocabulary relative RMS exceeds 5%")
                else:
                    torch.testing.assert_close(logits, expected, atol=2e-5, rtol=2e-4)
                if logits.argmax() != expected.argmax():
                    raise AssertionError("greedy token differs")
                if step == 0:
                    hidden, state = model(logits.argmax().view(1), len(prompt), state)

            if official:
                return
            with patch("myvllm.runner.cache_block_count", return_value=4,
                       side_effect=MemoryError("local capacity exhausted") if rank == 1 else None):
                try:
                    TorchRunner(model, max_cache_tokens=32)
                except MemoryError as exc:
                    if "every TP rank" not in str(exc):
                        raise
                else:
                    raise AssertionError("both ranks must reject zero shared capacity")
            # Exercise Paged KV on Gloo and eager contiguous KV on NCCL without requiring FlashAttention.
            runner = TorchRunner(model, kv_cache="contiguous" if use_cuda else "paged",
                                 max_cache_tokens=None if use_cuda else 32)
            engine = Engine(runner, token_budget=4, prefill_chunk_size=2)
            engine.add_request(prompt, max_new_tokens=2)
            engine.add_request([4, 8], max_new_tokens=4, sampling_params=SamplingParams(temperature=0.7))
            events = []
            with patch.object(model.lm_head, "forward", wraps=model.lm_head.forward) as project:
                while engine.has_requests:
                    events.extend((e.request_id, e.token_id, e.finished) for e in engine.step())
                if bool(project.call_count) != (rank == 0):
                    raise AssertionError("only the sampling rank should project logits")
            peers = [None, None]
            dist.all_gather_object(peers, events)
            if peers[0] != peers[1] or [tok for req, tok, _ in events if req == 0] != reference.argmax(-1).tolist():
                raise AssertionError("divergent generation trace")
            if runner._requests or len(events) != 6:
                raise AssertionError("incomplete generation or leaked state")

            item = BatchItem(40, Phase.PREFILL, 0, (4, 7), True, sampling_params=SamplingParams(temperature=1))
            with patch("myvllm.sampling.sampler.Sampler.sample", side_effect=ValueError("invalid logits")):
                try:
                    runner.execute((item,))
                except ValueError as exc:
                    if "sampling rank" not in str(exc):
                        raise
                else:
                    raise AssertionError("all ranks must reject the failed batch")
            with patch.object(model.lm_head, "forward", side_effect=torch.OutOfMemoryError("injected")):
                try:
                    runner.execute((item,))
                except torch.OutOfMemoryError as exc:
                    if "TP sampling rank" not in str(exc):
                        raise
                else:
                    raise AssertionError("both ranks must roll back a leader-only output OOM")
            runner.execute((item,))
            runner.release(40)
    finally:
        dist.destroy_process_group()


class TensorParallelModelTest(TinyModelTestCase):
    def compare(self, path, use_cuda=False, official=False):
        import torch
        import torch.distributed as dist
        if use_cuda and (torch.cuda.device_count() < 2 or not dist.is_nccl_available()):
            self.skipTest("requires two CUDA devices and NCCL")
        if not use_cuda and not dist.is_gloo_available():
            self.skipTest("requires Gloo")
        with tempfile.TemporaryDirectory() as tmp:
            torch.multiprocessing.spawn(compare_ranks, args=(str(path), str(Path(tmp) / "init"), use_cuda, official),
                                        nprocs=2, join=True)

    def tiny(self, use_cuda):
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.ref.config.get_text_config().save_pretrained(path)
            weights = {("model.language_model." + k if k != "lm_head.weight" else k): v
                       for k, v in self.model.state_dict().items()}
            save_file(weights, path / "tiny.safetensors")
            self.compare(path, use_cuda)

    def test_gloo_complete_model(self):
        self.tiny(False)

    def test_nccl_complete_model(self):
        self.tiny(True)

    @skipUnless(os.environ.get("MYVLLM_TP_MODEL_CHECKPOINT"), "requires Qwen3.8-27B weights")
    def test_official_gloo_logits(self):
        self.compare(os.environ["MYVLLM_TP_MODEL_CHECKPOINT"], official=True)
