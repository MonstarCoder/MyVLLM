import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(n) for n in ("torch", "safetensors")), "install model extra")
class Qwen4PLETest(unittest.TestCase):
    def test_hash_shards_scale_and_chunk_state(self):
        import torch
        from safetensors.torch import save_file
        from myvllm.models.qwen4_ple import load_qwen4_ple

        cfg = dict(model_type="qwen4_moe_text", ple_layer_ids=[2], hidden_size=4, hc_count=2,
                   eos_token_id=9, heads_per_ngram=1, ngram_size=3, ple_conv_kernel_size=3,
                   ple_embed_dim=6, rms_norm_eps=1e-6, split_ngram_parts=3,
                   make_ngram_vocab_size_divisible_by=4)
        prefix = "model.language_model.layers.1.ple."
        embed = prefix + "ple_embedding."
        table = embed + "ngram_embedding."
        rng = torch.Generator().manual_seed(61)
        weights = {prefix + key: torch.randn(shape, generator=rng).bfloat16() / 4 for key, shape in {
            "key_proj.weight": (8, 6), "value_proj.weight": (4, 6), "conv1d.weight": (8, 1, 3),
            "norm_key.weight": (8,), "norm_query.weight": (8,), "norm_conv.weight": (8,)}.items()}
        weights.update({embed + "layer_multipliers": torch.tensor([3, 5, 7]),
                        embed + "ngram_heads_offsets": torch.tensor([0, 7]),
                        embed + "ngram_heads_vocab_sizes": torch.tensor([7, 11])})
        base = torch.randint(-10, 11, (20, 3), generator=rng).bfloat16()
        tokens = torch.tensor([1, 2, 2, 9, 3, 9, 9, 4, 5, 8, 1])
        residual = torch.randn(len(tokens), 8, generator=rng).bfloat16()
        reference_ids = []
        a = b = cfg["eos_token_id"]
        for c in tokens.tolist():
            mixed = (c * 3) ^ (b * 5)
            reference_ids.append([mixed % 7, 7 + (mixed ^ (a * 7)) % 11])
            a, b = (9, 9) if c == 9 else (b, c)
        expected_ids = torch.tensor(reference_ids)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            save_file(weights, path / "dense.safetensors")
            for fp8 in (False, True):
                with self.subTest(fp8=fp8):
                    config = {"text_config": cfg}
                    if fp8:
                        config["quantization_config"] = {"quant_method": "fp8"}
                    (path / "config.json").write_text(json.dumps(config))
                    raw = {}
                    for i, rows in enumerate(base.split([6, 9, 5])):
                        raw[table + f"shard_{i}.weight"] = rows.to(torch.float8_e4m3fn) if fp8 else rows
                    if fp8:
                        raw[table + "weight_scale"] = torch.tensor([0.5], dtype=torch.bfloat16)
                    save_file(raw, path / "parts.safetensors")
                    layer = load_qwen4_ple(path)
                    lookup = layer.ple_embedding
                    ids, _ = lookup.row_ids(tokens, tokens.new_full((2,), 9))
                    torch.testing.assert_close(ids, expected_ids, atol=0, rtol=0)
                    torch.testing.assert_close(lookup(ids), (base[expected_ids] * (0.5 if fp8 else 1)).flatten(1))
                    full, full_state = layer(residual, tokens)
                    output, state = layer(residual[:2], tokens[:2].int())
                    outputs = [output]
                    # Reuse this prefix for two continuations. Its returned state owns just the history.
                    branch_output, _ = layer(residual[5:7], tokens[5:7], state)
                    branch = torch.tensor([0, 1, 5, 6])
                    expected_branch, _ = layer(residual[branch], tokens[branch])
                    torch.testing.assert_close(branch_output, expected_branch[-2:])
                    begin = 2
                    for length in (2, 1, 2, 4):
                        stop = begin + length
                        out, state = layer(residual[begin:stop], tokens[begin:stop], state)
                        outputs.append(out)
                        begin = stop
                    torch.testing.assert_close(torch.cat(outputs), full)
                    torch.testing.assert_close(state.conv_history, full_state.conv_history)
                    torch.testing.assert_close(state.token_history, tokens[-2:])
                    self.assertEqual(state.conv_history.shape, (8, 6))
                    self.assertEqual(state.conv_history.untyped_storage().nbytes(), 8 * 6 * 2)
            del raw[table + "weight_scale"]
            save_file(raw, path / "parts.safetensors")
            with self.assertRaisesRegex(ValueError, "missing PLE weights"):
                load_qwen4_ple(path)
