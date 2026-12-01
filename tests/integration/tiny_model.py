import importlib.util
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in
                         ("torch", "transformers", "safetensors")), "install the model extra")
class TinyModelTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
        from safetensors.torch import save_file
        from myvllm.models.loader import load_text_model

        torch.manual_seed(42)
        cfg = Qwen3_5TextConfig(
            vocab_size=96, hidden_size=32, intermediate_size=48,
            num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
            num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            linear_num_key_heads=2, linear_num_value_heads=4,
            linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
            pad_token_id=0, eos_token_id=2, tie_word_embeddings=False,
            rope_parameters={"rope_theta": 10000000.0, "rope_type": "default",
                             "partial_rotary_factor": 0.5, "mrope_section": [1, 1, 2]},
        )
        cfg._attn_implementation = "eager"
        cls.ref = Qwen3_5ForCausalLM(cfg).eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            cfg.save_pretrained(path)
            tensors = {}
            for k, value in cls.ref.state_dict().items():
                key = k.replace("model.", "model.language_model.", 1) if k.startswith("model.") else k
                tensors[key] = value
            tensors["model.visual.unused"] = torch.zeros(1)
            save_file(tensors, path / "tiny.safetensors")
            cls.model = load_text_model(path)
