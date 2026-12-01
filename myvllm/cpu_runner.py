"""Compatibility imports for callers of the original CPU backend."""
from .runner import TorchRunner as CPURunner, load_text_model

__all__ = ["CPURunner", "load_text_model"]
