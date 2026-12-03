"""Flash Linear Attention adapter for Qwen's grouped-value delta recurrence."""
from collections.abc import Callable
from dataclasses import dataclass

from torch import Tensor

from myvllm.cache.gdn_pool import DeltaState


@dataclass(frozen=True)
class FLAKernels:
    recurrent: Callable
    chunk: Callable

    @classmethod
    def load(cls):
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
        except ImportError as exc:
            raise ImportError("FLA GDN requires fla-core[cuda]==0.6.0") from exc
        return cls(fused_recurrent_gated_delta_rule, chunk_gated_delta_rule)

    def run(self, q, k, v, log_decay, beta, source):
        # FLA 0.6 uses 64-token chunks. Short verification spans also fit
        # the recurrent path, so accepted prefixes can use exactly that kernel.
        kernel = self.recurrent if len(q) < 64 else self.chunk
        result, memory = kernel(
            q=q.unsqueeze(0), k=k.unsqueeze(0), v=v.unsqueeze(0),
            g=log_decay.unsqueeze(0), beta=beta.unsqueeze(0),
            initial_state=source.memory.unsqueeze(0) if source is not None else None,
            output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
        return result[0], memory[0]


@dataclass
class FLAReplay:
    kernels: FLAKernels
    source: DeltaState
    dest: DeltaState
    window: Tensor
    q: Tensor
    k: Tensor
    v: Tensor
    log_decay: Tensor
    beta: Tensor

    def restore(self, count):
        _, memory = self.kernels.run(self.q[:count], self.k[:count], self.v[:count],
                                     self.log_decay[:count], self.beta[:count], self.source)
        self.dest.memory.copy_(memory)
        width = self.dest.history.shape[1]
        self.dest.history.copy_(self.window[:, count:count + width])
