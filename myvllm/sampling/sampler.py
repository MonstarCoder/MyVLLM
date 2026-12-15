"""Single-row categorical sampling from vocabulary logits."""
import torch

from myvllm.sampling.params import SamplingParams


class Sampler:
    @staticmethod
    def sample_with_state(logits, params, rng):
        # Clone committed RNG state so a failed batch can retry the same draw.
        if not params.greedy:
            if rng is None:
                rng = torch.Generator(device=logits.device)
                if params.seed is None:
                    rng.seed()
                else:
                    rng.manual_seed(params.seed)
            else:
                rng = rng.clone_state()
        return Sampler.sample(logits, params, generator=rng), rng

    @staticmethod
    def sample(logits: torch.Tensor, params: SamplingParams, *,
               generator: torch.Generator | None = None) -> int:
        """Return a token ID. The caller owns the RNG stream for this request."""
        if logits.ndim != 1 or not logits.numel() or not logits.is_floating_point():
            raise ValueError("expected one nonempty row of floating-point logits")
        peak = logits.max()
        if not torch.isfinite(peak):
            raise ValueError("logits contain NaN/+inf or all tokens are masked")
        if params.greedy:
            return int(logits.argmax())

        if params.seed is not None and generator is None:
            raise ValueError("seeded sampling requires the request's initialized generator")

        limits = torch.finfo(torch.float32)
        use_double = logits.dtype == torch.float64 or not limits.tiny <= params.temperature <= limits.max
        scores = logits.double() if use_double else logits.float()

        ids = None
        if 0 < params.top_k < scores.numel() or params.top_p < 1:
            scores, ids = scores.sort(descending=True, stable=True)
            if params.top_k > 0:
                scores, ids = scores[:params.top_k], ids[:params.top_k]

        # Center first to retain small differences between large nearby logits.
        centered = scores - peak
        scaled = centered / params.temperature
        if params.temperature > 1:
            # Only opposite finite extremes can overflow the subtraction.
            # Scaling them separately recovers their representable difference.
            overflow = torch.isneginf(centered) & torch.isfinite(scores)
            if overflow.any():
                scaled[overflow] = (scores[overflow] / params.temperature
                                    - peak.to(scores.dtype) / params.temperature)
        weights = scaled.float().softmax(dim=0)
        if params.top_p < 1:
            # Drop an item only if earlier items already reached the threshold.
            remove_tail = weights.cumsum(dim=0)[:-1] >= params.top_p
            weights[1:].masked_fill_(remove_tail, 0)
        # multinomial normalizes the surviving weights internally.
        index = torch.multinomial(weights, 1, generator=generator)
        return int(index.item()) if ids is None else int(ids[index].item())
