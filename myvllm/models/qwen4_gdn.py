"""FP32 block delta rule for the Qwen4 CPU reference."""
import torch
from torch.nn import functional as F

from .qwen_text import advance_memory


def _normalize(x, groups):
    x = x.transpose(0, 1).contiguous().float()
    unit = x * (x.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
    return unit.repeat_interleave(groups, dim=0)


class Qwen4DeltaRule:
    block = 64

    @classmethod
    def run(cls, q, k, v, log_decay, beta, source):
        """Consume one [tokens, heads, dim] span without modifying the incoming memory."""
        groups = v.size(1) // k.size(1)
        length = len(q)
        q, k = _normalize(q, groups), _normalize(k, groups)
        v = v.transpose(0, 1).contiguous().float()
        if source is not None and length == 1:
            memory = advance_memory(source.memory, k[:, 0], v[:, 0], log_decay[0].exp(), beta[0], None)
            query = q[:, 0] / (q.size(-1) ** 0.5)
            return (memory * query.unsqueeze(-1)).sum(1).unsqueeze(0), memory

        memory = (source.memory if source is not None
                  else v.new_zeros(v.size(0), k.size(-1), v.size(-1)))
        q = q * (q.size(-1) ** -0.5)
        upper = torch.ones(cls.block, cls.block, device=q.device, dtype=torch.bool).triu_(1)
        outputs = []
        for start in range(0, length, cls.block):
            span = slice(start, start + cls.block)
            pad = cls.block - len(log_decay[span])
            query, key, value = (F.pad(x[:, span], (0, 0, 0, pad)) for x in (q, k, v))
            rate = F.pad(beta[span].T, (0, pad)).unsqueeze(-1)
            cumulative = F.pad(log_decay[span].T, (0, pad)).cumsum(-1)
            # A correction at j reaches i with this decay, and only when j <= i.
            decay = (cumulative[:, :, None] - cumulative[:, None, :]).masked_fill_(upper, -torch.inf).exp_()
            reads = cumulative.exp().unsqueeze(-1)
            weighted = key * rate
            system = (weighted @ key.mT) * decay
            values = torch.linalg.solve_triangular(system, value * rate, upper=False, unitriangular=True)
            keys = torch.linalg.solve_triangular(system, weighted * reads, upper=False, unitriangular=True)
            corrections = values - keys @ memory
            local = (query @ key.mT) * decay
            rows = (query * reads) @ memory + local @ corrections
            outputs.append(rows[:, :cls.block - pad])
            # Padding has zero key, value and log decay, so it leaves the final state intact.
            writes = key * (cumulative[:, -1:] - cumulative).exp().unsqueeze(-1)
            memory = memory * reads[:, -1:] + writes.mT @ corrections
        return torch.cat(outputs, dim=1).transpose(0, 1), memory
