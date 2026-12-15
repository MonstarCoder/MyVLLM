"""Inspect natural Qwen4 expert choices during the same-input decoder replay."""
import torch
from torch.nn import functional as F


def capture_router_path(layer):
    """Record the latest forward. Both decoders expose the same two residual mixers."""
    trace = {}

    def attention_input(module, args, output):
        trace["post_ple"] = args[0]
        trace["attention_input"] = output[0]
        trace["attention_write_gate"] = output[-1]

    def post_attention(module, args):
        trace["post_attention"] = args[0]

    def router(module, args, output):
        trace["router_input"] = args[0]
        trace["logits"] = output[0] if isinstance(output, tuple) else output

    layer.attn_hyper_connection.register_forward_hook(attention_input)
    layer.mlp_hyper_connection.register_forward_pre_hook(post_attention)
    layer.mlp.gate.register_forward_hook(router)
    return trace


def report_router_boundary(i, tokens, mlp, oracle, actual, reference, route, ref_route):
    # Snapshot observed values before the same-hidden control invokes the router hooks again.
    live_actual = actual
    actual, reference = actual.copy(), reference.copy()
    topk = mlp.top_k
    for observed, natural in ((actual, route), (reference, ref_route)):
        hidden = observed["router_input"].reshape(len(tokens), -1)
        logits, weights, experts = oracle.gate(hidden)
        my_weights, my_experts = mlp.route(hidden)
        torch.testing.assert_close(live_actual["logits"], observed["logits"], rtol=0, atol=0)
        torch.testing.assert_close(logits, observed["logits"], rtol=0, atol=0)
        for ids, scores in ((my_experts, my_weights), (experts, weights)):
            torch.testing.assert_close(ids, natural[0], rtol=0, atol=0)
            torch.testing.assert_close(scores, natural[1], rtol=0, atol=0)

    torch.testing.assert_close(mlp.gate.weight, oracle.gate.weight, rtol=0, atol=0)
    mismatch = (route[0].sort().values != ref_route[0].sort().values).any(-1)
    print(f"layer_index={i} same_hidden_control=exact rows_per_input={len(tokens)}")
    for row in mismatch.nonzero().flatten().tolist():
        print(f"  position={row} token_id={tokens[row].item()}")
        for name in ("post_ple", "attention_input", "attention_write_gate", "post_attention", "router_input", "logits"):
            mine = actual[name].reshape(len(tokens), -1)[:row + 1].float()
            ref = reference[name].reshape(len(tokens), -1)[:row + 1].float()
            delta = mine - ref
            relative = delta[-1].norm() / ref[-1].norm().clamp_min(1e-12)
            print(f"    {name} prefix_max_abs={delta.abs().max().item():g} row_rel_l2={relative.item():.6g}")
        a = actual["logits"][row].float()
        b = reference["logits"][row].float()
        inputs = torch.stack([t["router_input"].reshape(len(tokens), -1)[row] for t in (actual, reference)])
        fp32 = F.linear(inputs.float(), mlp.gate.weight.float())
        ranks = fp32.topk(topk + 1)
        left, right = ranks.indices[:, :topk].sort().values
        print(f"    fp32_projection_same_top{topk}={torch.equal(left, right)}")
        for j, (label, scores) in enumerate((("myvllm", a), ("transformers", b))):
            last, next_score = scores.sort(descending=True).values[topk - 1:topk + 1].tolist()
            tied = (scores == last).nonzero().flatten().tolist()
            print(f"    {label} rank{topk}={last:g} rank{topk + 1}={next_score:g} gap={last - next_score:g} "
                  f"above_cutoff={(scores > last).sum().item()} at_cutoff={tied}")
            for k in (topk - 1, topk):
                print(f"    {label}_fp32 rank={k + 1} expert={ranks.indices[j, k].item()} "
                      f"logit={ranks.values[j, k].item():.7f}")
        mine = set(route[0][row].tolist())
        ref = set(ref_route[0][row].tolist())
        for expert in sorted(mine ^ ref):
            selected_by = "myvllm" if expert in mine else "transformers"
            print(f"    expert={expert} selected_by={selected_by} myvllm_logit={a[expert].item():g} "
                  f"transformers_logit={b[expert].item():g}")
