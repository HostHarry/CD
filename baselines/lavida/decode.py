"""Fixed-block LaViDa baselines. No author code or model-specific token IDs."""
import math

import torch


def diffuse(pixels, seed, noise_step=500):
    """VCD forward diffusion on the normalized CPU tile tensor, before bf16."""
    if pixels.dtype != torch.float32 or pixels.device.type != "cpu" or not 0 <= noise_step < 1000:
        raise ValueError("Expected float32 CPU pixels and a noise step in [0, 999]")
    betas = torch.linspace(-6, 6, 1000).sigmoid() * (0.005 - 0.00001) + 0.00001
    abar = (1 - betas).cumprod(0)[noise_step]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    eps = torch.randn(pixels.shape, dtype=pixels.dtype, generator=rng)
    return abar.sqrt() * pixels + (1 - abar).sqrt() * eps


def mask_visual(prefix, visual, mask_embedding):
    if visual.dtype != torch.bool or visual.shape != prefix.shape[1:2] or not visual.any():
        raise ValueError("Expected actual expanded visual positions")
    out = prefix.clone()
    out[:, visual] = mask_embedding
    return out


def selected_prob(logits, ids):
    return logits.double().softmax(-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)


def rank(method, normal, reference, alpha=1., beta=0.1):
    """One row per eligible position. The chosen token and position score are distinct."""
    base = normal.argmax(-1)
    if method == "native-control":
        return base, selected_prob(normal, base)
    if method == "vigor":
        p, q = selected_prob(normal, base), selected_prob(reference, base)
        return base, (p - q) + (p.clamp_min(1e-8).log() - q.clamp_min(1e-8).log())
    if method != "vcd" or not 0 <= beta <= 1 or alpha < 0:
        raise ValueError("Invalid baseline or VCD parameters")
    n, r = normal.float(), reference.float()
    cd = (1 + alpha) * n - alpha * r
    if beta:
        cd.masked_fill_(n < n.amax(-1, keepdim=True) + math.log(beta), -torch.inf)
    ids = cd.argmax(-1)
    return ids, selected_prob(cd, ids)


@torch.inference_mode()
def generate(forward, prefix, reference, *, method, mask_id, length, block, steps, alpha=1., beta=0.1):
    """One example, full schedule. Match native topk layout (including prompt) on ties."""
    if length <= 0 or not 0 < block <= length or length % block or steps != length:
        raise ValueError("This aligned profile requires S=L and B dividing L")
    if (method == "native-control") != (reference is None):
        raise ValueError("Expected a reference only for a two-branch method")
    if reference is not None and prefix.shape != reference.shape:
        raise ValueError("Branch lengths differ")
    plen = prefix.shape[1]
    x = torch.full((1, length), mask_id, dtype=torch.long, device=prefix.device)
    trace = []
    for start in range(0, length, block):
        end = start + block
        for _ in range(block):
            if not (x[0, start:end] == mask_id).any():
                break
            active = (x[0, :end] == mask_id).nonzero().flatten()
            # Both branches see exactly the same state, before this step's write.
            normal = forward(prefix, x, active)
            ref = forward(reference, x, active) if reference is not None else None
            ids, scores = rank(method, normal, ref, alpha, beta)
            if not scores.isfinite().all():
                raise ValueError("Non-finite commitment score")
            confidence = scores.new_full((plen + length,), -torch.inf)
            confidence[plen + active] = scores
            pos = confidence.topk(1).indices[0] - plen
            idx = torch.searchsorted(active, pos)
            candidate = ids[idx]
            trace.append(dict(position=int(pos), token=int(candidate), normal_top1=int(normal[idx].argmax()),
                              score=float(scores[idx])))
            x[0, pos] = candidate
    return x[0], trace
