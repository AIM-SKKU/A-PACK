"""Batched Density-Aware Farthest Point Sampling (DA-FPS) for anchor frames.

Algorithm (score = (1 - max_sim_to_selected) * density_w * novelty):
  1. Normalized features -> cosine similarity matrix per batch.
  2. density_w = rho_n^power * log1p(coverage_count)
       - rho = mean top-k cosine similarity (excluding self)
       - coverage_count = #{j : sim[i, j] >= coverage_thr}
  3. First pick: argmax(novelty * density_w) if novelty is provided,
       else argmax(cos(token, mean(tokens))).
  4. Iterative FPS until max(keep_counts) tokens are selected.
  5. Variable-K mask: per batch element b, keep the first keep_counts[b] picks.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


@torch.no_grad()
def da_fps_batched(
    features: torch.Tensor,
    keep_counts: torch.Tensor,
    k: int = 5,
    coverage_thr: float = 0.8,
    power: float = 0.5,
    novelty: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Batched density-aware FPS returning a ``(B, N)`` boolean keep mask.

    Args:
        features: Batched token embeddings of shape ``(B, N, d)``.
        keep_counts: Number of tokens to keep per batch element, shape ``(B,)``.
        k: Neighborhood size for local density estimate.
        coverage_thr: Cosine similarity threshold for coverage count.
        power: Exponent on normalized density ``rho_n``.
        novelty: Optional per-token multiplicative salience of shape ``(B, N)``.
    """
    bsz, n_tok, _ = features.shape
    device = features.device
    out_mask = torch.zeros(bsz, n_tok, dtype=torch.bool, device=device)

    if bsz == 0 or n_tok == 0:
        return out_mask

    keep_counts = keep_counts.clamp(min=0, max=n_tok)
    if (keep_counts <= 0).all():
        return out_mask
    if (keep_counts >= n_tok).all():
        return torch.ones(bsz, n_tok, dtype=torch.bool, device=device)

    max_keep = int(keep_counts.max().item())
    k_eff = min(k, max(1, n_tok - 1))

    embeds_n = F.normalize(features.float(), p=2, dim=-1)
    sim = torch.bmm(embeds_n, embeds_n.transpose(-2, -1))

    diag = torch.eye(n_tok, device=device, dtype=torch.bool)
    sim_no_self = sim.masked_fill(diag.unsqueeze(0), -1.0)
    rho = sim_no_self.topk(k_eff, dim=-1).values.mean(dim=-1)

    rho_min = rho.amin(dim=1, keepdim=True)
    rho_max = rho.amax(dim=1, keepdim=True)
    eps = 1e-8
    rho_n = (rho - rho_min) / (rho_max - rho_min + eps)

    density_w = (rho_n + eps).pow(power)
    cov_count = (sim >= coverage_thr).sum(dim=-1).float()
    density_w = density_w * torch.log1p(cov_count)

    if novelty is not None:
        first_idx = (novelty * density_w).argmax(dim=1)
    else:
        mu = F.normalize(embeds_n.mean(dim=1), dim=-1)
        first_idx = torch.einsum("bnd,bd->bn", embeds_n, mu).argmax(dim=1)

    neg_inf = torch.finfo(sim.dtype).min
    batch = torch.arange(bsz, device=device)

    indices = torch.zeros(bsz, max_keep, dtype=torch.long, device=device)
    selected = torch.zeros(bsz, n_tok, dtype=torch.bool, device=device)
    indices[:, 0] = first_idx
    selected[batch, first_idx] = True
    max_sim = sim[batch, first_idx]

    for i in range(1, max_keep):
        score = (1.0 - max_sim) * density_w
        if novelty is not None:
            score = score * novelty
        score = score.masked_fill(selected, neg_inf)

        if (score > neg_inf).sum(dim=1).min().item() == 0:
            indices[:, i:] = indices[:, i - 1].unsqueeze(-1)
            break

        nxt = score.argmax(dim=1)
        indices[:, i] = nxt
        selected[batch, nxt] = True
        max_sim = torch.maximum(max_sim, sim[batch, nxt])

    arange_k = torch.arange(max_keep, device=device).unsqueeze(0)
    valid = arange_k < keep_counts.unsqueeze(1)

    batch_row = torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, max_keep)
    flat_batch = batch_row.masked_select(valid)
    flat_token = indices.masked_select(valid)
    out_mask[flat_batch, flat_token] = True

    return out_mask
