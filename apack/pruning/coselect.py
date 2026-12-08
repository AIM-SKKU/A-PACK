"""CoSeLECT visual-continuity segmentation and query-weighted subclip scoring.

Computes two signals directly from Qwen2.5-Omni embeddings (no external
encoder required):

  * ``S_text(t) = smooth(cos(E_im(f_t), E_text(Q)))``  — query relevance
  * ``S_frame(t) = smooth(cos(E_im(f_t), E_im(f_{t+1})))``  — visual continuity

Scene boundaries are placed at drops in ``S_frame`` below ``tau_sim``, and
each subclip ``C_i`` receives weight
``W_i = (max(S_text|C_i) + mean(S_text|C_i)) * sqrt(D_i)``.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def keyframes_to_segments(
    kf: List[int], T: int, min_len: int = 2
) -> List[Tuple[int, int]]:
    """Convert boundary indices into contiguous half-open ``(start, end)`` segments.

    Adds ``0`` and ``T`` sentinels, then merges short segments forward to satisfy
    ``min_len``.
    """
    if T <= 0:
        return []
    if not kf:
        return [(0, int(T))]
    s = sorted({int(i) for i in kf if 0 <= int(i) <= int(T)})
    if not s or s[0] != 0:
        s = [0] + s
    if s[-1] != int(T):
        s.append(int(T))
    raw: List[Tuple[int, int]] = []
    for i in range(len(s) - 1):
        a, b = s[i], s[i + 1]
        if b > a:
            raw.append((a, b))
    if not raw:
        return [(0, int(T))]
    out: List[Tuple[int, int]] = []
    i = 0
    while i < len(raw):
        a, b = raw[i]
        while (b - a) < int(min_len) and (i + 1) < len(raw):
            i += 1
            b = raw[i][1]
        out.append((a, b))
        i += 1
    if out[-1][1] != int(T):
        out[-1] = (out[-1][0], int(T))
    return out


def _gaussian_kernel1d(sigma: float, radius: Optional[int] = None) -> np.ndarray:
    if sigma <= 0:
        return np.array([1.0], dtype=np.float64)
    r = int(radius) if radius is not None else max(1, int(round(3.0 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-(x ** 2) / (2.0 * sigma * sigma))
    s = float(k.sum())
    if s <= 0:
        return np.array([1.0], dtype=np.float64)
    return k / s


def _smooth_1d(x: np.ndarray, sigma: float) -> np.ndarray:
    if x.size < 2 or sigma <= 0:
        return x
    k = _gaussian_kernel1d(sigma)
    if k.size <= 1:
        return x
    return np.convolve(x, k, mode="same")


def _compute_s_text(
    frame_means: torch.Tensor,
    text_embeds: torch.Tensor,
) -> np.ndarray:
    if text_embeds.dim() == 2:
        text_vec = text_embeds.float().mean(dim=0, keepdim=True)
    else:
        text_vec = text_embeds.float().unsqueeze(0)
    frame_norm = F.normalize(frame_means.float(), dim=-1)
    text_norm = F.normalize(text_vec, dim=-1)
    scores = (frame_norm @ text_norm.T).squeeze(-1)
    return scores.detach().cpu().numpy().astype(np.float64)


def _compute_s_frame(frame_means: torch.Tensor) -> np.ndarray:
    if frame_means.shape[0] < 2:
        return np.array([], dtype=np.float64)
    fm = frame_means.float()
    s = F.cosine_similarity(fm[:-1], fm[1:], dim=-1)
    return s.detach().cpu().numpy().astype(np.float64)


def _detect_boundaries(s_frame_smooth: np.ndarray, tau: float) -> List[int]:
    if s_frame_smooth.size == 0:
        return []
    return [int(k) + 1 for k, v in enumerate(s_frame_smooth) if float(v) < float(tau)]


def _compute_weights(
    s_text_smooth: np.ndarray,
    segments: List[Tuple[int, int]],
    use_duration: bool,
) -> np.ndarray:
    n_seg = len(segments)
    if n_seg == 0 or s_text_smooth.size == 0:
        return np.zeros(n_seg, dtype=np.float64)
    rel = np.zeros(n_seg, dtype=np.float64)
    dur = np.zeros(n_seg, dtype=np.float64)
    for i, (s, e) in enumerate(segments):
        s_eff = max(0, min(int(s), s_text_smooth.size))
        e_eff = max(s_eff, min(int(e), s_text_smooth.size))
        if e_eff <= s_eff:
            rel[i] = 0.0
            dur[i] = 1.0
            continue
        seg_scores = s_text_smooth[s_eff:e_eff]
        rel[i] = float(seg_scores.max()) + float(seg_scores.mean())
        dur[i] = float(e_eff - s_eff)
    weights = rel * np.sqrt(dur) if use_duration else rel
    weights = weights - float(weights.min()) + 1e-6
    return weights


def _broadcast_weights_to_frames(
    weights: np.ndarray,
    segments: List[Tuple[int, int]],
    num_frames: int,
    score_norm: str,
) -> np.ndarray:
    out = np.zeros(num_frames, dtype=np.float64)
    if weights.size == 0:
        return out
    if score_norm == "softmax":
        z = weights - float(weights.max())
        norm = np.exp(z)
        denom = float(norm.sum())
        norm = norm / denom if denom > 1e-12 else np.full_like(norm, 1.0 / norm.size)
    else:  # minmax
        lo, hi = float(weights.min()), float(weights.max())
        if hi - lo < 1e-12:
            norm = np.full_like(weights, 1.0)
        else:
            norm = (weights - lo) / (hi - lo)
    for w_i, (s, e) in zip(norm, segments):
        s_eff = max(0, min(int(s), num_frames))
        e_eff = max(s_eff, min(int(e), num_frames))
        if e_eff > s_eff:
            out[s_eff:e_eff] = float(w_i)
    return out


def _enforce_max_len(
    segments: List[Tuple[int, int]], max_len: int
) -> List[Tuple[int, int]]:
    if not max_len or max_len <= 0:
        return segments
    out: List[Tuple[int, int]] = []
    for s, e in segments:
        cur = s
        while e - cur > max_len:
            out.append((cur, cur + max_len))
            cur += max_len
        if cur < e:
            out.append((cur, e))
    return out


def segment_by_coselect(
    frame_means: torch.Tensor,
    text_embeds: Optional[torch.Tensor],
    num_frames: int,
    *,
    tau_sim: float = 0.97,
    gauss_sigma: float = 1.0,
    min_len: int = 2,
    max_len: int = 0,
    use_duration_weight: bool = True,
    use_w_as_visual: bool = True,
    score_norm: str = "minmax",
) -> Tuple[List[Tuple[int, int]], Optional[torch.Tensor]]:
    """Segment a video by visual continuity and optionally compute subclip weights.

    Returns:
        ``(segments, frame_visual_score)`` where ``segments`` is a list of
        half-open ``(start, end)`` frame intervals covering ``[0, T_eff)`` and
        ``frame_visual_score`` is a ``(T_eff,)`` float32 tensor on
        ``frame_means.device`` (or ``None`` if unavailable/disabled).
    """
    t_total = int(num_frames)
    if frame_means is None or t_total == 0 or frame_means.numel() == 0:
        return [], None
    fm = frame_means[:t_total] if frame_means.shape[0] > t_total else frame_means
    t_eff = int(fm.shape[0])
    if t_eff <= max(1, int(min_len)):
        return [(0, t_eff)], None

    s_frame = _compute_s_frame(fm)
    s_frame_sm = _smooth_1d(s_frame, float(gauss_sigma)) if s_frame.size else s_frame

    boundaries = _detect_boundaries(s_frame_sm, float(tau_sim)) if s_frame_sm.size else []
    segments = keyframes_to_segments(boundaries, T=t_eff, min_len=int(min_len))

    # Fallback single split when no boundary falls below tau_sim
    if (
        len(segments) == 1
        and len(boundaries) == 0
        and t_eff >= 2 * int(min_len)
        and s_frame_sm.size > 0
    ):
        cut = int(np.argmin(s_frame_sm)) + 1
        cut = max(int(min_len), min(t_eff - int(min_len), cut))
        if 0 < cut < t_eff:
            segments = [(0, cut), (cut, t_eff)]

    segments = _enforce_max_len(segments, int(max_len))

    if not use_w_as_visual or text_embeds is None or text_embeds.numel() == 0:
        return segments, None

    s_text = _compute_s_text(fm, text_embeds)
    s_text_sm = _smooth_1d(s_text, float(gauss_sigma))
    weights = _compute_weights(s_text_sm, segments, bool(use_duration_weight))
    frame_vis = _broadcast_weights_to_frames(weights, segments, t_eff, str(score_norm).lower())
    return (
        segments,
        torch.from_numpy(frame_vis).float().to(frame_means.device),
    )
