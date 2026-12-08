"""Pre-LLM stage of A-PACK: CoSeLECT segmentation, adaptive L2-CKA frame scoring,
capped frame-budget allocation, and DA-FPS / low-cosine token selection.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .coselect import segment_by_coselect
from .da_fps import da_fps_batched


def _infer_num_frames(n: int, thw: Optional[torch.Tensor], sm: int) -> int:
    del sm  # spatial merge size already reflected in n
    if thw is not None and thw.numel() >= 3:
        t = int(thw[0, 0].item())
        if t > 0:
            return t
    for t in range(2, n + 1):
        if n % t == 0:
            s = int(math.isqrt(n // t))
            if s * s == n // t:
                return t
    return 1


def _resample_time_1d(x: torch.Tensor, t_new: int) -> torch.Tensor:
    """Linearly resample ``(T, D)`` -> ``(t_new, D)``."""
    t_cur = x.shape[0]
    if t_cur == t_new:
        return x
    return (
        F.interpolate(
            x.transpose(0, 1).unsqueeze(0),
            size=t_new,
            mode="linear",
            align_corners=False,
        )
        .squeeze(0)
        .transpose(0, 1)
    )


def _linear_cka(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Linear CKA between ``(M, Dx)`` and ``(M, Dy)``."""
    xc = x - x.mean(dim=0, keepdim=True)
    yc = y - y.mean(dim=0, keepdim=True)
    kx = xc @ xc.transpose(-2, -1)
    ky = yc @ yc.transpose(-2, -1)
    hsic_xy = (kx * ky).sum()
    hsic_xx = (kx * kx).sum()
    hsic_yy = (ky * ky).sum()
    denom = (hsic_xx * hsic_yy).sqrt().clamp(min=eps)
    return hsic_xy / denom


def _gaussian_normalize(x: torch.Tensor) -> torch.Tensor:
    """Standardize and map to ``[0, 1]`` via the standard normal CDF."""
    if x.numel() == 0:
        return x
    if x.numel() == 1:
        return torch.full_like(x, 0.5)
    mean = x.mean()
    std = x.std(unbiased=False).clamp(min=1e-8)
    z = (x - mean) / std
    return 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))


class PreLLMPruner:
    """Pre-LLM multimodal token pruner used by A-PACK.

    Audio tokens are preserved at the pre-LLM stage while video tokens are
    compressed to meet the target overall AV retention ``total_retention_ratio``
    (``R_pre``).
    """

    def __init__(
        self,
        *,
        total_retention_ratio: float = 0.35,
        frame_ratio_min: float = 0.01,
        frame_ratio_max_factor: float = 2.0,
        frame_ratio_max: Optional[float] = None,
        # CoSeLECT segmentation
        coselect_tau_sim: float = 0.97,
        coselect_gauss_sigma: float = 1.0,
        coselect_min_len: int = 2,
        coselect_max_len: int = 8,
        coselect_enforce_max: bool = False,
        coselect_use_duration_weight: bool = True,
        coselect_use_w_as_visual: bool = True,
        coselect_score_norm: str = "minmax",
        # Frame scoring
        window_size: int = 3,
        visual_weight: float = 0.9,
        anchor_priority: float = 0.3,
        frame_score_mode: str = "adaptive_l2_cka",
        frame_score_alpha: float = 0.90,
        frame_score_cka_mean_max: float = 0.7763,
        # Chunked exact L2 cross-modal distance
        distance_chunk: bool = True,
        distance_video_chunk: int = 2048,
        distance_audio_chunk: int = 2048,
        distance_chunk_threshold: int = 8_000_000,
        # Per-frame token selection
        da_fps_k: int = 5,
        da_fps_coverage_thr: float = 0.8,
        da_fps_power: float = 0.5,
        nonanchor_mode: str = "cos",
        nonanchor_policy: str = "low_cos",
        # Chat template role IDs for user-only query extraction
        chat_role_ids: Optional[Dict[str, int]] = None,
        collect_debug: bool = True,
        light_debug: bool = True,
    ):
        self.total_retention_ratio = float(total_retention_ratio)
        self.frame_ratio_min = float(frame_ratio_min)
        self.frame_ratio_max_factor = float(frame_ratio_max_factor)
        self.frame_ratio_max = float(frame_ratio_max) if frame_ratio_max is not None else None

        self.coselect_tau_sim = float(coselect_tau_sim)
        self.coselect_gauss_sigma = float(coselect_gauss_sigma)
        self.coselect_min_len = int(coselect_min_len)
        self.coselect_max_len = int(coselect_max_len)
        self.coselect_enforce_max = bool(coselect_enforce_max)
        self.coselect_use_duration_weight = bool(coselect_use_duration_weight)
        self.coselect_use_w_as_visual = bool(coselect_use_w_as_visual)
        self.coselect_score_norm = str(coselect_score_norm)

        self.window_size = int(window_size)
        self.visual_weight = float(visual_weight)
        self.anchor_priority = float(anchor_priority)
        self.frame_score_mode = str(frame_score_mode).lower()
        self.frame_score_alpha = float(frame_score_alpha)
        self.frame_score_cka_mean_max = float(frame_score_cka_mean_max)

        self.distance_chunk = bool(distance_chunk)
        self.distance_video_chunk = int(distance_video_chunk)
        self.distance_audio_chunk = int(distance_audio_chunk)
        self.distance_chunk_threshold = int(distance_chunk_threshold)

        self.da_fps_k = int(da_fps_k)
        self.da_fps_coverage_thr = float(da_fps_coverage_thr)
        self.da_fps_power = float(da_fps_power)
        self.nonanchor_mode = str(nonanchor_mode).lower()
        self.nonanchor_policy = str(nonanchor_policy).lower()

        self._chat_role_ids = chat_role_ids
        self.collect_debug = bool(collect_debug)
        self.light_debug = bool(light_debug)
        self.last_debug_info: dict = {}

        self._current_coselect_frame_score: Optional[torch.Tensor] = None

    @staticmethod
    def _compute_frame_means(video_embeds: torch.Tensor, num_frames: int) -> torch.Tensor:
        tpf = video_embeds.shape[0] // num_frames
        return video_embeds[: num_frames * tpf].view(num_frames, tpf, -1).float().mean(dim=1)

    @staticmethod
    def _compute_video_keep_ratio(total_ret: float, n_video: int, n_audio: int) -> float:
        if n_video == 0:
            return 0.0
        target = total_ret * (n_video + n_audio)
        kept_video = target - n_audio
        return max(0.01, min(1.0, kept_video / n_video))

    @staticmethod
    def _norm01(x: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        if x.numel() < 2:
            return torch.zeros_like(x)
        lo, hi = x.min(), x.max()
        if (hi - lo).abs() < 1e-8:
            return torch.zeros_like(x)
        return (x - lo) / (hi - lo + 1e-8)

    def _distance_frame_scores(
        self,
        audio_embeds: Optional[torch.Tensor],
        video_embeds: torch.Tensor,
        num_frames: int,
        tokens_per_frame: int,
        usable: int,
        p: float = 2.0,
    ) -> torch.Tensor:
        """Per-frame nearest cross-modal audio distance score (chunked exact L2)."""
        device = video_embeds.device
        if audio_embeds is None or audio_embeds.numel() == 0 or usable <= 0:
            return torch.zeros(num_frames, device=device)

        a = audio_embeds.float()
        v = video_embeds[:usable].float()
        n_v = int(v.shape[0])
        n_a = int(a.shape[0])

        use_chunked = (
            self.distance_chunk
            and self.distance_video_chunk > 0
            and self.distance_audio_chunk > 0
            and (n_v * n_a) > self.distance_chunk_threshold
        )

        if not use_chunked:
            dist = torch.cdist(v.unsqueeze(0), a.unsqueeze(0), p=p).squeeze(0)
            min_dist = dist.min(dim=1).values
        else:
            min_dist = torch.empty(n_v, device=device, dtype=torch.float32)
            v_chunk = self.distance_video_chunk
            a_chunk = self.distance_audio_chunk
            for v_start in range(0, n_v, v_chunk):
                v_part = v[v_start : v_start + v_chunk]
                part_min = torch.full(
                    (int(v_part.shape[0]),),
                    float("inf"),
                    device=device,
                    dtype=torch.float32,
                )
                for a_start in range(0, n_a, a_chunk):
                    a_part = a[a_start : a_start + a_chunk]
                    dist = torch.cdist(v_part.unsqueeze(0), a_part.unsqueeze(0), p=p).squeeze(0)
                    part_min = torch.minimum(part_min, dist.min(dim=1).values)
                    del dist
                min_dist[v_start : v_start + int(v_part.shape[0])] = part_min
                del part_min

        token_scores = self._norm01(-min_dist)
        return token_scores.view(num_frames, tokens_per_frame).mean(dim=1)

    def _compute_frame_cka(
        self, frame_means: torch.Tensor, audio_embeds: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Batched windowed linear CKA between frame visual means and resampled audio."""
        t_len = frame_means.shape[0]
        device = frame_means.device
        if audio_embeds is None or audio_embeds.numel() == 0 or t_len < 2:
            return torch.zeros(t_len, device=device)

        a_res = _resample_time_1d(audio_embeds.float(), t_len)
        v_res = frame_means.float()

        w = min(self.window_size // 2, (t_len - 1) // 2)
        if w < 1:
            score = _linear_cka(a_res, v_res)
            return torch.full((t_len,), float(score), device=device)

        win_len = 2 * w + 1
        t_seg = t_len - 2 * w

        a_win = a_res.unfold(0, win_len, 1).transpose(1, 2).contiguous()
        v_win = v_res.unfold(0, win_len, 1).transpose(1, 2).contiguous()

        xc = a_win - a_win.mean(dim=1, keepdim=True)
        yc = v_win - v_win.mean(dim=1, keepdim=True)
        kx = torch.bmm(xc, xc.transpose(-2, -1))
        ky = torch.bmm(yc, yc.transpose(-2, -1))
        hsic_xy = (kx * ky).sum(dim=(-2, -1))
        hsic_xx = (kx * kx).sum(dim=(-2, -1))
        hsic_yy = (ky * ky).sum(dim=(-2, -1))
        denom = (hsic_xx * hsic_yy).sqrt().clamp(min=1e-8)
        scores = hsic_xy / denom

        out = torch.zeros(t_len, device=device)
        out[w : w + t_seg] = scores
        if t_seg > 0:
            out[:w] = scores[0]
            out[w + t_seg :] = scores[-1]
        return torch.nan_to_num(out, nan=0.0)

    def _segment(
        self,
        frame_means: torch.Tensor,
        text_embeds: Optional[torch.Tensor],
        num_frames: int,
    ) -> List[Tuple[int, int]]:
        self._current_coselect_frame_score = None
        segs, frame_vis = segment_by_coselect(
            frame_means=frame_means,
            text_embeds=text_embeds,
            num_frames=num_frames,
            tau_sim=self.coselect_tau_sim,
            gauss_sigma=self.coselect_gauss_sigma,
            min_len=self.coselect_min_len,
            max_len=(self.coselect_max_len if self.coselect_enforce_max else 0),
            use_duration_weight=self.coselect_use_duration_weight,
            use_w_as_visual=self.coselect_use_w_as_visual,
            score_norm=self.coselect_score_norm,
        )
        if frame_vis is not None and frame_vis.numel() == num_frames:
            self._current_coselect_frame_score = frame_vis
        return segs if segs else [(0, num_frames)]

    def _segment_boundary_scores(
        self, frame_means: torch.Tensor, segments: List[Tuple[int, int]]
    ) -> torch.Tensor:
        t_len = frame_means.shape[0]
        device = frame_means.device
        n_segs = len(segments)
        if t_len < 2 or n_segs == 0:
            return torch.ones(n_segs, device=device)

        co_scores = self._current_coselect_frame_score
        if co_scores is not None and co_scores.numel() == t_len:
            raw = torch.zeros(n_segs, device=device)
            co_dev = co_scores.to(device)
            for k, (s, e) in enumerate(segments):
                if e > s:
                    raw[k] = co_dev[s:e].mean()
            return _gaussian_normalize(raw)

        diffs = (frame_means[1:] - frame_means[:-1]).float().norm(dim=-1)
        raw = torch.zeros(n_segs, device=device)
        for k, (s, e) in enumerate(segments):
            parts: List[float] = []
            if s > 0:
                parts.append(float(diffs[s - 1].item()))
            if e < t_len:
                parts.append(float(diffs[e - 1].item()))
            raw[k] = sum(parts) / len(parts) if parts else 0.0
        return _gaussian_normalize(raw)

    def _distribute_to_frames(
        self,
        seg_scores: torch.Tensor,
        segments: List[Tuple[int, int]],
        num_frames: int,
    ) -> torch.Tensor:
        device = seg_scores.device
        frame_visual = torch.zeros(num_frames, device=device)
        ap = self.anchor_priority
        for k, (s, e) in enumerate(segments):
            n_k = e - s
            if n_k <= 0:
                continue
            seg_score = seg_scores[k]
            if n_k == 1:
                frame_visual[s] = seg_score
                continue
            anchor_share = ap * seg_score + seg_score / n_k
            non_anchor = ((seg_score - anchor_share) / (n_k - 1)).clamp(min=0)
            frame_visual[s] = anchor_share
            frame_visual[s + 1 : e] = non_anchor
        return frame_visual

    def _override_frame_total_score(
        self,
        *,
        base_total: torch.Tensor,
        frame_cka: torch.Tensor,
        audio_embeds: Optional[torch.Tensor],
        video_embeds: torch.Tensor,
        num_frames: int,
        tokens_per_frame: int,
        usable: int,
    ) -> torch.Tensor:
        mode = self.frame_score_mode
        if mode in ("", "base", "proposed"):
            return base_total

        if mode in ("adaptive_l2_cka", "gated_l2_cka"):
            if float(frame_cka.float().mean().item()) > self.frame_score_cka_mean_max:
                return base_total
            frame_l2 = self._distance_frame_scores(
                audio_embeds, video_embeds, num_frames, tokens_per_frame, usable, p=2.0
            )
            alpha = max(0.0, min(1.0, float(self.frame_score_alpha)))
            return (
                alpha * self._norm01(frame_l2)
                + (1.0 - alpha) * self._norm01(frame_cka)
            ).clamp(min=0)

        if mode in ("l2_cka", "cka_l2"):
            frame_l2 = self._distance_frame_scores(
                audio_embeds, video_embeds, num_frames, tokens_per_frame, usable, p=2.0
            )
            alpha = max(0.0, min(1.0, float(self.frame_score_alpha)))
            return (
                alpha * self._norm01(frame_l2)
                + (1.0 - alpha) * self._norm01(frame_cka)
            ).clamp(min=0)

        raise ValueError(
            f"Unsupported frame_score_mode={mode!r}; expected 'adaptive_l2_cka', 'l2_cka', or 'base'."
        )

    @staticmethod
    def _allocate_frame_keeps_base(
        frame_total: torch.Tensor, target_total: int, tpf: int
    ) -> torch.Tensor:
        t_len = frame_total.shape[0]
        device = frame_total.device
        total_cap = t_len * tpf
        target = max(t_len, min(total_cap, int(target_total)))

        total_score = float(frame_total.sum().item())
        if total_score < 1e-8:
            per = target // t_len
            keeps = torch.full((t_len,), per, dtype=torch.long, device=device)
            extra = target - per * t_len
            if extra > 0:
                keeps[:extra] += 1
            return keeps.clamp(1, tpf)

        share = frame_total / (frame_total.sum() + 1e-8)
        keeps = (share * target).round().long().clamp(1, tpf)

        for _ in range(t_len * 3):
            diff = int(keeps.sum().item()) - target
            if diff == 0:
                break
            if diff > 0:
                cand = (keeps > 1).nonzero(as_tuple=True)[0]
                if cand.numel() == 0:
                    break
                idx = cand[frame_total[cand].argmin()]
                keeps[idx] -= 1
            else:
                cand = (keeps < tpf).nonzero(as_tuple=True)[0]
                if cand.numel() == 0:
                    break
                idx = cand[frame_total[cand].argmax()]
                keeps[idx] += 1
        return keeps

    def _allocate_frame_keeps(
        self, frame_total: torch.Tensor, target_total: int, tpf: int
    ) -> torch.Tensor:
        """Capped per-frame token allocation with retention-preserving adjustment."""
        keeps = self._allocate_frame_keeps_base(frame_total, target_total, tpf)
        t_len = keeps.shape[0]

        ratio_min = self.frame_ratio_min
        ratio_max = (
            self.frame_ratio_max
            if self.frame_ratio_max is not None
            else self.frame_ratio_max_factor * self.total_retention_ratio
        )
        kmin = max(1, int(round(ratio_min * tpf)))
        kmax = min(tpf, max(kmin, int(round(ratio_max * tpf))))
        if kmin > kmax:
            kmin = kmax
        keeps = keeps.clamp(kmin, kmax)

        for _ in range(t_len * 4 + 8):
            diff = int(keeps.sum().item()) - int(target_total)
            if diff == 0:
                break
            if diff > 0:
                cand = (keeps > kmin).nonzero(as_tuple=True)[0]
                if cand.numel() == 0:
                    break
                idx = cand[frame_total[cand].argmin()]
                keeps[idx] -= 1
            else:
                cand = (keeps < kmax).nonzero(as_tuple=True)[0]
                if cand.numel() == 0:
                    break
                idx = cand[frame_total[cand].argmax()]
                keeps[idx] += 1
        return keeps

    def _prune_frames(
        self,
        video_embeds: torch.Tensor,
        segments: List[Tuple[int, int]],
        frame_keeps: torch.Tensor,
        tpf: int,
    ) -> torch.Tensor:
        n_v = video_embeds.shape[0]
        device = video_embeds.device
        keep_mask = torch.zeros(n_v, dtype=torch.bool, device=device)

        if len(segments) == 0:
            return keep_mask

        anchor_frames: List[int] = []
        nonanchor_frames: List[int] = []
        nonanchor_to_anchor: List[int] = []
        for s, e in segments:
            anchor_frames.append(s)
            for fi in range(s + 1, e):
                nonanchor_frames.append(fi)
                nonanchor_to_anchor.append(s)

        num_frames = frame_keeps.shape[0]
        video_per_frame = video_embeds.view(num_frames, tpf, -1)

        anchor_idx_t = torch.tensor(anchor_frames, device=device, dtype=torch.long)
        anchor_tokens = video_per_frame[anchor_idx_t].float()
        anchor_keeps = frame_keeps[anchor_idx_t].clamp(min=1, max=tpf).long()

        anchor_keep_mask = da_fps_batched(
            anchor_tokens,
            anchor_keeps,
            k=self.da_fps_k,
            coverage_thr=self.da_fps_coverage_thr,
            power=self.da_fps_power,
        )

        anchor_global_offsets = (anchor_idx_t * tpf).unsqueeze(1)
        flat_offsets = anchor_global_offsets.expand(-1, tpf)
        positions = torch.arange(tpf, device=device).unsqueeze(0)
        global_token_ids = flat_offsets + positions
        keep_mask[global_token_ids.masked_select(anchor_keep_mask)] = True

        if len(nonanchor_frames) == 0:
            return keep_mask

        nonanchor_idx_t = torch.tensor(nonanchor_frames, device=device, dtype=torch.long)
        pair_anchor_idx_t = torch.tensor(nonanchor_to_anchor, device=device, dtype=torch.long)

        frame_batch = video_per_frame[nonanchor_idx_t].float()
        anchor_paired = video_per_frame[pair_anchor_idx_t].float()
        cos_sim = F.cosine_similarity(frame_batch, anchor_paired, dim=-1)

        nonanchor_keeps = frame_keeps[nonanchor_idx_t].clamp(min=1, max=tpf).long()
        policy_high = self.nonanchor_policy == "high_cos"

        if self.nonanchor_mode == "da_fps":
            novelty = (
                cos_sim.clamp(min=1e-4)
                if policy_high
                else (1.0 - cos_sim).clamp(min=1e-4)
            )
            nonanchor_keep_mask = da_fps_batched(
                frame_batch,
                nonanchor_keeps,
                k=self.da_fps_k,
                coverage_thr=self.da_fps_coverage_thr,
                power=self.da_fps_power,
                novelty=novelty,
            )
            nonanchor_global_offsets = (nonanchor_idx_t * tpf).unsqueeze(1)
            positions_na = torch.arange(tpf, device=device).unsqueeze(0)
            global_token_ids_na = nonanchor_global_offsets + positions_na
            keep_mask[global_token_ids_na.masked_select(nonanchor_keep_mask)] = True
            return keep_mask

        max_keep = int(nonanchor_keeps.max().item())
        selected_idx = torch.topk(cos_sim, max_keep, dim=-1, largest=policy_high).indices
        arange_k = torch.arange(max_keep, device=device).unsqueeze(0)
        valid = arange_k < nonanchor_keeps.unsqueeze(1)
        nonanchor_global_offsets = (nonanchor_idx_t * tpf).unsqueeze(1)
        global_selected = selected_idx + nonanchor_global_offsets
        keep_mask[global_selected.masked_select(valid)] = True
        return keep_mask

    def prune(
        self,
        updated_embeds: torch.Tensor,
        input_ids: torch.LongTensor,
        global_mask: Optional[torch.LongTensor],
        audio_token_id: int,
        video_token_id: int,
        image_token_id: Optional[int],
        video_grid_thw: Optional[torch.LongTensor],
        spatial_merge_size: int,
    ) -> Tuple[torch.Tensor, Optional[torch.LongTensor]]:
        """Run pre-LLM visual token pruning and return ``(updated_embeds, new_mask)``."""
        device = updated_embeds.device
        self._current_coselect_frame_score = None

        if global_mask is not None:
            kept_positions = global_mask
        else:
            kept_positions = torch.arange(updated_embeds.shape[1], device=device)

        kept_ids = input_ids[0, kept_positions]
        kept_embeds = updated_embeds[0, kept_positions, :]

        video_local = (kept_ids == video_token_id).nonzero(as_tuple=True)[0]
        audio_local = (kept_ids == audio_token_id).nonzero(as_tuple=True)[0]

        text_mask_bool = (kept_ids != video_token_id) & (kept_ids != audio_token_id)
        if image_token_id is not None:
            text_mask_bool = text_mask_bool & (kept_ids != image_token_id)
        text_local = text_mask_bool.nonzero(as_tuple=True)[0]

        # Restrict query embeddings to the Qwen chat-template user turn.
        if self._chat_role_ids is not None and text_local.numel() > 0:
            full_ids = input_ids[0]
            im_s = int(self._chat_role_ids["im_start"])
            im_e = int(self._chat_role_ids["im_end"])
            user_id = int(self._chat_role_ids["user"])
            im_starts = (full_ids == im_s).nonzero(as_tuple=True)[0]
            im_ends = (full_ids == im_e).nonzero(as_tuple=True)[0]
            user_range = None
            for s in im_starts.tolist():
                if s + 1 < full_ids.shape[0] and int(full_ids[s + 1].item()) == user_id:
                    later = im_ends[im_ends > s]
                    if later.numel() > 0:
                        user_range = (s + 2, int(later[0].item()))
                        break
            if user_range is not None:
                us, ue = user_range
                orig_pos = kept_positions[text_local]
                keep = (orig_pos >= us) & (orig_pos < ue)
                if keep.any():
                    text_local = text_local[keep]

        if video_local.numel() == 0:
            return updated_embeds, global_mask

        video_embeds = kept_embeds[video_local]
        audio_embeds = kept_embeds[audio_local] if audio_local.numel() > 0 else None
        text_embeds = kept_embeds[text_local] if text_local.numel() > 0 else None

        n_video = int(video_local.numel())
        n_audio = int(audio_local.numel())
        eff_keep = self._compute_video_keep_ratio(self.total_retention_ratio, n_video, n_audio)

        num_frames = _infer_num_frames(n_video, video_grid_thw, spatial_merge_size)
        tokens_per_frame = max(1, n_video // max(1, num_frames))
        usable = num_frames * tokens_per_frame
        video_embeds = video_embeds[:usable]
        video_local_usable = video_local[:usable]
        target_total = max(1, int(round(eff_keep * usable)))

        frame_means = self._compute_frame_means(video_embeds, num_frames)
        frame_cka = self._compute_frame_cka(frame_means, audio_embeds)
        segments = self._segment(frame_means, text_embeds, num_frames)

        seg_scores = self._segment_boundary_scores(frame_means, segments)
        frame_visual = self._distribute_to_frames(seg_scores, segments, num_frames)
        frame_av = _gaussian_normalize(frame_cka)

        base_total = (
            self.visual_weight * frame_visual
            + (1.0 - self.visual_weight) * frame_av
        ).clamp(min=0)
        frame_total = self._override_frame_total_score(
            base_total=base_total,
            frame_cka=frame_cka,
            audio_embeds=audio_embeds,
            video_embeds=video_embeds,
            num_frames=num_frames,
            tokens_per_frame=tokens_per_frame,
            usable=usable,
        ).clamp(min=0)

        frame_keeps = self._allocate_frame_keeps(frame_total, target_total, tokens_per_frame)
        video_keep = self._prune_frames(video_embeds, segments, frame_keeps, tokens_per_frame)

        keep_local_mask = torch.ones(kept_positions.numel(), dtype=torch.bool, device=device)
        keep_local_mask[video_local_usable[~video_keep]] = False
        if usable < n_video:
            keep_local_mask[video_local[usable:]] = False

        new_mask = torch.sort(kept_positions[keep_local_mask]).values

        if self.collect_debug:
            n_kept = int(video_keep.sum().item())
            seg_sizes = [] if self.light_debug else [int(e - s) for s, e in segments]
            anchor_frames = [] if self.light_debug else [int(s) for s, e in segments]
            frame_keeps_list = (
                []
                if self.light_debug
                else frame_keeps.detach().cpu().tolist()
            )
            self.last_debug_info = {
                "token_stats": {
                    "n_video_input": n_video,
                    "n_audio_input": n_audio,
                    "n_text_input": int(text_mask_bool.sum().item()),
                    "n_video_kept": n_kept,
                    "n_audio_kept": n_audio,
                    "actual_video_retention": n_kept / max(1, usable),
                    "actual_audio_retention": 1.0 if n_audio > 0 else 0.0,
                    "actual_total_retention": (n_kept + n_audio) / max(1, n_video + n_audio),
                },
                "params": {
                    "r_pre": self.total_retention_ratio,
                    "window_size": self.window_size,
                    "visual_weight": self.visual_weight,
                    "frame_score_mode": self.frame_score_mode,
                    "frame_score_alpha": self.frame_score_alpha,
                    "anchor_priority": self.anchor_priority,
                    "n_segments": len(segments),
                    "num_frames": int(num_frames),
                    "tokens_per_frame": int(tokens_per_frame),
                },
                "seg_geometry": {
                    "seg_sizes": seg_sizes,
                    "anchor_frames": anchor_frames,
                    "frame_keeps": frame_keeps_list,
                },
                "cka_stats": {
                    "cka_min": float(frame_cka.min()) if frame_cka.numel() else 0.0,
                    "cka_max": float(frame_cka.max()) if frame_cka.numel() else 0.0,
                    "cka_mean": float(frame_cka.mean()) if frame_cka.numel() else 0.0,
                },
            }

        return updated_embeds, new_mask
