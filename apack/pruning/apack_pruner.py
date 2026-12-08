"""Full A-PACK pruner: Pre-LLM stage + adaptive inner-LLM query-aware pruning."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

from .pre_llm_pruner import PreLLMPruner


class APackPruner(PreLLMPruner):
    """Canonical A-PACK pruner combining pre-LLM compression with inner-LLM
    iterative query-aware audio-visual pruning.

    Stage 1 (Pre-LLM):
      CoSeLECT temporal segmentation + adaptive L2-CKA frame importance +
      capped frame-budget allocation + DA-FPS anchor / low-cos non-anchor
      visual token pruning.

    Stage 2 (Inner-LLM):
      Starting at decoder layer ``L_mid`` (14 for 7B, 18 for 3B), drop the
      bottom ``P_percent``% of remaining audio+video tokens at each of the
      next ``L_steps`` layers using ``O(N)`` last-query attention scores,
      with deferred lazy KV-cache slicing at the end of prefill.
      Skipped automatically if pre-LLM AV retention exceeds
      ``prefill_retention_max``.
    """

    def __init__(
        self,
        *,
        l_mid: int = 14,
        num_layers: int = 28,
        p_percent: float = 15.0,
        l_steps: Optional[int] = 14,
        end_target_ratio: float = 0.1028,
        prefill_retention_max: float = 0.99,
        last_query_only: bool = True,
        force_causal: bool = True,
        lazy_kv: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.L_mid = int(l_mid)
        self.num_layers = int(num_layers)
        self.P_percent = float(p_percent)
        self.end_target_ratio = float(end_target_ratio)
        self.prefill_retention_max = float(prefill_retention_max)
        self.last_query_only = bool(last_query_only)
        self.force_causal = bool(force_causal)
        self.lazy_kv = bool(lazy_kv)
        self._l_steps_override = int(l_steps) if l_steps is not None else None
        self.L_steps = self._compute_l_steps()

        self._thinker_text_model = None
        self._patch_installed = False

    def _compute_l_steps(self) -> int:
        cap = max(0, self.num_layers - self.L_mid)
        if self._l_steps_override is not None:
            return max(0, min(self._l_steps_override, cap))
        if self.P_percent <= 0.0:
            return 0
        if 1.0 <= self.end_target_ratio:
            return 0
        try:
            steps = math.ceil(
                math.log(self.end_target_ratio) / math.log(1.0 - self.P_percent / 100.0)
            )
        except (ValueError, ZeroDivisionError):
            return 0
        return max(0, min(steps, cap))

    def attach_thinker(self, model) -> None:
        """Bind to ``model.thinker.model`` and install the inner-LLM prefill patch."""
        try:
            self._thinker_text_model = model.thinker.model
        except AttributeError:
            self._thinker_text_model = None
        if self._thinker_text_model is not None and not self._patch_installed:
            from apack.modeling.inner_patch import install_inner_patch

            install_inner_patch()
            self._patch_installed = True

    def _build_inner_cfg(
        self,
        kept_positions: torch.Tensor,
        input_ids: torch.Tensor,
        audio_token_id: int,
        video_token_id: int,
    ) -> dict:
        kept_ids = input_ids[0, kept_positions]
        av_mask_after = (kept_ids == audio_token_id) | (kept_ids == video_token_id)
        return {
            "do_inner_av": False,
            "do_inner_qaware": bool(self.L_steps > 0),
            "L_mid": self.L_mid,
            "K_keep": -1,
            "P_percent": self.P_percent / 100.0,
            "qaware_layer_count": int(self.L_steps),
            "audio_token_id": int(audio_token_id),
            "video_token_id": int(video_token_id),
            "av_mask_after_prune": av_mask_after,
            "last_query_only": self.last_query_only,
            "force_causal": self.force_causal,
            "lazy_kv": self.lazy_kv,
        }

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
        new_embeds, new_mask = super().prune(
            updated_embeds=updated_embeds,
            input_ids=input_ids,
            global_mask=global_mask,
            audio_token_id=audio_token_id,
            video_token_id=video_token_id,
            image_token_id=image_token_id,
            video_grid_thw=video_grid_thw,
            spatial_merge_size=spatial_merge_size,
        )

        device = updated_embeds.device
        kept_positions = (
            new_mask
            if new_mask is not None
            else torch.arange(updated_embeds.shape[1], device=device)
        )
        kept_ids = input_ids[0, kept_positions]
        n_video_after = int((kept_ids == video_token_id).sum().item())
        n_audio_after = int((kept_ids == audio_token_id).sum().item())
        orig_video = int((input_ids[0] == video_token_id).sum().item())
        orig_audio = int((input_ids[0] == audio_token_id).sum().item())
        prefill_ret = (n_video_after + n_audio_after) / max(1, orig_video + orig_audio)

        threshold = self.prefill_retention_max
        skip_inner = threshold > 0.0 and prefill_ret > threshold

        if self.collect_debug and isinstance(self.last_debug_info, dict):
            params = self.last_debug_info.setdefault("params", {})
            params["adaptive_qaware"] = True
            params["l_mid"] = self.L_mid
            params["p_percent"] = self.P_percent
            params["l_steps"] = self.L_steps
            params["inner_q_prefill_retention_max"] = threshold
            params["inner_q_skipped"] = bool(skip_inner)
            params["prefill_av_retention_for_gate"] = prefill_ret

        if self._thinker_text_model is None:
            return new_embeds, new_mask

        from apack.modeling.inner_patch import clear_inner_cfg, set_inner_cfg

        if skip_inner:
            clear_inner_cfg(self._thinker_text_model)
            return new_embeds, new_mask

        cfg = self._build_inner_cfg(
            kept_positions,
            input_ids,
            audio_token_id,
            video_token_id,
        )
        set_inner_cfg(self._thinker_text_model, cfg)
        return new_embeds, new_mask
