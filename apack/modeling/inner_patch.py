"""Inner-LLM query-aware iterative pruning patch for Qwen2.5-Omni Thinker.

Patches ``Qwen2_5OmniThinkerTextModel.forward`` during prefill (``seq_len > 1``)
to iteratively drop the bottom-``P%`` audio+video tokens at layers
``L_mid .. L_mid + L_steps - 1`` ranked by mean-head last-query attention
(``O(N)`` scorer without materializing full ``H x N x N`` attention weights).

Deferred lazy KV-cache slicing (enabled by default) records cumulative drops
during prefill and slices each layer's KV cache once at the end of prefill.
Decode steps (``seq_len == 1``) run unmodified.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
import os
import time
from typing import List, Optional, Tuple

import torch
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast

from .modeling_qwen2_5_omni_apack import (
    Qwen2_5OmniThinkerTextModel,
    repeat_kv,
    rotate_half,
)

_PATCHED = False


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _profiling_enabled() -> bool:
    return _env_flag("APACK_FINEGRAIN_PROFILE", "0") or _env_flag("CKA_INNER_FINEGRAIN_PROFILE", "0")


def _reset_cfg_profile(cfg: Optional[dict]) -> None:
    if cfg is not None and _profiling_enabled():
        cfg["_finegrain_profile"] = {}


@contextmanager
def _profile_stage(cfg: Optional[dict], name: str):
    if cfg is None or not _profiling_enabled():
        yield
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        yield
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        prof = cfg.setdefault("_finegrain_profile", {})
        prof[f"{name}_ms"] = prof.get(f"{name}_ms", 0.0) + elapsed_ms
        prof[f"{name}_count"] = prof.get(f"{name}_count", 0) + 1


def set_inner_cfg(thinker_text_model, cfg: dict) -> None:
    """Attach per-sample inner-LLM pruning configuration to ``thinker.model``."""
    thinker_text_model._inner_cfg = cfg


def clear_inner_cfg(thinker_text_model) -> None:
    """Remove any attached inner-LLM pruning configuration from ``thinker.model``."""
    if hasattr(thinker_text_model, "_inner_cfg"):
        del thinker_text_model._inner_cfg


def _build_av_mask(input_ids: torch.Tensor, audio_id: int, video_id: int) -> torch.Tensor:
    return (input_ids[0] == audio_id) | (input_ids[0] == video_id)


def _renormalize_causal_attention(attn_weights: torch.Tensor) -> torch.Tensor:
    """Apply a lower-triangular causal mask to full attention weights if used."""
    if attn_weights is None or attn_weights.dim() != 4:
        return attn_weights
    q_len = int(attn_weights.shape[-2])
    k_len = int(attn_weights.shape[-1])
    if q_len != k_len or q_len <= 1:
        return attn_weights
    causal = torch.ones((q_len, k_len), dtype=torch.bool, device=attn_weights.device).tril()
    w = attn_weights.float().masked_fill(~causal.view(1, 1, q_len, k_len), 0.0)
    denom = w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return (w / denom).to(attn_weights.dtype)


def _mrope_cos_sin(
    cos: torch.Tensor,
    sin: torch.Tensor,
    mrope_section,
    unsqueeze_dim: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Assemble multimodal rotary cos/sin in Qwen2.5-Omni layout."""
    section = mrope_section * 2
    cos = torch.cat(
        [m[i % 3] for i, m in enumerate(cos.split(section, dim=-1))], dim=-1
    ).unsqueeze(unsqueeze_dim)
    sin = torch.cat(
        [m[i % 3] for i, m in enumerate(sin.split(section, dim=-1))], dim=-1
    ).unsqueeze(unsqueeze_dim)
    return cos, sin


def _last_query_attention_score(
    decoder_layer,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    cfg: Optional[dict],
) -> Optional[torch.Tensor]:
    """Compute O(N) head-mean attention from the final prompt token to all tokens."""
    with _profile_stage(cfg, "score_calc"):
        try:
            attn = decoder_layer.self_attn
            normed = decoder_layer.input_layernorm(hidden_states)
            bsz, q_len, _ = normed.size()
            if bsz != 1 or q_len <= 1:
                return None

            query_states = attn.q_proj(normed[:, -1:, :])
            key_states = attn.k_proj(normed)
            query_states = query_states.view(bsz, 1, -1, attn.head_dim).transpose(1, 2)
            key_states = key_states.view(bsz, q_len, -1, attn.head_dim).transpose(1, 2)

            cos, sin = position_embeddings
            cos, sin = _mrope_cos_sin(cos, sin, attn.rope_scaling["mrope_section"])
            cos_last = cos[..., -1:, :]
            sin_last = sin[..., -1:, :]
            query_states = (query_states * cos_last) + (rotate_half(query_states) * sin_last)
            key_states = (key_states * cos) + (rotate_half(key_states) * sin)
            key_states = repeat_kv(key_states, attn.num_key_value_groups)

            scores = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(attn.head_dim)
            if attention_mask is not None:
                mask = attention_mask[:, :, -1:, : key_states.shape[-2]]
                if mask.dtype == torch.bool:
                    scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
                else:
                    scores = scores + mask
            if query_states.dtype == torch.float16:
                scores = torch.where(torch.isinf(scores), torch.zeros_like(scores), scores)
            weights = torch.softmax(scores, dim=-1, dtype=torch.float32)
            return weights[0, :, 0, :].mean(dim=0).float()
        except Exception:
            return None


def _drop_tokens_in_state(
    keep_mask: torch.Tensor,
    hidden_states: torch.Tensor,
    cache_position: torch.Tensor,
    position_ids: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    causal_mask: Optional[torch.Tensor],
    past_key_values: Optional[DynamicCache],
    layer_idx_done_until: int,
    cfg: Optional[dict],
):
    """Apply ``keep_mask`` consistently to hidden states, RoPE, mask, and KV cache."""
    keep_idx = keep_mask.nonzero(as_tuple=True)[0]

    with _profile_stage(cfg, "state_drop_hs"):
        new_hs = hidden_states[:, keep_idx, :].contiguous()
        new_cp = cache_position[keep_idx].contiguous()
        new_pi = position_ids[..., keep_idx].contiguous()

        cos, sin = position_embeddings
        if cos.dim() == 3:
            new_cos = cos[:, keep_idx, :].contiguous()
            new_sin = sin[:, keep_idx, :].contiguous()
        else:
            new_cos = cos[..., keep_idx, :].contiguous()
            new_sin = sin[..., keep_idx, :].contiguous()
        new_pos_emb = (new_cos, new_sin)

        if causal_mask is not None:
            new_cm = (
                causal_mask.index_select(-2, keep_idx)
                .index_select(-1, keep_idx)
                .contiguous()
            )
        else:
            new_cm = None

    lazy = bool(cfg and cfg.get("_lazy_kv"))

    with _profile_stage(cfg, "state_drop_kv"):
        if past_key_values is not None:
            if lazy:
                pending = cfg.setdefault("_pending_drops", [])
                n_orig = cfg.get("_n_orig")
                if not pending:
                    if keep_mask.numel() == n_orig:
                        global_keep = keep_mask.clone()
                    else:
                        lazy = False
                else:
                    prior_global = pending[-1]
                    prior_orig_idx = prior_global.nonzero(as_tuple=True)[0]
                    if prior_orig_idx.numel() != keep_mask.numel():
                        lazy = False
                    else:
                        global_keep = prior_global.clone()
                        drop_orig = prior_orig_idx[~keep_mask]
                        global_keep[drop_orig] = False
                if lazy:
                    pending.append(global_keep)
                    cfg["_max_layer_done"] = max(
                        cfg.get("_max_layer_done", -1), int(layer_idx_done_until)
                    )

            if not lazy:
                for li in range(layer_idx_done_until + 1):
                    if hasattr(past_key_values, "key_cache") and li < len(past_key_values.key_cache):
                        past_key_values.key_cache[li] = (
                            past_key_values.key_cache[li][:, :, keep_idx, :].contiguous()
                        )
                        past_key_values.value_cache[li] = (
                            past_key_values.value_cache[li][:, :, keep_idx, :].contiguous()
                        )

    return new_hs, new_cp, new_pi, new_pos_emb, new_cm


def _finalize_lazy_kv(past_key_values: Optional[DynamicCache], cfg: Optional[dict]) -> None:
    """Apply deferred KV-cache slices once at the end of prefill."""
    if past_key_values is None or cfg is None:
        return
    pending = cfg.get("_pending_drops")
    if not pending:
        return

    with _profile_stage(cfg, "kv_finalize"):
        final_global = pending[-1]
        n_orig = int(final_global.numel())
        n_final = int(final_global.sum().item())
        if n_final == n_orig:
            return

        layer_drop_idx = cfg.get("_layer_drop_idx_at_call") or {}
        num_cache_layers = len(getattr(past_key_values, "key_cache", []) or [])

        for li in range(num_cache_layers):
            cache_k = past_key_values.key_cache[li]
            cur_len = int(cache_k.shape[-2])
            drops_at_call = int(layer_drop_idx.get(li, 0))
            if drops_at_call == 0:
                sub_mask = final_global
            else:
                prior_global = pending[drops_at_call - 1]
                prior_idx = prior_global.nonzero(as_tuple=True)[0]
                sub_mask = final_global[prior_idx]

            if sub_mask.numel() != cur_len:
                continue
            if int(sub_mask.sum().item()) == cur_len:
                continue

            keep_idx = sub_mask.nonzero(as_tuple=True)[0]
            past_key_values.key_cache[li] = cache_k[:, :, keep_idx, :].contiguous()
            past_key_values.value_cache[li] = (
                past_key_values.value_cache[li][:, :, keep_idx, :].contiguous()
            )


def _patched_forward(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[List[torch.FloatTensor]] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    cache_position: Optional[torch.LongTensor] = None,
):
    cfg = getattr(self, "_inner_cfg", None)

    output_attentions = (
        output_attentions if output_attentions is not None else self.config.output_attentions
    )
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    )
    use_cache = use_cache if use_cache is not None else self.config.use_cache
    return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

    if self.gradient_checkpointing and self.training and use_cache:
        use_cache = False

    if use_cache and past_key_values is None and not torch.jit.is_tracing():
        past_key_values = DynamicCache()

    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)

    if cache_position is None:
        past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
        cache_position = torch.arange(
            past_seen, past_seen + inputs_embeds.shape[1], device=inputs_embeds.device
        )

    if position_ids is None:
        position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
    elif position_ids.dim() == 2:
        position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

    causal_mask = self._update_causal_mask(
        attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions
    )

    hidden_states = inputs_embeds
    position_embeddings = self.rotary_emb(hidden_states, position_ids)

    all_hidden_states = () if output_hidden_states else None
    all_self_attns = () if output_attentions else None
    next_decoder_cache = None

    is_prefill = inputs_embeds.shape[1] > 1
    do_inner_qaware = bool(cfg and is_prefill and cfg.get("do_inner_qaware"))
    l_mid = int(cfg.get("L_mid", 14)) if cfg else 14
    p_pct = float(cfg.get("P_percent", 0.0)) if cfg else 0.0
    qaware_layer_count = int(cfg.get("qaware_layer_count", 0)) if cfg else 0
    audio_id = int(cfg.get("audio_token_id", -1)) if cfg else -1
    video_id = int(cfg.get("video_token_id", -1)) if cfg else -1
    qaware_last_query_only = (
        bool(cfg.get("last_query_only", True))
        if cfg is not None and "last_query_only" in cfg
        else _env_flag("INNER_Q_LAST_QUERY_ONLY", "1")
    )
    force_causal = (
        bool(cfg.get("force_causal", True))
        if cfg is not None and "force_causal" in cfg
        else _env_flag("INNER_SCORE_FORCE_CAUSAL", "1")
    )
    lazy_kv_opt = (
        bool(cfg.get("lazy_kv", True))
        if cfg is not None and "lazy_kv" in cfg
        else _env_flag("INNER_PATCH_FAST_V2_LAZY_KV", "1")
    )

    av_mask = None
    if do_inner_qaware:
        pre_mask = cfg.get("av_mask_after_prune") if cfg else None
        if pre_mask is not None and pre_mask.numel() == hidden_states.shape[1]:
            av_mask = pre_mask.to(hidden_states.device)
        elif input_ids is not None and audio_id >= 0 and video_id >= 0:
            am = _build_av_mask(input_ids, audio_id, video_id)
            if am.numel() == hidden_states.shape[1]:
                av_mask = am

    if av_mask is None:
        do_inner_qaware = False

    lazy_kv = is_prefill and do_inner_qaware and lazy_kv_opt
    if cfg is not None and is_prefill:
        _reset_cfg_profile(cfg)
    if cfg is not None and lazy_kv:
        cfg["_lazy_kv"] = True
        cfg["_n_orig"] = int(hidden_states.shape[1])
        cfg["_pending_drops"] = []
        cfg["_layer_drop_idx_at_call"] = {}
        cfg["_max_layer_done"] = -1

    qaware_done = 0
    if cfg is not None and is_prefill and av_mask is not None:
        cfg["_inner_debug"] = {
            "initial_n_av": int(av_mask.sum().item()),
            "final_n_av": int(av_mask.sum().item()),
            "qaware_layers_applied": 0,
            "fast_v2_lazy_kv": bool(lazy_kv),
        }

    # Record per-layer token count for exact layer-weighted FLOPs calculation.
    if cfg is not None and is_prefill:
        cfg["_layer_tokens"] = []

    for layer_idx, decoder_layer in enumerate(self.layers):
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        if cfg is not None and is_prefill:
            cfg["_layer_tokens"].append(int(hidden_states.shape[1]))

        if lazy_kv and cfg is not None:
            cfg["_layer_drop_idx_at_call"][layer_idx] = len(cfg.get("_pending_drops", []))

        qaware_layer_active = (
            do_inner_qaware
            and layer_idx >= l_mid
            and qaware_done < qaware_layer_count
        )
        need_attn = qaware_layer_active and not qaware_last_query_only
        qaware_last_score = None
        if qaware_layer_active and qaware_last_query_only:
            qaware_last_score = _last_query_attention_score(
                decoder_layer,
                hidden_states,
                causal_mask,
                position_embeddings,
                cfg,
            )
            if qaware_last_score is None:
                need_attn = True

        if self.gradient_checkpointing and self.training:
            layer_outputs = self._gradient_checkpointing_func(
                decoder_layer.__call__,
                hidden_states,
                causal_mask,
                position_ids,
                past_key_values,
                need_attn,
                use_cache,
                cache_position,
                position_embeddings,
            )
        else:
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                output_attentions=need_attn,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )

        hidden_states = layer_outputs[0]
        attn_weights = layer_outputs[1] if need_attn else None
        if attn_weights is not None and force_causal:
            attn_weights = _renormalize_causal_attention(attn_weights)
        if use_cache:
            next_decoder_cache = layer_outputs[2 if need_attn else 1]

        if (
            do_inner_qaware
            and layer_idx >= l_mid
            and qaware_done < qaware_layer_count
            and (attn_weights is not None or qaware_last_score is not None)
        ):
            n_now = hidden_states.shape[1]
            if av_mask is not None and av_mask.numel() == n_now:
                if qaware_last_score is not None and qaware_last_score.numel() == n_now:
                    last_score = qaware_last_score
                    if cfg is not None:
                        cfg.setdefault("_inner_debug", {})["qaware_score_mode"] = "last_query_only"
                else:
                    last_score = attn_weights[0, :, -1, :].mean(dim=0).float()
                    if cfg is not None:
                        cfg.setdefault("_inner_debug", {})["qaware_score_mode"] = "full_attention"
                av_idx = av_mask.nonzero(as_tuple=True)[0]
                n_av = int(av_idx.numel())
                n_drop = int(p_pct * n_av)
                if 0 < n_drop < n_av:
                    av_scores = last_score[av_idx]
                    bottom_local = torch.topk(av_scores, n_drop, largest=False).indices
                    global_keep = torch.ones(n_now, dtype=torch.bool, device=hidden_states.device)
                    global_keep[av_idx[bottom_local]] = False
                    (
                        hidden_states,
                        cache_position,
                        position_ids,
                        position_embeddings,
                        causal_mask,
                    ) = _drop_tokens_in_state(
                        global_keep,
                        hidden_states,
                        cache_position,
                        position_ids,
                        position_embeddings,
                        causal_mask,
                        past_key_values,
                        layer_idx,
                        cfg,
                    )
                    av_mask = av_mask[global_keep]
                    if cfg is not None:
                        cfg.setdefault("_inner_debug", {})["final_n_av"] = int(av_mask.sum().item())
            qaware_done += 1
            if cfg is not None:
                cfg.setdefault("_inner_debug", {})["qaware_layers_applied"] = int(qaware_done)
            del attn_weights
            attn_weights = None

    if cfg is not None and is_prefill and av_mask is not None:
        cfg.setdefault("_inner_debug", {})["final_n_av"] = int(av_mask.sum().item())
        cfg.setdefault("_inner_debug", {})["final_seq_len"] = int(hidden_states.shape[1])

    if lazy_kv:
        _finalize_lazy_kv(past_key_values, cfg)

    hidden_states = self.norm(hidden_states)
    if output_hidden_states:
        all_hidden_states += (hidden_states,)

    next_cache = next_decoder_cache if use_cache else None

    if not return_dict:
        return tuple(
            v
            for v in [hidden_states, next_cache, all_hidden_states, all_self_attns]
            if v is not None
        )
    return BaseModelOutputWithPast(
        last_hidden_state=hidden_states,
        past_key_values=next_cache,
        hidden_states=all_hidden_states,
        attentions=all_self_attns,
    )


def install_inner_patch() -> None:
    """Install the A-PACK inner-LLM pruning patch on ``Qwen2_5OmniThinkerTextModel``."""
    global _PATCHED
    if _PATCHED:
        return
    if not hasattr(Qwen2_5OmniThinkerTextModel, "_original_forward"):
        Qwen2_5OmniThinkerTextModel._original_forward = Qwen2_5OmniThinkerTextModel.forward
    Qwen2_5OmniThinkerTextModel.forward = _patched_forward
    _PATCHED = True


def uninstall_inner_patch() -> None:
    """Restore the original ``Qwen2_5OmniThinkerTextModel.forward``."""
    global _PATCHED
    if not _PATCHED:
        return
    if hasattr(Qwen2_5OmniThinkerTextModel, "_original_forward"):
        Qwen2_5OmniThinkerTextModel.forward = Qwen2_5OmniThinkerTextModel._original_forward
        del Qwen2_5OmniThinkerTextModel._original_forward
    _PATCHED = False
