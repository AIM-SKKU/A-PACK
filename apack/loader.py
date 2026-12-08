"""Model loading and A-PACK attachment utilities for Qwen2.5-Omni 7B / 3B."""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Optional, Tuple

import torch

from .config import APackConfig, load_apack_config
from .pruning import APackPruner


def apply_torch21_compat() -> None:
    """Apply lightweight compatibility shims required when running torch 2.1.2
    with Transformers 4.52.x."""
    if not hasattr(torch, "get_default_device"):
        torch.get_default_device = lambda: torch.device("cpu")  # type: ignore[attr-defined]


def _infer_thinker_num_layers(model, fallback: int = 28) -> int:
    thinker = getattr(model, "thinker", None)
    text_model = getattr(thinker, "model", None)
    layers = getattr(text_model, "layers", None)
    if layers is not None:
        try:
            return int(len(layers))
        except TypeError:
            pass
    for obj in (
        getattr(getattr(getattr(model, "config", None), "thinker_config", None), "text_config", None),
        getattr(getattr(thinker, "config", None), "text_config", None),
        getattr(text_model, "config", None),
    ):
        val = getattr(obj, "num_hidden_layers", None)
        if val is not None:
            return int(val)
    return int(fallback)


def _extract_chat_role_ids(processor) -> dict[str, int]:
    vocab = processor.tokenizer.get_vocab()
    return {
        "im_start": int(vocab.get("<|im_start|>", 151644)),
        "im_end": int(vocab.get("<|im_end|>", 151645)),
        "user": int(processor.tokenizer.encode("user", add_special_tokens=False)[0]),
    }


def _drop_unused_talker(model) -> None:
    had_talker = (
        hasattr(model, "talker")
        or hasattr(model, "token2wav")
        or bool(getattr(model, "has_talker", False))
    )
    if not had_talker:
        return
    if hasattr(model, "disable_talker"):
        model.disable_talker()
    else:
        for name in ("talker", "token2wav"):
            if hasattr(model, name):
                delattr(model, name)
        if hasattr(model, "has_talker"):
            model.has_talker = False
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def attach_apack(
    model,
    processor,
    config: Optional[APackConfig] = None,
) -> APackPruner:
    """Attach A-PACK (pre-LLM + inner-LLM pruning + audio-encoder optimization) to a loaded
    ``apack.modeling.Qwen2_5OmniForConditionalGeneration`` model.

    Returns the attached ``APackPruner`` instance.
    """
    from .modeling import set_skip_audio_attn_logits

    cfg = config if config is not None else APackConfig()
    num_layers = cfg.num_layers if cfg.num_layers is not None else _infer_thinker_num_layers(model)
    l_mid = int(cfg.l_mid)
    l_steps = cfg.l_steps if cfg.l_steps is not None else max(0, num_layers - l_mid)

    # Configure audio-encoder attention-logit skip optimization (enabled by default).
    set_skip_audio_attn_logits(bool(cfg.skip_audio_attn_logits))

    pruner = APackPruner(
        total_retention_ratio=cfg.r_pre,
        frame_ratio_min=cfg.frame_ratio_min,
        frame_ratio_max_factor=cfg.frame_ratio_max_factor,
        frame_ratio_max=cfg.frame_ratio_max,
        coselect_tau_sim=cfg.coselect_tau_sim,
        coselect_gauss_sigma=cfg.coselect_gauss_sigma,
        coselect_min_len=cfg.coselect_min_len,
        coselect_max_len=cfg.coselect_max_len,
        coselect_enforce_max=cfg.coselect_enforce_max,
        coselect_use_duration_weight=cfg.coselect_use_duration_weight,
        coselect_use_w_as_visual=cfg.coselect_use_w_as_visual,
        coselect_score_norm=cfg.coselect_score_norm,
        window_size=cfg.cka_window_size,
        visual_weight=cfg.visual_weight,
        anchor_priority=cfg.anchor_priority,
        frame_score_mode=cfg.frame_score_mode,
        frame_score_alpha=cfg.frame_score_alpha,
        frame_score_cka_mean_max=cfg.frame_score_cka_mean_max,
        distance_chunk=cfg.distance_chunk,
        distance_video_chunk=cfg.distance_video_chunk,
        distance_audio_chunk=cfg.distance_audio_chunk,
        distance_chunk_threshold=cfg.distance_chunk_threshold,
        da_fps_k=cfg.da_fps_k,
        da_fps_coverage_thr=cfg.da_fps_coverage_thr,
        da_fps_power=cfg.da_fps_power,
        nonanchor_mode=cfg.nonanchor_mode,
        nonanchor_policy=cfg.nonanchor_policy,
        chat_role_ids=_extract_chat_role_ids(processor),
        collect_debug=cfg.collect_debug,
        light_debug=cfg.light_debug,
        l_mid=l_mid,
        num_layers=num_layers,
        p_percent=cfg.p_percent,
        l_steps=l_steps,
        end_target_ratio=cfg.end_target_ratio,
        prefill_retention_max=cfg.prefill_retention_max,
        last_query_only=cfg.last_query_only,
        force_causal=cfg.force_causal,
        lazy_kv=cfg.lazy_kv,
    )

    model.thinker._apack_pruner = pruner
    pruner.attach_thinker(model)

    if cfg.disable_talker:
        _drop_unused_talker(model)

    return pruner


def load_apack_model(
    model_path: str,
    *,
    config: Optional[APackConfig] = None,
    config_path: Optional[str | Path] = None,
    enable_pruning: bool = True,
    device_map: str = "cuda:0",
    torch_dtype="auto",
    attn_implementation: str = "flash_attention_2",
) -> Tuple[object, object]:
    """Load Qwen2.5-Omni (7B or 3B) and processor, optionally attaching A-PACK.

    Args:
        model_path: HuggingFace Hub model ID (e.g. ``Qwen/Qwen2.5-Omni-7B`` or
            ``Qwen/Qwen2.5-Omni-3B``) or local directory path.
        config: Optional ``APackConfig`` instance.
        config_path: Optional path to a YAML/JSON A-PACK config file (used if
            ``config`` is None).
        enable_pruning: When ``True`` (default), loads the A-PACK inline modeling
            and attaches ``APackPruner``. When ``False``, loads
            the uncompressed baseline model.
        device_map: Passed to ``from_pretrained`` (default ``"cuda:0"``).
        torch_dtype: Passed to ``from_pretrained`` (default ``"auto"``).
        attn_implementation: Attention implementation (default ``"flash_attention_2"``).

    Returns:
        ``(model, processor)``
    """
    apply_torch21_compat()

    from transformers import Qwen2_5OmniProcessor

    if enable_pruning:
        from .modeling import Qwen2_5OmniForConditionalGeneration, set_skip_audio_attn_logits

        cfg = config if config is not None else load_apack_config(config_path)
        set_skip_audio_attn_logits(bool(cfg.skip_audio_attn_logits))
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            device_map=device_map,
            attn_implementation=attn_implementation,
        )
        if (
            isinstance(device_map, str)
            and device_map.startswith("cuda")
            and torch.cuda.is_available()
            and model.device.type == "cpu"
        ):
            model = model.to(device_map)
        processor = Qwen2_5OmniProcessor.from_pretrained(model_path)
        attach_apack(model, processor, cfg)
        return model, processor

    from transformers import Qwen2_5OmniForConditionalGeneration as BaseQwen2_5Omni

    model = BaseQwen2_5Omni.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map=device_map,
        attn_implementation=attn_implementation,
    )
    if (
        isinstance(device_map, str)
        and device_map.startswith("cuda")
        and torch.cuda.is_available()
        and model.device.type == "cpu"
    ):
        model = model.to(device_map)
    processor = Qwen2_5OmniProcessor.from_pretrained(model_path)
    if config is not None and config.disable_talker:
        _drop_unused_talker(model)
    return model, processor
