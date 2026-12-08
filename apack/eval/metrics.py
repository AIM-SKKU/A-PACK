"""FLOPs, TTFT breakdown, memory, and token-retention measurement utilities."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import gc
import os
import re
import time
from typing import Optional, Sequence

import torch
from transformers import StoppingCriteria, StoppingCriteriaList


def compute_prefilling_flops_per_layer(n_tokens: int, d: int = 3584, m: int = 18944) -> float:
    """Prefill FLOPs for one transformer decoder layer at sequence length ``n_tokens``."""
    n = max(int(n_tokens), 1)
    return float(4 * n * d**2 + 2 * n**2 * d + 2 * n * d * m)


def compute_prefilling_flops(n_tokens: int, T: int = 28, d: int = 3584, m: int = 18944) -> float:
    """Prefill FLOPs when every transformer layer processes ``n_tokens``."""
    return float(T) * compute_prefilling_flops_per_layer(n_tokens, d=d, m=m)


def compute_prefilling_flops_layer_weighted(
    layer_tokens: Sequence[int], d: int = 3584, m: int = 18944
) -> float:
    """Exact prefill FLOPs summed over the per-layer token count schedule."""
    if not layer_tokens:
        return 0.0
    return float(
        sum(compute_prefilling_flops_per_layer(int(n), d=d, m=m) for n in layer_tokens)
    )


def compute_decoding_flops(
    n_tokens: int, T: int = 28, d: int = 3584, m: int = 18944, R: int = 100
) -> float:
    """Decode FLOPs for ``R`` generated tokens against KV length ``n_tokens``."""
    n = max(int(n_tokens), 1)
    return float(T * R * ((4 * d**2 + 2 * d * m) + 2 * (d * n + d * (R + 1) / 2)))


def compute_flops(
    n_tokens: int, T: int = 28, d: int = 3584, m: int = 18944, R: int = 100
) -> float:
    """Total (prefill + decode) FLOPs assuming a uniform token length across layers."""
    return (
        compute_prefilling_flops(n_tokens, T=T, d=d, m=m)
        + compute_decoding_flops(n_tokens, T=T, d=d, m=m, R=R)
    )


def compute_flops_layer_weighted(
    layer_tokens: Sequence[int], d: int = 3584, m: int = 18944, R: int = 100
) -> float:
    """Total FLOPs using the exact per-layer token schedule for prefill and final length for decode."""
    if not layer_tokens:
        return 0.0
    total = compute_prefilling_flops_layer_weighted(layer_tokens, d=d, m=m)
    n_final = max(int(layer_tokens[-1]), 1)
    total += compute_decoding_flops(n_final, T=len(layer_tokens), d=d, m=m, R=R)
    return float(total)


def estimate_apack_prefill_flops_ratio(
    n_av_tokens: int,
    n_text_tokens: int,
    *,
    r_pre: float,
    p_percent: float,
    l_mid: int,
    num_layers: int = 28,
    d: int = 3584,
    m: int = 18944,
) -> float:
    """Estimate A-PACK prefill-FLOPs ratio vs. uncompressed baseline for a given schedule."""
    n_orig = max(1, int(n_av_tokens) + int(n_text_tokens))
    n_av = max(1, int(round(n_av_tokens * float(r_pre))))
    p_frac = float(p_percent) / 100.0
    layer_tokens = []
    for layer_idx in range(int(num_layers)):
        layer_tokens.append(int(n_text_tokens) + n_av)
        if layer_idx >= int(l_mid):
            n_drop = int(p_frac * n_av)
            if 0 < n_drop < n_av:
                n_av -= n_drop
    pruned_flops = compute_prefilling_flops_layer_weighted(layer_tokens, d=d, m=m)
    full_flops = compute_prefilling_flops(n_orig, T=int(num_layers), d=d, m=m)
    return pruned_flops / max(full_flops, 1.0)


def _config_value(obj, key: str, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def infer_text_flops_params(thinker=None, inner_llm=None) -> dict[str, int]:
    """Infer text-decoder dimensions ``(T, d, m, R)`` from a loaded Qwen2.5-Omni model."""
    cfg = _config_value(inner_llm, "config")
    if _config_value(cfg, "hidden_size") is None:
        thinker_cfg = _config_value(thinker, "config")
        cfg = _config_value(
            _config_value(thinker_cfg, "thinker_config", thinker_cfg),
            "text_config",
            cfg,
        )
    return {
        "T": int(_config_value(cfg, "num_hidden_layers", 28) or 28),
        "d": int(_config_value(cfg, "hidden_size", 3584) or 3584),
        "m": int(_config_value(cfg, "intermediate_size", 18944) or 18944),
        "R": 100,
    }


@dataclass
class GenerateMetrics:
    prefilling_time_ms: float = 0.0
    ttft_ms: float = 0.0
    inner_prefill_time_ms: float = 0.0
    latency_ms: float = 0.0
    retained_ratio: float = 1.0
    gpu_memory_mb: float = 0.0
    flops: float = 0.0
    prefilling_flops: float = 0.0
    uncompressed_prefilling_flops: float = 0.0
    flops_ratio: float = 1.0
    before_llm_retained_ratio: float = 1.0
    ttft_vision_tower_ms: float = 0.0
    ttft_llm_backbone_ms: float = 0.0
    ttft_other_ms: float = 0.0
    decoding_time_ms: float = 0.0
    decoding_throughput_tokens_s: float = 0.0
    decoding_throughput_excluding_first_token_s: float = 0.0
    n_input_tokens: int = 0
    n_output_tokens: int = 0
    n_prefill_tokens: int = 0
    prefill_layer_tokens: Optional[list[int]] = None
    generation_stop_mode: str = ""

    def to_dict(self) -> dict:
        out = {
            "prefilling_time_ms": self.prefilling_time_ms,
            "ttft_ms": self.ttft_ms,
            "inner_prefill_time_ms": self.inner_prefill_time_ms,
            "latency_ms": self.latency_ms,
            "retained_ratio": self.retained_ratio,
            "gpu_memory_mb": self.gpu_memory_mb,
            "flops": self.flops,
            "prefilling_flops": self.prefilling_flops,
            "uncompressed_prefilling_flops": self.uncompressed_prefilling_flops,
            "flops_ratio": self.flops_ratio,
            "before_llm_retained_ratio": self.before_llm_retained_ratio,
            "ttft_vision_tower_ms": self.ttft_vision_tower_ms,
            "ttft_llm_backbone_ms": self.ttft_llm_backbone_ms,
            "ttft_other_ms": self.ttft_other_ms,
            "decoding_time_ms": self.decoding_time_ms,
            "decoding_throughput_tokens_s": self.decoding_throughput_tokens_s,
            "decoding_throughput_excluding_first_token_s": (
                self.decoding_throughput_excluding_first_token_s
            ),
            "n_input_tokens": self.n_input_tokens,
            "n_output_tokens": self.n_output_tokens,
            "n_prefill_tokens": self.n_prefill_tokens,
            "generation_stop_mode": self.generation_stop_mode,
        }
        if self.prefill_layer_tokens is not None:
            out["prefill_layer_tokens"] = self.prefill_layer_tokens
        return out


class _MCQOptionStoppingCriteria(StoppingCriteria):
    """Stop generation as soon as a multiple-choice option letter (A-F) is emitted."""

    _answer_re = re.compile(r"^[\s\"'`]*(?:\(?\s*)?([A-Fa-f])(?:[\s\).,:;]|$)")

    def __init__(self, tokenizer, prompt_len: int, min_new_tokens: int = 1):
        self.tokenizer = tokenizer
        self.prompt_len = int(prompt_len)
        self.min_new_tokens = int(min_new_tokens)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        del scores, kwargs
        if input_ids is None or input_ids.numel() == 0:
            return False
        seq = input_ids[0]
        if int(seq.numel()) - self.prompt_len < self.min_new_tokens:
            return False
        generated = seq[self.prompt_len :]
        if generated.numel() <= 0:
            return False
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        return bool(self._answer_re.match(text))


def _append_stopping_criteria(generate_kwargs: dict, criterion: StoppingCriteria) -> None:
    current = generate_kwargs.get("stopping_criteria")
    if current is None:
        generate_kwargs["stopping_criteria"] = StoppingCriteriaList([criterion])
    elif isinstance(current, StoppingCriteriaList):
        current.append(criterion)
    elif isinstance(current, list):
        generate_kwargs["stopping_criteria"] = StoppingCriteriaList([*current, criterion])
    else:
        generate_kwargs["stopping_criteria"] = StoppingCriteriaList([current, criterion])


def _extract_prefill_length(args, kwargs) -> Optional[int]:
    emb = kwargs.get("inputs_embeds", None)
    if emb is None and len(args) > 0 and torch.is_tensor(args[0]):
        emb = args[0]
    if emb is None:
        ids = kwargs.get("input_ids", None)
        if ids is not None and torch.is_tensor(ids):
            return int(ids.shape[1]) if ids.dim() >= 2 else int(ids.numel())
        return None
    if not torch.is_tensor(emb):
        return None
    return int(emb.shape[1]) if emb.dim() >= 2 else int(emb.numel())


def _env_flag(name: str, default: str = "0") -> bool:
    return str(os.environ.get(name, default)).strip().lower() in ("1", "true", "yes", "on")


def _cuda_sync_if_available() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _register_module_timer(module, marker: dict[str, float]):
    if module is None:
        return []

    def _pre_hook(_module, _inp):
        if marker.get("_active"):
            return
        _cuda_sync_if_available()
        marker["_active"] = 1.0
        marker["_start"] = time.perf_counter()

    def _forward_hook(_module, _inp, _out):
        if not marker.get("_active"):
            return
        _cuda_sync_if_available()
        start = marker.pop("_start", None)
        marker["_active"] = 0.0
        if start is not None:
            marker["total_ms"] = marker.get("total_ms", 0.0) + (
                time.perf_counter() - start
            ) * 1000.0

    return [
        module.register_forward_pre_hook(_pre_hook),
        module.register_forward_hook(_forward_hook),
    ]


def _extract_before_llm_retained_ratio(
    thinker,
    prune_stats: Optional[dict],
    n_prefill_tokens: int,
    n_input_tokens: int,
) -> float:
    debug = getattr(thinker, "_last_prune_debug", None)
    token_stats = debug.get("token_stats", {}) if isinstance(debug, dict) else {}
    for key in (
        "prefill_actual_total_retention",
        "before_llm_retained_ratio",
        "actual_total_retention",
    ):
        value = token_stats.get(key)
        if isinstance(value, (int, float)):
            return float(value)

    if prune_stats is not None:
        original = prune_stats.get("original_mask_size", 0)
        pruned = prune_stats.get("pruned_mask_size", 0)
        if isinstance(original, (int, float)) and isinstance(pruned, (int, float)) and original > 0:
            return float(pruned) / float(original)
    if n_input_tokens > 0:
        return float(n_prefill_tokens) / float(n_input_tokens)
    return 1.0


def measure_generate(
    model,
    inputs,
    processor,
    generate_kwargs: dict,
    use_audio_in_video: bool = True,
    *,
    mcq_stop_after_option: Optional[bool] = None,
    measure_ttft_breakdown: Optional[bool] = None,
    cuda_cleanup: Optional[bool] = None,
) -> tuple[str, GenerateMetrics]:
    """Run ``model.generate()`` and collect exact FLOPs, TTFT, throughput, and retention stats."""
    generate_kwargs = dict(generate_kwargs)
    stop_after_opt = (
        _env_flag("MCQ_STOP_AFTER_OPTION", "0")
        if mcq_stop_after_option is None
        else bool(mcq_stop_after_option)
    )
    do_ttft_breakdown = (
        _env_flag("MEASURE_TTFT_BREAKDOWN", "1")
        if measure_ttft_breakdown is None
        else bool(measure_ttft_breakdown)
    )
    do_inner_prefill = _env_flag("MEASURE_INNER_PREFILL", "1") or do_ttft_breakdown
    do_cuda_cleanup = (
        _env_flag("EVAL_CUDA_CLEANUP", "1")
        if cuda_cleanup is None
        else bool(cuda_cleanup)
    )

    generation_stop_mode = ""
    if stop_after_opt:
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is not None and hasattr(inputs, "input_ids"):
            prompt_len = int(inputs.input_ids.shape[-1])
            _append_stopping_criteria(
                generate_kwargs,
                _MCQOptionStoppingCriteria(tokenizer, prompt_len=prompt_len),
            )
            generation_stop_mode = "first_option"

    thinker = model.thinker if hasattr(model, "thinker") else model
    lm_head = thinker.lm_head if hasattr(thinker, "lm_head") else None
    inner_llm = thinker.model if hasattr(thinker, "model") else None

    if hasattr(thinker, "_last_prune_stats"):
        thinker._last_prune_stats = {}
    if hasattr(thinker, "_last_prune_debug"):
        thinker._last_prune_debug = {}
    active_pruner = getattr(thinker, "_apack_pruner", None)
    if active_pruner is not None and hasattr(active_pruner, "last_debug_info"):
        active_pruner.last_debug_info = {}

    if do_cuda_cleanup and torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    prefill_marker: dict[str, float] = {}

    def _lm_head_hook(_module, _inp, _out):
        if "t" not in prefill_marker:
            _cuda_sync_if_available()
            prefill_marker["t"] = time.perf_counter()

    lm_handle = lm_head.register_forward_hook(_lm_head_hook) if lm_head is not None else None

    prefill_len_marker: dict[str, int] = {}
    inner_prefill_marker: dict[str, float] = {}
    vision_tower_marker: dict[str, float] = {}
    timing_handles = []
    if do_ttft_breakdown:
        timing_handles.extend(
            _register_module_timer(getattr(thinker, "visual", None), vision_tower_marker)
        )

    def _inner_pre_hook(_module, args, kwargs):
        if "n" in prefill_len_marker:
            return
        n = _extract_prefill_length(args, kwargs)
        if n is not None and n > 1:
            if do_inner_prefill:
                _cuda_sync_if_available()
                inner_prefill_marker["start"] = time.perf_counter()
            prefill_len_marker["n"] = n

    def _inner_forward_hook(_module, _inp, _out):
        if "start" in inner_prefill_marker and "end" not in inner_prefill_marker:
            _cuda_sync_if_available()
            inner_prefill_marker["end"] = time.perf_counter()

    inner_handle = (
        inner_llm.register_forward_pre_hook(_inner_pre_hook, with_kwargs=True)
        if inner_llm is not None
        else None
    )
    inner_forward_handle = (
        inner_llm.register_forward_hook(_inner_forward_hook)
        if do_inner_prefill and inner_llm is not None
        else None
    )

    try:
        _cuda_sync_if_available()
        t_gen_start = time.perf_counter()
        cont = model.generate(
            **inputs,
            use_audio_in_video=use_audio_in_video,
            **generate_kwargs,
        )
        _cuda_sync_if_available()
        t_gen_end = time.perf_counter()
    finally:
        if lm_handle is not None:
            lm_handle.remove()
        if inner_handle is not None:
            inner_handle.remove()
        if inner_forward_handle is not None:
            inner_forward_handle.remove()
        for handle in timing_handles:
            handle.remove()
        if do_cuda_cleanup and torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()

    pruner_debug = getattr(active_pruner, "last_debug_info", None) if active_pruner is not None else None
    if isinstance(pruner_debug, dict) and pruner_debug:
        thinker._last_prune_debug = copy.deepcopy(pruner_debug)

    inner_debug = None
    inner_finegrain = None
    try:
        inner_cfg = getattr(inner_llm, "_inner_cfg", None) if inner_llm is not None else None
        if isinstance(inner_cfg, dict):
            inner_debug = inner_cfg.get("_inner_debug")
            inner_finegrain = inner_cfg.get("_finegrain_profile")
    except Exception:
        inner_debug = None
        inner_finegrain = None

    latency_ms = (t_gen_end - t_gen_start) * 1000.0
    prefilling_time_ms = (
        (prefill_marker["t"] - t_gen_start) * 1000.0 if "t" in prefill_marker else latency_ms
    )
    inner_prefill_time_ms = (
        (inner_prefill_marker["end"] - inner_prefill_marker["start"]) * 1000.0
        if "start" in inner_prefill_marker and "end" in inner_prefill_marker
        else 0.0
    )
    ttft_ms = prefilling_time_ms
    ttft_vision_tower_ms = (
        float(vision_tower_marker.get("total_ms", 0.0)) if do_ttft_breakdown else 0.0
    )
    ttft_llm_backbone_ms = inner_prefill_time_ms if do_ttft_breakdown else 0.0
    ttft_other_ms = (
        max(0.0, ttft_ms - ttft_vision_tower_ms - ttft_llm_backbone_ms)
        if do_ttft_breakdown
        else 0.0
    )
    gpu_memory_mb = (
        torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
    )

    prune_stats = None
    if hasattr(thinker, "_last_prune_stats"):
        ps = thinker._last_prune_stats
        if isinstance(ps, dict) and ps.get("original_mask_size", 0) > 0:
            prune_stats = ps

    inner_final_seq_len = None
    if isinstance(inner_debug, dict) and hasattr(thinker, "_last_prune_debug"):
        try:
            debug = thinker._last_prune_debug if isinstance(thinker._last_prune_debug, dict) else {}
            token_stats = debug.setdefault("token_stats", {})
            n_video = token_stats.get("n_video_input")
            n_audio = token_stats.get("n_audio_input")
            final_n_av = inner_debug.get("final_n_av")
            if all(isinstance(x, (int, float)) for x in (n_video, n_audio, final_n_av)):
                token_stats["prefill_actual_total_retention"] = token_stats.get("actual_total_retention")
                token_stats["n_av_kept_after_inner"] = int(final_n_av)
                token_stats["actual_total_retention"] = float(final_n_av) / max(
                    1.0, float(n_video + n_audio)
                )
            final_seq_len = inner_debug.get("final_seq_len")
            if isinstance(final_seq_len, (int, float)) and final_seq_len > 0:
                inner_final_seq_len = int(final_seq_len)
                token_stats["n_prefill_tokens_after_inner"] = inner_final_seq_len
            debug["inner_debug"] = inner_debug
            if isinstance(inner_finegrain, dict) and inner_finegrain:
                debug["inner_finegrain"] = dict(inner_finegrain)
            thinker._last_prune_debug = debug
            if active_pruner is not None and hasattr(active_pruner, "last_debug_info"):
                active_pruner.last_debug_info = copy.deepcopy(debug)
        except Exception:
            pass

    retained_ratio = 1.0
    if prune_stats is not None:
        retained_ratio = prune_stats["pruned_mask_size"] / prune_stats["original_mask_size"]

    n_input_tokens = int(inputs.input_ids[0].numel())
    n_mm_tokens = n_input_tokens
    if prune_stats is not None and prune_stats.get("pruned_mask_size", 0) > 0:
        n_mm_tokens = int(prune_stats["pruned_mask_size"])
    if inner_final_seq_len is not None:
        if prune_stats is not None and prune_stats.get("original_mask_size", 0) > 0:
            retained_ratio = inner_final_seq_len / prune_stats["original_mask_size"]
        n_mm_tokens = inner_final_seq_len

    before_llm_retained_ratio = _extract_before_llm_retained_ratio(
        thinker,
        prune_stats,
        n_prefill_tokens=n_mm_tokens,
        n_input_tokens=n_input_tokens,
    )

    layer_tokens = None
    try:
        inner_cfg = getattr(inner_llm, "_inner_cfg", None) if inner_llm is not None else None
        if isinstance(inner_cfg, dict):
            layer_tokens = inner_cfg.get("_layer_tokens")
    except Exception:
        layer_tokens = None

    flops_params = infer_text_flops_params(thinker=thinker, inner_llm=inner_llm)
    layer_tokens_int = None
    if layer_tokens:
        layer_tokens_int = [max(int(n), 1) for n in layer_tokens]
        flops = compute_flops_layer_weighted(
            layer_tokens_int,
            d=flops_params["d"],
            m=flops_params["m"],
            R=flops_params["R"],
        )
        prefilling_flops = compute_prefilling_flops_layer_weighted(
            layer_tokens_int,
            d=flops_params["d"],
            m=flops_params["m"],
        )
        uncompressed_prefilling_flops = compute_prefilling_flops(
            n_input_tokens,
            T=len(layer_tokens_int),
            d=flops_params["d"],
            m=flops_params["m"],
        )
    else:
        flops = compute_flops(
            n_mm_tokens,
            T=flops_params["T"],
            d=flops_params["d"],
            m=flops_params["m"],
            R=flops_params["R"],
        )
        prefilling_flops = compute_prefilling_flops(
            n_mm_tokens,
            T=flops_params["T"],
            d=flops_params["d"],
            m=flops_params["m"],
        )
        uncompressed_prefilling_flops = compute_prefilling_flops(
            n_input_tokens,
            T=flops_params["T"],
            d=flops_params["d"],
            m=flops_params["m"],
        )
    flops_ratio = (
        prefilling_flops / uncompressed_prefilling_flops
        if uncompressed_prefilling_flops > 0
        else 1.0
    )

    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, cont)
    ]
    answers = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    response = answers[0].strip() if answers and answers[0] else ""
    n_output_tokens = int(generated_ids_trimmed[0].numel()) if generated_ids_trimmed else 0
    decoding_time_ms = max(0.0, latency_ms - ttft_ms)
    decoding_throughput_tokens_s = (
        n_output_tokens / (decoding_time_ms / 1000.0)
        if decoding_time_ms > 0 and n_output_tokens > 0
        else 0.0
    )
    decoding_tokens_excl_first = max(n_output_tokens - 1, 0)
    decoding_throughput_excluding_first_token_s = (
        decoding_tokens_excl_first / (decoding_time_ms / 1000.0)
        if decoding_time_ms > 0 and decoding_tokens_excl_first > 0
        else 0.0
    )

    metrics = GenerateMetrics(
        prefilling_time_ms=prefilling_time_ms,
        ttft_ms=ttft_ms,
        inner_prefill_time_ms=inner_prefill_time_ms,
        latency_ms=latency_ms,
        retained_ratio=retained_ratio,
        gpu_memory_mb=gpu_memory_mb,
        flops=flops,
        prefilling_flops=prefilling_flops,
        uncompressed_prefilling_flops=uncompressed_prefilling_flops,
        flops_ratio=flops_ratio,
        before_llm_retained_ratio=before_llm_retained_ratio,
        ttft_vision_tower_ms=ttft_vision_tower_ms,
        ttft_llm_backbone_ms=ttft_llm_backbone_ms,
        ttft_other_ms=ttft_other_ms,
        decoding_time_ms=decoding_time_ms,
        decoding_throughput_tokens_s=decoding_throughput_tokens_s,
        decoding_throughput_excluding_first_token_s=decoding_throughput_excluding_first_token_s,
        n_input_tokens=n_input_tokens,
        n_output_tokens=n_output_tokens,
        n_prefill_tokens=n_mm_tokens,
        prefill_layer_tokens=layer_tokens_int,
        generation_stop_mode=generation_stop_mode,
    )
    return response, metrics


def aggregate_metrics(results: list[dict]) -> dict:
    """Aggregate per-sample metrics into summary statistics."""
    valid = [r for r in results if isinstance(r.get("latency_ms"), (int, float))]
    if not valid:
        return {}
    n = len(valid)
    out = {
        "avg_prefilling_time_ms": sum(r.get("prefilling_time_ms", 0.0) for r in valid) / n,
        "avg_ttft_ms": sum(r.get("ttft_ms", 0.0) for r in valid) / n,
        "avg_inner_prefill_time_ms": sum(r.get("inner_prefill_time_ms", 0.0) for r in valid) / n,
        "avg_latency_ms": sum(r.get("latency_ms", 0.0) for r in valid) / n,
        "avg_retained_ratio": sum(r.get("retained_ratio", 1.0) for r in valid) / n,
        "avg_gpu_memory_mb": sum(r.get("gpu_memory_mb", 0.0) for r in valid) / n,
        "max_gpu_memory_mb": max(r.get("gpu_memory_mb", 0.0) for r in valid),
        "avg_flops": sum(r.get("flops", 0.0) for r in valid) / n,
        "avg_n_input_tokens": sum(r.get("n_input_tokens", 0) for r in valid) / n,
        "avg_n_prefill_tokens": sum(r.get("n_prefill_tokens", 0) for r in valid) / n,
        "total_samples": n,
    }
    for key in (
        "prefilling_flops",
        "uncompressed_prefilling_flops",
        "flops_ratio",
        "before_llm_retained_ratio",
        "ttft_vision_tower_ms",
        "ttft_llm_backbone_ms",
        "ttft_other_ms",
        "decoding_time_ms",
        "decoding_throughput_tokens_s",
        "decoding_throughput_excluding_first_token_s",
    ):
        vals = [float(r[key]) for r in valid if isinstance(r.get(key), (int, float))]
        if vals:
            out[f"avg_{key}"] = sum(vals) / len(vals)
    return out
