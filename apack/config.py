"""Configuration schema and canonical presets for A-PACK on Qwen2.5-Omni."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "on")


@dataclass
class APackConfig:
    """Hyperparameters for A-PACK pre-LLM and inner-LLM token pruning.

    Defaults correspond to the canonical 25% prefill-FLOPs tier on
    Qwen2.5-Omni-7B (R_pre=0.35, P=15%, L_mid=14, L_steps=14).
    """

    # Model / backbone geometry (auto-inferred from loaded model when None)
    model_size: str = "7b"  # "7b" or "3b" (informational / preset tag)
    flops_tier: str = "25"  # "35" or "25" (informational / preset tag)
    num_layers: Optional[int] = None  # 28 for 7B, 36 for 3B

    # Pre-LLM pruning budget & frame-budget capping
    r_pre: float = 0.35  # Target pre-LLM AV retention ratio (CKA_TOTAL_RETENTION)
    frame_ratio_min: float = 0.01  # Minimum per-frame retention floor
    frame_ratio_max_factor: float = 2.0  # Max per-frame cap = factor * r_pre
    frame_ratio_max: Optional[float] = None  # Explicit cap override if set

    # CoSeLECT temporal segmentation & subclip weighting
    coselect_tau_sim: float = 0.97
    coselect_gauss_sigma: float = 1.0
    coselect_min_len: int = 2
    coselect_max_len: int = 8
    coselect_enforce_max: bool = False
    coselect_use_duration_weight: bool = True
    coselect_use_w_as_visual: bool = True
    coselect_score_norm: str = "minmax"

    # Cross-modal frame importance scoring (LLD-CKA + adaptive L2-CKA)
    cka_window_size: int = 3
    visual_weight: float = 0.9
    anchor_priority: float = 0.3
    frame_score_mode: str = "adaptive_l2_cka"  # "adaptive_l2_cka" | "base"
    frame_score_alpha: float = 0.90
    frame_score_cka_mean_max: float = 0.7763

    # Chunked exact L2 cross-modal distance (same math, bounded peak VRAM)
    distance_chunk: bool = True
    distance_video_chunk: int = 2048
    distance_audio_chunk: int = 2048
    distance_chunk_threshold: int = 8_000_000

    # Per-frame token selection (DA-FPS on anchors, low-cos on non-anchors)
    da_fps_k: int = 5
    da_fps_coverage_thr: float = 0.8
    da_fps_power: float = 0.5
    nonanchor_mode: str = "cos"  # "cos" | "da_fps"
    nonanchor_policy: str = "low_cos"  # "low_cos" | "high_cos"

    # Inner-LLM iterative query-aware pruning
    l_mid: int = 14  # 14 for 7B (28 layers), 18 for 3B (36 layers)
    p_percent: float = 15.0  # Bottom-P% AV tokens dropped per layer (10.0 or 15.0)
    l_steps: Optional[int] = 14  # Number of pruning layers (14 for 7B, 18 for 3B)
    end_target_ratio: float = 0.1028  # Used only when l_steps is None
    prefill_retention_max: float = 0.99  # Skip inner pruning if prefill AV ret > this
    last_query_only: bool = True  # O(N) last-query attention scorer
    force_causal: bool = True
    lazy_kv: bool = True  # Fast-v2 deferred KV cache slicing at end of prefill

    # Audio-encoder optimization: skip unused audio HxTxT softmax and per-layer empty_cache
    skip_audio_attn_logits: bool = True

    # Memory / debug options
    disable_talker: bool = False  # Set True to drop speech talker in text-only runs
    collect_debug: bool = True
    light_debug: bool = True

    # Recommended video preprocessing defaults (matching paper evaluation)
    max_frames: int = 128
    video_max_pixels: int = 100352

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "APackConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)

    @classmethod
    def from_file(cls, path: str | Path) -> "APackConfig":
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() == ".json":
            data = json.loads(text)
        else:
            try:
                import yaml
            except ImportError as exc:
                raise ImportError(
                    "PyYAML is required to load YAML config files (`pip install PyYAML`)."
                ) from exc
            data = yaml.safe_load(text) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Expected mapping in config file {p}, got {type(data).__name__}")
        return cls.from_dict(data)

    @classmethod
    def preset(cls, model_size: str = "7b", flops_tier: str = "25") -> "APackConfig":
        """Build one of the four canonical A-PACK presets.

        Supported combinations:
          - model_size: "7b" (L_mid=14, L_steps=14, 28 layers) or "3b" (L_mid=18, L_steps=18, 36 layers)
          - flops_tier: "35" (R_pre=0.50, P=10%) or "25" (R_pre=0.35, P=15%)
        """
        ms = str(model_size).strip().lower()
        tier = str(flops_tier).strip().lower().replace("%", "")
        if ms not in ("7b", "3b"):
            raise ValueError(f"Unsupported model_size={model_size!r}; expected '7b' or '3b'.")
        if tier not in ("35", "25"):
            raise ValueError(f"Unsupported flops_tier={flops_tier!r}; expected '35' or '25'.")

        num_layers = 28 if ms == "7b" else 36
        l_mid = 14 if ms == "7b" else 18
        l_steps = num_layers - l_mid
        if tier == "35":
            r_pre = 0.50
            p_percent = 10.0
        else:
            r_pre = 0.35
            p_percent = 15.0
        end_target_ratio = round((1.0 - p_percent / 100.0) ** l_steps, 4)

        return cls(
            model_size=ms,
            flops_tier=tier,
            num_layers=num_layers,
            r_pre=r_pre,
            l_mid=l_mid,
            p_percent=p_percent,
            l_steps=l_steps,
            end_target_ratio=end_target_ratio,
        )

    def apply_env_overrides(self) -> "APackConfig":
        """Apply optional environment-variable overrides in place and return self."""
        float_map = {
            "APACK_R_PRE": "r_pre",
            "CKA_TOTAL_RETENTION": "r_pre",
            "APACK_P_PERCENT": "p_percent",
            "INNER_Q_P_PERCENT": "p_percent",
            "INNER_Q_PREFILL_RETENTION_MAX": "prefill_retention_max",
            "CKA_FRAME_RATIO_MIN": "frame_ratio_min",
            "CKA_FRAME_RATIO_MAX_FACTOR": "frame_ratio_max_factor",
            "CKA_V2_FRAME_SCORE_ALPHA": "frame_score_alpha",
            "CKA_V2_FRAME_SCORE_CKA_MEAN_MAX": "frame_score_cka_mean_max",
            "COSELECT_TAU_SIM": "coselect_tau_sim",
            "V2_VISUAL_WEIGHT": "visual_weight",
            "V2_ANCHOR_PRIORITY": "anchor_priority",
        }
        int_map = {
            "APACK_L_MID": "l_mid",
            "INNER_AV_L_MID": "l_mid",
            "APACK_L_STEPS": "l_steps",
            "INNER_Q_L_STEPS_OVERRIDE": "l_steps",
            "THINKER_NUM_LAYERS": "num_layers",
            "QWEN_MAX_FRAMES": "max_frames",
            "VIDEO_MAX_PIXELS": "video_max_pixels",
            "QWEN_VIDEO_MAX_PIXELS": "video_max_pixels",
        }
        bool_map = {
            "APACK_SKIP_AUDIO_ATTN_LOGITS": "skip_audio_attn_logits",
            "APACK_DISABLE_TALKER": "disable_talker",
            "INNER_PATCH_FAST_V2_LAZY_KV": "lazy_kv",
            "INNER_Q_LAST_QUERY_ONLY": "last_query_only",
            "INNER_SCORE_FORCE_CAUSAL": "force_causal",
            "PRUNE_DEBUG": "collect_debug",
            "PRUNE_DEBUG_LIGHT": "light_debug",
        }
        for env_key, attr in float_map.items():
            raw = os.environ.get(env_key, "").strip()
            if raw:
                setattr(self, attr, float(raw))
        for env_key, attr in int_map.items():
            raw = os.environ.get(env_key, "").strip()
            if raw:
                setattr(self, attr, int(round(float(raw))))
        for env_key, attr in bool_map.items():
            raw = os.environ.get(env_key, "").strip()
            if raw:
                setattr(self, attr, _parse_bool(raw))
        return self


def load_apack_config(
    config_path: Optional[str | Path] = None,
    *,
    model_size: str = "7b",
    flops_tier: str = "25",
    apply_env: bool = True,
) -> APackConfig:
    """Load an APackConfig from a file or canonical preset, then optionally apply env overrides."""
    if config_path is not None:
        cfg = APackConfig.from_file(config_path)
    else:
        cfg = APackConfig.preset(model_size=model_size, flops_tier=flops_tier)
    if apply_env:
        cfg.apply_env_overrides()
    return cfg
