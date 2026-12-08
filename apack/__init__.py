"""A-PACK: Training-free audio-visual token pruning for Qwen2.5-Omni."""
from .config import APackConfig, load_apack_config
from .eval import (
    GenerateMetrics,
    aggregate_metrics,
    compute_flops,
    compute_flops_layer_weighted,
    compute_prefilling_flops,
    compute_prefilling_flops_layer_weighted,
    estimate_apack_prefill_flops_ratio,
    measure_generate,
)
from .loader import apply_torch21_compat, attach_apack, load_apack_model
from .pruning import APackPruner, PreLLMPruner

__version__ = "0.1.0"

__all__ = [
    "APackConfig",
    "APackPruner",
    "GenerateMetrics",
    "PreLLMPruner",
    "aggregate_metrics",
    "apply_torch21_compat",
    "attach_apack",
    "compute_flops",
    "compute_flops_layer_weighted",
    "compute_prefilling_flops",
    "compute_prefilling_flops_layer_weighted",
    "estimate_apack_prefill_flops_ratio",
    "load_apack_config",
    "load_apack_model",
    "measure_generate",
]
