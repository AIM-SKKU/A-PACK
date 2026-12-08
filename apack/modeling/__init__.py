"""A-PACK Qwen2.5-Omni modeling and inner-LLM pruning patch."""
from .inner_patch import (
    clear_inner_cfg,
    install_inner_patch,
    set_inner_cfg,
    uninstall_inner_patch,
)
from .modeling_qwen2_5_omni_apack import (
    Qwen2_5OmniForConditionalGeneration,
    Qwen2_5OmniThinkerForConditionalGeneration,
    Qwen2_5OmniThinkerTextModel,
    is_skip_audio_attn_logits_enabled,
    set_skip_audio_attn_logits,
)

__all__ = [
    "Qwen2_5OmniForConditionalGeneration",
    "Qwen2_5OmniThinkerForConditionalGeneration",
    "Qwen2_5OmniThinkerTextModel",
    "clear_inner_cfg",
    "install_inner_patch",
    "is_skip_audio_attn_logits_enabled",
    "set_inner_cfg",
    "set_skip_audio_attn_logits",
    "uninstall_inner_patch",
]
