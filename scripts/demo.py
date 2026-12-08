#!/usr/bin/env python3
"""Single-video A-PACK demo: one video + question -> answer + kept-token & efficiency stats.

Example:
    python scripts/demo.py \\
        --video /path/to/example.mp4 \\
        --question "What is happening in the video?" \\
        --model-path Qwen/Qwen2.5-Omni-7B \\
        --config configs/qwen25_omni_7b_flops25.yaml
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

# Allow running directly without editable install
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from apack.config import load_apack_config
from apack.eval.media import build_video_element, check_video_has_audio
from apack.eval.metrics import measure_generate
from apack.loader import load_apack_model


DEFAULT_SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run A-PACK on a single video and question.")
    p.add_argument("--video", type=str, required=True, help="Path to input video file.")
    p.add_argument(
        "--question",
        type=str,
        default="Describe the video in detail, including both visual and audio cues.",
        help="Question or instruction for the video.",
    )
    p.add_argument(
        "--model-path",
        type=str,
        default=os.environ.get("APACK_MODEL_PATH", "Qwen/Qwen2.5-Omni-7B"),
        help="HuggingFace model ID or local model directory.",
    )
    p.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to an A-PACK YAML/JSON config file (e.g., configs/qwen25_omni_7b_flops25.yaml).",
    )
    p.add_argument("--model-size", type=str, default="7b", choices=["7b", "3b"])
    p.add_argument("--flops-tier", type=str, default="25", choices=["35", "25"])
    p.add_argument("--no-pruning", action="store_true", help="Run uncompressed baseline.")
    p.add_argument("--device-map", type=str, default="cuda:0")
    p.add_argument("--attn-implementation", type=str, default="flash_attention_2")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--max-pixels", type=int, default=None)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--no-audio", action="store_true", help="Disable audio-in-video input.")
    p.add_argument("--disable-talker", action="store_true", help="Drop unused speech talker modules.")
    p.add_argument(
        "--no-skip-audio-logits",
        action="store_true",
        help="Disable audio-encoder attention-logit skip optimization.",
    )
    p.add_argument("--json-out", type=str, default=None, help="Optional path to save output JSON.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not os.path.exists(args.video):
        raise SystemExit(f"Video file not found: {args.video}")

    cfg = load_apack_config(
        args.config,
        model_size=args.model_size,
        flops_tier=args.flops_tier,
        apply_env=True,
    )
    if args.disable_talker:
        cfg.disable_talker = True
    if args.no_skip_audio_logits:
        cfg.skip_audio_attn_logits = False

    max_frames = args.max_frames if args.max_frames is not None else cfg.max_frames
    max_pixels = args.max_pixels if args.max_pixels is not None else cfg.video_max_pixels

    model, processor = load_apack_model(
        args.model_path,
        config=cfg,
        enable_pruning=not args.no_pruning,
        device_map=args.device_map,
        attn_implementation=args.attn_implementation,
    )

    from qwen_omni_utils import process_mm_info

    use_audio = (not args.no_audio) and check_video_has_audio(args.video)
    video_ele = build_video_element(args.video, max_frames=max_frames, max_pixels=max_pixels)
    conversation = [
        {"role": "system", "content": [{"type": "text", "text": DEFAULT_SYSTEM_PROMPT}]},
        {"role": "user", "content": [video_ele, {"type": "text", "text": args.question}]},
    ]

    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=use_audio)
    if videos and len(videos) > 0 and hasattr(model, "thinker"):
        model.thinker.nframes = videos[0].shape[0]

    inputs = processor(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=use_audio,
    )
    inputs = inputs.to(model.device).to(model.dtype)

    gen_kwargs = {
        "return_audio": False,
        "eos_token_id": processor.tokenizer.eos_token_id,
        "pad_token_id": processor.tokenizer.pad_token_id,
        "do_sample": False,
        "thinker_do_sample": False,
        "thinker_max_new_tokens": int(args.max_new_tokens),
        "use_cache": True,
    }

    answer, metrics = measure_generate(
        model,
        inputs,
        processor,
        generate_kwargs=gen_kwargs,
        use_audio_in_video=use_audio,
        mcq_stop_after_option=False,
        measure_ttft_breakdown=True,
    )

    thinker_debug = getattr(getattr(model, "thinker", None), "_last_prune_debug", {}) or {}
    token_stats = thinker_debug.get("token_stats", {}) if isinstance(thinker_debug, dict) else {}
    inner_debug = thinker_debug.get("inner_debug", {}) if isinstance(thinker_debug, dict) else {}

    report = {
        "video": args.video,
        "question": args.question,
        "use_audio_in_video": use_audio,
        "pruning_enabled": not args.no_pruning,
        "answer": answer,
        "token_stats": {
            "n_input_tokens": metrics.n_input_tokens,
            "n_prefill_tokens_final": metrics.n_prefill_tokens,
            "n_output_tokens": metrics.n_output_tokens,
            "before_llm_retained_ratio": metrics.before_llm_retained_ratio,
            "final_retained_ratio": metrics.retained_ratio,
            "n_video_input": token_stats.get("n_video_input"),
            "n_audio_input": token_stats.get("n_audio_input"),
            "n_video_kept_pre_llm": token_stats.get("n_video_kept"),
            "n_av_kept_after_inner": token_stats.get("n_av_kept_after_inner"),
            "inner_qaware_layers_applied": inner_debug.get("qaware_layers_applied"),
            "prefill_layer_tokens": metrics.prefill_layer_tokens,
        },
        "efficiency": {
            "flops_ratio": metrics.flops_ratio,
            "prefilling_flops": metrics.prefilling_flops,
            "uncompressed_prefilling_flops": metrics.uncompressed_prefilling_flops,
            "ttft_ms": metrics.ttft_ms,
            "ttft_vision_tower_ms": metrics.ttft_vision_tower_ms,
            "ttft_llm_backbone_ms": metrics.ttft_llm_backbone_ms,
            "ttft_other_ms": metrics.ttft_other_ms,
            "decoding_time_ms": metrics.decoding_time_ms,
            "decoding_throughput_tokens_s": metrics.decoding_throughput_tokens_s,
            "latency_ms": metrics.latency_ms,
            "gpu_memory_mb": metrics.gpu_memory_mb,
        },
    }

    print("\n=== Answer ===")
    print(answer)
    print("\n=== Kept-Token & Efficiency Stats ===")
    print(json.dumps(report["token_stats"], indent=2))
    print(json.dumps(report["efficiency"], indent=2))

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
