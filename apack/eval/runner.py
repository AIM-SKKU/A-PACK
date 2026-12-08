"""Unified MCQ evaluation runner for AVUT, WorldSense, Daily-Omni, and Video-MME.

Usage:
    python -m apack.eval.runner \\
        --benchmark worldsense \\
        --config configs/qwen25_omni_7b_flops25.yaml \\
        --model-path Qwen/Qwen2.5-Omni-7B \\
        --data-path /path/to/worldsense_qa.json \\
        --video-dir /path/to/worldsense_videos \\
        --save-dir outputs/worldsense_7b_flops25
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import logging
import os
from pathlib import Path
import re
import traceback
from typing import Any, Dict, List, Optional, Tuple

import tqdm

from apack.config import APackConfig, load_apack_config
from apack.eval.media import build_video_element, check_video_has_audio
from apack.eval.metrics import aggregate_metrics, measure_generate
from apack.loader import load_apack_model


SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech. "
    "Please analyze the video carefully and select the most appropriate answer from the given options."
)


# ---------------------------------------------------------------------------
# Benchmark loaders
# ---------------------------------------------------------------------------

def _resolve_video_path(video_dir: str, *candidates: str) -> str:
    for rel in candidates:
        if not rel:
            continue
        p = rel if os.path.isabs(rel) else os.path.join(video_dir, rel)
        if os.path.exists(p):
            return p
    first = next((c for c in candidates if c), "")
    return first if os.path.isabs(first) else os.path.join(video_dir, first)


def load_avut_samples(data_path: str, video_dir: str) -> List[Dict[str, Any]]:
    with open(data_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    samples: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw):
        candidates = []
        for opt in ("A", "B", "C", "D", "E", "F"):
            key = f"option_{opt}"
            if key in item and item[key] is not None:
                candidates.append(f"{opt}. {item[key]}")
        rel = str(item.get("video_path", ""))
        rel_stripped = rel[5:] if rel.startswith("data/") else rel
        video_path = _resolve_video_path(video_dir, rel, rel_stripped)
        samples.append(
            {
                "sample_id": str(item.get("QA_id", idx)),
                "video_id": str(item.get("video_id") or rel or idx),
                "video_path": video_path,
                "question": str(item.get("question", "")),
                "candidates": candidates,
                "answer": str(item.get("answer", "")).strip().upper()[:1],
                "task_type": str(item.get("task_type", "Unknown")),
                "domain": str(item.get("domain", "")),
                "duration": str(item.get("duration", "")),
            }
        )
    return samples


def load_worldsense_samples(data_path: str, video_dir: str) -> List[Dict[str, Any]]:
    with open(data_path, "r", encoding="utf-8") as f:
        qa_data = json.load(f)
    samples: List[Dict[str, Any]] = []
    for _, obj in qa_data.items():
        video_id = str(obj.get("video_id", ""))
        video_path = _resolve_video_path(video_dir, f"{video_id}.mp4", f"videos/{video_id}.mp4")
        for key, task in obj.items():
            if not str(key).startswith("task") or not isinstance(task, dict):
                continue
            samples.append(
                {
                    "sample_id": f"{video_id}:{key}",
                    "video_id": video_id,
                    "video_path": video_path,
                    "question": str(task.get("question", "")),
                    "candidates": [str(c) for c in task.get("candidates", [])],
                    "answer": str(task.get("answer", "")).strip().upper()[:1],
                    "task_type": str(task.get("task_type", key)),
                    "domain": str(obj.get("domain", "")),
                    "duration": str(obj.get("duration", "")),
                }
            )
    return samples


def load_dailyomni_samples(data_path: str, video_dir: str) -> List[Dict[str, Any]]:
    with open(data_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    samples: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw):
        candidates = [str(x) for x in (item.get("candidates") or item.get("Choice") or [])]
        ans = str(item.get("answer", item.get("Answer", ""))).strip().upper()
        ans = ans[0] if ans and ans[0] in "ABCDEF" else ans
        video_id = str(item.get("video_id", ""))
        rel = str(item.get("video_path") or "")
        video_path = _resolve_video_path(
            video_dir,
            rel,
            f"{video_id}/{video_id}_video.mp4" if video_id else "",
            f"{video_id}.mp4" if video_id else "",
        )
        samples.append(
            {
                "sample_id": str(item.get("question_id", f"{video_id}:{idx}")),
                "video_id": video_id or str(idx),
                "video_path": video_path,
                "question": str(item.get("question", item.get("Question", ""))),
                "candidates": candidates,
                "answer": ans,
                "task_type": str(item.get("task_type", item.get("Type", "Daily-Omni"))),
                "domain": str(item.get("video_category", item.get("content_parent_category", ""))),
                "duration": str(item.get("video_duration", "")),
            }
        )
    return samples


def _parse_videomme_options(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    text = str(raw).strip().strip("[]").replace("\\n", " ").replace("'", " ").replace('"', " ")
    text = re.sub(r"\s+", " ", text).strip()
    matches = list(re.finditer(r"([A-F])\.\s*", text))
    if not matches:
        return [text] if text else []
    options = []
    for i, m in enumerate(matches):
        st = m.start()
        ed = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        options.append(text[st:ed].strip())
    return options


def load_videomme_samples(data_path: str, video_dir: str) -> List[Dict[str, Any]]:
    p = Path(data_path)
    rows: List[Dict[str, Any]] = []
    if p.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        df = pq.read_table(str(p)).to_pandas()
        rows = df.to_dict(orient="records")
    elif p.suffix.lower() == ".csv":
        with open(p, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        with open(p, "r", encoding="utf-8") as f:
            rows = json.load(f)

    samples: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        video_id = str(row.get("videoID", row.get("video_id", "")))
        video_path = _resolve_video_path(
            video_dir,
            f"{video_id}.mp4",
            f"data/{video_id}.mp4",
            f"videomme/data/{video_id}.mp4",
        )
        samples.append(
            {
                "sample_id": str(row.get("question_id", idx)),
                "video_id": video_id,
                "video_path": video_path,
                "question": str(row.get("question", "")),
                "candidates": _parse_videomme_options(row.get("options", row.get("candidates", []))),
                "answer": str(row.get("answer", "")).strip().upper()[:1],
                "task_type": str(row.get("task_type", "")),
                "domain": str(row.get("domain", "")),
                "duration": str(row.get("duration", "")),
            }
        )
    return samples


def load_benchmark_samples(benchmark: str, data_path: str, video_dir: str) -> List[Dict[str, Any]]:
    bench = benchmark.strip().lower()
    if bench == "avut":
        return load_avut_samples(data_path, video_dir)
    if bench == "worldsense":
        return load_worldsense_samples(data_path, video_dir)
    if bench == "dailyomni":
        return load_dailyomni_samples(data_path, video_dir)
    if bench == "videomme":
        return load_videomme_samples(data_path, video_dir)
    raise ValueError(
        f"Unsupported benchmark={benchmark!r}; expected one of: avut, worldsense, dailyomni, videomme."
    )


def shard_samples(
    samples: List[Dict[str, Any]],
    shard_idx: int,
    num_shards: int,
    *,
    group_by_video: bool = False,
) -> List[Dict[str, Any]]:
    if num_shards <= 1:
        return samples
    if not group_by_video:
        return samples[shard_idx::num_shards]
    video_to_shard: Dict[str, int] = {}
    next_vid = 0
    out: List[Dict[str, Any]] = []
    for idx, sample in enumerate(samples):
        key = str(sample.get("video_path") or sample.get("video_id") or idx)
        if key not in video_to_shard:
            video_to_shard[key] = next_vid % num_shards
            next_vid += 1
        if video_to_shard[key] == shard_idx:
            out.append(sample)
    return out


# ---------------------------------------------------------------------------
# Prompting & answer extraction
# ---------------------------------------------------------------------------

def build_mcq_prompt(benchmark: str, question: str, candidates: List[str]) -> str:
    if benchmark == "videomme":
        header = (
            "Select the best answer to the following multiple-choice question based on the "
            "video and the subtitles. Respond with only the letter (A, B, C, or D) of the "
            "correct option."
        )
        post = "\nAnswer with the option's letter from the given choices directly."
        body = f"{question}\n" + "\n".join(candidates) if candidates else question
        return f"{header}\n{body}\n{post}"

    candidates_text = "\n".join(candidates)
    return (
        f"{question}\nOptions:\n{candidates_text}\n"
        "Answer with the option's letter from the given choices directly."
    )


def extract_mcq_answer(benchmark: str, response: str, candidates: List[str]) -> Optional[str]:
    text = str(response or "").strip()
    if not text:
        return None

    if benchmark == "videomme":
        cleaned = text
        for prefix in (
            "The best answer is",
            "The correct answer is",
            "The answer is",
            "The answer",
            "The best option is",
            "The correct option is",
            "Best answer:",
            "Best option:",
        ):
            cleaned = cleaned.replace(prefix, "").replace(prefix.lower(), "")
        cleaned = cleaned.strip()
        if cleaned and cleaned[0].upper() in "ABCD":
            return cleaned[0].upper()
        match = re.search(r"[ABCD]", cleaned.upper())
        return match.group(0) if match else None

    if benchmark == "dailyomni":
        valid = {str(c).strip()[0].upper() for c in candidates if str(c).strip() and str(c).strip()[0].upper() in "ABCDEF"}
        valid = valid or set("ABCDEF")
        for pat in (
            r"^\s*(?:answer\s*[:\-]\s*)?[\(\[]?([A-Fa-f])(?:[\)\].:\s]|$)",
            r"^\s*the answer is\s*[\(\[]?([A-Fa-f])(?:[\)\].:\s]|$)",
        ):
            m = re.search(pat, text, flags=re.IGNORECASE)
            if m and m.group(1).upper() in valid:
                return m.group(1).upper()
        m = re.search(r"\b([A-Fa-f])\b", text[:32])
        if m and m.group(1).upper() in valid:
            return m.group(1).upper()
        return None

    # AVUT / WorldSense
    upper = text.upper()
    for opt in ("A", "B", "C", "D", "E", "F"):
        if upper.startswith(opt):
            return opt
    return upper[0]


# ---------------------------------------------------------------------------
# Summary aggregation
# ---------------------------------------------------------------------------

def summarize_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(results)
    correct = sum(1 for r in results if r.get("is_correct"))
    errors = sum(1 for r in results if r.get("error"))

    def _group_acc(field: str) -> Dict[str, Dict[str, Any]]:
        buckets: Dict[str, Dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})
        for r in results:
            k = str(r.get(field, "") or "")
            if not k:
                continue
            buckets[k]["total"] += 1
            if r.get("is_correct"):
                buckets[k]["correct"] += 1
        return {
            k: {
                "accuracy": v["correct"] / v["total"] if v["total"] else 0.0,
                **v,
            }
            for k, v in sorted(buckets.items())
        }

    summary: Dict[str, Any] = {
        "overall_accuracy": correct / total if total > 0 else 0.0,
        "total_correct": correct,
        "total_samples": total,
        "errors": errors,
        "task_type_accuracy": _group_acc("task_type"),
        "domain_accuracy": _group_acc("domain"),
        "duration_accuracy": _group_acc("duration"),
    }
    summary.update(aggregate_metrics(results))
    return summary


# ---------------------------------------------------------------------------
# Sample evaluation
# ---------------------------------------------------------------------------

def evaluate_sample(
    benchmark: str,
    sample: Dict[str, Any],
    model,
    processor,
    *,
    max_frames: int = 128,
    max_pixels: int = 100352,
    use_audio: bool = True,
    max_new_tokens: int = 100,
    fixed_decode: int = 0,
    mcq_early_stop: bool = True,
    measure_ttft_breakdown: bool = True,
) -> Dict[str, Any]:
    from qwen_omni_utils import process_mm_info

    video_path = sample["video_path"]
    prompt = build_mcq_prompt(benchmark, sample["question"], sample["candidates"])
    video_ele = build_video_element(video_path, max_frames=max_frames, max_pixels=max_pixels)
    conversation = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [video_ele, {"type": "text", "text": prompt}]},
    ]

    try:
        use_audio_in_video = bool(use_audio) and check_video_has_audio(video_path)
        text = processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False
        )
        audios, images, videos = process_mm_info(
            conversation, use_audio_in_video=use_audio_in_video
        )
        if videos and len(videos) > 0 and hasattr(model, "thinker"):
            model.thinker.nframes = videos[0].shape[0]

        inputs = processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=use_audio_in_video,
        )
        inputs = inputs.to(model.device).to(model.dtype)

        gen_kwargs: Dict[str, Any] = {
            "return_audio": False,
            "eos_token_id": processor.tokenizer.eos_token_id,
            "pad_token_id": processor.tokenizer.pad_token_id,
            "do_sample": True,
            "temperature": 1,
            "top_p": None,
            "num_beams": 1,
            "thinker_max_new_tokens": int(fixed_decode if fixed_decode > 0 else max_new_tokens),
            "use_cache": True,
            "thinker_do_sample": False,
        }
        if fixed_decode > 0:
            gen_kwargs["thinker_min_new_tokens"] = int(fixed_decode)

        response, gen_metrics = measure_generate(
            model,
            inputs,
            processor,
            generate_kwargs=gen_kwargs,
            use_audio_in_video=use_audio_in_video,
            mcq_stop_after_option=(mcq_early_stop and fixed_decode <= 0),
            measure_ttft_breakdown=measure_ttft_breakdown,
        )
        pred = extract_mcq_answer(benchmark, response, sample["candidates"])
        is_correct = pred == sample["answer"]

        result: Dict[str, Any] = {
            "sample_id": sample["sample_id"],
            "video_id": sample["video_id"],
            "question": sample["question"],
            "correct_answer": sample["answer"],
            "predicted_answer": pred,
            "is_correct": is_correct,
            "task_type": sample["task_type"],
            "domain": sample["domain"],
            "duration": sample["duration"],
            "model_response": response,
            "use_audio_in_video": use_audio_in_video,
            **gen_metrics.to_dict(),
        }
        thinker_debug = getattr(getattr(model, "thinker", None), "_last_prune_debug", None)
        if isinstance(thinker_debug, dict) and thinker_debug:
            result["prune_debug"] = thinker_debug
        return result
    except Exception as exc:
        return {
            "sample_id": sample["sample_id"],
            "video_id": sample["video_id"],
            "question": sample["question"],
            "correct_answer": sample["answer"],
            "predicted_answer": None,
            "is_correct": False,
            "task_type": sample["task_type"],
            "domain": sample["domain"],
            "duration": sample["duration"],
            "model_response": "",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate A-PACK on AVUT / WorldSense / Daily-Omni / Video-MME")
    p.add_argument(
        "--benchmark",
        required=True,
        choices=["avut", "worldsense", "dailyomni", "videomme"],
        help="Target benchmark.",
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
    p.add_argument(
        "--model-size",
        type=str,
        default="7b",
        choices=["7b", "3b"],
        help="Preset model size when --config is not specified.",
    )
    p.add_argument(
        "--flops-tier",
        type=str,
        default="25",
        choices=["35", "25"],
        help="Preset prefill-FLOPs tier (35 or 25) when --config is not specified.",
    )
    p.add_argument(
        "--no-pruning",
        action="store_true",
        help="Evaluate the uncompressed Qwen2.5-Omni baseline without A-PACK.",
    )
    p.add_argument(
        "--data-path",
        type=str,
        default=os.environ.get("APACK_DATA_PATH", ""),
        help="Path to benchmark annotation file (JSON / CSV / Parquet).",
    )
    p.add_argument(
        "--video-dir",
        type=str,
        default=os.environ.get("APACK_VIDEO_DIR", ""),
        help="Directory containing benchmark video files.",
    )
    p.add_argument(
        "--save-dir",
        type=str,
        default="outputs/eval_run",
        help="Output directory for results_partial.jsonl, results.json, and summary.json.",
    )
    p.add_argument("--device-map", type=str, default="cuda:0")
    p.add_argument("--attn-implementation", type=str, default="flash_attention_2")
    p.add_argument("--max-frames", type=int, default=None, help="Override video max_frames (default from config: 128).")
    p.add_argument("--max-pixels", type=int, default=None, help="Override video max_pixels (default from config: 100352).")
    p.add_argument("--max-samples", type=int, default=None, help="Evaluate only the first N samples.")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--max-new-tokens", type=int, default=100)
    p.add_argument("--fixed-decode", type=int, default=0, help="If >0, force exactly N generated tokens.")
    p.add_argument("--no-audio", action="store_true", help="Disable audio-in-video input.")
    p.add_argument("--no-mcq-early-stop", action="store_true", help="Disable stopping after the first option letter.")
    p.add_argument("--no-ttft-breakdown", action="store_true", help="Disable vision/LLM TTFT breakdown hooks.")
    p.add_argument(
        "--no-skip-audio-logits",
        action="store_true",
        help="Disable audio-encoder attention-logit skip optimization (re-enable audio T x T logits & per-layer empty_cache).",
    )
    p.add_argument(
        "--disable-talker",
        action="store_true",
        help="Drop unused speech talker modules to reduce resident VRAM in text-only evaluation.",
    )
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if not args.data_path or not args.video_dir:
        raise SystemExit("Both --data-path and --video-dir (or APACK_DATA_PATH / APACK_VIDEO_DIR) are required.")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logger = logging.getLogger("apack.eval")

    cfg: APackConfig = load_apack_config(
        args.config,
        model_size=args.model_size,
        flops_tier=args.flops_tier,
        apply_env=True,
    )
    if args.no_skip_audio_logits:
        cfg.skip_audio_attn_logits = False
    if args.disable_talker:
        cfg.disable_talker = True

    max_frames = args.max_frames if args.max_frames is not None else cfg.max_frames
    max_pixels = args.max_pixels if args.max_pixels is not None else cfg.video_max_pixels

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    partial_path = save_dir / "results_partial.jsonl"

    samples = load_benchmark_samples(args.benchmark, args.data_path, args.video_dir)
    if args.max_samples is not None:
        samples = samples[: args.max_samples]
    samples = shard_samples(
        samples,
        args.shard_idx,
        args.num_shards,
        group_by_video=(args.benchmark == "avut"),
    )
    logger.info(
        "Benchmark=%s | samples=%d (shard %d/%d) | pruning=%s | skip_audio_logits=%s",
        args.benchmark,
        len(samples),
        args.shard_idx,
        args.num_shards,
        not args.no_pruning,
        cfg.skip_audio_attn_logits,
    )

    # Resume support from partial results if present.
    existing: Dict[str, Dict[str, Any]] = {}
    if partial_path.exists():
        with open(partial_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    existing[str(rec.get("sample_id"))] = rec
                except json.JSONDecodeError:
                    continue
        logger.info("Resuming with %d completed samples from %s", len(existing), partial_path)

    model, processor = load_apack_model(
        args.model_path,
        config=cfg,
        enable_pruning=not args.no_pruning,
        device_map=args.device_map,
        attn_implementation=args.attn_implementation,
    )

    results: List[Dict[str, Any]] = []
    with open(partial_path, "a", encoding="utf-8") as partial_fh:
        for sample in tqdm.tqdm(samples, desc=f"Eval {args.benchmark}"):
            sid = str(sample["sample_id"])
            if sid in existing:
                results.append(existing[sid])
                continue
            res = evaluate_sample(
                args.benchmark,
                sample,
                model,
                processor,
                max_frames=max_frames,
                max_pixels=max_pixels,
                use_audio=not args.no_audio,
                max_new_tokens=args.max_new_tokens,
                fixed_decode=args.fixed_decode,
                mcq_early_stop=not args.no_mcq_early_stop,
                measure_ttft_breakdown=not args.no_ttft_breakdown,
            )
            results.append(res)
            partial_fh.write(json.dumps(res, ensure_ascii=False) + "\n")
            partial_fh.flush()

    summary = summarize_results(results)
    summary["benchmark"] = args.benchmark
    summary["model_path"] = args.model_path
    summary["pruning_enabled"] = not args.no_pruning
    summary["apack_config"] = cfg.to_dict()

    (save_dir / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (save_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info(
        "Done: accuracy=%.4f (%d/%d) | avg_flops_ratio=%.4f | avg_ttft_ms=%.1f",
        summary["overall_accuracy"],
        summary["total_correct"],
        summary["total_samples"],
        summary.get("avg_flops_ratio", 1.0),
        summary.get("avg_ttft_ms", 0.0),
    )


if __name__ == "__main__":
    main()
