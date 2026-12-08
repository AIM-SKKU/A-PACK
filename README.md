# A-PACK: Deferred Audio Pruning with Local Audio-Visual Dynamics for Omni-Modal Token Compression (AAAI 2027)

> **Authors:** Kyeongyoon Lee<sup>1</sup>, Hongyeob Kim<sup>1</sup>, Youngeun Kim<sup>2</sup>, [Sungeun Hong](https://www.csehong.com/)<sup>1</sup>  
> <sup>1</sup>Sungkyunkwan University, <sup>2</sup>Korea University

<p align="left">
  <a href="https://aim-skku.github.io/A-PACK/"><img src="https://img.shields.io/static/v1?label=Project%20Page&message=A-PACK&color=blue&logo=github-pages" alt="Project Page"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-green.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Venue-AAAI%202027-1E2F5F.svg" alt="AAAI 2027">
</p>

<p align="center">
  <img src="images/overview.png" width="960px" alt="A-PACK Two-Stage Framework Overview">
</p>

## Overview

Omni-modal large language models (e.g., **Qwen2.5-Omni**) jointly process audio, video, and text as one long token sequence, incurring substantial prefill compute and KV-cache memory costs. **A-PACK** is a training-free, two-stage audio-visual token compression framework that tailors compression by stage and modality across the LLM boundary:

1. **Stage 1 (Pre-LLM — Local Redundancy-Aware Compression):** Preserves all audio tokens and compresses the redundant visual stream using CoSeLECT visual-continuity segmentation, query-weighted subclip scoring, batched local-window linear CKA with gated direct-similarity fallback, capped per-frame budget allocation, and batched Density-Aware FPS (DA-FPS) / low-cosine token selection.
2. **Stage 2 (Inner-LLM — Progressive Query-Aware Compression):** Defers audio pruning until query-conditioned multimodal interactions form inside the decoder (starting at layer $L_{\text{mid}} = 14$ for 7B and $18$ for 3B), progressively pruning low-relevance audio and visual tokens using $O(N)$ last-query attention scores with lazy KV-cache slicing.
3. **Audio-Encoder Optimization (enabled by default):** Skips unused audio-tower $H \times T \times T$ attention-logit materialization and per-layer `torch.cuda.empty_cache()` calls without changing audio-encoder outputs (`skip_audio_attn_logits: true`, controllable via `APACK_SKIP_AUDIO_ATTN_LOGITS=0` or `--no-skip-audio-logits`).

## Repository Structure

```text
.
├── apack/
│   ├── config.py                           # APackConfig schema, YAML loader, 7B/3B x 35%/25% presets
│   ├── loader.py                           # Model loader & A-PACK attachment helper
│   ├── modeling/
│   │   ├── modeling_qwen2_5_omni_apack.py  # Qwen2.5-Omni inline modeling with A-PACK hook
│   │   └── inner_patch.py                  # Inner-LLM query-aware iterative pruning & lazy KV slicing
│   ├── pruning/
│   │   ├── coselect.py                     # CoSeLECT visual-continuity segmentation & subclip weighting
│   │   ├── da_fps.py                       # Batched Density-Aware FPS (DA-FPS)
│   │   ├── pre_llm_pruner.py               # Stage 1 pre-LLM pruning pipeline
│   │   └── apack_pruner.py                 # APackPruner (Stage 1 + Stage 2)
│   └── eval/
│       ├── metrics.py                      # Layer-weighted FLOPs, TTFT breakdown, throughput, memory
│       ├── media.py                        # Video audio-stream probing & frame/pixel-cap helpers
│       └── runner.py                       # Unified MCQ evaluator (AVUT, WorldSense, Daily-Omni, Video-MME)
├── configs/
│   ├── qwen25_omni_7b_flops35.yaml         # 7B, 35% prefill-FLOPs tier (R_pre=0.50, P=10%, L_mid=14)
│   ├── qwen25_omni_7b_flops25.yaml         # 7B, 25% prefill-FLOPs tier (R_pre=0.35, P=15%, L_mid=14)
│   ├── qwen25_omni_3b_flops35.yaml         # 3B, 35% prefill-FLOPs tier (R_pre=0.50, P=10%, L_mid=18)
│   └── qwen25_omni_3b_flops25.yaml         # 3B, 25% prefill-FLOPs tier (R_pre=0.35, P=15%, L_mid=18)
├── images/
│   └── overview.png                        # Framework overview diagram
├── scripts/
│   ├── demo.py                             # Single video + question demo with kept-token & FLOPs/TTFT stats
│   └── run_eval.sh                         # Benchmark evaluation launcher
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

## Installation

We recommend Python 3.10 with CUDA 11.8 (matching the canonical evaluation environment):

```bash
git clone https://github.com/AIM-SKKU/A-PACK.git
cd A-PACK

conda create -n apack python=3.10 -y
conda activate apack

# 1. Install PyTorch 2.1.2 matching your CUDA version
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118

# 2. Install FlashAttention-2 and remaining dependencies
pip install flash-attn==2.3.5 --no-build-isolation
pip install -r requirements.txt

# 3. Install apack in editable mode
pip install -e . --no-deps
```

### Models

Download or pass the official HuggingFace checkpoints directly via `--model-path`:

- **Qwen2.5-Omni-7B**: https://huggingface.co/Qwen/Qwen2.5-Omni-7B
- **Qwen2.5-Omni-3B**: https://huggingface.co/Qwen/Qwen2.5-Omni-3B

## Data Preparation

Download the evaluation benchmarks from their official releases and pass local paths via `--data-path` and `--video-dir` (or environment variables `APACK_DATA_PATH` and `APACK_VIDEO_DIR`):

- **WorldSense**: https://huggingface.co/datasets/honglyhly/WorldSense (expects `worldsense_qa.json` and extracted `*.mp4` files in `--video-dir`)
- **AVUT**: https://github.com/AVUT-Benchmark/AVUT (expects `AV_Human_data.json` and the video directory in `--video-dir`)
- **Daily-Omni**: https://huggingface.co/datasets/liarliar/Daily-Omni (expects `qa.json` and `Videos/` in `--video-dir`)
- **Video-MME**: https://huggingface.co/datasets/lmms-lab/Video-MME (expects `test-00000-of-00001.parquet` or `test_annots.csv` and video `*.mp4` files in `--video-dir`)

## Canonical Configurations

| Model | Prefill-FLOPs Tier | Config File | $R_{\text{pre}}$ | $P$ (%) | $L_{\text{mid}}$ | $L_{\text{steps}}$ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| Qwen2.5-Omni-7B (28L) | 35% | `configs/qwen25_omni_7b_flops35.yaml` | 0.50 | 10.0 | 14 | 14 |
| Qwen2.5-Omni-7B (28L) | 25% | `configs/qwen25_omni_7b_flops25.yaml` | 0.35 | 15.0 | 14 | 14 |
| Qwen2.5-Omni-3B (36L) | 35% | `configs/qwen25_omni_3b_flops35.yaml` | 0.50 | 10.0 | 18 | 18 |
| Qwen2.5-Omni-3B (36L) | 25% | `configs/qwen25_omni_3b_flops25.yaml` | 0.35 | 15.0 | 18 | 18 |

## Usage

### 1. Single-Video Demo

Run A-PACK on a single video and question to print the model answer alongside kept-token counts, prefill-FLOPs ratio, and TTFT breakdown:

```bash
python scripts/demo.py \
  --video /path/to/video.mp4 \
  --question "What is happening in the video?" \
  --model-path Qwen/Qwen2.5-Omni-7B \
  --config configs/qwen25_omni_7b_flops25.yaml
```

Add `--no-pruning` to compare against the uncompressed baseline, or `--disable-talker` to drop the unused speech-synthesis talker modules in text-only runs.

### 2. Benchmark Evaluation

Use `scripts/run_eval.sh` (or call `python -m apack.eval.runner` directly):

```bash
BENCHMARK=worldsense \
MODEL_SIZE=7b \
FLOPS_TIER=25 \
MODEL_PATH=Qwen/Qwen2.5-Omni-7B \
DATA_PATH=/path/to/worldsense_qa.json \
VIDEO_DIR=/path/to/worldsense_videos \
SAVE_DIR=outputs/worldsense_7b_flops25 \
bash scripts/run_eval.sh
```

Supported values for `BENCHMARK`: `avut`, `worldsense`, `dailyomni`, `videomme`.

Extra arguments are forwarded directly to `apack.eval.runner`:

```bash
# Multi-GPU sharding (shard 0 of 4 on GPU 0)
CUDA_VISIBLE_DEVICES=0 \
BENCHMARK=avut MODEL_SIZE=7b FLOPS_TIER=25 \
DATA_PATH=/path/to/AV_Human_data.json VIDEO_DIR=/path/to/avut_videos \
SAVE_DIR=outputs/avut_7b_flops25/shard0 \
bash scripts/run_eval.sh --shard-idx 0 --num-shards 4

# Uncompressed full-token baseline
CUDA_VISIBLE_DEVICES=0 \
BENCHMARK=dailyomni MODEL_SIZE=7b FLOPS_TIER=25 \
DATA_PATH=/path/to/qa.json VIDEO_DIR=/path/to/dailyomni/Videos \
SAVE_DIR=outputs/dailyomni_7b_full \
bash scripts/run_eval.sh --no-pruning
```

Each run writes `results_partial.jsonl` (supporting automatic resume), `results.json`, and `summary.json` (overall & per-category accuracy, exact layer-weighted `avg_flops_ratio`, `avg_ttft_ms`, TTFT breakdown, decoding throughput, and peak GPU memory).

### 3. Python API

```python
from apack import load_apack_config, load_apack_model

cfg = load_apack_config("configs/qwen25_omni_7b_flops25.yaml")
model, processor = load_apack_model("Qwen/Qwen2.5-Omni-7B", config=cfg)
```

### 4. Audio-Encoder Optimization Option

By default (`skip_audio_attn_logits: true`), A-PACK skips computing unused audio-encoder last-layer $H \times T \times T$ attention logits and per-layer `torch.cuda.empty_cache()` calls. To disable this optimization:

- Pass `--no-skip-audio-logits` on the CLI, or
- Set `APACK_SKIP_AUDIO_ATTN_LOGITS=0` in the environment, or
- Set `skip_audio_attn_logits: false` in your YAML config.

## Results

Camera-ready results on Qwen2.5-Omni-7B and 3B (`Avg.` is mean relative accuracy across the four benchmarks, with Full Tokens normalized to 100%):

| Backbone | Tier | Prefill FLOPs (T) | Final Ret. (%) | AVUT (%) | WorldSense (%) | Video-MME (%) | DailyOmni (%) | Avg. (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen2.5-Omni-7B | Full (100%) | 67.9 | 100.0 | 64.5 | 46.8 | 66.0 | 63.0 | 100.0 |
| Qwen2.5-Omni-7B | A-PACK 35% | 22.9 | 16.8 | 64.0 | 46.1 | 66.7 | 60.8 | 98.8 |
| Qwen2.5-Omni-7B | A-PACK 25% | 15.0 | 5.6 | 62.2 | 45.3 | 66.2 | 59.5 | 97.0 |
| Qwen2.5-Omni-3B | Full (100%) | 34.9 | 100.0 | 62.5 | 46.2 | 62.6 | 61.6 | 100.0 |
| Qwen2.5-Omni-3B | A-PACK 35% | 10.5 | 16.8 | 60.7 | 45.3 | 62.5 | 57.8 | 97.2 |
| Qwen2.5-Omni-3B | A-PACK 25% | 6.7 | 5.6 | 59.3 | 44.0 | 61.9 | 57.3 | 95.5 |

## Citation

```bibtex
@inproceedings{lee2027apack,
  title     = {Deferred Audio Pruning with Local Audio-Visual Dynamics for Omni-Modal Token Compression},
  author    = {Lee, Kyeongyoon and Kim, Hongyeob and Kim, Youngeun and Hong, Sungeun},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  url       = {https://aim-skku.github.io/A-PACK/}
}
```

## License

This project is released under the [Apache License 2.0](LICENSE). `apack/modeling/modeling_qwen2_5_omni_apack.py` is derived from HuggingFace Transformers' Qwen2.5-Omni implementation (Apache-2.0).
