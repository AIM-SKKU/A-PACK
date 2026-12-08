#!/usr/bin/env bash
# Evaluate A-PACK on AVUT, WorldSense, Daily-Omni, or Video-MME MCQ.
#
# Example:
#   BENCHMARK=worldsense MODEL_SIZE=7b FLOPS_TIER=25 \
#   MODEL_PATH=Qwen/Qwen2.5-Omni-7B \
#   DATA_PATH=/path/to/worldsense_qa.json \
#   VIDEO_DIR=/path/to/worldsense_videos \
#   SAVE_DIR=outputs/worldsense_7b_flops25 \
#   bash scripts/run_eval.sh
#
# Any extra CLI flags passed to this script are forwarded to `python -m apack.eval.runner`.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BENCHMARK="${BENCHMARK:-worldsense}"       # avut | worldsense | dailyomni | videomme
MODEL_SIZE="${MODEL_SIZE:-7b}"             # 7b | 3b
FLOPS_TIER="${FLOPS_TIER:-25}"             # 35 | 25
CONFIG_PATH="${CONFIG_PATH:-${REPO_ROOT}/configs/qwen25_omni_${MODEL_SIZE}_flops${FLOPS_TIER}.yaml}"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ "${MODEL_SIZE}" == "3b" ]]; then
  DEFAULT_MODEL_PATH="Qwen/Qwen2.5-Omni-3B"
else
  DEFAULT_MODEL_PATH="Qwen/Qwen2.5-Omni-7B"
fi

MODEL_PATH="${MODEL_PATH:-${DEFAULT_MODEL_PATH}}"
DATA_PATH="${DATA_PATH:-${APACK_DATA_PATH:-}}"
VIDEO_DIR="${VIDEO_DIR:-${APACK_VIDEO_DIR:-}}"
SAVE_DIR="${SAVE_DIR:-${REPO_ROOT}/outputs/${BENCHMARK}_${MODEL_SIZE}_flops${FLOPS_TIER}}"

if [[ -z "${DATA_PATH}" || -z "${VIDEO_DIR}" ]]; then
  echo "ERROR: Set DATA_PATH and VIDEO_DIR (or APACK_DATA_PATH and APACK_VIDEO_DIR)." >&2
  echo "Example:" >&2
  echo "  BENCHMARK=worldsense MODEL_SIZE=7b FLOPS_TIER=25 \\" >&2
  echo "  DATA_PATH=/path/to/worldsense_qa.json VIDEO_DIR=/path/to/videos \\" >&2
  echo "  bash scripts/run_eval.sh" >&2
  exit 1
fi

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export FORCE_QWENVL_VIDEO_READER="${FORCE_QWENVL_VIDEO_READER:-decord}"
export QWENVL_DECORD_NUM_THREADS="${QWENVL_DECORD_NUM_THREADS:-2}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export VIDEO_MAX_PIXELS="${VIDEO_MAX_PIXELS:-100352}"
export MODEL_SEQ_LEN="${MODEL_SEQ_LEN:-100352}"

exec "${PYTHON_BIN}" -m apack.eval.runner \
  --benchmark "${BENCHMARK}" \
  --model-path "${MODEL_PATH}" \
  --config "${CONFIG_PATH}" \
  --data-path "${DATA_PATH}" \
  --video-dir "${VIDEO_DIR}" \
  --save-dir "${SAVE_DIR}" \
  "$@"
