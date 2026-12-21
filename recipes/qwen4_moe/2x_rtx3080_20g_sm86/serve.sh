#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"

if [[ -z "${EDGENG_BIN:-}" ]]; then
  for cand in \
    "${REPO_ROOT}/target/release/edgeng" \
    "${REPO_ROOT}/build/p0-sm86/packages/serve/edgeng" \
    "${REPO_ROOT}/target/debug/edgeng"; do
    if [[ -x "${cand}" ]]; then
      EDGENG_BIN="${cand}"
      break
    fi
  done
fi
if [[ -z "${EDGENG_BIN:-}" || ! -x "${EDGENG_BIN}" ]]; then
  if command -v edgeng >/dev/null 2>&1; then
    EDGENG_BIN="$(command -v edgeng)"
  else
    echo "error: edgeng executable not found (checked target/release/edgeng, build/p0-sm86/packages/serve/edgeng, and PATH)" >&2
    exit 1
  fi
fi

HF_HUB_CACHE="${HF_HUB_CACHE:-/data/models/huggingface/hub}"
export HF_HUB_CACHE
if [[ -z "${MODEL_DIR:-}" ]]; then
  SNAP_ROOT="${HF_HUB_CACHE}/models--nvidia--Qwen4-35B-A3B-NVFP4/snapshots"
  if [[ -d "${SNAP_ROOT}" ]]; then
    MODEL_DIR="$(find "${SNAP_ROOT}" -mindepth 1 -maxdepth 1 -type d | sort | tail -n 1)"
  else
    MODEL_DIR="nvidia/Qwen4-35B-A3B-NVFP4"
  fi
fi

MODEL_NAME="${MODEL_NAME:-qwen4-35b-a3b-nvfp4}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
DEVICES="${DEVICES:-0,1}"
PARALLEL_PLAN="${PARALLEL_PLAN:-${SCRIPT_DIR}/plan.json}"
case "${PARALLEL_PLAN}" in
  0|off|none|false|auto)
    PARALLEL_PLAN=""
    ;;
esac
MAX_VRAM="${MAX_VRAM:-18G}"
HOST_KV_CACHE_SIZE="${HOST_KV_CACHE_SIZE:-auto}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-auto}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-4}"
DRAFT_MODEL_DIR="${DRAFT_MODEL_DIR:-auto}"
case "${DRAFT_MODEL_DIR}" in
  0|off|none|false)
    DRAFT_MODEL_DIR=""
    ;;
  auto)
    DFLASH_SNAP_ROOT="${HF_HUB_CACHE}/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots"
    if [[ -d "${DFLASH_SNAP_ROOT}" ]]; then
      DRAFT_MODEL_DIR="$(find "${DFLASH_SNAP_ROOT}" -mindepth 1 -maxdepth 1 -type d | sort | tail -n 1)"
    else
      DRAFT_MODEL_DIR=""
    fi
    ;;
esac
MTP_K="${MTP_K:-}"
ENABLE_MTP="${ENABLE_MTP:-1}"
ENABLE_VISION="${ENABLE_VISION:-1}"
ENABLE_PREFIX_CACHE="${ENABLE_PREFIX_CACHE:-1}"
ENABLE_CUDA_GRAPH="${ENABLE_CUDA_GRAPH:-1}"
ENABLE_WARMUP="${ENABLE_WARMUP:-1}"
PREFAULT_HOST_TABLES="${PREFAULT_HOST_TABLES:-1}"

DRY_RUN=0
EXTRA_ARGS=()
for arg in "$@"; do
  if [[ "${arg}" == "--dry-run" ]]; then
    DRY_RUN=1
  else
    EXTRA_ARGS+=("${arg}")
  fi
done

CMD=(
  "${EDGENG_BIN}" serve
  --model-dir "${MODEL_DIR}"
  --model-name "${MODEL_NAME}"
  --model-type qwen4_moe
  --host "${HOST}"
  --port "${PORT}"
  --devices "${DEVICES}"
  --max-vram "${MAX_VRAM}"
  --host-kv-cache-size "${HOST_KV_CACHE_SIZE}"
  --max-seq-len "${MAX_SEQ_LEN}"
  --max-batch-size "${MAX_BATCH_SIZE}"
)

[[ -n "${PARALLEL_PLAN}" && -f "${PARALLEL_PLAN}" ]] && CMD+=(--parallel-plan "${PARALLEL_PLAN}")
[[ -n "${DRAFT_MODEL_DIR}" ]] && CMD+=(--draft-model-dir "${DRAFT_MODEL_DIR}")
[[ -n "${MTP_K}" ]] && CMD+=(--mtp-k "${MTP_K}")
[[ "${ENABLE_MTP}" == "0" ]] && CMD+=(--no-mtp)
[[ "${ENABLE_VISION}" == "0" ]] && CMD+=(--no-vision)
[[ "${ENABLE_PREFIX_CACHE}" == "0" ]] && CMD+=(--no-prefix-cache)
[[ "${ENABLE_CUDA_GRAPH}" == "0" ]] && CMD+=(--no-cuda-graph)
[[ "${ENABLE_WARMUP}" == "0" ]] && CMD+=(--no-warmup)
[[ "${PREFAULT_HOST_TABLES}" == "0" ]] && CMD+=(--qwen4-no-prefault)

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

if [[ "${DRY_RUN}" == "1" ]]; then
  printf '%q ' "${CMD[@]}"
  printf '\n'
  exit 0
fi

exec "${CMD[@]}"
