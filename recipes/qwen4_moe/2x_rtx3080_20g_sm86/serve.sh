#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"

if [[ -z "${EDGENG_BIN:-}" ]]; then
  for cand in \
    "${REPO_ROOT}/target/release/edgeng" \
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
    echo "error: edgeng executable not found (checked target/release/edgeng, target/debug/edgeng, and PATH; build with 'cargo build --release')" >&2
    exit 1
  fi
fi

resolve_hf_hub_cache() {
  if [[ -n "${HF_HUB_CACHE:-}" ]]; then
    printf '%s\n' "${HF_HUB_CACHE}"
  elif [[ -n "${HUGGINGFACE_HUB_CACHE:-}" ]]; then
    printf '%s\n' "${HUGGINGFACE_HUB_CACHE}"
  elif [[ -n "${HF_HOME:-}" ]]; then
    printf '%s/hub\n' "${HF_HOME%/}"
  elif [[ -n "${XDG_CACHE_HOME:-}" ]]; then
    printf '%s/huggingface/hub\n' "${XDG_CACHE_HOME%/}"
  else
    printf '%s/.cache/huggingface/hub\n' "${HOME}"
  fi
}

# Only matches a cached snapshot that has both config.json and safetensors
# weights, so a config-only cache from `edgeng inspect` is never mistaken for
# a complete local checkpoint.
resolve_cached_weights_snapshot() {
  local repo_dir="$1"
  local ref_file="${repo_dir}/refs/main"
  local snap_root="${repo_dir}/snapshots"
  local cand=""
  if [[ -f "${ref_file}" ]]; then
    local sha
    sha="$(tr -d '[:space:]' < "${ref_file}")"
    if [[ -n "${sha}" && -f "${snap_root}/${sha}/config.json" ]] &&
       compgen -G "${snap_root}/${sha}/*.safetensors" >/dev/null; then
      printf '%s\n' "${snap_root}/${sha}"
      return 0
    fi
  fi
  if [[ -d "${snap_root}" ]]; then
    while IFS= read -r dir; do
      if [[ -f "${dir}/config.json" ]] &&
         compgen -G "${dir}/*.safetensors" >/dev/null; then
        cand="${dir}"
      fi
    done < <(find "${snap_root}" -mindepth 1 -maxdepth 1 -type d | sort)
    if [[ -n "${cand}" ]]; then
      printf '%s\n' "${cand}"
      return 0
    fi
  fi
  return 1
}

# Delegate main model resolution to `edgeng serve`, which reuses complete HF
# Hub cache snapshots offline and completes partial config-only caches.
MODEL_DIR="${MODEL_DIR:-RadixArk/Qwen4-35B-A3B-NVFP4}"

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
    HUB_CACHE="$(resolve_hf_hub_cache)"
    if ! DRAFT_MODEL_DIR="$(resolve_cached_weights_snapshot "${HUB_CACHE}/models--RadixArk--Qwen4-35B-A3B-Dflash2")"; then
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
