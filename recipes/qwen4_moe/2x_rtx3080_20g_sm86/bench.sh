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

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MODEL_NAME="${MODEL_NAME:-qwen4-35b-a3b-nvfp4}"
BASE_URL="${BASE_URL:-http://${HOST}:${PORT}}"

exec "${EDGENG_BIN}" bench --base-url "${BASE_URL}" --model "${MODEL_NAME}" "$@"
