#!/usr/bin/env bash
# Manage GPU 5 hold & run Inkling jobs safely on GPU 5.
#
# Usage:
#   ./run_gpu5.sh hold                   # ensure GPU 5 is held (idempotent)
#   ./run_gpu5.sh release                # stop the GPU 5 holder
#   ./run_gpu5.sh status                 # show GPU 5 and holder status
#   ./run_gpu5.sh exec <cmd...>          # release hold -> run cmd on GPU 5 -> re-hold on exit
#   ./run_gpu5.sh bg <logfile> <cmd...>  # run exec detached in background, logging to <logfile>

set -euo pipefail

GPU_ID="${INKLING_GPU_ID:-5}"
PID_FILE="/data/prithvi/gpu${GPU_ID}_hold.pid"
HOLD_LOG="/data/prithvi/gpu${GPU_ID}_hold.log"
INKLING_PY="/data/prithvi/venvs/inkling/bin/python"
HOLD_PY="${INKLING_PY}"
if [[ ! -x "${HOLD_PY}" ]]; then
  HOLD_PY="/data/prithvi/envs/sparse_attention_hub/bin/python"
fi

export HOME="/data/prithvi/home"
export HF_HOME="/data/prithvi/hf_cache"
export TMPDIR="/data/prithvi/tmp"
export TRITON_CACHE_DIR="/data/prithvi/home/.triton"
export TORCH_EXTENSIONS_DIR="/data/prithvi/.cache/torch_extensions"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"
export PYTHONPATH="/data/prithvi/inkling-work/sk:/data/prithvi/inkling-work:/data/prithvi/inkling-work/inkling:${PYTHONPATH:-}"
export PATH="/usr/local/cuda-12.8/bin:/data/prithvi/venvs/inkling/bin:${PATH}"

is_holder_alive() {
  [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null
}

start_hold() {
  if is_holder_alive; then
    echo "[gpu${GPU_ID}] holder already running (PID $(cat "${PID_FILE}"))"
    return 0
  fi
  CUDA_VISIBLE_DEVICES="${GPU_ID}" nohup "${HOLD_PY}" -c '
import time, os, torch
print("PID:", os.getpid(), flush=True)
x = torch.empty((65 * 1024 * 1024 * 1024 // 4,), dtype=torch.float32, device="cuda:0")
print("Allocated:", round(x.numel() * 4 / 1e9, 2), "GB on", torch.cuda.get_device_name(0), flush=True)
while True:
    time.sleep(60)
' > "${HOLD_LOG}" 2>&1 < /dev/null &
  echo $! > "${PID_FILE}"
  sleep 3
  if is_holder_alive; then
    echo "[gpu${GPU_ID}] holder started (PID $(cat "${PID_FILE}"))"
  else
    echo "[gpu${GPU_ID}] WARNING: holder failed to start; see ${HOLD_LOG}" >&2
    cat "${HOLD_LOG}" >&2 || true
    return 1
  fi
}

stop_hold() {
  if is_holder_alive; then
    local pid
    pid="$(cat "${PID_FILE}")"
    kill "${pid}" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "${pid}" 2>/dev/null || break
      sleep 0.25
    done
    kill -9 "${pid}" 2>/dev/null || true
    rm -f "${PID_FILE}"
    echo "[gpu${GPU_ID}] released holder PID ${pid}"
  else
    rm -f "${PID_FILE}"
  fi
}

cmd="${1:-status}"
shift || true

case "${cmd}" in
  hold)
    start_hold
    ;;
  release)
    stop_hold
    ;;
  status)
    if is_holder_alive; then
      echo "[gpu${GPU_ID}] holder ALIVE (PID $(cat "${PID_FILE}"))"
    else
      echo "[gpu${GPU_ID}] holder NOT running"
    fi
    nvidia-smi --id="${GPU_ID}"
    ;;
  exec)
    stop_hold
    trap 'echo "[gpu${GPU_ID}] job exited, re-acquiring hold..."; start_hold || true' EXIT
    export CUDA_VISIBLE_DEVICES="${GPU_ID}"
    "$@"
    ;;
  bg)
    logfile="${1:?usage: run_gpu5.sh bg <logfile> <cmd...>}"
    shift
    mkdir -p "$(dirname "${logfile}")"
    nohup "$0" exec "$@" > "${logfile}" 2>&1 < /dev/null &
    echo "[gpu${GPU_ID}] launched background job PID $! -> ${logfile}"
    ;;
  *)
    echo "Unknown command: ${cmd}. Expected: hold | release | status | exec | bg" >&2
    exit 2
    ;;
esac
