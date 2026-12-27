#!/bin/bash
set -euo pipefail

# Container-aware launcher for Inkling-2-Mini (bundled DSpark engine under engine/).
# Works inside the Moatgate TT container (skips nested podman & locks) and on host systemd.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IN_CONTAINER=0
if [[ -f /run/.containerenv || -f /.dockerenv ]]; then
  IN_CONTAINER=1
fi

CARDS="${MOATGATE_CARDS:-${TT_VISIBLE_DEVICES:-0}}"
PORT="${MOATGATE_BACKEND_PORT:-8095}"
INK_ROOT="${INKLING2_ROOT:-${SCRIPT_DIR}/engine}"

MODEL_DIR=""
if [[ -n "${MOATGATE_MODEL_PATHS:-}" ]]; then
  IFS=':' read -r -a MPATHS <<< "$MOATGATE_MODEL_PATHS"
  for p in "${MPATHS[@]}"; do
    [[ -d "$p" ]] && { MODEL_DIR="$p"; break; }
  done
fi
if [[ -z "$MODEL_DIR" ]]; then
  for cand in \
    "${MOATGATE_WEIGHTS_DIR:-}" \
    "${INKLING2_MODEL_DIR:-}" \
    "${MOATGATE_MODELS_DIR:-/data/models/hf}/ByteDance-Seed/Inkling-2-Mini@main" \
    "${INK_ROOT}/model"; do
    [[ -n "$cand" && -d "$cand" ]] && { MODEL_DIR="$cand"; break; }
  done
fi
if [[ -z "$MODEL_DIR" || ! -d "$MODEL_DIR" ]]; then
  echo "Inkling-2-Mini weights not found in MOATGATE_MODEL_PATHS; download weights first" >&2
  exit 3
fi

SERVER_PY=""
for cand in \
  "${INK_ROOT}/serve_openai.py" \
  "${INK_ROOT}/dspark_server.py" \
  "${INK_ROOT}/ink_serve.py"; do
  [[ -f "$cand" ]] && { SERVER_PY="$cand"; break; }
done
if [[ -z "$SERVER_PY" ]]; then
  echo "Inkling-2-Mini server script not found under ${INK_ROOT} (set INKLING2_ROOT or MOATGATE_INKLING2_CMD)" >&2
  exit 3
fi

CHILD_PID=""
CHILD_RC=1
STOP_SIGNALLED=0
CLEANED=0
on_signal() {
  STOP_SIGNALLED=1
  cleanup 0
  exit "$CHILD_RC"
}
cleanup() {
  local exit_rc="${1:-$?}"
  if [[ "$CLEANED" -eq 1 ]]; then return; fi
  CLEANED=1
  trap - TERM INT EXIT
  local clean=0
  if [[ "$STOP_SIGNALLED" -eq 1 ]]; then
    if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
      kill -TERM "$CHILD_PID" 2>/dev/null || true
      CHILD_RC=0
      wait "$CHILD_PID" 2>/dev/null || CHILD_RC=$?
      if [[ "$CHILD_RC" -eq 0 ]]; then
        clean=1
      fi
    elif [[ "$CHILD_RC" -eq 0 ]]; then
      clean=1
    fi
  elif [[ "$exit_rc" -eq 0 && "$CHILD_RC" -eq 0 ]]; then
    clean=1
  fi
  if [[ "$clean" -eq 1 ]]; then
    echo "MOATGATE_CLOSED"
  fi
}
trap on_signal TERM INT
trap 'cleanup $?' EXIT

TT_HOME="${TT_METAL_HOME:-/home/container_app_user/tt-metal}"
CACHE_DIR="${MOATGATE_CACHE_DIR:-${INKLING2_CACHE_DIR:-/data/cache/inkling2-mini}}"
mkdir -p "$CACHE_DIR"

if [[ "$IN_CONTAINER" -eq 1 ]]; then
  unset LD_LIBRARY_PATH || true
  if [[ -f /home/container_app_user/tt-metal/python_env/bin/activate ]]; then
    # shellcheck disable=SC1091
    source /home/container_app_user/tt-metal/python_env/bin/activate
  elif [[ -f /opt/venv/bin/activate ]]; then
    # shellcheck disable=SC1091
    source /opt/venv/bin/activate
  fi
  export TT_METAL_HOME="$TT_HOME"
  export ARCH_NAME=blackhole
  export TT_VISIBLE_DEVICES="$CARDS"
  export TT_METAL_CACHE="${CACHE_DIR}/jit"
  export TT_METAL_LOGS_PATH="${CACHE_DIR}/logs"
  export INK_MODEL_DIR="$MODEL_DIR"
  export INK_MODEL="$MODEL_DIR"
  export INK_KDIR="${INK_ROOT}/kernels"
  export SERVE_HOST="127.0.0.1"
  export SERVE_PORT="$PORT"
  export PYTHONPATH="${TT_HOME}:${TT_HOME}/ttnn:${INK_ROOT}"
  python3 -u "$SERVER_PY" &
  CHILD_PID=$!
  CHILD_RC=0
  wait "$CHILD_PID" || CHILD_RC=$?
  CHILD_PID=""
  exit "$CHILD_RC"
fi

IMG="ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af"
podman run --rm --name "moatgate-ink2-${PORT}" --network=host \
  --device /dev/tenstorrent --security-opt=label=disable --ipc=host \
  -v /dev/hugepages-1G:/dev/hugepages-1G \
  -v "${INK_ROOT}:${INK_ROOT}:ro" \
  -v "${MODEL_DIR}:/models/ink2:ro" \
  -v "${CACHE_DIR}:/out" \
  -e "TT_VISIBLE_DEVICES=${CARDS}" \
  -e "INK_MODEL_DIR=/models/ink2" \
  -e "INK_MODEL=/models/ink2" \
  -e "INK_KDIR=${INK_ROOT}/kernels" \
  -e "SERVE_HOST=127.0.0.1" \
  -e "SERVE_PORT=${PORT}" \
  --user root --entrypoint bash "$IMG" -c \
  "unset LD_LIBRARY_PATH; source /home/container_app_user/tt-metal/python_env/bin/activate; exec python3 -u ${SERVER_PY}" &
CHILD_PID=$!
CHILD_RC=0
wait "$CHILD_PID" || CHILD_RC=$?
CHILD_PID=""
exit "$CHILD_RC"
