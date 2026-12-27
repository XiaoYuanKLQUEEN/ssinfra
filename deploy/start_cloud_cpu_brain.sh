#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/data/projects/guojiamei/ssinfra}"
PORT="${PORT:-18080}"
JOIN_KEY="${JOIN_KEY:-ssinfra_cloud_2026}"
DATA_DIR="${DATA_DIR:-/tmp/ssinfra_cloud_brain_data}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_DIR}/results}"
LOG_FILE="${LOG_FILE:-/tmp/ssinfra_cpu_brain.log}"
PID_FILE="${PID_FILE:-/tmp/ssinfra_cpu_brain.pid}"

cd "${PROJECT_DIR}"

if [ -f "${PID_FILE}" ]; then
  OLD_PID=$(cat "${PID_FILE}" || true)
  if [ -n "${OLD_PID}" ] && kill -0 "${OLD_PID}" 2>/dev/null; then
    echo "[ssinfra-brain] Stopping previous PID ${OLD_PID}..."
    kill "${OLD_PID}" || true
    sleep 1
  fi
fi

mkdir -p "${DATA_DIR}" "${RESULTS_DIR}"
nohup python3 -m ssinfra server start \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --data-dir "${DATA_DIR}" \
  --results-dir "${RESULTS_DIR}" \
  --join-key "${JOIN_KEY}" \
  --domain med_jev_care \
  --block-interval 1.5 \
  > "${LOG_FILE}" 2>&1 < /dev/null &

NEW_PID=$!
echo "${NEW_PID}" > "${PID_FILE}"
sleep 1.5
if kill -0 "${NEW_PID}" 2>/dev/null; then
  echo "[ssinfra-brain] Started PID=${NEW_PID} on 0.0.0.0:${PORT}"
  echo "[ssinfra-brain] Console: http://127.0.0.1:${PORT}/console"
  curl -fsS "http://127.0.0.1:${PORT}/health"
  echo ""
else
  echo "[ssinfra-brain] FAILED to start! Tail of ${LOG_FILE}:"
  tail -n 30 "${LOG_FILE}"
  exit 1
fi
