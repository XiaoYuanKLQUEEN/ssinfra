#!/usr/bin/env bash
# Unified SenseCore GPU Pod entrypoint for S²-MAS YN-9b (works on both H100 80GB and RTX 5090 32GB).
set -euo pipefail

SSINFRA_ROOT="${SSINFRA_ROOT:-/mnt/afs/260010107/projects/guojiamei/ssinfra}"
PACKAGE_PATH="${PACKAGE_PATH:-/mnt/afs/260010107/projects/guojiamei/ssinfra/models/YN-9b-Generalist-Final}"
UPSTREAM_MODEL="${UPSTREAM_MODEL:-/mnt/afs/260010107/models/Qwen3.5-9B}"
SERVED_NAME="${SERVED_NAME:-yn9b-generalist-final}"
NODE_TAG="${NODE_TAG:-yn9b-h100}"
PORT="${PORT:-30091}"
ROW_BATCH_SIZE="${ROW_BATCH_SIZE:-0}"
CAND_BATCH_SIZE="${CAND_BATCH_SIZE:-0}"
SLOW_BATCH_SIZE="${SLOW_BATCH_SIZE:-0}"
HOLD_HOURS="${HOLD_HOURS:-6}"

PY="${SGLANG_PY:-/mnt/afs/260010107/projects/context-language-models/.venv/bin/python}"
PEFT_DEPS="/mnt/afs/260010107/projects/csc6052-hw3/deps"
RUNTIME_DIR="$SSINFRA_ROOT/runtime"
LOG_DIR="$SSINFRA_ROOT/logs"
mkdir -p "$RUNTIME_DIR" "$LOG_DIR"

EP_FILE="$RUNTIME_DIR/${NODE_TAG}_endpoint.json"
SRV_LOG="$LOG_DIR/yn9b_${NODE_TAG}_${PORT}.log"
BOOT_LOG="$LOG_DIR/pod_${NODE_TAG}_$(date -u +%Y%m%dT%H%M%SZ).log"

exec > >(tee "$BOOT_LOG") 2>&1

POD_IP="$(hostname -I | awk '{print $1}')"
GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n 1 || echo 'unknown')"
GPU_NAME="$(echo "$GPU_INFO" | awk -F',' '{print $1}' | xargs)"
echo "=== [ssinfra S2-MAS YN-9b Pod Boot] $(date -u +%FT%TZ) ==="
echo "NODE_TAG=$NODE_TAG | HOST=$(hostname) | POD_IP=$POD_IP | PORT=$PORT"
echo "GPU=$GPU_INFO | ROW_BS=$ROW_BATCH_SIZE | CAND_BS=$CAND_BATCH_SIZE"

export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="${PEFT_DEPS}:${PACKAGE_PATH}:${SSINFRA_ROOT}:${PYTHONPATH:-}"

"$PY" -u "$SSINFRA_ROOT/deploy/serve_yn9b_pod.py" \
    --package-path "$PACKAGE_PATH" \
    --upstream-model "$UPSTREAM_MODEL" \
    --served-name "$SERVED_NAME" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --row-batch-size "$ROW_BATCH_SIZE" \
    --candidate-batch-size "$CAND_BATCH_SIZE" \
    --slow-batch-size "$SLOW_BATCH_SIZE" \
    > "$SRV_LOG" 2>&1 &
SRV_PID="$!"

cleanup() {
    echo "=== [ssinfra YN-9b Pod Cleanup] $(date -u +%FT%TZ) ==="
    rm -f "$EP_FILE" || true
    kill -TERM "$SRV_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "Waiting for YN-9b server on http://127.0.0.1:${PORT}/health ..."
DEADLINE=$((SECONDS + 600))
until curl -fsS --max-time 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
    if (( SECONDS >= DEADLINE )) || ! kill -0 "$SRV_PID" 2>/dev/null; then
        echo "FATAL: YN-9b server failed to start!"
        tail -n 100 "$SRV_LOG" || true
        exit 1
    fi
    sleep 2
done

SMOKE_OUT="$(curl -fsS --max-time 30 "http://127.0.0.1:${PORT}/v1/s2mas/predict" \
    -H "Content-Type: application/json" \
    -d '{"row":{"qid":"smoke","state":{"cash":1500,"income_monthly":5000},"question":{"instructions":"Choose spending plan.","criteria":{"A":"Spend 500","B":"Spend 250","C":"Save all"}},"candidate_ids":["A","B","C"]}}' || true)"
echo "[YN-9b SMOKE] ${SMOKE_OUT:0:300}"

write_heartbeat() {
    local ts
    ts="$(date -u +%FT%TZ)"
    cat > "${EP_FILE}.tmp" <<EOF
{
  "node_tag": "${NODE_TAG}",
  "hostname": "$(hostname)",
  "pod_ip": "${POD_IP}",
  "port": ${PORT},
  "endpoint": "http://${POD_IP}:${PORT}",
  "health_url": "http://${POD_IP}:${PORT}/health",
  "served_model": "${SERVED_NAME}",
  "package_path": "${PACKAGE_PATH}",
  "gpu_name": "${GPU_NAME}",
  "gpu_info": "${GPU_INFO}",
  "precision": "bf16+fp32head",
  "engine": "s2mas-pytorch-sdpa",
  "pid": ${SRV_PID},
  "updated_utc": "${ts}"
}
EOF
    mv -f "${EP_FILE}.tmp" "$EP_FILE"
}

write_heartbeat
echo "[READY] Published live endpoint: $EP_FILE -> http://${POD_IP}:${PORT}"

END_TS=$((SECONDS + HOLD_HOURS * 3600))
while (( SECONDS < END_TS )) && kill -0 "$SRV_PID" 2>/dev/null; do
    write_heartbeat
    sleep 15
done
echo "=== [ssinfra YN-9b Pod Finished] $(date -u +%FT%TZ) ==="
