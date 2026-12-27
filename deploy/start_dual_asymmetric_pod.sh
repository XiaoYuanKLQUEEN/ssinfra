#!/usr/bin/env bash
set -euo pipefail
SSINFRA_ROOT="${SSINFRA_ROOT:-/mnt/afs/260010107/projects/guojiamei/ssinfra}"
FAST_MODEL="${FAST_MODEL:-$SSINFRA_ROOT/models/SSInfra-FastS1-Qwen3-1.7B-Distilled}"
SLOW_MODEL="${SLOW_MODEL:-/mnt/afs/260010107/models/Qwen3.5-9B}"
SERVED_NAME="${SERVED_NAME:-ssinfra-asym-1.7b-9b}"
NODE_TAG="${NODE_TAG:-asym-h100-1}"
PORT="${PORT:-30121}"
HOLD_HOURS="${HOLD_HOURS:-1}"

PY="${SGLANG_PY:-/mnt/afs/260010107/projects/context-language-models/.venv/bin/python}"
PEFT_DEPS="/mnt/afs/260010107/projects/csc6052-hw3/deps"
RUNTIME_DIR="$SSINFRA_ROOT/runtime"
LOG_DIR="$SSINFRA_ROOT/logs"
mkdir -p "$RUNTIME_DIR" "$LOG_DIR"

EP_FILE="$RUNTIME_DIR/${NODE_TAG}_endpoint.json"
SRV_LOG="$LOG_DIR/asym_${NODE_TAG}_${PORT}.log"
BOOT_LOG="$LOG_DIR/pod_${NODE_TAG}_$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee "$BOOT_LOG") 2>&1

POD_IP="$(hostname -I | awk '{print $1}')"
GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n 1 || echo 'unknown')"
GPU_NAME="$(echo "$GPU_INFO" | awk -F',' '{print $1}' | xargs)"
echo "=== [ssinfra v11 Asymmetric 1.7B+9B Pod Boot] $(date -u +%FT%TZ) ==="
echo "NODE_TAG=$NODE_TAG | HOST=$(hostname) | POD_IP=$POD_IP | PORT=$PORT | GPU=$GPU_INFO"

export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="${PEFT_DEPS}:${SSINFRA_ROOT}:${PYTHONPATH:-}"

"$PY" -u "$SSINFRA_ROOT/deploy/serve_dual_asymmetric_pod.py" \
    --fast-model "$FAST_MODEL" \
    --slow-model "$SLOW_MODEL" \
    --served-name "$SERVED_NAME" \
    --host 0.0.0.0 \
    --port "$PORT" \
    > "$SRV_LOG" 2>&1 &
SRV_PID="$!"

cleanup() {
    rm -f "$EP_FILE" || true
    kill -TERM "$SRV_PID" 2>/dev/null || true
}
trap cleanup EXIT

DEADLINE=$((SECONDS + 600))
until curl -fsS --max-time 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
    if (( SECONDS >= DEADLINE )) || ! kill -0 "$SRV_PID" 2>/dev/null; then
        echo "FATAL: v11 asymmetric server failed to start!"
        tail -n 100 "$SRV_LOG" || true
        exit 1
    fi
    sleep 2
done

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
  "gpu_name": "${GPU_NAME}",
  "gpu_info": "${GPU_INFO}",
  "precision": "bf16-asym-1.7b+9b",
  "engine": "ssinfra-v11-asymmetric",
  "pid": ${SRV_PID},
  "updated_utc": "${ts}"
}
EOF
    mv -f "${EP_FILE}.tmp" "$EP_FILE"
}

write_heartbeat
echo "[READY] Published live asymmetric endpoint: $EP_FILE -> http://${POD_IP}:${PORT}"

END_TS=$((SECONDS + HOLD_HOURS * 3600))
while (( SECONDS < END_TS )) && kill -0 "$SRV_PID" 2>/dev/null; do
    write_heartbeat
    sleep 15
done
