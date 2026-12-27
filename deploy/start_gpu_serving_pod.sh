#!/usr/bin/env bash
# Unified SenseCore GPU Pod entrypoint for ssinfra (works on both H100 80GB and RTX 5090 32GB).
# Starts SGLang serving fine-tuned Med-Jev (BF16) with Automatic Prefix Caching (LPM),
# publishes live VPC endpoint heartbeat JSON to shared AFS, and optionally runs an in-pod worker.
set -euo pipefail

SSINFRA_ROOT="${SSINFRA_ROOT:-/mnt/afs/260010107/projects/guojiamei/ssinfra}"
MODEL_PATH="${MODEL_PATH:-/mnt/afs/260010107/models/Med-Jev-Llama3-8B}"
SERVED_NAME="${SERVED_NAME:-med-jev-llama3-8b}"
NODE_TAG="${NODE_TAG:-h100}"
PORT="${PORT:-30081}"
DTYPE="${DTYPE:-bfloat16}"
MEM_FRAC="${MEM_FRAC:-0.82}"
ATTN_BACKEND="${ATTN_BACKEND:-auto}"   # auto | triton
IS_QWEN35="${IS_QWEN35:-0}"
COORDINATOR_URL="${COORDINATOR_URL:-}"  # Optional: if set, also launch in-pod ssinfra worker
JOIN_KEY="${JOIN_KEY:-lab_secret_2026}"
IS_REFERENCE="${IS_REFERENCE:-0}"
SYSTEM15_MODE="${SYSTEM15_MODE:-novelty_stakes}"
CONCURRENCY="${CONCURRENCY:-16}"
HOLD_HOURS="${HOLD_HOURS:-4}"

PY="${SGLANG_PY:-/mnt/afs/260010107/projects/context-language-models/.venv/bin/python}"
RUNTIME_DIR="$SSINFRA_ROOT/runtime"
LOG_DIR="$SSINFRA_ROOT/logs"
CACHE_DIR="/tmp/ssinfra_sglang_${NODE_TAG}_${PORT}"
mkdir -p "$RUNTIME_DIR" "$LOG_DIR" "$CACHE_DIR/triton" "$CACHE_DIR/torch"

EP_FILE="$RUNTIME_DIR/${NODE_TAG}_endpoint.json"
SGL_LOG="$LOG_DIR/sglang_${NODE_TAG}_${PORT}.log"
BOOT_LOG="$LOG_DIR/pod_${NODE_TAG}_$(date -u +%Y%m%dT%H%M%SZ).log"

exec > >(tee "$BOOT_LOG") 2>&1

POD_IP="$(hostname -I | awk '{print $1}')"
GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n 1 || echo 'unknown')"
GPU_NAME="$(echo "$GPU_INFO" | awk -F',' '{print $1}' | xargs)"
echo "=== [ssinfra GPU Pod Boot] $(date -u +%FT%TZ) ==="
echo "NODE_TAG=$NODE_TAG | HOST=$(hostname) | POD_IP=$POD_IP | PORT=$PORT"
echo "GPU=$GPU_INFO"
echo "MODEL_PATH=$MODEL_PATH | SERVED_NAME=$SERVED_NAME | ATTN_BACKEND=$ATTN_BACKEND"

EXTRA_ARGS=()
if [ "$ATTN_BACKEND" != "auto" ]; then
    EXTRA_ARGS+=(--attention-backend "$ATTN_BACKEND")
fi
if [ "$IS_QWEN35" = "1" ]; then
    EXTRA_ARGS+=(--mamba-scheduler-strategy extra_buffer)
fi

export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export XDG_CACHE_HOME="$CACHE_DIR"
export TRITON_CACHE_DIR="$CACHE_DIR/triton"
export TORCH_EXTENSIONS_DIR="$CACHE_DIR/torch"

"$PY" -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --served-model-name "$SERVED_NAME" \
    --trust-remote-code \
    --host 0.0.0.0 \
    --port "$PORT" \
    --tp-size 1 \
    --dtype "$DTYPE" \
    --schedule-policy lpm \
    --context-length 4096 \
    --mem-fraction-static "$MEM_FRAC" \
    --chunked-prefill-size 4096 \
    --max-running-requests 64 \
    --cuda-graph-max-bs-decode 32 \
    --cuda-graph-backend-prefill disabled \
    --log-level warning \
    "${EXTRA_ARGS[@]}" \
    > "$SGL_LOG" 2>&1 &
SGL_PID="$!"

cleanup() {
    echo "=== [ssinfra GPU Pod Cleanup] $(date -u +%FT%TZ) ==="
    rm -f "$EP_FILE" || true
    kill -TERM "$SGL_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "Waiting for SGLang on http://127.0.0.1:${PORT}/health ..."
DEADLINE=$((SECONDS + 900))
until curl -fsS --max-time 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
    if (( SECONDS >= DEADLINE )) || ! kill -0 "$SGL_PID" 2>/dev/null; then
        echo "FATAL: SGLang failed to start!"
        tail -n 80 "$SGL_LOG" || true
        exit 1
    fi
    sleep 2
done

# Smoke-test single-token completion with top_logprobs
SMOKE_OUT="$(curl -fsS --max-time 15 "http://127.0.0.1:${PORT}/v1/completions" \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"${SERVED_NAME}\",\"prompt\":\"Choose A, B, or C:\",\"max_tokens\":1,\"temperature\":1.0,\"logprobs\":5}" || true)"
echo "[SGLang SMOKE] ${SMOKE_OUT:0:260}"

write_heartbeat() {
    local ts
    ts="$(date -u +%FT%TZ)"
    cat > "${EP_FILE}.tmp" <<EOF
{
  "node_tag": "${NODE_TAG}",
  "hostname": "$(hostname)",
  "pod_ip": "${POD_IP}",
  "port": ${PORT},
  "endpoint": "http://${POD_IP}:${PORT}/v1",
  "health_url": "http://${POD_IP}:${PORT}/health",
  "served_model": "${SERVED_NAME}",
  "model_path": "${MODEL_PATH}",
  "gpu_name": "${GPU_NAME}",
  "gpu_info": "${GPU_INFO}",
  "precision": "${DTYPE}",
  "engine": "sglang",
  "pid": ${SGL_PID},
  "updated_utc": "${ts}"
}
EOF
    mv -f "${EP_FILE}.tmp" "$EP_FILE"
}

write_heartbeat
echo "[READY] Published live endpoint: $EP_FILE -> http://${POD_IP}:${PORT}/v1"

# Optionally launch in-pod ssinfra worker if COORDINATOR_URL is provided
if [ -n "$COORDINATOR_URL" ]; then
    echo "Launching in-pod ssinfra worker -> $COORDINATOR_URL ..."
    REF_FLAG=""
    if [ "$IS_REFERENCE" = "1" ]; then
        REF_FLAG="--reference"
    fi
    PYTHONPATH="$SSINFRA_ROOT" python3 -u -m ssinfra worker join \
        --server "$COORDINATOR_URL" \
        --join-key "$JOIN_KEY" \
        --node-name "sensecore-${NODE_TAG}" \
        --provider local_cuda \
        --device "$GPU_NAME" \
        --engine sglang \
        --model-id "$SERVED_NAME" \
        --serving-model "$SERVED_NAME" \
        --endpoint "http://127.0.0.1:${PORT}/v1" \
        --concurrency "$CONCURRENCY" \
        --system15-mode "$SYSTEM15_MODE" \
        $REF_FLAG &
fi

# Keep pod alive with periodic heartbeat until HOLD_HOURS expires or SGLang exits
END_TS=$((SECONDS + HOLD_HOURS * 3600))
while (( SECONDS < END_TS )) && kill -0 "$SGL_PID" 2>/dev/null; do
    write_heartbeat
    sleep 15
done
echo "=== [ssinfra GPU Pod Finished] $(date -u +%FT%TZ) ==="
