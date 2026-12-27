#!/usr/bin/env bash
# Ready-to-run Ascend 910C (ModelMate) Worker Onboarding Script for ssinfra.
# Prerequisites on Ascend 910C Notebook (CANN 9.x + vLLM-Ascend / MindIE):
#   1. Copy/mount Med-Jev-Llama3-8B weights to $MODEL_PATH
#   2. Forward Coordinator port 9000 via HeTao SSH tunnel:
#        ssh -L 9000:127.0.0.1:9000 sensecore-cpu   (from HeTao hub)
#        ssh -R 9000:127.0.0.1:9000 slai-910c       (to Ascend 910C)
#   3. Run this script on the Ascend 910C node to join the live heterogeneous pool!
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/home/naie/models/Med-Jev-Llama3-8B}"
SERVED_NAME="${SERVED_NAME:-med-jev-llama3-8b}"
LOCAL_PORT="${LOCAL_PORT:-8000}"
COORDINATOR_URL="${COORDINATOR_URL:-http://127.0.0.1:9000}"
JOIN_KEY="${JOIN_KEY:-lab_secret_2026}"
SYSTEM15_MODE="${SYSTEM15_MODE:-novelty_stakes}"
CONCURRENCY="${CONCURRENCY:-12}"

echo "=== [ssinfra Ascend 910C Worker] ==="
echo "Launching OpenAI-compatible vLLM-Ascend BF16 server on port $LOCAL_PORT ..."
ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}" \
vllm serve "$MODEL_PATH" \
    --served-model-name "$SERVED_NAME" \
    --dtype bfloat16 \
    --host 127.0.0.1 \
    --port "$LOCAL_PORT" \
    --max-model-len 4096 \
    > /tmp/vllm_ascend_ssinfra.log 2>&1 &
VLLM_PID="$!"
trap 'kill -TERM "$VLLM_PID" 2>/dev/null || true' EXIT

until curl -fsS --max-time 3 "http://127.0.0.1:${LOCAL_PORT}/health" >/dev/null 2>&1; do
    sleep 3
done
echo "[READY] vLLM-Ascend healthy on :${LOCAL_PORT}; joining ssinfra pool at ${COORDINATOR_URL} ..."

python3 -u -m ssinfra worker join \
    --server "$COORDINATOR_URL" \
    --join-key "$JOIN_KEY" \
    --node-name "slai-ascend-910c-npu0" \
    --provider local_npu \
    --device "Huawei Ascend 910C (64GB)" \
    --engine vllm-ascend \
    --model-id "$SERVED_NAME" \
    --serving-model "$SERVED_NAME" \
    --endpoint "http://127.0.0.1:${LOCAL_PORT}/v1" \
    --concurrency "$CONCURRENCY" \
    --system15-mode "$SYSTEM15_MODE" \
    --yield-on-busy
