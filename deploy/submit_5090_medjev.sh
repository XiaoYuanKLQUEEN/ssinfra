#!/usr/bin/env bash
# Submit 1x RTX 5090 (32GB) Med-Jev SGLang serving/worker job on SenseCore computing-cluster-5090-01g.
set -euo pipefail

WORKSPACE="${WORKSPACE:-share-space}"
AEC2="${AEC2:-computing-cluster-5090-01g}"
WORKER_SPEC="${WORKER_SPEC:-n12lp.nn.i10a.1}"
QUOTA_TYPE="${QUOTA_TYPE:-spot}"
PRIORITY="${PRIORITY:-NORMAL}"
NODE_TAG="${NODE_TAG:-rtx5090}"
PORT="${PORT:-30082}"
DTYPE="${DTYPE:-bfloat16}"
MODEL_PATH="${MODEL_PATH:-/mnt/afs/260010107/models/Med-Jev-Llama3-8B}"
SERVED_NAME="${SERVED_NAME:-med-jev-llama3-8b}"
IS_QWEN35="${IS_QWEN35:-0}"
COORDINATOR_URL="${COORDINATOR_URL:-}"
HOLD_HOURS="${HOLD_HOURS:-3}"
JOB_NAME="${JOB_NAME:-ssinfra-gjm-${NODE_TAG}-$(date -u +%m%d-%H%M)}"

IMAGE_URL="${IMAGE_URL:-registry.cn-sh-01g.sensecore.cn/lepton-trainingjob/ngc-pytorch:25.06-cu12.9-py3.12-ubuntu24.04}"
AFS_VOL="01a04263-91e5-7603-bc01-c67e503da6b5:/mnt/afs"
AFS2_VOL="019eba92-c2ee-78ef-953f-e2d087fbb861:/afs2"

CMD="NODE_TAG=${NODE_TAG} PORT=${PORT} DTYPE=${DTYPE} MODEL_PATH=${MODEL_PATH} SERVED_NAME=${SERVED_NAME} IS_QWEN35=${IS_QWEN35} MEM_FRAC=0.82 ATTN_BACKEND=triton COORDINATOR_URL=${COORDINATOR_URL} IS_REFERENCE=0 HOLD_HOURS=${HOLD_HOURS} bash /mnt/afs/260010107/projects/guojiamei/ssinfra/deploy/start_gpu_serving_pod.sh"

echo "Submitting ssinfra RTX 5090 job: $JOB_NAME ($WORKER_SPEC, $QUOTA_TYPE) -> $SERVED_NAME"
/opt/sco/bin/sco acp jobs create \
    --workspace-name="$WORKSPACE" \
    --aec2-name="$AEC2" \
    --job-name="$JOB_NAME" \
    --container-image-url="$IMAGE_URL" \
    --training-framework=pytorch \
    --worker-spec="$WORKER_SPEC" \
    --worker-nodes=1 \
    --priority="$PRIORITY" \
    --quota-type="$QUOTA_TYPE" \
    --storage-mount="${AFS_VOL},${AFS2_VOL}" \
    --command="$CMD"
