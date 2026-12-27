#!/usr/bin/env bash
# Submit 1x H100 (N6LS-80G) Med-Jev SGLang serving/worker job on SenseCore share-cluster.
set -euo pipefail

WORKSPACE="${WORKSPACE:-share-space}"
AEC2="${AEC2:-share-cluster}"
WORKER_SPEC="${WORKER_SPEC:-n6ls.iu.i40.1.4c64g}"
QUOTA_TYPE="${QUOTA_TYPE:-reserved}"
PRIORITY="${PRIORITY:-NORMAL}"
NODE_TAG="${NODE_TAG:-h100}"
PORT="${PORT:-30081}"
MODEL_PATH="${MODEL_PATH:-/mnt/afs/260010107/models/Med-Jev-Llama3-8B}"
SERVED_NAME="${SERVED_NAME:-med-jev-llama3-8b}"
IS_QWEN35="${IS_QWEN35:-0}"
COORDINATOR_URL="${COORDINATOR_URL:-}"
HOLD_HOURS="${HOLD_HOURS:-3}"
JOB_NAME="${JOB_NAME:-ssinfra-gjm-${NODE_TAG}-$(date -u +%m%d-%H%M)}"

IMAGE_URL="${IMAGE_URL:-registry.cn-sh-01g.sensecore.cn/ccr-zhicheng-02/260010107:main-20260831221308}"
AFS_VOL="01a04263-91e5-7603-bc01-c67e503da6b5:/mnt/afs"

CMD="NODE_TAG=${NODE_TAG} PORT=${PORT} MODEL_PATH=${MODEL_PATH} SERVED_NAME=${SERVED_NAME} IS_QWEN35=${IS_QWEN35} MEM_FRAC=0.78 ATTN_BACKEND=auto COORDINATOR_URL=${COORDINATOR_URL} IS_REFERENCE=1 HOLD_HOURS=${HOLD_HOURS} bash /mnt/afs/260010107/projects/guojiamei/ssinfra/deploy/start_gpu_serving_pod.sh"

echo "Submitting ssinfra H100 job: $JOB_NAME ($WORKER_SPEC, $QUOTA_TYPE) -> $SERVED_NAME"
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
    --storage-mount="$AFS_VOL" \
    --command="$CMD"
