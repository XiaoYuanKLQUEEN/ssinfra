#!/usr/bin/env bash
# Submit 1x H100 (80GB) S²-MAS YN-9b serving job on SenseCore share-cluster.
set -euo pipefail

WORKSPACE="${WORKSPACE:-share-space}"
AEC2="${AEC2:-share-cluster}"
WORKER_SPEC="${WORKER_SPEC:-n6ls.iu.i40.1.4c64g}"
QUOTA_TYPE="${QUOTA_TYPE:-reserved}"
PRIORITY="${PRIORITY:-NORMAL}"
NODE_TAG="${NODE_TAG:-yn9b-h100-1}"
PACKAGE_PATH="${PACKAGE_PATH:-/mnt/afs/260010107/projects/guojiamei/ssinfra/models/YN-9b-Generalist-Final}"
SERVED_NAME="${SERVED_NAME:-yn9b-generalist-final}"
PORT="${PORT:-30091}"
ROW_BATCH_SIZE="${ROW_BATCH_SIZE:-0}"
CAND_BATCH_SIZE="${CAND_BATCH_SIZE:-0}"
SLOW_BATCH_SIZE="${SLOW_BATCH_SIZE:-0}"
HOLD_HOURS="${HOLD_HOURS:-6}"
JOB_NAME="${JOB_NAME:-ssinfra-gjm-${NODE_TAG}-$(date -u +%m%d-%H%M)}"

IMAGE_URL="${IMAGE_URL:-registry.cn-sh-01g.sensecore.cn/ccr-zhicheng-02/260010107:main-20260831221308}"
AFS_VOL="01a04263-91e5-7603-bc01-c67e503da6b5:/mnt/afs"

CMD="NODE_TAG=${NODE_TAG} PACKAGE_PATH=${PACKAGE_PATH} SERVED_NAME=${SERVED_NAME} PORT=${PORT} ROW_BATCH_SIZE=${ROW_BATCH_SIZE} CAND_BATCH_SIZE=${CAND_BATCH_SIZE} SLOW_BATCH_SIZE=${SLOW_BATCH_SIZE} HOLD_HOURS=${HOLD_HOURS} bash /mnt/afs/260010107/projects/guojiamei/ssinfra/deploy/start_yn9b_pod.sh"

echo "Submitting ssinfra S2-MAS YN-9b H100 job: $JOB_NAME ($WORKER_SPEC)"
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
