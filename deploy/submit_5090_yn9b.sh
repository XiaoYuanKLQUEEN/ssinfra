#!/usr/bin/env bash
# Submit 1x RTX 5090 (32GB) S²-MAS YN-9b serving job on SenseCore computing-cluster-5090-01g.
set -euo pipefail

WORKSPACE="${WORKSPACE:-share-space}"
AEC2="${AEC2:-computing-cluster-5090-01g}"
WORKER_SPEC="${WORKER_SPEC:-n12lp.nn.i10a.1}"
QUOTA_TYPE="${QUOTA_TYPE:-spot}"
PRIORITY="${PRIORITY:-NORMAL}"
NODE_TAG="${NODE_TAG:-yn9b-5090-1}"
PACKAGE_PATH="${PACKAGE_PATH:-/mnt/afs/260010107/projects/guojiamei/ssinfra/models/YN-9b-Generalist-Final}"
SERVED_NAME="${SERVED_NAME:-yn9b-generalist-final}"
PORT="${PORT:-30092}"
ROW_BATCH_SIZE="${ROW_BATCH_SIZE:-0}"
CAND_BATCH_SIZE="${CAND_BATCH_SIZE:-0}"
SLOW_BATCH_SIZE="${SLOW_BATCH_SIZE:-0}"
HOLD_HOURS="${HOLD_HOURS:-6}"
JOB_NAME="${JOB_NAME:-ssinfra-gjm-${NODE_TAG}-$(date -u +%m%d-%H%M)}"

IMAGE_URL="${IMAGE_URL:-registry.cn-sh-01g.sensecore.cn/lepton-trainingjob/ngc-pytorch:25.06-cu12.9-py3.12-ubuntu24.04}"
AFS_VOL="01a04263-91e5-7603-bc01-c67e503da6b5:/mnt/afs"
AFS2_VOL="019eba92-c2ee-78ef-953f-e2d087fbb861:/afs2"

CMD="NODE_TAG=${NODE_TAG} PACKAGE_PATH=${PACKAGE_PATH} SERVED_NAME=${SERVED_NAME} PORT=${PORT} ROW_BATCH_SIZE=${ROW_BATCH_SIZE} CAND_BATCH_SIZE=${CAND_BATCH_SIZE} SLOW_BATCH_SIZE=${SLOW_BATCH_SIZE} HOLD_HOURS=${HOLD_HOURS} bash /mnt/afs/260010107/projects/guojiamei/ssinfra/deploy/start_yn9b_pod.sh"

echo "Submitting ssinfra S2-MAS YN-9b RTX 5090 job: $JOB_NAME ($WORKER_SPEC)"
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
