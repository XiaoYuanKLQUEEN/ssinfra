#!/usr/bin/env bash
# Submit 1x H100 80GB continual LoRA + FP32 Head training job for YN-9b-SocPsych on SenseCore share-cluster.
set -euo pipefail

WORKSPACE="${WORKSPACE:-share-space}"
AEC2="${AEC2:-share-cluster}"
WORKER_SPEC="${WORKER_SPEC:-n6ls.iu.i40.1.4c64g}"
QUOTA_TYPE="${QUOTA_TYPE:-reserved}"
PRIORITY="${PRIORITY:-NORMAL}"
MAX_TRAIN_ROWS="${MAX_TRAIN_ROWS:-6000}"
JOB_NAME="${JOB_NAME:-ssinfra-gjm-train-socpsych-$(date -u +%m%d-%H%M)}"

IMAGE_URL="${IMAGE_URL:-registry.cn-sh-01g.sensecore.cn/ccr-zhicheng-02/260010107:main-20260831221308}"
AFS_VOL="01a04263-91e5-7603-bc01-c67e503da6b5:/mnt/afs"

PY="/mnt/afs/260010107/projects/context-language-models/.venv/bin/python"
PEFT_DEPS="/mnt/afs/260010107/projects/csc6052-hw3/deps"
SSINFRA="/mnt/afs/260010107/projects/guojiamei/ssinfra"
LOG_FILE="${SSINFRA}/logs/train_yn9b_socpsych.log"

CMD="mkdir -p ${SSINFRA}/logs ${SSINFRA}/models && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=${PEFT_DEPS}:/mnt/afs/260010107/models/YN-9b:${SSINFRA} && ${PY} -u ${SSINFRA}/scripts/train_yn9b_socpsych.py --max-train-rows ${MAX_TRAIN_ROWS} --epochs 1 --grad-accum 16 --lr-lora 2e-5 --lr-head 8e-5 2>&1 | tee ${LOG_FILE}"

echo "Submitting H100 training job: $JOB_NAME (max_train_rows=$MAX_TRAIN_ROWS)"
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
