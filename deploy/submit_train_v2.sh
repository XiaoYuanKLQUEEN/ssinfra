#!/usr/bin/env bash
# Parameterized 1x H100 80GB continual training submitter for Loop 2 & Loop 3 generalist models.
set -euo pipefail

WORKSPACE="${WORKSPACE:-share-space}"
AEC2="${AEC2:-share-cluster}"
WORKER_SPEC="${WORKER_SPEC:-n6ls.iu.i40.1.4c64g}"
QUOTA_TYPE="${QUOTA_TYPE:-reserved}"
PRIORITY="${PRIORITY:-NORMAL}"

TAG="${TAG:-gen-v2a}"
TRAIN_JSONL="${TRAIN_JSONL:-/mnt/afs/260010107/projects/guojiamei/ssinfra/training/data_socpsych_v2/train_v2a.jsonl}"
VAL_JSONL="${VAL_JSONL:-/mnt/afs/260010107/projects/guojiamei/ssinfra/training/data_socpsych/val.jsonl}"
OUT_DIR="${OUT_DIR:-/mnt/afs/260010107/projects/guojiamei/ssinfra/models/YN-9b-Gen-v2A}"
INIT_PKG="${INIT_PKG:-}"
MAX_TRAIN_ROWS="${MAX_TRAIN_ROWS:-11000}"
EPOCHS="${EPOCHS:-1}"
ROW_BS="${ROW_BS:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
LR_LORA="${LR_LORA:-2.2e-5}"
LR_HEAD="${LR_HEAD:-9e-5}"
L2_LAMBDA="${L2_LAMBDA:-0.0}"
SOUP_ALPHAS="${SOUP_ALPHAS:-0.65,0.85}"
EVAL_EVERY="${EVAL_EVERY:-180}"
SEED="${SEED:-42}"

JOB_NAME="ssinfra-gjm-train-${TAG}-$(date -u +%m%d-%H%M)"
IMAGE_URL="${IMAGE_URL:-registry.cn-sh-01g.sensecore.cn/ccr-zhicheng-02/260010107:main-20260831221308}"
AFS_VOL="01a04263-91e5-7603-bc01-c67e503da6b5:/mnt/afs"

PY="/mnt/afs/260010107/projects/context-language-models/.venv/bin/python"
PEFT_DEPS="/mnt/afs/260010107/projects/csc6052-hw3/deps"
SSINFRA="/mnt/afs/260010107/projects/guojiamei/ssinfra"
LOG_FILE="${SSINFRA}/logs/train_${TAG}.log"

INIT_ARG=""
if [[ -n "$INIT_PKG" ]]; then
  INIT_ARG="--init-package ${INIT_PKG}"
fi

CMD="mkdir -p ${SSINFRA}/logs ${SSINFRA}/models && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=${PEFT_DEPS}:/mnt/afs/260010107/models/YN-9b:${SSINFRA} && ${PY} -u ${SSINFRA}/scripts/train_yn9b_generalist_v2.py --train-jsonl ${TRAIN_JSONL} --val-jsonl ${VAL_JSONL} --out-dir ${OUT_DIR} ${INIT_ARG} --max-train-rows ${MAX_TRAIN_ROWS} --epochs ${EPOCHS} --row-batch-size ${ROW_BS} --grad-accum-batches ${GRAD_ACCUM} --lr-lora ${LR_LORA} --lr-head ${LR_HEAD} --l2-anchor-lambda ${L2_LAMBDA} --soup-alphas ${SOUP_ALPHAS} --eval-every-steps ${EVAL_EVERY} --seed ${SEED} 2>&1 | tee ${LOG_FILE}"

echo "Submitting H100 training job: $JOB_NAME ($TAG | rows=$MAX_TRAIN_ROWS | l2=$L2_LAMBDA)"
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
