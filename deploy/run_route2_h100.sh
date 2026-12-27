#!/usr/bin/env bash
set -euo pipefail
SSINFRA_ROOT="/mnt/afs/260010107/projects/guojiamei/ssinfra"
PY="/mnt/afs/260010107/projects/context-language-models/.venv/bin/python"
PEFT_DEPS="/mnt/afs/260010107/projects/csc6052-hw3/deps"
LOG_FILE="$SSINFRA_ROOT/logs/route2_distill_h100_$(date -u +%Y%m%dT%H%M%SZ).log"
mkdir -p "$SSINFRA_ROOT/logs" "$SSINFRA_ROOT/results"

exec > >(tee "$LOG_FILE") 2>&1
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="${PEFT_DEPS}:${SSINFRA_ROOT}/models/YN-9b-Generalist-Final:${SSINFRA_ROOT}:${PYTHONPATH:-}"

echo "=== [Route 2 H100 Distillation Start] $(date -u +%FT%TZ) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
"$PY" -u "$SSINFRA_ROOT/scripts/route2_distill_fast_s1_1p7b.py"
echo "=== [Route 2 H100 Distillation COMPLETE] $(date -u +%FT%TZ) ==="
touch "$SSINFRA_ROOT/runtime/route2_distill_done.flag"
