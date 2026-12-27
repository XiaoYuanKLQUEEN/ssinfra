#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/projects/guojiamei/ssinfra"
PY="/data/projects/context-language-models/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi

get_ep() {
  python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['endpoint'])" "$ROOT/runtime/${1}_endpoint.json"
}

PURE_H1="$(get_ep socpsych-pure-h100-1)"
PURE_H2="$(get_ep socpsych-pure-h100-2)"
PURE_50="$(get_ep socpsych-pure-5090-1)"
MERGED_H1="$(get_ep socpsych-merged-h100-1)"
MERGED_50="$(get_ep socpsych-merged-5090-1)"

echo "=== LIVE HETEROGENEOUS ENDPOINTS ==="
echo "  PURE   : H100-1=$PURE_H1 | H100-2=$PURE_H2 | RTX5090-1=$PURE_50"
echo "  MERGED : H100-1=$MERGED_H1 | RTX5090-1=$MERGED_50"

# 1. Fast Head-to-Head 5-Axiom 3-Domain Shootout first (~90s)
echo ""
echo ">>> [PHASE A] Running Head-to-Head 5-Axiom Shootout (Pure vs Merged) ..."
"$PY" -u "$ROOT/scripts/run_socpsych_shootout.py" \
  --pure-ref "$PURE_H1" \
  --pure-peer "$PURE_50" \
  --merged-ref "$MERGED_H1" \
  --merged-peer "$MERGED_50" \
  --out-json "$ROOT/results/yn9b_socpsych_eval/shootout_pure_vs_merged.json"

# 2. Run FULL 3-Scenario 12-Step + Policy Forks + Elastic + 6D Eval IN PARALLEL on BOTH Pure (3 GPUs) & Merged (2 GPUs)
PURE_WORKERS="h100-pure-1|NVIDIA H100 80GB|80|${PURE_H1}|1|16|48,h100-pure-2|NVIDIA H100 80GB|80|${PURE_H2}|0|16|48,rtx5090-pure-1|NVIDIA RTX 5090 32GB|32|${PURE_50}|0|8|24"
MERGED_WORKERS="h100-merged-1|NVIDIA H100 80GB|80|${MERGED_H1}|1|16|48,rtx5090-merged-1|NVIDIA RTX 5090 32GB|32|${MERGED_50}|0|8|24"

mkdir -p "$ROOT/results/yn9b_socpsych_eval/pure_full" "$ROOT/results/yn9b_socpsych_eval/merged_full" "$ROOT/logs"

echo ""
echo ">>> [PHASE B] Launching FULL 3-Scenario Pipelines IN PARALLEL for BOTH Pure (3 GPUs) and Merged (2 GPUs)..."
"$PY" -u "$ROOT/scripts/run_s2mas_full_pipeline.py" \
  --workers "$PURE_WORKERS" \
  --model "s2mas-yn-9b-socpsych" \
  --num-agents 600 \
  --steps 12 \
  --port 18320 \
  --data-dir "/tmp/ssinfra_socpsych_pure_data" \
  --out-dir "$ROOT/results/yn9b_socpsych_eval/pure_full" \
  > "$ROOT/logs/eval_socpsych_pure_full.log" 2>&1 &
PID_PURE=$!

"$PY" -u "$ROOT/scripts/run_s2mas_full_pipeline.py" \
  --workers "$MERGED_WORKERS" \
  --model "s2mas-yn-9b-socpsych-merged" \
  --num-agents 600 \
  --steps 12 \
  --port 18330 \
  --data-dir "/tmp/ssinfra_socpsych_merged_data" \
  --out-dir "$ROOT/results/yn9b_socpsych_eval/merged_full" \
  > "$ROOT/logs/eval_socpsych_merged_full.log" 2>&1 &
PID_MERGED=$!

echo "  Started PID_PURE=$PID_PURE and PID_MERGED=$PID_MERGED — waiting for both..."
RC_PURE=0
RC_MERGED=0
wait "$PID_PURE" || RC_PURE=$?
wait "$PID_MERGED" || RC_MERGED=$?

echo "=== BOTH FULL PIPELINES FINISHED: RC_PURE=$RC_PURE | RC_MERGED=$RC_MERGED ==="
echo "--- PURE LOG TAIL ---"
tail -n 20 "$ROOT/logs/eval_socpsych_pure_full.log" || true
echo "--- MERGED LOG TAIL ---"
tail -n 20 "$ROOT/logs/eval_socpsych_merged_full.log" || true

if (( RC_PURE != 0 || RC_MERGED != 0 )); then
  exit 1
fi
