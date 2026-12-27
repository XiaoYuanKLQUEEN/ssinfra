#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/projects/guojiamei/ssinfra"
PY="/data/projects/context-language-models/.venv/bin/python"
[[ -x "$PY" ]] || PY="python3"

# 1. Wait up to 8 min for Loop 2A to finish writing training_summary.json
echo ">>> Waiting for YN-9b-Gen-v2A/training_summary.json ..."
for _ in $(seq 1 48); do
  if [[ -f "$ROOT/models/YN-9b-Gen-v2A/training_summary.json" ]]; then
    echo ">>> YN-9b-Gen-v2A READY!"
    break
  fi
  sleep 10
done

echo "=== 2A FINAL SUMMARY ==="
grep -E 'VAL FINAL|SAVED|SOUP|COMPLETE' "$ROOT/logs/train_gen-v2a.log" || true

# 2. Launch 4x RTX 5090 serving pods (Orig, v1, v2A, v2B) with upgraded Dual-Process System 1.5 server
bash "$ROOT/deploy/launch_loop2_eval_cluster.sh"

# 3. Wait for all 4 pods to pass /health
TAGS=("loop2-orig" "loop2-v1" "loop2-v2a" "loop2-v2b")
DEADLINE=$((SECONDS + 480))
while (( SECONDS < DEADLINE )); do
  ready=0
  summary=""
  for t in "${TAGS[@]}"; do
    epf="$ROOT/runtime/${t}_endpoint.json"
    if [[ -f "$epf" ]]; then
      url="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['endpoint'])" "$epf" 2>/dev/null || true)"
      if [[ -n "$url" ]] && curl -fsS --max-time 3 "${url}/health" >/dev/null 2>&1; then
        ready=$((ready + 1))
        summary="${summary} ${t}=OK"
      else
        summary="${summary} ${t}=WAIT"
      fi
    else
      summary="${summary} ${t}=BOOT"
    fi
  done
  echo "[$(date +%H:%M:%S)] ready=${ready}/4 |${summary}"
  if (( ready == 4 )); then
    break
  fi
  sleep 10
done

if (( ready < 4 )); then
  echo "FATAL: Not all 4 pods became ready!"
  exit 1
fi

get_ep() {
  python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['endpoint'])" "$ROOT/runtime/${1}_endpoint.json"
}
EP_ORIG="$(get_ep loop2-orig)"
EP_V1="$(get_ep loop2-v1)"
EP_V2A="$(get_ep loop2-v2a)"
EP_V2B="$(get_ep loop2-v2b)"

echo ">>> Health check Dual-Process System 1.5 flag on v2A:"
curl -fsS "${EP_V2A}/health"
echo ""

# 4. Run 4-Model Fast-Only vs Fast+Slow System 1.5 Shootout (3 domains x 5 axioms each)
SPECS="YN-9b-Orig|${EP_ORIG}|${EP_ORIG}|yn9b-orig,YN-9b-v1-Pure|${EP_V1}|${EP_V1}|yn9b-v1,YN-9b-Gen-v2A|${EP_V2A}|${EP_V2A}|yn9b-v2a,YN-9b-Gen-v2B|${EP_V2B}|${EP_V2B}|yn9b-v2b"
"$PY" -u "$ROOT/scripts/run_loop2_sys15_shootout.py" \
  --specs "$SPECS" \
  --out-json "$ROOT/results/loop2_sys15_shootout/loop2_shootout_results.json"

# 5. Always stop all 4 shootout GPU pods cleanly once done
echo ">>> Stopping all 4 Loop 2 shootout pods..."
while IFS='=' read -r tag jid; do
  if [[ -n "$jid" ]]; then
    /opt/sco/bin/sco acp jobs stop "$jid" --workspace-name=share-space || true
  fi
done < "$ROOT/runtime/loop2_eval_job_ids.txt"
rm -f "$ROOT"/runtime/loop2-*_endpoint.json
echo "=== LOOP 2 SHOOTOUT COMPLETE AND GPUS RELEASED ==="
