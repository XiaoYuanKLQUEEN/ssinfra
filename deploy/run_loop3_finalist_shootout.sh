#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/projects/guojiamei/ssinfra"
PY="/data/projects/context-language-models/.venv/bin/python"
[[ -x "$PY" ]] || PY="python3"

# 1. Build 3 Multi-Loop Generalist Soups on CPU (<5s)
echo ">>> Building Multi-Loop Generalist Soups..."
"$PY" -u "$ROOT/scripts/build_generalist_soup.py"

# 2. Launch 4x RTX 5090 serving pods for the 4 distinct Finalists (with smooth Sigmoid System 1.5!)
rm -f "$ROOT"/runtime/final-*_endpoint.json
JOB_LIST="$ROOT/runtime/loop3_finalist_job_ids.txt"
: > "$JOB_LIST"

submit_5090() {
    local tag="$1"
    local pkg="$2"
    local sname="$3"
    local port="$4"
    echo ">>> Submitting $tag ($sname, port=$port) ..."
    local out
    out="$(NODE_TAG="$tag" PACKAGE_PATH="$pkg" SERVED_NAME="$sname" PORT="$port" HOLD_HOURS=2 bash "$ROOT/deploy/submit_5090_yn9b.sh" 2>&1)"
    echo "$out"
    local jid
    jid="$(echo "$out" | grep -oE 'pt-[a-z0-9]+' | head -n 1 || true)"
    if [[ -n "$jid" ]]; then
        echo "${tag}=${jid}" >> "$JOB_LIST"
    fi
}

submit_5090 "final-v2b"    "/mnt/afs/260010107/projects/guojiamei/ssinfra/models/YN-9b-Gen-v2B"            "yn9b-v2b"          30301
submit_5090 "final-l12"    "/mnt/afs/260010107/projects/guojiamei/ssinfra/models/YN-9b-Soup-L12-Balanced"  "yn9b-soup-l12"     30302
submit_5090 "final-v2ab"   "/mnt/afs/260010107/projects/guojiamei/ssinfra/models/YN-9b-Soup-V2AB"          "yn9b-soup-v2ab"    30303
submit_5090 "final-v12b"   "/mnt/afs/260010107/projects/guojiamei/ssinfra/models/YN-9b-Soup-V12B"          "yn9b-soup-v12b"    30304

TAGS=("final-v2b" "final-l12" "final-v2ab" "final-v12b")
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
  echo "FATAL: Not all 4 finalist pods became ready!"
  exit 1
fi

get_ep() {
  python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['endpoint'])" "$ROOT/runtime/${1}_endpoint.json"
}
EP_V2B="$(get_ep final-v2b)"
EP_L12="$(get_ep final-l12)"
EP_V2AB="$(get_ep final-v2ab)"
EP_V12B="$(get_ep final-v12b)"

# 3. Full 4-Pillar Shootout (Locked n=600 Val + Fast-Only + Smooth Fast+Slow System 1.5!)
SPECS="YN-9b-Gen-v2B|${EP_V2B}|${EP_V2B}|yn9b-v2b,YN-9b-Soup-L12-Balanced|${EP_L12}|${EP_L12}|yn9b-soup-l12,YN-9b-Soup-V2AB|${EP_V2AB}|${EP_V2AB}|yn9b-soup-v2ab,YN-9b-Soup-V12B|${EP_V12B}|${EP_V12B}|yn9b-soup-v12b"
"$PY" -u "$ROOT/scripts/run_loop2_sys15_shootout.py" \
  --specs "$SPECS" \
  --val-jsonl "/data/projects/guojiamei/ssinfra/training/data_socpsych/val.jsonl" \
  --out-json "$ROOT/results/loop3_finalist_shootout/finalist_shootout_results.json"

# 4. Stop all 4 temporary finalist shootout pods immediately
echo ">>> Stopping all 4 finalist shootout pods..."
while IFS='=' read -r tag jid; do
  if [[ -n "$jid" ]]; then
    /opt/sco/bin/sco acp jobs stop "$jid" --workspace-name=share-space || true
  fi
done < "$JOB_LIST"
rm -f "$ROOT"/runtime/final-*_endpoint.json
echo "=== LOOP 3 FINALIST SHOOTOUT COMPLETE AND GPUS RELEASED ==="
