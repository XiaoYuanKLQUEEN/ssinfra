#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/projects/guojiamei/ssinfra"
PY="/data/projects/context-language-models/.venv/bin/python"
[[ -x "$PY" ]] || PY="python3"

CHAMP_AFS="/mnt/afs/260010107/projects/guojiamei/ssinfra/models/YN-9b-Generalist-Final"
rm -f "$ROOT"/runtime/v3gpu-*_endpoint.json
JOB_LIST="$ROOT/runtime/v3_cloud_gpu_job_ids.txt"
: > "$JOB_LIST"

cleanup_jobs() {
  echo ">>> [CLEANUP] Stopping all v3 Cloud GPU benchmark jobs..."
  if [[ -f "$JOB_LIST" ]]; then
    while IFS='=' read -r tag jid; do
      if [[ -n "$jid" ]]; then
        /opt/sco/bin/sco acp jobs stop "$jid" --workspace-name=share-space || true
      fi
    done < "$JOB_LIST"
  fi
  rm -f "$ROOT"/runtime/v3gpu-*_endpoint.json
  echo ">>> [CLEANUP] Done."
}
trap cleanup_jobs EXIT

submit_5090() {
    local tag="$1"
    local port="$2"
    echo ">>> Submitting $tag (YN-9b-Generalist-Final, port=$port) ..."
    local out
    out="$(NODE_TAG="$tag" PACKAGE_PATH="$CHAMP_AFS" SERVED_NAME="yn9b-generalist-final" PORT="$port" HOLD_HOURS=1 bash "$ROOT/deploy/submit_5090_yn9b.sh" 2>&1)"
    echo "$out"
    local jid
    jid="$(echo "$out" | grep -oE 'pt-[a-z0-9]+' | head -n 1 || true)"
    if [[ -n "$jid" ]]; then
        echo "${tag}=${jid}" >> "$JOB_LIST"
    fi
}

submit_5090 "v3gpu-5090-1" 30501
submit_5090 "v3gpu-5090-2" 30502

TAGS=("v3gpu-5090-1" "v3gpu-5090-2")
DEADLINE=$((SECONDS + 360))
READY_EPS=()
while (( SECONDS < DEADLINE )); do
  READY_EPS=()
  summary=""
  for t in "${TAGS[@]}"; do
    epf="$ROOT/runtime/${t}_endpoint.json"
    if [[ -f "$epf" ]]; then
      url="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['endpoint'])" "$epf" 2>/dev/null || true)"
      if [[ -n "$url" ]] && curl -fsS --max-time 3 "${url}/health" >/dev/null 2>&1; then
        READY_EPS+=("$url")
        summary="${summary} ${t}=OK"
      else
        summary="${summary} ${t}=WAIT"
      fi
    else
      summary="${summary} ${t}=BOOT"
    fi
  done
  echo "[$(date +%H:%M:%S)] ready=${#READY_EPS[@]}/2 |${summary}"
  if (( ${#READY_EPS[@]} == 2 )); then
    break
  fi
  sleep 10
done

if (( ${#READY_EPS[@]} < 1 )); then
  echo "FATAL: No GPU pods became ready!"
  exit 1
fi

echo "=== RUNNING REAL CLOUD GPU v3 BENCHMARK (${#READY_EPS[@]}x RTX 5090) ==="
"$PY" -u "$ROOT/scripts/run_v3_cloud_gpu_eval.py" \
  --endpoints "${READY_EPS[@]}" \
  --num-agents 320 \
  --num-steps 8 \
  --output "$ROOT/results/v3_infra_benchmark/v3_cloud_gpu_results.json"

echo "=== REAL CLOUD GPU v3 BENCHMARK COMPLETE ==="
