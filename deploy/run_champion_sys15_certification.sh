#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/projects/guojiamei/ssinfra"
PY="/data/projects/context-language-models/.venv/bin/python"
[[ -x "$PY" ]] || PY="python3"

CHAMP_SRC="$ROOT/models/YN-9b-Soup-L12-Balanced"
CHAMP_DST="$ROOT/models/YN-9b-Generalist-Final"
CHAMP_AFS="/mnt/afs/260010107/projects/guojiamei/ssinfra/models/YN-9b-Generalist-Final"

echo ">>> Crowning Champion Generalist -> $CHAMP_DST"
rm -rf "$CHAMP_DST"
cp -a "$CHAMP_SRC" "$CHAMP_DST"

rm -f "$ROOT"/runtime/champ-*_endpoint.json
JOB_LIST="$ROOT/runtime/champion_cert_job_ids.txt"
: > "$JOB_LIST"

cleanup_jobs() {
  echo ">>> [CLEANUP] Stopping all Champion certification GPU jobs..."
  if [[ -f "$JOB_LIST" ]]; then
    while IFS='=' read -r tag jid; do
      if [[ -n "$jid" ]]; then
        /opt/sco/bin/sco acp jobs stop "$jid" --workspace-name=share-space || true
      fi
    done < "$JOB_LIST"
  fi
  rm -f "$ROOT"/runtime/champ-*_endpoint.json
  echo ">>> [CLEANUP] Done."
}
trap cleanup_jobs EXIT

submit_5090() {
    local tag="$1"
    local port="$2"
    echo ">>> Submitting $tag (YN-9b-Generalist-Final, port=$port) ..."
    local out
    out="$(NODE_TAG="$tag" PACKAGE_PATH="$CHAMP_AFS" SERVED_NAME="yn9b-generalist-final" PORT="$port" HOLD_HOURS=2 bash "$ROOT/deploy/submit_5090_yn9b.sh" 2>&1)"
    echo "$out"
    local jid
    jid="$(echo "$out" | grep -oE 'pt-[a-z0-9]+' | head -n 1 || true)"
    if [[ -n "$jid" ]]; then
        echo "${tag}=${jid}" >> "$JOB_LIST"
    fi
}

submit_5090 "champ-5090-1" 30401
submit_5090 "champ-5090-2" 30402
submit_5090 "champ-5090-3" 30403
submit_5090 "champ-5090-4" 30404

TAGS=("champ-5090-1" "champ-5090-2" "champ-5090-3" "champ-5090-4")
DEADLINE=$((SECONDS + 480))
READY_TAGS=()
while (( SECONDS < DEADLINE )); do
  READY_TAGS=()
  summary=""
  for t in "${TAGS[@]}"; do
    epf="$ROOT/runtime/${t}_endpoint.json"
    if [[ -f "$epf" ]]; then
      url="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['endpoint'])" "$epf" 2>/dev/null || true)"
      if [[ -n "$url" ]] && curl -fsS --max-time 3 "${url}/health" >/dev/null 2>&1; then
        READY_TAGS+=("$t")
        summary="${summary} ${t}=OK"
      else
        summary="${summary} ${t}=WAIT"
      fi
    else
      summary="${summary} ${t}=BOOT"
    fi
  done
  echo "[$(date +%H:%M:%S)] ready=${#READY_TAGS[@]}/4 |${summary}"
  if (( ${#READY_TAGS[@]} == 4 )); then
    break
  fi
  sleep 10
done

if (( ${#READY_TAGS[@]} < 2 )); then
  echo "FATAL: Less than 2 Champion pods became ready!"
  exit 1
fi

WORKERS=""
idx=0
for t in "${READY_TAGS[@]}"; do
  ep="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['endpoint'])" "$ROOT/runtime/${t}_endpoint.json")"
  is_ref=0
  if (( idx == 0 )); then is_ref=1; fi
  entry="${t}|NVIDIA RTX 5090 32GB|32|${ep}|${is_ref}|8|24"
  if [[ -z "$WORKERS" ]]; then WORKERS="$entry"; else WORKERS="${WORKERS},${entry}"; fi
  idx=$((idx + 1))
done

echo "=== RUNNING FULL CHAMPION DUAL-PROCESS SYSTEM 1.5 CERTIFICATION (${#READY_TAGS[@]} GPUs) ==="
echo "WORKERS=$WORKERS"
mkdir -p "$ROOT/results/champion_sys15_cert"

"$PY" -u "$ROOT/scripts/run_s2mas_full_pipeline.py" \
  --workers "$WORKERS" \
  --model "yn9b-generalist-final" \
  --num-agents 600 \
  --steps 12 \
  --port 18350 \
  --data-dir "/tmp/ssinfra_champion_sys15_data" \
  --out-dir "$ROOT/results/champion_sys15_cert" \
  --enable-sys15

echo "=== CHAMPION DUAL-PROCESS SYSTEM 1.5 FULL CERTIFICATION COMPLETE ==="
