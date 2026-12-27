#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/projects/guojiamei/ssinfra"
TAGS=(
  "socpsych-pure-h100-1"
  "socpsych-pure-h100-2"
  "socpsych-pure-5090-1"
  "socpsych-merged-h100-1"
  "socpsych-merged-5090-1"
)

DEADLINE=$((SECONDS + 480))
while (( SECONDS < DEADLINE )); do
  ready=0
  summary=""
  for t in "${TAGS[@]}"; do
    epf="$ROOT/runtime/${t}_endpoint.json"
    if [[ -f "$epf" ]]; then
      url="$(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['endpoint'])" "$epf" 2>/dev/null || true)"
      if [[ -n "$url" ]] && curl -fsS --max-time 3 "${url}/health" >/dev/null 2>&1; then
        ready=$((ready + 1))
        summary="${summary} ${t}=OK(${url})"
      else
        summary="${summary} ${t}=WAIT_HEALTH"
      fi
    else
      summary="${summary} ${t}=BOOTING"
    fi
  done
  echo "[$(date +%H:%M:%S)] ready=${ready}/5 |${summary}"
  if (( ready == 5 )); then
    echo "=== ALL 5 HETEROGENEOUS GPUS READY ==="
    for t in "${TAGS[@]}"; do
      echo "--- ${t} ---"
      cat "$ROOT/runtime/${t}_endpoint.json"
    done
    exit 0
  fi
  sleep 10
done

echo "=== TIMEOUT WAITING FOR ALL 5 GPUS ==="
/opt/sco/bin/sco acp jobs list --workspace-name=share-space --user-name=260010107 --page-size=10
exit 1
