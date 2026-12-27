#!/usr/bin/env bash
set -euo pipefail
cd /data/projects/guojiamei/ssinfra
for i in $(seq 1 60); do
    n=$(ls runtime/v9-*_endpoint.json 2>/dev/null | wc -l || true)
    echo "[v9-r2] wait ${i}: ${n}/4 endpoints ready"
    if [ "${n}" -ge 4 ]; then
        break
    fi
    sleep 5
done
sleep 5
python3 -u scripts/run_v9_unified_yn9b_shootout.py --stages E2,E3,E4
