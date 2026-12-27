#!/usr/bin/env bash
set -euo pipefail
cd /data/projects/guojiamei/ssinfra

echo "=== Submitting Route 1 (v11-prefix-cache) Live Pods: H100 80GB + RTX 5090 32GB ==="
rm -f runtime/v11pc-*_endpoint.json
H_OUT=$(QUOTA_TYPE=spot HOLD_HOURS=1 NODE_TAG=v11pc-h100-1 PORT=30131 bash deploy/submit_h100_yn9b.sh)
echo "$H_OUT"
H_JOB=$(echo "$H_OUT" | grep -oE 'pt-[a-z0-9]+' | head -n 1)

R_OUT=$(QUOTA_TYPE=spot HOLD_HOURS=1 NODE_TAG=v11pc-5090-1 PORT=30133 bash deploy/submit_5090_yn9b.sh)
echo "$R_OUT"
R_JOB=$(echo "$R_OUT" | grep -oE 'pt-[a-z0-9]+' | head -n 1)

cleanup() {
  echo "=== AUTO-STOPPING Route 1 v11pc PODS ($H_JOB, $R_JOB) ==="
  [ -n "${H_JOB:-}" ] && /opt/sco/bin/sco acp jobs stop --workspace-name=share-space "$H_JOB" || true
  [ -n "${R_JOB:-}" ] && /opt/sco/bin/sco acp jobs stop --workspace-name=share-space "$R_JOB" || true
  rm -f runtime/v11pc-*_endpoint.json
}
trap cleanup EXIT

echo "=== Waiting for v11pc-h100-1 ($H_JOB) and v11pc-5090-1 ($R_JOB) ==="
for i in $(seq 1 90); do
  if [ -f runtime/v11pc-h100-1_endpoint.json ] && [ -f runtime/v11pc-5090-1_endpoint.json ]; then
    echo "Both Route 1 v11-prefix-cache endpoints online at tick #$i!"
    break
  fi
  sleep 5
done

if [ ! -f runtime/v11pc-h100-1_endpoint.json ] || [ ! -f runtime/v11pc-5090-1_endpoint.json ]; then
  echo "ERROR: v11pc pods failed to come online!"
  ls -lt logs/ | head -n 10
  exit 1
fi

/usr/bin/python3 -u scripts/run_remote_fastslow_stress.py --prefix v11pc- --suites S1,S6 --n-s1 48 --s6-n 1024 --out results/remote_v11_route1_prefixcache.json
/usr/bin/python3 -u scripts/run_remote_http_and_edge_stress.py --prefix v11pc- --out results/remote_v11_route1_http_edge.json
echo "=== Route 1 v11-prefix-cache Production Verification COMPLETE ==="
