#!/usr/bin/env bash
set -euo pipefail
cd /data/projects/guojiamei/ssinfra

cleanup() {
  echo "=== AUTO-STOPPING v10 PODS (pt-d8dkh4w0, pt-4jlw3t1q) ==="
  /opt/sco/bin/sco acp jobs stop --workspace-name=share-space pt-d8dkh4w0 || true
  /opt/sco/bin/sco acp jobs stop --workspace-name=share-space pt-4jlw3t1q || true
  rm -f runtime/v10-*_endpoint.json
}
trap cleanup EXIT

echo "=== Waiting for v10-h100-1 and v10-5090-1 pods to come online ==="
for i in $(seq 1 90); do
  if [ -f runtime/v10-h100-1_endpoint.json ] && [ -f runtime/v10-5090-1_endpoint.json ]; then
    echo "Both v10 endpoints published at check #$i!"
    cat runtime/v10-h100-1_endpoint.json
    echo ""
    cat runtime/v10-5090-1_endpoint.json
    echo ""
    break
  fi
  sleep 5
done

if [ ! -f runtime/v10-h100-1_endpoint.json ] || [ ! -f runtime/v10-5090-1_endpoint.json ]; then
  echo "ERROR: v10 pods did not publish endpoints within 450s!"
  ls -lt logs/ | head -n 10
  exit 1
fi

/usr/bin/python3 -u scripts/run_remote_fastslow_stress.py --prefix v10- --suites S1,S6 --n-s1 48 --s6-n 1024 --out results/remote_fastslow_stress_v10_verify.json
/usr/bin/python3 -u scripts/run_remote_http_and_edge_stress.py --prefix v10- --out results/remote_http_and_edge_stress_v10_verify.json
echo "=== v10 VERIFICATION SUITE DONE ==="
