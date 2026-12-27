#!/usr/bin/env bash
set -euo pipefail
cd /data/projects/guojiamei/ssinfra

DISTILL_JOB="${1:-}"
echo "=== Waiting for Route 2 Distillation ($DISTILL_JOB) to save SSInfra-FastS1-Qwen3-1.7B-Distilled ==="
for i in $(seq 1 120); do
  if [ -f runtime/route2_distill_done.flag ]; then
    echo "Route 2 distillation DONE at tick #$i!"
    cat results/route2_distill_1p7b_h100.json
    echo ""
    break
  fi
  if [ -n "$DISTILL_JOB" ]; then
    LINE=$(/opt/sco/bin/sco acp jobs list --workspace-name=share-space | grep "$DISTILL_JOB" || true)
    if echo "$LINE" | grep -qE "FAILED|STOPPED"; then
      echo "ERROR: $DISTILL_JOB ended unexpectedly: $LINE"
      LOG=$(ls -t logs/route2_distill_h100_*.log 2>/dev/null | head -n 1 || true)
      [ -n "$LOG" ] && tail -n 80 "$LOG"
      exit 1
    fi
  fi
  sleep 10
done

if [ ! -f runtime/route2_distill_done.flag ]; then
  echo "ERROR: Route 2 distillation timed out!"
  exit 1
fi

echo "=== Submitting Route 2 (v11-asymmetric 1.7B+9B) Live Pods: H100 80GB + RTX 5090 32GB ==="
rm -f runtime/v11asym-*_endpoint.json

H_OUT=$(/opt/sco/bin/sco acp jobs create \
  --workspace-name=share-space \
  --aec2-name=share-cluster \
  --job-name="ssinfra-gjm-v11asym-h100-$(date -u +%m%d-%H%M)" \
  --container-image-url="registry.cn-sh-01g.sensecore.cn/ccr-zhicheng-02/260010107:main-20260831221308" \
  --training-framework=pytorch \
  --worker-spec="n6ls.iu.i40.1.4c64g" \
  --worker-nodes=1 \
  --priority=NORMAL \
  --quota-type=spot \
  --storage-mount="01a04263-91e5-7603-bc01-c67e503da6b5:/mnt/afs" \
  --command="NODE_TAG=v11asym-h100-1 PORT=30141 HOLD_HOURS=1 bash /mnt/afs/260010107/projects/guojiamei/ssinfra/deploy/start_dual_asymmetric_pod.sh")
echo "$H_OUT"
H_JOB=$(echo "$H_OUT" | grep -oE 'pt-[a-z0-9]+' | head -n 1)

R_OUT=$(/opt/sco/bin/sco acp jobs create \
  --workspace-name=share-space \
  --aec2-name=computing-cluster-5090-01g \
  --job-name="ssinfra-gjm-v11asym-5090-$(date -u +%m%d-%H%M)" \
  --container-image-url="registry.cn-sh-01g.sensecore.cn/lepton-trainingjob/ngc-pytorch:25.06-cu12.9-py3.12-ubuntu24.04" \
  --training-framework=pytorch \
  --worker-spec="n12lp.nn.i10a.1" \
  --worker-nodes=1 \
  --priority=NORMAL \
  --quota-type=spot \
  --storage-mount="01a04263-91e5-7603-bc01-c67e503da6b5:/mnt/afs,019eba92-c2ee-78ef-953f-e2d087fbb861:/afs2" \
  --command="NODE_TAG=v11asym-5090-1 PORT=30143 HOLD_HOURS=1 bash /mnt/afs/260010107/projects/guojiamei/ssinfra/deploy/start_dual_asymmetric_pod.sh")
echo "$R_OUT"
R_JOB=$(echo "$R_OUT" | grep -oE 'pt-[a-z0-9]+' | head -n 1)

cleanup() {
  echo "=== AUTO-STOPPING Route 2 v11asym PODS ($H_JOB, $R_JOB) ==="
  [ -n "${H_JOB:-}" ] && /opt/sco/bin/sco acp jobs stop --workspace-name=share-space "$H_JOB" || true
  [ -n "${R_JOB:-}" ] && /opt/sco/bin/sco acp jobs stop --workspace-name=share-space "$R_JOB" || true
  rm -f runtime/v11asym-*_endpoint.json
}
trap cleanup EXIT

echo "=== Waiting for v11asym-h100-1 ($H_JOB) and v11asym-5090-1 ($R_JOB) ==="
for i in $(seq 1 90); do
  if [ -f runtime/v11asym-h100-1_endpoint.json ] && [ -f runtime/v11asym-5090-1_endpoint.json ]; then
    echo "Both Route 2 v11-asymmetric (1.7B+9B) endpoints online at tick #$i!"
    break
  fi
  sleep 5
done

if [ ! -f runtime/v11asym-h100-1_endpoint.json ] || [ ! -f runtime/v11asym-5090-1_endpoint.json ]; then
  echo "ERROR: v11asym pods failed to come online!"
  ls -lt logs/ | head -n 10
  exit 1
fi

/usr/bin/python3 -u scripts/run_remote_fastslow_stress.py --prefix v11asym- --suites S1,S2,S3,S6 --n-s1 48 --s2-bs 48 --s3-n 512 --s6-n 1024 --out results/remote_v11_route2_asymmetric.json
/usr/bin/python3 -u scripts/run_remote_http_and_edge_stress.py --prefix v11asym- --out results/remote_v11_route2_http_edge.json
echo "=== Route 2 v11-asymmetric (1.7B+9B) Production Verification COMPLETE ==="
