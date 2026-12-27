#!/usr/bin/env bash
set -euo pipefail

SSINFRA=/data/projects/guojiamei/ssinfra
cd "$SSINFRA"

echo "=== Waiting for all 4 YN-9b heterogeneous GPU endpoints ==="
for i in $(seq 1 60); do
    cnt=$(ls -1 runtime/yn9b-*_endpoint.json 2>/dev/null | wc -l || echo 0)
    if [ "$cnt" -ge 4 ]; then
        break
    fi
    echo "  ready=$cnt/4 (wait ${i}x3s)..."
    sleep 3
done

ls -la runtime/yn9b-*_endpoint.json

PYTHONPATH="$SSINFRA:/mnt/afs/260010107/v5_pylibs:/data/projects/AI_Med_Social_simulate/.python-libs" python3 -u - <<'PYEOF'
import json, glob, time, subprocess, sys
from pathlib import Path
from ssinfra.worker.adapters import S2MASDecisionAdapter
from ssinfra.envs.scenarios import SCENARIO_CATALOG, get_scenario_canary_cases

eps = []
for f in sorted(glob.glob("/data/projects/guojiamei/ssinfra/runtime/yn9b-*_endpoint.json")):
    d = json.loads(Path(f).read_text(encoding="utf-8"))
    eps.append(d)
    print(f"  [EP] {d['node_tag']:12s} | {d['gpu_name']:26s} | {d['endpoint']}", flush=True)

if len(eps) < 2:
    raise SystemExit("FATAL: fewer than 2 YN-9b endpoints ready")

# Pick H100 first as reference, then other H100, then 5090s
eps.sort(key=lambda d: (0 if "h100" in d["node_tag"].lower() else 1, d["node_tag"]))

# Quick batch speed & sanity test on H100-1 and 5090-1
items = []
for dom in ("med_jev_care", "info_cascade", "fin_market_run"):
    anchors = SCENARIO_CATALOG[dom]["action_anchors"]
    for c in get_scenario_canary_cases(dom):
        items.append((c["profile"], c["global_context"], c["private_context"], c.get("intervention"), anchors))

h100_ep = eps[0]["endpoint"]
rtx_ep = next((e["endpoint"] for e in eps if "5090" in e["node_tag"].lower()), eps[-1]["endpoint"])

t0 = time.time()
adp_h = S2MASDecisionAdapter(endpoint=h100_ep, row_batch_size=16, candidate_batch_size=48)
out_h = adp_h.predict_distribution_batch(items)
dt_h = time.time() - t0
spd_h = len(items) / max(dt_h, 1e-3)
print(f"[SMOKE H100] {len(items)} rows in {dt_h:.2f}s -> {spd_h:.2f} ag/s", flush=True)
print(f"  Sample Med : {out_h[0][0]}", flush=True)
print(f"  Sample Info: {out_h[len(out_h)//2][0]}", flush=True)
print(f"  Sample Fin : {out_h[-1][0]}", flush=True)

t1 = time.time()
adp_r = S2MASDecisionAdapter(endpoint=rtx_ep, row_batch_size=8, candidate_batch_size=24)
out_r = adp_r.predict_distribution_batch(items)
dt_r = time.time() - t1
spd_r = len(items) / max(dt_r, 1e-3)
print(f"[SMOKE 5090] {len(items)} rows in {dt_r:.2f}s -> {spd_r:.2f} ag/s", flush=True)

est_pool_spd = spd_h * sum(1 for e in eps if "h100" in e["node_tag"].lower()) + spd_r * sum(1 for e in eps if "5090" in e["node_tag"].lower())
print(f"[ESTIMATED 4-GPU POOL THROUGHPUT] ~{est_pool_spd:.1f} ag/s", flush=True)

# Pick N smartly so total pipeline finishes cleanly in ~8-15 minutes with strong statistical power
if est_pool_spd >= 100.0:
    n_agents = 1000
elif est_pool_spd >= 45.0:
    n_agents = 600
elif est_pool_spd >= 20.0:
    n_agents = 400
else:
    n_agents = 240
print(f"[SELECTED SCALE] N={n_agents} agents per 12-step scenario (+ forks + elastic + scaling + 6D eval)", flush=True)

worker_specs = []
for idx, e in enumerate(eps):
    is_h = "h100" in e["node_tag"].lower()
    vram = 80 if is_h else 32
    rbs = 16 if is_h else 8
    cbs = 48 if is_h else 24
    is_ref = 1 if idx == 0 else 0
    worker_specs.append(f"{e['node_tag']}|{e['gpu_name']}|{vram}|{e['endpoint']}|{is_ref}|{rbs}|{cbs}")

cmd = [
    sys.executable, "-u", "/data/projects/guojiamei/ssinfra/scripts/run_s2mas_full_pipeline.py",
    "--workers", ",".join(worker_specs),
    "--model", "s2mas-yn-9b",
    "--num-agents", str(n_agents),
    "--steps", "12",
]
print("[EXEC]", " ".join(cmd), flush=True)
rc = subprocess.call(cmd)
raise SystemExit(rc)
PYEOF
