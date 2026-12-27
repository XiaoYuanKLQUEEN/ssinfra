"""Launch the live interactive ssinfra v8.0 Flagship Demo Server on http://127.0.0.1:18080/console.

Features:
- Real CoordinatorHTTPServer + MerkleStateLedger + Round-Robin Bounded-Async Multi-Sim Scheduler
- Pre-connects 8 heterogeneous nodes (48 slots, 464 GB VRAM):
  2x H100 80GB, 2x RTX 5090 32GB, 2x Ascend 910C 64GB, 1x A800 80GB, 1x Volunteer RTX 4060 INT8 (Grade B)
- Auto-launches 3 concurrent color-coded social simulations (A: Public Opinion, B: Liquidity Run,
  C: Tiered Healthcare) so live multi-experiment shard allocation is visible immediately!
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ssinfra.coordinator.server import start_coordinator_server

DEMO_NODES = [
    ("h100_ref",         "h100-ref-01",  "10.120.4.81",  30091, 8),
    ("h100",             "h100-02",      "10.120.4.82",  30092, 8),
    ("rtx5090_spot",     "rtx5090-01",   "10.120.4.141", 30093, 6),
    ("rtx5090_spot",     "rtx5090-02",   "10.120.4.142", 30094, 6),
    ("ascend910c",       "ascend-01",    "10.188.2.11",  8000,  6),
    ("ascend910c",       "ascend-02",    "10.188.2.12",  8001,  6),
    ("a800",             "a800-01",      "10.120.8.21",  30101, 6),
    ("volunteer_gradeb", "volunteer-01", "203.119.48.71", 11434, 2),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--join-key", default="ssinfra_demo_2026")
    ap.add_argument("--data-dir", default=str(ROOT / "runtime" / "live_demo_ledger"))
    ap.add_argument("--no-prejoin", action="store_true", default=False)
    ap.add_argument("--no-autostart", action="store_true", default=False)
    ap.add_argument("--demo-steps", type=int, default=30)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    if data_dir.exists():
        shutil.rmtree(data_dir, ignore_errors=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    httpd, engine = start_coordinator_server(
        host=args.host,
        port=args.port,
        data_dir=str(data_dir),
        join_key=args.join_key,
        lease_ttl_sec=6,
        block_interval_sec=1.0,
        domain="fin_market_run",
        results_dir=str(ROOT / "results"),
    )

    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()

    print(f"[ssinfra Live Demo] Listening on http://127.0.0.1:{args.port}/console (LAN: http://{httpd.lan_ip}:{args.port}/console)", flush=True)
    print(f"[ssinfra Live Demo] Join Key: {args.join_key} | Lease TTL: 6s | Results: {ROOT / 'results'}", flush=True)

    if not args.no_prejoin:
        time.sleep(0.25)
        joined = []
        for preset, name, ip, port, slots in DEMO_NODES:
            res = httpd.spawn_demo_worker({
                "preset": preset,
                "node_name": name,
                "ip": ip,
                "port": port,
                "max_concurrency": slots,
            })
            joined.append(f"{res['node_name']}({res['trust_grade']})")
        print(f"[ssinfra Live Demo] Pre-joined {len(joined)} heterogeneous nodes: " + ", ".join(joined), flush=True)

        if not args.no_autostart:
            time.sleep(0.2)
            suite = httpd.launch_concurrent_demo_suite(total_steps=args.demo_steps)
            sids = ", ".join(s["sim_id"] for s in suite["simulations"])
            print(f"[ssinfra Live Demo] Auto-launched 3 concurrent color-coded demos: {sids}", flush=True)

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[ssinfra Live Demo] Shutting down...", flush=True)
    finally:
        httpd.shutdown()
        engine.shutdown()


if __name__ == "__main__":
    main()
