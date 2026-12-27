"""Fast local verification for ssinfra v0.5 platform features (3 scenarios + Console UI + reputation)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import threading
import time
from urllib import request as urlrequest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ssinfra.coordinator.server import start_coordinator_server
from ssinfra.envs.scenarios import SCENARIO_CATALOG
from ssinfra.protocol.schemas import HardwareProfile, ModelBinding, NodePolicy, WorkerManifest
from ssinfra.worker.adapters import MockHeteroAdapter
from ssinfra.worker.agent_worker import CrowdsourcedWorker


def _req(url: str, method: str = "GET", body=None, key: str = "test_key"):
    headers = {"X-Join-Key": key}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")
    r = urlrequest.Request(url, data=data, headers=headers, method=method)
    with urlrequest.urlopen(r, timeout=10.0) as resp:
        return resp.status, resp.read().decode("utf-8")


def main() -> None:
    tmp_dir = Path("tmp_v05_test_data")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    httpd, engine = start_coordinator_server(
        host="127.0.0.1",
        port=19876,
        data_dir=str(tmp_dir),
        join_key="test_key",
        block_interval_sec=0.4,
        domain="med_jev_care",
        results_dir="results",
    )
    srv_t = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_t.start()
    base = "http://127.0.0.1:19876"
    try:
        # 1. Console HTML & scenarios & benchmarks endpoints
        code, html = _req(f"{base}/console")
        assert code == 200 and "ssinfra" in html and "异构算力众包社会仿真平台" in html
        code, sc_raw = _req(f"{base}/v1/scenarios")
        sc_data = json.loads(sc_raw)
        assert code == 200 and len(sc_data["scenarios"]) == 3
        code, bm_raw = _req(f"{base}/v1/benchmarks")
        bm_data = json.loads(bm_raw)
        assert code == 200 and isinstance(bm_data["archives"], list)

        # 2. Register 2 mock heterogeneous workers with model_id="*"
        w1 = CrowdsourcedWorker(
            server_url=base,
            join_key="test_key",
            manifest=WorkerManifest(
                node_name="mock-h100",
                hardware=HardwareProfile(provider_type="local_cuda", device_model="NVIDIA H100 80GB", vram_gb=80.0),
                model=ModelBinding(model_id="*"),
                policy=NodePolicy(is_trusted_reference=True),
            ),
            adapter=MockHeteroAdapter(latency_per_agent_ms=0.5),
            stop_on_sim_finished=False,
        )
        w2 = CrowdsourcedWorker(
            server_url=base,
            join_key="test_key",
            manifest=WorkerManifest(
                node_name="mock-910c",
                hardware=HardwareProfile(provider_type="local_npu", device_model="Huawei Ascend 910C", vram_gb=64.0),
                model=ModelBinding(model_id="*"),
            ),
            adapter=MockHeteroAdapter(latency_per_agent_ms=0.8, drift_bias=0.01),
            stop_on_sim_finished=False,
        )
        w1.register_and_calibrate()
        w2.register_and_calibrate()

        stop_evt = threading.Event()
        def _run_w(w: CrowdsourcedWorker):
            while not stop_evt.is_set():
                code, res = w._http_json(
                    "POST",
                    "/v1/tasks/pull",
                    body={"desired_shards": 1, "preferred_shard_ids": list(w.recent_shard_ids)},
                )
                leases = res.get("leases", []) if code == 200 else []
                if leases:
                    for ls in leases:
                        w._process_lease(ls)
                else:
                    time.sleep(0.05)

        t1 = threading.Thread(target=_run_w, args=(w1,), daemon=True)
        t2 = threading.Thread(target=_run_w, args=(w2,), daemon=True)
        t1.start()
        t2.start()

        # 3. Run all 3 scenarios + fork on each
        for dom in ("med_jev_care", "info_cascade", "fin_market_run"):
            sid = f"test_{dom}"
            code, resp = _req(
                f"{base}/v1/sims/create",
                "POST",
                {
                    "sim_id": sid,
                    "domain": dom,
                    "model_id": "med-jev-llama3-8b",
                    "num_agents": 48,
                    "num_communities": 4,
                    "min_shard_size": 10,
                    "max_shard_size": 16,
                    "total_steps": 2,
                    "staleness_window_s": 1,
                },
            )
            assert code == 200, resp
            for _ in range(100):
                _, st_raw = _req(f"{base}/v1/status")
                st = json.loads(st_raw)
                if st["simulations"][sid]["status"] == "COMPLETED":
                    break
                time.sleep(0.1)
            assert st["simulations"][sid]["status"] == "COMPLETED"
            preset = SCENARIO_CATALOG[dom]["preset_interventions"][0]["overlay"]
            code, fresp = _req(
                f"{base}/v1/sims/fork",
                "POST",
                {
                    "parent_sim_id": sid,
                    "new_sim_id": f"{sid}_fork",
                    "from_block_height": 1,
                    "intervention_overlay": preset,
                    "extra_steps": 1,
                },
            )
            assert code == 200, fresp
            for _ in range(100):
                _, st_raw = _req(f"{base}/v1/status")
                st = json.loads(st_raw)
                if st["simulations"][f"{sid}_fork"]["status"] == "COMPLETED":
                    break
                time.sleep(0.1)
            assert st["simulations"][f"{sid}_fork"]["status"] == "COMPLETED"

        stop_evt.set()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)

        _, st_raw = _req(f"{base}/v1/status")
        st = json.loads(st_raw)
        assert len(st["simulations"]) == 6
        assert len(st["recent_dispatches"]) > 0
        for wid, w in st["workers"].items():
            assert w["reputation_score"] >= 90.0
            assert w["compute_credits"] > 0.0
        print("v0.5 PLATFORM TEST PASSED (Console + 3 Scenarios + 3 Forks + Reputation/Credits)!")
    finally:
        httpd.shutdown()
        engine.shutdown()
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
