"""End-to-End Verification Demo for ssinfra v0.2 (Heterogeneous Async + Fault Recovery + Fork + CheckList).

Run directly:
    python scripts/demo_hetero_async.py
or via CLI:
    python -m ssinfra demo
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time

# Allow running directly via `python scripts/demo_hetero_async.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ssinfra.coordinator.ledger import MerkleStateLedger
from ssinfra.coordinator.server import start_coordinator_server
from ssinfra.eval.checklist_suite import run_full_checklist_suite
from ssinfra.protocol.schemas import (
    HardwareProfile,
    ModelBinding,
    NodePolicy,
    RuntimeProfile,
    WorkerCapabilities,
    WorkerManifest,
)
from ssinfra.worker.adapters import MockHeteroAdapter
from ssinfra.worker.agent_worker import CrowdsourcedWorker


def _make_worker(
    server_url: str,
    name: str,
    provider: str,
    device: str,
    latency_ms: float,
    drift: float = 0.0,
    noise: float = 0.0,
    is_ref: bool = False,
    shards_per_pull: int = 1,
) -> CrowdsourcedWorker:
    manifest = WorkerManifest(
        node_name=name,
        hardware=HardwareProfile(provider_type=provider, device_model=device),
        runtime=RuntimeProfile(engine="mock-openai-compat", openai_compat=True),
        model=ModelBinding(model_id="jeff-7b-v1"),
        capabilities=WorkerCapabilities(prob_mode="topk_logprobs"),
        policy=NodePolicy(is_trusted_reference=is_ref),
    )
    adapter = MockHeteroAdapter(
        latency_per_agent_ms=latency_ms,
        drift_bias=drift,
        noise_std=noise,
    )
    return CrowdsourcedWorker(
        server_url=server_url,
        join_key="demo_key",
        manifest=manifest,
        adapter=adapter,
        desired_shards=shards_per_pull,
        stop_on_sim_finished=True,
        verbose=True,
    )


def run_end_to_end_demo() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="ssinfra_demo_"))
    port = 19090
    server_url = f"http://127.0.0.1:{port}"
    print(f"=== [1/6] Starting Coordinator (data_dir={tmp_dir}) ===", flush=True)

    httpd, engine = start_coordinator_server(
        host="127.0.0.1",
        port=port,
        data_dir=str(tmp_dir),
        join_key="demo_key",
        lease_ttl_sec=6,
        block_interval_sec=1.0,
    )
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()

    try:
        # 1. Create modular social simulation
        sim_info = engine.create_simulation(
            {
                "sim_id": "sim_hetero_demo",
                "model_id": "jeff-7b-v1",
                "num_agents": 120,
                "num_communities": 6,
                "min_shard_size": 16,
                "max_shard_size": 24,
                "partition_mode": "community",
                "total_steps": 6,
                "staleness_window_s": 2,
                "seed": 42,
                "interventions": [
                    {"step": 3, "end_step": 4, "type": "subsidy", "strength": 0.6},
                ],
            }
        )
        print(
            f"[sim created] cut_ratio={sim_info['partition']['cut_ratio']} "
            f"(vs random baseline {sim_info['partition']['random_baseline_cut_ratio']}), "
            f"num_shards={sim_info['partition']['num_shards']}",
            flush=True,
        )

        # 2. Test admission canary rejecting a misconfigured node (forgot LoRA)
        print("\n=== [2/6] Verifying Admission Canary Rejects Broken Card ===", flush=True)
        bad_worker = _make_worker(
            server_url, "broken-no-lora", "local_rocm", "AMD-Broken", latency_ms=1.0, drift=1.6
        )
        bad_ok = bad_worker.register_and_calibrate()
        assert not bad_ok, "Expected broken worker to be rejected by canary!"
        print("[PASS] Misconfigured card rejected cleanly before touching any simulation shard.", flush=True)

        # 3. Launch 4 heterogeneous workers (NVIDIA Ref, Ascend NPU, AMD ROCm, Slow API)
        print("\n=== [3/6] Running Asynchronous Heterogeneous Pool (N卡 + 昇腾 + A卡 + API) ===", flush=True)
        workers = [
            _make_worker(server_url, "nvidia-4090-ref", "local_cuda", "RTX-4090", latency_ms=2.0, drift=0.0, is_ref=True, shards_per_pull=2),
            _make_worker(server_url, "ascend-910b", "local_npu", "Ascend-910B", latency_ms=3.0, drift=0.03, noise=0.01, shards_per_pull=2),
            _make_worker(server_url, "amd-7900xtx", "local_rocm", "RX-7900XTX", latency_ms=6.0, drift=0.10, noise=0.02, shards_per_pull=1),
            _make_worker(server_url, "commercial-api", "remote_api", "DeepSeek-API", latency_ms=12.0, drift=0.05, noise=0.03, shards_per_pull=1),
        ]
        threads = [threading.Thread(target=w.run_forever, daemon=True) for w in workers]
        for t in threads:
            t.start()

        # Simulate hardware drop: kill AMD worker mid-run
        time.sleep(1.2)
        print("\n=== [4/6] Fault Injection: Killing AMD Worker & Simulating Coordinator Power-Loss + Torn WAL ===", flush=True)
        workers[2].stop()
        print("[fault] AMD worker stopped abruptly (simulating hardware crash / cable unplug).", flush=True)

        # Simulate Coordinator abrupt shutdown + append torn garbage bytes to WAL + restart
        httpd.shutdown()
        httpd.server_close()
        engine.shutdown()

        wal_file = tmp_dir / "sim_hetero_demo" / "wal" / "pending_txs.wal"
        with open(wal_file, "ab") as f:
            f.write(b"\x00\x00\x00\x99CORRUPT_TORN_TAIL_BYTES")
        print("[fault] Appended simulated torn power-loss bytes to WAL; restarting Coordinator...", flush=True)

        httpd, engine = start_coordinator_server(
            host="127.0.0.1",
            port=port,
            data_dir=str(tmp_dir),
            join_key="demo_key",
            lease_ttl_sec=6,
            block_interval_sec=0.8,
        )
        srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        srv_thread.start()
        print(f"[recovered] {json.dumps(engine.recovery_report, ensure_ascii=False)}", flush=True)

        # Wait for remaining heterogeneous workers to finish the simulation seamlessly
        for t in threads:
            t.join(timeout=30.0)

        status = engine.get_status()
        sim_st = status["simulations"]["sim_hetero_demo"]
        assert sim_st["status"] == "COMPLETED", f"Simulation did not finish: {sim_st}"

        # 5. Verify Merkle Hash Chain integrity & Counterfactual Fork
        print("\n=== [5/6] Verifying Merkle State Chain & Counterfactual Fork ===", flush=True)
        ledger = MerkleStateLedger(tmp_dir, "sim_hetero_demo")
        ok, msg, n_blocks = ledger.verify_chain()
        ledger.close()
        assert ok, f"Merkle chain verification failed: {msg}"
        print(f"[PASS] Merkle hash chain verified: {n_blocks} blocks, status={msg}", flush=True)

        fork_res = engine.fork_simulation(
            parent_sim_id="sim_hetero_demo",
            new_sim_id="sim_hetero_counterfactual",
            from_block_height=min(1, n_blocks - 1),
            intervention_overlay={"step": 2, "end_step": 6, "type": "strong_nudge", "strength": 0.95},
            extra_steps=2,
        )
        print(f"[PASS] Counterfactual fork created: {json.dumps(fork_res, ensure_ascii=False)}", flush=True)

        # 6. Run CheckList 5-Axiom Behavioral & Cross-Hardware Suite
        print("\n=== [6/6] Running CheckList Behavioral & Cross-Hardware Evaluation ===", flush=True)
        eval_res = run_full_checklist_suite()
        print(json.dumps(eval_res, indent=2, ensure_ascii=False), flush=True)
        print("\n[ALL CHECKS PASSED] ssinfra v0.2 end-to-end verification succeeded!", flush=True)

    finally:
        try:
            httpd.shutdown()
            httpd.server_close()
            engine.shutdown()
        except Exception:
            pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    run_end_to_end_demo()
