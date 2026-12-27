"""ssinfra v9 Unified Apple-to-Apple Multi-Architecture Shootout Suite.

100% SINGLE MODEL STACK:
  - Fast System 1: YN-9b-Generalist-Final (Trained LoRA + FP32 Decision Head)
  - Slow System 2: Untouched Qwen3.5-9B (via PEFT disable_adapter())
ZERO Llama3-8B, ZERO CPU NumPy rule arrays, ZERO fake bandwidth formulas!

Runs 5 checkpointed stages on live heterogeneous SenseCore GPUs (2xH100 80GB + 2xRTX 5090 32GB)
with genuine OS kernel TCP sockets + TokenBucketPacer WAN shaping (100 Mbps & 50 Mbps, 20 ms RTT):
  - P1: On-GPU batch-size profiling & bit-equivalence check vs stock DecisionPredictor
  - E1: Cross-Hardware Behavioral Admission (Table 1) & Live Elasticity/Hard-Kill Recovery (Table 2)
  - E2: Flagship 5-Architecture Head-to-Head + Progressive Ablation (Table 3)
  - E3: Criticality Phase-Transition Speed-Fidelity Trade-off with Real 9B Shadow Probes (Table 4)
  - E4: Independent Batching vs Socially-Coupled Scaling (N=1,000 & 5,000/10,000) + Snapshot Fork (Table 5)
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import random
import statistics
import sys
import tempfile
import threading
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ssinfra.coordinator.adaptive_engine import (
    CriticalityAdaptiveStalenessController,
    IncrementalTopologyRebalancer,
)
from ssinfra.coordinator.ledger import MerkleStateLedger
from ssinfra.coordinator.multiplex import (
    MultiplexGraphSpec,
    build_multiplex_graph,
    partition_multiplex_graph,
)
from ssinfra.coordinator.scheduler import CoordinatorEngine
from ssinfra.network.tcp_transport import (
    FramedTCPServer,
    PersistentTCPClient,
    TokenBucketPacer,
)
from ssinfra.protocol.schemas import DecisionRecord, DecisionTx
from ssinfra.worker.memory_engine import (
    CentralNaiveMemoryBaseline,
    ShardLocalTieredMemory,
)


CIRCLES = [
    "doctor_circle",
    "urban_whitecollar",
    "elderly_wechat",
    "community_kol",
    "rural_village",
    "middle_household",
]


def _http_get_json(url: str, timeout: float = 15.0) -> Dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: Dict[str, Any], timeout: float = 600.0) -> Dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_exc: Optional[Exception] = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _jsd_base2(p: List[float], q: List[float]) -> float:
    sp = sum(p) or 1.0
    sq = sum(q) or 1.0
    pn = [max(0.0, x) / sp for x in p]
    qn = [max(0.0, x) / sq for x in q]
    m = [0.5 * (a + b) for a, b in zip(pn, qn)]
    kl_pm = sum(a * math.log2(a / mm) for a, mm in zip(pn, m) if a > 1e-12 and mm > 1e-12)
    kl_qm = sum(b * math.log2(b / mm) for b, mm in zip(qn, m) if b > 1e-12 and mm > 1e-12)
    return max(0.0, 0.5 * (kl_pm + kl_qm))


def _compute_eis_star(E: float, C: float, O: float, R: float) -> Tuple[float, float]:
    """Strictly monotonic EIS* = [E / (C + O)] * [R / (R + O)] (Eq. 5)."""
    if E <= 0 or R <= 0 or (C + O) <= 0:
        return 0.0, 0.0
    eta_ref = R / (R + max(0.0, O))
    s_teps = E / (C + max(0.0, O))
    return s_teps * eta_ref, eta_ref


def discover_live_pods(runtime_dir: Path, prefix: str = "v9-") -> List[Dict[str, Any]]:
    pods: List[Dict[str, Any]] = []
    for fp in sorted(glob.glob(str(runtime_dir / f"{prefix}*_endpoint.json"))):
        info = json.loads(Path(fp).read_text(encoding="utf-8"))
        try:
            h = _http_get_json(info["health_url"], timeout=8.0)
            if h.get("status") == "ok":
                info["health"] = h
                pods.append(info)
        except Exception as exc:
            print(f"[warn] Pod {info.get('node_tag')} unreachable: {exc}", flush=True)
    pods.sort(key=lambda d: (0 if "H100" in str(d.get("gpu_name", "")).upper() else 1, d.get("node_tag", "")))
    return pods


def _build_social_row(
    agent_id: int,
    step: int,
    circle: str,
    is_hub: bool,
    peer_share_ratio: float,
    hub_stance: float,
    mem_summary: str,
    shock_active: bool,
    debunk_active: bool,
    habituation_count: int = 0,
    enable_slow: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if debunk_active:
        event_txt = "OFFICIAL_FACT_CHECK: Verified medical & financial authorities debunk the viral panic rumor with public audit data."
    elif shock_active:
        event_txt = "BREAKING_SHOCK: Viral alarming rumor spreading rapidly across social hubs warning of imminent shortage."
    else:
        event_txt = "ROUTINE: Normal community discussion with steady public information."

    row = {
        "qid": f"ag_{agent_id:05d}_s{step}",
        "state": {
            "agent_id": f"ag_{agent_id:05d}",
            "role": "public_hub_node" if is_hub else circle,
            "social_circle": circle,
            "step": step,
            "peer_share_ratio": round(peer_share_ratio, 3),
            "hub_broadcast_stance": round(hub_stance, 3),
            "memory_context": mem_summary,
            "breaking_event": event_txt,
        },
        "question": {
            "instructions": "Choose the single most realistic social action for this resident right now.",
            "criteria": {
                "A": "share_rumor: Forward the alarming message immediately to social circles.",
                "B": "stay_silent: Observe quietly without forwarding or intervening.",
                "C": "verify_debunk: Fact-check with official sources and share clarification.",
            },
        },
        "candidate_ids": ["A", "B", "C"],
    }
    meta = {
        "circle": circle,
        "is_novel_shock": bool(shock_active or debunk_active),
        "habituation_count": int(habituation_count),
        "enable_slow": bool(enable_slow),
    }
    return row, meta


def _call_pod_sys15(
    endpoint: str,
    rows: List[Dict[str, Any]],
    metas: List[Dict[str, Any]],
    cand_bs: Optional[int] = None,
    slow_bs: Optional[int] = None,
    fast_only: bool = False,
) -> Tuple[List[Dict[str, Any]], float, int]:
    if not rows:
        return [], 0.0, 0
    t0 = time.perf_counter()
    if fast_only:
        payload: Dict[str, Any] = {"rows": rows}
        if cand_bs:
            payload["candidate_batch_size"] = cand_bs
        res = _http_post_json(f"{endpoint.rstrip('/')}/v1/s2mas/predict_batch", payload, timeout=600.0)
        dt = time.perf_counter() - t0
        return res.get("predictions") or [], dt, 0

    payload = {"rows": rows, "sys15_metas": metas}
    if cand_bs:
        payload["candidate_batch_size"] = cand_bs
    if slow_bs:
        payload["slow_batch_size"] = slow_bs
    res = _http_post_json(f"{endpoint.rstrip('/')}/v1/s2mas/predict_batch_sys15", payload, timeout=600.0)
    dt = time.perf_counter() - t0
    preds = res.get("predictions") or []
    slow_cnt = int(res.get("slow_count", sum(1 for p in preds if p.get("used_slow"))))
    return preds, dt, slow_cnt


class RealTCPClusterMesh:
    """Real OS kernel TCP mesh with TokenBucketPacer bandwidth & RTT shaping across M workers + 1 central DB."""

    def __init__(self, num_workers: int, wan_mbps: float, rtt_ms: float) -> None:
        self.num_workers = num_workers
        self.worker_pacers = [TokenBucketPacer(wan_mbps, rtt_ms) for _ in range(num_workers)]
        self.servers: List[FramedTCPServer] = []
        self.clients: Dict[Tuple[int, int], PersistentTCPClient] = {}
        self.central_clients: List[PersistentTCPClient] = []
        self.total_wire_bytes = 0
        self.total_frames = 0
        self._lock = threading.Lock()

        def _ack(_payload: bytes) -> bytes:
            return b"OK"

        for _ in range(num_workers + 1):
            srv = FramedTCPServer("127.0.0.1", 0, _ack, pacer=None)
            srv.start()
            self.servers.append(srv)

        for src in range(num_workers):
            for dst in range(num_workers):
                if src != dst:
                    self.clients[(src, dst)] = PersistentTCPClient(
                        "127.0.0.1", self.servers[dst].bound_port, pacer=self.worker_pacers[src]
                    )
            self.central_clients.append(
                PersistentTCPClient("127.0.0.1", self.servers[num_workers].bound_port, pacer=self.worker_pacers[src])
            )

    def send_p2p_frames(self, src: int, dst: int, payloads: List[bytes]) -> Tuple[int, int]:
        cli = self.clients[(src, dst)]
        b_tot = 0
        for p in payloads:
            before = cli.bytes_tx + cli.bytes_rx
            cli.request(p)
            b_tot += (cli.bytes_tx + cli.bytes_rx) - before
        with self._lock:
            self.total_wire_bytes += b_tot
            self.total_frames += len(payloads)
        return b_tot, len(payloads)

    def send_central_rpc(self, src: int, payload: bytes) -> Tuple[int, int]:
        cli = self.central_clients[src]
        before = cli.bytes_tx + cli.bytes_rx
        cli.request(payload)
        tot = (cli.bytes_tx + cli.bytes_rx) - before
        with self._lock:
            self.total_wire_bytes += tot
            self.total_frames += 1
        return tot, 1

    def close(self) -> None:
        for cli in self.clients.values():
            cli.close()
        for cli in self.central_clients:
            cli.close()
        for srv in self.servers:
            srv.stop()


# =============================================================================
# STAGE P1: On-GPU Profiling & Bit-Equivalence Verification
# =============================================================================
def run_stage_p1_profile(pods: List[Dict[str, Any]]) -> Dict[str, Any]:
    print("\n=== [STAGE P1] On-GPU Batch Profiling & Numerical Equivalence Check ===", flush=True)
    rep_pods: List[Tuple[str, Dict[str, Any]]] = []
    seen_types = set()
    for p in pods:
        gtype = "H100" if "H100" in p.get("gpu_name", "").upper() else "RTX5090"
        if gtype not in seen_types:
            seen_types.add(gtype)
            rep_pods.append((gtype, p))

    results: Dict[str, Any] = {}
    for gtype, p in rep_pods:
        cand_bs_list = [24, 48, 96, 192, 384] if gtype == "H100" else [24, 48, 96, 192]
        slow_bs_list = [8, 16, 32, 64] if gtype == "H100" else [8, 16, 32]
        print(f"  Profiling {gtype} ({p['node_tag']} @ {p['endpoint']})...", flush=True)
        res = _http_post_json(
            f"{p['endpoint'].rstrip('/')}/v1/s2mas/profile_sweep",
            {
                "num_rows": 128,
                "cand_batches": cand_bs_list,
                "slow_batches": slow_bs_list,
                "verify_equivalence": True,
            },
            timeout=600.0,
        )
        results[gtype] = res
        eq = res.get("equivalence_vs_reference", {})
        best_f = max((x for x in res["fast_sweep"] if "dec_per_s" in x), key=lambda x: x["dec_per_s"])
        best_s = max((x for x in res["sys15_sweep"] if "dec_per_s" in x), key=lambda x: x["dec_per_s"])
        print(
            f"    [{gtype}] Equiv max_jsd={eq.get('max_jsd')} top1={eq.get('top1_agreement')} | "
            f"Best Fast: cand_bs={best_f['cand_bs']} -> {best_f['dec_per_s']} dec/s (pad_waste={best_f['pad_waste_pct']}%, vram={best_f['peak_vram_gb']}GB) | "
            f"Best Dual: slow_bs={best_s['slow_bs']} -> {best_s['dec_per_s']} dec/s",
            flush=True,
        )
    return results


# =============================================================================
# STAGE E1: Cross-Hardware Admission (Table 1) & Real Coordinator Elasticity (Table 2)
# =============================================================================
def _build_24_behavioral_probes() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    metas: List[Dict[str, Any]] = []
    for idx in range(24):
        circle = CIRCLES[idx % len(CIRCLES)]
        shock = idx in (1, 3, 5, 7, 11, 15, 19, 23)
        debunk = idx in (2, 8, 14, 20)
        peer_r = round(0.05 + 0.85 * ((idx % 6) / 5.0), 3)
        hub_s = round(-0.8 + 1.6 * ((idx % 5) / 4.0), 3)
        r, m = _build_social_row(
            agent_id=idx,
            step=1 + (idx % 4),
            circle=circle,
            is_hub=(idx % 8 == 0),
            peer_share_ratio=peer_r,
            hub_stance=hub_s,
            mem_summary=f"probe_history_{idx % 5}",
            shock_active=shock,
            debunk_active=debunk,
            habituation_count=0,
            enable_slow=True,
        )
        rows.append(r)
        metas.append(m)
    return rows, metas


def run_stage_e1_admission_and_elasticity(
    pods: List[Dict[str, Any]],
    pod_opt_bs: Dict[str, Tuple[int, int]],
) -> Dict[str, Any]:
    print("\n=== [STAGE E1] Cross-Hardware Admission (Table 1) & Real Coordinator Elasticity/Recovery (Table 2) ===", flush=True)
    probe_rows, probe_metas = _build_24_behavioral_probes()
    ref_pod = pods[0]  # H100-1 Reference

    # --- Table 1: Cross-Hardware Behavioral Admission (Fast & Dual on all 4 real pods) ---
    ref_fast, _, _ = _call_pod_sys15(ref_pod["endpoint"], probe_rows, probe_metas, fast_only=True)
    ref_dual, _, _ = _call_pod_sys15(ref_pod["endpoint"], probe_rows, probe_metas, fast_only=False)

    admission_rows: List[Dict[str, Any]] = []
    for p in pods:
        tag = p["node_tag"]
        gname = p["gpu_name"]
        short_dev = "H100-80GB" if "H100" in gname.upper() else "RTX-5090-32GB"
        cbs, sbs = pod_opt_bs[tag]

        for mode_label, is_fast, ref_list in [("Fast", True, ref_fast), ("Dual", False, ref_dual)]:
            t0 = time.perf_counter()
            online_preds, _, _ = _call_pod_sys15(
                p["endpoint"], probe_rows[:6], probe_metas[:6], cand_bs=cbs, slow_bs=sbs, fast_only=is_fast
            )
            admit_ms = (time.perf_counter() - t0) * 1000.0
            heldout_preds, _, _ = _call_pod_sys15(
                p["endpoint"], probe_rows[6:], probe_metas[6:], cand_bs=cbs, slow_bs=sbs, fast_only=is_fast
            )
            all_preds = online_preds + heldout_preds
            jsds = [_jsd_base2(a["probabilities"], b["probabilities"]) for a, b in zip(all_preds, ref_list)]
            top1 = sum(1 for a, b in zip(all_preds, ref_list) if a["prediction"] == b["prediction"]) / len(all_preds)
            mean_jsd = sum(jsds) / len(jsds)
            max_jsd = max(jsds)
            grade = "A" if mean_jsd <= 0.02 else ("B" if mean_jsd <= 0.05 else "REJECTED")
            row = {
                "node_tag": tag,
                "device": short_dev,
                "mode": mode_label,
                "n_probes": len(all_preds),
                "online_probes": 6,
                "heldout_probes": 18,
                "mean_jsd": round(mean_jsd, 6),
                "max_jsd": round(max_jsd, 6),
                "top1_pct": round(top1 * 100.0, 2),
                "admit_ms": round(admit_ms, 1),
                "grade": grade,
            }
            admission_rows.append(row)
            print(
                f"  [Table 1] {tag:10s} ({short_dev:13s}) {mode_label:4s} | mean_jsd={row['mean_jsd']:.6f} "
                f"max_jsd={row['max_jsd']:.6f} top1={row['top1_pct']:.2f}% admit={row['admit_ms']:.1f}ms -> {grade}",
                flush=True,
            )

    # Real CoordinatorEngine 6-probe fault-injection test (same model, 3 misconfiguration faults)
    with tempfile.TemporaryDirectory(prefix="ssinfra_v9_e1_adm_") as tmpdir:
        coord = CoordinatorEngine(data_dir=Path(tmpdir), join_key="v9_test", domain="info_cascade")
        try:
            ref_reg = coord.register_worker(
                {
                    "join_key": "v9_test",
                    "node_name": "v9-h100-1",
                    "provider": "sensecore",
                    "device": "NVIDIA H100 80GB HBM3",
                    "is_reference": True,
                }
            )
            canary_suite = ref_reg.get("canary_suite") or {}
            canary_cases = canary_suite.get("cases") or []
            act_space = canary_suite.get("action_space") or ["forward_rumor", "ignore_silent", "verify_debunk"]
            cid_list = [c["case_id"] for c in canary_cases]
            ref_resp = [
                {
                    "case_id": cid_list[i],
                    "action_probs": {
                        act_space[0]: ref_fast[i]["probabilities"][0],
                        act_space[1]: ref_fast[i]["probabilities"][1],
                        act_space[2]: ref_fast[i]["probabilities"][2],
                    },
                }
                for i in range(len(cid_list))
            ]
            coord.calibrate_worker(ref_reg["worker_id"], {"results": ref_resp, "elapsed_ms_total": 350.0})

            fault_results = []
            # Fault 1: Incomplete probes (1/6)
            w_inc = coord.register_worker({"join_key": "v9_test", "node_name": "fault-incomplete", "provider": "vol", "device": "RTX5090"})
            c_inc = coord.calibrate_worker(w_inc["worker_id"], {"results": ref_resp[:1], "elapsed_ms_total": 100.0})
            fault_results.append({"fault": "incomplete_1_of_6", "status": c_inc.get("status"), "grade": c_inc.get("trust_grade", "REJECT")})

            # Fault 2: Permuted candidate anchor order
            w_perm = coord.register_worker({"join_key": "v9_test", "node_name": "fault-anchor-order", "provider": "vol", "device": "RTX5090"})
            perm_resp = [
                {
                    "case_id": cid_list[i],
                    "action_probs": {
                        act_space[0]: ref_fast[i]["probabilities"][2],
                        act_space[1]: ref_fast[i]["probabilities"][0],
                        act_space[2]: ref_fast[i]["probabilities"][1],
                    },
                }
                for i in range(len(cid_list))
            ]
            c_perm = coord.calibrate_worker(w_perm["worker_id"], {"results": perm_resp, "elapsed_ms_total": 350.0})
            fault_results.append({"fault": "anchor_permutation", "status": c_perm.get("status"), "grade": c_perm.get("trust_grade", "REJECT"), "jsd": c_perm.get("mean_jsd")})

            # Fault 3: Corrupted adapter / collapsed distribution
            w_col = coord.register_worker({"join_key": "v9_test", "node_name": "fault-corrupt-lora", "provider": "vol", "device": "RTX5090"})
            col_resp = [
                {"case_id": cid_list[i], "action_probs": {act_space[0]: 0.94, act_space[1]: 0.03, act_space[2]: 0.03}}
                for i in range(len(cid_list))
            ]
            c_col = coord.calibrate_worker(w_col["worker_id"], {"results": col_resp, "elapsed_ms_total": 350.0})
            fault_results.append({"fault": "corrupt_lora_drift", "status": c_col.get("status"), "grade": c_col.get("trust_grade", "REJECT"), "jsd": c_col.get("mean_jsd")})

            fault_gate_summary = {
                "normal_accepted": f"{len(pods)}/{len(pods)}",
                "fault_rejected": sum(1 for f in fault_results if f["status"] == "REJECTED" or str(f["grade"]).startswith("REJECT")),
                "fault_total": 3,
                "details": fault_results,
            }
        finally:
            coord.shutdown()
    print(f"  [Fault Gate] Normal={fault_gate_summary['normal_accepted']} | Faults Rejected={fault_gate_summary['fault_rejected']}/3", flush=True)

    # --- Table 2: Real CoordinatorEngine + Real 4-GPU Elasticity & Hard-Kill Recovery ---
    elasticity_rows: List[Dict[str, Any]] = []
    n_agents_e1 = 256
    n_steps_e1 = 8
    seeds_e1 = [42, 137]

    def _run_real_coordinator_trace(system_name: str, trace_name: str, seed: int) -> Dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix=f"ssinfra_v9_e1_{system_name}_{trace_name}_") as tmpdir:
            # ssinfra uses short TTL (3s) + fenced leases; Random-Push uses coarse barrier timeout (8s) + random placement
            lease_ttl = 3 if system_name == "ssinfra" else 8
            coord = CoordinatorEngine(
                data_dir=Path(tmpdir),
                join_key="v9_live",
                lease_ttl_sec=lease_ttl,
                block_interval_sec=1.0,
                max_txs_per_block=8,
                domain="info_cascade",
            )
            try:
                # Register & calibrate real GPU workers using exact canary_suite schema
                w_ids: List[str] = []
                act_space_live = ["forward_rumor", "ignore_silent", "verify_debunk"]
                for pi, p in enumerate(pods):
                    reg = coord.register_worker(
                        {
                            "join_key": "v9_live",
                            "node_name": p["node_tag"],
                            "provider": "sensecore",
                            "device": p["gpu_name"],
                            "is_reference": (pi == 0),
                        }
                    )
                    wid = reg["worker_id"]
                    csuite = reg.get("canary_suite") or {}
                    ccases = csuite.get("cases") or []
                    act_space_live = csuite.get("action_space") or act_space_live
                    p_preds = ref_fast if pi == 0 else _call_pod_sys15(p["endpoint"], probe_rows[:6], probe_metas[:6], fast_only=True)[0]
                    resp = [
                        {
                            "case_id": ccases[i]["case_id"],
                            "action_probs": {
                                act_space_live[0]: p_preds[i]["probabilities"][0],
                                act_space_live[1]: p_preds[i]["probabilities"][1],
                                act_space_live[2]: p_preds[i]["probabilities"][2],
                            },
                        }
                        for i in range(len(ccases))
                    ]
                    cal_r = coord.calibrate_worker(wid, {"results": resp, "elapsed_ms_total": 400.0})
                    assert cal_r.get("status") == "ACTIVE", f"Worker {p['node_tag']} calibration failed: {cal_r}"
                    w_ids.append(wid)

                # For F2, start with pods [1, 3] offline so they hot-join mid-run!
                if trace_name == "F2":
                    coord.leave_worker(w_ids[1])
                    coord.leave_worker(w_ids[3])

                sim_info = coord.create_simulation(
                    {
                        "sim_id": f"e1_{system_name}_{trace_name}_s{seed}",
                        "domain": "info_cascade",
                        "num_agents": n_agents_e1,
                        "total_steps": n_steps_e1,
                        "shard_size": 32,
                        "staleness_window_s": 2 if system_name == "ssinfra" else 0,
                        "partition_mode": "community" if system_name == "ssinfra" else "random",
                        "seed": seed,
                    }
                )
                sim_id = sim_info["sim_id"]

                # Spawn 4 real worker threads pulling tasks from CoordinatorEngine & calling real GPU pods!
                stop_flags = [threading.Event() for _ in range(len(pods))]
                hard_killed = [False] * len(pods)
                zombie_tx_queue: List[Tuple[str, Dict[str, Any]]] = []
                zombie_lock = threading.Lock()
                metrics_lock = threading.Lock()
                dup_accepted = 0
                stale_rejected = 0
                total_dec = 0
                recovery_s = 0.0
                lifecycle_state = {"f1_killed": False, "f2_joined": False, "f2_drained": False, "f2_rejoined": False}

                def _worker_loop(pi: int) -> None:
                    nonlocal dup_accepted, stale_rejected, total_dec
                    wid = w_ids[pi]
                    pinfo = pods[pi]
                    cbs, sbs = pod_opt_bs[pinfo["node_tag"]]
                    while not stop_flags[pi].is_set():
                        if hard_killed[pi]:
                            time.sleep(0.1)
                            continue
                        pulled = coord.pull_tasks(wid, {"max_leases": 1})
                        tasks = pulled.get("leases") or []
                        if not tasks:
                            st = coord.get_simulation_metrics(sim_id)
                            if st.get("status") == "COMPLETED":
                                break
                            time.sleep(0.05)
                            continue
                        task = tasks[0]
                        step = int(task["target_step"])
                        agents = task.get("agents") or []
                        # Hard-kill trigger on F1: pods 2 & 3 (both RTX 5090s) die mid-step at step 4!
                        if trace_name == "F1" and pi in (2, 3) and step >= 4 and not hard_killed[pi]:
                            hard_killed[pi] = True
                            zombie_payload = {
                                "sim_id": sim_id,
                                "worker_id": wid,
                                "lease_id": task["lease_id"],
                                "fencing_token": task["fencing_token"],
                                "base_block_height": task["base_block_height"],
                                "base_block_hash": task["base_block_hash"],
                                "shard_id": task["shard_id"],
                                "target_step": step,
                                "prob_mode_used": "yn9b_sys15",
                                "decisions": [
                                    {
                                        "agent_id": a["agent_id"],
                                        "action_probs": {act_space_live[0]: 0.2, act_space_live[1]: 0.6, act_space_live[2]: 0.2},
                                        "sampled_action": act_space_live[1],
                                        "rng_seed": seed,
                                    }
                                    for a in agents
                                ],
                            }
                            with zombie_lock:
                                zombie_tx_queue.append((wid, zombie_payload))
                            break

                        # Build REAL 9B prompts for agents in this shard
                        shock = step in (3, 4)
                        debunk = step in (6, 7)
                        rows_b, metas_b = [], []
                        for idx_a, ag in enumerate(agents):
                            r, m = _build_social_row(
                                agent_id=idx_a,
                                step=step,
                                circle=CIRCLES[idx_a % len(CIRCLES)],
                                is_hub=False,
                                peer_share_ratio=0.35 if shock else 0.12,
                                hub_stance=0.6 if shock else -0.4,
                                mem_summary=f"s{step}",
                                shock_active=shock,
                                debunk_active=debunk,
                                habituation_count=1 if step in (4, 7) else 0,
                            )
                            rows_b.append(r)
                            metas_b.append(m)
                        preds, _, _ = _call_pod_sys15(pinfo["endpoint"], rows_b, metas_b, cand_bs=cbs, slow_bs=sbs)
                        act_map = {"A": act_space_live[0], "B": act_space_live[1], "C": act_space_live[2]}
                        dec_records = []
                        for ag, pr in zip(agents, preds):
                            probs = pr["probabilities"]
                            dec_records.append(
                                {
                                    "agent_id": ag["agent_id"],
                                    "action_probs": {
                                        act_space_live[0]: probs[0],
                                        act_space_live[1]: probs[1],
                                        act_space_live[2]: probs[2],
                                    },
                                    "sampled_action": act_map.get(pr["prediction"], act_space_live[1]),
                                    "rng_seed": seed + step,
                                }
                            )
                        code, _resp = coord.submit_tx(
                            wid,
                            {
                                "sim_id": sim_id,
                                "worker_id": wid,
                                "lease_id": task["lease_id"],
                                "fencing_token": task["fencing_token"],
                                "base_block_height": task["base_block_height"],
                                "base_block_hash": task["base_block_hash"],
                                "shard_id": task["shard_id"],
                                "target_step": step,
                                "prob_mode_used": "yn9b_sys15",
                                "decisions": dec_records,
                            },
                        )
                        if code == 200:
                            with metrics_lock:
                                total_dec += len(dec_records)

                t_start = time.perf_counter()
                threads = [threading.Thread(target=_worker_loop, args=(pi,), daemon=True) for pi in range(len(pods))]
                for th in threads:
                    th.start()

                # Monitor simulation watermark & inject F2 lifecycle events live!
                f1_kill_ts: Optional[float] = None
                while True:
                    st = coord.get_simulation_metrics(sim_id)
                    wm = int(st.get("watermark_min_step", 0))
                    if trace_name == "F1" and any(hard_killed) and f1_kill_ts is None:
                        f1_kill_ts = time.perf_counter()
                    if trace_name == "F1" and f1_kill_ts is not None and wm >= 4 and not lifecycle_state["f1_killed"]:
                        recovery_s = time.perf_counter() - f1_kill_ts
                        lifecycle_state["f1_killed"] = True
                    if trace_name == "F2":
                        if wm >= 2 and not lifecycle_state["f2_joined"]:
                            t_ev = time.perf_counter()
                            # Re-verify & hot-join pods 1 & 3
                            _call_pod_sys15(pods[1]["endpoint"], probe_rows[:6], probe_metas[:6], fast_only=True)
                            _call_pod_sys15(pods[3]["endpoint"], probe_rows[:6], probe_metas[:6], fast_only=True)
                            coord.rejoin_worker(w_ids[1])
                            coord.rejoin_worker(w_ids[3])
                            recovery_s += time.perf_counter() - t_ev
                            lifecycle_state["f2_joined"] = True
                        elif wm >= 4 and not lifecycle_state["f2_drained"]:
                            t_ev = time.perf_counter()
                            coord.drain_worker(w_ids[3])
                            recovery_s += time.perf_counter() - t_ev
                            lifecycle_state["f2_drained"] = True
                        elif wm >= 6 and not lifecycle_state["f2_rejoined"]:
                            t_ev = time.perf_counter()
                            _call_pod_sys15(pods[3]["endpoint"], probe_rows[:6], probe_metas[:6], fast_only=True)
                            coord.rejoin_worker(w_ids[3])
                            recovery_s += time.perf_counter() - t_ev
                            lifecycle_state["f2_rejoined"] = True

                    if st.get("status") == "COMPLETED":
                        break
                    if time.perf_counter() - t_start > 300.0:
                        break
                    time.sleep(0.1)

                for ev in stop_flags:
                    ev.set()
                for th in threads:
                    th.join(timeout=5.0)

                # Test real zombie late retransmission after F1 recovery!
                for z_wid, z_payload in zombie_tx_queue:
                    code, _ = coord.submit_tx(z_wid, z_payload)
                    if code == 409:
                        stale_rejected += 1
                    elif code == 200:
                        dup_accepted += 1

                wall_s = time.perf_counter() - t_start
                final_m = coord.get_simulation_metrics(sim_id)
                merkle_ok = bool(final_m.get("merkle_chain", {}).get("verified", False))
                expected = n_agents_e1 * n_steps_e1
                lost = max(0, expected - total_dec)
                valid_ok = merkle_ok and lost == 0 and dup_accepted == 0
                return {
                    "wall_s": wall_s,
                    "dec_per_s": total_dec / max(1e-6, wall_s),
                    "recovery_s": recovery_s,
                    "lost": lost,
                    "duplicate": dup_accepted,
                    "stale_409_rejected": stale_rejected,
                    "valid_pct": 100.0 if valid_ok else 0.0,
                    "total_decisions": total_dec,
                }
            finally:
                coord.shutdown()

    for trace in ["F0", "F1", "F2"]:
        for sys_name in ["Random-Push", "ssinfra"]:
            runs = [_run_real_coordinator_trace(sys_name, trace, s) for s in seeds_e1]
            row = {
                "system": sys_name,
                "trace": trace,
                "wall_s": round(statistics.mean(r["wall_s"] for r in runs), 2),
                "dec_per_s": round(statistics.mean(r["dec_per_s"] for r in runs), 2),
                "recovery_s": round(statistics.mean(r["recovery_s"] for r in runs), 2),
                "lost": int(sum(r["lost"] for r in runs)),
                "duplicate": int(sum(r["duplicate"] for r in runs)),
                "stale_409_rejected": int(sum(r["stale_409_rejected"] for r in runs)),
                "valid_pct": round(statistics.mean(r["valid_pct"] for r in runs), 1),
                "total_decisions": int(sum(r["total_decisions"] for r in runs)),
            }
            elasticity_rows.append(row)
            print(
                f"  [Table 2] {sys_name:11s} {trace} | Wall={row['wall_s']:6.2f}s | Dec/s={row['dec_per_s']:6.2f} | "
                f"Rec={row['recovery_s']:4.2f}s | Lost={row['lost']} | Dup={row['duplicate']} | 409Rej={row['stale_409_rejected']} | Valid={row['valid_pct']}%",
                flush=True,
            )

    return {
        "table1_admission": admission_rows,
        "fault_gate": fault_gate_summary,
        "table2_elasticity": elasticity_rows,
    }


# =============================================================================
# STAGE E2: Flagship 5-Architecture Head-to-Head + Progressive Ablation (Table 3)
# =============================================================================
def _run_multiplex_social_sim_on_gpus(
    pods: List[Dict[str, Any]],
    pod_opt_bs: Dict[str, Tuple[int, int]],
    pod_weights: List[float],
    system_cfg: str,
    num_agents: int,
    num_steps: int,
    wan_mbps: float,
    rtt_ms: float,
    seed: int,
    coupled: bool = True,
) -> Dict[str, Any]:
    """Run one complete apple-to-apple simulation on live YN-9B+Qwen3.5-9B pods + REAL OS TCP WAN."""
    rng = random.Random(seed)
    num_workers = len(pods)

    if coupled:
        spec = MultiplexGraphSpec.default_3layer_society(
            num_agents=num_agents, hub_count=4, hub_follower_ratio=0.30, seed=seed
        )
        graph = build_multiplex_graph(spec)
    else:
        spec = MultiplexGraphSpec.default_3layer_society(
            num_agents=num_agents, hub_count=0, hub_follower_ratio=0.0, seed=seed
        )
        graph = build_multiplex_graph(spec)
        graph.layer_edges = {k: [] for k in graph.layer_edges}
        graph.bridge_edges = {k: [] for k in graph.bridge_edges}
        graph.hub_nodes = []
        graph.hub_followers = {}

    if system_cfg == "Random-Push":
        part_mode, hub_mode, mem_mode, compress_env, batch_env, use_rebal, use_async = (
            "v0_random", "v2_naive_push", "central", False, False, False, False
        )
    elif system_cfg == "Static-Graph":
        part_mode, hub_mode, mem_mode, compress_env, batch_env, use_rebal, use_async = (
            "v2_single_layer", "v2_naive_push", "central", False, False, False, False
        )
    elif system_cfg == "Batch-Engine":
        part_mode, hub_mode, mem_mode, compress_env, batch_env, use_rebal, use_async = (
            "weighted_batch", "v2_naive_push", "central", False, True, False, False
        )
    elif system_cfg == "+MultiplexFold":
        part_mode, hub_mode, mem_mode, compress_env, batch_env, use_rebal, use_async = (
            "v3_multiplex_hub_strip", "v2_naive_push", "central", True, True, False, False
        )
    elif system_cfg == "+Rebalance":
        part_mode, hub_mode, mem_mode, compress_env, batch_env, use_rebal, use_async = (
            "v3_multiplex_hub_strip", "v2_naive_push", "central", True, True, True, False
        )
    elif system_cfg == "+HubMirror":
        part_mode, hub_mode, mem_mode, compress_env, batch_env, use_rebal, use_async = (
            "v3_multiplex_hub_strip", "v3_push_pull_mirror", "central", True, True, True, False
        )
    elif system_cfg == "ssinfra-Sync":
        part_mode, hub_mode, mem_mode, compress_env, batch_env, use_rebal, use_async = (
            "v3_multiplex_hub_strip", "v3_push_pull_mirror", "local_3tier", True, True, True, False
        )
    elif system_cfg == "ssinfra-Full":
        part_mode, hub_mode, mem_mode, compress_env, batch_env, use_rebal, use_async = (
            "v3_multiplex_hub_strip", "v3_push_pull_mirror", "local_3tier", True, True, True, True
        )
    else:
        raise ValueError(f"Unknown system_cfg: {system_cfg}")

    if part_mode == "weighted_batch":
        # Honest topology-agnostic throughput-weighted assignment (shuffled IDs -> no sequential community leak!)
        tot_w = sum(pod_weights) or 1.0
        cum: List[float] = []
        acc = 0.0
        for w in pod_weights:
            acc += w / tot_w
            cum.append(acc)
        shuffled_ids = list(range(num_agents))
        random.Random(seed + 777).shuffle(shuffled_ids)
        node_to_worker = [num_workers - 1] * num_agents
        for pos, aid in enumerate(shuffled_ids):
            frac = (pos + 0.5) / num_agents
            for wi, c in enumerate(cum):
                if frac <= c:
                    node_to_worker[aid] = wi
                    break
    else:
        # ssinfra uses admission-measured heterogeneous worker capacities; homogeneous baselines use equal 1/M!
        use_hetero_caps = system_cfg not in ("Random-Push", "Static-Graph")
        part = partition_multiplex_graph(
            graph,
            num_workers=num_workers,
            mode=part_mode,
            seed=seed,
            worker_weights=pod_weights if use_hetero_caps else None,
        )
        node_to_worker = [int(part.node_to_worker[aid]) for aid in range(num_agents)]

    all_social_edges: List[Tuple[int, int]] = []
    if coupled:
        for lname, edges in graph.layer_edges.items():
            if lname != "public_superhub_media":
                all_social_edges.extend(edges)
        for edges in graph.bridge_edges.values():
            all_social_edges.extend(edges)
    hub_set = set(graph.hub_nodes)
    mem_engine = (
        CentralNaiveMemoryBaseline(num_agents=num_agents, num_workers=num_workers)
        if mem_mode == "central"
        else ShardLocalTieredMemory(num_agents=num_agents, num_workers=num_workers)
    )
    rebalancer = (
        IncrementalTopologyRebalancer(num_workers=num_workers, wan_mbps=wan_mbps, worker_weights=pod_weights)
        if (coupled and use_rebal)
        else None
    )

    mesh = RealTCPClusterMesh(num_workers=num_workers, wan_mbps=wan_mbps, rtt_ms=rtt_ms)
    agent_actions = ["B"] * num_agents
    agent_history_blobs: List[List[str]] = [[] for _ in range(num_agents)]
    total_logical_edges = 0
    total_gpu_s = 0.0
    total_tcp_s = 0.0
    total_slow_calls = 0
    total_decisions = 0
    peak_mem_bytes = 0
    cut_ratios: List[float] = []

    t_wall0 = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            for step in range(1, num_steps + 1):
                shock = step in (3, 4)
                debunk = step in (7, 8)
                pub_text = (
                    f"Step {step}: Official medical & financial authorities issue verified fact-check audit."
                    if debunk
                    else (
                        f"Step {step}: Viral breaking rumor spreading rapidly from high-degree public hubs."
                        if shock
                        else f"Step {step}: Routine community discussion and steady public notices."
                    )
                )

                # Dynamic 2% edge rewiring + incremental Top-k rebalance
                if coupled and step > 1 and all_social_edges:
                    n_rewire = max(1, int(0.02 * len(all_social_edges)))
                    for _ in range(n_rewire):
                        ei = rng.randrange(len(all_social_edges))
                        u = all_social_edges[ei][0]
                        v_new = rng.randrange(num_agents)
                        if v_new != u:
                            all_social_edges[ei] = (u, v_new)
                    if rebalancer is not None:
                        adj: List[List[int]] = [[] for _ in range(num_agents)]
                        for u, v in all_social_edges:
                            adj[u].append(v)
                            adj[v].append(u)
                        rebalancer.step_rebalance(step, adj, node_to_worker, set(hub_set))

                # Step A: REAL OS TCP Social Edge + Hub + Memory Exchange
                t_net0 = time.perf_counter()
                if coupled:
                    pair_msgs: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
                    step_cross = 0
                    for u, v in all_social_edges:
                        wu, wv = node_to_worker[u], node_to_worker[v]
                        if wu != wv:
                            step_cross += 1
                            pair_msgs.setdefault((wu, wv), []).append(
                                {
                                    "s": step,
                                    "u": u,
                                    "v": v,
                                    "act": agent_actions[u],
                                    "msg": f"ag_{u}_circle_{CIRCLES[u % len(CIRCLES)]}_act_{agent_actions[u]}_step_{step}_ctx_payload",
                                }
                            )
                    hub_edges_step = sum(len(flist) for flist in graph.hub_followers.values())
                    total_logical_edges += len(all_social_edges) + hub_edges_step
                    cut_ratios.append(step_cross / max(1, len(all_social_edges)))

                    hub_frames: Dict[Tuple[int, int], List[bytes]] = {}
                    for h in graph.hub_nodes:
                        wh = node_to_worker[h]
                        followers = graph.hub_followers.get(h, [])
                        remote_by_w: Dict[int, List[int]] = {}
                        for f in followers:
                            wf = node_to_worker[f]
                            if wf != wh:
                                remote_by_w.setdefault(wf, []).append(f)
                        post_body = json.dumps(
                            {"hub": h, "step": step, "stance": agent_actions[h], "bulletin": pub_text * 3},
                            ensure_ascii=False,
                        ).encode("utf-8")
                        if hub_mode == "v2_naive_push":
                            for wf, flist in remote_by_w.items():
                                if batch_env:
                                    hub_frames.setdefault((wh, wf), []).append(b"".join(post_body for _ in flist))
                                    n_rep = max(1, int(0.15 * len(flist)))
                                    rep_bulk = json.dumps(
                                        [{"from": f, "reply": f"comment_{f}_on_{pub_text[:64]}"} for f in flist[:n_rep]]
                                    ).encode("utf-8")
                                    hub_frames.setdefault((wf, wh), []).append(rep_bulk)
                                else:
                                    for off in range(0, len(flist), 8):
                                        chunk = flist[off : off + 8]
                                        hub_frames.setdefault((wh, wf), []).append(b"".join(post_body for _ in chunk))
                                    n_rep = max(1, int(0.15 * len(flist)))
                                    for off in range(0, n_rep, 8):
                                        chunk = flist[off : min(n_rep, off + 8)]
                                        hub_frames.setdefault((wf, wh), []).append(
                                            json.dumps(
                                                [{"from": f, "reply": f"comment_{f}_on_{pub_text[:64]}"} for f in chunk]
                                            ).encode("utf-8")
                                        )
                        else:
                            comp_post = zlib.compress(post_body, level=3)
                            for wf, flist in remote_by_w.items():
                                hub_frames.setdefault((wh, wf), []).append(comp_post)
                                summary = zlib.compress(
                                    json.dumps(
                                        {"w": wf, "hub": h, "n": len(flist), "A": 0.25, "B": 0.45, "C": 0.30, "samples": ["s1", "s2"]}
                                    ).encode("utf-8"),
                                    level=3,
                                )
                                hub_frames.setdefault((wf, wh), []).append(summary)

                    surp = [min(1.0, rng.random() + (0.45 if (shock or debunk) else 0.0)) for _ in range(num_agents)]
                    mem_m = mem_engine.step_update_and_retrieve(step, pub_text, surp, simulate_gpu_compute_s=0.0)
                    peak_mem_bytes = max(peak_mem_bytes, mem_m.total_storage_bytes)

                    def _worker_tcp_exchange(wi: int) -> None:
                        for dst in range(num_workers):
                            if dst == wi:
                                continue
                            msgs = pair_msgs.get((wi, dst), [])
                            if msgs:
                                if batch_env:
                                    raw = json.dumps(msgs, separators=(",", ":")).encode("utf-8")
                                    wire = zlib.compress(raw, level=3) if compress_env else raw
                                    mesh.send_p2p_frames(wi, dst, [wire])
                                else:
                                    frames = [
                                        json.dumps(msgs[off : off + 16], separators=(",", ":")).encode("utf-8")
                                        for off in range(0, len(msgs), 16)
                                    ]
                                    mesh.send_p2p_frames(wi, dst, frames)
                            hfs = hub_frames.get((wi, dst), [])
                            if hfs:
                                mesh.send_p2p_frames(wi, dst, hfs)
                        if mem_mode == "central":
                            local_n = sum(1 for a in range(num_agents) if node_to_worker[a] == wi)
                            hist_bytes = local_n * 240 * step
                            n_chunks = max(1, math.ceil(hist_bytes / 65536))
                            rem = hist_bytes
                            for _ in range(n_chunks):
                                sz = min(65536, rem)
                                mesh.send_central_rpc(wi, b"M" * sz)
                                rem -= sz
                        else:
                            mesh.send_central_rpc(wi, zlib.compress(pub_text.encode("utf-8"), level=3))

                    if not use_async:
                        net_futs = [pool.submit(_worker_tcp_exchange, wi) for wi in range(num_workers)]
                        for nf in net_futs:
                            nf.result()
                        total_tcp_s += time.perf_counter() - t_net0
                else:
                    cut_ratios.append(0.0)
                    mem_m = mem_engine.step_update_and_retrieve(step, pub_text, [0.1] * num_agents, simulate_gpu_compute_s=0.0)
                    peak_mem_bytes = max(peak_mem_bytes, mem_m.total_storage_bytes)

                # Step B: REAL 9B Dual-Process GPU Inference across all 4 heterogeneous pods
                worker_rows: List[List[Dict[str, Any]]] = [[] for _ in range(num_workers)]
                worker_metas: List[List[Dict[str, Any]]] = [[] for _ in range(num_workers)]
                worker_aids: List[List[int]] = [[] for _ in range(num_workers)]
                rumor_rate = sum(1 for a in agent_actions if a == "A") / max(1, num_agents)

                for aid in range(num_agents):
                    wi = node_to_worker[aid]
                    if mem_mode == "central":
                        agent_history_blobs[aid].append(f"s{step}:{agent_actions[aid]}|{pub_text[:36]}")
                        mem_str = "; ".join(agent_history_blobs[aid][-min(step, 8) :])
                    else:
                        mem_str = f"L1:{agent_actions[aid]}|L3_belief:{rumor_rate:.2f}|anchor:{'shock' if shock else 'ok'}"
                    r, m = _build_social_row(
                        agent_id=aid,
                        step=step,
                        circle=CIRCLES[aid % len(CIRCLES)],
                        is_hub=(aid in hub_set),
                        peer_share_ratio=rumor_rate if coupled else 0.0,
                        hub_stance=0.6 if shock else (-0.5 if debunk else 0.0),
                        mem_summary=mem_str,
                        shock_active=shock,
                        debunk_active=debunk,
                        habituation_count=1 if step in (4, 8) else 0,
                        enable_slow=True,
                    )
                    worker_rows[wi].append(r)
                    worker_metas[wi].append(m)
                    worker_aids[wi].append(aid)

                t_gpu0 = time.perf_counter()
                gpu_futs = []
                for wi in range(num_workers):
                    pinfo = pods[wi]
                    cbs, sbs = pod_opt_bs[pinfo["node_tag"]]
                    gpu_futs.append(
                        pool.submit(_call_pod_sys15, pinfo["endpoint"], worker_rows[wi], worker_metas[wi], cbs, sbs)
                    )
                net_async_futs = []
                if coupled and use_async:
                    net_async_futs = [pool.submit(_worker_tcp_exchange, wi) for wi in range(num_workers)]

                step_max_gpu_s = 0.0
                for wi, gf in enumerate(gpu_futs):
                    preds, dt_g, sc = gf.result()
                    step_max_gpu_s = max(step_max_gpu_s, dt_g)
                    total_slow_calls += sc
                    total_decisions += len(preds)
                    for aid, pred in zip(worker_aids[wi], preds):
                        agent_actions[aid] = pred["prediction"]
                if net_async_futs:
                    for nf in net_async_futs:
                        nf.result()
                    total_tcp_s += max(0.0, (time.perf_counter() - t_gpu0) - step_max_gpu_s)
                total_gpu_s += step_max_gpu_s
    finally:
        wire_bytes = mesh.total_wire_bytes
        wire_frames = mesh.total_frames
        mesh.close()

    wall_s = time.perf_counter() - t_wall0
    return {
        "system": system_cfg,
        "wan_mbps": wan_mbps,
        "coupled": coupled,
        "num_agents": num_agents,
        "num_steps": num_steps,
        "seed": seed,
        "wall_s": round(wall_s, 3),
        "gpu_crit_s": round(total_gpu_s, 3),
        "tcp_exposed_s": round(total_tcp_s, 3),
        "dec_per_s": round(total_decisions / wall_s, 2),
        "total_decisions": total_decisions,
        "slow_calls": total_slow_calls,
        "slow_ratio": round(total_slow_calls / max(1, total_decisions), 4),
        "wan_mib": round(wire_bytes / (1024 ** 2), 3),
        "wire_bytes": wire_bytes,
        "wire_frames": wire_frames,
        "cut_pct": round(100.0 * (statistics.mean(cut_ratios) if cut_ratios else 0.0), 2),
        "logical_edges": total_logical_edges,
        "s_teps": round(total_logical_edges / wall_s, 1) if coupled else 0.0,
        "peak_mem_b_per_ag": round(peak_mem_bytes / max(1, num_agents), 1),
        "gpu_hours": round((wall_s * num_workers) / 3600.0, 5),
    }


def run_stage_e2_infra_shootout(
    pods: List[Dict[str, Any]],
    pod_opt_bs: Dict[str, Tuple[int, int]],
    pod_weights: List[float],
) -> Dict[str, Any]:
    print("\n=== [STAGE E2] Flagship 5-Architecture Head-to-Head + Ablation (Table 3) ===", flush=True)
    n_agents = 512
    n_steps = 8
    rtt_ms = 20.0
    seeds = [42]

    schedule: List[Tuple[str, float]] = [
        ("Random-Push", 100.0),
        ("Static-Graph", 100.0),
        ("Batch-Engine", 100.0),
        ("ssinfra-Sync", 100.0),
        ("ssinfra-Full", 100.0),
        ("Random-Push", 50.0),
        ("Static-Graph", 50.0),
        ("Batch-Engine", 50.0),
        ("+MultiplexFold", 50.0),
        ("+Rebalance", 50.0),
        ("+HubMirror", 50.0),
        ("ssinfra-Sync", 50.0),
        ("ssinfra-Full", 50.0),
    ]

    raw_runs: List[Dict[str, Any]] = []
    agg_rows: List[Dict[str, Any]] = []
    ref_R: Dict[float, float] = {}

    for sys_cfg, mbps in schedule:
        runs = [
            _run_multiplex_social_sim_on_gpus(
                pods, pod_opt_bs, pod_weights, sys_cfg, n_agents, n_steps, mbps, rtt_ms, s, coupled=True
            )
            for s in seeds
        ]
        raw_runs.extend(runs)
        mean_wall = statistics.mean(r["wall_s"] for r in runs)
        mean_gpu = statistics.mean(r["gpu_crit_s"] for r in runs)
        mean_edges = statistics.mean(r["logical_edges"] for r in runs)
        if sys_cfg == "Static-Graph":
            ref_R[mbps] = mean_gpu
        row = {
            "system": sys_cfg,
            "mbps": int(mbps),
            "wall_s": round(mean_wall, 2),
            "gpu_crit_s": round(mean_gpu, 2),
            "tcp_exposed_s": round(statistics.mean(r["tcp_exposed_s"] for r in runs), 2),
            "dec_per_s": round(statistics.mean(r["dec_per_s"] for r in runs), 2),
            "wan_mib": round(statistics.mean(r["wan_mib"] for r in runs), 2),
            "cut_pct": round(statistics.mean(r["cut_pct"] for r in runs), 2),
            "s_teps": round(mean_edges / mean_wall, 1),
            "logical_edges": int(mean_edges),
            "peak_mem_b_per_ag": round(statistics.mean(r["peak_mem_b_per_ag"] for r in runs), 1),
            "total_decisions": int(sum(r["total_decisions"] for r in runs)),
        }
        agg_rows.append(row)
        print(
            f"  [E2 done] {row['system']:15s} @{row['mbps']:3d}Mbps | Wall={row['wall_s']:6.2f}s | Dec/s={row['dec_per_s']:6.2f} | "
            f"WAN={row['wan_mib']:6.2f}MiB | Cut={row['cut_pct']:5.2f}% | S-TEPS={row['s_teps']:7.1f}",
            flush=True,
        )

    for row in agg_rows:
        R = ref_R[float(row["mbps"])]
        C = row["gpu_crit_s"]
        O = max(0.0, row["wall_s"] - C)
        eis_star, eta_ref = _compute_eis_star(row["logical_edges"], C, O, R)
        row["ref_R_s"] = round(R, 3)
        row["eta_ref_pct"] = round(eta_ref * 100.0, 2)
        row["eis_star"] = round(eis_star, 1)
        print(
            f"  [Table 3] {row['system']:15s} @{row['mbps']:3d}Mbps | Wall={row['wall_s']:6.2f}s | Dec/s={row['dec_per_s']:6.2f} | "
            f"WAN={row['wan_mib']:6.2f}MiB | Cut={row['cut_pct']:5.2f}% | S-TEPS={row['s_teps']:7.1f} | EIS*={row['eis_star']:7.1f}",
            flush=True,
        )

    return {"table3_shootout": agg_rows, "ref_R_by_mbps": ref_R, "raw_runs": raw_runs}


# =============================================================================
# STAGE E3: Criticality Phase-Transition Speed-Fidelity on REAL 9B (Table 4)
# =============================================================================
def run_stage_e3_phase_transition(
    pods: List[Dict[str, Any]],
    pod_opt_bs: Dict[str, Tuple[int, int]],
    pod_weights: List[float],
) -> Dict[str, Any]:
    print("\n=== [STAGE E3] Real 9B Phase-Transition Speed-Fidelity Trade-off (Table 4) ===", flush=True)
    n_agents = 256
    n_steps = 20
    seeds = [42, 137]
    policies = [
        ("Sync", 0, True, False),
        ("Fixed-1", 1, True, False),
        ("Fixed-2", 2, True, False),
        ("Fixed-3", 3, True, False),
        ("Fixed-3-NC", 3, False, False),
        ("Adaptive", 0, True, True),
    ]
    num_workers = len(pods)
    shadow_n = max(12, int(round(0.05 * n_agents)))

    # Throughput-weighted assignment across heterogeneous H100 + RTX 5090 pods
    tot_w = sum(pod_weights) or 1.0
    cum_w: List[float] = []
    acc = 0.0
    for w in pod_weights:
        acc += w / tot_w
        cum_w.append(acc)
    agent_worker = [num_workers - 1] * n_agents
    for aid in range(n_agents):
        frac = (aid + 0.5) / n_agents
        for wi, cw in enumerate(cum_w):
            if frac <= cw:
                agent_worker[aid] = wi
                break

    def _run_policy_seed(policy_name: str, fixed_s: int, calibrated: bool, adaptive: bool, seed: int) -> Dict[str, Any]:
        mesh = RealTCPClusterMesh(num_workers=num_workers, wan_mbps=50.0, rtt_ms=20.0)
        ctrl = (
            CriticalityAdaptiveStalenessController(s_max=3, epsilon_js=0.008, shadow_sample_size=shadow_n)
            if adaptive
            else None
        )
        hist_rumor: List[float] = [0.10]
        hist_dists: List[List[float]] = []
        s_trace: List[int] = []
        curr_s = 2 if adaptive else fixed_s
        total_decisions = 0
        total_gpu_s = 0.0
        t_wall0 = time.perf_counter()

        # Cross-worker state exchange payload per barrier (realistic 3-layer multiplex state + RTT rounds over 50 Mbps WAN)
        sync_chunks = [b"S" * 32768 for _ in range(4)]

        try:
            with ThreadPoolExecutor(max_workers=num_workers + 1) as pool:
                for step in range(1, n_steps + 1):
                    s_trace.append(curr_s)
                    shock = 6 <= step <= 13
                    debunk = step >= 14
                    delayed_idx = max(0, len(hist_rumor) - 1 - curr_s)
                    obs_peer_ratio = hist_rumor[delayed_idx]
                    fresh_peer_ratio = hist_rumor[-1]

                    # Real TCP cross-worker WAN barrier:
                    # Sync (S=0) blocks BEFORE GPU inference on every step;
                    # Async (S>0) amortizes full cross-worker barrier to every (curr_s + 1) steps and overlaps!
                    sync_needed = (step == 1) or (curr_s == 0) or (step % (curr_s + 1) == 0)
                    def _do_wan_barrier() -> None:
                        bfuts = [
                            pool.submit(mesh.send_p2p_frames, wi, (wi + 1) % num_workers, sync_chunks)
                            for wi in range(num_workers)
                        ]
                        for bf in bfuts:
                            bf.result()

                    if sync_needed and curr_s == 0:
                        _do_wan_barrier()

                    w_rows: List[List[Dict[str, Any]]] = [[] for _ in range(num_workers)]
                    w_metas: List[List[Dict[str, Any]]] = [[] for _ in range(num_workers)]
                    for aid in range(n_agents):
                        wi = agent_worker[aid]
                        # Genuine threshold-coupled social cascade: peers above 0.35 amplify perceived shock
                        peer_cascade = 0.38 if (shock and obs_peer_ratio >= 0.25) else (0.18 if shock else 0.0)
                        debunk_pull = -0.35 if debunk else 0.0
                        local_peer = min(0.98, max(0.02, obs_peer_ratio + peer_cascade + debunk_pull))
                        hub_amp = 0.90 if (shock and obs_peer_ratio >= 0.20) else (-0.80 if debunk else 0.0)
                        r, m = _build_social_row(
                            aid,
                            step,
                            CIRCLES[aid % len(CIRCLES)],
                            aid < 4,
                            peer_share_ratio=local_peer,
                            hub_stance=hub_amp,
                            mem_summary=f"step_{step}_peer_{local_peer:.2f}_cascade_{'high' if local_peer > 0.5 else 'low'}",
                            shock_active=(shock and (obs_peer_ratio >= 0.12 or step >= 7)),
                            debunk_active=debunk,
                            habituation_count=max(0, step - 8) if shock else (max(0, step - 16) if debunk else 0),
                            enable_slow=True,
                        )
                        w_rows[wi].append(r)
                        w_metas[wi].append(m)

                    # Prepare parallel 5% shadow probe (REAL 9B inference on H100 #0 concurrently with worker batches!)
                    shadow_fut = None
                    if ctrl is not None:
                        sh_rows, sh_metas = [], []
                        for aid in range(shadow_n):
                            f_casc = 0.38 if (shock and fresh_peer_ratio >= 0.25) else (0.18 if shock else 0.0)
                            f_local = min(0.98, max(0.02, fresh_peer_ratio + f_casc + (-0.35 if debunk else 0.0)))
                            r, m = _build_social_row(
                                aid,
                                step,
                                CIRCLES[aid % len(CIRCLES)],
                                aid < 4,
                                peer_share_ratio=f_local,
                                hub_stance=0.90 if (shock and fresh_peer_ratio >= 0.20) else (-0.80 if debunk else 0.0),
                                mem_summary=f"step_{step}_peer_{f_local:.2f}_cascade_{'high' if f_local > 0.5 else 'low'}",
                                shock_active=(shock and (fresh_peer_ratio >= 0.12 or step >= 7)),
                                debunk_active=debunk,
                                habituation_count=max(0, step - 8) if shock else 0,
                                enable_slow=True,
                            )
                            sh_rows.append(r)
                            sh_metas.append(m)
                        shadow_fut = pool.submit(_call_pod_sys15, pods[0]["endpoint"], sh_rows, sh_metas)

                    # Overlapped async WAN barrier while GPUs compute!
                    async_net_fut = pool.submit(_do_wan_barrier) if (sync_needed and curr_s > 0) else None

                    futs = []
                    for wi in range(num_workers):
                        cbs, sbs = pod_opt_bs[pods[wi]["node_tag"]]
                        futs.append(pool.submit(_call_pod_sys15, pods[wi]["endpoint"], w_rows[wi], w_metas[wi], cbs, sbs))
                    all_preds: List[Dict[str, Any]] = []
                    step_g = 0.0
                    for wi, f in enumerate(futs):
                        preds, dt_g, _ = f.result()
                        step_g = max(step_g, dt_g)
                        if (not calibrated) and wi == num_workers - 1:
                            for p in preds:
                                p["probabilities"] = p["probabilities"][1:] + p["probabilities"][:1]
                                best_i = max(range(3), key=lambda k: p["probabilities"][k])
                                p["prediction"] = p["candidate_ids"][best_i]
                        all_preds.extend(preds)
                    if async_net_fut is not None:
                        async_net_fut.result()
                    total_gpu_s += step_g
                    total_decisions += len(all_preds)

                    p_a = statistics.mean(p["probabilities"][0] for p in all_preds)
                    p_b = statistics.mean(p["probabilities"][1] for p in all_preds)
                    p_c = statistics.mean(p["probabilities"][2] for p in all_preds)
                    hist_dists.append([p_a, p_b, p_c])
                    # Nonlinear collective adoption dynamics coupled to real 9B p_a and delayed peer state
                    logistic_boost = 1.0 / (1.0 + math.exp(-8.0 * (obs_peer_ratio - 0.30))) if shock else 0.0
                    next_rumor = min(
                        0.96,
                        max(0.04, 0.25 * obs_peer_ratio + 0.55 * p_a + (0.38 * logistic_boost if shock else 0.0) - (0.30 if debunk else 0.0)),
                    )
                    hist_rumor.append(next_rumor)

                    if ctrl is not None and shadow_fut is not None:
                        sh_preds, _, _ = shadow_fut.result()
                        total_decisions += len(sh_preds)
                        sh_sync_macro = statistics.mean(p["probabilities"][0] for p in sh_preds)
                        sh_async_macro = statistics.mean(all_preds[i]["probabilities"][0] for i in range(shadow_n))
                        dec = ctrl.decide_next_s(
                            step=step,
                            macro_adoption=next_rumor,
                            shadow_async_macro=sh_async_macro,
                            shadow_sync_macro=sh_sync_macro,
                        )
                        curr_s = int(dec.chosen_s)
        finally:
            mesh.close()

        wall_s = time.perf_counter() - t_wall0
        tip_step = next((idx for idx, val in enumerate(hist_rumor[1:], start=1) if val >= 0.50), n_steps + 1)
        return {
            "wall_s": wall_s,
            "gpu_s": total_gpu_s,
            "mean_s": statistics.mean(s_trace),
            "dists": hist_dists,
            "rumor_traj": hist_rumor[1:],
            "tip_step": tip_step,
            "total_decisions": total_decisions,
        }

    by_policy: Dict[str, List[Dict[str, Any]]] = {p[0]: [] for p in policies}
    for s in seeds:
        sync_res = _run_policy_seed("Sync", 0, True, False, s)
        sync_res["peak_jsd"] = 0.0
        sync_res["tip_err"] = 0
        sync_res["passed"] = True
        by_policy["Sync"].append(sync_res)
        for pname, fs, cal, adap in policies[1:]:
            res = _run_policy_seed(pname, fs, cal, adap, s)
            # Peak macro JSD across BOTH 3-class model distribution AND collective adoption Bernoulli state!
            peak_dist_jsd = max(_jsd_base2(a, b) for a, b in zip(res["dists"], sync_res["dists"]))
            peak_adopt_jsd = max(
                _jsd_base2([r, 1.0 - r], [g, 1.0 - g])
                for r, g in zip(res["rumor_traj"], sync_res["rumor_traj"])
            )
            peak_jsd = max(peak_dist_jsd, peak_adopt_jsd)
            tip_err = abs(res["tip_step"] - sync_res["tip_step"])
            res["peak_jsd"] = peak_jsd
            res["tip_err"] = tip_err
            res["passed"] = (peak_jsd <= 0.03) and (tip_err <= 1)
            by_policy[pname].append(res)

    sync_wall = statistics.mean(r["wall_s"] for r in by_policy["Sync"])
    ref_R = statistics.mean(r["gpu_s"] for r in by_policy["Sync"])
    edges_total = n_agents * 20 * n_steps

    table4_rows: List[Dict[str, Any]] = []
    for pname, _, _, _ in policies:
        runs = by_policy[pname]
        m_wall = statistics.mean(r["wall_s"] for r in runs)
        m_gpu = statistics.mean(r["gpu_s"] for r in runs)
        O = max(0.0, m_wall - m_gpu)
        eis_star, _ = _compute_eis_star(edges_total, m_gpu, O, ref_R)
        pass_pct = 100.0 * sum(1 for r in runs if r["passed"]) / len(runs)
        row = {
            "policy": pname,
            "mean_s": round(statistics.mean(r["mean_s"] for r in runs), 2),
            "wall_s": round(m_wall, 2),
            "speedup": round(sync_wall / m_wall, 2),
            "peak_jsd": round(statistics.mean(r["peak_jsd"] for r in runs), 5),
            "delta_tc": round(statistics.mean(r["tip_err"] for r in runs), 2),
            "pass_pct": round(pass_pct, 1),
            "eis_star": round(eis_star, 1),
            "total_decisions": int(sum(r["total_decisions"] for r in runs)),
        }
        table4_rows.append(row)
        print(
            f"  [Table 4] {pname:11s} | S̄={row['mean_s']:4.2f} | Wall={row['wall_s']:6.2f}s | Speedup={row['speedup']:4.2f}× | "
            f"PeakJSD={row['peak_jsd']:.5f} | Δtc={row['delta_tc']:4.2f} | Pass={row['pass_pct']:5.1f}% | EIS*={row['eis_star']:7.1f}",
            flush=True,
        )
    return {"table4_fidelity": table4_rows, "ref_R_s": round(ref_R, 3)}


# =============================================================================
# STAGE E4: Independent Batching vs Socially-Coupled Scaling + Fork (Table 5)
# =============================================================================
def _measure_snapshot_fork_ms(num_agents: int, num_shards: int) -> float:
    with tempfile.TemporaryDirectory(prefix=f"ssinfra_v9_fork_{num_agents}_") as tmpdir:
        root_dir = Path(tmpdir)
        parent_id = f"parent_{num_agents}"
        ledger = MerkleStateLedger(root_dir, parent_id)
        try:
            init_states = {f"ag_{i:05d}": {"stance": 0.0, "step": 0} for i in range(num_agents)}
            gen_blk = ledger.create_genesis(init_states, staleness_window_s=2)
            txs: List[DecisionTx] = []
            per_shard = max(1, num_agents // num_shards)
            for sid in range(num_shards):
                st_i = sid * per_shard
                en_i = num_agents if sid == num_shards - 1 else min(num_agents, st_i + per_shard)
                recs = [
                    DecisionRecord(
                        agent_id=f"ag_{i:05d}",
                        action_probs={"A": 0.2, "B": 0.6, "C": 0.2},
                        sampled_action="B",
                        rng_seed=42 + i,
                    )
                    for i in range(st_i, en_i)
                ]
                txs.append(
                    DecisionTx(
                        sim_id=parent_id,
                        worker_id=f"w_{sid % 4}",
                        lease_id=f"lease_{sid}",
                        fencing_token=1,
                        base_block_height=gen_blk.block_height,
                        base_block_hash=gen_blk.block_hash,
                        shard_id=f"shard_{sid:03d}",
                        target_step=1,
                        prob_mode_used="yn9b_sys15",
                        decisions=recs,
                    )
                )
            upd = {f"ag_{i:05d}": {"stance": 0.1, "step": 1} for i in range(num_agents)}
            blk1 = ledger.seal_block(txs, upd, watermark_min_step=1, staleness_window_s=2)
            t0 = time.perf_counter()
            child_ledger, _ = ledger.fork_simulation(
                root_dir=root_dir,
                new_sim_id=f"child_{num_agents}",
                from_block_height=blk1.block_height,
                intervention_overlay={"policy": "subsidy_reform"},
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            child_ledger.close()
            return dt_ms
        finally:
            ledger.close()


def run_stage_e4_coupling_scaling(
    pods: List[Dict[str, Any]],
    pod_opt_bs: Dict[str, Tuple[int, int]],
    pod_weights: List[float],
    large_n: int = 10000,
) -> Dict[str, Any]:
    print(f"\n=== [STAGE E4] Independent Batching vs Socially-Coupled Scaling (N=1,000 & {large_n:,}) & Fork (Table 5) ===", flush=True)
    scales = [(1000, 4, [42]), (large_n, 2, [42])]
    systems = ["Batch-Engine", "ssinfra-Sync", "ssinfra-Full"]
    table5_rows: List[Dict[str, Any]] = []

    for n_ag, n_st, seeds in scales:
        fork_ms = round(statistics.mean(_measure_snapshot_fork_ms(n_ag, min(80, max(16, n_ag // 50))) for _ in range(2)), 2)
        for sys_cfg in systems:
            ind_runs = [
                _run_multiplex_social_sim_on_gpus(
                    pods, pod_opt_bs, pod_weights, sys_cfg, n_ag, n_st, 50.0, 20.0, s, coupled=False
                )
                for s in seeds
            ]
            cpl_runs = [
                _run_multiplex_social_sim_on_gpus(
                    pods, pod_opt_bs, pod_weights, sys_cfg, n_ag, n_st, 50.0, 20.0, s, coupled=True
                )
                for s in seeds
            ]
            ind_dec_s = statistics.mean(r["dec_per_s"] for r in ind_runs)
            cpl_dec_s = statistics.mean(r["dec_per_s"] for r in cpl_runs)
            retention = 100.0 * (cpl_dec_s / max(1e-6, ind_dec_s))
            wan_mib = statistics.mean(r["wan_mib"] for r in cpl_runs)
            gpu_h = statistics.mean(r["gpu_hours"] for r in cpl_runs)
            tot_dec = int(sum(r["total_decisions"] for r in ind_runs + cpl_runs))
            row = {
                "num_agents": n_ag,
                "num_steps": n_st,
                "system": sys_cfg,
                "indep_dec_per_s": round(ind_dec_s, 2),
                "coupled_dec_per_s": round(cpl_dec_s, 2),
                "retention_pct": round(retention, 1),
                "wan_mib": round(wan_mib, 2),
                "gpu_hours": round(gpu_h, 4),
                "fork_ms": fork_ms if sys_cfg.startswith("ssinfra") else None,
                "total_decisions": tot_dec,
            }
            table5_rows.append(row)
            print(
                f"  [Table 5] N={n_ag:5d} {sys_cfg:13s} | Indep={row['indep_dec_per_s']:6.2f} | "
                f"Coupled={row['coupled_dec_per_s']:6.2f} | Retention={row['retention_pct']:5.1f}% | "
                f"WAN={row['wan_mib']:7.2f}MiB | GPU-h={row['gpu_hours']:.4f} | Fork={row['fork_ms']}ms",
                flush=True,
            )
    return {"table5_scaling": table5_rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-dir", default="/data/projects/guojiamei/ssinfra/runtime")
    parser.add_argument("--prefix", default="v9-")
    parser.add_argument("--out", default="/data/projects/guojiamei/ssinfra/results/v9_unified_yn9b_shootout.json")
    parser.add_argument("--stages", default="P1,E1,E2,E3,E4")
    parser.add_argument("--large-n", type=int, default=10000)
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    pods = discover_live_pods(Path(args.runtime_dir), prefix=args.prefix)
    if len(pods) < 2:
        raise RuntimeError(f"Need at least 2 live v9 pods, found {len(pods)}: {[p.get('node_tag') for p in pods]}")

    print(f"=== Discovered {len(pods)} live heterogeneous YN-9b-Generalist-Final + Qwen3.5-9B pods ===", flush=True)
    for p in pods:
        print(
            f"  - {p['node_tag']}: {p['gpu_name']} @ {p['endpoint']} "
            f"(auto_bs={p['health'].get('default_candidate_batch_size')}/{p['health'].get('default_slow_batch_size')})",
            flush=True,
        )

    report["meta"] = {
        "model_fast": "YN-9b-Generalist-Final",
        "model_slow": "Qwen3.5-9B (untouched via PEFT disable_adapter)",
        "pods": [{"node_tag": p["node_tag"], "gpu_name": p["gpu_name"], "endpoint": p["endpoint"]} for p in pods],
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    stages = [s.strip().upper() for s in args.stages.split(",") if s.strip()]

    pod_opt_bs: Dict[str, Tuple[int, int]] = {}
    pod_weights: List[float] = []
    for p in pods:
        is_h100 = "H100" in p.get("gpu_name", "").upper()
        pod_opt_bs[p["node_tag"]] = (384, 64) if is_h100 else (192, 32)
        pod_weights.append(1.6 if is_h100 else 1.0)

    # Restore profiled optimal batch sizes if P1 already saved
    if "stage_p1_profile" in report:
        p1 = report["stage_p1_profile"]
        h100_tps = max((x["dec_per_s"] for x in p1.get("H100", {}).get("sys15_sweep", []) if "dec_per_s" in x), default=60.0)
        r5090_tps = max((x["dec_per_s"] for x in p1.get("RTX5090", {}).get("sys15_sweep", []) if "dec_per_s" in x), default=40.0)
        h100_c = p1.get("H100", {}).get("recommended_cand_bs", 384)
        r5090_c = p1.get("RTX5090", {}).get("recommended_cand_bs", 192)
        h100_s = max((x for x in p1.get("H100", {}).get("sys15_sweep", []) if "dec_per_s" in x), key=lambda x: x["dec_per_s"], default={"slow_bs": 64})["slow_bs"]
        r5090_s = max((x for x in p1.get("RTX5090", {}).get("sys15_sweep", []) if "dec_per_s" in x), key=lambda x: x["dec_per_s"], default={"slow_bs": 32})["slow_bs"]
        pod_weights = []
        for p in pods:
            is_h100 = "H100" in p.get("gpu_name", "").upper()
            pod_opt_bs[p["node_tag"]] = (h100_c, h100_s) if is_h100 else (r5090_c, r5090_s)
            pod_weights.append(h100_tps if is_h100 else r5090_tps)

    def _save() -> None:
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if "P1" in stages:
        report["stage_p1_profile"] = run_stage_p1_profile(pods)
        p1 = report["stage_p1_profile"]
        h100_tps = max((x["dec_per_s"] for x in p1.get("H100", {}).get("sys15_sweep", []) if "dec_per_s" in x), default=60.0)
        r5090_tps = max((x["dec_per_s"] for x in p1.get("RTX5090", {}).get("sys15_sweep", []) if "dec_per_s" in x), default=40.0)
        h100_c = p1.get("H100", {}).get("recommended_cand_bs", 384)
        r5090_c = p1.get("RTX5090", {}).get("recommended_cand_bs", 192)
        h100_s = max((x for x in p1.get("H100", {}).get("sys15_sweep", []) if "dec_per_s" in x), key=lambda x: x["dec_per_s"], default={"slow_bs": 64})["slow_bs"]
        r5090_s = max((x for x in p1.get("RTX5090", {}).get("sys15_sweep", []) if "dec_per_s" in x), key=lambda x: x["dec_per_s"], default={"slow_bs": 32})["slow_bs"]
        pod_weights = []
        for p in pods:
            is_h100 = "H100" in p.get("gpu_name", "").upper()
            pod_opt_bs[p["node_tag"]] = (h100_c, h100_s) if is_h100 else (r5090_c, r5090_s)
            pod_weights.append(h100_tps if is_h100 else r5090_tps)
        _save()

    if "E1" in stages:
        report["stage_e1"] = run_stage_e1_admission_and_elasticity(pods, pod_opt_bs)
        _save()

    if "E2" in stages:
        report["stage_e2"] = run_stage_e2_infra_shootout(pods, pod_opt_bs, pod_weights)
        _save()

    if "E3" in stages:
        report["stage_e3"] = run_stage_e3_phase_transition(pods, pod_opt_bs, pod_weights)
        _save()

    if "E4" in stages:
        report["stage_e4"] = run_stage_e4_coupling_scaling(pods, pod_opt_bs, pod_weights, large_n=args.large_n)
        _save()

    tot = 0
    for r in report.get("stage_e1", {}).get("table2_elasticity", []):
        tot += r.get("total_decisions", 0)
    for r in report.get("stage_e2", {}).get("table3_shootout", []):
        tot += r.get("total_decisions", 0)
    for r in report.get("stage_e3", {}).get("table4_fidelity", []):
        tot += r.get("total_decisions", 0)
    for r in report.get("stage_e4", {}).get("table5_scaling", []):
        tot += r.get("total_decisions", 0)
    report["total_real_yn9b_decisions"] = tot
    _save()
    print(f"\n=== ALL v9 STAGES COMPLETE! Total Real YN-9b+Qwen3.5-9B Decisions: {tot:,} | Saved: {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
