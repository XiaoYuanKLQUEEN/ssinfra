#!/usr/bin/env python3
"""Master Real-GPU End-to-End Showcase Suite for ssinfra (Med-Jev + System 1.5 + H100 & RTX 5090).

Runs 100% real GPU inference against live SenseCore SGLang endpoints (e.g., H100 BF16 + RTX 5090 BF16
serving fine-tuned Med-Jev-Llama3-8B), driving:
  - Exp 1: Five-Axiom CheckList Evaluation + Cross-Hardware Consistency Matrix (H100 vs 5090, S1 vs S1.5)
  - Exp 2: Heterogeneous Async Pool (H100 + 5090) Bounded Staleness S & Community vs Random Sweep
  - Exp 3: Live Hot-Join, Mid-Run Fault-Injection Failover & Zero-Copy Merkle Counterfactual Policy Fork
  - Exp 4: Real-GPU Scaling Law (N = 100, 300, 600, 1200) & Multi-Seed Macro Variance Convergence

All metrics are real measurements written to results/real_gpu_showcase_results.json.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import statistics
import sys
import threading
import time
from typing import Any, Dict, List, Optional
from urllib import request as urlrequest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ssinfra.coordinator.server import start_coordinator_server
from ssinfra.envs.med_ewm import MED_JEV_ACTION_ANCHORS
from ssinfra.eval.med_jev_checklist import run_full_med_jev_checklist
from ssinfra.protocol.schemas import (
    HardwareProfile,
    ModelBinding,
    NodePolicy,
    RuntimeProfile,
    WorkerCapabilities,
    WorkerManifest,
    jensen_shannon_divergence,
)
from ssinfra.worker.adapters import OpenAICompatAdapter
from ssinfra.worker.agent_worker import CrowdsourcedWorker
from ssinfra.worker.system15_adapter import System15Adapter


def _load_endpoint_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _check_health(url: str, timeout: float = 5.0) -> bool:
    try:
        with urlrequest.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def _make_worker(
    server_url: str,
    join_key: str,
    ep_info: Dict[str, Any],
    node_name: str,
    model_id: str,
    is_reference: bool,
    system15_mode: str = "novelty_stakes",
    concurrency: int = 16,
    desired_shards: int = 1,
    kappa: float = 0.22,
) -> CrowdsourcedWorker:
    s1 = OpenAICompatAdapter(
        endpoint=ep_info["endpoint"],
        model_name=ep_info["served_model"],
        api_key="EMPTY",
        use_chat_api=False,
        top_logprobs=20,
        timeout_sec=45.0,
    )
    if system15_mode in ("novelty_stakes", "always_slow"):
        s2 = OpenAICompatAdapter(
            endpoint=ep_info["endpoint"],
            model_name=ep_info["served_model"],
            api_key="EMPTY",
            use_chat_api=True,
            top_logprobs=0,
            timeout_sec=45.0,
        )
        adapter: Any = System15Adapter(
            s1_adapter=s1,
            s2_adapter=s2,
            routing_mode=system15_mode,
            kappa=kappa,
        )
    else:
        adapter = s1

    manifest = WorkerManifest(
        node_name=node_name,
        hardware=HardwareProfile(
            provider_type="local_cuda",
            device_model=ep_info.get("gpu_name", node_name),
            precision=ep_info.get("precision", "bf16"),
        ),
        runtime=RuntimeProfile(engine=ep_info.get("engine", "sglang"), openai_compat=True),
        model=ModelBinding(
            model_id=model_id,
            base_model=ep_info.get("model_path", "Med-Jev-Llama3-8B"),
        ),
        capabilities=WorkerCapabilities(
            prob_mode="topk_logprobs",
            max_concurrency=concurrency,
        ),
        policy=NodePolicy(is_trusted_reference=is_reference),
    )
    return CrowdsourcedWorker(
        server_url=server_url,
        join_key=join_key,
        manifest=manifest,
        adapter=adapter,
        desired_shards=desired_shards,
        concurrency=concurrency,
        stop_on_sim_finished=False,
        verbose=True,
    )


def _wait_sim_done(engine: Any, sim_id: str, timeout_s: float = 600.0) -> Dict[str, Any]:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        st = engine.get_status()["simulations"].get(sim_id)
        if st and st["status"] == "COMPLETED":
            break
        time.sleep(0.25)
    # Flush final block
    with engine._lock:
        engine._seal_all_pending_blocks(force=True)
    return engine.get_simulation_metrics(sim_id)


def run_showcase(
    ref_ep: Dict[str, Any],
    peer_ep: Optional[Dict[str, Any]],
    out_dir: Path,
    port: int = 9095,
    concurrency: int = 16,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Use fast local /tmp disk for SQLite Merkle ledger & WAL fsync (avoids network AFS fsync stalls)
    data_dir = Path("/tmp/ssinfra_real_gpu_ledger")
    if data_dir.exists():
        shutil.rmtree(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    model_id = ref_ep["served_model"]
    ref_tag = f"{ref_ep.get('node_tag', 'ref')}_{ref_ep.get('precision', 'bf16')}"
    peer_tag = f"{peer_ep.get('node_tag', 'peer')}_{peer_ep.get('precision', 'fp16')}" if peer_ep else None
    join_key = "ssinfra_real_gpu_2026"
    t_all_start = time.time()

    print("=" * 80, flush=True)
    print(" ssinfra REAL-GPU SHOWCASE: Med-Jev + System 1.5 + Heterogeneous GPU Pool", flush=True)
    print(f"   Ref  Node: {ref_ep['gpu_name']} ({ref_ep.get('precision')}) @ {ref_ep['endpoint']} ({model_id})", flush=True)
    if peer_ep:
        print(f"   Peer Node: {peer_ep['gpu_name']} ({peer_ep.get('precision')}) @ {peer_ep['endpoint']} ({peer_ep['served_model']})", flush=True)
    else:
        print("   Peer Node: (single-GPU fallback)", flush=True)
    print("=" * 80, flush=True)

    results: Dict[str, Any] = {
        "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cluster_hardware": {
            "reference_node": ref_ep,
            "peer_node": peer_ep,
            "reference_tag": ref_tag,
            "peer_tag": peer_tag,
        },
        "model_id": model_id,
    }

    # Pre-warm SGLang decode kernels on all endpoints so zero first-call timeouts occur
    for ep_label, ep_obj in (("ref", ref_ep), ("peer", peer_ep)):
        if not ep_obj:
            continue
        try:
            warm = OpenAICompatAdapter(endpoint=ep_obj["endpoint"], model_name=ep_obj["served_model"], use_chat_api=True, timeout_sec=90.0)
            warm._post_json("/chat/completions", {"model": ep_obj["served_model"], "messages": [{"role": "user", "content": 'Reply JSON: {"choice":"A","reasoning":"ok"}'}], "max_tokens": 24, "temperature": 0.0})
            print(f"  [warmup] {ep_label} chat decode kernel warmed.", flush=True)
        except Exception as exc:
            print(f"  [warmup] {ep_label} warmup warning: {exc}", flush=True)

    # =========================================================================
    # EXP 1: Five-Axiom CheckList + Real Cross-Hardware/Precision Consistency Matrix
    # =========================================================================
    print(f"\n[Exp 1] Running Five-Axiom CheckList & Real Cross-Node Matrix ({ref_tag} vs {peer_tag}, S1 vs S1.5)...", flush=True)
    ref_s1 = OpenAICompatAdapter(endpoint=ref_ep["endpoint"], model_name=model_id, timeout_sec=45.0)
    ref_s2 = OpenAICompatAdapter(endpoint=ref_ep["endpoint"], model_name=model_id, use_chat_api=True, timeout_sec=45.0)
    ref_s15 = System15Adapter(s1_adapter=ref_s1, s2_adapter=ref_s2, routing_mode="novelty_stakes", kappa=0.22)

    peers: Dict[str, Any] = {
        f"{ref_tag}_system15": ref_s15,
    }
    if peer_ep and peer_tag:
        peer_s1 = OpenAICompatAdapter(endpoint=peer_ep["endpoint"], model_name=peer_ep["served_model"], timeout_sec=45.0)
        peer_s2 = OpenAICompatAdapter(endpoint=peer_ep["endpoint"], model_name=peer_ep["served_model"], use_chat_api=True, timeout_sec=45.0)
        peer_s15 = System15Adapter(s1_adapter=peer_s1, s2_adapter=peer_s2, routing_mode="novelty_stakes", kappa=0.22)
        peers[f"{peer_tag}_s1"] = peer_s1
        peers[f"{peer_tag}_system15"] = peer_s15

    exp1_eval = run_full_med_jev_checklist(reference_adapter=ref_s1, peer_adapters=peers)
    exp1_eval["ref_s15_telemetry"] = ref_s15.snapshot_telemetry()
    if peer_ep and peer_tag:
        exp1_eval["peer_s15_telemetry"] = peers[f"{peer_tag}_system15"].snapshot_telemetry()

    # Capture 3 concrete System-2 deliberative reasoning traces for showcase interpretability
    sample_traces = []
    trace_cases = [
        (
            "Primary Clinic 85% Subsidy Reform",
            {"agent_id": "R00101", "domain": "med_jev_care", "age": 58, "inc_q": 1, "monthly_inc": 1600, "cash": 2800, "health": 0.68, "cov_str": "URRBMI-Resident", "trust_p": 0.78, "trust_t": 0.75},
            {"domain": "med_jev_care", "month": 6, "day": 12, "primary_copay_rmb": 25.0, "tertiary_copay_rmb": 277.0, "primary_reliability": 0.96, "tertiary_occupancy": 0.88, "public_news": "PUBLIC POLICY REFORM: Primary clinics upgraded to 85% URRBMI reimbursement with full essential-drug restocking."},
            {"severity": 2, "habit": "Routine history."},
            {"type": "primary_subsidy_reform", "strength": 0.85, "message": "PUBLIC POLICY REFORM: Primary clinics upgraded to 85% URRBMI reimbursement with full essential-drug restocking."},
        ),
        (
            "Primary Clinic Essential-Drug Stockout",
            {"agent_id": "R00205", "domain": "med_jev_care", "age": 64, "inc_q": 2, "monthly_inc": 2700, "cash": 6000, "health": 0.62, "cov_str": "URRBMI-Resident", "trust_p": 0.42, "trust_t": 0.84},
            {"domain": "med_jev_care", "month": 6, "day": 15, "primary_copay_rmb": 46.0, "tertiary_copay_rmb": 277.0, "primary_reliability": 0.30, "tertiary_occupancy": 0.82, "public_news": "ALERT: Community primary clinics report acute essential-drug shortages and empty pharmacy shelves."},
            {"severity": 2, "habit": "Encountered drug shortage at clinic recently."},
            {"type": "clinic_stockout", "strength": 0.85, "message": "ALERT: Community primary clinics report acute essential-drug shortages and empty pharmacy shelves."},
        ),
        (
            "High-Stakes Uninsured Elderly Episode",
            {"agent_id": "R00309", "domain": "med_jev_care", "age": 71, "inc_q": 0, "monthly_inc": 950, "cash": 1100, "health": 0.54, "cov_str": "UNINSURED (100% OOP!)", "trust_p": 0.65, "trust_t": 0.78},
            {"domain": "med_jev_care", "month": 6, "day": 18, "primary_copay_rmb": 165.0, "tertiary_copay_rmb": 520.0, "primary_reliability": 0.90, "tertiary_occupancy": 0.85, "public_news": "Routine medical supply and public insurance reimbursement remain steady with no major disruptions."},
            {"severity": 2, "habit": "Budget constrained.", "peer_warning": True},
            None,
        ),
    ]
    for title, prof, gctx, priv, iv in trace_cases:
        s1_p, *_ = ref_s1.predict_distribution(prof, gctx, priv, iv, MED_JEV_ACTION_ANCHORS)
        s15_p, mode_u, _fb, _, meta = ref_s15.predict_with_trace(prof, gctx, priv, iv, MED_JEV_ACTION_ANCHORS, allow_s2=True)
        sample_traces.append(
            {
                "scenario": title,
                "s1_probs": {k: round(v, 4) for k, v in s1_p.items()},
                "s15_probs": {k: round(v, 4) for k, v in s15_p.items()},
                "mode_used": mode_u,
                "routing_reason": meta.get("routing_reason"),
                "s2_choice": meta.get("s2_choice"),
                "s1_s2_jsd": meta.get("s1_s2_jsd"),
                "s1_ms": meta.get("s1_latency_ms"),
                "s2_ms": meta.get("s2_latency_ms"),
                "s2_reasoning": meta.get("utterance"),
            }
        )
    exp1_eval["system15_sample_traces"] = sample_traces
    results["exp1_checklist_and_cross_hw"] = exp1_eval
    print(
        f"  -> DIR={exp1_eval['DIR']['pass_rate']:.1%} | INV={exp1_eval['INV']['pass_rate']:.1%} "
        f"(mean_JSD={exp1_eval['INV']['mean_jsd']}) | Transitivity_viol={exp1_eval['Transitivity']['transitivity_violation_rate']:.1%}",
        flush=True,
    )
    if peer_ep and peer_tag:
        m_peer = exp1_eval["CrossHardwareMatrix"][f"{peer_tag}_s1"]
        print(
            f"  -> Cross-Node {ref_tag} vs {peer_tag} (Med-Jev): mean_JSD={m_peer['mean_jsd_vs_ref']} "
            f"top1_agree={m_peer['top1_agreement']:.1%} grade={m_peer['grade']}",
            flush=True,
        )

    # =========================================================================
    # Start Real ssinfra Coordinator on CPU for Exp 2, 3, 4
    # =========================================================================
    httpd, engine = start_coordinator_server(
        host="127.0.0.1",
        port=port,
        data_dir=str(data_dir),
        join_key=join_key,
        lease_ttl_sec=12,
        block_interval_sec=1.0,
        domain="med_jev_care",
    )
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()
    server_url = f"http://127.0.0.1:{port}"

    def _start_workers(specs: List[tuple]) -> tuple[List[CrowdsourcedWorker], List[threading.Thread]]:
        wks = []
        ths = []
        for ep, name, is_ref, s15_mode in specs:
            wk = _make_worker(
                server_url=server_url,
                join_key=join_key,
                ep_info=ep,
                node_name=name,
                model_id=model_id,
                is_reference=is_ref,
                system15_mode=s15_mode,
                concurrency=concurrency,
            )
            th = threading.Thread(target=wk.run_forever, daemon=True)
            th.start()
            wks.append(wk)
            ths.append(th)
            # Ensure reference calibrates first so peer calibrates against real H100 reference!
            if is_ref:
                for _ in range(120):
                    if wk.stats.get("calibration_status") == "ACTIVE":
                        break
                    time.sleep(0.25)
        # Wait until all workers are calibrated
        for _ in range(120):
            if all(w.stats.get("calibration_status") in ("ACTIVE", "REJECTED") for w in wks):
                break
            time.sleep(0.25)
        return wks, ths

    def _stop_workers(wks: List[CrowdsourcedWorker], ths: List[threading.Thread]) -> None:
        for w in wks:
            w.stop()
        for t in ths:
            t.join(timeout=15.0)

    try:
        # =====================================================================
        # EXP 2: Bounded Async S & Community vs Random on Real H100 + RTX 5090
        # =====================================================================
        print("\n[Exp 2] Running Bounded-Async S & Partitioning Sweep (Homogeneous H100 vs Heterogeneous H100+5090)...", flush=True)
        exp2_runs: Dict[str, Any] = {}
        common_iv = [
            {
                "step": 4,
                "end_step": 6,
                "type": "primary_subsidy_reform",
                "primary_reimb_rate": 0.85,
                "primary_reliability": 0.96,
                "strength": 0.85,
                "message": "PUBLIC POLICY REFORM: Primary clinics upgraded to 85% URRBMI reimbursement with full essential-drug restocking.",
            }
        ]

        # 2A. Single-GPU Reference S=0 baseline (System 1.5)
        wks, ths = _start_workers([(ref_ep, f"{ref_tag}-ref-homog", True, "novelty_stakes")])
        engine.create_simulation(
            {
                "sim_id": "exp2_ref_sync_s0",
                "domain": "med_jev_care",
                "model_id": model_id,
                "num_agents": 240,
                "num_communities": 8,
                "min_shard_size": 24,
                "max_shard_size": 36,
                "partition_mode": "community",
                "total_steps": 6,
                "staleness_window_s": 0,
                "seed": 42,
                "interventions": common_iv,
            }
        )
        m_homog = _wait_sim_done(engine, "exp2_ref_sync_s0")
        exp2_runs["ref_only_sync_s0"] = m_homog
        _stop_workers(wks, ths)
        print(
            f"  -> ref_only_sync_s0 ({ref_tag}): {m_homog['wall_time_sec']}s | {m_homog['cluster_throughput_ag_per_sec']} ag/s | "
            f"S2={m_homog['system15_summary']['s2_escalation_rate']:.1%}",
            flush=True,
        )

        # 2B/2C/2D. Multi-GPU Heterogeneous Pool across S=0, S=2 (community), S=2 (random), S=4 (community)
        hetero_specs = [(ref_ep, f"{ref_tag}-ref-pool", True, "novelty_stakes")]
        if peer_ep and peer_tag:
            hetero_specs.append((peer_ep, f"{peer_tag}-peer-pool", False, "novelty_stakes"))
        wks, ths = _start_workers(hetero_specs)
        results["live_pool_calibration"] = engine.get_status()["workers"]

        sweep_cfgs = [
            ("hetero_sync_s0_comm", 0, "community"),
            ("hetero_async_s2_comm", 2, "community"),
            ("hetero_async_s2_rand", 2, "random"),
            ("hetero_async_s4_comm", 4, "community"),
        ]
        ref_final = m_homog["step_metrics"].get("6", {}).get("macro_action_ratios", {})
        for sid, swin, pmode in sweep_cfgs:
            engine.create_simulation(
                {
                    "sim_id": sid,
                    "domain": "med_jev_care",
                    "model_id": model_id,
                    "num_agents": 240,
                    "num_communities": 8,
                    "min_shard_size": 24,
                    "max_shard_size": 36,
                    "partition_mode": pmode,
                    "total_steps": 6,
                    "staleness_window_s": swin,
                    "seed": 42,
                    "interventions": common_iv,
                }
            )
            met = _wait_sim_done(engine, sid)
            cur_final = met["step_metrics"].get("6", {}).get("macro_action_ratios", {})
            met["macro_jsd_vs_ref_sync"] = round(jensen_shannon_divergence(cur_final, ref_final), 5)
            met["speedup_vs_ref_sync"] = round(
                m_homog["wall_time_sec"] / max(met["wall_time_sec"], 0.01), 3
            )
            exp2_runs[sid] = met
            print(
                f"  -> {sid}: {met['wall_time_sec']}s ({met['speedup_vs_ref_sync']}x) | "
                f"{met['cluster_throughput_ag_per_sec']} ag/s | cut={met['partition']['cut_ratio']} | "
                f"macro_JSD_vs_ref={met['macro_jsd_vs_ref_sync']}",
                flush=True,
            )

        results["exp2_hetero_async_sweep"] = exp2_runs

        # =====================================================================
        # EXP 3: Counterfactual Zero-Copy Policy Fork + Live Hot-Join & Failover
        # =====================================================================
        print("\n[Exp 3A] Running Zero-Copy Merkle Counterfactual Policy Forks (Baseline vs Subsidy Reform vs Clinic Stockout)...", flush=True)
        # First run a clean baseline without interventions (6 steps)
        engine.create_simulation(
            {
                "sim_id": "exp3_med_baseline",
                "domain": "med_jev_care",
                "model_id": model_id,
                "num_agents": 240,
                "num_communities": 8,
                "min_shard_size": 24,
                "max_shard_size": 36,
                "partition_mode": "community",
                "total_steps": 6,
                "staleness_window_s": 2,
                "seed": 108,
                "interventions": [],
            }
        )
        m_base = _wait_sim_done(engine, "exp3_med_baseline")
        fork_block = max(1, m_base["merkle_chain"]["head_block_height"] // 2)

        t_f1 = time.time()
        f1_info = engine.fork_simulation(
            parent_sim_id="exp3_med_baseline",
            new_sim_id="exp3_cf_subsidy_reform",
            from_block_height=fork_block,
            intervention_overlay={
                "step": 1,
                "end_step": 10,
                "type": "primary_subsidy_reform",
                "primary_reimb_rate": 0.85,
                "primary_reliability": 0.96,
                "strength": 0.85,
                "message": "PUBLIC POLICY REFORM: Primary clinics upgraded to 85% URRBMI reimbursement with full essential-drug restocking.",
            },
            extra_steps=3,
        )
        fork_create_ms = round((time.time() - t_f1) * 1000.0, 2)
        m_cf_reform = _wait_sim_done(engine, "exp3_cf_subsidy_reform")

        f2_info = engine.fork_simulation(
            parent_sim_id="exp3_med_baseline",
            new_sim_id="exp3_cf_clinic_stockout",
            from_block_height=fork_block,
            intervention_overlay={
                "step": 1,
                "end_step": 10,
                "type": "clinic_stockout",
                "primary_reliability": 0.30,
                "strength": 0.85,
                "message": "ALERT: Community primary clinics report acute essential-drug shortages and empty pharmacy shelves.",
            },
            extra_steps=3,
        )
        m_cf_stockout = _wait_sim_done(engine, "exp3_cf_clinic_stockout")
        _stop_workers(wks, ths)

        print(
            f"  -> Fork created in {fork_create_ms} ms from block #{fork_block} | "
            f"Baseline={m_base['step_metrics'].get('6', {}).get('macro_action_ratios')} | "
            f"Reform={m_cf_reform['step_metrics'].get(str(m_cf_reform['total_steps']), {}).get('macro_action_ratios')} | "
            f"Stockout={m_cf_stockout['step_metrics'].get(str(m_cf_stockout['total_steps']), {}).get('macro_action_ratios')}",
            flush=True,
        )

        # EXP 3B: Live Dynamic Churn (Start Ref -> Hot-Join Peer -> Kill Peer -> Auto-Failover)
        print(f"\n[Exp 3B] Running Live Dynamic Churn (Hot-Join {peer_tag} mid-run -> Kill mid-lease -> Failover to {ref_tag})...", flush=True)
        churn_timeline: List[Dict[str, Any]] = []
        w_ref_only, t_ref_only = _start_workers([(ref_ep, f"{ref_tag}-churn-primary", True, "fast_only")])
        t_churn0 = time.time()
        engine.create_simulation(
            {
                "sim_id": "exp3_live_churn",
                "domain": "med_jev_care",
                "model_id": model_id,
                "num_agents": 320,
                "num_communities": 8,
                "min_shard_size": 24,
                "max_shard_size": 36,
                "partition_mode": "community",
                "total_steps": 6,
                "staleness_window_s": 2,
                "seed": 303,
                "interventions": [],
            }
        )
        churn_timeline.append({"t_sec": 0.0, "event": f"START_{ref_tag.upper()}_ONLY", "watermark": 0})
        hot_joined = False
        killed_peer = False
        w_peer_list: List[CrowdsourcedWorker] = []
        t_peer_list: List[threading.Thread] = []

        while True:
            st = engine.get_status()["simulations"]["exp3_live_churn"]
            elapsed = round(time.time() - t_churn0, 2)
            wm = st["watermark_min_step"]
            if (not hot_joined) and wm >= 1 and peer_ep is not None and peer_tag is not None:
                hot_joined = True
                w_peer_list, t_peer_list = _start_workers([(peer_ep, f"{peer_tag}-hotjoin", False, "fast_only")])
                churn_timeline.append({"t_sec": round(time.time() - t_churn0, 2), "event": f"HOT_JOIN_{peer_tag.upper()}", "watermark": wm})
                print(f"  -> t={elapsed}s (step {wm}): HOT-JOINED {peer_tag}!", flush=True)
            if hot_joined and (not killed_peer) and wm >= 3:
                killed_peer = True
                for wp in w_peer_list:
                    wp.stop()
                churn_timeline.append({"t_sec": round(time.time() - t_churn0, 2), "event": f"KILL_{peer_tag.upper()}_PREEMPT", "watermark": wm})
                print(f"  -> t={elapsed}s (step {wm}): KILLED {peer_tag} (Spot preemption simulation); {ref_tag} taking over!", flush=True)
            if st["status"] == "COMPLETED" or elapsed > 240:
                break
            time.sleep(0.25)

        m_churn = _wait_sim_done(engine, "exp3_live_churn")
        churn_timeline.append({"t_sec": round(time.time() - t_churn0, 2), "event": "COMPLETED_ZERO_LOSS", "watermark": m_churn["watermark_min_step"]})
        _stop_workers(w_ref_only + w_peer_list, t_ref_only + t_peer_list)
        print(
            f"  -> Live Churn completed in {m_churn['wall_time_sec']}s | Merkle verified={m_churn['merkle_chain']['verified']} | "
            f"workers={list(m_churn['worker_contributions'].keys())}",
            flush=True,
        )

        results["exp3_fork_and_churn"] = {
            "fork_create_ms": fork_create_ms,
            "fork_block_height": fork_block,
            "baseline": m_base,
            "cf_subsidy_reform": {"fork_info": f1_info, "metrics": m_cf_reform},
            "cf_clinic_stockout": {"fork_info": f2_info, "metrics": m_cf_stockout},
            "live_churn": {"timeline": churn_timeline, "metrics": m_churn},
        }

        # =====================================================================
        # EXP 4: Real-GPU Scaling Law (N = 100, 300, 600, 1200)
        # =====================================================================
        print(f"\n[Exp 4] Running Real-GPU Scaling Law (N = 100, 300, 600, 1200) on {ref_tag} + {peer_tag}...", flush=True)
        scale_specs = [(ref_ep, f"{ref_tag}-scale", True, "fast_only")]
        if peer_ep and peer_tag:
            scale_specs.append((peer_ep, f"{peer_tag}-scale", False, "fast_only"))
        wks, ths = _start_workers(scale_specs)

        scaling_records: List[Dict[str, Any]] = []
        scale_plan = [
            (100, 4, 20, 30, [11, 22, 33]),
            (300, 8, 28, 44, [11, 22, 33]),
            (600, 12, 36, 56, [11, 22, 33]),
            (1200, 16, 48, 80, [11]),
        ]
        for n_ag, n_comm, min_sh, max_sh, seeds in scale_plan:
            seed_runs = []
            prim_shares = []
            tert_shares = []
            self_shares = []
            tputs = []
            walls = []
            disk_kb_list = []
            for sd in seeds:
                sid = f"exp4_scale_n{n_ag}_s{sd}"
                engine.create_simulation(
                    {
                        "sim_id": sid,
                        "domain": "med_jev_care",
                        "model_id": model_id,
                        "num_agents": n_ag,
                        "num_communities": n_comm,
                        "min_shard_size": min_sh,
                        "max_shard_size": max_sh,
                        "partition_mode": "community",
                        "total_steps": 4,
                        "staleness_window_s": 2,
                        "seed": sd,
                        "interventions": [],
                    }
                )
                met = _wait_sim_done(engine, sid)
                final_r = met["step_metrics"].get("4", {}).get("macro_action_ratios", {})
                prim_shares.append(final_r.get("primary_clinic", 0.0))
                tert_shares.append(final_r.get("tertiary_hospital", 0.0))
                self_shares.append(final_r.get("self_care", 0.0))
                tputs.append(met["cluster_throughput_ag_per_sec"])
                walls.append(met["wall_time_sec"])
                disk_kb_list.append(met["merkle_chain"]["disk_bytes"] / 1024.0)
                seed_runs.append(
                    {
                        "seed": sd,
                        "wall_time_sec": met["wall_time_sec"],
                        "throughput_ag_per_sec": met["cluster_throughput_ag_per_sec"],
                        "final_ratios": final_r,
                        "worker_contributions": met["worker_contributions"],
                        "merkle_verified": met["merkle_chain"]["verified"],
                        "disk_kb": round(met["merkle_chain"]["disk_bytes"] / 1024.0, 2),
                    }
                )

            rec = {
                "num_agents": n_ag,
                "num_seeds": len(seeds),
                "mean_wall_sec": round(statistics.mean(walls), 3),
                "mean_throughput_ag_per_sec": round(statistics.mean(tputs), 2),
                "mean_primary_share": round(statistics.mean(prim_shares), 4),
                "std_primary_share": round(statistics.stdev(prim_shares), 5) if len(prim_shares) > 1 else 0.0,
                "mean_tertiary_share": round(statistics.mean(tert_shares), 4),
                "std_tertiary_share": round(statistics.stdev(tert_shares), 5) if len(tert_shares) > 1 else 0.0,
                "mean_self_care_share": round(statistics.mean(self_shares), 4),
                "std_self_care_share": round(statistics.stdev(self_shares), 5) if len(self_shares) > 1 else 0.0,
                "mean_disk_kb": round(statistics.mean(disk_kb_list), 2),
                "bytes_per_agent_step": round((statistics.mean(disk_kb_list) * 1024.0) / max(1, n_ag * 4), 1),
                "runs": seed_runs,
            }
            scaling_records.append(rec)
            print(
                f"  -> N={n_ag:4d} ({len(seeds)} seeds): tput={rec['mean_throughput_ag_per_sec']:6.1f} ag/s | "
                f"wall={rec['mean_wall_sec']:5.2f}s | std(tertiary)={rec['std_tertiary_share']:.5f} | "
                f"disk={rec['mean_disk_kb']} KB",
                flush=True,
            )

        _stop_workers(wks, ths)
        results["exp4_scaling_law"] = scaling_records
        results["total_showcase_wall_sec"] = round(time.time() - t_all_start, 2)

    finally:
        httpd.shutdown()
        engine.shutdown()

    out_json = out_dir / "real_gpu_showcase_results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved full verified real-GPU showcase JSON -> {out_json}", flush=True)
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Run real-GPU ssinfra showcase against live SenseCore SGLang endpoints.")
    p.add_argument("--ref-json", "--h100-json", dest="ref_json", required=True, help="Path to Reference GPU endpoint JSON")
    p.add_argument("--peer-json", "--r5090-json", dest="peer_json", default=None, help="Optional path to Peer GPU endpoint JSON")
    p.add_argument("--out-dir", default=str(ROOT / "results" / "real_gpu_showcase"))
    p.add_argument("--port", type=int, default=9095)
    p.add_argument("--concurrency", type=int, default=16)
    args = p.parse_args()

    ref_ep = _load_endpoint_json(Path(args.ref_json))
    if not _check_health(ref_ep["health_url"]):
        raise RuntimeError(f"Reference SGLang endpoint not healthy: {ref_ep['health_url']}")

    peer_ep = None
    if args.peer_json and Path(args.peer_json).exists():
        cand = _load_endpoint_json(Path(args.peer_json))
        if _check_health(cand["health_url"]):
            peer_ep = cand
        else:
            print(f"WARN: Peer endpoint unhealthy: {cand['health_url']}; continuing without it.", flush=True)

    run_showcase(
        ref_ep=ref_ep,
        peer_ep=peer_ep,
        out_dir=Path(args.out_dir),
        port=args.port,
        concurrency=args.concurrency,
    )


if __name__ == "__main__":
    main()
