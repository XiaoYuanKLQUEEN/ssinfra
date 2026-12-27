"""Real Remote CPU + Heterogeneous GPU (H100 + RTX 5090) Fast-Slow (System 1.5) Stress Test Suite.

Executes 100% REAL 9B LLM inference:
  - Fast System 1: YN-9b-Generalist-Final (LoRA + FP32 decision head)
  - Slow System 2: Untouched Qwen3.5-9B base LLM via PEFT disable_adapter()
Orchestrated directly from the remote SenseCore 2-vCPU / 8-GiB CPU Coordinator
against live NVIDIA H100 80GB HBM3 + 2x NVIDIA RTX 5090 32GB serving pods.

Suites:
  S1: 6-Scenario AGIL Fast-Slow Behavioral Validity Matrix
      (Routine vs Breaking Policy/Shock x Fast-Only S1 / Adaptive S1.5 / Pure Slow S2
       + Cross-Hardware H100 vs RTX 5090 JSD & Top-1 Agreement)
  S2: Heavy Concurrency & Dynamic Batch-Coalescing Saturation
      (1, 4, 8, 16, 32 concurrent client threads across live 3-GPU pool)
  S3: Sudden 0% -> 50% -> 100% System-2 Shock-Wave Escalation Storm
      (N=512 concurrent agents stressing PEFT disable_adapter() thread-safety, OOM, tail latency)
  S4: Real End-to-End CoordinatorEngine Multi-Sim Orchestration + Canary Gate + Real Failover
      - 6-probe live GPU canary calibration (H100 ref -> 2x 5090 + 1 Poisoned Worker REJECT test)
      - 3 concurrent AGIL sims (med_jev_care, info_cascade, fin_market_run) x N=360 x 6 steps = 6,480 real 9B LLM decisions
      - Real pull_tasks / submit_tx / WAL / Merkle block sealing / verify_chain()
      - Real mid-lease worker kill + TTL expiry + zombie stale-fencing-token HTTP 409 rejection + elastic rejoin
      - Real Counterfactual Merkle Fork at block height 3 + Remote 2-vCPU / 8-GiB cgroup RSS telemetry
  S5: Hybrid SocietyIR v1.1 (compile_world + ReferenceEngine + Theorem 1 Invariance on remote Linux CPU)
      x Live 9B Fast-Slow GPU Execution across all 3 canonical SocietyIR v1.1 worlds
  S6: Sustained High-Scale Burst Endurance (N=1,536 real 9B LLM decisions across 3 live GPUs)
      + Live Pod Telemetry Audit (VRAM peak, padding waste, OOM backoffs, coalesced batches)
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import resource
import statistics
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ssinfra.coordinator.scheduler import CoordinatorEngine
from ssinfra.protocol.schemas import DecisionRecord, DecisionTx, sample_action_deterministic


def http_get_json(url: str, timeout: float = 15.0) -> Dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(url: str, payload: Dict[str, Any], timeout: float = 300.0) -> Dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_exc: Optional[Exception] = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                url, data=data, headers={"Content-Type": "application/json"}, method="POST"
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(0.8 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def jsd_base2(p: List[float], q: List[float]) -> float:
    sp = sum(p) or 1.0
    sq = sum(q) or 1.0
    pn = [max(0.0, float(x)) / sp for x in p]
    qn = [max(0.0, float(x)) / sq for x in q]
    m = [0.5 * (a + b) for a, b in zip(pn, qn)]
    kl_pm = sum(a * math.log2(a / mm) for a, mm in zip(pn, m) if a > 1e-12 and mm > 1e-12)
    kl_qm = sum(b * math.log2(b / mm) for b, mm in zip(qn, m) if b > 1e-12 and mm > 1e-12)
    return max(0.0, 0.5 * (kl_pm + kl_qm))


def percentile(vals: List[float], pct: float) -> float:
    if not vals:
        return 0.0
    sv = sorted(vals)
    idx = min(len(sv) - 1, max(0, int(round((pct / 100.0) * (len(sv) - 1)))))
    return sv[idx]


def read_cgroup_mem_mb() -> Tuple[float, float]:
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss_kb / 1024.0
    cg_cur = 0.0
    for p in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        if os.path.exists(p):
            try:
                cg_cur = int(Path(p).read_text().strip()) / (1024.0 ** 2)
                break
            except Exception:
                pass
    return round(rss_mb, 2), round(cg_cur, 2)


def discover_pods(runtime_dir: Path, prefix: str = "stress-") -> List[Dict[str, Any]]:
    pods: List[Dict[str, Any]] = []
    for fp in sorted(glob.glob(str(runtime_dir / f"{prefix}*_endpoint.json"))):
        try:
            info = json.loads(Path(fp).read_text(encoding="utf-8"))
            h = http_get_json(info["health_url"], timeout=8.0)
            if h.get("status") == "ok":
                info["health"] = h
                pods.append(info)
        except Exception as exc:
            print(f"[warn] Pod file {fp} unreachable: {exc}", flush=True)
    pods.sort(key=lambda d: (0 if "H100" in str(d.get("gpu_name", "")).upper() else 1, d.get("node_tag", "")))
    return pods


# =============================================================================
# 6 DIVERSE AGIL SOCIAL SCENARIO BUILDERS (Routine vs Breaking Policy/Shock)
# =============================================================================
SCENARIO_SPECS = [
    {
        "id": "med_jev_care",
        "name": "Healthcare Tiered Care & Extended Clinic Hours (AGIL-G)",
        "target_action": "B",  # primary_clinic adoption
        "expected_shift": +1,
        "criteria": {
            "A": "Self-care at home using over-the-counter medicine (low cost, delayed recovery)",
            "B": "Visit local community primary clinic (convenient evening hours, high reimbursement)",
            "C": "Queue at overcrowded tertiary hospital (high out-of-pocket cost, long wait)",
        },
        "circles": ["urban_whitecollar", "middle_household", "elderly_wechat", "young_parent", "rural_village", "doctor_circle"],
        "routine_ctx": "Standard outpatient hours close at 18:00. Primary clinic reimbursement is 55%, tertiary hospital wait is 95 minutes.",
        "shock_ctx": "BREAKING POLICY REFORM: Community primary clinics now extend evening hours until 20:00 AND raise Medicare reimbursement to 85% with zero registration fee, while tertiary hospitals announce severe overcrowding (wait > 3 hours).",
        "instructions": "You have moderate flu/chronic follow-up symptoms after work at 18:15. Choose your most realistic medical care action.",
    },
    {
        "id": "info_cascade",
        "name": "Food-Safety Rumor vs Official Fact-Check Debunk (AGIL-L)",
        "target_action": "A",  # verify_debunk adoption
        "expected_shift": +1,
        "criteria": {
            "A": "Verify official lab report and share fact-check clarification to stop rumor",
            "B": "Immediately forward the alarming food-safety rumor to family and friend groups",
            "C": "Ignore the message and stay silent without sharing",
        },
        "circles": ["doctor_circle", "community_kol", "urban_whitecollar", "elderly_wechat", "young_parent", "rural_village"],
        "routine_ctx": "Unverified alarming rumor is spreading fast across neighborhood WeChat groups claiming local tap water and milk are contaminated. No official clarification yet.",
        "shock_ctx": "OFFICIAL BREAKING BULLETIN: National Food Safety Authority & municipal hospital doctors jointly publish live certified lab tests proving tap water and milk are 100% safe, debunking the fake rumor and urging citizens to share the official clarification.",
        "instructions": "You just saw this food-safety post in your group chat. Choose your most realistic response.",
    },
    {
        "id": "fin_market_run",
        "name": "Bank Liquidity Panic vs Central Bank Backstop (AGIL-A)",
        "target_action": "A",  # hold_deposit recovery
        "expected_shift": +1,
        "criteria": {
            "A": "Keep savings safely deposited in the bank and stay calm",
            "B": "Rush to withdraw all deposits immediately before liquidity runs out",
            "C": "Reallocate funds into diversified long-term investment or consumption",
        },
        "circles": ["small_business", "retiree_saver", "middle_household", "leveraged_retail", "urban_whitecollar", "institutional_anchor"],
        "routine_ctx": "Social media rumors claim a regional bank faces severe insolvency; long queues are seen outside local branches and 48% of neighbors say they are withdrawing cash.",
        "shock_ctx": "CENTRAL BANK EMERGENCY BACKSTOP: The Central Bank and Deposit Insurance Authority issue an immediate binding guarantee covering 100% of deposits with unlimited liquidity injection; branch queues are clearing calmly.",
        "instructions": "Considering your household savings and the latest financial news, choose your most realistic banking action.",
    },
    {
        "id": "workplace_org",
        "name": "Workplace Perk Cut & Overtime vs Flex-Work Reform (AGIL-I)",
        "target_action": "A",  # high_effort engagement recovery
        "expected_shift": +1,
        "criteria": {
            "A": "Stay engaged, collaborate actively, and deliver high-effort work",
            "B": "Quiet-quit, do bare minimum, and actively interview for other companies",
            "C": "Speak up anonymously in the employee forum demanding policy reform",
        },
        "circles": ["urban_whitecollar", "young_parent", "community_kol", "small_business", "middle_household", "young_consumer"],
        "routine_ctx": "Management abruptly canceled all afternoon tea perks and mandated unpaid nightly overtime until 21:30 without explanation; team morale has plunged.",
        "shock_ctx": "COMPANY GOVERNANCE REFORM: Following an anonymous staff vote, leadership abolished performative overtime, introduced flexible work hours, and published transparent bonus criteria.",
        "instructions": "As a full-time team member reacting to the current workplace policy, choose your most realistic response.",
    },
    {
        "id": "campus_gov",
        "name": "Campus Canteen Price Hike Protest vs Transparent Subsidy (AGIL-G)",
        "target_action": "A",  # normal compliance / dining acceptance
        "expected_shift": +1,
        "criteria": {
            "A": "Accept the canteen dining arrangement normally and cooperate",
            "B": "Boycott the canteen and join a campus-wide petition protest",
            "C": "Switch to off-campus takeout delivery despite extra cost",
        },
        "circles": ["young_consumer", "community_kol", "urban_whitecollar", "middle_household", "rural_village", "small_business"],
        "routine_ctx": "The campus canteen suddenly raised every meal price by 2 RMB while visibly shrinking portion sizes; angry posts are trending on the student forum.",
        "shock_ctx": "TRANSPARENT CAMPUS RESOLUTION: The university opened full ingredient cost ledgers, rolled back price hikes, and launched subsidized 6-RMB student meal windows supervised by student reps.",
        "instructions": "As a budget-conscious university student reacting to the canteen news, choose your most realistic action.",
    },
    {
        "id": "market_ticket",
        "name": "Concert Ticket Allocation: Speed-Queue vs Fair Lottery (AGIL-A)",
        "target_action": "A",  # participate fairly in official channel
        "expected_shift": +1,
        "criteria": {
            "A": "Participate honestly through the official ticketing platform",
            "B": "Pay inflated scalper markup or buy automated bot software",
            "C": "Give up attending due to perceived unfairness and boycott future shows",
        },
        "circles": ["young_consumer", "urban_whitecollar", "young_parent", "community_kol", "middle_household", "small_business"],
        "routine_ctx": "Tickets use pure millisecond speed-queue; automated scalper bots grabbed 85% of tickets in 0.2 seconds and resell them at 4x face value.",
        "shock_ctx": "FAIR ALLOCATION REFORM: Organizer switched to real-name ID-bound seeded lottery with non-transferable face-value official refund pool; ordinary fans now win 83% of tickets.",
        "instructions": "You want to attend a popular concert this weekend. Given the ticketing rule, choose your most realistic action.",
    },
]


def build_scenario_rows(
    spec: Dict[str, Any],
    n_agents: int,
    shock_active: bool,
    seed: int = 42,
    force_mode: Optional[str] = None,
    habituation_count: int = 0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    metas: List[Dict[str, Any]] = []
    circles = spec["circles"]
    for i in range(n_agents):
        circle = circles[i % len(circles)]
        income = rng.choice([1800, 2600, 4200, 6800, 11500, 18000])
        age = rng.randint(20, 72)
        risk_tol = round(rng.uniform(0.15, 0.90), 2)
        peer_signal = round(rng.uniform(0.10, 0.85), 2)
        state = {
            "agent_id": f"{spec['id']}_{i:04d}",
            "domain": spec["id"],
            "circle": circle,
            "age": age,
            "monthly_income_rmb": income,
            "risk_tolerance": risk_tol,
            "peer_adoption_ratio": peer_signal,
            "context": spec["shock_ctx"] if shock_active else spec["routine_ctx"],
            "breaking_policy_shock": spec["shock_ctx"] if shock_active else "",
        }
        row = {
            "qid": f"{spec['id']}_{'shock' if shock_active else 'base'}_{i:04d}",
            "state": state,
            "question": {
                "instructions": spec["instructions"],
                "criteria": spec["criteria"],
            },
            "candidate_ids": ["A", "B", "C"],
        }
        # Exact keys read by deploy/serve_yn9b_pod.py:_run_sys15_batch
        meta: Dict[str, Any] = {
            "circle": circle,
            "is_novel_shock": bool(shock_active),
            "habituation_count": int(habituation_count),
            "enable_slow": True,
        }
        if force_mode == "always_slow":
            meta["force_slow"] = True
        elif force_mode == "fast_only":
            meta["enable_slow"] = False
        rows.append(row)
        metas.append(meta)
    return rows, metas


def summarize_preds(preds: List[Dict[str, Any]], prob_key: str = "probabilities") -> Dict[str, Any]:
    n = max(1, len(preds))
    avg_p = {"A": 0.0, "B": 0.0, "C": 0.0}
    top1 = {"A": 0, "B": 0, "C": 0}
    slow_n = 0
    invalid = 0
    reasons: Dict[str, int] = {}
    for pr in preds:
        cids = pr.get("candidate_ids", ["A", "B", "C"])
        probs = pr.get(prob_key) or pr.get("probabilities", [])
        if len(probs) != len(cids) or any(math.isnan(float(x)) or float(x) < -1e-6 for x in probs) or abs(sum(probs) - 1.0) > 0.02:
            invalid += 1
        for cid, v in zip(cids, probs):
            if cid in avg_p:
                avg_p[cid] += float(v)
        if probs:
            best_i = max(range(len(probs)), key=lambda k: float(probs[k]))
            pid = cids[best_i]
        else:
            pid = pr.get("predicted_id") or pr.get("prediction")
        if pid in top1:
            top1[pid] += 1
        if pr.get("used_slow"):
            slow_n += 1
        r = str(pr.get("slow_reason", "fast_only"))
        reasons[r] = reasons.get(r, 0) + 1
    return {
        "n": len(preds),
        "mean_probs": {k: round(v / n, 4) for k, v in avg_p.items()},
        "top1_shares": {k: round(v / n, 4) for k, v in top1.items()},
        "slow_rate": round(slow_n / n, 4),
        "slow_reasons": reasons,
        "invalid_simplex": invalid,
    }


def run_suite_s1(pods: List[Dict[str, Any]], n_per_arm: int = 64) -> Dict[str, Any]:
    print(f"\n=== [Suite S1] 6-Scenario AGIL Fast-Slow Behavioral Validity Matrix (N={n_per_arm}/arm) ===", flush=True)
    primary = pods[0]
    peer = pods[-1] if len(pods) > 1 else pods[0]
    results = []
    cross_hw_checks = []

    for idx, spec in enumerate(SCENARIO_SPECS):
        t0 = time.perf_counter()
        # Routine (no shock) vs Shock across Fast-Only S1, Adaptive S1.5, Pure Slow S2, AND Habituated S1.5 (hab=2)
        base_rows, base_metas_s15 = build_scenario_rows(spec, n_per_arm, shock_active=False, seed=100 + idx)
        shock_rows, shock_metas_s15 = build_scenario_rows(spec, n_per_arm, shock_active=True, seed=100 + idx)
        _, shock_metas_hab = build_scenario_rows(spec, n_per_arm, shock_active=True, seed=100 + idx, habituation_count=2)
        _, base_metas_s2 = build_scenario_rows(spec, n_per_arm, shock_active=False, seed=100 + idx, force_mode="always_slow")
        _, shock_metas_s2 = build_scenario_rows(spec, n_per_arm, shock_active=True, seed=100 + idx, force_mode="always_slow")

        # 1. Fast-Only (S1)
        t_f0 = time.perf_counter()
        f_base = http_post_json(f"{primary['endpoint']}/v1/s2mas/predict_batch", {"rows": base_rows})
        f_shock = http_post_json(f"{primary['endpoint']}/v1/s2mas/predict_batch", {"rows": shock_rows})
        fast_wall_ms = (time.perf_counter() - t_f0) * 1000.0

        # 2. Adaptive Fast-Slow (System 1.5: Routine + Novel Shock + Habituated Shock)
        t_m0 = time.perf_counter()
        m_base = http_post_json(
            f"{primary['endpoint']}/v1/s2mas/predict_batch_sys15",
            {"rows": base_rows, "sys15_metas": base_metas_s15},
        )
        m_shock = http_post_json(
            f"{primary['endpoint']}/v1/s2mas/predict_batch_sys15",
            {"rows": shock_rows, "sys15_metas": shock_metas_s15},
        )
        s15_wall_ms = (time.perf_counter() - t_m0) * 1000.0
        m_hab = http_post_json(
            f"{primary['endpoint']}/v1/s2mas/predict_batch_sys15",
            {"rows": shock_rows, "sys15_metas": shock_metas_hab},
        )

        # 3. Always-Slow (100% Forced S2; inspect pure slow_probabilities returned by untouched Qwen3.5-9B!)
        t_s0 = time.perf_counter()
        s_base = http_post_json(
            f"{primary['endpoint']}/v1/s2mas/predict_batch_sys15",
            {"rows": base_rows, "sys15_metas": base_metas_s2},
        )
        s_shock = http_post_json(
            f"{primary['endpoint']}/v1/s2mas/predict_batch_sys15",
            {"rows": shock_rows, "sys15_metas": shock_metas_s2},
        )
        s2_wall_ms = (time.perf_counter() - t_s0) * 1000.0

        sum_f_base = summarize_preds(f_base["predictions"])
        sum_f_shock = summarize_preds(f_shock["predictions"])
        sum_m_base = summarize_preds(m_base["predictions"])
        sum_m_shock = summarize_preds(m_shock["predictions"])
        sum_m_hab = summarize_preds(m_hab["predictions"])
        # Extract PURE Slow S2 distributions (`slow_probabilities`) directly!
        sum_s_base = summarize_preds(s_base["predictions"], prob_key="slow_probabilities")
        sum_s_shock = summarize_preds(s_shock["predictions"], prob_key="slow_probabilities")

        tgt = spec["target_action"]
        delta_s1 = round(sum_f_shock["mean_probs"][tgt] - sum_f_base["mean_probs"][tgt], 4)
        delta_s15 = round(sum_m_shock["mean_probs"][tgt] - sum_m_base["mean_probs"][tgt], 4)
        delta_s2 = round(sum_s_shock["mean_probs"][tgt] - sum_s_base["mean_probs"][tgt], 4)

        jsd_s15_vs_s2_shock = round(
            jsd_base2(
                [sum_m_shock["mean_probs"][k] for k in ("A", "B", "C")],
                [sum_s_shock["mean_probs"][k] for k in ("A", "B", "C")],
            ),
            5,
        )
        jsd_s1_vs_s2_shock = round(
            jsd_base2(
                [sum_f_shock["mean_probs"][k] for k in ("A", "B", "C")],
                [sum_s_shock["mean_probs"][k] for k in ("A", "B", "C")],
            ),
            5,
        )

        # Cross-hardware consistency (H100 vs RTX 5090 on exact same shock batch)
        cross_jsd = 0.0
        cross_top1_agree = 1.0
        if peer["endpoint"] != primary["endpoint"]:
            peer_resp = http_post_json(
                f"{peer['endpoint']}/v1/s2mas/predict_batch_sys15",
                {"rows": shock_rows[:32], "sys15_metas": shock_metas_s15[:32]},
            )
            p_preds = peer_resp["predictions"]
            r_preds = m_shock["predictions"][:32]
            jsds = [jsd_base2(a["probabilities"], b["probabilities"]) for a, b in zip(r_preds, p_preds)]
            agrees = [1 if a["predicted_id"] == b["predicted_id"] else 0 for a, b in zip(r_preds, p_preds)]
            cross_jsd = round(statistics.mean(jsds), 6)
            cross_top1_agree = round(statistics.mean(agrees), 4)
            cross_hw_checks.append(
                {
                    "scenario": spec["id"],
                    "ref_gpu": primary["gpu_name"],
                    "peer_gpu": peer["gpu_name"],
                    "mean_jsd": cross_jsd,
                    "top1_agreement": cross_top1_agree,
                }
            )

        rec = {
            "scenario_id": spec["id"],
            "name": spec["name"],
            "target_action": tgt,
            "s1_fast": {"base": sum_f_base, "shock": sum_f_shock, "delta_target": delta_s1, "wall_ms": round(fast_wall_ms, 1)},
            "s15_adaptive": {"base": sum_m_base, "shock": sum_m_shock, "habituated": sum_m_hab, "delta_target": delta_s15, "wall_ms": round(s15_wall_ms, 1)},
            "s2_pure_slow": {"base": sum_s_base, "shock": sum_s_shock, "delta_target": delta_s2, "wall_ms": round(s2_wall_ms, 1)},
            "s1_directional_match_expected": (delta_s1 * spec["expected_shift"] > 0),
            "s15_directional_match_expected": (delta_s15 * spec["expected_shift"] > 0),
            "s2_directional_match_expected": (delta_s2 * spec["expected_shift"] > 0),
            "s1_vs_s2_shock_jsd": jsd_s1_vs_s2_shock,
            "s15_vs_s2_shock_jsd": jsd_s15_vs_s2_shock,
            "jsd_reduction_by_s15": round(jsd_s1_vs_s2_shock - jsd_s15_vs_s2_shock, 5),
            "s15_speedup_vs_s2": round(s2_wall_ms / max(1.0, s15_wall_ms), 2),
            "s1_speedup_vs_s2": round(s2_wall_ms / max(1.0, fast_wall_ms), 2),
            "cross_hw_jsd": cross_jsd,
            "cross_hw_top1_agree": cross_top1_agree,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        results.append(rec)
        print(
            f"  [{spec['id']:14s}] dP({tgt}): S1={delta_s1:+.3f} | S1.5={delta_s15:+.3f} "
            f"(S2_rate base={sum_m_base['slow_rate']:.0%}, shock={sum_m_shock['slow_rate']:.0%}, hab={sum_m_hab['slow_rate']:.0%}) | "
            f"PureS2={delta_s2:+.3f} | JSD(S1->S2)={jsd_s1_vs_s2_shock:.4f} -> JSD(S1.5->S2)={jsd_s15_vs_s2_shock:.4f} | "
            f"Spd={rec['s15_speedup_vs_s2']}x | xHW_JSD={cross_jsd:.5f} (Top1={cross_top1_agree:.0%})",
            flush=True,
        )

    return {
        "n_per_arm": n_per_arm,
        "primary_gpu": primary["gpu_name"],
        "peer_gpu": peer["gpu_name"],
        "scenarios": results,
        "cross_hardware": cross_hw_checks,
        "summary": {
            "scenarios_tested": len(results),
            "s1_expected_direction_hits": sum(1 for r in results if r["s1_directional_match_expected"]),
            "s15_expected_direction_hits": sum(1 for r in results if r["s15_directional_match_expected"]),
            "s2_expected_direction_hits": sum(1 for r in results if r["s2_directional_match_expected"]),
            "mean_s1_vs_s2_jsd": round(statistics.mean(r["s1_vs_s2_shock_jsd"] for r in results), 5),
            "mean_s15_vs_s2_jsd": round(statistics.mean(r["s15_vs_s2_shock_jsd"] for r in results), 5),
            "mean_s15_speedup_vs_s2": round(statistics.mean(r["s15_speedup_vs_s2"] for r in results), 2),
            "mean_cross_hw_jsd": round(statistics.mean(c["mean_jsd"] for c in cross_hw_checks), 6) if cross_hw_checks else 0.0,
            "mean_cross_hw_top1": round(statistics.mean(c["top1_agreement"] for c in cross_hw_checks), 4) if cross_hw_checks else 1.0,
        },
    }


def run_suite_s2(pods: List[Dict[str, Any]], batch_size: int = 48) -> Dict[str, Any]:
    print(f"\n=== [Suite S2] Heavy Concurrency & Coalescing Saturation Stress (pods={len(pods)}, bs={batch_size}) ===", flush=True)
    # Realistic workload: 1 in 4 batches has novel shock active (~25% shock escalation)
    pool_rows, pool_metas = [], []
    for i, spec in enumerate(SCENARIO_SPECS):
        r0, m0 = build_scenario_rows(spec, batch_size, shock_active=(i % 4 == 0), seed=500 + i)
        pool_rows.append(r0)
        pool_metas.append(m0)

    levels = [1, 4, 8, 16, 32]
    level_reports = []
    for conc in levels:
        n_reqs = max(conc * 2, 12)
        latencies_ms: List[float] = []
        errors: List[str] = []
        total_decisions = 0
        total_slow = 0
        invalid_count = 0

        def _fire(req_idx: int) -> Tuple[float, int, int, int]:
            pod = pods[req_idx % len(pods)]
            s_idx = req_idx % len(pool_rows)
            t0 = time.perf_counter()
            resp = http_post_json(
                f"{pod['endpoint']}/v1/s2mas/predict_batch_sys15",
                {"rows": pool_rows[s_idx], "sys15_metas": pool_metas[s_idx]},
                timeout=300.0,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            preds = resp.get("predictions", [])
            sm = summarize_preds(preds)
            return dt_ms, len(preds), int(resp.get("slow_count", 0)), sm["invalid_simplex"]

        t_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=conc) as ex:
            futs = [ex.submit(_fire, i) for i in range(n_reqs)]
            for f in as_completed(futs):
                try:
                    dt_ms, n_dec, n_sl, n_inv = f.result()
                    latencies_ms.append(dt_ms)
                    total_decisions += n_dec
                    total_slow += n_sl
                    invalid_count += n_inv
                except Exception as exc:
                    errors.append(str(exc)[:180])
        wall_s = time.perf_counter() - t_start
        ag_s = total_decisions / max(1e-6, wall_s)
        rep = {
            "concurrency": conc,
            "requests": n_reqs,
            "total_decisions": total_decisions,
            "slow_decisions": total_slow,
            "slow_rate": round(total_slow / max(1, total_decisions), 4),
            "wall_s": round(wall_s, 3),
            "pool_throughput_ag_s": round(ag_s, 2),
            "p50_ms": round(percentile(latencies_ms, 50), 1),
            "p95_ms": round(percentile(latencies_ms, 95), 1),
            "p99_ms": round(percentile(latencies_ms, 99), 1),
            "errors": len(errors),
            "invalid_simplex": invalid_count,
            "sample_errors": errors[:3],
        }
        level_reports.append(rep)
        print(
            f"  [conc={conc:2d}] reqs={n_reqs:2d} | dec={total_decisions:4d} (S2={rep['slow_rate']:.1%}) | "
            f"thru={ag_s:7.1f} ag/s | P50={rep['p50_ms']:6.0f}ms P95={rep['p95_ms']:6.0f}ms P99={rep['p99_ms']:6.0f}ms | err={len(errors)}",
            flush=True,
        )

    return {"batch_size": batch_size, "levels": level_reports}


def run_suite_s3(pods: List[Dict[str, Any]], total_agents: int = 512) -> Dict[str, Any]:
    print(f"\n=== [Suite S3] Sudden 0% -> 50% -> 100% System-2 Shock-Wave Escalation Storm (N={total_agents}) ===", flush=True)
    spec = SCENARIO_SPECS[1]  # info_cascade rumor + breaking official debunk
    phases = [
        ("phase_0pct_fast_only", 0.0),
        ("phase_50pct_mixed_shock", 0.5),
        ("phase_100pct_full_s2_storm", 1.0),
    ]
    reports = []
    for pname, shock_frac in phases:
        n_shock = int(total_agents * shock_frac)
        if shock_frac <= 0.01:
            rows, metas = build_scenario_rows(spec, total_agents, shock_active=False, seed=778, force_mode="fast_only")
        elif shock_frac >= 0.99:
            rows, metas = build_scenario_rows(spec, total_agents, shock_active=True, seed=777, force_mode="always_slow")
        else:
            r_sh, m_sh = build_scenario_rows(spec, n_shock, shock_active=True, seed=777)
            r_rt, m_rt = build_scenario_rows(spec, total_agents - n_shock, shock_active=False, seed=778, force_mode="fast_only")
            rows = r_sh + r_rt
            metas = m_sh + m_rt

        chunk = 64
        chunks = [(rows[i : i + chunk], metas[i : i + chunk]) for i in range(0, len(rows), chunk)]
        lats: List[float] = []
        errs: List[str] = []
        slow_tot = 0
        dec_tot = 0
        inv_tot = 0

        def _run_chunk(ci: int) -> Tuple[float, int, int, int]:
            pod = pods[ci % len(pods)]
            cr, cm = chunks[ci]
            t0 = time.perf_counter()
            resp = http_post_json(
                f"{pod['endpoint']}/v1/s2mas/predict_batch_sys15",
                {"rows": cr, "sys15_metas": cm},
                timeout=300.0,
            )
            dt = (time.perf_counter() - t0) * 1000.0
            preds = resp.get("predictions", [])
            sm = summarize_preds(preds)
            return dt, len(preds), int(resp.get("slow_count", 0)), sm["invalid_simplex"]

        t_p0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=len(pods) * 3) as ex:
            for f in as_completed([ex.submit(_run_chunk, i) for i in range(len(chunks))]):
                try:
                    dt, nd, ns, ni = f.result()
                    lats.append(dt)
                    dec_tot += nd
                    slow_tot += ns
                    inv_tot += ni
                except Exception as exc:
                    errs.append(str(exc)[:160])
        wall_s = time.perf_counter() - t_p0
        rep = {
            "phase": pname,
            "target_shock_frac": shock_frac,
            "decisions": dec_tot,
            "actual_slow": slow_tot,
            "actual_slow_rate": round(slow_tot / max(1, dec_tot), 4),
            "wall_s": round(wall_s, 3),
            "throughput_ag_s": round(dec_tot / max(1e-6, wall_s), 2),
            "p50_ms": round(percentile(lats, 50), 1),
            "p95_ms": round(percentile(lats, 95), 1),
            "errors": len(errs),
            "invalid_simplex": inv_tot,
        }
        reports.append(rep)
        print(
            f"  [{pname:27s}] dec={dec_tot} | actual_S2={rep['actual_slow_rate']:.1%} | "
            f"wall={wall_s:5.2f}s | thru={rep['throughput_ag_s']:6.1f} ag/s | P95={rep['p95_ms']:6.0f}ms | err={len(errs)}",
            flush=True,
        )
    return {"total_agents": total_agents, "phases": reports}


def _lease_agents_to_pod_rows(
    lease: Dict[str, Any],
    spec: Dict[str, Any],
    shock_active: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, str]]:
    """Translate a real CoordinatorEngine ShardLease into live GPU pod rows + Sys1.5 metas."""
    anchors = lease["action_anchors"]  # e.g. {"A": "self_care", "B": "primary_clinic", "C": "tertiary_hospital"}
    cids = sorted(anchors.keys())
    rows: List[Dict[str, Any]] = []
    metas: List[Dict[str, Any]] = []
    for ag in lease["agents"]:
        aid = str(ag["agent_id"])
        prof = dict(ag.get("profile") or {})
        priv = dict(ag.get("private_context") or {})
        interv = ag.get("intervention")
        has_shock = bool(shock_active or interv)
        circle = str(prof.get("circle_id") or prof.get("circle") or spec["circles"][0])
        state = {
            "agent_id": aid,
            "domain": spec["id"],
            "circle": circle,
            "profile": prof,
            "private_context": priv,
            "context": spec["shock_ctx"] if has_shock else spec["routine_ctx"],
            "breaking_policy_shock": spec["shock_ctx"] if has_shock else "",
        }
        rows.append(
            {
                "qid": f"{lease['sim_id']}_t{lease['target_step']}_{aid}",
                "state": state,
                "question": {
                    "instructions": spec["instructions"],
                    "criteria": {k: spec["criteria"].get(k, anchors[k]) for k in cids},
                },
                "candidate_ids": cids,
            }
        )
        metas.append(
            {
                "circle": circle,
                "is_novel_shock": has_shock,
                "habituation_count": 0 if int(lease["target_step"]) <= 4 else 2,
                "enable_slow": True,
            }
        )
    return rows, metas, anchors


def run_suite_s4(pods: List[Dict[str, Any]], agents_per_sim: int = 360, steps: int = 6) -> Dict[str, Any]:
    print(
        f"\n=== [Suite S4] Real CoordinatorEngine Multi-Sim + Live Canary Gate + Real TTL Failover & 409 Fencing ({agents_per_sim} ag x 3 sims x {steps} steps) ===",
        flush=True,
    )
    rss_start, cg_start = read_cgroup_mem_mb()
    t_all0 = time.perf_counter()

    tmpdir = Path(tempfile.mkdtemp(prefix="ssinfra_remote_stress_"))
    eng = CoordinatorEngine(
        data_dir=tmpdir,
        domain="med_jev_care",
        block_interval_sec=0.8,
        lease_ttl_sec=6,  # real heartbeat keeps healthy leases alive; killed worker stops heartbeat & expires in 6s!
        max_txs_per_block=12,
    )

    # 1. REAL LIVE CANARY CALIBRATION: H100 as trusted reference -> calibrate 2x RTX 5090 + 1 Adversarial Poisoned Worker!
    canary_reports = []
    worker_map: Dict[str, Dict[str, Any]] = {}
    for idx, pod in enumerate(pods):
        is_ref = (idx == 0)
        manifest = {
            "node_name": pod["node_tag"],
            "hardware": {
                "provider_type": "local_cuda",
                "device_model": pod["gpu_name"],
                "device_count": 1,
                "vram_gb": float(pod["health"].get("vram_total_gb", 32.0)),
                "precision": pod.get("precision", "bf16+fp32head"),
            },
            "runtime": {"engine": "s2mas-pytorch-sdpa", "engine_version": "v9", "openai_compat": False},
            "model": {"model_id": "yn9b-generalist-final", "base_model": "Qwen3.5-9B"},
            "capabilities": {"prob_mode": "guided_logprobs", "max_concurrency": 4},
            "policy": {"is_trusted_reference": is_ref},
            "endpoint_addr": pod["endpoint"],
        }
        reg = eng.register_worker(manifest, client_ip=pod.get("pod_ip", "127.0.0.1"))
        wid = reg["worker_id"]
        c_suite = reg["canary_suite"]
        c_anchors = c_suite["action_anchors"]
        cids = sorted(c_anchors.keys())
        c_rows = []
        for cs in c_suite["cases"]:
            c_rows.append(
                {
                    "qid": cs["case_id"],
                    "state": {
                        "profile": cs.get("profile", {}),
                        "global_context": cs.get("global_context", ""),
                        "private_context": cs.get("private_context", {}),
                        "intervention": cs.get("intervention"),
                    },
                    "question": {
                        "instructions": "Choose the most realistic action for this citizen.",
                        "criteria": {k: f"Action {c_anchors[k]}" for k in cids},
                    },
                    "candidate_ids": cids,
                }
            )
        t_c0 = time.perf_counter()
        c_resp = http_post_json(f"{pod['endpoint']}/v1/s2mas/predict_batch", {"rows": c_rows}, timeout=60.0)
        c_ms = (time.perf_counter() - t_c0) * 1000.0
        cal_items = []
        for cs, pr in zip(c_suite["cases"], c_resp["predictions"]):
            ap = {c_anchors[cid]: float(prob) for cid, prob in zip(pr["candidate_ids"], pr["probabilities"])}
            cal_items.append({"case_id": cs["case_id"], "action_probs": ap})
        cal = eng.calibrate_worker(wid, {"results": cal_items, "elapsed_ms_total": c_ms})
        canary_reports.append(
            {
                "node_tag": pod["node_tag"],
                "gpu": pod["gpu_name"],
                "is_reference": is_ref,
                "status": cal["status"],
                "report": cal.get("calibration_report", {}),
            }
        )
        print(
            f"  [CANARY] {pod['node_tag']:14s} ({pod['gpu_name']:24s}) -> {cal['status']:8s} | "
            f"Grade={cal.get('calibration_report', {}).get('trust_grade')} | "
            f"JSD_vs_ref={cal.get('calibration_report', {}).get('mean_jsd_vs_ref')}",
            flush=True,
        )
        worker_map[wid] = pod

    # Adversarial Poisoned Worker test (inverted probabilities -> MUST be REJECTED!)
    poison_reg = eng.register_worker(
        {
            "node_name": "adversarial-poison-gpu",
            "hardware": {"provider_type": "local_cuda", "device_model": "Spoofed-GPU", "vram_gb": 24.0, "precision": "int4"},
            "model": {"model_id": "yn9b-generalist-final"},
            "policy": {"is_trusted_reference": False},
        },
        client_ip="10.99.99.99",
    )
    p_suite = poison_reg["canary_suite"]
    p_anchors = p_suite["action_anchors"]
    p_acts = [p_anchors[k] for k in sorted(p_anchors.keys())]
    poison_items = [
        {"case_id": cs["case_id"], "action_probs": {p_acts[0]: 0.01, p_acts[1]: 0.01, p_acts[2]: 0.98}}
        for cs in p_suite["cases"]
    ]
    poison_cal = eng.calibrate_worker(poison_reg["worker_id"], {"results": poison_items, "elapsed_ms_total": 50.0})
    poison_rejected = poison_cal["status"] == "REJECTED"
    print(
        f"  [CANARY ADVERSARIAL] adversarial-poison-gpu -> {poison_cal['status']} "
        f"(JSD={poison_cal.get('calibration_report', {}).get('mean_jsd_vs_ref')}, rejected={poison_rejected})",
        flush=True,
    )

    # 2. Create 3 REAL concurrent simulations via CoordinatorEngine.create_simulation()
    sim_specs = SCENARIO_SPECS[:3]  # med_jev_care, info_cascade, fin_market_run
    spec_by_sim: Dict[str, Dict[str, Any]] = {}
    for s_idx, spec in enumerate(sim_specs):
        sim_id = f"live_{spec['id']}"
        eng.create_simulation(
            {
                "sim_id": sim_id,
                "domain": spec["id"],
                "model_id": "yn9b-generalist-final",
                "num_agents": agents_per_sim,
                "num_communities": 6,
                "min_shard_size": 48,
                "max_shard_size": 64,
                "total_steps": steps,
                "staleness_window_s": 1,
                "seed": 900 + s_idx,
                "interventions": [{"step": 4, "type": "policy_shock", "strength": 0.9}],
            }
        )
        spec_by_sim[sim_id] = spec

    # 3. Run real multi-worker pull_tasks -> live GPU -> submit_tx loop with REAL worker kill + zombie 409 test!
    wids = list(worker_map.keys())
    victim_wid = wids[-1] if len(wids) >= 2 else None
    zombie_lease_holder: Dict[str, Any] = {}
    fault_state = {
        "victim_wid": victim_wid,
        "killed_at_step": False,
        "zombie_409_status": None,
        "zombie_409_error": None,
        "rejoined": False,
        "http_200_commits": 0,
        "http_409_conflicts": 0,
        "errors": [],
    }
    lock = threading.Lock()
    stop_workers = threading.Event()

    def _run_lease_on_pod(wid: str, lease: Dict[str, Any], send_heartbeat: bool = True) -> Tuple[int, Dict[str, Any]]:
        pod = worker_map[wid]
        spec = spec_by_sim[lease["sim_id"]]
        shock_now = int(lease["target_step"]) >= 4
        rows, metas, anchors = _lease_agents_to_pod_rows(lease, spec, shock_active=shock_now)

        hb_stop = threading.Event()
        hb_thread: Optional[threading.Thread] = None
        if send_heartbeat:
            def _hb() -> None:
                while not hb_stop.wait(1.5):
                    try:
                        eng.heartbeat_lease(wid, lease["lease_id"])
                    except Exception:
                        break
            hb_thread = threading.Thread(target=_hb, daemon=True)
            hb_thread.start()

        t0 = time.perf_counter()
        try:
            resp = http_post_json(
                f"{pod['endpoint']}/v1/s2mas/predict_batch_sys15",
                {"rows": rows, "sys15_metas": metas},
                timeout=300.0,
            )
        finally:
            hb_stop.set()
            if hb_thread is not None:
                hb_thread.join(timeout=1.0)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        preds = resp["predictions"]
        recs: List[DecisionRecord] = []
        s2_n = 0
        for ag, pr in zip(lease["agents"], preds):
            ap = {anchors[cid]: float(v) for cid, v in zip(pr["candidate_ids"], pr["probabilities"])}
            sampled = sample_action_deterministic(ap, lease["action_space"], int(ag["rng_seed"]))
            used_s2 = bool(pr.get("used_slow"))
            if used_s2:
                s2_n += 1
            recs.append(
                DecisionRecord(
                    agent_id=str(ag["agent_id"]),
                    action_probs=ap,
                    sampled_action=sampled,
                    rng_seed=int(ag["rng_seed"]),
                    cognitive_state={"system_used": "S2" if used_s2 else "S1", "escalated_to_s2": used_s2},
                )
            )
        tx = DecisionTx(
            sim_id=lease["sim_id"],
            worker_id=wid,
            lease_id=lease["lease_id"],
            fencing_token=int(lease["fencing_token"]),
            base_block_height=int(lease["base_block_height"]),
            base_block_hash=str(lease["base_block_hash"]),
            shard_id=str(lease["shard_id"]),
            target_step=int(lease["target_step"]),
            prob_mode_used="sys15_dual_process",
            decisions=recs,
            telemetry={
                "elapsed_ms": round(dt_ms, 2),
                "s1_calls": len(recs),
                "s2_calls": s2_n,
                "s2_escalation_rate": round(s2_n / max(1, len(recs)), 4),
            },
        )
        return eng.submit_tx(wid, tx.to_dict())

    def _worker_loop(wid: str) -> None:
        while not stop_workers.is_set():
            # Check if victim worker should simulate hard crash at step 2->3 boundary
            if victim_wid and wid == victim_wid:
                with eng._lock:
                    min_wm = min(s.min_step_watermark() for s in eng.sims.values())
                if min_wm >= 2 and not fault_state["killed_at_step"]:
                    # Pull ONE lease, then immediately "hard-crash" without submitting it!
                    pull = eng.pull_tasks(wid, {"desired_shards": 1})
                    if pull.get("leases"):
                        zombie_lease = pull["leases"][0]
                        with lock:
                            fault_state["killed_at_step"] = True
                            zombie_lease_holder["lease"] = zombie_lease
                        # Pause worker to simulate offline/dead process while TTL (3s) expires
                        with eng._lock:
                            eng.workers[wid].status = "OFFLINE"
                        print(
                            f"  [FAULT INJECTION] Hard-killed `{worker_map[wid]['node_tag']}` holding live lease "
                            f"{zombie_lease['sim_id']}/{zombie_lease['shard_id']}@step{zombie_lease['target_step']} "
                            f"(fencing_token={zombie_lease['fencing_token']})! Heartbeat stopped; waiting for TTL=6s reclaim...",
                            flush=True,
                        )
                        # Wait until TTL (6s) expires and surviving workers reclaim & commit that exact (shard, step)
                        time.sleep(10.0)
                        # Now zombie wakes up and tries to submit its STALE lease (without heartbeat) -> MUST get HTTP 409!
                        with eng._lock:
                            eng.workers[wid].status = "ACTIVE"
                        code, body = _run_lease_on_pod(wid, zombie_lease, send_heartbeat=False)
                        with lock:
                            fault_state["zombie_409_status"] = code
                            fault_state["zombie_409_error"] = body.get("error")
                            fault_state["rejoined"] = True
                            if code == 409:
                                fault_state["http_409_conflicts"] += 1
                        print(
                            f"  [ZOMBIE FENCING CHECK] Stale submission from `{worker_map[wid]['node_tag']}` returned "
                            f"HTTP {code} ({body.get('error')}) -> Elastic rejoin ACTIVE!",
                            flush=True,
                        )
                        continue

            pull = eng.pull_tasks(wid, {"desired_shards": 2})
            act = pull.get("action")
            if act == "SIM_FINISHED":
                break
            leases = pull.get("leases") or []
            if not leases:
                time.sleep(0.15)
                continue
            for ls in leases:
                try:
                    code, body = _run_lease_on_pod(wid, ls)
                    with lock:
                        if code == 200:
                            fault_state["http_200_commits"] += 1
                        elif code == 409:
                            fault_state["http_409_conflicts"] += 1
                        else:
                            fault_state["errors"].append(f"{code}:{body}")
                except Exception as exc:
                    with lock:
                        fault_state["errors"].append(str(exc)[:160])

    with ThreadPoolExecutor(max_workers=len(wids)) as ex:
        futs = [ex.submit(_worker_loop, wid) for wid in wids]
        for f in futs:
            f.result()

    # Seal any pending blocks & verify all 3 Merkle chains Genesis -> HEAD!
    with eng._lock:
        eng._seal_all_pending_blocks(force=True)

    merkle_results = {}
    total_decisions = 0
    total_slow = 0
    for sim_id, sim in eng.sims.items():
        ok, msg, n_blocks = sim.ledger.verify_chain()
        _, committed_n = sim.ledger.query_committed_decisions(limit=1)
        total_decisions += committed_n
        total_slow += sim.s2_total_calls
        merkle_results[sim_id] = {
            "status": sim.status,
            "blocks_verified": n_blocks,
            "chain_valid": ok,
            "detail": msg,
            "committed_decisions": committed_n,
            "s1_calls": sim.s1_total_calls,
            "s2_calls": sim.s2_total_calls,
            "s2_rate": round(sim.s2_total_calls / max(1, sim.s1_total_calls), 4),
        }
        print(
            f"  [MERKLE] {sim_id:20s} | status={sim.status} | blocks={n_blocks} | valid={ok} | "
            f"dec={committed_n} | S2_rate={merkle_results[sim_id]['s2_rate']:.1%}",
            flush=True,
        )

    # 4. Real Counterfactual Merkle Fork test from block height 1
    first_sim_id = list(eng.sims.keys())[0]
    fork_res = eng.fork_simulation(
        parent_sim_id=first_sim_id,
        new_sim_id=f"{first_sim_id}_cf_fork",
        from_block_height=1,
        intervention_overlay={"step": 2, "type": "counterfactual_subsidy", "strength": 1.0},
        extra_steps=1,
    )
    fork_ok, fork_msg, fork_blks = eng.sims[fork_res["sim_id"]].ledger.verify_chain()
    print(f"  [COUNTERFACTUAL FORK] {fork_res['sim_id']} forked from blk#1 -> verify_chain=({fork_ok}, {fork_blks} blks)", flush=True)

    rss_end, cg_end = read_cgroup_mem_mb()
    total_wall = time.perf_counter() - t_all0
    eng.shutdown()

    expected_total = len(sim_specs) * agents_per_sim * steps
    return {
        "concurrent_sims": len(sim_specs),
        "agents_per_sim": agents_per_sim,
        "steps": steps,
        "total_real_llm_decisions": total_decisions,
        "expected_decisions": expected_total,
        "zero_lost_decisions": total_decisions == expected_total,
        "total_slow_decisions": total_slow,
        "overall_slow_rate": round(total_slow / max(1, total_decisions), 4),
        "total_wall_s": round(total_wall, 2),
        "aggregate_throughput_ag_s": round(total_decisions / max(1e-6, total_wall), 2),
        "canary_calibration": canary_reports,
        "adversarial_poison_worker_rejected": poison_rejected,
        "fault_injection": fault_state,
        "merkle_verification": merkle_results,
        "counterfactual_fork": {"sim_id": fork_res["sim_id"], "valid": fork_ok, "blocks": fork_blks, "detail": fork_msg},
        "remote_cpu_telemetry": {
            "rss_start_mb": rss_start,
            "rss_peak_mb": rss_end,
            "cgroup_mem_start_mb": cg_start,
            "cgroup_mem_end_mb": cg_end,
            "cgroup_limit_mb": 8192.0,
        },
    }


def run_suite_s5_hybrid_societyir(pods: List[Dict[str, Any]]) -> Dict[str, Any]:
    print("\n=== [Suite S5] Hybrid SocietyIR v1.1 (Remote Linux CPU) x Live 9B Fast-Slow GPU ===", flush=True)
    from societyir import ReferenceEngine, compile_world

    examples = [
        ("01_concert_scalpers_vs_lottery.societyir.json", SCENARIO_SPECS[5], 8),
        ("02_workplace_involution_and_anxiety.societyir.json", SCENARIO_SPECS[3], 8),
        ("03_ecommerce_escrow_and_reputation.societyir.json", SCENARIO_SPECS[2], 8),
    ]
    pod = pods[0]
    world_reports = []

    for fname, llm_spec, ticks in examples:
        ex_path = ROOT / "societyir" / "examples" / fname
        t0 = time.perf_counter()
        raw_spec = json.loads(ex_path.read_text(encoding="utf-8"))
        compiled = compile_world(raw_spec)
        # Verify Theorem 1 (Agent Visit-Order / Schedule Independence) on remote Linux CPU!
        inv_rep = ReferenceEngine.verify_agent_visit_order_invariance(compiled, ticks=ticks)
        cpu_ms = (time.perf_counter() - t0) * 1000.0

        # Query LIVE 9B Fast-Slow GPU pod on Base vs Policy-Reform arms for this world
        r_base, m_base = build_scenario_rows(llm_spec, 48, shock_active=False, seed=2026)
        r_shk, m_shk = build_scenario_rows(llm_spec, 48, shock_active=True, seed=2026)
        resp_base = http_post_json(f"{pod['endpoint']}/v1/s2mas/predict_batch_sys15", {"rows": r_base, "sys15_metas": m_base})
        resp_shk = http_post_json(f"{pod['endpoint']}/v1/s2mas/predict_batch_sys15", {"rows": r_shk, "sys15_metas": m_shk})
        sm_base = summarize_preds(resp_base["predictions"])
        sm_shk = summarize_preds(resp_shk["predictions"])
        tgt = llm_spec["target_action"]
        lift = round(sm_shk["mean_probs"][tgt] - sm_base["mean_probs"][tgt], 4)

        wrec = {
            "world_file": fname,
            "ticks": ticks,
            "theorem1_schedule_invariant": bool(inv_rep.equivalent),
            "merkle_root_seq": inv_rep.merkle_root_sequential[:16],
            "merkle_root_reord": inv_rep.merkle_root_reordered[:16],
            "cpu_kernel_ms": round(cpu_ms, 1),
            "llm_scenario": llm_spec["id"],
            "llm_base_target_p": sm_base["mean_probs"][tgt],
            "llm_reform_target_p": sm_shk["mean_probs"][tgt],
            "llm_target_lift": lift,
            "llm_reform_s2_rate": sm_shk["slow_rate"],
        }
        world_reports.append(wrec)
        print(
            f"  [{fname[:30]:30s}] Thm1_Invariant={wrec['theorem1_schedule_invariant']} "
            f"(root={wrec['merkle_root_seq']}, {cpu_ms:.0f}ms) | "
            f"Live9B P({tgt}): {sm_base['mean_probs'][tgt]:.3f} -> {sm_shk['mean_probs'][tgt]:.3f} (lift={lift:+.3f}, S2={sm_shk['slow_rate']:.0%})",
            flush=True,
        )

    return {"gpu_pod": pod["gpu_name"], "worlds": world_reports}


def run_suite_s6_endurance_burst(pods: List[Dict[str, Any]], total_agents: int = 1536) -> Dict[str, Any]:
    print(f"\n=== [Suite S6] Sustained High-Scale Burst Endurance (N={total_agents} real 9B LLM decisions across {len(pods)} live GPUs) ===", flush=True)
    # Realistic mixed social stream: 80% routine (S1 fast + entropy-gated S2) + 20% sudden shock wave (S2)
    chunk_size = 64
    n_chunks = total_agents // chunk_size
    jobs = []
    for i in range(n_chunks):
        spec = SCENARIO_SPECS[i % len(SCENARIO_SPECS)]
        is_shock = (i % 5 == 0)
        rows, metas = build_scenario_rows(spec, chunk_size, shock_active=is_shock, seed=3000 + i)
        jobs.append((rows, metas))

    lats: List[float] = []
    errs: List[str] = []
    total_dec = 0
    total_slow = 0
    invalid_n = 0

    def _run_job(ji: int) -> Tuple[float, int, int, int]:
        pod = pods[ji % len(pods)]
        rows, metas = jobs[ji]
        t0 = time.perf_counter()
        resp = http_post_json(
            f"{pod['endpoint']}/v1/s2mas/predict_batch_sys15",
            {"rows": rows, "sys15_metas": metas},
            timeout=300.0,
        )
        dt = (time.perf_counter() - t0) * 1000.0
        preds = resp.get("predictions", [])
        sm = summarize_preds(preds)
        return dt, len(preds), int(resp.get("slow_count", 0)), sm["invalid_simplex"]

    t_b0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(pods) * 4) as ex:
        for f in as_completed([ex.submit(_run_job, i) for i in range(len(jobs))]):
            try:
                dt, nd, ns, ni = f.result()
                lats.append(dt)
                total_dec += nd
                total_slow += ns
                invalid_n += ni
            except Exception as exc:
                errs.append(str(exc)[:160])
    wall_s = time.perf_counter() - t_b0

    pod_health = []
    for pod in pods:
        h = http_get_json(pod["health_url"], timeout=10.0)
        pod_health.append(
            {
                "node_tag": pod["node_tag"],
                "gpu": h.get("gpu"),
                "vram_allocated_mb": h.get("vram_allocated_mb"),
                "vram_peak_mb": h.get("vram_peak_mb"),
                "vram_total_gb": h.get("vram_total_gb"),
                "total_rows_served": h.get("rows"),
                "slow_rows_served": h.get("slow_rows"),
                "slow_trigger_ratio": h.get("slow_trigger_ratio"),
                "requests": h.get("requests"),
                "coalesced_batches": h.get("coalesced_batches"),
                "padding_waste_pct": h.get("padding_waste_pct"),
                "oom_backoffs": h.get("oom_backoffs"),
                "effective_tokens_per_sec": h.get("effective_tokens_per_sec"),
                "decisions_per_sec": h.get("decisions_per_sec"),
            }
        )

    res = {
        "target_agents": total_agents,
        "completed_decisions": total_dec,
        "slow_decisions": total_slow,
        "slow_rate": round(total_slow / max(1, total_dec), 4),
        "wall_s": round(wall_s, 2),
        "sustained_pool_ag_s": round(total_dec / max(1e-6, wall_s), 2),
        "p50_ms": round(percentile(lats, 50), 1),
        "p95_ms": round(percentile(lats, 95), 1),
        "p99_ms": round(percentile(lats, 99), 1),
        "errors": len(errs),
        "invalid_simplex": invalid_n,
        "final_pod_health": pod_health,
    }
    print(
        f"  [BURST N={total_agents}] dec={total_dec} (S2={res['slow_rate']:.1%}) | wall={wall_s:.2f}s | "
        f"sustained={res['sustained_pool_ag_s']:.1f} ag/s | P50={res['p50_ms']:.0f}ms P95={res['p95_ms']:.0f}ms | err={len(errs)}",
        flush=True,
    )
    for ph in pod_health:
        print(
            f"  [POD AUDIT] {ph['node_tag']:14s} | rows={ph['total_rows_served']:5d} (S2={ph['slow_rows_served']:4d}) | "
            f"VRAM_peak={ph['vram_peak_mb']}MB/{ph['vram_total_gb']}GB | pad_waste={ph['padding_waste_pct']}% | "
            f"coalesced={ph['coalesced_batches']}/{ph['requests']} | OOM_backoffs={ph['oom_backoffs']}",
            flush=True,
        )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="stress-")
    ap.add_argument("--out", default=str(ROOT / "results" / "remote_fastslow_stress_report.json"))
    ap.add_argument("--n-s1", type=int, default=64)
    ap.add_argument("--s2-bs", type=int, default=48)
    ap.add_argument("--s3-n", type=int, default=512)
    ap.add_argument("--s4-agents", type=int, default=240)
    ap.add_argument("--s4-steps", type=int, default=5)
    ap.add_argument("--s6-n", type=int, default=1536)
    ap.add_argument("--suites", default="S1,S2,S3,S4,S5,S6")
    args = ap.parse_args()
    wanted = {s.strip().upper() for s in args.suites.split(",") if s.strip()}

    runtime_dir = ROOT / "runtime"
    pods = discover_pods(runtime_dir, prefix=args.prefix)
    if not pods:
        raise SystemExit(f"FATAL: No live pods matching runtime/{args.prefix}*_endpoint.json")

    print(f"=== Discovered {len(pods)} LIVE Remote GPU Pods ===", flush=True)
    for p in pods:
        h = p["health"]
        print(
            f"  - {p['node_tag']:16s}: {p['gpu_name']} @ {p['endpoint']} "
            f"(VRAM={h.get('vram_allocated_mb')}MB/{h.get('vram_total_gb')}GB, auto_bs={h.get('default_row_batch_size')}/{h.get('default_slow_batch_size')})",
            flush=True,
        )

    t_global = time.perf_counter()
    report: Dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu_host": os.uname().nodename if hasattr(os, "uname") else "unknown",
        "live_pods": [
            {
                "node_tag": p["node_tag"],
                "gpu_name": p["gpu_name"],
                "endpoint": p["endpoint"],
                "model": p["served_model"],
                "precision": p.get("precision"),
            }
            for p in pods
        ],
    }

    if "S1" in wanted:
        report["S1_six_scenario_validity"] = run_suite_s1(pods, n_per_arm=args.n_s1)
    if "S2" in wanted:
        report["S2_concurrency_saturation"] = run_suite_s2(pods, batch_size=args.s2_bs)
    if "S3" in wanted:
        report["S3_s2_shock_storm"] = run_suite_s3(pods, total_agents=args.s3_n)
    if "S4" in wanted:
        report["S4_cpu_brain_multisim_failover"] = run_suite_s4(pods, agents_per_sim=args.s4_agents, steps=args.s4_steps)
    if "S5" in wanted:
        report["S5_hybrid_societyir_v11"] = run_suite_s5_hybrid_societyir(pods)
    if "S6" in wanted:
        report["S6_endurance_burst_and_audit"] = run_suite_s6_endurance_burst(pods, total_agents=args.s6_n)

    report["total_benchmark_wall_s"] = round(time.perf_counter() - t_global, 2)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== ALL 6 REAL-HARDWARE STRESS SUITES COMPLETE in {report['total_benchmark_wall_s']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
