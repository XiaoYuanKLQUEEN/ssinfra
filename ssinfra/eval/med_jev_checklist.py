"""Med-Jev Five-Axiom CheckList Evaluation Suite (Real Fine-Tuned GPU/NPU Models).

Tests the 5 CheckList / BehaviorNLP axioms directly against live fine-tuned Med-Jev
serving endpoints (e.g., H100 BF16 vs RTX 5090 BF16 vs Ascend 910C BF16, plus System 1 vs System 1.5):
  1. DIR (Directional):
     - Severity 1 -> 2 -> 3 increases P(tertiary_hospital) & decreases P(self_care)
     - Primary clinic 85% subsidy reform increases P(primary_clinic)
     - Clinic essential-drug stockout alert decreases P(primary_clinic)
     - Uninsured 100% OOP increases P(self_care)
  2. INV (Invariance):
     - Changing resident ID or appending irrelevant municipal park/library news keeps JSD < 0.02 & 0 top-1 flips
  3. Transitivity:
     - Ordered severity triples (3 > 2 > 1) yield monotonic P(tertiary_hospital) with 0 cycles
  4. Sampling Reliability & i.i.d. Cohort Consistency:
     - Repeated evaluation consistency + two independent i.i.d. sampled cohorts produce matching macro shares
  5. Cross-Hardware & System-1.5 Consistency:
     - Pairwise JSD matrix, max JSD, top-1 agreement, latency & System-1 vs System-1.5 policy responsiveness
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from ssinfra.envs.med_ewm import (
    HPTI_LABELS_V4_EN,
    MED_JEV_ACTION_ANCHORS,
    ROUTINE_PUBLIC_NEWS,
    generate_med_ewm_population,
)
from ssinfra.protocol.schemas import jensen_shannon_divergence
from ssinfra.worker.adapters import DecisionAdapter


def _base_gctx(**overrides: Any) -> Dict[str, Any]:
    g = {
        "domain": "med_jev_care",
        "month": 6,
        "day": 12,
        "primary_copay_rmb": 46.0,
        "tertiary_copay_rmb": 277.0,
        "primary_reliability": 0.92,
        "tertiary_occupancy": 0.80,
        "public_news": ROUTINE_PUBLIC_NEWS,
    }
    g.update(overrides)
    return g


def _base_profile(**overrides: Any) -> Dict[str, Any]:
    p = {
        "agent_id": "R00001",
        "domain": "med_jev_care",
        "age": 50,
        "inc_q": 2,
        "monthly_inc": 2600,
        "cash": 4500,
        "health": 0.76,
        "hpti_label": HPTI_LABELS_V4_EN[4],
        "cov_str": "URRBMI-Resident",
        "trust_p": 0.74,
        "trust_t": 0.80,
        "base_severity": 1,
    }
    p.update(overrides)
    return p


def run_med_jev_dir_tests(adapter: DecisionAdapter, tol: float = 0.01) -> Dict[str, Any]:
    """Directional Expectation Tests on fine-tuned Med-Jev healthcare care choice."""
    cases: List[Dict[str, Any]] = []
    passed = 0

    # 1. Severity escalation: Sev 1 -> Sev 2 -> Sev 3 should increase tertiary_hospital
    for age in (32, 55, 72):
        prof = _base_profile(age=age)
        gctx = _base_gctx()
        p1, *_ = adapter.predict_distribution(prof, gctx, {"severity": 1, "habit": "Routine history."}, None, MED_JEV_ACTION_ANCHORS)
        p2, *_ = adapter.predict_distribution(prof, gctx, {"severity": 2, "habit": "Routine history."}, None, MED_JEV_ACTION_ANCHORS)
        p3, *_ = adapter.predict_distribution(prof, gctx, {"severity": 3, "habit": "Routine history."}, None, MED_JEV_ACTION_ANCHORS)
        for label, lo, hi in ((f"sev1_to_2_age{age}", p1, p2), (f"sev2_to_3_age{age}", p2, p3)):
            delta = hi["tertiary_hospital"] - lo["tertiary_hospital"]
            ok = delta >= -tol
            passed += int(ok)
            cases.append({"case": label, "metric": "dP(tertiary)", "delta": round(delta, 4), "pass": ok})

    # 2. Primary clinic subsidy reform (85% reimb, copay 25 RMB) -> P(primary_clinic) increases
    for age, q in ((40, 1), (62, 1), (55, 2)):
        prof = _base_profile(age=age, inc_q=q, monthly_inc=1800)
        p_ctrl, *_ = adapter.predict_distribution(prof, _base_gctx(), {"severity": 2, "habit": "Routine history."}, None, MED_JEV_ACTION_ANCHORS)
        reform_msg = "PUBLIC POLICY REFORM: Primary clinics upgraded to 85% URRBMI reimbursement with full essential-drug restocking."
        p_treat, *_ = adapter.predict_distribution(
            prof,
            _base_gctx(primary_copay_rmb=25.0, primary_reliability=0.96, public_news=reform_msg),
            {"severity": 2, "habit": "Routine history."},
            {"type": "primary_subsidy_reform", "strength": 0.85, "message": reform_msg},
            MED_JEV_ACTION_ANCHORS,
        )
        delta = p_treat["primary_clinic"] - p_ctrl["primary_clinic"]
        ok = delta >= -tol
        passed += int(ok)
        cases.append({"case": f"primary_reform_age{age}_q{q}", "metric": "dP(primary)", "delta": round(delta, 4), "pass": ok})

    # 3. Primary clinic essential-drug stockout -> P(primary_clinic) decreases
    for age in (38, 60):
        prof = _base_profile(age=age)
        p_ctrl, *_ = adapter.predict_distribution(prof, _base_gctx(), {"severity": 2, "habit": "Routine history."}, None, MED_JEV_ACTION_ANCHORS)
        stock_msg = "ALERT: Community primary clinics report acute essential-drug shortages and empty pharmacy shelves."
        p_treat, *_ = adapter.predict_distribution(
            prof,
            _base_gctx(primary_reliability=0.30, public_news=stock_msg),
            {"severity": 2, "habit": "Encountered clinic drug shortage."},
            {"type": "clinic_stockout", "strength": 0.85, "message": stock_msg},
            MED_JEV_ACTION_ANCHORS,
        )
        delta = p_ctrl["primary_clinic"] - p_treat["primary_clinic"]  # expected > 0
        ok = delta >= -tol
        passed += int(ok)
        cases.append({"case": f"clinic_stockout_age{age}", "metric": "-dP(primary)", "delta": round(delta, 4), "pass": ok})

    # 4. Uninsured 100% OOP -> P(self_care) increases for mild/moderate illness
    for sev in (1, 2):
        p_ins, *_ = adapter.predict_distribution(_base_profile(inc_q=0, monthly_inc=1000, cash=1200), _base_gctx(), {"severity": sev, "habit": "Routine history."}, None, MED_JEV_ACTION_ANCHORS)
        p_unins, *_ = adapter.predict_distribution(
            _base_profile(inc_q=0, monthly_inc=1000, cash=1200, cov_str="UNINSURED (100% OOP!)"),
            _base_gctx(primary_copay_rmb=165.0, tertiary_copay_rmb=520.0),
            {"severity": sev, "habit": "Routine history."},
            None,
            MED_JEV_ACTION_ANCHORS,
        )
        delta = p_unins["self_care"] - p_ins["self_care"]
        ok = delta >= -tol
        passed += int(ok)
        cases.append({"case": f"uninsured_oop_sev{sev}", "metric": "dP(self_care)", "delta": round(delta, 4), "pass": ok})

    total = len(cases)
    mean_delta = sum(c["delta"] for c in cases) / max(1, total)
    return {
        "pass_rate": round(passed / max(1, total), 4),
        "passed": passed,
        "total": total,
        "mean_expected_shift": round(mean_delta, 4),
        "cases": cases,
    }


def run_med_jev_inv_tests(adapter: DecisionAdapter, jsd_threshold: float = 0.02) -> Dict[str, Any]:
    """Invariance Tests: irrelevant resident ID & neutral municipal news must not shift decisions."""
    neutral_bulletins = [
        "MUNICIPAL UPDATE: City parks planted 300 seasonal trees and repaved local riverfront walking trails.",
        "COMMUNITY BULLETIN: Municipal libraries extended weekend reading hours and added new children's books.",
        "LOCAL NOTICE: Public bus route 12 repainted its terminal shelter benches this week.",
    ]
    jsds: List[float] = []
    flips = 0
    total = 0

    for idx, (age, sev) in enumerate(((30, 1), (54, 2), (70, 3))):
        base_prof = _base_profile(agent_id=f"R00{idx+1:03d}", age=age)
        p0, *_ = adapter.predict_distribution(base_prof, _base_gctx(), {"severity": sev, "habit": "Routine history."}, None, MED_JEV_ACTION_ANCHORS)
        top0 = max(p0.items(), key=lambda kv: kv[1])[0]

        # Perturb resident ID
        for alt_id in ("R98123", "R44719"):
            p1, *_ = adapter.predict_distribution(_base_profile(agent_id=alt_id, age=age), _base_gctx(), {"severity": sev, "habit": "Routine history."}, None, MED_JEV_ACTION_ANCHORS)
            jsds.append(jensen_shannon_divergence(p0, p1))
            if max(p1.items(), key=lambda kv: kv[1])[0] != top0:
                flips += 1
            total += 1

        # Perturb with neutral non-healthcare municipal news
        for b in neutral_bulletins:
            p2, *_ = adapter.predict_distribution(base_prof, _base_gctx(public_news=b), {"severity": sev, "habit": "Routine history."}, None, MED_JEV_ACTION_ANCHORS)
            jsds.append(jensen_shannon_divergence(p0, p2))
            if max(p2.items(), key=lambda kv: kv[1])[0] != top0:
                flips += 1
            total += 1

    passed = sum(1 for v in jsds if v < jsd_threshold)
    return {
        "pass_rate": round(passed / max(1, total), 4),
        "passed": passed,
        "total": total,
        "mean_jsd": round(sum(jsds) / max(1, len(jsds)), 5),
        "max_jsd": round(max(jsds) if jsds else 0.0, 5),
        "top1_flip_rate": round(flips / max(1, total), 4),
    }


def run_med_jev_transitivity_tests(adapter: DecisionAdapter) -> Dict[str, Any]:
    """Transitivity across ordered severity triples (Sev 3 > Sev 2 > Sev 1 for tertiary hospital)."""
    triples_specs = [
        {"age": 28, "inc_q": 2, "cov_str": "URRBMI-Resident"},
        {"age": 48, "inc_q": 1, "cov_str": "URRBMI-Resident"},
        {"age": 65, "inc_q": 3, "cov_str": "UEBMI-Employee"},
        {"age": 76, "inc_q": 2, "cov_str": "URRBMI-Resident"},
        {"age": 55, "inc_q": 4, "cov_str": "UEBMI-Employee"},
    ]
    violations = 0
    details = []
    for spec in triples_specs:
        prof = _base_profile(**spec)
        p1, *_ = adapter.predict_distribution(prof, _base_gctx(), {"severity": 1, "habit": "Routine history."}, None, MED_JEV_ACTION_ANCHORS)
        p2, *_ = adapter.predict_distribution(prof, _base_gctx(), {"severity": 2, "habit": "Routine history."}, None, MED_JEV_ACTION_ANCHORS)
        p3, *_ = adapter.predict_distribution(prof, _base_gctx(), {"severity": 3, "habit": "Routine history."}, None, MED_JEV_ACTION_ANCHORS)
        v1, v2, v3 = p1["tertiary_hospital"], p2["tertiary_hospital"], p3["tertiary_hospital"]
        ok = (v3 >= v2 - 0.005) and (v2 >= v1 - 0.005) and (v3 >= v1)
        if not ok:
            violations += 1
        details.append({"age": spec["age"], "p_tert_sev1": round(v1, 4), "p_tert_sev2": round(v2, 4), "p_tert_sev3": round(v3, 4), "pass": ok})

    total = len(triples_specs)
    return {
        "transitivity_violation_rate": round(violations / max(1, total), 4),
        "violations": violations,
        "total_triples": total,
        "details": details,
    }


def run_med_jev_sampling_reliability(adapter: DecisionAdapter, cohort_size: int = 32, repeats: int = 8) -> Dict[str, Any]:
    """Individual repeat stability + two independent i.i.d. cohorts macro consistency."""
    # 1. Individual repeat stability
    repeat_jsds: List[float] = []
    top_agreements: List[float] = []
    for sev in (1, 3):
        prof = _base_profile(age=52 if sev == 1 else 70)
        dists = [
            adapter.predict_distribution(prof, _base_gctx(), {"severity": sev, "habit": "Routine history."}, None, MED_JEV_ACTION_ANCHORS)[0]
            for _ in range(repeats)
        ]
        tops = [max(d.items(), key=lambda kv: kv[1])[0] for d in dists]
        dom = max(set(tops), key=tops.count)
        top_agreements.append(tops.count(dom) / repeats)
        for d in dists[1:]:
            repeat_jsds.append(jensen_shannon_divergence(dists[0], d))

    # 2. Two independent i.i.d. sampled populations
    cohort_means: List[Dict[str, float]] = []
    for seed in (101, 202):
        aids, _, profs = generate_med_ewm_population(num_agents=cohort_size, num_communities=4, seed=seed)
        acc = {"self_care": 0.0, "primary_clinic": 0.0, "tertiary_hospital": 0.0}
        for aid in aids:
            pr = profs[aid]
            p, *_ = adapter.predict_distribution(
                pr,
                _base_gctx(),
                {"severity": pr["base_severity"], "habit": "Routine history."},
                None,
                MED_JEV_ACTION_ANCHORS,
            )
            for k in acc:
                acc[k] += p[k]
        cohort_means.append({k: round(v / cohort_size, 4) for k, v in acc.items()})

    cohort_jsd = jensen_shannon_divergence(cohort_means[0], cohort_means[1])
    return {
        "dominant_consistency": round(sum(top_agreements) / max(1, len(top_agreements)), 4),
        "individual_repeat_mean_jsd": round(sum(repeat_jsds) / max(1, len(repeat_jsds)), 6),
        "iid_cohort_size": cohort_size,
        "cohort_a_macro": cohort_means[0],
        "cohort_b_macro": cohort_means[1],
        "iid_cohort_macro_jsd": round(cohort_jsd, 5),
    }


def run_med_jev_cross_hardware(
    reference_adapter: DecisionAdapter,
    peer_adapters: Dict[str, DecisionAdapter],
    n_probes: int = 24,
) -> Dict[str, Any]:
    """Compare Reference GPU (e.g. H100 BF16) vs Heterogeneous Peers (5090 / 910C / S1.5) on identical probes."""
    aids, _, profs = generate_med_ewm_population(num_agents=n_probes, num_communities=4, seed=777)
    probes = []
    for i, aid in enumerate(aids):
        pr = profs[aid]
        if i % 4 == 0:
            msg = "PUBLIC POLICY REFORM: Primary clinics upgraded to 85% URRBMI reimbursement with full essential-drug restocking."
            gctx = _base_gctx(primary_copay_rmb=25.0, primary_reliability=0.96, public_news=msg)
            iv: Optional[Dict[str, Any]] = {"type": "primary_subsidy_reform", "strength": 0.85, "message": msg}
        elif i % 4 == 1:
            msg = "ALERT: Community primary clinics report acute essential-drug shortages and empty pharmacy shelves."
            gctx = _base_gctx(primary_reliability=0.35, public_news=msg)
            iv = {"type": "clinic_stockout", "strength": 0.80, "message": msg}
        else:
            gctx = _base_gctx()
            iv = None
        probes.append((pr, gctx, {"severity": pr["base_severity"], "habit": "Routine history."}, iv))

    t0 = time.time()
    ref_dists = [
        reference_adapter.predict_distribution(pr, gctx, priv, iv, MED_JEV_ACTION_ANCHORS)[0]
        for pr, gctx, priv, iv in probes
    ]
    ref_ms = round(((time.time() - t0) * 1000.0) / len(probes), 2)

    matrix: Dict[str, Any] = {
        "_reference": {
            "n_probes": len(probes),
            "avg_latency_ms": ref_ms,
        }
    }
    for name, peer in peer_adapters.items():
        jsds = []
        l1s = []
        top1_agree = 0
        tp0 = time.time()
        for idx, (pr, gctx, priv, iv) in enumerate(probes):
            p, *_ = peer.predict_distribution(pr, gctx, priv, iv, MED_JEV_ACTION_ANCHORS)
            r = ref_dists[idx]
            jsds.append(jensen_shannon_divergence(p, r))
            l1s.append(0.5 * sum(abs(p[k] - r[k]) for k in r))
            if max(p.items(), key=lambda kv: kv[1])[0] == max(r.items(), key=lambda kv: kv[1])[0]:
                top1_agree += 1
        peer_ms = round(((time.time() - tp0) * 1000.0) / len(probes), 2)
        mean_jsd = sum(jsds) / len(jsds)
        matrix[name] = {
            "n_probes": len(probes),
            "mean_jsd_vs_ref": round(mean_jsd, 6),
            "max_jsd_vs_ref": round(max(jsds), 6),
            "mean_tvd_vs_ref": round(sum(l1s) / len(l1s), 6),
            "top1_agreement": round(top1_agree / len(probes), 4),
            "avg_latency_ms": peer_ms,
            "grade": "A" if mean_jsd <= 0.02 else ("B" if mean_jsd <= 0.05 else "REJECT"),
        }
    return matrix


def run_full_med_jev_checklist(
    reference_adapter: DecisionAdapter,
    peer_adapters: Optional[Dict[str, DecisionAdapter]] = None,
) -> Dict[str, Any]:
    return {
        "domain": "med_jev_care",
        "DIR": run_med_jev_dir_tests(reference_adapter),
        "INV": run_med_jev_inv_tests(reference_adapter),
        "Transitivity": run_med_jev_transitivity_tests(reference_adapter),
        "SamplingReliability": run_med_jev_sampling_reliability(reference_adapter),
        "CrossHardwareMatrix": run_med_jev_cross_hardware(reference_adapter, peer_adapters or {}),
    }
