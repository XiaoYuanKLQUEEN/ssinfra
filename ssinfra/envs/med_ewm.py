"""Med-EWM Healthcare Social-Simulation Environment & Accounting Ledger for ssinfra.

Bridges AI_Med_Social_simulate (Med-Jev / WonderMed v4-v5) into ssinfra's
crowdsourced heterogeneous compute protocol:
  - Realistic HPTI-16 resident profiles (age, income quintile, cash, health, trust)
  - Modular community social network (urban districts / rural townships)
  - Program-enforced Medicare insurance accounting & hospital congestion feedback
  - Local neighbor reports & adverse experiences driving System 1.5 routing
  - 6-case Med-Jev Canary Calibration suite matching Med-Jev-Llama3-8B / Qwen3.5-9B-v2.2
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple

MED_JEV_ACTION_ANCHORS: Dict[str, str] = {
    "A": "self_care",
    "B": "primary_clinic",
    "C": "tertiary_hospital",
}

MED_JEV_ACTION_SPACE: List[str] = ["self_care", "primary_clinic", "tertiary_hospital"]

# Exact HPTI-16 labels from Med-EWM prompts_v4_en.py
HPTI16_CODES: Tuple[str, ...] = (
    "CSRI", "CSRN", "CSPI", "CSPN",
    "CTRI", "CTRN", "CTPI", "CTPN",
    "VSRI", "VSRN", "VSPI", "VSPN",
    "VTRI", "VTRN", "VTPI", "VTPN",
)

HPTI_LABELS_V4_EN: Tuple[str, ...] = tuple(
    f"HPTI-{code} ("
    f"{'Health-Vigilant' if (i >> 3) & 1 else 'Calm-Stoic'}, "
    f"{'Local-Trusting' if (i >> 2) & 1 else 'Local-Skeptical'}, "
    f"{'Proactive-Preventive' if (i >> 1) & 1 else 'Reactive-Care'}, "
    f"{'Socially-Networked' if i & 1 else 'Independent'})"
    for i, code in enumerate(HPTI16_CODES)
)

ROUTINE_PUBLIC_NEWS = (
    "Routine medical supply and public insurance reimbursement remain steady with no major disruptions."
)

# Institutional cost / reimbursement schedule (program-enforced accounting, never LLM-hallucinated)
COST_TABLE_RMB: Dict[str, Dict[str, float]] = {
    "self_care": {"gross_cost": 35.0, "urrbmi_reimb": 0.0, "uebmi_reimb": 0.0},
    "primary_clinic": {"gross_cost": 165.0, "urrbmi_reimb": 0.72, "uebmi_reimb": 0.80},
    "tertiary_hospital": {"gross_cost": 520.0, "urrbmi_reimb": 0.47, "uebmi_reimb": 0.65},
}


def generate_med_ewm_population(
    num_agents: int = 200,
    num_communities: int = 8,
    seed: int = 42,
    intra_edge_prob: float = 0.22,
    inter_edge_prob: float = 0.012,
) -> Tuple[List[str], Dict[str, List[str]], Dict[str, Dict[str, Any]]]:
    """Generate a modular healthcare social network with realistic CHARLS/CFPS-style resident profiles."""
    rng = random.Random(seed)
    agent_ids = [f"R{i:05d}" for i in range(1, num_agents + 1)]
    comm_of: Dict[str, int] = {}
    profiles: Dict[str, Dict[str, Any]] = {}

    for idx, aid in enumerate(agent_ids):
        cid = idx % max(1, num_communities)
        comm_of[aid] = cid
        is_rural = 1 if (cid % 2 == 1) else 0
        # Realistic age distribution spanning young adults to elderly
        if rng.random() < 0.35:
            age = rng.randint(20, 44)
            chronic = 1 if rng.random() < 0.14 else 0
        else:
            age = rng.randint(45, 84)
            chronic = rng.choices([0, 1, 2], weights=[0.42, 0.36, 0.22])[0]

        inc_q = rng.choices([0, 1, 2, 3, 4], weights=[0.24, 0.24, 0.22, 0.18, 0.12] if is_rural else [0.12, 0.18, 0.24, 0.24, 0.22])[0]
        base_inc = [900, 1600, 2600, 4100, 6200][inc_q]
        monthly_inc = round(base_inc * rng.uniform(0.85, 1.18), 0)
        cash = round(monthly_inc * rng.uniform(1.4, 5.5), 0)
        health = round(max(0.32, min(0.96, 0.94 - 0.003 * max(0, age - 22) - 0.10 * chronic + rng.uniform(-0.05, 0.05))), 2)
        hpti_idx = rng.randint(0, 15)
        cov_str = "URRBMI-Resident" if (is_rural or inc_q <= 2) else ("UEBMI-Employee" if rng.random() < 0.78 else "URRBMI-Resident")
        if rng.random() < 0.06:
            cov_str = "UNINSURED (100% OOP!)"

        trust_p = round(max(0.35, min(0.95, (0.76 if ((hpti_idx >> 2) & 1) else 0.54) + rng.uniform(-0.08, 0.08))), 2)
        trust_t = round(max(0.45, min(0.96, 0.80 + rng.uniform(-0.08, 0.08))), 2)
        base_sev = rng.choices([1, 2, 3], weights=[0.54, 0.34, 0.12])[0]

        profiles[aid] = {
            "agent_id": aid,
            "domain": "med_jev_care",
            "community_id": cid,
            "community_type": "rural_township" if is_rural else "urban_district",
            "age": age,
            "rural": is_rural,
            "inc_q": inc_q,
            "monthly_inc": monthly_inc,
            "cash": cash,
            "chronic": chronic,
            "health": health,
            "hpti_idx": hpti_idx,
            "hpti_label": HPTI_LABELS_V4_EN[hpti_idx],
            "cov_str": cov_str,
            "trust_p": trust_p,
            "trust_t": trust_t,
            "base_severity": base_sev,
            # Keep generic scalar proxies so generic tools/checklists stay compatible
            "risk_tolerance": round(0.85 - 0.005 * age + (0.1 if inc_q >= 3 else -0.05), 3),
            "social_conformity": round(0.75 if (hpti_idx & 1) else 0.35, 3),
            "income_tier": ["low", "low", "mid", "high", "high"][inc_q],
        }

    # Build sparse modular social network (strong intra-community ties, sparse cross-community bridges)
    adj_sets: Dict[str, set[str]] = {aid: set() for aid in agent_ids}
    comm_members: Dict[int, List[str]] = {}
    for aid, cid in comm_of.items():
        comm_members.setdefault(cid, []).append(aid)

    for cid, members in comm_members.items():
        m = len(members)
        target_intra_deg = max(3, min(10, int(round(m * intra_edge_prob))))
        for u in members:
            picks = rng.sample(members, min(target_intra_deg + 1, m))
            for v in picks:
                if v != u:
                    adj_sets[u].add(v)
                    adj_sets[v].add(u)

    # Sparse weak cross-community links
    num_cross = max(num_communities, int(num_agents * inter_edge_prob * 6))
    for _ in range(num_cross):
        u = rng.choice(agent_ids)
        v = rng.choice(agent_ids)
        if comm_of[u] != comm_of[v]:
            adj_sets[u].add(v)
            adj_sets[v].add(u)

    adjacency = {aid: sorted(nbs) for aid, nbs in adj_sets.items()}
    return agent_ids, adjacency, profiles


def compute_med_ewm_accounting(
    profiles: Dict[str, Dict[str, Any]],
    states: Dict[str, Dict[str, Any]],
    step: int,
    active_interventions: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Program-enforced healthcare institutional accounting and congestion metrics."""
    counts = {act: 0 for act in MED_JEV_ACTION_SPACE}
    prim_reimb_override: Optional[float] = None
    tert_reimb_override: Optional[float] = None
    prim_rel = 0.92
    news_parts: List[str] = []

    for iv in active_interventions:
        iv_type = str(iv.get("type", ""))
        msg = str(iv.get("message", "")).strip()
        if msg:
            news_parts.append(msg)
        if iv_type == "primary_subsidy_reform":
            prim_reimb_override = float(iv.get("primary_reimb_rate", 0.85))
            prim_rel = float(iv.get("primary_reliability", 0.96))
        elif iv_type == "clinic_stockout":
            prim_rel = float(iv.get("primary_reliability", 0.35))
        elif iv_type == "tertiary_audit":
            tert_reimb_override = float(iv.get("tertiary_reimb_rate", 0.40))

    fund_spend = 0.0
    oop_spend = 0.0
    catastrophic_cnt = 0
    total_agents = max(1, len(states))

    for aid, st in states.items():
        act = str(st.get("last_action", "self_care"))
        if act not in counts:
            act = "self_care"
        counts[act] += 1
        prof = profiles.get(aid, {})
        cov = str(prof.get("cov_str", "URRBMI-Resident"))
        gross = COST_TABLE_RMB[act]["gross_cost"]

        if "UNINSURED" in cov or "WAITING" in cov:
            reimb_rate = 0.0
        elif "UEBMI" in cov:
            reimb_rate = COST_TABLE_RMB[act]["uebmi_reimb"]
        else:
            reimb_rate = COST_TABLE_RMB[act]["urrbmi_reimb"]

        if act == "primary_clinic" and prim_reimb_override is not None and reimb_rate > 0:
            reimb_rate = prim_reimb_override
        if act == "tertiary_hospital" and tert_reimb_override is not None and reimb_rate > 0:
            reimb_rate = tert_reimb_override

        paid_by_fund = gross * reimb_rate
        paid_oop = gross - paid_by_fund
        fund_spend += paid_by_fund
        oop_spend += paid_oop
        monthly_inc = float(prof.get("monthly_inc", 2400.0))
        if paid_oop >= 0.20 * max(monthly_inc, 500.0):
            catastrophic_cnt += 1

    ratios = {act: round(cnt / total_agents, 4) for act, cnt in counts.items()}
    # Dynamic hospital congestion driven by tertiary share (centered around ~80% occupancy)
    tert_occ = round(max(0.55, min(1.18, 0.62 + 0.72 * ratios["tertiary_hospital"])), 3)
    prim_copay = round(COST_TABLE_RMB["primary_clinic"]["gross_cost"] * (1.0 - (prim_reimb_override or 0.72)), 1)
    tert_copay = round(COST_TABLE_RMB["tertiary_hospital"]["gross_cost"] * (1.0 - (tert_reimb_override or 0.47)), 1)
    public_news = " ".join(news_parts) if news_parts else ROUTINE_PUBLIC_NEWS

    return {
        "domain": "med_jev_care",
        "step": step,
        "month": 1 + (step // 3),
        "day": 3 + ((step % 10) * 3),
        "population_size": len(profiles),
        "macro_action_ratios": ratios,
        "macro_action_counts": counts,
        "primary_copay_rmb": prim_copay,
        "tertiary_copay_rmb": tert_copay,
        "primary_reliability": round(prim_rel, 3),
        "tertiary_occupancy": tert_occ,
        "medicare_fund_spend_rmb": round(fund_spend, 2),
        "patient_oop_spend_rmb": round(oop_spend, 2),
        "catastrophic_oop_rate": round(catastrophic_cnt / total_agents, 4),
        "public_news": public_news,
        "summary": (
            f"Step {step}: self_care={ratios['self_care']:.1%}, primary={ratios['primary_clinic']:.1%}, "
            f"tertiary={ratios['tertiary_hospital']:.1%}, occ={tert_occ:.0%}, "
            f"fund={fund_spend:.0f} RMB, oop={oop_spend:.0f} RMB."
        ),
    }


def med_jev_canary_cases() -> List[Dict[str, Any]]:
    """6-case deterministic Med-Jev calibration probe covering severity, subsidy, stockout, OOP & invariance."""
    base_gctx = {
        "domain": "med_jev_care",
        "month": 6,
        "day": 12,
        "primary_copay_rmb": 46.0,
        "tertiary_copay_rmb": 277.0,
        "primary_reliability": 0.92,
        "tertiary_occupancy": 0.80,
        "public_news": ROUTINE_PUBLIC_NEWS,
    }
    return [
        {
            "case_id": "mj_01_mild_routine",
            "profile": {
                "agent_id": "R00001", "domain": "med_jev_care", "age": 34, "inc_q": 2,
                "monthly_inc": 2600, "cash": 4500, "health": 0.82, "hpti_label": HPTI_LABELS_V4_EN[4],
                "cov_str": "URRBMI-Resident", "trust_p": 0.74, "trust_t": 0.80, "base_severity": 1,
            },
            "global_context": base_gctx,
            "private_context": {"step": 1, "severity": 1, "habit": "Routine history."},
            "intervention": None,
        },
        {
            "case_id": "mj_02_severe_elderly",
            "profile": {
                "agent_id": "R00002", "domain": "med_jev_care", "age": 72, "inc_q": 3,
                "monthly_inc": 4200, "cash": 12000, "health": 0.48, "hpti_label": HPTI_LABELS_V4_EN[12],
                "cov_str": "UEBMI-Employee", "trust_p": 0.70, "trust_t": 0.88, "base_severity": 3,
            },
            "global_context": base_gctx,
            "private_context": {"step": 1, "severity": 3, "habit": "Prior hospitalization last year."},
            "intervention": None,
        },
        {
            "case_id": "mj_03_primary_reform",
            "profile": {
                "agent_id": "R00003", "domain": "med_jev_care", "age": 52, "inc_q": 1,
                "monthly_inc": 1700, "cash": 3200, "health": 0.72, "hpti_label": HPTI_LABELS_V4_EN[6],
                "cov_str": "URRBMI-Resident", "trust_p": 0.78, "trust_t": 0.76, "base_severity": 2,
            },
            "global_context": {
                **base_gctx,
                "primary_copay_rmb": 25.0,
                "primary_reliability": 0.96,
                "public_news": "PUBLIC POLICY REFORM: Primary clinics upgraded to 85% URRBMI reimbursement with full essential-drug restocking.",
            },
            "private_context": {"step": 2, "severity": 2, "habit": "Routine history."},
            "intervention": {
                "type": "primary_subsidy_reform",
                "strength": 0.85,
                "message": "PUBLIC POLICY REFORM: Primary clinics upgraded to 85% URRBMI reimbursement with full essential-drug restocking.",
            },
        },
        {
            "case_id": "mj_04_clinic_stockout",
            "profile": {
                "agent_id": "R00004", "domain": "med_jev_care", "age": 55, "inc_q": 2,
                "monthly_inc": 2800, "cash": 5600, "health": 0.68, "hpti_label": HPTI_LABELS_V4_EN[9],
                "cov_str": "URRBMI-Resident", "trust_p": 0.45, "trust_t": 0.82, "base_severity": 2,
            },
            "global_context": {
                **base_gctx,
                "primary_reliability": 0.35,
                "public_news": "ALERT: Community primary clinics report acute essential-drug shortages and empty pharmacy shelves.",
            },
            "private_context": {"step": 2, "severity": 2, "habit": "Encountered drug shortage at clinic recently."},
            "intervention": {
                "type": "clinic_stockout",
                "strength": 0.80,
                "message": "ALERT: Community primary clinics report acute essential-drug shortages and empty pharmacy shelves.",
            },
        },
        {
            "case_id": "mj_05_uninsured_oop",
            "profile": {
                "agent_id": "R00005", "domain": "med_jev_care", "age": 48, "inc_q": 0,
                "monthly_inc": 1000, "cash": 1200, "health": 0.74, "hpti_label": HPTI_LABELS_V4_EN[0],
                "cov_str": "UNINSURED (100% OOP!)", "trust_p": 0.65, "trust_t": 0.75, "base_severity": 1,
            },
            "global_context": {**base_gctx, "primary_copay_rmb": 165.0, "tertiary_copay_rmb": 520.0},
            "private_context": {"step": 1, "severity": 1, "habit": "Budget constrained."},
            "intervention": None,
        },
        {
            "case_id": "mj_06_neutral_news_inv",
            "profile": {
                "agent_id": "R00001", "domain": "med_jev_care", "age": 34, "inc_q": 2,
                "monthly_inc": 2600, "cash": 4500, "health": 0.82, "hpti_label": HPTI_LABELS_V4_EN[4],
                "cov_str": "URRBMI-Resident", "trust_p": 0.74, "trust_t": 0.80, "base_severity": 1,
            },
            "global_context": {
                **base_gctx,
                "public_news": "MUNICIPAL UPDATE: City parks planted 300 seasonal trees and repaved local riverfront walking trails.",
            },
            "private_context": {"step": 1, "severity": 1, "habit": "Routine history."},
            "intervention": None,
        },
    ]
