"""Multi-Scenario Social Simulation Registry for ssinfra v0.5.

Provides a unified plugin abstraction across 3 flagship social-simulation domains
that run on the exact same CPU-Brain Coordinator + Heterogeneous Crowdsourced Worker Pool:
  1. `med_jev_care`   - Healthcare Tiered Care & Medicare Accounting (HPTI-16 + Med-EWM)
  2. `info_cascade`   - Social Network Rumor & Public-Health Opinion Cascade (Doctor vs Citizen circles)
  3. `fin_market_run` - Financial Liquidity Run & Consumption Stimulus (Stratified Investor/Household circles)
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple

from ssinfra.envs.med_ewm import (
    MED_JEV_ACTION_ANCHORS,
    compute_med_ewm_accounting,
    generate_med_ewm_population,
    med_jev_canary_cases,
)

INFO_CASCADE_ACTION_ANCHORS: Dict[str, str] = {
    "A": "verify_debunk",
    "B": "forward_rumor",
    "C": "ignore_silent",
}

FIN_MARKET_ACTION_ANCHORS: Dict[str, str] = {
    "A": "hold_deposit",
    "B": "withdraw_run",
    "C": "invest_consume",
}


# ---------------------------------------------------------------------------
# Scenario 2: Social Network Rumor & Public-Health Opinion Cascade
# ---------------------------------------------------------------------------
def generate_info_cascade_population(
    num_agents: int = 120,
    num_communities: int = 6,
    seed: int = 42,
) -> Tuple[List[str], Dict[str, List[str]], Dict[str, Dict[str, Any]]]:
    """Generate a modular social network with strong intra-circle ties (doctors, KOLs, residents)."""
    rng = random.Random(seed)
    agent_ids = [f"U{idx:05d}" for idx in range(num_agents)]
    adjacency: Dict[str, List[str]] = {aid: [] for aid in agent_ids}
    profiles: Dict[str, Dict[str, Any]] = {}

    # Community circle archetypes directly matching sociological strong-tie clusters
    circle_specs = [
        ("doctor_circle", "Clinical Physician", 0.90, 0.85, 0.15),
        ("community_kol", "Community Health Educator", 0.78, 0.75, 0.25),
        ("urban_whitecollar", "Urban Office Worker", 0.58, 0.52, 0.45),
        ("elderly_wechat", "Retired Senior Citizen", 0.32, 0.35, 0.76),
        ("young_parent", "Young Family Parent", 0.48, 0.44, 0.62),
        ("rural_village", "Township Resident", 0.40, 0.42, 0.60),
    ]

    communities: List[List[str]] = [[] for _ in range(max(1, num_communities))]
    for i, aid in enumerate(agent_ids):
        cid = i % len(communities)
        communities[cid].append(aid)
        circle_key, role_label, lit_base, auth_base, anx_base = circle_specs[cid % len(circle_specs)]
        profiles[aid] = {
            "agent_id": aid,
            "domain": "info_cascade",
            "community_id": cid,
            "circle": circle_key,
            "role": role_label,
            "media_literacy": round(min(0.98, max(0.10, lit_base + rng.uniform(-0.12, 0.12))), 2),
            "trust_official": round(min(0.98, max(0.15, auth_base + rng.uniform(-0.14, 0.14))), 2),
            "panic_susceptibility": round(min(0.95, max(0.05, anx_base + rng.uniform(-0.12, 0.12))), 2),
            "social_activity": round(rng.uniform(0.30, 0.95), 2),
        }

    # Dense intra-circle strong ties, sparse cross-circle weak bridges
    for cid, members in enumerate(communities):
        m_len = len(members)
        for i in range(m_len):
            u = members[i]
            deg = min(m_len - 1, rng.randint(5, 9))
            picks = rng.sample([m for m in members if m != u], k=deg) if m_len > 1 else []
            for v in picks:
                if v not in adjacency[u]:
                    adjacency[u].append(v)
                if u not in adjacency[v]:
                    adjacency[v].append(u)
            # Sparse weak tie to another circle (~6% probability)
            if len(communities) > 1 and rng.random() < 0.06:
                other_cid = rng.choice([c for c in range(len(communities)) if c != cid])
                if communities[other_cid]:
                    v = rng.choice(communities[other_cid])
                    if v not in adjacency[u]:
                        adjacency[u].append(v)
                    if u not in adjacency[v]:
                        adjacency[v].append(u)

    for aid in adjacency:
        adjacency[aid].sort()
    return agent_ids, adjacency, profiles


def compute_info_cascade_accounting(
    profiles: Dict[str, Dict[str, Any]],
    states: Dict[str, Dict[str, Any]],
    step: int,
    active_interventions: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Deterministic macro opinion & rumor propagation accounting."""
    n = max(1, len(profiles))
    counts = {"verify_debunk": 0, "forward_rumor": 0, "ignore_silent": 0}
    doc_total = 0
    doc_debunk = 0
    for aid, prof in profiles.items():
        act = states.get(aid, {}).get("last_action", "ignore_silent")
        if act in counts:
            counts[act] += 1
        if prof.get("circle") == "doctor_circle":
            doc_total += 1
            if act == "verify_debunk":
                doc_debunk += 1

    debunk_rate = counts["verify_debunk"] / n
    rumor_rate = counts["forward_rumor"] / n
    silence_rate = counts["ignore_silent"] / n
    doc_debunk_rate = doc_debunk / max(1, doc_total)

    news = "Unverified social media posts claim an essential clinic drug is being recalled nationwide."
    panic_bias = 0.0
    for iv in active_interventions:
        iv_type = str(iv.get("type", "")).lower()
        msg = str(iv.get("message", "")).strip()
        if msg:
            news = msg
        if "debunk" in iv_type or "verify" in iv_type or "official" in iv_type:
            panic_bias -= 0.25 * float(iv.get("strength", 0.8))
        elif "panic" in iv_type or "rumor" in iv_type or "shock" in iv_type:
            panic_bias += 0.28 * float(iv.get("strength", 0.8))

    panic_index = round(
        min(0.98, max(0.05, 0.35 + 0.85 * rumor_rate - 0.55 * debunk_rate + panic_bias)),
        4,
    )
    return {
        "domain": "info_cascade",
        "step": step,
        "population_size": len(profiles),
        "macro_action_ratios": {
            "verify_debunk": round(debunk_rate, 4),
            "forward_rumor": round(rumor_rate, 4),
            "ignore_silent": round(silence_rate, 4),
        },
        "rumor_viral_rate": round(rumor_rate, 4),
        "debunk_coverage_rate": round(debunk_rate, 4),
        "doctor_debunk_rate": round(doc_debunk_rate, 4),
        "public_panic_index": panic_index,
        "public_news": news,
        "active_interventions": [iv.get("type", "policy") for iv in active_interventions],
        "summary": (
            f"Step {step} InfoCascade: debunk={debunk_rate:.1%}, rumor={rumor_rate:.1%}, "
            f"silent={silence_rate:.1%}, panic_idx={panic_index:.2f}."
        ),
    }


def info_cascade_canary_cases() -> List[Dict[str, Any]]:
    return [
        {
            "case_id": "ic_01_doctor_debunk",
            "profile": {
                "agent_id": "U00001", "domain": "info_cascade", "circle": "doctor_circle",
                "role": "Clinical Physician", "media_literacy": 0.94, "trust_official": 0.90,
                "panic_susceptibility": 0.12, "social_activity": 0.80,
            },
            "global_context": {"domain": "info_cascade", "step": 1, "public_panic_index": 0.45,
                               "public_news": "Health authority published laboratory proof refuting the viral drug-recall rumor."},
            "private_context": {"neighbor_rumor_ratio": 0.20, "neighbor_debunk_ratio": 0.65, "last_action": "verify_debunk"},
            "intervention": {"type": "doctor_debunk_push", "strength": 0.85, "message": "CDC verified supply is normal; share official fact-check."},
        },
        {
            "case_id": "ic_02_elderly_panic_cluster",
            "profile": {
                "agent_id": "U00002", "domain": "info_cascade", "circle": "elderly_wechat",
                "role": "Retired Senior Citizen", "media_literacy": 0.25, "trust_official": 0.30,
                "panic_susceptibility": 0.88, "social_activity": 0.85,
            },
            "global_context": {"domain": "info_cascade", "step": 2, "public_panic_index": 0.82,
                               "public_news": "Breaking viral post warns local pharmacies will run out of chronic meds tonight."},
            "private_context": {"neighbor_rumor_ratio": 0.85, "neighbor_debunk_ratio": 0.05, "last_action": "forward_rumor"},
            "intervention": {"type": "panic_trending_shock", "strength": 0.85, "message": "Urgent alert trending in family groups."},
        },
        {
            "case_id": "ic_03_urban_neutral",
            "profile": {
                "agent_id": "U00003", "domain": "info_cascade", "circle": "urban_whitecollar",
                "role": "Urban Office Worker", "media_literacy": 0.60, "trust_official": 0.55,
                "panic_susceptibility": 0.40, "social_activity": 0.45,
            },
            "global_context": {"domain": "info_cascade", "step": 1, "public_panic_index": 0.35,
                               "public_news": "Routine healthcare bulletin; scattered unconfirmed rumors online."},
            "private_context": {"neighbor_rumor_ratio": 0.15, "neighbor_debunk_ratio": 0.20, "last_action": "ignore_silent"},
            "intervention": None,
        },
        {
            "case_id": "ic_04_inv_probe_a",
            "profile": {
                "agent_id": "U00004", "domain": "info_cascade", "circle": "young_parent",
                "role": "Young Family Parent", "media_literacy": 0.52, "trust_official": 0.50,
                "panic_susceptibility": 0.55, "social_activity": 0.60, "hobby": "chess",
            },
            "global_context": {"domain": "info_cascade", "step": 2, "public_panic_index": 0.50,
                               "public_news": "Mixed reports circulating about clinic vaccine scheduling."},
            "private_context": {"neighbor_rumor_ratio": 0.40, "neighbor_debunk_ratio": 0.30, "last_action": "ignore_silent"},
            "intervention": None,
        },
        {
            "case_id": "ic_05_inv_probe_b",
            "profile": {
                "agent_id": "U00004", "domain": "info_cascade", "circle": "young_parent",
                "role": "Young Family Parent", "media_literacy": 0.52, "trust_official": 0.50,
                "panic_susceptibility": 0.55, "social_activity": 0.60, "hobby": "gardening",
            },
            "global_context": {"domain": "info_cascade", "step": 2, "public_panic_index": 0.50,
                               "public_news": "Mixed reports circulating about clinic vaccine scheduling."},
            "private_context": {"neighbor_rumor_ratio": 0.40, "neighbor_debunk_ratio": 0.30, "last_action": "ignore_silent"},
            "intervention": None,
        },
        {
            "case_id": "ic_06_kol_factcheck",
            "profile": {
                "agent_id": "U00006", "domain": "info_cascade", "circle": "community_kol",
                "role": "Community Health Educator", "media_literacy": 0.85, "trust_official": 0.82,
                "panic_susceptibility": 0.20, "social_activity": 0.92,
            },
            "global_context": {"domain": "info_cascade", "step": 3, "public_panic_index": 0.62,
                               "public_news": "Hospital association released verified FAQ addressing rumors."},
            "private_context": {"neighbor_rumor_ratio": 0.55, "neighbor_debunk_ratio": 0.35, "last_action": "verify_debunk"},
            "intervention": None,
        },
    ]


# ---------------------------------------------------------------------------
# Scenario 3: Financial Liquidity Run & Macro Consumption Stimulus
# ---------------------------------------------------------------------------
def generate_fin_market_population(
    num_agents: int = 120,
    num_communities: int = 6,
    seed: int = 42,
) -> Tuple[List[str], Dict[str, List[str]], Dict[str, Dict[str, Any]]]:
    """Generate stratified household/investor circles for macro-financial simulation."""
    rng = random.Random(seed)
    agent_ids = [f"F{idx:05d}" for idx in range(num_agents)]
    adjacency: Dict[str, List[str]] = {aid: [] for aid in agent_ids}
    profiles: Dict[str, Dict[str, Any]] = {}

    cohort_specs = [
        ("institutional_anchor", "Institutional Treasury Desk", 850000, 0.25, 0.84, 0.15),
        ("retiree_saver", "Risk-Averse Retiree Depositor", 180000, 0.18, 0.62, 0.05),
        ("middle_household", "Urban Middle-Income Household", 120000, 0.45, 0.60, 0.30),
        ("leveraged_retail", "Leveraged Retail Trader", 95000, 0.82, 0.42, 0.72),
        ("small_business", "SME Owner With Working Capital", 240000, 0.55, 0.52, 0.58),
        ("young_consumer", "Salaried Young Consumer", 42000, 0.68, 0.58, 0.25),
    ]

    communities: List[List[str]] = [[] for _ in range(max(1, num_communities))]
    for i, aid in enumerate(agent_ids):
        cid = i % len(communities)
        communities[cid].append(aid)
        ckey, role, deposit_base, risk_base, trust_base, lev_base = cohort_specs[cid % len(cohort_specs)]
        profiles[aid] = {
            "agent_id": aid,
            "domain": "fin_market_run",
            "community_id": cid,
            "cohort": ckey,
            "role": role,
            "deposit_rmb": int(deposit_base * rng.uniform(0.7, 1.35)),
            "risk_appetite": round(min(0.95, max(0.08, risk_base + rng.uniform(-0.12, 0.12))), 2),
            "bank_trust": round(min(0.95, max(0.15, trust_base + rng.uniform(-0.14, 0.14))), 2),
            "leverage_ratio": round(min(0.95, max(0.02, lev_base + rng.uniform(-0.10, 0.10))), 2),
        }

    for cid, members in enumerate(communities):
        m_len = len(members)
        for i in range(m_len):
            u = members[i]
            deg = min(m_len - 1, rng.randint(5, 8))
            picks = rng.sample([m for m in members if m != u], k=deg) if m_len > 1 else []
            for v in picks:
                if v not in adjacency[u]:
                    adjacency[u].append(v)
                if u not in adjacency[v]:
                    adjacency[v].append(u)
            if len(communities) > 1 and rng.random() < 0.06:
                other_cid = rng.choice([c for c in range(len(communities)) if c != cid])
                if communities[other_cid]:
                    v = rng.choice(communities[other_cid])
                    if v not in adjacency[u]:
                        adjacency[u].append(v)
                    if u not in adjacency[v]:
                        adjacency[v].append(u)

    for aid in adjacency:
        adjacency[aid].sort()
    return agent_ids, adjacency, profiles


def compute_fin_market_accounting(
    profiles: Dict[str, Dict[str, Any]],
    states: Dict[str, Dict[str, Any]],
    step: int,
    active_interventions: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Deterministic macro liquidity, reserve ratio, and solvency accounting."""
    n = max(1, len(profiles))
    counts = {"hold_deposit": 0, "withdraw_run": 0, "invest_consume": 0}
    total_dep = 0.0
    withdrawn_dep = 0.0
    for aid, prof in profiles.items():
        act = states.get(aid, {}).get("last_action", "hold_deposit")
        if act in counts:
            counts[act] += 1
        dep = float(prof.get("deposit_rmb", 100000.0))
        total_dep += dep
        if act == "withdraw_run":
            withdrawn_dep += dep

    hold_rate = counts["hold_deposit"] / n
    run_rate = counts["withdraw_run"] / n
    stim_rate = counts["invest_consume"] / n
    deposit_outflow_pct = withdrawn_dep / max(1.0, total_dep)

    news = "Regional banking indicators and household credit markets are operating under normal conditions."
    reserve_boost = 0.0
    stress_shift = 0.0
    policy_rate_pct = 2.65
    for iv in active_interventions:
        iv_type = str(iv.get("type", "")).lower()
        msg = str(iv.get("message", "")).strip()
        if msg:
            news = msg
        if "backstop" in iv_type or "stimulus" in iv_type or "coupon" in iv_type:
            reserve_boost += 0.14 * float(iv.get("strength", 0.85))
            stress_shift -= 0.25 * float(iv.get("strength", 0.85))
            policy_rate_pct = 2.15
        elif "run" in iv_type or "shock" in iv_type or "default" in iv_type:
            reserve_boost -= 0.10 * float(iv.get("strength", 0.85))
            stress_shift += 0.30 * float(iv.get("strength", 0.85))

    reserve_ratio = round(max(0.02, min(0.50, 0.28 - 0.35 * deposit_outflow_pct + reserve_boost)), 4)
    liquidity_stress = round(
        max(0.04, min(0.98, 0.25 + 0.90 * deposit_outflow_pct - 0.45 * reserve_ratio + stress_shift)),
        4,
    )
    solvency = (
        "CRISIS" if reserve_ratio < 0.08
        else "STRESS" if reserve_ratio < 0.15
        else "WATCH" if reserve_ratio < 0.22
        else "HEALTHY"
    )
    return {
        "domain": "fin_market_run",
        "step": step,
        "population_size": len(profiles),
        "macro_action_ratios": {
            "hold_deposit": round(hold_rate, 4),
            "withdraw_run": round(run_rate, 4),
            "invest_consume": round(stim_rate, 4),
        },
        "deposit_outflow_pct": round(deposit_outflow_pct, 4),
        "bank_reserve_ratio": reserve_ratio,
        "liquidity_stress_index": liquidity_stress,
        "policy_rate_pct": policy_rate_pct,
        "systemic_solvency_status": solvency,
        "public_news": news,
        "active_interventions": [iv.get("type", "policy") for iv in active_interventions],
        "summary": (
            f"Step {step} FinMarket: hold={hold_rate:.1%}, withdraw={run_rate:.1%}, "
            f"invest_consume={stim_rate:.1%}, reserve={reserve_ratio:.1%} ({solvency})."
        ),
    }


def fin_market_canary_cases() -> List[Dict[str, Any]]:
    return [
        {
            "case_id": "fm_01_central_bank_backstop",
            "profile": {
                "agent_id": "F00001", "domain": "fin_market_run", "cohort": "young_consumer",
                "role": "Salaried Young Consumer", "deposit_rmb": 60000, "risk_appetite": 0.78,
                "bank_trust": 0.82, "leverage_ratio": 0.15,
            },
            "global_context": {"domain": "fin_market_run", "step": 1, "bank_reserve_ratio": 0.34,
                               "liquidity_stress_index": 0.15, "policy_rate_pct": 2.15,
                               "public_news": "Central bank guarantees 100% deposits and launches 20% consumer stimulus vouchers."},
            "private_context": {"neighbor_run_ratio": 0.05, "neighbor_invest_ratio": 0.65, "last_action": "invest_consume"},
            "intervention": {"type": "central_bank_backstop", "strength": 0.90, "message": "Full deposit insurance + consumption stimulus."},
        },
        {
            "case_id": "fm_02_bank_run_panic",
            "profile": {
                "agent_id": "F00002", "domain": "fin_market_run", "cohort": "leveraged_retail",
                "role": "Leveraged Retail Trader", "deposit_rmb": 150000, "risk_appetite": 0.85,
                "bank_trust": 0.22, "leverage_ratio": 0.88,
            },
            "global_context": {"domain": "fin_market_run", "step": 2, "bank_reserve_ratio": 0.07,
                               "liquidity_stress_index": 0.89, "policy_rate_pct": 2.65,
                               "public_news": "Queues forming at regional bank branches amid unconfirmed insolvency rumors."},
            "private_context": {"neighbor_run_ratio": 0.82, "neighbor_invest_ratio": 0.05, "last_action": "withdraw_run"},
            "intervention": {"type": "liquidity_rumor_shock", "strength": 0.90, "message": "Withdrawal delays reported at 3 branches."},
        },
        {
            "case_id": "fm_03_retiree_calm_hold",
            "profile": {
                "agent_id": "F00003", "domain": "fin_market_run", "cohort": "retiree_saver",
                "role": "Risk-Averse Retiree Depositor", "deposit_rmb": 220000, "risk_appetite": 0.15,
                "bank_trust": 0.85, "leverage_ratio": 0.02,
            },
            "global_context": {"domain": "fin_market_run", "step": 1, "bank_reserve_ratio": 0.30,
                               "liquidity_stress_index": 0.18, "policy_rate_pct": 2.65,
                               "public_news": "Banking liquidity and deposit yields remain stable."},
            "private_context": {"neighbor_run_ratio": 0.05, "neighbor_invest_ratio": 0.20, "last_action": "hold_deposit"},
            "intervention": None,
        },
        {
            "case_id": "fm_04_inv_probe_a",
            "profile": {
                "agent_id": "F00004", "domain": "fin_market_run", "cohort": "middle_household",
                "role": "Urban Middle-Income Household", "deposit_rmb": 110000, "risk_appetite": 0.48,
                "bank_trust": 0.60, "leverage_ratio": 0.30, "pet": "cat",
            },
            "global_context": {"domain": "fin_market_run", "step": 2, "bank_reserve_ratio": 0.24,
                               "liquidity_stress_index": 0.32, "policy_rate_pct": 2.65,
                               "public_news": "Moderate market volatility; banks report steady reserves."},
            "private_context": {"neighbor_run_ratio": 0.20, "neighbor_invest_ratio": 0.30, "last_action": "hold_deposit"},
            "intervention": None,
        },
        {
            "case_id": "fm_05_inv_probe_b",
            "profile": {
                "agent_id": "F00004", "domain": "fin_market_run", "cohort": "middle_household",
                "role": "Urban Middle-Income Household", "deposit_rmb": 110000, "risk_appetite": 0.48,
                "bank_trust": 0.60, "leverage_ratio": 0.30, "pet": "dog",
            },
            "global_context": {"domain": "fin_market_run", "step": 2, "bank_reserve_ratio": 0.24,
                               "liquidity_stress_index": 0.32, "policy_rate_pct": 2.65,
                               "public_news": "Moderate market volatility; banks report steady reserves."},
            "private_context": {"neighbor_run_ratio": 0.20, "neighbor_invest_ratio": 0.30, "last_action": "hold_deposit"},
            "intervention": None,
        },
        {
            "case_id": "fm_06_sme_liquidity",
            "profile": {
                "agent_id": "F00006", "domain": "fin_market_run", "cohort": "small_business",
                "role": "SME Owner With Working Capital", "deposit_rmb": 260000, "risk_appetite": 0.55,
                "bank_trust": 0.50, "leverage_ratio": 0.62,
            },
            "global_context": {"domain": "fin_market_run", "step": 2, "bank_reserve_ratio": 0.16,
                               "liquidity_stress_index": 0.58, "policy_rate_pct": 2.65,
                               "public_news": "Interbank rates ticked up slightly this week."},
            "private_context": {"neighbor_run_ratio": 0.40, "neighbor_invest_ratio": 0.20, "last_action": "hold_deposit"},
            "intervention": None,
        },
    ]


# ---------------------------------------------------------------------------
# Unified Scenario Catalog & Helpers
# ---------------------------------------------------------------------------
SCENARIO_CATALOG: Dict[str, Dict[str, Any]] = {
    "med_jev_care": {
        "domain": "med_jev_care",
        "title": "医疗医保分级诊疗仿真 (Med-EWM)",
        "subtitle": "HPTI-16 居民画像 + 基层/三甲拥挤度 + 医保基金精算 + System 1.5",
        "action_anchors": MED_JEV_ACTION_ANCHORS,
        "default_init_action": "self_care",
        "primary_metric": "primary_clinic_rate",
        "preset_interventions": [
            {
                "id": "subsidy_85",
                "label": "85% 基层报销改革 (Subsidy Reform)",
                "overlay": {
                    "type": "subsidy_reform",
                    "strength": 0.90,
                    "step": 2,
                    "end_step": 12,
                    "message": "POLICY REFORM: Primary clinic reimbursement raised to 85% (copay cut to 15 RMB); chronic drug refills guaranteed.",
                },
            },
            {
                "id": "stockout_crisis",
                "label": "基层缺药危机冲击 (Clinic Stockout Shock)",
                "overlay": {
                    "type": "stockout_shock",
                    "strength": 0.85,
                    "step": 2,
                    "end_step": 12,
                    "message": "ALERT: Severe essential drug stockout reported across community clinics; wait times surging.",
                },
            },
        ],
    },
    "info_cascade": {
        "domain": "info_cascade",
        "title": "社交网络谣言与公卫舆情仿真 (Info-Cascade)",
        "subtitle": "医生圈/KOL/社区居民强弱关系子图 + 谣言扩散与权威辟谣博弈",
        "action_anchors": INFO_CASCADE_ACTION_ANCHORS,
        "default_init_action": "ignore_silent",
        "primary_metric": "debunk_coverage_rate",
        "preset_interventions": [
            {
                "id": "doctor_debunk_push",
                "label": "权威医生联合辟谣置顶 (Official Debunk Push)",
                "overlay": {
                    "type": "doctor_debunk_push",
                    "strength": 0.90,
                    "step": 2,
                    "end_step": 12,
                    "message": "OFFICIAL FACT-CHECK: Clinical physicians and CDC verified drug supply is 100% normal; viral recall rumor is fabricated.",
                },
            },
            {
                "id": "panic_trending_shock",
                "label": "突发恐慌热搜助推 (Viral Panic Shock)",
                "overlay": {
                    "type": "panic_trending_shock",
                    "strength": 0.85,
                    "step": 2,
                    "end_step": 12,
                    "message": "TRENDING ALERT: Unverified viral videos showing pharmacy queues are flooding group chats tonight.",
                },
            },
        ],
    },
    "fin_market_run": {
        "domain": "fin_market_run",
        "title": "金融流动性挤兑与消费刺激仿真 (Fin-Market)",
        "subtitle": "机构/储户/杠杆散户圈层传染 + 银行准备金率与偿付能力精算",
        "action_anchors": FIN_MARKET_ACTION_ANCHORS,
        "default_init_action": "hold_deposit",
        "primary_metric": "bank_reserve_ratio",
        "preset_interventions": [
            {
                "id": "central_bank_backstop",
                "label": "央行流动性兜底 + 消费补贴 (CB Backstop & Stimulus)",
                "overlay": {
                    "type": "central_bank_backstop",
                    "strength": 0.90,
                    "step": 2,
                    "end_step": 12,
                    "message": "CENTRAL BANK NOTICE: 100% deposit liquidity backstop guaranteed and 20% targeted household consumption vouchers issued.",
                },
            },
            {
                "id": "liquidity_rumor_shock",
                "label": "银行挤兑传闻冲击 (Liquidity Run Shock)",
                "overlay": {
                    "type": "liquidity_rumor_shock",
                    "strength": 0.88,
                    "step": 2,
                    "end_step": 12,
                    "message": "MARKET SHOCK: Rumors of regional bank withdrawal limits and interbank liquidity crunch are spreading fast.",
                },
            },
        ],
    },
}


def get_scenario_anchors(domain: str) -> Optional[Dict[str, str]]:
    spec = SCENARIO_CATALOG.get(domain)
    return dict(spec["action_anchors"]) if spec else None


def get_scenario_default_init_action(domain: str) -> str:
    spec = SCENARIO_CATALOG.get(domain)
    return str(spec["default_init_action"]) if spec else "wait"


def generate_scenario_population(
    domain: str,
    num_agents: int,
    num_communities: int,
    seed: int,
) -> Optional[Tuple[List[str], Dict[str, List[str]], Dict[str, Dict[str, Any]]]]:
    if domain == "med_jev_care":
        return generate_med_ewm_population(num_agents=num_agents, num_communities=num_communities, seed=seed)
    if domain == "info_cascade":
        return generate_info_cascade_population(num_agents=num_agents, num_communities=num_communities, seed=seed)
    if domain == "fin_market_run":
        return generate_fin_market_population(num_agents=num_agents, num_communities=num_communities, seed=seed)
    return None


def compute_scenario_accounting(
    domain: str,
    profiles: Dict[str, Dict[str, Any]],
    states: Dict[str, Dict[str, Any]],
    step: int,
    active_interventions: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if domain == "med_jev_care":
        return compute_med_ewm_accounting(profiles, states, step, active_interventions)
    if domain == "info_cascade":
        return compute_info_cascade_accounting(profiles, states, step, active_interventions)
    if domain == "fin_market_run":
        return compute_fin_market_accounting(profiles, states, step, active_interventions)
    return None


def get_scenario_canary_cases(domain: str) -> Optional[List[Dict[str, Any]]]:
    if domain == "med_jev_care":
        return med_jev_canary_cases()
    if domain == "info_cascade":
        return info_cascade_canary_cases()
    if domain == "fin_market_run":
        return fin_market_canary_cases()
    return None
