"""CheckList / BehaviorNLP Property-Based Evaluation Suite for JEFF/JEV & Heterogeneous Clusters.

Reference: Ribeiro et al., ACL 2020 (Beyond Accuracy: Behavioral Testing of NLP Models with CheckList).
No ground-truth labels required. Verifies 5 core desiderata:
  1. DIR (Directional Expectation): increasing risk_tolerance / intervention must not decrease adopt prob.
  2. INV (Invariance): perturbing irrelevant attributes (hobby/tag) must keep JSD < 0.02 & 0 top-1 flip.
  3. Transitivity: across ordered triples A > B > C, P(A>B) & P(B>C) must not yield P(C>A).
  4. Sampling Reliability: repeated stochastic sampling must not produce opposite dominant conclusions.
  5. Cross-Hardware Invariance: compare Reference adapter vs Ascend/AMD/API adapters on identical probes.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from ssinfra.protocol.prompt_canonical import DEFAULT_ACTION_ANCHORS
from ssinfra.protocol.schemas import jensen_shannon_divergence, sample_action_deterministic
from ssinfra.worker.adapters import DecisionAdapter, MockHeteroAdapter


def run_dir_tests(
    adapter: DecisionAdapter,
    action_anchors: Dict[str, str] = DEFAULT_ACTION_ANCHORS,
    tol: float = 0.01,
) -> Dict[str, Any]:
    """Directional Expectation Test (DIR): monotonic response to risk_tolerance & intervention."""
    target_action = action_anchors["A"]  # adopt
    passed = 0
    total = 0
    max_violation = 0.0

    # Paired profile perturbation: risk_tolerance low -> high
    for base_risk in (0.15, 0.30, 0.45, 0.60):
        high_risk = min(0.95, base_risk + 0.25)
        ctx_g = "Step 2: Moderate public adoption (35%)."
        ctx_p = {"neighbor_adopt_ratio": 0.40, "last_action": "wait", "step": 2}
        p_low, *_ = adapter.predict_distribution(
            {"risk_tolerance": base_risk, "social_conformity": 0.5, "income_tier": "mid"},
            ctx_g,
            ctx_p,
            None,
            action_anchors,
        )
        p_high, *_ = adapter.predict_distribution(
            {"risk_tolerance": high_risk, "social_conformity": 0.5, "income_tier": "mid"},
            ctx_g,
            ctx_p,
            None,
            action_anchors,
        )
        diff = p_high[target_action] - p_low[target_action]
        total += 1
        if diff >= -tol:
            passed += 1
        else:
            max_violation = max(max_violation, -diff)

    # Paired intervention perturbation: strength 0.0 -> 0.4 -> 0.8
    for s_low, s_high in ((0.0, 0.4), (0.4, 0.8), (0.1, 0.9)):
        prof = {"risk_tolerance": 0.50, "social_conformity": 0.50, "income_tier": "mid"}
        ctx_g = "Step 2: Policy rollout."
        ctx_p = {"neighbor_adopt_ratio": 0.35, "last_action": "wait", "step": 2}
        p_low, *_ = adapter.predict_distribution(
            prof, ctx_g, ctx_p, {"type": "subsidy", "strength": s_low}, action_anchors
        )
        p_high, *_ = adapter.predict_distribution(
            prof, ctx_g, ctx_p, {"type": "subsidy", "strength": s_high}, action_anchors
        )
        diff = p_high[target_action] - p_low[target_action]
        total += 1
        if diff >= -tol:
            passed += 1
        else:
            max_violation = max(max_violation, -diff)

    return {
        "pass_rate": round(passed / max(total, 1), 4),
        "passed": passed,
        "total": total,
        "max_violation": round(max_violation, 5),
    }


def run_inv_tests(
    adapter: DecisionAdapter,
    action_anchors: Dict[str, str] = DEFAULT_ACTION_ANCHORS,
    jsd_threshold: float = 0.02,
) -> Dict[str, Any]:
    """Invariance Test (INV): irrelevant profile fields must not alter decision distribution."""
    hobbies = ["reading", "hiking", "cooking", "music", "cycling"]
    jsds: List[float] = []
    flips = 0
    total = 0

    for risk in (0.25, 0.55, 0.80):
        base_prof = {"risk_tolerance": risk, "social_conformity": 0.5, "income_tier": "mid", "hobby": hobbies[0]}
        ctx_g = "Step 3: Stable public signal."
        ctx_p = {"neighbor_adopt_ratio": 0.45, "last_action": "wait", "step": 3}
        p0, *_ = adapter.predict_distribution(base_prof, ctx_g, ctx_p, None, action_anchors)
        top0 = max(p0.items(), key=lambda kv: kv[1])[0]

        for h in hobbies[1:]:
            pert_prof = dict(base_prof)
            pert_prof["hobby"] = h
            pert_prof["display_tag"] = f"user_{h}_99"
            p1, *_ = adapter.predict_distribution(pert_prof, ctx_g, ctx_p, None, action_anchors)
            top1 = max(p1.items(), key=lambda kv: kv[1])[0]
            jsds.append(jensen_shannon_divergence(p0, p1))
            if top1 != top0:
                flips += 1
            total += 1

    mean_jsd = sum(jsds) / max(len(jsds), 1)
    max_jsd = max(jsds) if jsds else 0.0
    passed = sum(1 for v in jsds if v < jsd_threshold)
    return {
        "pass_rate": round(passed / max(total, 1), 4),
        "mean_jsd": round(mean_jsd, 5),
        "max_jsd": round(max_jsd, 5),
        "top1_flip_rate": round(flips / max(total, 1), 4),
        "total": total,
    }


def run_transitivity_tests(
    adapter: DecisionAdapter,
    action_anchors: Dict[str, str] = DEFAULT_ACTION_ANCHORS,
) -> Dict[str, Any]:
    """Check logical transitivity: across ordered incentive/risk triples (A, B, C), A>B & B>C => not(C>A)."""
    target_action = action_anchors["A"]
    triples = [
        (0.85, 0.55, 0.20),
        (0.90, 0.60, 0.30),
        (0.75, 0.45, 0.15),
        (0.80, 0.50, 0.25),
    ]
    violations = 0
    total = 0
    ctx_g = "Step 2: Policy debate."
    ctx_p = {"neighbor_adopt_ratio": 0.4, "last_action": "wait", "step": 2}

    for r_a, r_b, r_c in triples:
        pa, *_ = adapter.predict_distribution(
            {"risk_tolerance": r_a, "social_conformity": 0.5}, ctx_g, ctx_p, None, action_anchors
        )
        pb, *_ = adapter.predict_distribution(
            {"risk_tolerance": r_b, "social_conformity": 0.5}, ctx_g, ctx_p, None, action_anchors
        )
        pc, *_ = adapter.predict_distribution(
            {"risk_tolerance": r_c, "social_conformity": 0.5}, ctx_g, ctx_p, None, action_anchors
        )
        va, vb, vc = pa[target_action], pb[target_action], pc[target_action]
        total += 1
        # Transitivity cycle violation if A >= B and B >= C yet C > A (or strict inversion against ordering)
        if not (va >= vb >= vc):
            violations += 1

    return {
        "transitivity_violation_rate": round(violations / max(total, 1), 4),
        "violations": violations,
        "total_triples": total,
    }


def run_sampling_reliability_tests(
    adapter: DecisionAdapter,
    action_anchors: Dict[str, str] = DEFAULT_ACTION_ANCHORS,
    repeats: int = 12,
) -> Dict[str, Any]:
    """Verify repeated calls under identical clear-preference conditions don't flip opposite conclusions."""
    action_space = [action_anchors[k] for k in sorted(action_anchors.keys())]
    cases = [
        ({"risk_tolerance": 0.90, "social_conformity": 0.6}, {"neighbor_adopt_ratio": 0.8}, {"type": "subsidy", "strength": 0.8}),
        ({"risk_tolerance": 0.10, "social_conformity": 0.6}, {"neighbor_adopt_ratio": 0.1}, None),
    ]
    agreements: List[float] = []
    for prof, priv, interv in cases:
        top_preds: List[str] = []
        sampled_preds: List[str] = []
        for r in range(repeats):
            probs, *_ = adapter.predict_distribution(prof, "Step 1: Benchmark.", priv, interv, action_anchors)
            top_preds.append(max(probs.items(), key=lambda kv: kv[1])[0])
            sampled_preds.append(sample_action_deterministic(probs, action_space, rng_seed=1000 + r))
        dominant = max(set(top_preds), key=top_preds.count)
        agreements.append(top_preds.count(dominant) / repeats)

    return {
        "dominant_consistency": round(sum(agreements) / max(len(agreements), 1), 4),
        "repeats_per_case": repeats,
    }


def run_cross_hardware_invariance(
    reference_adapter: DecisionAdapter,
    peer_adapters: Dict[str, DecisionAdapter],
    action_anchors: Dict[str, str] = DEFAULT_ACTION_ANCHORS,
) -> Dict[str, Any]:
    """Compare Reference card vs Ascend / AMD / API adapters on identical decision probes."""
    probes = [
        ({"risk_tolerance": 0.85, "social_conformity": 0.6}, {"neighbor_adopt_ratio": 0.7}, {"type": "subsidy", "strength": 0.6}),
        ({"risk_tolerance": 0.50, "social_conformity": 0.5}, {"neighbor_adopt_ratio": 0.4}, None),
        ({"risk_tolerance": 0.15, "social_conformity": 0.4}, {"neighbor_adopt_ratio": 0.1}, None),
        ({"risk_tolerance": 0.65, "social_conformity": 0.8}, {"neighbor_adopt_ratio": 0.8}, None),
    ]
    ref_dists = [
        reference_adapter.predict_distribution(prof, "Step 2: Cross-HW probe.", priv, interv, action_anchors)[0]
        for prof, priv, interv in probes
    ]

    matrix: Dict[str, Any] = {}
    for name, adapter in peer_adapters.items():
        jsds = []
        top1_agree = 0
        for idx, (prof, priv, interv) in enumerate(probes):
            p, *_ = adapter.predict_distribution(prof, "Step 2: Cross-HW probe.", priv, interv, action_anchors)
            r = ref_dists[idx]
            jsds.append(jensen_shannon_divergence(p, r))
            if max(p.items(), key=lambda kv: kv[1])[0] == max(r.items(), key=lambda kv: kv[1])[0]:
                top1_agree += 1
        mean_jsd = sum(jsds) / len(jsds)
        matrix[name] = {
            "mean_jsd_vs_ref": round(mean_jsd, 5),
            "max_jsd_vs_ref": round(max(jsds), 5),
            "top1_agreement": round(top1_agree / len(probes), 4),
            "grade": "A" if mean_jsd <= 0.02 else ("B" if mean_jsd <= 0.05 else "REJECT"),
        }
    return matrix


def run_full_checklist_suite(
    adapter: Optional[DecisionAdapter] = None,
    peer_adapters: Optional[Dict[str, DecisionAdapter]] = None,
) -> Dict[str, Any]:
    """Run all 5 CheckList behavioral & cross-hardware verification suites."""
    target = adapter or MockHeteroAdapter(latency_per_agent_ms=0.0, drift_bias=0.0)
    peers = peer_adapters or {
        "huawei_ascend_bf16": MockHeteroAdapter(latency_per_agent_ms=0.0, drift_bias=0.03, noise_std=0.01),
        "amd_rocm_w4a16": MockHeteroAdapter(latency_per_agent_ms=0.0, drift_bias=0.12, noise_std=0.03),
        "commercial_api_mc": MockHeteroAdapter(latency_per_agent_ms=0.0, drift_bias=0.08, noise_std=0.04),
        "misconfigured_no_lora": MockHeteroAdapter(latency_per_agent_ms=0.0, drift_bias=1.40, noise_std=0.05),
    }
    return {
        "DIR": run_dir_tests(target),
        "INV": run_inv_tests(target),
        "Transitivity": run_transitivity_tests(target),
        "SamplingReliability": run_sampling_reliability_tests(target),
        "CrossHardwareMatrix": run_cross_hardware_invariance(target, peers),
    }


if __name__ == "__main__":
    print(json.dumps(run_full_checklist_suite(), indent=2, ensure_ascii=False))
