"""Comprehensive verification suite for the SocietyIR v1.1 Behavioral Strategy Algebra.

Verifies:
1. Engine-owned immutable COW memory (`BehaviorState`, `BehaviorMemoryStore`) & rollback.
2. Bounded zero-eval Action Space Algebra (`static_list`, `enumerate`, `discrete_grid`,
   `bounded_product`, `filter`, `rank`, `top_k`, `sample_without_replacement`, `outside_option`).
3. All 13 psychology/behavioral models & presets (`B1-B13`) with exact mathematical invariants:
   - Exact Tversky-Kahneman (1992) CPT (split-branch invariance, permutation invariance,
     linear-EU degeneration, separate gain/loss cumulation, Ingersoll 2008 gamma >= 0.30 guard).
   - Simon (1955) satisficing search order, exhaustion fallbacks, adaptive aspiration.
   - Social conformity separating `private_belief != public_expression != observed_majority`.
   - Fehr-Schmidt inequity aversion & Rabin/Falk-Fischbacher intent-sensitive reciprocity.
   - Camerer-Ho EWA (`chosen_only` vs authorized counterfactual boundary + `N_max` clamp).
   - Deffuant-Weisbuch bounded confidence + Lord-Ross-Lepper bias + Festinger dissonance.
   - Ajzen TPB additive decomposition.
   - Laibson hyperbolic discounting + O'Donoghue-Rabin `beta_hat` sophistication.
   - Nagel/CHC Level-k recursion & McKelvey-Palfrey explicit QRE fixed-point solver.
   - Discrete Bayesian belief updating feeding downstream valuation.
   - Tajfel-Turner / Akerlof-Kranton social identity & B13 consideration-set filtering.
4. Per-candidate CRN-stable Gumbel-max sampling in strict open-interval `(0, 1)`.
5. Combinators (`utility_blend` != `policy_mixture`, `dual_system_switch`, `regime_switch`
   with hysteresis, `habit_inertia` with strict `last_selected`/`last_admitted`/`last_successful`).
6. Domain Renaming Invariance (`buy -> action_17`, `stock -> object_x`, `trader -> role_03`)
   and static zero-eval / zero-domain-hardcoding audit of `societyir/behavior/`.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import random
import pytest

from societyir.behavior import (
    BehaviorConfigError,
    BehaviorEvaluationError,
    BehaviorMemoryStore,
    BehaviorState,
    BehaviorStateDelta,
    CandidateAction,
    DeclarativeBehaviorPolicy,
    EvalContext,
    FeedbackBundle,
    OutcomeBranch,
    PRESET_IDS,
    compile_decision_spec,
    compute_bayesian_posterior,
    compute_bounded_confidence_update,
    compute_cpt_value,
    expand_presets,
    generate_candidates,
    gumbel_noise_from_u64,
    open_unit_uniform_from_u64,
    solve_qre,
)
from societyir.experiment.random_streams import AddressedRNG


# ---------------------------------------------------------------------------
# 1. Engine-Owned COW Immutable Memory & Strict Open-Interval Numerics
# ---------------------------------------------------------------------------


def test_memory_store_immutability_cow_rollback_and_snapshot() -> None:
    store0 = BehaviorMemoryStore()
    d1 = BehaviorStateDelta(
        agent_id="a1",
        decision_id="dec_1",
        node_id="node_a",
        slot_updates={"aspiration": 10.5, "nested": {"k": [1, 2]}},
        expected_version=0,
        updated_tick=1,
    )
    d2 = BehaviorStateDelta(
        agent_id="a1",
        decision_id="dec_2",
        node_id="node_a",
        slot_updates={"aspiration": 99.0},
        expected_version=0,
        updated_tick=1,
    )
    store1 = store0.apply_deltas([d1, d2])

    # Pure COW: store0 is completely unchanged (rollback safety)
    assert len(store0) == 0
    assert len(store1) == 2

    # Separate (agent_id, decision_id, node_id) namespaces never collide
    st1 = store1.get("a1", "dec_1", "node_a")
    st2 = store1.get("a1", "dec_2", "node_a")
    assert st1 is not None and st2 is not None
    assert st1.slots["aspiration"] == 10.5
    assert st2.slots["aspiration"] == 99.0
    assert st1.state_version == 1

    # Deep immutability: mutating slots or nested mappings must fail
    with pytest.raises(TypeError):
        st1.slots["aspiration"] = 0.0  # type: ignore[index]
    with pytest.raises(TypeError):
        st1.slots["nested"]["k"] = []  # type: ignore[index]

    # Optimistic version conflict is rejected
    stale_delta = BehaviorStateDelta(
        agent_id="a1",
        decision_id="dec_1",
        node_id="node_a",
        slot_updates={"aspiration": 11.0},
        expected_version=0,  # stale, actual is 1
        updated_tick=2,
    )
    with pytest.raises(BehaviorEvaluationError, match="version conflict"):
        store1.apply_deltas([stale_delta])

    # Clone, snapshot round-trip, and order-independent digest
    cloned = store1.clone()
    assert cloned == store1
    assert cloned.digest() == store1.digest()
    snap = store1.snapshot_dict()
    restored = BehaviorMemoryStore.from_snapshot_dict(snap)
    assert restored == store1
    assert restored.digest() == store1.digest()

    # Applying same deltas in reversed order yields identical canonical digest
    store1_rev = store0.apply_deltas([d2, d1])
    assert store1_rev.digest() == store1.digest()


def test_open_unit_uniform_and_gumbel_boundary_safety() -> None:
    for edge in (0, 1, (1 << 63), (1 << 64) - 2, (1 << 64) - 1):
        u = open_unit_uniform_from_u64(edge)
        assert 0.0 < u < 1.0
        g = gumbel_noise_from_u64(edge)
        assert math.isfinite(g)


# ---------------------------------------------------------------------------
# 2. Bounded Action Space Algebra
# ---------------------------------------------------------------------------


def test_action_space_enumerate_grid_product_pipeline_and_security() -> None:
    rng = AddressedRNG(experiment_seed=42)
    obs = {
        "self": {"budget": 100},
        "public": {"min_val": 10, "max_val": 50},
        "candidates": [
            {"id": "c1", "visible": True, "score": 30, "cost": 20},
            {"id": "c2", "visible": False, "score": 99, "cost": 10},
            {"id": "c3", "visible": True, "score": 80, "cost": 40},
            {"id": "c4", "visible": True, "score": 50, "cost": 15},
            {"id": "c5", "visible": True, "score": 60, "cost": 25},
        ],
    }
    ctx = EvalContext(
        agent_id="u1",
        decision_id="d_enum",
        logical_time=(3, 2, 0),
        observation=obs,
        memory=BehaviorMemoryStore(),
        rng=rng,
    )

    # Enumerate + filter + top_k + outside_option + features + outcome_stream
    cands = generate_candidates(
        {
            "generator": "enumerate",
            "source": "obs.candidates",
            "identity": "'act:' + candidate.id",
            "filter": "candidate.visible == true",
            "max_candidates": 10,
            "template": {
                "intent_type": "verb_select",
                "payload": {"target": {"expr": "candidate.id"}, "net": {"expr": "candidate.score - candidate.cost"}},
            },
            "top_k": {"k": 2, "by": "candidate.score"},
            "outside_option": {"action_id": "opt_out", "intent_type": "verb_pass", "utility": 5},
        },
        ctx,
        features_spec={"net_score": "candidate.score - candidate.cost"},
        outcome_stream_spec=["candidate.score", "candidate.cost * -1"],
    )
    assert [c.action_id for c in cands] == ["act:c3", "act:c5", "opt_out"]
    assert cands[0].payload["target"] == "c3"
    assert cands[0].features["net_score"] == 40
    assert cands[0].outcome_stream == (80.0, -40.0)
    assert cands[2].is_outside_option is True

    # Discrete grid with SafeExpr bounds
    grid_cands = generate_candidates(
        {
            "generator": "discrete_grid",
            "min_expr": "public.min_val",
            "max_expr": "public.max_val",
            "step": 10,
            "param_name": "level",
            "intent_type": "verb_bid",
        },
        ctx,
    )
    assert [c.payload["level"] for c in grid_cands] == [10, 20, 30, 40, 50]

    # Bounded Cartesian product
    prod_cands = generate_candidates(
        {
            "generator": "bounded_product",
            "dim_a": {"name": "obj", "values": ["x", "y"]},
            "dim_b": {"name": "qty", "min": 1, "max": 3, "step": 1},
            "intent_type": "verb_order",
        },
        ctx,
    )
    assert len(prod_cands) == 6
    assert prod_cands[0].payload == {"obj": "x", "qty": 1}

    # CRN-stable sample_without_replacement is permutation-invariant
    obs_rev = {**obs, "candidates": list(reversed(obs["candidates"]))}
    ctx_rev = EvalContext(
        agent_id="u1",
        decision_id="d_enum",
        logical_time=(3, 2, 0),
        observation=obs_rev,
        memory=BehaviorMemoryStore(),
        rng=rng,
    )
    swr_spec = {
        "generator": "enumerate",
        "source": "obs.candidates",
        "identity": "candidate.id",
        "intent_type": "verb_pick",
        "sample_without_replacement": {"k": 2},
    }
    s1 = generate_candidates(swr_spec, ctx)
    s2 = generate_candidates(swr_spec, ctx_rev)
    assert [c.action_id for c in s1] == [c.action_id for c in s2]

    # Hard cap > 128 rejected statically
    with pytest.raises(BehaviorConfigError, match="hard cap"):
        generate_candidates({"generator": "discrete_grid", "min": 0, "max": 200, "step": 1, "max_candidates": 200, "intent_type": "v"}, ctx)

    # Zero-eval security: unsafe expression rejected statically
    with pytest.raises(BehaviorConfigError):
        compile_decision_spec(
            {
                "decision_id": "bad",
                "action_space": {"generator": "static_list", "candidates": [{"action_id": "a", "intent_type": "v"}]},
                "features": {"exploit": "__import__('os').system('echo pwn')"},
                "strategy": {"op": "std.choice.argmax@1", "input": {"op": "std.value.additive@1", "terms": [{"feature": "exploit", "weight": 1.0}]}},
            }
        )


# ---------------------------------------------------------------------------
# 3. B1 Expected Utility & Per-Candidate CRN-Stable Gumbel-Max
# ---------------------------------------------------------------------------


def test_b1_expected_utility_and_gumbel_crn_candidate_invariance() -> None:
    spec_2 = {
        "decision_id": "eu_test",
        "action_space": {
            "generator": "static_list",
            "candidates": [
                {"action_id": "opt_a", "intent_type": "act", "outcomes": [{"prob": 0.5, "payoff": 10}, {"prob": 0.5, "payoff": 0}]},
                {"action_id": "opt_b", "intent_type": "act", "outcomes": [{"prob": 1.0, "payoff": 4}]},
            ],
        },
        "strategy": {"preset": "preset.expected_utility_logit@1", "temperature": 2.0},
    }
    spec_3 = {
        **spec_2,
        "action_space": {
            "generator": "static_list",
            "candidates": [
                *spec_2["action_space"]["candidates"],
                {"action_id": "opt_c_dominated", "intent_type": "act", "outcomes": [{"prob": 1.0, "payoff": -1000}]},
            ],
        },
    }
    p2 = DeclarativeBehaviorPolicy(spec_2)
    p3 = DeclarativeBehaviorPolicy(spec_3)

    # Verify exact EU values & softmax probabilities, plus IIA under CRN Gumbel-max
    counts = {"opt_a": 0, "opt_b": 0}
    n_trials = 2000
    for seed in range(n_trials):
        rng = AddressedRNG(experiment_seed=1000 + seed)
        r2 = p2.evaluate("ag1", {}, BehaviorMemoryStore(), rng, (0, 2, 0))
        r3 = p3.evaluate("ag1", {}, BehaviorMemoryStore(), rng, (0, 2, 0))
        # Adding a heavily dominated candidate NEVER alters the surviving choice!
        assert r2.selected_action_id == r3.selected_action_id
        counts[r2.selected_action_id] += 1

    # Expected utility: opt_a = 5.0, opt_b = 4.0 -> P(opt_a) = exp(2.5) / (exp(2.5) + exp(2.0))
    expected_p_a = math.exp(5.0 / 2.0) / (math.exp(5.0 / 2.0) + math.exp(4.0 / 2.0))
    sample_r = p2.evaluate("ag1", {}, BehaviorMemoryStore(), AddressedRNG(1), (0, 2, 0))
    assert sample_r.attribution.utilities["opt_a"] == pytest.approx(5.0)
    assert sample_r.attribution.utilities["opt_b"] == pytest.approx(4.0)
    assert sample_r.action_distribution["opt_a"] == pytest.approx(expected_p_a, rel=1e-9)
    assert abs((counts["opt_a"] / n_trials) - expected_p_a) < 0.03


# ---------------------------------------------------------------------------
# 4. B2 Exact Tversky & Kahneman (1992) Cumulative Prospect Theory
# ---------------------------------------------------------------------------


def test_b2_cpt_exact_mathematical_invariants_and_guards() -> None:
    # 1. Split-branch invariance (fails under naive pointwise w(p)*v(z), holds exactly under CPT!)
    base = [
        OutcomeBranch(0.4, 100.0),
        OutcomeBranch(0.3, 40.0),
        OutcomeBranch(0.3, -50.0),
    ]
    split = [
        OutcomeBranch(0.15, 100.0),
        OutcomeBranch(0.25, 100.0),
        OutcomeBranch(0.10, 40.0),
        OutcomeBranch(0.20, 40.0),
        OutcomeBranch(0.12, -50.0),
        OutcomeBranch(0.18, -50.0),
    ]
    v_base = compute_cpt_value(base)
    v_split = compute_cpt_value(split)
    assert v_base == pytest.approx(v_split, abs=1e-12)

    # Confirm CPT strictly differs from naive pointwise sum w(p_j) v(z_j)
    from societyir.behavior.operators import tk_probability_weight

    naive = (
        tk_probability_weight(0.4, 0.61) * (100.0**0.88)
        + tk_probability_weight(0.3, 0.61) * (40.0**0.88)
        - 2.25 * tk_probability_weight(0.3, 0.69) * (50.0**0.88)
    )
    assert abs(v_base - naive) > 1.0

    # 2. Permutation invariance
    shuf = list(split)
    random.Random(7).shuffle(shuf)
    assert compute_cpt_value(shuf) == pytest.approx(v_base, abs=1e-12)

    # 3. Linear-EU degeneration: alpha=beta=lambda=gamma_gain=gamma_loss=1.0
    eu_expected = 0.4 * 100.0 + 0.3 * 40.0 + 0.3 * (-50.0)
    v_deg = compute_cpt_value(
        base, alpha=1.0, beta=1.0, loss_aversion=1.0, gamma_gain=1.0, gamma_loss=1.0, reference_point=0.0
    )
    assert v_deg == pytest.approx(eu_expected, abs=1e-12)

    # 4. Separate gain/loss cumulation (exact analytical formula check)
    # Gains: (40, p=0.3), (100, p=0.4) -> pi+(100)=w+(0.4), pi+(40)=w+(0.7)-w+(0.4)
    # Losses: (-50, p=0.3) -> pi-(-50)=w-(0.3)
    expected_cpt = (
        tk_probability_weight(0.4, 0.61) * (100.0**0.88)
        + (tk_probability_weight(0.7, 0.61) - tk_probability_weight(0.4, 0.61)) * (40.0**0.88)
        - 2.25 * tk_probability_weight(0.3, 0.69) * (50.0**0.88)
    )
    assert v_base == pytest.approx(expected_cpt, abs=1e-12)

    # 5. Ingersoll (2008) monotonicity guard: gamma < 0.30 strictly rejected
    with pytest.raises(BehaviorConfigError, match="Ingersoll"):
        compute_cpt_value(base, gamma_gain=0.25)
    with pytest.raises(BehaviorConfigError, match="Ingersoll"):
        compute_cpt_value(base, gamma_loss=0.27)
    with pytest.raises(BehaviorConfigError, match="Ingersoll"):
        compile_decision_spec(
            {
                "decision_id": "bad_cpt",
                "action_space": {"generator": "static_list", "candidates": [{"action_id": "a", "intent_type": "v", "outcomes": [{"prob": 1.0, "payoff": 1.0}]}]},
                "strategy": {"preset": "preset.prospect_theory@1", "gamma_gain": 0.20},
            }
        )

    # 6. Invalid probabilities rejected
    with pytest.raises(BehaviorEvaluationError, match="negative probability"):
        compute_cpt_value([OutcomeBranch(-0.1, 10.0), OutcomeBranch(1.1, 20.0)])
    with pytest.raises(BehaviorEvaluationError, match="sum to 1.0"):
        compute_cpt_value([OutcomeBranch(0.4, 10.0), OutcomeBranch(0.4, 20.0)])


# ---------------------------------------------------------------------------
# 5. B3 Simon Satisficing & Adaptive Aspiration
# ---------------------------------------------------------------------------


def test_b3_simon_satisficing_search_and_aspiration_learning() -> None:
    spec = {
        "decision_id": "sat_search",
        "action_space": {
            "generator": "static_list",
            "candidates": [
                {"action_id": "a1", "intent_type": "pick", "features": {"utility": 4.0}},
                {"action_id": "a2", "intent_type": "pick", "features": {"utility": 7.5}},
                {"action_id": "a3", "intent_type": "pick", "features": {"utility": 12.0}},
            ],
            "outside_option": {"action_id": "skip", "intent_type": "pass", "utility": 0.0},
        },
        "strategy": {
            "preset": "preset.satisficing@1",
            "search_order": "declared",
            "max_search": 2,
            "initial_aspiration": 7.0,
            "adaptation_rate_bp": 5000,
            "on_exhaustion": "outside_option",
        },
    }
    policy = DeclarativeBehaviorPolicy(spec)
    rng = AddressedRNG(99)
    mem = BehaviorMemoryStore()

    # Declared order inspects a1 (4.0 < 7.0), then a2 (7.5 >= 7.0) -> stops at a2 (NOT a3=12.0!)
    prop1 = policy.evaluate("ag1", {}, mem, rng, (1, 2, 0))
    assert prop1.selected_action_id == "a2"
    assert prop1.attribution.diagnostics["satisfied"] is True
    assert prop1.attribution.diagnostics["inspected_count"] == 2

    # Adaptive aspiration learning: realized reward = 15.0 -> h_next = 0.5*7.0 + 0.5*15.0 = 11.0
    fb = FeedbackBundle(
        decision_key=("ag1", "sat_search", 1),
        intent_id="i1",
        institution_id="inst",
        admitted=True,
        realized_reward=15.0,
        feedback_time=(1, 5, 0),
        selected_action_id="a2",
    )
    deltas = policy.transition("ag1", mem, prop1, fb)
    mem2 = mem.apply_deltas(deltas)

    # Now h = 11.0, max_search = 2 only sees a1 (4.0) and a2 (7.5) -> exhausted -> outside_option "skip"!
    prop2 = policy.evaluate("ag1", {}, mem2, rng, (2, 2, 0))
    assert prop2.selected_action_id == "skip"
    assert prop2.attribution.diagnostics["satisfied"] is False
    assert prop2.attribution.diagnostics["aspiration"] == pytest.approx(11.0)


# ---------------------------------------------------------------------------
# 6. B4 Social Conformity (Normative / Threshold / Spiral of Silence)
# ---------------------------------------------------------------------------


def test_b4_social_conformity_three_mechanisms() -> None:
    rng = AddressedRNG(7)
    # Spiral of silence: agent privately holds stance 0.0, observed majority is 1.0, high fear -> stays silent!
    sos_spec = {
        "decision_id": "sos",
        "action_space": {
            "generator": "static_list",
            "candidates": [
                {"action_id": "speak_0", "intent_type": "speak", "features": {"public_expression": 0.0}},
                {"action_id": "speak_1", "intent_type": "speak", "features": {"public_expression": 1.0}},
            ],
            "outside_option": {"action_id": "silent", "intent_type": "silence"},
        },
        "strategy": {
            "preset": "preset.social_conformity@1",
            "mechanism": "spiral_of_silence",
            "choice": "argmax",
            "private_belief_expr": "self.private_belief",
            "observed_majority_expr": "public.majority_stance",
            "conformity_weight": 2.0,
            "fear_of_isolation": 1.5,
            "authenticity_weight": 0.6,
            "silence_utility": 0.1,
        },
    }
    sos_pol = DeclarativeBehaviorPolicy(sos_spec)
    # Minority private belief (0.0) vs majority (1.0): speaking authentically gets -3.0 + 0.6 = -2.4, silence gets +0.1
    r_minority = sos_pol.evaluate(
        "ag1", {"self": {"private_belief": 0.0}, "public": {"majority_stance": 1.0}}, BehaviorMemoryStore(), rng, (0, 2, 0)
    )
    assert r_minority.selected_action_id == "silent"
    # Aligned private belief (1.0) vs majority (1.0): speaking authentically gets 0.0 + 0.6 = +0.6 > +0.1
    r_majority = sos_pol.evaluate(
        "ag1", {"self": {"private_belief": 1.0}, "public": {"majority_stance": 1.0}}, BehaviorMemoryStore(), rng, (0, 2, 0)
    )
    assert r_majority.selected_action_id == "speak_1"

    # Threshold adoption flips strictly at threshold
    thresh_spec = {
        "decision_id": "thresh",
        "action_space": {
            "generator": "static_list",
            "candidates": [
                {"action_id": "adopt", "intent_type": "join", "features": {"is_adopt": True}},
                {"action_id": "wait", "intent_type": "hold", "features": {"is_adopt": False}},
            ],
        },
        "strategy": {
            "preset": "preset.social_conformity@1",
            "mechanism": "threshold_adoption",
            "choice": "argmax",
            "adoption_rate_expr": "public.adopt_rate",
            "threshold": 0.4,
            "adopt_bonus": 1.0,
        },
    }
    t_pol = DeclarativeBehaviorPolicy(thresh_spec)
    assert t_pol.evaluate("a", {"public": {"adopt_rate": 0.3}}, BehaviorMemoryStore(), rng, (0, 2, 0)).selected_action_id == "wait"
    assert t_pol.evaluate("a", {"public": {"adopt_rate": 0.4}}, BehaviorMemoryStore(), rng, (0, 2, 0)).selected_action_id == "adopt"


# ---------------------------------------------------------------------------
# 7. B5 Fairness (Fehr-Schmidt) & Intent-Sensitive Reciprocity
# ---------------------------------------------------------------------------


def test_b5_inequity_aversion_and_intent_sensitive_reciprocity() -> None:
    # Invalid Fehr-Schmidt params rejected (alpha < beta or beta >= 1)
    with pytest.raises(BehaviorConfigError, match="Fehr-Schmidt"):
        compile_decision_spec(
            {
                "decision_id": "bad_fs",
                "action_space": {"generator": "static_list", "candidates": [{"action_id": "a", "intent_type": "v"}]},
                "strategy": {"preset": "preset.fairness_reciprocity@1", "alpha": 0.2, "beta": 0.5},
            }
        )

    # Identical payoff inequality, different intentionality (random=0.0 vs intentional=1.0)
    spec = {
        "decision_id": "recip",
        "action_space": {
            "generator": "static_list",
            "candidates": [
                {"action_id": "cooperate", "intent_type": "act", "features": {"own_payoff": 5.0, "peer_payoff": 8.0, "action_kindness": 1.0}},
                {"action_id": "punish", "intent_type": "act", "features": {"own_payoff": 4.0, "peer_payoff": 2.0, "action_kindness": -1.0}},
            ],
        },
        "strategy": {
            "preset": "preset.fairness_reciprocity@1",
            "choice": "argmax",
            "inequity_weight": 0.0,
            "reciprocity_blend_weight": 1.0,
            "reciprocity_weight": 3.0,
            "peer_kindness_expr": "public.peer_kindness",
            "intent_weight_expr": "public.intent_weight",
        },
    }
    pol = DeclarativeBehaviorPolicy(spec)
    rng = AddressedRNG(11)
    # Random bad luck (intent_weight=0.0): no reciprocity penalty -> chooses higher own_payoff ("cooperate")
    r_rand = pol.evaluate("ag1", {"public": {"peer_kindness": -0.8, "intent_weight": 0.0}}, BehaviorMemoryStore(), rng, (0, 2, 0))
    assert r_rand.selected_action_id == "cooperate"
    # Intentional unkindness (intent_weight=1.0): reciprocity rewards punishing unkind peer!
    r_int = pol.evaluate("ag1", {"public": {"peer_kindness": -0.8, "intent_weight": 1.0}}, BehaviorMemoryStore(), rng, (0, 2, 0))
    assert r_int.selected_action_id == "punish"


# ---------------------------------------------------------------------------
# 8. B6 EWA Learning (Chosen-Only vs Authorized Counterfactual + N_max Clamp)
# ---------------------------------------------------------------------------


def test_b6_ewa_chosen_only_vs_counterfactual_and_n_max_clamp() -> None:
    # Reject counterfactual mode without authorized counterfactual_source
    with pytest.raises(BehaviorConfigError, match="counterfactual_source"):
        compile_decision_spec(
            {
                "decision_id": "bad_ewa",
                "action_space": {"generator": "static_list", "candidates": [{"action_id": "a", "intent_type": "v"}]},
                "strategy": {
                    "preset": "preset.ewa_learning@1",
                    "feedback_mode": "counterfactual",
                    "counterfactual_source": "none",
                },
            }
        )

    base_cands = [
        {"action_id": "arm_1", "intent_type": "pull"},
        {"action_id": "arm_2", "intent_type": "pull"},
    ]
    pol_chosen = DeclarativeBehaviorPolicy(
        {
            "decision_id": "ewa_c",
            "action_space": {"generator": "static_list", "candidates": base_cands},
            "strategy": {
                "preset": "preset.ewa_learning@1",
                "choice": "argmax",
                "rho": 1.0,
                "phi": 0.8,
                "delta": 0.5,  # MUST be ignored in chosen_only mode!
                "N_max": 3.0,
                "feedback_mode": "chosen_only",
                "counterfactual_source": "none",
            },
        }
    )
    pol_cf = DeclarativeBehaviorPolicy(
        {
            "decision_id": "ewa_cf",
            "action_space": {"generator": "static_list", "candidates": base_cands},
            "strategy": {
                "preset": "preset.ewa_learning@1",
                "choice": "argmax",
                "rho": 1.0,
                "phi": 0.8,
                "delta": 0.5,
                "N_max": 3.0,
                "feedback_mode": "counterfactual",
                "counterfactual_source": "institution_published_feedback",
            },
        }
    )

    fb = FeedbackBundle(
        decision_key=("ag1", "ewa", 1),
        intent_id="i1",
        institution_id="inst",
        admitted=True,
        realized_reward=2.0,
        counterfactual_rewards={"arm_1": 2.0, "arm_2": 100.0},
        feedback_time=(1, 5, 0),
        selected_action_id="arm_1",
    )

    # Chosen-only MUST NOT peek at arm_2's counterfactual reward 100.0!
    mem_c = BehaviorMemoryStore()
    for t in range(1, 6):
        deltas_c = pol_chosen.transition("ag1", mem_c, None, fb)
        mem_c = mem_c.apply_deltas(deltas_c)
    st_c = mem_c.states_for("ag1", "ewa_c")[0]
    assert st_c.slots["experience_n"] == pytest.approx(3.0)  # Clamped at N_max=3.0 despite rho=1.0!
    assert "arm_2" not in st_c.slots["attractions"]
    assert st_c.slots["attractions"]["arm_1"] > 0.0

    # Authorized counterfactual mode updates arm_2 using delta * 100.0 -> chooses arm_2!
    mem_cf = BehaviorMemoryStore()
    deltas_cf = pol_cf.transition("ag1", mem_cf, None, fb)
    mem_cf = mem_cf.apply_deltas(deltas_cf)
    # N_0=1, N_1=min(3, 1*1+1)=2; A_1(arm_1)=(0 + 2)/2=1.0; A_1(arm_2)=(0 + 0.5*100)/2=25.0
    st_cf = mem_cf.states_for("ag1", "ewa_cf")[0]
    assert st_cf.slots["attractions"]["arm_1"] == pytest.approx(1.0)
    assert st_cf.slots["attractions"]["arm_2"] == pytest.approx(25.0)
    prop_cf = pol_cf.evaluate("ag1", {}, mem_cf, AddressedRNG(1), (2, 2, 0))
    assert prop_cf.selected_action_id == "arm_2"


# ---------------------------------------------------------------------------
# 9. B7 Bounded Confidence + Lord-Ross-Lepper Bias + Cognitive Dissonance
# ---------------------------------------------------------------------------


def test_b7_bounded_confidence_and_cognitive_dissonance() -> None:
    # Within epsilon: moves toward peer
    b_in = compute_bounded_confidence_update(0.6, [0.8], epsilon=0.25, mu=0.5)
    assert b_in == pytest.approx(0.7)
    # Outside epsilon: zero movement
    b_out = compute_bounded_confidence_update(0.6, [0.1], epsilon=0.25, mu=0.5)
    assert b_out == pytest.approx(0.6)
    # Lord-Ross-Lepper bias: same-side peer (0.8) shifts more than opposite-side peer (0.4) from 0.6 (neutral=0.5)
    b_confirm = compute_bounded_confidence_update(0.6, [0.8], epsilon=0.3, mu=0.5, assimilation_bias=0.5, neutral_point=0.5)
    b_disconfirm = compute_bounded_confidence_update(0.6, [0.4], epsilon=0.3, mu=0.5, assimilation_bias=0.5, neutral_point=0.5)
    assert abs(b_confirm - 0.6) > abs(b_disconfirm - 0.6)

    # Full preset B7 with belief_update transition & dissonance valuation
    pol = DeclarativeBehaviorPolicy(
        {
            "decision_id": "att",
            "action_space": {
                "generator": "static_list",
                "candidates": [
                    {"action_id": "low_stance", "intent_type": "post", "features": {"stance": 0.1}},
                    {"action_id": "high_stance", "intent_type": "post", "features": {"stance": 0.9}},
                ],
            },
            "strategy": {
                "preset": "preset.attitude_dissonance@1",
                "choice": "argmax",
                "initial_belief": 0.2,
                "dissonance_weight": 2.0,
                "epsilon": 0.5,
                "mu": 0.8,
            },
        }
    )
    mem = BehaviorMemoryStore()
    assert pol.evaluate("a1", {}, mem, AddressedRNG(1), (0, 2, 0)).selected_action_id == "low_stance"
    # Repeated peer messages gradually shift belief past 0.5 -> flips action to high_stance!
    for t, msg_b in enumerate((0.6, 0.85), start=1):
        fb = FeedbackBundle("k", f"i{t}", "inst", True, peer_messages=({"belief": msg_b},), feedback_time=(t, 5, 0))
        mem = mem.apply_deltas(pol.transition("a1", mem, None, fb))
    assert pol.evaluate("a1", {}, mem, AddressedRNG(1), (3, 2, 0)).selected_action_id == "high_stance"


# ---------------------------------------------------------------------------
# 10. B8 Planned Behavior (Ajzen TPB)
# ---------------------------------------------------------------------------


def test_b8_planned_behavior_decomposition() -> None:
    pol = DeclarativeBehaviorPolicy(
        {
            "decision_id": "tpb",
            "action_space": {
                "generator": "static_list",
                "candidates": [
                    {
                        "action_id": "act_x",
                        "intent_type": "do_x",
                        "features": {"attitude": 2.0, "subjective_norm": 1.0, "perceived_behavioral_control": 3.0},
                    },
                    {
                        "action_id": "act_y",
                        "intent_type": "do_y",
                        "features": {"attitude": 1.0, "subjective_norm": 1.0, "perceived_behavioral_control": 1.0},
                    },
                ],
            },
            "strategy": {
                "preset": "preset.planned_behavior@1",
                "choice": "argmax",
                "beta_A": 0.5,
                "beta_N": 0.2,
                "beta_C": 0.3,
            },
        }
    )
    prop = pol.evaluate("u1", {}, BehaviorMemoryStore(), AddressedRNG(3), (0, 2, 0))
    assert prop.selected_action_id == "act_x"
    assert prop.attribution.utilities["act_x"] == pytest.approx(0.5 * 2.0 + 0.2 * 1.0 + 0.3 * 3.0)
    assert prop.attribution.component_contributions["attitude"]["act_x"] == pytest.approx(1.0)
    assert prop.attribution.component_contributions["subjective_norm"]["act_x"] == pytest.approx(0.2)
    assert prop.attribution.component_contributions["perceived_behavioral_control"]["act_x"] == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# 11. B9 Quasi-Hyperbolic Discounting & O'Donoghue-Rabin beta_hat
# ---------------------------------------------------------------------------


def test_b9_hyperbolic_discount_and_odonoghue_rabin_sophistication() -> None:
    # Present-biased reversal: immediate 10 vs delayed 14 next period
    cands = [
        {"action_id": "now", "intent_type": "act", "outcome_stream": [10.0, 0.0]},
        {"action_id": "later", "intent_type": "act", "outcome_stream": [0.0, 14.0]},
    ]
    pol_exp = DeclarativeBehaviorPolicy(
        {
            "decision_id": "exp",
            "action_space": {"generator": "static_list", "candidates": cands},
            "strategy": {"preset": "preset.hyperbolic_discount@1", "choice": "argmax", "beta": 1.0, "delta": 0.9},
        }
    )
    pol_hyp = DeclarativeBehaviorPolicy(
        {
            "decision_id": "hyp",
            "action_space": {"generator": "static_list", "candidates": cands},
            "strategy": {"preset": "preset.hyperbolic_discount@1", "choice": "argmax", "beta": 0.6, "delta": 0.9},
        }
    )
    # Exponential: 0.9 * 14 = 12.6 > 10.0 -> chooses "later"
    assert pol_exp.evaluate("a", {}, BehaviorMemoryStore(), AddressedRNG(1), (0, 2, 0)).selected_action_id == "later"
    # Hyperbolic: 0.6 * 0.9 * 14 = 7.56 < 10.0 -> present bias flips to "now"!
    p_h = pol_hyp.evaluate("a", {}, BehaviorMemoryStore(), AddressedRNG(1), (0, 2, 0))
    assert p_h.selected_action_id == "now"
    assert p_h.attribution.utilities["later"] == pytest.approx(0.6 * 0.9 * 14.0)

    # O'Donoghue-Rabin beta_hat: naive vs partial vs sophisticated on commitment device
    commit_cands = [
        {"action_id": "flexible", "intent_type": "act", "outcome_stream": [1.0, 10.0], "features": {"future_temptation_cost": 5.0}},
        {"action_id": "commit", "intent_type": "act", "outcome_stream": [0.5, 10.0], "features": {"commitment_benefit": 2.0}},
    ]
    vals = {}
    for label, cfg in [
        ("naive", {"sophistication": "naive"}),
        ("partial", {"sophistication": "partial", "beta_hat": 0.8}),
        ("sophisticated", {"sophistication": "sophisticated"}),
    ]:
        p = DeclarativeBehaviorPolicy(
            {
                "decision_id": f"or_{label}",
                "action_space": {"generator": "static_list", "candidates": commit_cands},
                "strategy": {"preset": "preset.hyperbolic_discount@1", "choice": "argmax", "beta": 0.5, "delta": 0.9, **cfg},
            }
        )
        res = p.evaluate("a", {}, BehaviorMemoryStore(), AddressedRNG(1), (0, 2, 0))
        vals[label] = res
    # Naive ignores future self-control problem -> picks flexible; sophisticated values commitment -> picks commit!
    assert vals["naive"].selected_action_id == "flexible"
    assert vals["sophisticated"].selected_action_id == "commit"
    assert vals["naive"].attribution.diagnostics["beta_hat"] == pytest.approx(1.0)
    assert vals["partial"].attribution.diagnostics["beta_hat"] == pytest.approx(0.8)
    assert vals["sophisticated"].attribution.diagnostics["beta_hat"] == pytest.approx(0.5)

    # Invalid beta_hat < beta rejected
    with pytest.raises(BehaviorConfigError, match="beta_hat"):
        compile_decision_spec(
            {
                "decision_id": "bad_bh",
                "action_space": {"generator": "static_list", "candidates": commit_cands},
                "strategy": {"preset": "preset.hyperbolic_discount@1", "beta": 0.7, "beta_hat": 0.5},
            }
        )


# ---------------------------------------------------------------------------
# 12. B10 Level-k Reasoning & Explicit QRE Fixed-Point Equilibrium
# ---------------------------------------------------------------------------


def test_b10_level_k_beauty_contest_and_qre_equilibrium() -> None:
    # p-Beauty Contest (p = 2/3 over 0..100 step 1):
    # Exact floor mul_bp: L0 mean=50 -> mul_bp(50,6667)=33 -> mul_bp(33,6667)=22 -> mul_bp(22,6667)=14
    picks_bp = {}
    picks_float = {}
    for lvl in (1, 2, 3):
        for target_dict, expr in [
            (picks_bp, "-abs(candidate.value - mul_bp(opp_mean, 6667))"),
            (picks_float, "-abs(candidate.value - opp_mean * 0.6667)"),
        ]:
            pol = DeclarativeBehaviorPolicy(
                {
                    "decision_id": f"bc_l{lvl}",
                    "action_space": {
                        "generator": "discrete_grid",
                        "min": 0,
                        "max": 100,
                        "step": 1,
                        "param_name": "guess",
                        "intent_type": "submit_guess",
                    },
                    "features": {"value": "candidate.guess"},
                    "strategy": {
                        "preset": "preset.level_k@1",
                        "level": lvl,
                        "choice": "argmax",
                        "payoff_expr": expr,
                    },
                }
            )
            target_dict[lvl] = pol.evaluate("ag1", {}, BehaviorMemoryStore(), AddressedRNG(1), (0, 2, 0)).payload["guess"]
    assert (picks_bp[1], picks_bp[2], picks_bp[3]) == (33, 22, 14)
    assert (picks_float[1], picks_float[2], picks_float[3]) == (33, 22, 15)

    # Declarative QRE policy via preset.level_k@1(mode="qre")
    mp_row = {"H": {"H": 1.0, "T": -1.0}, "T": {"H": -1.0, "T": 1.0}}
    mp_col = {"H": {"H": -1.0, "T": 1.0}, "T": {"H": 1.0, "T": -1.0}}
    pol_qre = DeclarativeBehaviorPolicy(
        {
            "decision_id": "qre_mp",
            "action_space": {
                "generator": "static_list",
                "candidates": [
                    {"action_id": "H", "intent_type": "play"},
                    {"action_id": "T", "intent_type": "play"},
                ],
            },
            "strategy": {
                "preset": "preset.level_k@1",
                "mode": "qre",
                "lambda": 4.0,
                "row_payoffs": mp_row,
                "col_payoffs": mp_col,
                "player_role": "row",
            },
        }
    )
    prop_qre = pol_qre.evaluate("ag1", {}, BehaviorMemoryStore(), AddressedRNG(1), (0, 2, 0))
    assert prop_qre.attribution.diagnostics["converged"] is True
    assert prop_qre.action_distribution["H"] == pytest.approx(0.5, abs=1e-7)

    # Explicit QRE fixed-point on Matching Pennies -> exact (0.5, 0.5) equilibrium
    pi_mp, _eu_mp, diag_mp = solve_qre(["H", "T"], row_payoffs=mp_row, col_payoffs=mp_col, player_role="row", lambda_=4.0)
    assert diag_mp["converged"] is True
    assert diag_mp["residual_linf"] <= 1e-8
    assert pi_mp["H"] == pytest.approx(0.5, abs=1e-7)
    assert pi_mp["T"] == pytest.approx(0.5, abs=1e-7)

    # Asymmetric coordination / anti-coordination game: QRE fixed-point strictly differs from one-step Logit!
    sym_payoffs = {
        "A": {"A": 0.0, "B": 3.0},
        "B": {"A": 1.0, "B": 0.0},
    }
    pi_qre, eu_qre, diag_qre = solve_qre(["A", "B"], payoff_matrix=sym_payoffs, lambda_=2.0, tolerance=1e-10)
    assert diag_qre["converged"] is True
    # Verify exact fixed-point equation pi*(a) == exp(lam * EU(a)) / Z
    e_a = math.exp(2.0 * eu_qre["A"])
    e_b = math.exp(2.0 * eu_qre["B"])
    assert pi_qre["A"] == pytest.approx(e_a / (e_a + e_b), abs=1e-9)
    # Compare with one-step Logit starting from uniform (0.5, 0.5): EU_0(A)=1.5, EU_0(B)=0.5
    one_step_a = math.exp(2.0 * 1.5) / (math.exp(2.0 * 1.5) + math.exp(2.0 * 0.5))
    assert abs(pi_qre["A"] - one_step_a) > 0.1

    # Non-convergence raises explicit error when on_non_convergence="error"
    with pytest.raises(BehaviorEvaluationError, match="failed to converge"):
        solve_qre(["A", "B"], payoff_matrix=sym_payoffs, lambda_=5.0, max_iterations=1, tolerance=1e-12, on_non_convergence="error")


# ---------------------------------------------------------------------------
# 13. B11 Bayesian Belief Updater
# ---------------------------------------------------------------------------


def test_b11_bayesian_belief_updating_and_decision_flip() -> None:
    prior = {"good": 0.5, "bad": 0.5}
    likelihoods = {
        "good": {"pos": 0.9, "neg": 0.1},
        "bad": {"pos": 0.2, "neg": 0.8},
    }
    post_pos = compute_bayesian_posterior(prior, likelihoods, ["pos"])
    assert post_pos["good"] == pytest.approx(0.45 / 0.55, abs=1e-12)
    assert post_pos["bad"] == pytest.approx(0.10 / 0.55, abs=1e-12)

    # Full preset B11: signal updates posterior in Phase 5 -> flips decision in Phase 2
    pol = DeclarativeBehaviorPolicy(
        {
            "decision_id": "bayes_dec",
            "action_space": {
                "generator": "static_list",
                "candidates": [
                    {"action_id": "invest", "intent_type": "commit", "features": {"payoff_by_state": {"good": 10.0, "bad": -12.0}}},
                    {"action_id": "abstain", "intent_type": "pass", "features": {"payoff_by_state": {"good": 0.0, "bad": 0.0}}},
                ],
            },
            "strategy": {
                "preset": "preset.bayesian_updater@1",
                "choice": "argmax",
                "prior": prior,
                "likelihoods": likelihoods,
            },
        }
    )
    mem = BehaviorMemoryStore()
    rng = AddressedRNG(5)
    # Under prior (0.5, 0.5): EU(invest) = 5 - 6 = -1.0 < 0.0 -> chooses "abstain"
    assert pol.evaluate("ag1", {}, mem, rng, (0, 2, 0)).selected_action_id == "abstain"

    # Receive positive signal -> posterior P(good)=9/11 -> EU(invest) = (90 - 24)/11 = +6.0 -> flips to "invest"!
    fb = FeedbackBundle("k", "i1", "inst", True, signals={"signal": "pos"}, feedback_time=(0, 5, 0))
    mem = mem.apply_deltas(pol.transition("ag1", mem, None, fb))
    prop2 = pol.evaluate("ag1", {}, mem, rng, (1, 2, 0))
    assert prop2.selected_action_id == "invest"
    assert prop2.attribution.utilities["invest"] == pytest.approx((90.0 - 24.0) / 11.0, abs=1e-9)


# ---------------------------------------------------------------------------
# 14. B12 Social Identity & B13 Consideration Set
# ---------------------------------------------------------------------------


def test_b12_social_identity_and_b13_consideration_set() -> None:
    # B12 Social Identity
    pol_id = DeclarativeBehaviorPolicy(
        {
            "decision_id": "ident",
            "action_space": {
                "generator": "static_list",
                "candidates": [
                    {"action_id": "x1", "intent_type": "v", "features": {"base_u": 2.0, "identity_values": {"g_alpha": -1.0, "g_beta": 1.0}}},
                    {"action_id": "x2", "intent_type": "v", "features": {"base_u": 1.0, "identity_values": {"g_alpha": 1.0, "g_beta": -1.0}}},
                ],
            },
            "strategy": {
                "preset": "preset.social_identity@1",
                "choice": "argmax",
                "identity_weight": 1.5,
                "base_utility_feature": "base_u",
                "salience_expr": "self.group_salience",
            },
        }
    )
    # Low g_alpha salience -> picks x1 (base_u=2.0); high g_alpha salience -> picks x2!
    assert pol_id.evaluate("a", {"self": {"group_salience": {"g_alpha": 0.0, "g_beta": 0.0}}}, BehaviorMemoryStore(), AddressedRNG(1), (0, 2, 0)).selected_action_id == "x1"
    assert pol_id.evaluate("a", {"self": {"group_salience": {"g_alpha": 1.0, "g_beta": 0.0}}}, BehaviorMemoryStore(), AddressedRNG(1), (0, 2, 0)).selected_action_id == "x2"

    # B13 Consideration Set: high-utility item with low salience is pruned -> probability == 0.0!
    pol_cs = DeclarativeBehaviorPolicy(
        {
            "decision_id": "cs",
            "action_space": {
                "generator": "static_list",
                "candidates": [
                    {"action_id": "c_salient_1", "intent_type": "v", "features": {"salience": 10.0, "value": 2.0}},
                    {"action_id": "c_salient_2", "intent_type": "v", "features": {"salience": 8.0, "value": 3.0}},
                    {"action_id": "c_hidden_gem", "intent_type": "v", "features": {"salience": 1.0, "value": 999.0}},
                ],
                "outside_option": {"action_id": "none", "intent_type": "pass", "utility": 0.5},
            },
            "strategy": {
                "preset": "preset.consideration_set@1",
                "max_considered": 2,
                "mode": "top_k",
                "temperature": 0.5,
                "valuation": {"op": "std.value.additive@1", "terms": [{"feature": "value", "weight": 1.0}]},
            },
        }
    )
    prop_cs = pol_cs.evaluate("a", {}, BehaviorMemoryStore(), AddressedRNG(2), (0, 2, 0))
    assert prop_cs.action_distribution["c_hidden_gem"] == 0.0
    assert prop_cs.selected_action_id != "c_hidden_gem"
    assert prop_cs.action_distribution["none"] > 0.0  # outside_option preserved


# ---------------------------------------------------------------------------
# 15. Combinators: utility_blend != policy_mixture, Dual-System, Regime Switch, Habit Inertia
# ---------------------------------------------------------------------------


def test_combinators_type_safety_non_equality_hysteresis_and_habit() -> None:
    cands = [
        {"action_id": "a", "intent_type": "v", "features": {"u1": 4.0, "u2": 0.0}},
        {"action_id": "b", "intent_type": "v", "features": {"u1": 0.0, "u2": 4.0}},
        {"action_id": "c", "intent_type": "v", "features": {"u1": 2.5, "u2": 2.5}},
    ]
    v1 = {"op": "std.value.additive@1", "terms": [{"feature": "u1", "weight": 1.0}]}
    v2 = {"op": "std.value.additive@1", "terms": [{"feature": "u2", "weight": 1.0}]}

    # 1. Softmax(0.5 V1 + 0.5 V2) != 0.5 Softmax(V1) + 0.5 Softmax(V2)
    pol_ub = DeclarativeBehaviorPolicy(
        {
            "decision_id": "ub",
            "action_space": {"generator": "static_list", "candidates": cands},
            "strategy": {
                "op": "std.choice.logit@1",
                "temperature": 1.0,
                "input": {
                    "op": "std.combine.utility_blend@1",
                    "components": [
                        {"name": "m1", "weight": 0.5, "strategy": v1},
                        {"name": "m2", "weight": 0.5, "strategy": v2},
                    ],
                },
            },
        }
    )
    pol_pm = DeclarativeBehaviorPolicy(
        {
            "decision_id": "pm",
            "action_space": {"generator": "static_list", "candidates": cands},
            "strategy": {
                "op": "std.combine.policy_mixture@1",
                "components": [
                    {"name": "p1", "weight": 0.5, "strategy": {"op": "std.choice.logit@1", "temperature": 1.0, "input": v1}},
                    {"name": "p2", "weight": 0.5, "strategy": {"op": "std.choice.logit@1", "temperature": 1.0, "input": v2}},
                ],
            },
        }
    )
    p_ub = pol_ub.evaluate("a", {}, BehaviorMemoryStore(), AddressedRNG(1), (0, 2, 0)).action_distribution
    p_pm = pol_pm.evaluate("a", {}, BehaviorMemoryStore(), AddressedRNG(1), (0, 2, 0)).action_distribution
    # Under utility_blend, c has blended utility 2.5 > 2.0 (highest probability);
    # Under policy_mixture, a and b dominate in their respective components!
    assert p_ub["c"] > p_ub["a"]
    assert p_pm["a"] > p_pm["c"]
    assert abs(p_ub["c"] - p_pm["c"]) > 0.15

    # Static type enforcement: utility_blend rejects Choice child; policy_mixture rejects Valuation child
    with pytest.raises(BehaviorConfigError):
        compile_decision_spec(
            {
                "decision_id": "bad_ub",
                "action_space": {"generator": "static_list", "candidates": cands},
                "strategy": {
                    "op": "std.choice.argmax@1",
                    "input": {
                        "op": "std.combine.utility_blend@1",
                        "components": [{"weight": 1.0, "strategy": {"op": "std.choice.argmax@1", "input": v1}}],
                    },
                },
            }
        )
    with pytest.raises(BehaviorConfigError):
        compile_decision_spec(
            {
                "decision_id": "bad_pm",
                "action_space": {"generator": "static_list", "candidates": cands},
                "strategy": {
                    "op": "std.combine.policy_mixture@1",
                    "components": [{"weight": 1.0, "strategy": v1}],
                },
            }
        )
    with pytest.raises(BehaviorConfigError, match="sum to 1.0"):
        compile_decision_spec(
            {
                "decision_id": "bad_pm_w",
                "action_space": {"generator": "static_list", "candidates": cands},
                "strategy": {
                    "op": "std.combine.policy_mixture@1",
                    "components": [{"weight": 0.6, "strategy": {"op": "std.choice.argmax@1", "input": v1}}],
                },
            }
        )

    # 2. Dual-System Switch: cognitive_mode cleanly decoupled from routing_mode
    pol_ds = DeclarativeBehaviorPolicy(
        {
            "decision_id": "ds",
            "action_space": {"generator": "static_list", "candidates": cands},
            "strategy": {
                "op": "std.combine.dual_system_switch@1",
                "trigger_expr": "public.stakes > 10",
                "system_1": {"op": "std.choice.argmax@1", "input": v1},
                "system_2": {"op": "std.choice.argmax@1", "input": v2},
            },
        }
    )
    r_s1 = pol_ds.evaluate("a", {"public": {"stakes": 5}}, BehaviorMemoryStore(), AddressedRNG(1), (0, 2, 0), routing_mode="custom_backend")
    r_s2 = pol_ds.evaluate("a", {"public": {"stakes": 50}}, BehaviorMemoryStore(), AddressedRNG(1), (0, 2, 0), routing_mode="custom_backend")
    assert r_s1.cognitive_mode == "system_1" and r_s1.selected_action_id == "a"
    assert r_s2.cognitive_mode == "system_2" and r_s2.selected_action_id == "b"
    assert r_s1.attribution.routing_mode == "custom_backend"
    assert r_s2.attribution.routing_mode == "custom_backend"

    # 3. Regime Switch with hysteresis_ticks prevents chattering
    pol_rs = DeclarativeBehaviorPolicy(
        {
            "decision_id": "rs",
            "action_space": {"generator": "static_list", "candidates": cands},
            "strategy": {
                "op": "std.combine.regime_switch@1",
                "hysteresis_ticks": 3,
                "branches": [
                    {"name": "stress", "guard": "public.vol > 50", "strategy": {"op": "std.choice.argmax@1", "input": v2}},
                ],
                "default": {"name": "calm", "strategy": {"op": "std.choice.argmax@1", "input": v1}},
            },
        }
    )
    mem_rs = BehaviorMemoryStore()
    r_t0 = pol_rs.evaluate("a", {"public": {"vol": 80}}, mem_rs, AddressedRNG(1), (0, 2, 0))
    assert r_t0.attribution.active_regime == "stress"
    mem_rs = mem_rs.apply_deltas(r_t0.proposed_memory_deltas)
    # At tick 1 (1 - 0 < 3), vol drops to 10, but hysteresis holds "stress"!
    r_t1 = pol_rs.evaluate("a", {"public": {"vol": 10}}, mem_rs, AddressedRNG(1), (1, 2, 0))
    assert r_t1.attribution.active_regime == "stress"
    assert r_t1.attribution.diagnostics["regime_switch"]["held_by_hysteresis"] is True
    # At tick 3 (3 - 0 >= 3), hysteresis expires -> switches cleanly to "calm"!
    r_t3 = pol_rs.evaluate("a", {"public": {"vol": 10}}, mem_rs, AddressedRNG(1), (3, 2, 0))
    assert r_t3.attribution.active_regime == "calm"

    # 4. Habit Inertia + strict separation of last_selected / last_admitted / last_successful
    pol_hab = DeclarativeBehaviorPolicy(
        {
            "decision_id": "hab",
            "action_space": {"generator": "static_list", "candidates": cands},
            "strategy": {
                "op": "std.choice.habit_inertia@1",
                "node_id": "habit_node",
                "inertia": 0.5,
                "memory_mode": "last_admitted",
                "input": {"op": "std.choice.argmax@1", "input": v1},  # base always picks "a" (p=1.0)
            },
            "learning": [{"op": "std.learn.habit_update@1", "target_node_id": "habit_node", "memory_mode": "all"}],
        }
    )
    mem_h = BehaviorMemoryStore()
    # Rejected action "b": updates last_selected ONLY, NOT last_admitted or last_successful!
    fb_rej = FeedbackBundle("k", "i1", "inst", admitted=False, realized_reward=5.0, selected_action_id="b", feedback_time=(0, 5, 0))
    mem_h = mem_h.apply_deltas(pol_hab.transition("a1", mem_h, None, fb_rej))
    st_h = mem_h.get("a1", "hab", "habit_node")
    assert st_h is not None
    assert st_h.slots["last_selected"] == "b"
    assert "last_admitted" not in st_h.slots
    assert "last_successful" not in st_h.slots
    # Because last_admitted is absent, inertia is NOT applied -> P(a) = 1.0
    assert pol_hab.evaluate("a1", {}, mem_h, AddressedRNG(1), (1, 2, 0)).action_distribution["a"] == pytest.approx(1.0)

    # Admitted action "b" with negative reward -> updates last_admitted, NOT last_successful
    fb_adm = FeedbackBundle("k", "i2", "inst", admitted=True, realized_reward=-1.0, selected_action_id="b", feedback_time=(1, 5, 0))
    mem_h = mem_h.apply_deltas(pol_hab.transition("a1", mem_h, None, fb_adm))
    st_h2 = mem_h.get("a1", "hab", "habit_node")
    assert st_h2 is not None and st_h2.slots["last_admitted"] == "b"
    assert "last_successful" not in st_h2.slots
    # Now inertia h=0.5 mixes 0.5*base(a=1.0) + 0.5*1(b) -> P(a)=0.5, P(b)=0.5!
    dist_h = pol_hab.evaluate("a1", {}, mem_h, AddressedRNG(1), (2, 2, 0)).action_distribution
    assert dist_h["a"] == pytest.approx(0.5)
    assert dist_h["b"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 16. All 13 Presets Coverage & PolicyProtocol Adapter
# ---------------------------------------------------------------------------


def test_all_13_presets_expand_to_canonical_ops_and_decide_adapter() -> None:
    assert len(PRESET_IDS) == 13
    minimal_params = {
        "preset.expected_utility_logit@1": {},
        "preset.prospect_theory@1": {},
        "preset.satisficing@1": {},
        "preset.social_conformity@1": {},
        "preset.fairness_reciprocity@1": {},
        "preset.ewa_learning@1": {},
        "preset.attitude_dissonance@1": {},
        "preset.planned_behavior@1": {},
        "preset.hyperbolic_discount@1": {},
        "preset.level_k@1": {"payoff_matrix": {"a": {"a": 1.0, "b": 0.0}, "b": {"a": 0.0, "b": 2.0}}},
        "preset.bayesian_updater@1": {"prior": {"s0": 0.5, "s1": 0.5}, "likelihoods": {"s0": {"x": 0.8}, "s1": {"x": 0.2}}},
        "preset.social_identity@1": {},
        "preset.consideration_set@1": {},
    }
    assert set(minimal_params.keys()) == set(PRESET_IDS)

    def _assert_no_preset_ops(node: object) -> None:
        if isinstance(node, dict):
            assert "preset" not in node
            if "op" in node:
                assert not str(node["op"]).startswith("preset.")
            for v in node.values():
                _assert_no_preset_ops(v)
        elif isinstance(node, list):
            for x in node:
                _assert_no_preset_ops(x)

    cands = [
        {
            "action_id": "a",
            "intent_type": "verb_a",
            "features": {"utility": 1.0, "salience": 2.0, "payoff_by_state": {"s0": 1.0, "s1": 2.0}},
            "outcomes": [{"prob": 1.0, "payoff": 1.0}],
            "outcome_stream": [1.0, 2.0],
        },
        {
            "action_id": "b",
            "intent_type": "verb_b",
            "features": {"utility": 2.0, "salience": 1.0, "payoff_by_state": {"s0": 3.0, "s1": 0.0}},
            "outcomes": [{"prob": 1.0, "payoff": 2.0}],
            "outcome_stream": [2.0, 1.0],
        },
    ]

    for pid, params in minimal_params.items():
        tree, _ = expand_presets({"preset": pid, **params})
        _assert_no_preset_ops(tree)
        pol = DeclarativeBehaviorPolicy(
            {
                "decision_id": f"test_{pid}",
                "action_space": {"generator": "static_list", "candidates": cands},
                "strategy": {"preset": pid, **params},
            }
        )
        intent_type, payload, dist = pol.decide("ag1", "generic_role", {}, {}, AddressedRNG(42), (0, 2, 0))
        assert intent_type in ("verb_a", "verb_b")
        assert isinstance(payload, dict)
        assert abs(math.fsum(dist.values()) - 1.0) <= 1e-6


# ---------------------------------------------------------------------------
# 17. Domain Renaming Invariance & Static Zero-Hardcoding / Zero-Eval Audit
# ---------------------------------------------------------------------------


def test_domain_renaming_invariance() -> None:
    """Renaming `buy -> action_17`, `stock -> object_x`, `trader -> role_03` yields identical
    decisions, utilities, distributions, and learned memory after inverse mapping!"""

    def _build_spec(intent_buy: str, intent_hold: str, asset_field: str, role_key: str) -> dict:
        return {
            "decision_id": "multi_stage_dec",
            "action_space": {
                "generator": "enumerate",
                "source": "obs.candidates",
                "identity": "candidate.stable_id",
                "template": {
                    "intent_type": intent_buy,
                    "payload": {asset_field: {"expr": "candidate.item_name"}},
                },
                "outside_option": {"action_id": "opt_out_0", "intent_type": intent_hold, "utility": 0.0},
            },
            "features": {
                "signal_val": "candidate.metric",
                "identity_values": {"expr": "candidate.group_tags"},
            },
            "outcomes": [
                {"prob_expr": "0.6", "payoff_expr": "candidate.metric * 2"},
                {"prob_expr": "0.4", "payoff_expr": "candidate.metric * -1"},
            ],
            "strategy": {
                "op": "std.combine.regime_switch@1",
                "branches": [
                    {
                        "name": "reg_high",
                        "guard": f"self.{role_key} == 'active' and public.index_bp > 100",
                        "strategy": {
                            "op": "std.choice.logit@1",
                            "temperature": 1.5,
                            "input": {
                                "op": "std.combine.utility_blend@1",
                                "components": [
                                    {"name": "risk", "weight": 0.6, "strategy": {"op": "std.value.cpt@1", "reference_point": 0.0}},
                                    {"name": "ewa", "weight": 0.4, "strategy": {"op": "std.value.ewa_attraction@1", "node_id": "ewa_mem"}},
                                ],
                            },
                        },
                    }
                ],
                "default": {
                    "name": "reg_default",
                    "strategy": {"preset": "preset.expected_utility_logit@1", "temperature": 1.0},
                },
            },
            "learning": [
                {
                    "op": "std.learn.ewa@1",
                    "target_node_id": "ewa_mem",
                    "rho": 0.9,
                    "phi": 0.85,
                    "feedback_mode": "chosen_only",
                    "counterfactual_source": "none",
                }
            ],
        }

    spec_domain = _build_spec("buy", "hold", "stock", "trader")
    spec_renamed = _build_spec("action_17", "action_00", "object_x", "role_03")

    pol_a = DeclarativeBehaviorPolicy(spec_domain)
    pol_b = DeclarativeBehaviorPolicy(spec_renamed)

    obs_a = {
        "self": {"trader": "active"},
        "public": {"index_bp": 150},
        "candidates": [
            {"stable_id": "cid_1", "item_name": "stock_alpha", "metric": 10.0, "group_tags": {"g1": 1.0}},
            {"stable_id": "cid_2", "item_name": "stock_beta", "metric": 14.0, "group_tags": {"g1": -0.5}},
        ],
    }
    obs_b = {
        "self": {"role_03": "active"},
        "public": {"index_bp": 150},
        "candidates": [
            {"stable_id": "cid_1", "item_name": "object_x_1", "metric": 10.0, "group_tags": {"g1": 1.0}},
            {"stable_id": "cid_2", "item_name": "object_x_2", "metric": 14.0, "group_tags": {"g1": -0.5}},
        ],
    }

    inv_intent = {"action_17": "buy", "action_00": "hold"}
    inv_item = {"object_x_1": "stock_alpha", "object_x_2": "stock_beta"}

    mem_a = BehaviorMemoryStore()
    mem_b = BehaviorMemoryStore()
    rng = AddressedRNG(experiment_seed=2026)

    for tick in range(5):
        pa = pol_a.evaluate("agent_7", obs_a, mem_a, rng, (tick, 2, 0))
        pb = pol_b.evaluate("agent_7", obs_b, mem_b, rng, (tick, 2, 0))

        assert pa.selected_action_id == pb.selected_action_id
        assert pa.intent_type == inv_intent[pb.intent_type]
        if "stock" in pa.payload:
            assert pa.payload["stock"] == inv_item[pb.payload["object_x"]]
        assert dict(pa.action_distribution) == dict(pb.action_distribution)
        assert dict(pa.attribution.utilities) == dict(pb.attribution.utilities)
        assert pa.attribution.active_regime == pb.attribution.active_regime

        # Phase 5 EWA learning step
        fb = FeedbackBundle(
            decision_key=("agent_7", "multi_stage_dec", tick),
            intent_id=f"int_{tick}",
            institution_id="inst_0",
            admitted=True,
            realized_reward=3.5 * (tick + 1),
            selected_action_id=pa.selected_action_id,
            feedback_time=(tick, 5, 0),
        )
        mem_a = mem_a.apply_deltas(pa.proposed_memory_deltas)
        mem_b = mem_b.apply_deltas(pb.proposed_memory_deltas)
        mem_a = mem_a.apply_deltas(pol_a.transition("agent_7", mem_a, pa, fb))
        mem_b = mem_b.apply_deltas(pol_b.transition("agent_7", mem_b, pb, fb))
        assert mem_a.digest() == mem_b.digest()


def test_additional_operator_edge_cases() -> None:
    rng = AddressedRNG(314)

    # 1. Expected Utility CRRA & CARA risk aversion prefers certainty equivalent over mean-preserving spread
    cands_risk = [
        {"action_id": "safe", "intent_type": "v", "outcomes": [{"prob": 1.0, "payoff": 50.0}]},
        {"action_id": "risky", "intent_type": "v", "outcomes": [{"prob": 0.5, "payoff": 10.0}, {"prob": 0.5, "payoff": 90.0}]},
    ]
    for fn, extra in [("crra", {"risk_aversion": 0.5}), ("cara", {"risk_aversion": 0.05})]:
        pol_r = DeclarativeBehaviorPolicy(
            {
                "decision_id": f"eu_{fn}",
                "action_space": {"generator": "static_list", "candidates": cands_risk},
                "strategy": {"preset": "preset.expected_utility_logit@1", "choice": "argmax", "utility_fn": fn, **extra},
            }
        )
        assert pol_r.evaluate("ag1", {}, BehaviorMemoryStore(), rng, (0, 2, 0)).selected_action_id == "safe"

    # 2. Satisficing addressed_random search order is permutation-invariant
    sat_cands = [
        {"action_id": f"opt_{i}", "intent_type": "v", "features": {"utility": 10.0}} for i in range(6)
    ]
    pol_sat_1 = DeclarativeBehaviorPolicy(
        {
            "decision_id": "sat_perm",
            "action_space": {"generator": "static_list", "candidates": sat_cands},
            "strategy": {"preset": "preset.satisficing@1", "search_order": "addressed_random", "initial_aspiration": 5.0},
        }
    )
    pol_sat_2 = DeclarativeBehaviorPolicy(
        {
            "decision_id": "sat_perm",
            "action_space": {"generator": "static_list", "candidates": list(reversed(sat_cands))},
            "strategy": {"preset": "preset.satisficing@1", "search_order": "addressed_random", "initial_aspiration": 5.0},
        }
    )
    assert (
        pol_sat_1.evaluate("ag1", {}, BehaviorMemoryStore(), rng, (0, 2, 0)).selected_action_id
        == pol_sat_2.evaluate("ag1", {}, BehaviorMemoryStore(), rng, (0, 2, 0)).selected_action_id
    )

    # 3. Consideration filter random_sample is CRN permutation-invariant & salience_weighted_sample works
    cs_cands = [
        {"action_id": f"item_{i}", "intent_type": "v", "features": {"salience": float(i + 1), "val": float(i + 1)}}
        for i in range(6)
    ]
    for mode in ("random_sample", "salience_weighted_sample"):
        p_a = DeclarativeBehaviorPolicy(
            {
                "decision_id": f"cs_{mode}",
                "action_space": {"generator": "static_list", "candidates": cs_cands},
                "strategy": {"preset": "preset.consideration_set@1", "mode": mode, "max_considered": 2},
            }
        )
        p_b = DeclarativeBehaviorPolicy(
            {
                "decision_id": f"cs_{mode}",
                "action_space": {"generator": "static_list", "candidates": list(reversed(cs_cands))},
                "strategy": {"preset": "preset.consideration_set@1", "mode": mode, "max_considered": 2},
            }
        )
        ra = p_a.evaluate("ag1", {}, BehaviorMemoryStore(), rng, (0, 2, 0))
        rb = p_b.evaluate("ag1", {}, BehaviorMemoryStore(), rng, (0, 2, 0))
        assert ra.attribution.diagnostics["considered_ids"] == rb.attribution.diagnostics["considered_ids"]
        assert ra.selected_action_id == rb.selected_action_id

    # 4. EWA declared_subjective_model counterfactual learning
    pol_subj = DeclarativeBehaviorPolicy(
        {
            "decision_id": "ewa_subj",
            "action_space": {
                "generator": "static_list",
                "candidates": [{"action_id": "a1", "intent_type": "v"}, {"action_id": "a2", "intent_type": "v"}],
            },
            "strategy": {
                "preset": "preset.ewa_learning@1",
                "feedback_mode": "counterfactual",
                "counterfactual_source": "declared_subjective_model",
                "delta": 0.5,
                "subjective_payoff_expr": "feedback.realized_reward * 2",
            },
        }
    )
    mem0 = BehaviorMemoryStore()
    prop0 = pol_subj.evaluate("ag1", {}, mem0, rng, (0, 2, 0))
    fb0 = FeedbackBundle("k", "i0", "inst", True, realized_reward=4.0, selected_action_id="a1", feedback_time=(0, 5, 0))
    mem1 = mem0.apply_deltas(pol_subj.transition("ag1", mem0, prop0, fb0))
    attrs = mem1.states_for("ag1", "ewa_subj")[0].slots["attractions"]
    assert attrs["a1"] > 0.0 and attrs["a2"] > 0.0


def test_static_zero_eval_and_zero_domain_hardcoding_audit() -> None:
    """AST-audit every file in `societyir/behavior/` to guarantee zero `eval()`/`exec()`
    and zero domain/intent/role/world hardcoding branches."""
    behavior_dir = Path(__file__).resolve().parents[1] / "societyir" / "behavior"
    py_files = sorted(behavior_dir.glob("*.py"))
    assert len(py_files) >= 6

    forbidden_domain_literals = {"stock", "stock_trading", "buy", "sell", "kol", "trader", "bank_run"}
    forbidden_compare_vars = {"domain", "intent_type", "role", "world_id"}

    for path in py_files:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            # 1. Zero eval() / exec()
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"eval", "exec"}, f"Forbidden {node.func.id}() in {path.name}"
            # 2. Zero `if domain == ...`, `if intent_type == ...`, `if role == ...`, `if world_id == ...`
            if isinstance(node, ast.Compare):
                left_name = node.left.id if isinstance(node.left, ast.Name) else (
                    node.left.attr if isinstance(node.left, ast.Attribute) else None
                )
                if left_name in forbidden_compare_vars:
                    for comp in node.comparators:
                        if isinstance(comp, ast.Constant) and isinstance(comp.value, str):
                            raise AssertionError(
                                f"Domain-hardcoded branch '{left_name} == {comp.value!r}' in {path.name}:{node.lineno}"
                            )
                # Also forbid domain string literals in comparisons
                for comp in node.comparators:
                    if isinstance(comp, ast.Constant) and isinstance(comp.value, str):
                        assert comp.value.lower() not in forbidden_domain_literals, (
                            f"Forbidden domain literal {comp.value!r} in {path.name}:{node.lineno}"
                        )


# ---------------------------------------------------------------------------
# 18. Loop-2 General Primitives: SafeExpr to_str, EWA Pending Credit,
#     Belief Update initial_belief_expr, Level-k Dynamic level_0_mean_expr
# ---------------------------------------------------------------------------


def test_safeexpr_to_str_builtin_and_units() -> None:
    from societyir.schema.expr_dsl import SafeExprError, SafeExprEvaluator, check_unit_compatibility

    ev = SafeExprEvaluator()
    assert ev.evaluate("to_str(42)", {}) == "42"
    assert ev.evaluate("to_str(-7)", {}) == "-7"
    assert ev.evaluate("to_str(true)", {"true": True}) == "true"
    assert ev.evaluate("to_str(false)", {"false": False}) == "false"
    assert ev.evaluate("to_str(-0.0)", {}) == "0.0"
    assert ev.evaluate("to_str(3.5)", {}) == "3.5"
    assert ev.evaluate("'round_' + to_str(tick)", {"tick": 12}) == "round_12"
    # 64-char cap
    assert len(ev.evaluate("to_str(s)", {"s": "x" * 100})) == 64
    # Rejects non-primitive objects
    for bad in ({"a": 1}, [1, 2], None):
        with pytest.raises(SafeExprError):
            ev.evaluate("to_str(x)", {"x": bad})
    # Static dimensional unit inference
    assert check_unit_compatibility("'neg_' + to_str(tick)", {"tick": "Count[Ticks]"}) == "Str"


def test_ewa_pending_credit_delayed_settlement() -> None:
    """EWA `credit_mode='pending_credit'` credits the originating non-ignored action on delayed settlement."""
    pol = DeclarativeBehaviorPolicy(
        {
            "decision_id": "delayed_ewa",
            "action_space": {
                "generator": "static_list",
                "candidates": [
                    {"action_id": "act_low", "intent_type": "offer", "payload": {"x": 10}},
                    {"action_id": "act_high", "intent_type": "offer", "payload": {"x": 40}},
                    {"action_id": "wait_odd", "intent_type": "noop", "payload": {}},
                ],
            },
            "strategy": {
                "op": "preset.ewa_learning@1",
                "node_id": "ewa_node",
                "rho": 0.9,
                "phi": 0.9,
                "temperature": 1.0,
                "credit_mode": "pending_credit",
                "ignore_actions": ["wait_odd"],
            },
        }
    )
    mem = BehaviorMemoryStore()
    # Tick 0: agent executes act_high, no settlement yet -> records pending_action_id='act_high'
    fb0 = FeedbackBundle(
        decision_key=("ag1", "delayed_ewa", 0),
        intent_id="i0",
        institution_id="inst",
        admitted=True,
        realized_reward=1.0,  # e.g. filled_qty=1, not settlement
        selected_action_id="act_high",
        feedback_time=(0, 5, 0),
    )
    mem = mem.apply_deltas(pol.transition("ag1", mem, None, fb0))
    st0 = mem.get("ag1", "delayed_ewa", "ewa_node")
    assert st0 is not None
    assert st0.slots["pending_action_id"] == "act_high"
    assert "attractions" not in st0.slots

    # Tick 1: agent executes wait_odd AND receives delayed settlement +60 -> credits act_high, clears pending!
    fb1 = FeedbackBundle(
        decision_key=("ag1", "delayed_ewa", 1),
        intent_id="i1",
        institution_id="inst",
        admitted=True,
        settlement_deltas={"unit": 60},
        realized_reward=60.0,
        selected_action_id="wait_odd",
        feedback_time=(1, 5, 0),
    )
    mem = mem.apply_deltas(pol.transition("ag1", mem, None, fb1))
    st1 = mem.get("ag1", "delayed_ewa", "ewa_node")
    assert st1 is not None
    assert st1.slots["pending_action_id"] is None
    attrs = st1.slots["attractions"]
    assert "act_high" in attrs and attrs["act_high"] > 0.0
    assert "wait_odd" not in attrs

    # Tick 2: wait_odd with no pending action -> no-op
    fb2 = FeedbackBundle(
        decision_key=("ag1", "delayed_ewa", 2),
        intent_id="i2",
        institution_id="inst",
        admitted=True,
        settlement_deltas={"unit": 50},
        realized_reward=50.0,
        selected_action_id="wait_odd",
        feedback_time=(2, 5, 0),
    )
    assert pol.transition("ag1", mem, None, fb2) == []


def test_belief_update_initial_belief_expr_and_scale() -> None:
    """`std.learn.belief_update@1` honors `initial_belief_expr` + `belief_scale` on uninitialized nodes."""
    pol = DeclarativeBehaviorPolicy(
        {
            "decision_id": "dw_init",
            "action_space": {
                "generator": "static_list",
                "candidates": [
                    {"action_id": "low", "intent_type": "post", "features": {"stance": 0.1}},
                    {"action_id": "high", "intent_type": "post", "features": {"stance": 0.9}},
                ],
            },
            "strategy": {
                "op": "preset.attitude_dissonance@1",
                "node_id": "att_node",
                "initial_belief_expr": "self.init_belief_bp",
                "belief_scale": 10000,
                "epsilon": 0.25,
                "mu": 0.5,
                "choice": "argmax",
            },
        }
    )
    mem = BehaviorMemoryStore()
    rng = AddressedRNG(7)
    # Before any learning, agent with init_belief_bp=1500 (0.15) prefers low stance over high
    prop0 = pol.evaluate("a1", {"self": {"init_belief_bp": 1500}}, mem, rng, (0, 2, 0))
    assert prop0.selected_action_id == "low"

    # Peer message at 0.35 is within eps=0.25 of 0.15 (0.15 + 0.5*(0.35-0.15) = 0.25)
    fb = FeedbackBundle(
        decision_key=("a1", "dw_init", 0),
        intent_id="i0",
        institution_id="inst",
        admitted=True,
        peer_messages=({"belief": 0.35},),
        self_attrs={"init_belief_bp": 1500},
        feedback_time=(0, 5, 0),
    )
    mem = mem.apply_deltas(pol.transition("a1", mem, prop0, fb))
    st = mem.get("a1", "dw_init", "att_node")
    assert st is not None
    assert st.slots["belief"] == pytest.approx(0.25, abs=1e-9)


def test_level_k_dynamic_level_0_mean_expr() -> None:
    """`std.reasoning.level_k@1` dynamically anchors L0 via `level_0_mean_expr`, falling back to `level_0_mean`."""
    cands = [
        {"action_id": f"g_{v:03d}", "intent_type": "guess", "payload": {"guess": v}, "features": {"value": v}}
        for v in range(0, 101)
    ]

    def _make_pol(level: int) -> DeclarativeBehaviorPolicy:
        return DeclarativeBehaviorPolicy(
            {
                "decision_id": f"bc_l{level}",
                "action_space": {"generator": "static_list", "candidates": cands},
                "strategy": {
                    "op": "preset.level_k@1",
                    "level": level,
                    "level_0_mean": 50.0,
                    "level_0_mean_expr": "public.contest_mean",
                    "payoff_expr": "-abs(candidate.value - (2 * opp_mean // 3))",
                    "value_feature": "value",
                    "choice": "argmax",
                },
            }
        )

    rng = AddressedRNG(11)
    # Tick 0: public.contest_mean absent -> falls back to level_0_mean = 50 -> L1=33, L2=22, L3=14
    assert _make_pol(1).evaluate("a", {"public": {}}, None, rng, (0, 2, 0)).payload["guess"] == 33
    assert _make_pol(2).evaluate("a", {"public": {}}, None, rng, (0, 2, 0)).payload["guess"] == 22
    assert _make_pol(3).evaluate("a", {"public": {}}, None, rng, (0, 2, 0)).payload["guess"] == 14

    # Tick 1: public.contest_mean = 24 -> L1=16, L2=10, L3=6
    obs_r1 = {"public": {"contest_mean": 24}}
    assert _make_pol(1).evaluate("a", obs_r1, None, rng, (1, 2, 0)).payload["guess"] == 16
    assert _make_pol(2).evaluate("a", obs_r1, None, rng, (1, 2, 0)).payload["guess"] == 10
    assert _make_pol(3).evaluate("a", obs_r1, None, rng, (1, 2, 0)).payload["guess"] == 6

