"""SocietyIR v1.1 Core Integration & End-to-End Release Gate Tests.

Verifies:
  1. Draft 2020-12 Schema + Compiler static validation of v1.1 declarative `DecisionSpec`
     and K9..K11 lowering monotonicity & consistency contracts.
  2. End-to-end pure-JSON `ReferenceEngine` integration of `DeclarativeBehaviorPolicy`:
     B2 Prospect Theory (CPT), B3 Satisficing (adaptive aspiration), B6 EWA Learning
     across 5 ticks, B11 Bayesian updating, B12 Social Identity, and `dual_system_switch`.
  3. Full-tick atomic rollback restoring BOTH `BehaviorMemoryStore` and `GraphOverlay`
     bit-for-bit (`complete_state_digest()` identity).
  4. Visit-order invariance, CRN fork isolation, and `R1_EXACT_REPLAY` (including JSONL
     round-trip) preserving BOTH actions AND `BehaviorMemoryStore` state bit-for-bit.
  5. Live end-to-end execution of K9 (Vickrey forward & reverse procurement),
     K10 (Ultimatum, Rubinstein multi-round bargaining, Escrow dispute/refund), and
     K11 (dynamic rewiring immediately visible to `ExposureFunnel` on the next tick).
  6. Live end-to-end positive & negative execution of ALL 4 newly upgraded macros
     (`circuit_breaker`, `network_rewiring`, `reputation_ema_decay`, `endogenous_bank_run`).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable, Mapping

import pytest
from jsonschema import Draft202012Validator

from societyir import (
    AddressedRNG,
    CompiledWorld,
    ExecutionPolicy,
    InvariantViolationError,
    OracleTape,
    ReferenceEngine,
    StalenessClass,
    compile_world,
    load_schema,
    lower_to_ssinfra_plan,
)
from societyir.compiler.desugar import CompileError, MACRO_REGISTRY
from societyir.semantics.ssinfra_lowering import LoweringError, classify_institution_staleness


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _ScriptedPolicy:
    """Stateless deterministic scripted policy keyed by `(agent_id, role, tick, obs)`."""

    def __init__(
        self,
        fn: Callable[[str, str, int, dict[str, Any]], tuple[str, dict[str, Any]]],
    ) -> None:
        self._fn = fn

    def decide(
        self,
        agent_id: str,
        role: str,
        observation: dict[str, Any],
        action_space: dict[str, Any],
        rng: AddressedRNG,
        logical_time: tuple[int, int, int],
    ) -> tuple[str, dict[str, Any], dict[str, float]]:
        itype, payload = self._fn(agent_id, role, int(logical_time[0]), observation)
        return itype, copy.deepcopy(payload), {itype: 1.0}


def _make_world(
    *,
    world_id: str,
    population: dict[str, Any],
    institutions: dict[str, Any],
    resources: dict[str, Any] | None = None,
    types: dict[str, Any] | None = None,
    intents: dict[str, Any] | None = None,
    decisions: dict[str, Any] | None = None,
    observations: dict[str, Any] | None = None,
    public_state: dict[str, Any] | None = None,
    communication: dict[str, Any] | None = None,
    events: list[dict[str, Any]] | None = None,
    invariants: list[dict[str, Any]] | None = None,
    root_seed: int = 202611,
    total_ticks: int = 6,
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "ir_version": "1.1",
        "metadata": {
            "world_id": world_id,
            "root_seed": root_seed,
            "determinism_level": "R2_SEEDED_REEXEC",
        },
        "types": types
        if types is not None
        else {
            "cash": {"name": "cash", "kind": "fixed", "unit": "cash", "scale": 2},
            "item": {"name": "item", "kind": "count", "unit": "item", "scale": 0},
            "CNY": {"name": "CNY", "kind": "fixed", "unit": "CNY", "scale": 2},
            "shares": {"name": "shares", "kind": "count", "unit": "shares", "scale": 0},
        },
        "population": population,
        "resources": resources
        if resources is not None
        else {
            "cash": {"name": "cash", "asset": "cash", "kind": "CONSERVED", "unit": "cash"},
        },
        "public_state": public_state if public_state is not None else {},
        "clock": {
            "unit": "tick",
            "total_ticks": total_ticks,
            "max_microsteps": 16,
        },
        "institutions": institutions,
    }
    if intents is not None:
        spec["intents"] = intents
    if decisions is not None:
        spec["decisions"] = decisions
    if observations is not None:
        spec["observations"] = observations
    if communication is not None:
        spec["communication"] = communication
    if events is not None:
        spec["events"] = events
    if invariants is not None:
        spec["invariants"] = invariants
    return spec


def _ewa_auction_world(
    *,
    world_id: str = "v11_ewa_auction",
    num_bidders: int = 3,
    extra_invariants: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Pure-JSON world combining B6 EWA Learning with K9 Sealed-Bid Auction."""
    return _make_world(
        world_id=world_id,
        population={
            "mode": "exact_quota_stratified",
            "total_agents": num_bidders,
            "roles": {"bidder": {"role_id": "bidder", "quota": num_bidders}},
            "strata": [{"name": "bidder", "role": "bidder", "prefix": "bid", "weight": num_bidders}],
            "default_ledgers": {"cash": 10_000},
        },
        resources={
            "cash": {
                "name": "cash",
                "asset": "cash",
                "kind": "CONSERVED",
                "unit": "cash",
                "initial_balances": {"@seller": 0},
            }
        },
        intents={"submit_bid": {"allowed_roles": ["bidder"]}},
        decisions={
            "bid_decision": {
                "decision_id": "bid_decision",
                "role": "bidder",
                "allowed_intents": ["submit_bid"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "bid_low", "intent_type": "submit_bid", "payload": {"bid": 100}},
                        {"action_id": "bid_high", "intent_type": "submit_bid", "payload": {"bid": 300}},
                    ],
                },
                "strategy": {
                    "op": "preset.ewa_learning@1",
                    "rho": 0.85,
                    "phi": 0.90,
                    "temperature": 0.5,
                    "feedback_mode": "chosen_only",
                    "counterfactual_source": "none",
                },
                "feedback": {
                    "reward_expr": "100 if feedback.successful else 0",
                    "missing": "skip_update",
                },
            }
        },
        institutions={
            "vickrey_auc": {
                "institution_id": "vickrey_auc",
                "kernel": "std.auction.sealed_bid@1",
                "intent_types": ["submit_bid"],
                "resource_scope": ["cash"],
                "params": {
                    "auction_id": "lot_main",
                    "direction": "forward",
                    "payment_rule": "second_price",
                    "reserve_price": 50,
                    "seller_account": "@seller",
                    "cash_asset": "cash",
                },
            }
        },
        invariants=extra_invariants,
    )


# ===========================================================================
# 1. Schema, Compiler Static Validation & Lowering Contracts
# ===========================================================================


def test_v11_schema_valid_and_rejects_illegal_declarative_decision() -> None:
    schema = load_schema()
    Draft202012Validator.check_schema(schema)

    # Valid K9/K10/K11 + declarative DecisionSpec compiles cleanly
    valid_spec = _ewa_auction_world()
    cw = compile_world(valid_spec)
    assert isinstance(cw, CompiledWorld)

    # Illegal strategy: valuation operator placed directly at root (must be CHOICE!)
    bad_root_spec = copy.deepcopy(valid_spec)
    bad_root_spec["decisions"]["bid_decision"]["strategy"] = {
        "op": "std.value.additive@1",
        "terms": [{"feature": "x", "weight": 1.0}],
    }
    with pytest.raises(CompileError) as exc_info:
        compile_world(bad_root_spec)
    assert exc_info.value.code == "INVALID_BEHAVIOR_SPEC"

    # Illegal CPT parameter (gamma_gain < 0.28 violates monotonicity)
    bad_cpt_spec = copy.deepcopy(valid_spec)
    bad_cpt_spec["decisions"]["bid_decision"]["strategy"] = {
        "op": "preset.prospect_theory@1",
        "gamma_gain": 0.10,
    }
    with pytest.raises(CompileError) as exc_info2:
        compile_world(bad_cpt_spec)
    assert exc_info2.value.code == "INVALID_BEHAVIOR_SPEC"

    # Missing required action_space on declarative decision
    missing_as_spec = copy.deepcopy(valid_spec)
    del missing_as_spec["decisions"]["bid_decision"]["action_space"]
    with pytest.raises(CompileError) as exc_info3:
        compile_world(missing_as_spec)
    assert exc_info3.value.code == "INVALID_BEHAVIOR_SPEC"


def test_v11_lowering_staleness_contracts_k9_k10_k11_and_monotonicity() -> None:
    spec = _make_world(
        world_id="v11_lowering_k9_k10_k11",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 4,
            "roles": {"agent": {"role_id": "agent", "quota": 4}},
            "strata": [{"name": "agent", "role": "agent", "prefix": "ag", "weight": 4}],
        },
        communication={"layers": {"social": {"layer_id": "social", "generator": "cliques"}}},
        institutions={
            "inst_k9": {
                "institution_id": "inst_k9",
                "kernel": "K9",
                "order": 1,
                "params": {"auction_id": "a1"},
            },
            "inst_k10": {
                "institution_id": "inst_k10",
                "kernel": "K10",
                "order": 2,
                "params": {"protocol_mode": "ultimatum"},
            },
            "inst_k11": {
                "institution_id": "inst_k11",
                "kernel": "K11",
                "order": 3,
                "params": {"layer_id": "social", "max_degree": 3},
            },
        },
    )
    cw = compile_world(spec)
    plan = lower_to_ssinfra_plan(cw)

    assert plan["mechanism_staleness"]["inst_k9"]["staleness_class"] == StalenessClass.STRICT_LOGICAL_BATCH.value
    assert plan["mechanism_staleness"]["inst_k10"]["staleness_class"] == StalenessClass.EXPLICIT_ORDER.value
    assert plan["mechanism_staleness"]["inst_k11"]["staleness_class"] == StalenessClass.STRICT_LOGICAL_BATCH.value
    assert plan["consistency_contracts"]["inst_k10"]["requires_total_order"] is True
    assert plan["consistency_contracts"]["inst_k9"]["requires_batch_barrier"] is True
    assert plan["consistency_contracts"]["inst_k11"]["requires_batch_barrier"] is True

    # Verify strict monotonicity: a relaxed spec staleness_class can NEVER relax compiled_staleness
    tightened = classify_institution_staleness(
        "inst_k11",
        {"kernel": "std.network.rewire@1", "staleness_class": "BOUNDED_STALENESS_OK"},
        compiled_staleness="EXPLICIT_ORDER",
    )
    assert tightened["staleness_class"] == StalenessClass.EXPLICIT_ORDER.value


# ===========================================================================
# 2. Pure-JSON Engine Integration of DeclarativeBehaviorPolicy
#    (B2 CPT, B3 Satisficing, B6 EWA, B11 Bayesian, B12 Social Identity, Dual-System)
# ===========================================================================


def test_v11_engine_declarative_b2_cpt_and_b12_social_identity_and_dual_system() -> None:
    """Zero custom Python policies: B2 CPT, B12 Social Identity, and dual_system_switch run live."""
    spec = _make_world(
        world_id="v11_b2_b12_dual_system",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 3,
            "roles": {
                "cpt_agent": {"role_id": "cpt_agent", "quota": 1},
                "id_agent": {"role_id": "id_agent", "quota": 1},
                "dual_agent": {"role_id": "dual_agent", "quota": 1},
            },
            "strata": [
                {"name": "cpt", "role": "cpt_agent", "prefix": "cpt", "weight": 1},
                {"name": "id", "role": "id_agent", "prefix": "idg", "weight": 1},
                {"name": "dual", "role": "dual_agent", "prefix": "dul", "weight": 1},
            ],
        },
        public_state={"volatility_bp": 800, "market_return_bp": 0},
        intents={
            "choose_opt": {"allowed_roles": ["cpt_agent", "id_agent", "dual_agent"]},
        },
        decisions={
            # B2 Prospect Theory: loss aversion lambda=2.25 rejects 50/50 (+100 / -100) gamble in favor of safe +5
            "cpt_dec": {
                "decision_id": "cpt_dec",
                "role": "cpt_agent",
                "allowed_intents": ["choose_opt"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "safe",
                            "intent_type": "choose_opt",
                            "payload": {"choice": "safe"},
                            "outcomes": [{"prob": 1.0, "payoff": 5.0}],
                        },
                        {
                            "action_id": "risky",
                            "intent_type": "choose_opt",
                            "payload": {"choice": "risky"},
                            "outcomes": [
                                {"prob": 0.5, "payoff": 100.0},
                                {"prob": 0.5, "payoff": -100.0},
                            ],
                        },
                    ],
                },
                "preset": {
                    "op": "preset.prospect_theory@1",
                    "loss_aversion": 2.25,
                    "choice": "argmax",
                },
            },
            # B12 Social Identity: ingroup salience drives ingroup-aligned choice
            "id_dec": {
                "decision_id": "id_dec",
                "role": "id_agent",
                "allowed_intents": ["choose_opt"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "ingroup_act",
                            "intent_type": "choose_opt",
                            "payload": {"choice": "ingroup"},
                            "features": {"base_u": 1.0, "identity_values": {"alpha": 1.0, "beta": 0.0}},
                        },
                        {
                            "action_id": "outgroup_act",
                            "intent_type": "choose_opt",
                            "payload": {"choice": "outgroup"},
                            "features": {"base_u": 1.2, "identity_values": {"alpha": 0.0, "beta": 1.0}},
                        },
                    ],
                },
                "strategy": {
                    "op": "preset.social_identity@1",
                    "identity_weight": 3.0,
                    "base_utility_feature": "base_u",
                    "saliences": {"alpha": 0.9, "beta": 0.1},
                    "choice": "argmax",
                },
            },
            # Dual-System Switch: high volatility (>= 500) triggers System 2 deliberative mode!
            "dual_dec": {
                "decision_id": "dual_dec",
                "role": "dual_agent",
                "allowed_intents": ["choose_opt"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "fast_default", "intent_type": "choose_opt", "payload": {"choice": "fast"}, "features": {"h": 10.0, "d": 1.0}},
                        {"action_id": "delib_opt", "intent_type": "choose_opt", "payload": {"choice": "delib"}, "features": {"h": 1.0, "d": 10.0}},
                    ],
                },
                "strategy": {
                    "op": "std.combine.dual_system_switch@1",
                    "trigger_expr": "public.volatility_bp >= 500",
                    "system_1": {
                        "op": "std.choice.argmax@1",
                        "input": {"op": "std.value.additive@1", "terms": [{"feature": "h", "weight": 1.0}]},
                    },
                    "system_2": {
                        "op": "std.choice.argmax@1",
                        "input": {"op": "std.value.additive@1", "terms": [{"feature": "d", "weight": 1.0}]},
                    },
                },
            },
        },
        institutions={
            "cb_noop": {
                "institution_id": "cb_noop",
                "kernel": "std.formula_budgeted@1",
                "intent_types": ["choose_opt"],
                "resource_scope": [],
                "params": {"mode": "circuit_breaker", "trigger_threshold_bp": 5000, "cooldown_ticks": 1},
            }
        },
    )

    cw = compile_world(spec)
    engine = ReferenceEngine(cw)  # ZERO Python policies!
    res = engine.run(ticks=1)
    assert res.invariant_violations == []

    # Verify exact choices and audit attribution on OracleTape
    recs = {r.agent_id: r for r in res.oracle_tape.records}
    assert recs["cpt_0000"].selected_action_id == "safe"
    assert recs["cpt_0000"].action_payload["choice"] == "safe"
    assert recs["idg_0000"].selected_action_id == "ingroup_act"
    assert recs["dul_0000"].selected_action_id == "delib_opt"
    assert recs["dul_0000"].attribution is not None
    assert recs["dul_0000"].attribution["cognitive_mode"] == "system_2"


def test_v11_engine_declarative_b3_satisficing_b6_ewa_and_b11_bayesian_across_5_ticks() -> None:
    """B3 adaptive aspiration, B6 EWA learning across 5 ticks, and B11 Bayesian updating in BehaviorMemoryStore."""
    spec = _make_world(
        world_id="v11_b3_b6_b11_learning",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 3,
            "roles": {
                "sat_role": {"role_id": "sat_role", "quota": 1},
                "ewa_role": {"role_id": "ewa_role", "quota": 1},
                "bay_role": {"role_id": "bay_role", "quota": 1},
            },
            "strata": [
                {"name": "sat", "role": "sat_role", "prefix": "sat", "weight": 1},
                {"name": "ewa", "role": "ewa_role", "prefix": "ewa", "weight": 1},
                {"name": "bay", "role": "bay_role", "prefix": "bay", "weight": 1},
            ],
            "default_ledgers": {"cash": 10_000},
        },
        resources={
            "cash": {
                "name": "cash",
                "asset": "cash",
                "kind": "CONSERVED",
                "unit": "cash",
                "initial_balances": {"@seller": 0},
            }
        },
        public_state={"signal": "good"},
        intents={"submit_bid": {"allowed_roles": ["sat_role", "ewa_role", "bay_role"]}},
        decisions={
            # B3 Satisficing with adaptive aspiration
            "sat_dec": {
                "decision_id": "sat_dec",
                "role": "sat_role",
                "allowed_intents": ["submit_bid"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "opt_a", "intent_type": "submit_bid", "payload": {"bid": 120}, "features": {"utility": 5.0}},
                        {"action_id": "opt_b", "intent_type": "submit_bid", "payload": {"bid": 80}, "features": {"utility": 2.0}},
                    ],
                },
                "strategy": {
                    "op": "preset.satisficing@1",
                    "initial_aspiration": 4.0,
                    "adaptation_rate": 0.25,
                    "adaptive": True,
                },
                "feedback": {"reward_expr": "10.0"},
            },
            # B6 EWA learning across 5 ticks
            "ewa_dec": {
                "decision_id": "ewa_dec",
                "role": "ewa_role",
                "allowed_intents": ["submit_bid"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "bid_a", "intent_type": "submit_bid", "payload": {"bid": 250}},
                        {"action_id": "bid_b", "intent_type": "submit_bid", "payload": {"bid": 150}},
                    ],
                },
                "strategy": {
                    "op": "preset.ewa_learning@1",
                    "rho": 0.9,
                    "phi": 0.9,
                    "temperature": 1.0,
                    "feedback_mode": "chosen_only",
                    "counterfactual_source": "none",
                },
                "feedback": {"reward_expr": "50.0 if feedback.admitted else 0.0"},
            },
            # B11 Bayesian Belief Updater updating posterior from public signal "good" every tick
            "bay_dec": {
                "decision_id": "bay_dec",
                "role": "bay_role",
                "allowed_intents": ["submit_bid"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "invest", "intent_type": "submit_bid", "payload": {"bid": 90}, "features": {"payoff_by_state": {"high": 100.0, "low": -50.0}}},
                        {"action_id": "hold", "intent_type": "submit_bid", "payload": {"bid": 60}, "features": {"payoff_by_state": {"high": 10.0, "low": 10.0}}},
                    ],
                },
                "strategy": {
                    "op": "preset.bayesian_updater@1",
                    "prior": {"high": 0.5, "low": 0.5},
                    "likelihoods": {
                        "high": {"good": 0.8, "bad": 0.2},
                        "low": {"good": 0.2, "bad": 0.8},
                    },
                    "signal_expr": "public.signal",
                    "choice": "argmax",
                },
                "learning": [
                    {
                        "op": "std.learn.bayesian_update@1",
                        "target_node_id": "bay_post",
                        "prior": {"high": 0.5, "low": 0.5},
                        "likelihoods": {
                            "high": {"good": 0.8, "bad": 0.2},
                            "low": {"good": 0.2, "bad": 0.8},
                        },
                    }
                ],
            },
        },
        institutions={
            "auc": {
                "institution_id": "auc",
                "kernel": "std.auction.sealed_bid@1",
                "intent_types": ["submit_bid"],
                "resource_scope": ["cash"],
                "params": {
                    "auction_id": "main",
                    "direction": "forward",
                    "payment_rule": "second_price",
                    "reserve_price": 50,
                    "seller_account": "@seller",
                },
            }
        },
        total_ticks=5,
    )

    cw = compile_world(spec)
    engine = ReferenceEngine(cw)
    res = engine.run(ticks=5)
    assert res.invariant_violations == []

    mem = engine.behavior_memory
    assert len(mem) > 0
    # Snapshot must include non-empty behavior_memory
    assert res.final_snapshot.behavior_memory is not None
    assert res.final_snapshot.behavior_memory["count"] == len(mem)

    # B3: aspiration updated 5 times toward 10.0 from 4.0: 4 + (10-4)*(1 - 0.75^5) = 8.576171875
    sat_states = mem.states_for("sat_0000", "sat_dec")
    assert len(sat_states) == 1
    assert sat_states[0].state_version == 5
    expected_asp = 10.0 - 6.0 * (0.75 ** 5)
    assert abs(sat_states[0].slots["aspiration"] - expected_asp) < 1e-9

    # B6: EWA experience_n updated 5 times and attractions are strictly positive
    ewa_states = mem.states_for("ewa_0000", "ewa_dec")
    assert len(ewa_states) == 1
    assert ewa_states[0].state_version == 5
    assert ewa_states[0].slots["experience_n"] > 3.0
    attrs_map = ewa_states[0].slots["attractions"]
    assert any(v > 0.0 for v in attrs_map.values())

    # B11: Bayesian posterior after 5 "good" signals (4:1 likelihood ratio each -> 4^5 / (4^5 + 1) = 1024/1025)
    bay_st = mem.get("bay_0000", "bay_dec", "bay_post")
    assert bay_st is not None
    assert bay_st.state_version == 5
    expected_high = (0.5 * (0.8 ** 5)) / (0.5 * (0.8 ** 5) + 0.5 * (0.2 ** 5))
    assert abs(bay_st.slots["belief_dist"]["high"] - expected_high) < 1e-9


# ===========================================================================
# 3. Full-Tick Rollback (BehaviorMemoryStore + GraphOverlay)
# ===========================================================================


def test_v11_full_tick_rollback_restores_behavior_memory_and_graph_overlay() -> None:
    """Injecting a Phase-5 invariant failure rolls back BehaviorMemoryStore, GraphOverlay, and complete_state_digest."""
    spec = _make_world(
        world_id="v11_rollback_mem_and_graph",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 4,
            "roles": {"node": {"role_id": "node", "quota": 4}},
            "strata": [
                {
                    "name": "node",
                    "role": "node",
                    "prefix": "nd",
                    "weight": 4,
                    "attributes": {"belief_bp": 5000},
                }
            ],
        },
        communication={"layers": {"social": {"layer_id": "social", "generator": "sparse_erdos_renyi", "params": {"p": 0.0}}}},
        intents={"rewire": {"allowed_roles": ["node"]}},
        decisions={
            "rewire_dec": {
                "decision_id": "rewire_dec",
                "role": "node",
                "allowed_intents": ["rewire"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "connect_nd1", "intent_type": "rewire", "payload": {"action": "ADD_EDGE", "v": "nd_0001"}},
                        {"action_id": "connect_nd2", "intent_type": "rewire", "payload": {"action": "ADD_EDGE", "v": "nd_0002"}},
                    ],
                },
                "strategy": {
                    "op": "preset.ewa_learning@1",
                    "rho": 0.8,
                    "phi": 0.8,
                    "temperature": 0.5,
                },
                "feedback": {"reward_expr": "10.0 if feedback.successful else 1.0"},
            }
        },
        institutions={
            "rewirer": {
                "institution_id": "rewirer",
                "kernel": "std.network.rewire@1",
                "intent_types": ["rewire"],
                "resource_scope": [],
                "params": {"layer_id": "social", "max_degree": 3, "allow_self_loops": False},
            }
        },
        # Trigger Phase-5 Assert failure strictly on tick 2!
        invariants=[
            {"kind": "custom_assert", "id": "fail_on_tick_2", "expr": "tick < 2"},
        ],
        total_ticks=4,
    )

    cw = compile_world(spec)
    engine = ReferenceEngine(cw, fail_fast_invariants=True)
    engine.run(ticks=2)  # Ticks 0 and 1 succeed, mutating BOTH BehaviorMemoryStore & GraphOverlay!

    assert len(engine.behavior_memory) > 0
    ov_before = engine.graph_overlay("social")
    assert ov_before is not None and ov_before.edge_count() > 0

    digest_before = engine.complete_state_digest()
    mem_digest_before = engine.behavior_memory.digest()
    graph_digest_before = ov_before.digest()
    tape_len_before = len(engine.oracle_tape)

    # Tick 2 mutates memory & graph during Phase 5, then fails Phase-5f Assert -> FULL ROLLBACK!
    with pytest.raises(InvariantViolationError):
        engine.step_tick(2)

    assert engine.complete_state_digest() == digest_before
    assert engine.behavior_memory.digest() == mem_digest_before
    ov_after = engine.graph_overlay("social")
    assert ov_after is not None and ov_after.digest() == graph_digest_before
    assert len(engine.oracle_tape) == tape_len_before


# ===========================================================================
# 4. Visit-Order Invariance, R1 Exact Memory Replay & CRN Fork Isolation
# ===========================================================================


def test_v11_visit_order_invariance_and_r1_replay_preserves_behavior_memory(tmp_path: Path) -> None:
    """Visit-order permutation AND R1_EXACT_REPLAY (with JSONL round-trip) preserve BehaviorMemoryStore bit-for-bit."""
    spec = _ewa_auction_world(world_id="v11_invariance_and_r1", num_bidders=4)
    cw = compile_world(spec)

    # 1. Visit-order invariance (Theorem 1 with stateful BehaviorMemoryStore!)
    report = ReferenceEngine.verify_agent_visit_order_invariance(cw, ticks=5)
    assert report.equivalent is True
    assert report.merkle_root_sequential == report.merkle_root_reordered
    assert report.sequential_result.final_snapshot.behavior_memory is not None
    assert (
        report.sequential_result.final_snapshot.behavior_memory
        == report.reordered_result.final_snapshot.behavior_memory
    )

    # 2. R1 Exact Replay: persist OracleTape (with memory transitions) to JSONL and reload!
    live_engine = ReferenceEngine(cw)
    live_res = live_engine.run(ticks=5)
    assert len(live_engine.behavior_memory) == 4
    tape_file = tmp_path / "v11_r1_tape.jsonl"
    live_res.oracle_tape.to_jsonl(tape_file)
    reloaded_tape = OracleTape.from_jsonl(tape_file)
    assert reloaded_tape.digest() == live_res.oracle_tape.digest()

    # Replay WITHOUT executing original policies (policies=None, strict R1_EXACT_REPLAY)!
    replay_engine = ReferenceEngine(
        cw,
        execution_policy=ExecutionPolicy(replay_profile="R1_EXACT_REPLAY"),
        oracle_tape=reloaded_tape,
    )
    replay_res = replay_engine.run(ticks=5)

    assert replay_res.merkle_root == live_res.merkle_root
    assert replay_res.final_snapshot.semantic_digest() == live_res.final_snapshot.semantic_digest()
    assert replay_engine.behavior_memory.digest() == live_engine.behavior_memory.digest()
    assert replay_engine.complete_state_digest() == live_engine.complete_state_digest()

    # 3. CRN fork_and_intervene isolation on stateful EWA engine
    cf = live_engine.fork_and_intervene(
        fork_tick=2,
        intervention_patch={"vickrey_auc.params.reserve_price": 500},
        end_tick=5,
    )
    assert cf.pre_fork_delta_max == 0.0
    assert cf.baseline.merkle_root == live_res.merkle_root
    assert cf.treatment.merkle_root != cf.baseline.merkle_root


# ===========================================================================
# 5. Live End-to-End Engine Execution of K9, K10, K11
# ===========================================================================


def test_v11_e2e_k9_vickrey_forward_and_reverse_procurement() -> None:
    """K9 forward Vickrey second-price auction + reverse procurement auction with exact conservation."""
    # Forward Vickrey auction with item delivery
    fwd_spec = _make_world(
        world_id="v11_e2e_k9_vickrey",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 3,
            "roles": {"bidder": {"role_id": "bidder", "quota": 3}},
            "strata": [{"name": "bidder", "role": "bidder", "prefix": "b", "weight": 3}],
            "default_ledgers": {"cash": 1000, "item": 0},
        },
        resources={
            "cash": {"name": "cash", "asset": "cash", "kind": "CONSERVED", "unit": "cash", "initial_balances": {"@seller": 0}},
            "item": {"name": "item", "asset": "item", "kind": "CONSERVED", "unit": "item", "initial_balances": {"@seller": 1}},
        },
        intents={"bid": {"allowed_roles": ["bidder"]}},
        institutions={
            "vickrey": {
                "institution_id": "vickrey",
                "kernel": "std.auction.sealed_bid@1",
                "intent_types": ["bid"],
                "resource_scope": ["cash", "item"],
                "params": {
                    "auction_id": "art_1",
                    "direction": "forward",
                    "payment_rule": "second_price",
                    "reserve_price": 100,
                    "seller_account": "@seller",
                    "cash_asset": "cash",
                    "item_asset": "item",
                    "item_qty": 1,
                },
            }
        },
    )
    fwd_pol = _ScriptedPolicy(
        lambda aid, _r, _t, _o: ("bid", {"bid": {"b_0000": 450, "b_0001": 320, "b_0002": 180}[aid]})
    )
    res_fwd = ReferenceEngine(compile_world(fwd_spec), policies=fwd_pol).run(ticks=1)
    assert res_fwd.invariant_violations == []
    # Winner b_0000 pays second-highest bid = 320 and receives item!
    bal_f = res_fwd.final_snapshot.ledger_balances
    assert bal_f["cash"]["b_0000"] == 680
    assert bal_f["cash"]["@seller"] == 320
    assert bal_f["item"]["b_0000"] == 1
    assert bal_f["item"]["@seller"] == 0

    # Reverse procurement auction (lowest ask wins, second-price pays min(reserve, second_ask))
    rev_spec = _make_world(
        world_id="v11_e2e_k9_procurement",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 3,
            "roles": {"supplier": {"role_id": "supplier", "quota": 3}},
            "strata": [{"name": "supplier", "role": "supplier", "prefix": "s", "weight": 3}],
            "default_ledgers": {"cash": 0},
        },
        resources={
            "cash": {"name": "cash", "asset": "cash", "kind": "CONSERVED", "unit": "cash", "initial_balances": {"@buyer": 1000}},
        },
        intents={"ask": {"allowed_roles": ["supplier"]}},
        institutions={
            "procure": {
                "institution_id": "procure",
                "kernel": "std.auction.sealed_bid@1",
                "intent_types": ["ask"],
                "resource_scope": ["cash"],
                "params": {
                    "auction_id": "gov_rfp",
                    "direction": "reverse",
                    "payment_rule": "second_price",
                    "reserve_price": 500,
                    "buyer_account": "@buyer",
                    "cash_asset": "cash",
                },
            }
        },
    )
    rev_pol = _ScriptedPolicy(
        lambda aid, _r, _t, _o: ("ask", {"ask": {"s_0000": 260, "s_0001": 340, "s_0002": 600}[aid]})
    )
    res_rev = ReferenceEngine(compile_world(rev_spec), policies=rev_pol).run(ticks=1)
    assert res_rev.invariant_violations == []
    bal_r = res_rev.final_snapshot.ledger_balances["cash"]
    # s_0000 wins (lowest ask 260), paid second-lowest eligible ask 340 (s_0002=600 rejected above reserve 500)
    assert bal_r["s_0000"] == 340
    assert bal_r["@buyer"] == 660


def test_v11_e2e_k10_ultimatum_rubinstein_and_escrow_dispute_refund() -> None:
    """K10 multi-tick Ultimatum, Rubinstein alternating bargaining, and Escrow dispute->refund."""
    # 1. Ultimatum (tick 0 OFFER -> tick 1 ACCEPT -> settled from @pot)
    ult_spec = _make_world(
        world_id="v11_e2e_k10_ultimatum",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 2,
            "roles": {"player": {"role_id": "player", "quota": 2}},
            "strata": [{"name": "player", "role": "player", "prefix": "p", "weight": 2}],
            "default_ledgers": {"cash": 0},
        },
        resources={
            "cash": {"name": "cash", "asset": "cash", "kind": "CONSERVED", "unit": "cash", "initial_balances": {"@pot": 100}},
        },
        intents={"bargain": {"allowed_roles": ["player"]}, "noop": {"allowed_roles": ["player"]}},
        institutions={
            "ult": {
                "institution_id": "ult",
                "kernel": "std.protocol.bargain@1",
                "intent_types": ["bargain"],
                "resource_scope": ["cash"],
                "params": {"institution_id": "ult", "protocol_mode": "ultimatum", "pot_account": "@pot"},
            }
        },
    )

    def _ult_fn(aid: str, _r: str, tick: int, _o: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        if tick == 0 and aid == "p_0000":
            return ("bargain", {"action": "OFFER", "negotiation_id": "u1", "responder": "p_0001", "pot_size": 100, "proposer_share": 60, "responder_share": 40})
        if tick == 1 and aid == "p_0001":
            return ("bargain", {"action": "ACCEPT", "negotiation_id": "u1"})
        return ("noop", {})

    res_ult = ReferenceEngine(compile_world(ult_spec), policies=_ScriptedPolicy(_ult_fn)).run(ticks=2)
    assert res_ult.invariant_violations == []
    assert res_ult.final_snapshot.ledger_balances["cash"]["p_0000"] == 60
    assert res_ult.final_snapshot.ledger_balances["cash"]["p_0001"] == 40
    assert res_ult.final_snapshot.ledger_balances["cash"]["@pot"] == 0

    # 2. Rubinstein alternating offers (tick 0 OFFER -> tick 1 COUNTEROFFER -> tick 2 ACCEPT)
    rub_spec = copy.deepcopy(ult_spec)
    rub_spec["metadata"]["world_id"] = "v11_e2e_k10_rubinstein"
    rub_spec["institutions"]["ult"]["params"]["protocol_mode"] = "bilateral_bargain"
    rub_spec["institutions"]["ult"]["params"]["max_rounds"] = 5

    def _rub_fn(aid: str, _r: str, tick: int, _o: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        if tick == 0 and aid == "p_0000":
            return ("bargain", {"action": "OFFER", "negotiation_id": "r1", "responder": "p_0001", "pot_size": 100, "proposer_share": 80, "responder_share": 20})
        if tick == 1 and aid == "p_0001":
            return ("bargain", {"action": "COUNTEROFFER", "negotiation_id": "r1", "proposer_share": 55, "responder_share": 45})
        if tick == 2 and aid == "p_0000":
            return ("bargain", {"action": "ACCEPT", "negotiation_id": "r1"})
        return ("noop", {})

    res_rub = ReferenceEngine(compile_world(rub_spec), policies=_ScriptedPolicy(_rub_fn)).run(ticks=3)
    assert res_rub.invariant_violations == []
    assert res_rub.final_snapshot.ledger_balances["cash"]["p_0000"] == 55
    assert res_rub.final_snapshot.ledger_balances["cash"]["p_0001"] == 45

    # 3. Escrow contract: CREATE_ESCROW -> DISPUTE -> ARBITRATE_REFUND
    esc_spec = _make_world(
        world_id="v11_e2e_k10_escrow",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 3,
            "roles": {
                "buyer": {"role_id": "buyer", "quota": 1},
                "seller": {"role_id": "seller", "quota": 1},
                "arb": {"role_id": "arb", "quota": 1},
            },
            "strata": [
                {"name": "buyer", "role": "buyer", "prefix": "buy", "weight": 1},
                {"name": "seller", "role": "seller", "prefix": "sel", "weight": 1},
                {"name": "arb", "role": "arb", "prefix": "arb", "weight": 1},
            ],
            "default_ledgers": {"cash": 500},
        },
        intents={"escrow_op": {"allowed_roles": ["buyer", "seller", "arb"]}, "noop": {"allowed_roles": ["buyer", "seller", "arb"]}},
        institutions={
            "esc": {
                "institution_id": "esc",
                "kernel": "std.protocol.bargain@1",
                "intent_types": ["escrow_op"],
                "resource_scope": ["cash"],
                "params": {
                    "institution_id": "esc",
                    "protocol_mode": "escrow_contract",
                    "default_arbitrator": "arb_0000",
                },
            }
        },
    )

    def _esc_fn(aid: str, _r: str, tick: int, _o: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        if tick == 0 and aid == "buy_0000":
            return ("escrow_op", {"action": "CREATE_ESCROW", "negotiation_id": "ord_1", "seller": "sel_0000", "amount": 300, "arbitrator": "arb_0000"})
        if tick == 1 and aid == "buy_0000":
            return ("escrow_op", {"action": "DISPUTE", "negotiation_id": "ord_1"})
        if tick == 2 and aid == "arb_0000":
            return ("escrow_op", {"action": "ARBITRATE_REFUND", "negotiation_id": "ord_1"})
        return ("noop", {})

    eng_esc = ReferenceEngine(compile_world(esc_spec), policies=_ScriptedPolicy(_esc_fn))
    s0 = eng_esc.step_tick(0)
    assert s0.ledger_balances["cash"]["buy_0000"] == 200
    assert s0.ledger_balances["cash"]["@escrow"] == 300
    eng_esc.step_tick(1)
    s2 = eng_esc.step_tick(2)
    assert s2.ledger_balances["cash"]["buy_0000"] == 500
    assert s2.ledger_balances["cash"]["@escrow"] == 0
    assert s2.ledger_balances["cash"]["sel_0000"] == 500


def test_v11_e2e_k11_dynamic_rewire_visible_to_exposure_funnel_next_tick() -> None:
    """K11 adds edge (a_0000, a_0001) in tick 0; tick 1 ExposureFunnel delivers a message along the new edge!"""
    spec = _make_world(
        world_id="v11_e2e_k11_next_tick_funnel",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 3,
            "roles": {"user": {"role_id": "user", "quota": 3}},
            "strata": [{"name": "user", "role": "user", "prefix": "u", "weight": 3}],
        },
        communication={
            "layers": {
                "social": {
                    "layer_id": "social",
                    "generator": "sparse_erdos_renyi",
                    "directed": False,
                    "params": {"p": 0.0, "delay_ticks": 0, "p_del_bp": 10_000},
                }
            }
        },
        intents={"rewire": {"allowed_roles": ["user"]}, "noop": {"allowed_roles": ["user"]}},
        institutions={
            "net": {
                "institution_id": "net",
                "kernel": "std.network.rewire@1",
                "intent_types": ["rewire"],
                "resource_scope": [],
                "params": {"layer_id": "social", "max_degree": 2, "allow_self_loops": False},
            }
        },
        events=[
            {
                "event_id": "msg_t1",
                "kind": "emit",
                "tick": 1,
                "target_phase": 1,
                "topic": "message",
                "payload": {
                    "sender_id": "u_0000",
                    "layer_id": "social",
                    "msg_topic": "news",
                    "stance_bp": 4000,
                    "urgency_bp": 9000,
                },
            }
        ],
    )

    inbox_seen_t1: dict[str, list[dict[str, Any]]] = {}

    def _pol(aid: str, _r: str, tick: int, obs: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        if tick == 0 and aid == "u_0000":
            return ("rewire", {"action": "ADD_EDGE", "v": "u_0001", "weight_bp": 8000})
        if tick == 1:
            inbox_seen_t1[aid] = list(obs.get("inbox", []))
        return ("noop", {})

    eng = ReferenceEngine(compile_world(spec), policies=_ScriptedPolicy(_pol))
    res = eng.run(ticks=2)
    assert res.invariant_violations == []

    ov = eng.graph_overlay("social")
    assert ov is not None
    assert ov.has_edge("u_0000", "u_0001") is True
    assert ov.has_edge("u_0001", "u_0000") is True  # Undirected symmetry
    assert res.final_snapshot.graph_overlays is not None
    assert "social" in res.final_snapshot.graph_overlays
    # Crucially: u_0001 received u_0000's tick-1 message through the newly rewired edge!
    assert len(inbox_seen_t1["u_0001"]) == 1
    assert inbox_seen_t1["u_0001"][0]["sender_id"] == "u_0000"
    assert len(inbox_seen_t1["u_0002"]) == 0


# ===========================================================================
# 6. Positive + Negative Live Execution of ALL 4 Upgraded Macros (14/14 verified!)
# ===========================================================================


def test_v11_macro_11_circuit_breaker_positive_halt_block_reopen_and_negative() -> None:
    """macro.circuit_breaker@1: halts on crash, blocks trades during cooldown, auto-reopens, and ignores mild moves."""
    assert MACRO_REGISTRY["macro.circuit_breaker@1"].execution_tier == "executable_verified"

    def _cb_world(shock_bp: int) -> dict[str, Any]:
        return _make_world(
            world_id=f"v11_macro_cb_{abs(shock_bp)}",
            population={
                "mode": "exact_quota_stratified",
                "total_agents": 2,
                "roles": {"trader": {"role_id": "trader", "quota": 2}},
                "strata": [{"name": "trader", "role": "trader", "prefix": "tr", "weight": 2}],
                "default_ledgers": {"cash": 10_000, "shares": 20},
            },
            resources={
                "cash": {"name": "cash", "asset": "cash", "kind": "CONSERVED", "unit": "cash"},
                "shares": {"name": "shares", "asset": "shares", "kind": "CONSERVED", "unit": "shares"},
            },
            public_state={"market_halted": False, "market_return_bp": shock_bp, "ref_price": 100, "p_ref": 100},
            intents={
                "limit_order": {"allowed_roles": ["trader"]},
                "risk_signal": {"allowed_roles": ["trader"]},
            },
            institutions={
                "cb": {
                    "institution_id": "cb",
                    "macro": "macro.circuit_breaker@1",
                    "order": 1,
                    "params": {
                        "trigger_threshold_bp": 700,
                        "cooldown_ticks": 2,
                        "guarded_intents": ["limit_order"],
                    },
                },
                "mkt": {
                    "institution_id": "mkt",
                    "macro": "macro.stock_call_auction@1",
                    "order": 2,
                    "params": {"cash_resource": "cash", "shares_resource": "shares", "price_limit_bp": 1000},
                },
            },
            events=[
                # Calm market returns from tick 1 onward so post-cooldown reopen stays ACTIVE
                {
                    "event_id": "calm_t1",
                    "kind": "emit",
                    "tick": 1,
                    "target_phase": 0,
                    "topic": "public_patch",
                    "payload": {"public_state": {"market_return_bp": 0}},
                }
            ],
            total_ticks=4,
        )

    trade_pol = _ScriptedPolicy(
        lambda aid, _r, _t, _o: (
            ("limit_order", {"side": "BUY", "price": 102, "limit_price": 102, "qty": 2})
            if aid == "tr_0000"
            else ("limit_order", {"side": "SELL", "price": 100, "limit_price": 100, "qty": 2})
        )
    )

    # POSITIVE: -900 bp triggers halt at tick 0 -> halt_until_tick = 2 -> ticks 1 & 2 blocked -> tick 3 reopens!
    eng_pos = ReferenceEngine(compile_world(_cb_world(-900)), policies=trade_pol)
    s0 = eng_pos.step_tick(0)
    assert s0.public_state["market_halted"] is True
    assert s0.public_state["halt_until_tick"] == 2
    assert s0.public_state["cb_state"] == "HALTED"
    assert s0.public_state["halt_count"] == 1
    shares_after_t0 = s0.ledger_balances["shares"]["tr_0000"]

    # Tick 1 & Tick 2: trading intents MUST be rejected (blocked)
    s1 = eng_pos.step_tick(1)
    assert s1.public_state["market_halted"] is True
    assert s1.agent_attrs["tr_0000"]["last_outcome"]["status"] == "REJECTED"
    assert s1.ledger_balances["shares"]["tr_0000"] == shares_after_t0

    s2 = eng_pos.step_tick(2)
    assert s2.public_state["market_halted"] is True
    assert s2.agent_attrs["tr_0000"]["last_outcome"]["status"] == "REJECTED"
    assert s2.ledger_balances["shares"]["tr_0000"] == shares_after_t0

    # Tick 3 (3 > 2): auto-reopens in Phase 0 -> trades clear again!
    s3 = eng_pos.step_tick(3)
    assert s3.public_state["market_halted"] is False
    assert s3.public_state["cb_state"] == "ACTIVE"
    assert s3.ledger_balances["shares"]["tr_0000"] == shares_after_t0 + 2

    # NEGATIVE: mild -200 bp (< 700 bp) never triggers halt
    eng_neg = ReferenceEngine(compile_world(_cb_world(-200)), policies=trade_pol)
    res_neg = eng_neg.run(ticks=2)
    assert res_neg.invariant_violations == []
    assert res_neg.final_snapshot.public_state["market_halted"] is False
    assert res_neg.final_snapshot.public_state["halt_count"] == 0


def test_v11_macro_12_network_rewiring_positive_homophily_and_negative_degree_cap() -> None:
    """macro.network_rewiring@1: real K11 GraphOverlay rewiring + strict degree cap & self-loop rejection."""
    assert MACRO_REGISTRY["macro.network_rewiring@1"].execution_tier == "executable_verified"

    spec = _make_world(
        world_id="v11_macro_rewiring",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 4,
            "roles": {"user": {"role_id": "user", "quota": 4}},
            "strata": [
                {"name": "hi", "role": "user", "prefix": "u", "weight": 4, "attributes": {"belief_bp": 5000}},
            ],
        },
        communication={
            "layers": {
                "social": {"layer_id": "social", "generator": "sparse_erdos_renyi", "directed": False, "params": {"p": 0.0}}
            }
        },
        intents={"rewire_edge": {"allowed_roles": ["user"]}},
        institutions={
            "rewire_inst": {
                "institution_id": "rewire_inst",
                "macro": "macro.network_rewiring@1",
                "params": {
                    "graph_layer": "social",
                    "max_degree": 1,
                    "similarity_threshold_bp": 6000,
                    "allow_self_loops": False,
                },
            }
        },
    )

    # All 3 agents (u_0001, u_0002, u_0003) try to connect to u_0000 (max_degree=1!), while u_0000 tries a self-loop!
    pol = _ScriptedPolicy(
        lambda aid, _r, _t, _o: (
            ("rewire_edge", {"action": "ADD_EDGE", "v": "u_0000"})
            if aid != "u_0000"
            else ("rewire_edge", {"action": "ADD_EDGE", "v": "u_0000"})  # self-loop -> REJECTED!
        )
    )
    eng = ReferenceEngine(compile_world(spec), policies=pol)
    res = eng.run(ticks=1)
    assert res.invariant_violations == []

    ov = eng.graph_overlay("social")
    assert ov is not None
    # Self-loop rejected, AND only 1 of the 3 concurrent requesters can connect to u_0000 (max_degree=1!)
    assert ov.has_edge("u_0000", "u_0000") is False
    assert ov.degree("u_0000") == 1
    assert ov.edge_count() == 1
    assert res.final_snapshot.public_state["max_node_degree"] == 1
    assert res.final_snapshot.agent_attrs["u_0000"]["last_outcome"]["status"] == "REJECTED"
    assert res.final_snapshot.agent_attrs["u_0000"]["last_outcome"]["details"]["reason"] == "self_loop_forbidden"


def test_v11_macro_13_reputation_ema_decay_positive_exact_integer_and_negative() -> None:
    """macro.reputation_ema_decay@1: exact integer EMA aggregation, baseline decay, and invalid-score rejection."""
    assert MACRO_REGISTRY["macro.reputation_ema_decay@1"].execution_tier == "executable_verified"

    spec = _make_world(
        world_id="v11_macro_reputation",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 3,
            "roles": {"member": {"role_id": "member", "quota": 3}},
            "strata": [
                {
                    "name": "member",
                    "role": "member",
                    "prefix": "m",
                    "weight": 3,
                    "attributes": {"reputation_bp": 8000},
                }
            ],
        },
        intents={"endorse": {"allowed_roles": ["member"]}},
        institutions={
            "rep": {
                "institution_id": "rep",
                "macro": "macro.reputation_ema_decay@1",
                "params": {
                    "alpha_bp": 2500,
                    "decay_bp": 1000,
                    "baseline_bp": 5000,
                    "no_feedback": "decay_to_baseline",
                },
            }
        },
    )

    # m_0000 & m_0001 rate m_0000 with 4000 and 6000 (mean s_bar = 5000).
    # m_0002 submits invalid out-of-range score 20000 targeting m_0001 -> REJECTED!
    # Unrated m_0001 and m_0002 decay toward baseline 5000 by decay_bp=1000!
    pol = _ScriptedPolicy(
        lambda aid, _r, _t, _o: {
            "m_0000": ("endorse", {"target_id": "m_0000", "score_bp": 4000}),
            "m_0001": ("endorse", {"target_id": "m_0000", "score_bp": 6000}),
            "m_0002": ("endorse", {"target_id": "m_0001", "score_bp": 20_000}),
        }[aid]
    )
    res = ReferenceEngine(compile_world(spec), policies=pol).run(ticks=1)
    assert res.invariant_violations == []

    # Exact integer EMA for m_0000: ((10000 - 2500)*8000 + 2500*5000) // 10000 = 7250
    assert res.final_snapshot.agent_attrs["m_0000"]["reputation_bp"] == 7250
    # Exact integer natural decay for unrated m_0001: ((10000 - 1000)*8000 + 1000*5000) // 10000 = 7700
    assert res.final_snapshot.agent_attrs["m_0001"]["reputation_bp"] == 7700
    assert res.final_snapshot.agent_attrs["m_0002"]["reputation_bp"] == 7700
    # Negative: m_0002's out-of-range score was REJECTED
    assert res.final_snapshot.agent_attrs["m_0002"]["last_outcome"]["status"] == "REJECTED"


def test_v11_macro_14_endogenous_bank_run_positive_depletion_and_negative_suspension() -> None:
    """macro.endogenous_bank_run@1: real reserve transfers, deposit claim debits, and halt when reserve hits 0."""
    assert MACRO_REGISTRY["macro.endogenous_bank_run@1"].execution_tier == "executable_verified"

    spec = _make_world(
        world_id="v11_macro_bank_run",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 3,
            "roles": {"depositor": {"role_id": "depositor", "quota": 3}},
            "strata": [
                {
                    "name": "dep",
                    "role": "depositor",
                    "prefix": "dep",
                    "weight": 3,
                    "attributes": {"deposit": 400},
                }
            ],
            "default_ledgers": {"CNY": 100},
        },
        resources={
            "bank_reserve": {
                "name": "bank_reserve",
                "asset": "CNY",
                "kind": "CONSERVED",
                "unit": "CNY",
                "initial_minor_units": 600,
            }
        },
        intents={"withdraw": {"allowed_roles": ["depositor"]}},
        institutions={
            "bank": {
                "institution_id": "bank",
                "macro": "macro.endogenous_bank_run@1",
                "params": {
                    "reserve_resource": "bank_reserve",
                    "queue_method": "fifo",
                    "deposit_field": "deposit",
                },
            }
        },
        total_ticks=2,
    )

    # All 3 depositors request 500 (> deposit 400!), competing for bank_reserve = 600 in FIFO order:
    # - dep_0000 capped at deposit=400 -> gets 400 (cash 100->500, deposit 400->0, reserve 600->200)
    # - dep_0001 capped at deposit=400 -> gets remaining 200 (cash 100->300, deposit 400->200, reserve 200->0)
    # - dep_0002 -> gets 0 (cash 100, deposit 400)
    pol = _ScriptedPolicy(lambda _aid, _r, _t, _o: ("withdraw", {"amount": 500}))
    eng = ReferenceEngine(compile_world(spec), policies=pol)

    s0 = eng.step_tick(0)
    bal0 = s0.ledger_balances["CNY"]
    assert bal0["bank_reserve"] == 0
    assert bal0["dep_0000"] == 500
    assert bal0["dep_0001"] == 300
    assert bal0["dep_0002"] == 100
    assert s0.agent_attrs["dep_0000"]["deposit"] == 0
    assert s0.agent_attrs["dep_0001"]["deposit"] == 200
    assert s0.agent_attrs["dep_0002"]["deposit"] == 400
    assert s0.public_state["bank_suspended"] is True
    assert s0.public_state["reserve_remaining"] == 0
    # Exact conservation: 600 + 3*100 == 900
    assert bal0["bank_reserve"] + bal0["dep_0000"] + bal0["dep_0001"] + bal0["dep_0002"] == 900

    # Negative (tick 1): reserve is already 0 -> all further withdrawals halted cleanly with 0 transfer!
    s1 = eng.step_tick(1)
    assert eng._invariant_violations == []
    bal1 = s1.ledger_balances["CNY"]
    assert bal1["bank_reserve"] == 0
    assert bal1["dep_0000"] == 500
    assert bal1["dep_0001"] == 300
    assert bal1["dep_0002"] == 100
    assert s1.agent_attrs["dep_0001"]["deposit"] == 200
    assert s1.agent_attrs["dep_0002"]["deposit"] == 400


# ===========================================================================
# 7. Round-2 Adversarial Sign-Off Hardening Regression Gates (3 P0 + 6 P1)
# ===========================================================================


def test_v11_r2_p0_01_k10_disputed_and_escrowed_deadline_expiry() -> None:
    """P0-01: CREATE_ESCROW -> DISPUTE -> deadline cleanly settles escrow_amount==0 with 0 violations."""

    def _run_dispute_expiry(policy_name: str, *, dispute_at_t1: bool = True) -> Any:
        spec = _make_world(
            world_id=f"v11_r2_p0_01_{policy_name}_{int(dispute_at_t1)}",
            population={
                "mode": "exact_quota_stratified",
                "total_agents": 3,
                "roles": {
                    "buyer": {"role_id": "buyer", "quota": 1},
                    "seller": {"role_id": "seller", "quota": 1},
                    "arb": {"role_id": "arb", "quota": 1},
                },
                "strata": [
                    {"name": "buyer", "role": "buyer", "prefix": "buy", "weight": 1},
                    {"name": "seller", "role": "seller", "prefix": "sel", "weight": 1},
                    {"name": "arb", "role": "arb", "prefix": "arb", "weight": 1},
                ],
                "default_ledgers": {"cash": 500},
            },
            intents={
                "escrow_op": {"allowed_roles": ["buyer", "seller", "arb"]},
                "noop": {"allowed_roles": ["buyer", "seller", "arb"]},
            },
            institutions={
                "esc": {
                    "institution_id": "esc",
                    "kernel": "std.protocol.bargain@1",
                    "intent_types": ["escrow_op"],
                    "resource_scope": ["cash"],
                    "params": {
                        "institution_id": "esc",
                        "protocol_mode": "escrow_contract",
                        "default_arbitrator": "arb_0000",
                        "dispute_expiry_policy": policy_name,
                        "dispute_extension_ticks": 3,
                    },
                }
            },
            total_ticks=4,
        )

        def _pol_fn(aid: str, _r: str, tick: int, _o: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            if tick == 0 and aid == "buy_0000":
                return (
                    "escrow_op",
                    {
                        "action": "CREATE_ESCROW",
                        "negotiation_id": "ord_exp",
                        "seller": "sel_0000",
                        "amount": 300,
                        "deadline_tick": 2,
                    },
                )
            if dispute_at_t1 and tick == 1 and aid == "buy_0000":
                return ("escrow_op", {"action": "DISPUTE", "negotiation_id": "ord_exp"})
            if policy_name == "extend_arbitration" and tick == 3 and aid == "arb_0000":
                return ("escrow_op", {"action": "ARBITRATE_RELEASE", "negotiation_id": "ord_exp"})
            return ("noop", {})

        eng = ReferenceEngine(compile_world(spec), policies=_ScriptedPolicy(_pol_fn))
        return eng

    # 1. Default refund_buyer on DISPUTED deadline expiration
    eng_ref = _run_dispute_expiry("refund_buyer", dispute_at_t1=True)
    res_ref = eng_ref.run(ticks=3)
    assert res_ref.invariant_violations == []
    st_ref = res_ref.final_snapshot.public_state["protocol_states:esc"]["ord_exp"]
    assert st_ref["status"] == "REFUNDED"
    assert st_ref["escrow_amount"] == 0
    assert st_ref["settled"] is True
    bal_ref = res_ref.final_snapshot.ledger_balances["cash"]
    assert bal_ref["buy_0000"] == 500
    assert bal_ref["sel_0000"] == 500
    assert bal_ref["@escrow"] == 0

    # 2. release_seller on DISPUTED deadline expiration
    eng_rel = _run_dispute_expiry("release_seller", dispute_at_t1=True)
    res_rel = eng_rel.run(ticks=3)
    assert res_rel.invariant_violations == []
    st_rel = res_rel.final_snapshot.public_state["protocol_states:esc"]["ord_exp"]
    assert st_rel["status"] == "SETTLED"
    assert st_rel["escrow_amount"] == 0
    assert st_rel["settled"] is True
    bal_rel = res_rel.final_snapshot.ledger_balances["cash"]
    assert bal_rel["buy_0000"] == 200
    assert bal_rel["sel_0000"] == 800
    assert bal_rel["@escrow"] == 0

    # 3. extend_arbitration extends deadline at tick 2 and allows arbitrator ruling at tick 3
    eng_ext = _run_dispute_expiry("extend_arbitration", dispute_at_t1=True)
    eng_ext.step_tick(0)
    eng_ext.step_tick(1)
    s2 = eng_ext.step_tick(2)
    st_ext2 = s2.public_state["protocol_states:esc"]["ord_exp"]
    assert st_ext2["status"] == "DISPUTED"
    assert st_ext2["settled"] is False
    assert st_ext2["escrow_amount"] == 300
    assert st_ext2["deadline_tick"] == 5
    s3 = eng_ext.step_tick(3)
    assert eng_ext._invariant_violations == []
    st_ext3 = s3.public_state["protocol_states:esc"]["ord_exp"]
    assert st_ext3["status"] == "ARBITRATED"
    assert st_ext3["escrow_amount"] == 0
    assert st_ext3["settled"] is True
    assert s3.ledger_balances["cash"]["sel_0000"] == 800
    assert s3.ledger_balances["cash"]["@escrow"] == 0

    # 4. ESCROWED reaching deadline directly (without DISPUTE) refunds buyer cleanly
    eng_esc = _run_dispute_expiry("refund_buyer", dispute_at_t1=False)
    res_esc = eng_esc.run(ticks=3)
    assert res_esc.invariant_violations == []
    st_esc = res_esc.final_snapshot.public_state["protocol_states:esc"]["ord_exp"]
    assert st_esc["status"] == "REFUNDED"
    assert st_esc["escrow_amount"] == 0
    assert st_esc["settled"] is True
    assert res_esc.final_snapshot.ledger_balances["cash"]["buy_0000"] == 500
    assert res_esc.final_snapshot.ledger_balances["cash"]["@escrow"] == 0


def test_v11_r2_p0_02_k10_unauthorized_payload_overrides_rejected() -> None:
    """P0-02: K10 strictly rejects unauthorized payload overrides of pot_account/escrow_account/arbitrator."""
    from societyir.kernels.protocol import FrozenView, ResourceEnvelope
    from societyir.kernels.protocol_fsm import ProtocolFSMKernel
    from societyir.schema.types import Intent

    k10 = ProtocolFSMKernel()
    rng = AddressedRNG(42)

    view = FrozenView(
        tick=0,
        ledger_balances={
            "@pot": {"cash": 500},
            "@escrow": {"cash": 0},
            "victim_vault": {"cash": 9999},
            "attacker": {"cash": 500},
            "seller": {"cash": 0},
            "rogue_escrow": {"cash": 0},
        },
    )

    # 1. Bargain OPEN & implicit OFFER attempting to override pot_account -> REJECTED_UNAUTHORIZED
    bargain_params = {
        "institution_id": "bargain_auth",
        "protocol_mode": "bilateral_bargain",
        "pot_account": "@pot",
    }
    p_bargain = k10.resolve(
        view,
        (
            Intent(
                intent_id="bad_open_pot",
                agent_id="attacker",
                intent_type="OPEN",
                payload={
                    "action": "OPEN",
                    "negotiation_id": "n_steal_1",
                    "responder": "seller",
                    "pot_size": 100,
                    "pot_account": "victim_vault",
                },
                logical_time=(0, 2, 0),
                logical_seq=1,
            ),
            Intent(
                intent_id="bad_offer_pot",
                agent_id="attacker",
                intent_type="OFFER",
                payload={
                    "action": "OFFER",
                    "negotiation_id": "n_steal_2",
                    "responder": "seller",
                    "pot_size": 100,
                    "proposer_share": 90,
                    "responder_share": 10,
                    "pot_account": "victim_vault",
                },
                logical_time=(0, 2, 0),
                logical_seq=2,
            ),
            Intent(
                intent_id="ok_offer_pot",
                agent_id="attacker",
                intent_type="OFFER",
                payload={
                    "action": "OFFER",
                    "negotiation_id": "n_legit",
                    "responder": "seller",
                    "pot_size": 100,
                    "proposer_share": 50,
                    "responder_share": 50,
                    "pot_account": "@pot",
                },
                logical_time=(0, 2, 0),
                logical_seq=3,
            ),
        ),
        ResourceEnvelope(),
        bargain_params,
        rng,
    )
    assert p_bargain.certificate.valid is True
    by_id_b = {o.intent_id: o for o in p_bargain.outcomes}
    assert by_id_b["bad_open_pot"].status == "REJECTED_UNAUTHORIZED"
    assert by_id_b["bad_open_pot"].details["reason"] == "unauthorized_pot_account"
    assert by_id_b["bad_offer_pot"].status == "REJECTED_UNAUTHORIZED"
    assert by_id_b["bad_offer_pot"].details["reason"] == "unauthorized_pot_account"
    assert by_id_b["ok_offer_pot"].status == "OFFER_PENDING"

    # 2. Escrow CREATE_ESCROW attempting to override escrow_account or self-appoint arbitrator -> REJECTED_UNAUTHORIZED
    escrow_params = {
        "institution_id": "esc_auth",
        "protocol_mode": "escrow_contract",
        "escrow_account": "@escrow",
        "default_arbitrator": "@judge",
        "authorized_arbitrators": ["@judge", "@panel_arb"],
    }
    p_esc = k10.resolve(
        view,
        (
            Intent(
                intent_id="bad_escrow_acct",
                agent_id="attacker",
                intent_type="CREATE_ESCROW",
                payload={
                    "action": "CREATE_ESCROW",
                    "negotiation_id": "e_bad_acct",
                    "seller": "seller",
                    "amount": 100,
                    "escrow_account": "rogue_escrow",
                },
                logical_time=(0, 2, 0),
                logical_seq=1,
            ),
            Intent(
                intent_id="bad_arb",
                agent_id="attacker",
                intent_type="CREATE_ESCROW",
                payload={
                    "action": "CREATE_ESCROW",
                    "negotiation_id": "e_bad_arb",
                    "seller": "seller",
                    "amount": 100,
                    "arbitrator": "attacker",
                },
                logical_time=(0, 2, 0),
                logical_seq=2,
            ),
            Intent(
                intent_id="ok_esc_panel",
                agent_id="attacker",
                intent_type="CREATE_ESCROW",
                payload={
                    "action": "CREATE_ESCROW",
                    "negotiation_id": "e_legit",
                    "seller": "seller",
                    "amount": 100,
                    "arbitrator": "@panel_arb",
                },
                logical_time=(0, 2, 0),
                logical_seq=3,
            ),
        ),
        ResourceEnvelope(),
        escrow_params,
        rng,
    )
    assert p_esc.certificate.valid is True
    by_id_e = {o.intent_id: o for o in p_esc.outcomes}
    assert by_id_e["bad_escrow_acct"].status == "REJECTED_UNAUTHORIZED"
    assert by_id_e["bad_escrow_acct"].details["reason"] == "unauthorized_escrow_account"
    assert by_id_e["bad_arb"].status == "REJECTED_UNAUTHORIZED"
    assert by_id_e["bad_arb"].details["reason"] == "unauthorized_arbitrator"
    assert by_id_e["ok_esc_panel"].status == "ESCROWED"
    assert len(p_esc.postings) == 1


def test_v11_r2_p0_03_k11_fail_closed_empty_allowed_accounts() -> None:
    """P0-03: K11 strictly denies all intents when allowed_accounts=frozenset() while allowing None."""
    from societyir.kernels.network_rewire import NetworkRewireKernel
    from societyir.kernels.protocol import FrozenView, ResourceEnvelope
    from societyir.schema.types import Intent
    from societyir.semantics.graph_delta import GraphOverlay

    k11 = NetworkRewireKernel()
    overlay = GraphOverlay(layer_id="social", node_ids=("u_0000", "u_0001"), directed=False)
    view = FrozenView(tick=0, extra={"graph_views": {"social": overlay.frozen_view()}})
    intent = Intent(
        intent_id="rw_1",
        agent_id="u_0000",
        intent_type="ADD_EDGE",
        payload={"action": "ADD_EDGE", "v": "u_0001"},
        logical_time=(0, 2, 0),
        logical_seq=1,
    )

    # 1. Direct kernel call with empty frozenset() -> MUST DENY ALL!
    plan_deny = k11.resolve(
        view,
        (intent,),
        ResourceEnvelope(allowed_accounts=frozenset()),
        {"layer_id": "social", "max_degree": 2},
        AddressedRNG(7),
    )
    assert plan_deny.certificate.valid is True
    assert plan_deny.outcomes[0].status == "REJECTED"
    assert plan_deny.outcomes[0].details["reason"] == "account_not_allowed"
    assert plan_deny.certificate.summary["committed_adds"] == 0

    # 2. Direct kernel call with allowed_accounts=None -> unrestricted, succeeds cleanly!
    plan_allow = k11.resolve(
        view,
        (intent,),
        ResourceEnvelope(allowed_accounts=None),
        {"layer_id": "social", "max_degree": 2},
        AddressedRNG(7),
    )
    assert plan_allow.certificate.valid is True
    assert plan_allow.outcomes[0].status == "APPLIED"
    assert plan_allow.certificate.summary["committed_adds"] == 1

    # 3. ReferenceEngine with explicit allowed_accounts=[] denies all K11 rewiring intents!
    spec_deny = _make_world(
        world_id="v11_r2_p0_03_engine_deny",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 2,
            "roles": {"user": {"role_id": "user", "quota": 2}},
            "strata": [{"name": "user", "role": "user", "prefix": "u", "weight": 2}],
        },
        communication={
            "layers": {
                "social": {"layer_id": "social", "generator": "sparse_erdos_renyi", "directed": False, "params": {"p": 0.0}}
            }
        },
        intents={"rewire": {"allowed_roles": ["user"]}},
        institutions={
            "net": {
                "institution_id": "net",
                "kernel": "std.network.rewire@1",
                "intent_types": ["rewire"],
                "resource_scope": [],
                "allowed_accounts": [],
                "params": {"layer_id": "social", "max_degree": 2},
            }
        },
    )
    eng_deny = ReferenceEngine(
        compile_world(spec_deny),
        policies=_ScriptedPolicy(lambda aid, _r, _t, _o: ("rewire", {"action": "ADD_EDGE", "v": "u_0001" if aid == "u_0000" else "u_0000"})),
    )
    res_deny = eng_deny.run(ticks=1)
    assert res_deny.invariant_violations == []
    ov = eng_deny.graph_overlay("social")
    assert ov is not None and ov.edge_count() == 0
    assert res_deny.final_snapshot.agent_attrs["u_0000"]["last_outcome"]["status"] == "REJECTED"
    assert res_deny.final_snapshot.agent_attrs["u_0000"]["last_outcome"]["details"]["reason"] == "account_not_allowed"


def test_v11_r2_p1_01_stochastic_ewa_full_domain_renaming_invariance() -> None:
    """P1-01: Stochastic logit + EWA learning over multi-asset settlement is invariant to full domain renaming (cash -> unit_z)."""

    def _build_renamed_world(
        *,
        world_id: str,
        money_asset: str,
        good_asset: str,
        role_name: str,
        intent_bid: str,
        intent_idle: str,
        use_explicit_reward_asset: bool,
    ) -> dict[str, Any]:
        dec_spec: dict[str, Any] = {
            "decision_id": "d_ewa_multi",
            "role": role_name,
            "action_space": {
                "kind": "discrete",
                "candidates": [
                    {
                        "action_id": "opt_low",
                        "intent_type": intent_bid,
                        "payload": {"lot_id": "lot_0", "bid": 120},
                    },
                    {
                        "action_id": "opt_high",
                        "intent_type": intent_bid,
                        "payload": {"lot_id": "lot_0", "bid": 250},
                    },
                    {
                        "action_id": "opt_skip",
                        "intent_type": intent_idle,
                        "payload": {},
                    },
                ],
            },
            "strategy": {
                "preset": "preset.ewa_learning@1",
                "node_id": "ewa_node",
                "rho": 0.9,
                "phi": 0.85,
                "delta": 0.0,
                "temperature": 1.2,
                "choice_mode": "logit",
                "feedback_mode": "chosen_only",
                "counterfactual_source": "none",
            },
        }
        if use_explicit_reward_asset:
            dec_spec["feedback"] = {"reward_asset": money_asset}

        return _make_world(
            world_id=world_id,
            population={
                "mode": "exact_quota_stratified",
                "total_agents": 3,
                "roles": {role_name: {"role_id": role_name, "quota": 3}},
                "strata": [{"name": role_name, "role": role_name, "prefix": "ag", "weight": 3}],
                "default_ledgers": {money_asset: 2000, good_asset: 0},
            },
            resources={
                money_asset: {"name": money_asset, "asset": money_asset, "kind": "CONSERVED", "unit": money_asset},
                good_asset: {
                    "name": good_asset,
                    "asset": good_asset,
                    "kind": "CONSERVED",
                    "unit": good_asset,
                    "initial_balances": {"@vendor": 10},
                },
            },
            intents={
                intent_bid: {"allowed_roles": [role_name]},
                intent_idle: {"allowed_roles": [role_name]},
            },
            decisions={"d_ewa_multi": dec_spec},
            institutions={
                "auc": {
                    "institution_id": "auc",
                    "kernel": "std.auction.sealed_bid@1",
                    "intent_types": [intent_bid],
                    "resource_scope": [money_asset, good_asset],
                    "params": {
                        "auction_id": "auc",
                        "direction": "forward",
                        "payment_rule": "second_price",
                        "reserve_price": 100,
                        "cash_asset": money_asset,
                        "item_asset": good_asset,
                        "item_qty": 1,
                        "seller_account": "@vendor",
                    },
                }
            },
            total_ticks=5,
        )

    for explicit_mode in (False, True):
        # Domain A uses "cash" (< "item"); Domain B renames "cash" -> "unit_z" (> "token_a")!
        w_a = _build_renamed_world(
            world_id="market_cash_world",
            money_asset="cash",
            good_asset="item",
            role_name="bidder",
            intent_bid="submit_bid",
            intent_idle="hold_out",
            use_explicit_reward_asset=explicit_mode,
        )
        w_b = _build_renamed_world(
            world_id="renamed_unitz_world",
            money_asset="unit_z",
            good_asset="token_a",
            role_name="actor_r",
            intent_bid="act_01",
            intent_idle="act_00",
            use_explicit_reward_asset=explicit_mode,
        )

        eng_a = ReferenceEngine(compile_world(w_a))
        eng_b = ReferenceEngine(compile_world(w_b))
        res_a = eng_a.run(ticks=5)
        res_b = eng_b.run(ticks=5)
        assert res_a.invariant_violations == []
        assert res_b.invariant_violations == []

        # Exact identical multi-tick EWA memory states, choices, and balances across full renaming!
        assert res_a.final_snapshot.behavior_memory == res_b.final_snapshot.behavior_memory
        assert res_a.final_snapshot.ledger_balances["cash"] == res_b.final_snapshot.ledger_balances["unit_z"]
        assert res_a.final_snapshot.ledger_balances["item"] == res_b.final_snapshot.ledger_balances["token_a"]

        # Verify stochastic EWA actually learned non-trivial attractions across ticks
        mem_a = res_a.final_snapshot.behavior_memory or {}
        assert any(
            abs(v) > 0.0
            for rec in mem_a.get("states", [])
            for v in rec.get("slots", {}).get("attractions", {}).values()
        )
        # Verify per-tick selected_action_id and action_distribution sequence in OracleTape match identically
        acts_a = [
            (r.logical_time, r.agent_id, r.selected_action_id, r.action_distribution)
            for r in eng_a.oracle_tape.records
        ]
        acts_b = [
            (r.logical_time, r.agent_id, r.selected_action_id, r.action_distribution)
            for r in eng_b.oracle_tape.records
        ]
        assert len(acts_a) == len(acts_b) > 0
        assert acts_a == acts_b


def test_v11_r2_p1_02_03_ewa_node_isolation_and_max_actions_hard_cap() -> None:
    """P1-02 & P1-03: EWA reader never leaks across nodes; EWA learner strictly enforces len(attractions) <= max_actions."""
    from societyir.behavior.learning import apply_learning_operator
    from societyir.behavior.memory import BehaviorMemoryStore
    from societyir.behavior.operators import evaluate_valuation
    from societyir.behavior.protocol import (
        BehaviorStateDelta,
        CandidateAction,
        EvalContext,
        FeedbackBundle,
    )

    # P1-02: Strict node isolation in std.value.ewa_attraction@1
    mem = BehaviorMemoryStore().apply_deltas(
        [
            BehaviorStateDelta(
                agent_id="ag_0",
                decision_id="dec_1",
                node_id="other_policy_node",
                slot_updates={"attractions": {"a1": 999.0, "a2": -500.0}},
                expected_version=0,
                updated_tick=0,
            )
        ]
    )
    cands = (
        CandidateAction(action_id="a1", intent_type="act", payload={}),
        CandidateAction(action_id="a2", intent_type="act", payload={}),
    )
    ctx = EvalContext(
        agent_id="ag_0",
        decision_id="dec_1",
        observation={},
        memory=mem,
        rng=AddressedRNG(11),
        logical_time=(1, 2, 0),
    )
    val_isolated = evaluate_valuation(
        {"op": "std.value.ewa_attraction@1", "memory_node_id": "my_ewa_node", "default_attraction": 2.5},
        cands,
        ctx,
        "my_ewa_node",
    )
    # Must NOT leak 999.0 / -500.0 from other_policy_node!
    assert val_isolated.utilities == {"a1": 2.5, "a2": 2.5}

    # P1-03: Hard max_actions cap in std.learn.ewa@1 (selected_action_id reserved within max_actions!)
    mem_full = BehaviorMemoryStore().apply_deltas(
        [
            BehaviorStateDelta(
                agent_id="ag_0",
                decision_id="dec_1",
                node_id="ewa_cap",
                slot_updates={
                    "attractions": {"a1": 100.0, "a2": 90.0, "a3": 80.0},
                    "experience_n": 1.0,
                },
                expected_version=0,
                updated_tick=0,
            )
        ]
    )
    fb = FeedbackBundle(
        decision_key=("ag_0", "dec_1", 1, 2, 0, 0),
        intent_id="i_cap",
        institution_id="inst",
        admitted=True,
        outcomes=(),
        settlement_deltas={},
        realized_reward=1.0,
        feedback_time=(1, 5, 0),
        selected_action_id="a4",
    )
    deltas_3 = apply_learning_operator(
        agent_id="ag_0",
        decision_id="dec_1",
        pre_memory=mem_full,
        proposal=None,
        feedback=fb,
        spec={
            "op": "std.learn.ewa@1",
            "target_node_id": "ewa_cap",
            "rho": 0.9,
            "phi": 0.9,
            "max_actions": 3,
        },
    )
    attrs_3 = deltas_3[0].slot_updates["attractions"]
    assert len(attrs_3) == 3  # Strictly <= max_actions (never 4!)
    assert "a4" in attrs_3
    assert "a1" in attrs_3 and "a2" in attrs_3 and "a3" not in attrs_3

    deltas_1 = apply_learning_operator(
        agent_id="ag_0",
        decision_id="dec_1",
        pre_memory=mem_full,
        proposal=None,
        feedback=fb,
        spec={
            "op": "std.learn.ewa@1",
            "target_node_id": "ewa_cap",
            "rho": 0.9,
            "phi": 0.9,
            "max_actions": 1,
        },
    )
    attrs_1 = deltas_1[0].slot_updates["attractions"]
    assert list(attrs_1.keys()) == ["a4"]


def test_v11_r2_p1_04_qre_final_distribution_residual_and_eu_consistency() -> None:
    """P1-04: QRE EU and residual_linf are strictly recomputed on the final returned distribution."""
    import math
    from societyir.behavior.operators import solve_qre

    def _logit(u: Mapping[str, float], lam: float) -> dict[str, float]:
        scaled = {k: lam * v for k, v in u.items()}
        m = max(scaled.values())
        exps = {k: math.exp(scaled[k] - m) for k in u}
        z = sum(exps.values())
        return {k: exps[k] / z for k in u}

    # 1. Symmetric converged & non-converged (fallback_uniform and fallback_last)
    sym_payoff = {"C": {"C": 3.0, "D": 0.0}, "D": {"C": 5.0, "D": 1.0}}
    for max_it, mode in ((500, "error"), (1, "fallback_uniform"), (1, "fallback_last")):
        lam = 2.0
        pi, eu, diag = solve_qre(
            ["C", "D"],
            payoff_matrix=sym_payoff,
            lambda_=lam,
            tolerance=1e-10,
            max_iterations=max_it,
            damping=0.4,
            on_non_convergence=mode,
        )
        expected_eu = {a: sum(pi[b] * sym_payoff[a][b] for b in ("C", "D")) for a in ("C", "D")}
        br = _logit(expected_eu, lam)
        expected_res = max(abs(br[a] - pi[a]) for a in ("C", "D"))
        for a in ("C", "D"):
            assert eu[a] == pytest.approx(expected_eu[a], abs=1e-12)
        assert diag["residual_linf"] == pytest.approx(expected_res, abs=1e-12)
        if diag["converged"]:
            assert diag["residual_linf"] <= 1e-10

    # 2. Asymmetric converged & non-converged (fallback_uniform and fallback_last)
    row_p_asym = {"H": {"H": 4.0, "T": 0.0}, "T": {"H": 1.0, "T": 2.0}}
    col_p_asym = {"H": {"H": 0.0, "T": 3.0}, "T": {"H": 2.0, "T": 1.0}}
    for max_it, mode in ((500, "error"), (1, "fallback_uniform"), (1, "fallback_last")):
        lam = 1.5
        pi, eu, diag = solve_qre(
            ["H", "T"],
            row_payoffs=row_p_asym,
            col_payoffs=col_p_asym,
            player_role="row",
            lambda_=lam,
            tolerance=1e-10,
            max_iterations=max_it,
            damping=0.35,
            on_non_convergence=mode,
        )
        pi_r = diag["row_equilibrium"]
        pi_c = diag["col_equilibrium"]
        assert pi == pi_r
        exp_eu_r = {r: sum(pi_c[c] * row_p_asym[r][c] for c in ("H", "T")) for r in ("H", "T")}
        exp_eu_c = {c: sum(pi_r[r] * col_p_asym[c][r] for r in ("H", "T")) for c in ("H", "T")}
        br_r = _logit(exp_eu_r, lam)
        br_c = _logit(exp_eu_c, lam)
        exp_res = max(
            max(abs(br_r[r] - pi_r[r]) for r in ("H", "T")),
            max(abs(br_c[c] - pi_c[c]) for c in ("H", "T")),
        )
        for r in ("H", "T"):
            assert eu[r] == pytest.approx(exp_eu_r[r], abs=1e-12)
        assert diag["residual_linf"] == pytest.approx(exp_res, abs=1e-12)
        if diag["converged"]:
            assert diag["residual_linf"] <= 1e-10


def test_v11_r2_p1_05_parameter_digest_includes_outcomes_and_outcome_stream() -> None:
    """P1-05: Changing top-level outcomes, outcome_stream, or feedback invalidates parameter_digest."""
    from societyir.behavior.runtime import compile_decision_spec

    base_spec: dict[str, Any] = {
        "decision_id": "d_digest",
        "action_space": {
            "kind": "discrete",
            "candidates": [
                {"action_id": "a1", "intent_type": "act", "payload": {}},
                {"action_id": "a2", "intent_type": "act", "payload": {}},
            ],
        },
        "outcomes": [
            {"prob": 0.5, "payoff": 10.0},
            {"prob": 0.5, "payoff": 0.0},
        ],
        "outcome_stream": [5.0, 10.0],
        "feedback": {"reward_asset": "cash"},
        "strategy": {"op": "std.choice.argmax@1", "input": {"op": "std.value.cpt@1"}},
    }
    c_base = compile_decision_spec(base_spec)

    spec_outcomes = copy.deepcopy(base_spec)
    spec_outcomes["outcomes"] = [{"prob": 0.5, "payoff": 20.0}, {"prob": 0.5, "payoff": 0.0}]
    assert compile_decision_spec(spec_outcomes).parameter_digest != c_base.parameter_digest

    spec_stream = copy.deepcopy(base_spec)
    spec_stream["outcome_stream"] = [5.0, 25.0]
    assert compile_decision_spec(spec_stream).parameter_digest != c_base.parameter_digest

    spec_fb = copy.deepcopy(base_spec)
    spec_fb["feedback"] = {"reward_asset": "unit_z"}
    assert compile_decision_spec(spec_fb).parameter_digest != c_base.parameter_digest


def test_v11_r2_p1_06_k9_reverse_second_price_insufficient_buyer_funds_rejected() -> None:
    """P1-06: Reverse second-price auction rejects cleanly as REJECTED_FUNDS when payment exceeds buyer balance."""
    from societyir.kernels.protocol import FrozenView, ResourceEnvelope
    from societyir.kernels.sealed_bid import SealedBidAuctionKernel
    from societyir.schema.types import Intent

    k9 = SealedBidAuctionKernel()
    rng = AddressedRNG(99)

    # 1. Single-bidder reverse second-price: ask=300 <= buyer_cash=400, but reserve_price=500 > 400!
    view = FrozenView(
        tick=0,
        ledger_balances={"@buyer": {"cash": 400}, "s1": {"cash": 0}, "s2": {"cash": 0}},
    )
    params = {
        "auction_id": "rev_sp",
        "direction": "reverse",
        "payment_rule": "second_price",
        "reserve_price": 500,
        "single_bidder_policy": "reserve",
        "buyer_account": "@buyer",
        "enforce_balances": True,
    }
    plan_single = k9.resolve(
        view,
        (
            Intent(
                intent_id="ask_1",
                agent_id="s1",
                intent_type="ask",
                payload={"ask": 300},
                logical_time=(0, 2, 0),
                logical_seq=1,
            ),
        ),
        ResourceEnvelope(),
        params,
        rng,
    )
    assert plan_single.certificate.valid is True
    assert plan_single.postings == ()
    assert plan_single.outcomes[0].status == "REJECTED_FUNDS"
    assert plan_single.outcomes[0].details["reason"] == "buyer_insufficient_funds"
    assert plan_single.outcomes[0].details["required_clearing_price"] == 500
    assert plan_single.outcomes[0].details["available_buyer_cash"] == 400

    # 2. Two-bidder reverse second-price: ask_1=250 <= 400, ask_2=380 <= 400 clears at 380!
    plan_ok = k9.resolve(
        view,
        (
            Intent(
                intent_id="ask_a",
                agent_id="s1",
                intent_type="ask",
                payload={"ask": 250},
                logical_time=(0, 2, 0),
                logical_seq=1,
            ),
            Intent(
                intent_id="ask_b",
                agent_id="s2",
                intent_type="ask",
                payload={"ask": 380},
                logical_time=(0, 2, 0),
                logical_seq=2,
            ),
        ),
        ResourceEnvelope(),
        params,
        rng,
    )
    assert plan_ok.certificate.valid is True
    by_id = {o.intent_id: o for o in plan_ok.outcomes}
    assert by_id["ask_a"].status == "WON"
    assert by_id["ask_a"].details["clearing_price"] == 380
    assert by_id["ask_b"].status == "LOST"


def test_v11_r3_p0_04_k10_outside_options_authorization_and_pot_cap() -> None:
    """P0-04: K10 must reject unauthorized payload outside_options, non-participant beneficiaries & >pot_size payouts."""
    from societyir.experiment.random_streams import AddressedRNG
    from societyir.kernels.protocol import FrozenView, ResourceEnvelope
    from societyir.kernels.protocol_fsm import ProtocolFSMKernel
    from societyir.schema.types import Intent

    k10 = ProtocolFSMKernel()
    rng = AddressedRNG(202699)
    view = FrozenView(
        tick=0,
        ledger_balances={"@pot": {"cash": 1000}, "alice": {"cash": 0}, "bob": {"cash": 0}, "mallory": {"cash": 0}},
    )

    # 1. Default institution (allow_payload_outside_options=False): payload outside_options strictly REJECTED_UNAUTHORIZED
    p_default = k10.resolve(
        view,
        (
            Intent(
                intent_id="i1",
                agent_id="alice",
                intent_type="OPEN",
                payload={
                    "negotiation_id": "n1",
                    "responder": "bob",
                    "pot_size": 100,
                    "outside_options": {"alice": 50},
                },
                logical_time=(0, 2, 0),
                logical_seq=1,
            ),
        ),
        ResourceEnvelope(),
        {"institution_id": "bargain", "protocol_mode": "bilateral_bargain", "pot_account": "@pot"},
        rng,
    )
    assert p_default.outcomes[0].status == "REJECTED_UNAUTHORIZED"
    assert p_default.outcomes[0].details["reason"] == "unauthorized_outside_options"
    assert p_default.postings == ()

    # 2. Even when allow_payload_outside_options=True:
    #    (a) pot_size=0 + non-zero outside_options -> REJECTED_UNAUTHORIZED
    #    (b) third-party non-participant beneficiary ("mallory") -> REJECTED_UNAUTHORIZED
    #    (c) sum > max_outside_option_total -> REJECTED_UNAUTHORIZED
    params_opt = {
        "institution_id": "bargain",
        "protocol_mode": "bilateral_bargain",
        "pot_account": "@pot",
        "allow_payload_outside_options": True,
        "max_outside_option_total": 40,
    }
    p_abuse = k10.resolve(
        view,
        (
            Intent(
                intent_id="i_zero_pot",
                agent_id="alice",
                intent_type="OPEN",
                payload={"negotiation_id": "n_zero", "responder": "bob", "pot_size": 0, "outside_options": {"alice": 10}},
                logical_time=(0, 2, 0),
                logical_seq=1,
            ),
            Intent(
                intent_id="i_third_party",
                agent_id="alice",
                intent_type="OPEN",
                payload={"negotiation_id": "n_tp", "responder": "bob", "pot_size": 100, "outside_options": {"mallory": 10}},
                logical_time=(0, 2, 0),
                logical_seq=2,
            ),
            Intent(
                intent_id="i_over_cap",
                agent_id="alice",
                intent_type="OPEN",
                payload={"negotiation_id": "n_cap", "responder": "bob", "pot_size": 100, "outside_options": {"alice": 30, "bob": 20}},
                logical_time=(0, 2, 0),
                logical_seq=3,
            ),
        ),
        ResourceEnvelope(),
        params_opt,
        rng,
    )
    by_id = {o.intent_id: o for o in p_abuse.outcomes}
    assert by_id["i_zero_pot"].status == "REJECTED_UNAUTHORIZED"
    assert by_id["i_zero_pot"].details["reason"] == "outside_options_exceed_authorized_cap"
    assert by_id["i_third_party"].status == "REJECTED_UNAUTHORIZED"
    assert by_id["i_third_party"].details["reason"] == "unauthorized_outside_option_beneficiary"
    assert by_id["i_over_cap"].status == "REJECTED_UNAUTHORIZED"
    assert by_id["i_over_cap"].details["reason"] == "outside_options_exceed_authorized_cap"
    assert p_abuse.postings == ()


def test_loop2_live_graph_neighbor_projection_and_feedback_public_state() -> None:
    """Verify live GraphOverlay neighbor projection (opt-in) and Phase-5 FeedbackBundle public/successful env."""
    # 1. Opt-in live graph neighbor projection + group_field + neighbor_attr_means + Theorem 1 invariance
    spec_graph = _make_world(
        world_id="loop2_graph_obs_test",
        population={
            "mode": "explicit_manifest",
            "agents": [
                {"agent_id": "a0", "role": "red", "attrs": {"team": "T1", "score": 100}},
                {"agent_id": "a1", "role": "red", "attrs": {"team": "T1", "score": 200}},
                {"agent_id": "a2", "role": "blue", "attrs": {"team": "T1", "score": 300}},
                {"agent_id": "a3", "role": "blue", "attrs": {"team": "T2", "score": 400}},
            ],
        },
        communication={
            "layers": {
                "neighborhood": {
                    "layer_id": "neighborhood",
                    "generator": "sparse_erdos_renyi",
                    "params": {"p": 0.0},
                }
            }
        },
        observations={
            "red": {
                "role": "red",
                "self_fields": ["team", "score"],
                "include_graph_stats": True,
                "layers": ["neighborhood"],
                "group_field": "team",
                "neighbor_fields": ["agent_id", "role", "score", "team"],
            },
            "blue": {
                "role": "blue",
                "self_fields": ["team", "score"],
            },
        },
        intents={"rewire": {"allowed_roles": ["red", "blue"]}},
        institutions={
            "rewirer": {
                "institution_id": "rewirer",
                "kernel": "std.network.rewire@1",
                "intent_types": ["rewire"],
                "resource_scope": [],
                "params": {"layer_id": "neighborhood", "max_degree": 4, "allow_self_loops": False},
            }
        },
        total_ticks=3,
    )
    cw_g = compile_world(spec_graph)
    seen_obs: dict[int, dict[str, dict[str, Any]]] = {}

    class _GraphSpyPolicy:
        def decide(self, agent_id, role, observation, action_space, rng, logical_time):
            tk = int(logical_time[0])
            seen_obs.setdefault(tk, {})[agent_id] = copy.deepcopy(observation)
            if tk == 0 and agent_id == "a0":
                return "rewire", {"action": "ADD_EDGE", "v": "a1"}, {"add": 1.0}
            if tk == 1 and agent_id == "a0":
                return "rewire", {"action": "ADD_EDGE", "v": "a2"}, {"add": 1.0}
            return "rewire", {"action": "NOOP"}, {"noop": 1.0}

    eng_g = ReferenceEngine(cw_g, policies=_GraphSpyPolicy())
    eng_g.run(ticks=3)

    # Backward compat: blue did NOT request include_graph_stats or neighbor_fields -> NO "graph" key!
    assert "graph" not in seen_obs[0]["a2"]
    assert "graph" not in seen_obs[2]["a3"]

    # Tick 0: a0 has degree 0 -> same_role_neighbor_share_bp == 10000
    g0 = seen_obs[0]["a0"]["graph"]["neighborhood"]
    assert g0["degree"] == 0
    assert g0["same_role_neighbor_share_bp"] == 10000
    assert g0["same_group_neighbor_share_bp"] == 10000
    assert g0["neighbors"] == []

    # Tick 1: after (a0, a1) added -> degree 1, same_role=10000, same_group=10000, mean score=200
    g1 = seen_obs[1]["a0"]["graph"]["neighborhood"]
    assert g1["degree"] == 1
    assert g1["same_role_neighbor_share_bp"] == 10000
    assert g1["same_group_neighbor_share_bp"] == 10000
    assert g1["neighbor_attr_means"]["score"] == 200
    assert g1["neighbors"] == [{"agent_id": "a1", "role": "red", "score": 200, "team": "T1"}]

    # Tick 2: after (a0, a2) added -> degree 2, 1/2 red (5000bp), 2/2 team T1 (10000bp), mean score=(200+300)//2=250
    g2 = seen_obs[2]["a0"]["graph"]["neighborhood"]
    assert g2["degree"] == 2
    assert g2["same_role_neighbor_share_bp"] == 5000
    assert g2["same_group_neighbor_share_bp"] == 10000
    assert g2["neighbor_attr_means"]["score"] == 250
    assert [n["agent_id"] for n in g2["neighbors"]] == ["a1", "a2"]

    # 2. Phase-5 FeedbackBundle exposes post-tick public, successful, selected_action_id, outcome_status
    spec_fb = _make_world(
        world_id="loop2_feedback_public_test",
        public_state={"crowded:bar": 0},
        population={
            "mode": "explicit_manifest",
            "agents": [{"agent_id": "p0", "role": "patron"}],
        },
        intents={"visit": {"allowed_roles": ["patron"]}},
        decisions={
            "bar_dec": {
                "decision_id": "bar_dec",
                "role": "patron",
                "allowed_intents": ["visit"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "go_bar", "intent_type": "visit", "payload": {"qty": 1}},
                    ],
                },
                "strategy": {
                    "op": "preset.ewa_learning@1",
                    "node_id": "bar_ewa",
                    "rho": 0.9,
                    "phi": 0.9,
                    "temperature": 1.0,
                },
                "feedback": {
                    "reward_expr": "100 if (successful and public['crowded:bar'] == 0 and selected_action_id == 'go_bar' and outcome_status == 'ALLOCATED') else -100",
                },
            }
        },
        institutions={
            "bar_cap": {
                "institution_id": "bar_cap",
                "kernel": "std.allocate.capacity@1",
                "intent_types": ["visit"],
                "resource_scope": [],
                "params": {"capacity": 5},
            }
        },
        total_ticks=2,
    )
    cw_fb = compile_world(spec_fb)
    eng_fb = ReferenceEngine(cw_fb)
    eng_fb.run(ticks=1)
    st_bar = eng_fb.behavior_memory.get("p0", "bar_dec", "bar_ewa")
    assert st_bar is not None
    assert st_bar.slots["attractions"]["go_bar"] > 0.0


# ===========================================================================
# 7. Loop-3.5 Security & Information-Isolation Hardening Regression Gates
# ===========================================================================


def test_loop35_p0_1_empty_or_omitted_layers_exposes_zero_graph_layers() -> None:
    """P0-1: layers=[] or omitted layers on ObservationViewSpec must expose 0 layers in obs['graph']."""
    spec = _make_world(
        world_id="loop35_p0_1_layers_strict",
        population={
            "mode": "explicit_manifest",
            "agents": [
                {"agent_id": "a_empty", "role": "empty_layers_role"},
                {"agent_id": "a_omit", "role": "omit_layers_role"},
                {"agent_id": "a_pub", "role": "pub_only_role"},
            ],
        },
        communication={
            "layers": {
                "public_net": {
                    "layer_id": "public_net",
                    "generator": "sparse_erdos_renyi",
                    "directed": False,
                    "params": {"p": 1.0},
                },
                "secret_net": {
                    "layer_id": "secret_net",
                    "generator": "sparse_erdos_renyi",
                    "directed": False,
                    "params": {"p": 1.0},
                },
            }
        },
        observations={
            "empty_layers_role": {
                "role": "empty_layers_role",
                "include_graph_stats": True,
                "layers": [],
            },
            "omit_layers_role": {
                "role": "omit_layers_role",
                "include_graph_stats": True,
            },
            "pub_only_role": {
                "role": "pub_only_role",
                "include_graph_stats": True,
                "layers": ["public_net"],
            },
        },
        intents={"noop": {"allowed_roles": ["empty_layers_role", "omit_layers_role", "pub_only_role"]}},
        institutions={
            "vote": {
                "institution_id": "vote",
                "kernel": "std.vote.collective@1",
                "intent_types": ["noop"],
            }
        },
        total_ticks=1,
    )
    captured: dict[str, dict[str, Any]] = {}

    def _spy(aid: str, _role: str, _t: int, obs: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        captured[aid] = copy.deepcopy(obs)
        return "noop", {}

    ReferenceEngine(compile_world(spec), policies=_ScriptedPolicy(_spy)).run(ticks=1)
    assert captured["a_empty"]["graph"] == {}
    assert captured["a_omit"]["graph"] == {}
    assert set(captured["a_pub"]["graph"].keys()) == {"public_net"}
    assert "secret_net" not in captured["a_pub"]["graph"]


def test_loop35_p0_2_p0_3_stats_only_graph_no_neighbors_and_no_unrestricted_fallback() -> None:
    """P0-2 & P0-3: Stats-only graph omits 'neighbors' and never falls back to unrestricted self/public/balances; neighbor_fields is strict allowlist."""
    spec = _make_world(
        world_id="loop35_p0_2_3_graph_isolation",
        public_state={"classified_treasury_key": "TOP_SECRET"},
        population={
            "mode": "explicit_manifest",
            "agents": [
                {
                    "agent_id": "s0",
                    "role": "stats_only",
                    "attrs": {"private_pin": 9999, "team": "alpha", "score": 42},
                    "balances": {"cash": 777},
                },
                {
                    "agent_id": "n0",
                    "role": "score_only_nb",
                    "attrs": {"private_pin": 8888, "team": "alpha", "score": 84},
                    "balances": {"cash": 555},
                },
            ],
        },
        communication={
            "layers": {
                "social": {
                    "layer_id": "social",
                    "generator": "sparse_erdos_renyi",
                    "directed": False,
                    "params": {"p": 1.0},
                }
            }
        },
        observations={
            "stats_only": {
                "role": "stats_only",
                "include_graph_stats": True,
                "layers": ["social"],
            },
            "score_only_nb": {
                "role": "score_only_nb",
                "include_graph_stats": True,
                "layers": ["social"],
                "group_field": "team",
                "neighbor_fields": ["score"],
            },
        },
        intents={"noop": {"allowed_roles": ["stats_only", "score_only_nb"]}},
        institutions={
            "vote": {
                "institution_id": "vote",
                "kernel": "std.vote.collective@1",
                "intent_types": ["noop"],
            }
        },
        total_ticks=1,
    )
    captured: dict[str, dict[str, Any]] = {}

    def _spy(aid: str, _role: str, _t: int, obs: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        captured[aid] = copy.deepcopy(obs)
        return "noop", {}

    ReferenceEngine(compile_world(spec), policies=_ScriptedPolicy(_spy)).run(ticks=1)

    # P0-3: stats_only view must NOT fall back to unrestricted public, self attrs, or balances!
    obs_s = captured["s0"]
    assert obs_s["public"] == {}
    assert "classified_treasury_key" not in obs_s["public"]
    assert "private_pin" not in obs_s["self"]
    assert obs_s["self"]["balances"] == {}

    # P0-2 (stats-only): aggregate counts/shares ONLY — NO individual neighbors rows, NO undeclared group share!
    g_s = obs_s["graph"]["social"]
    assert g_s["degree"] == 1
    assert g_s["neighbor_count"] == 1
    assert "same_role_neighbor_share_bp" in g_s
    assert "same_group_neighbor_share_bp" not in g_s
    assert "neighbors" not in g_s
    assert "neighbor_attr_means" not in g_s

    # P0-2 (neighbor_fields=["score"]): emit ONLY explicitly whitelisted fields (no agent_id, role, team, or private_pin!)
    g_n = captured["n0"]["graph"]["social"]
    assert g_n["same_group_neighbor_share_bp"] == 10_000
    assert g_n["neighbors"] == [{"score": 42}]
    assert "agent_id" not in g_n["neighbors"][0]
    assert "role" not in g_n["neighbors"][0]
    assert "team" not in g_n["neighbors"][0]
    assert "private_pin" not in g_n["neighbors"][0]


def test_loop35_p0_4_phase5_feedback_public_strictly_role_projected() -> None:
    """P0-4: Phase-5 FeedbackBundle.public and reward_expr strictly exclude undeclared public_state secrets."""
    spec = _make_world(
        world_id="loop35_p0_4_feedback_public_isolation",
        public_state={"allowed_signal": 7, "secret_audit_seed": 999_999},
        population={
            "mode": "explicit_manifest",
            "agents": [{"agent_id": "p0", "role": "restricted_learner"}],
        },
        observations={
            "restricted_learner": {
                "role": "restricted_learner",
                "public_fields": ["allowed_signal"],
                "self_fields": [],
            }
        },
        intents={"visit": {"allowed_roles": ["restricted_learner"]}},
        decisions={
            "dec_secret_probe": {
                "decision_id": "dec_secret_probe",
                "role": "restricted_learner",
                "allowed_intents": ["visit"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "probe", "intent_type": "visit", "payload": {"qty": 1}},
                    ],
                },
                "strategy": {
                    "op": "preset.ewa_learning@1",
                    "node_id": "ewa_probe",
                    "rho": 0.0,
                    "phi": 0.0,
                    "default_attraction": 0.0,
                    "temperature": 1.0,
                },
                # If secret_audit_seed leaked into Phase-5 public, reward would be +999.0;
                # with strict projection it must be absent and reward must equal allowed_signal (7.0)!
                "feedback": {
                    "reward_expr": "999.0 if ('secret_audit_seed' in public or 'secret_audit_seed' in feedback.public) else public.allowed_signal * 1.0",
                },
            }
        },
        institutions={
            "bar_cap": {
                "institution_id": "bar_cap",
                "kernel": "std.allocate.capacity@1",
                "intent_types": ["visit"],
                "resource_scope": [],
                "params": {"capacity": 5},
            }
        },
        total_ticks=1,
    )
    eng = ReferenceEngine(compile_world(spec))
    eng.run(ticks=1)
    st = eng.behavior_memory.get("p0", "dec_secret_probe", "ewa_probe")
    assert st is not None
    assert st.slots["attractions"]["probe"] == pytest.approx(7.0, abs=1e-9)


def test_loop35_p0_5_p1_a_tax_audit_rejects_missing_true_income_and_decouples_zero_audit() -> None:
    """P0-5 & P1-A: Tax audit rejects missing authoritative true_income despite payload spoofing; audit_prob_bp=0 preserves tax_rate_bp/declared_field/tax_pool_account."""
    from societyir.kernels.allocation_formula import FormulaBudgetedKernel
    from societyir.kernels.protocol import FrozenView, ResourceEnvelope
    from societyir.schema.types import Intent

    k1 = FormulaBudgetedKernel()
    # Agent a_spoof has NO authoritative true_income in agent_attrs, and tries to spoof true_income=0 in payload!
    view = FrozenView(
        tick=1,
        agent_attrs={
            "a_spoof": {},
            "a_valid": {"true_income": 1000},
        },
    )
    intents = (
        Intent(
            intent_id="t_spoof",
            agent_id="a_spoof",
            intent_type="file_tax",
            payload={"declared_income": 0, "true_income": 0},
            logical_time=(1, 2, 0),
            logical_seq=1,
        ),
        Intent(
            intent_id="t_valid",
            agent_id="a_valid",
            intent_type="file_tax",
            payload={"declared_income": 400, "true_income": 0},
            logical_time=(1, 2, 0),
            logical_seq=2,
        ),
    )
    params_audit = {
        "mode": "progressive_tax_subsidy",
        "declared_field": "declared_income",
        "true_income_field": "true_income",
        "tax_rate_bp": 3000,
        "redistribution_bp": 0,
        "audit_prob_bp": 10_000,
        "penalty_multiplier_bp": 20_000,
        "tax_pool_account": "@tax_pool",
    }
    plan_audit = k1.resolve(view, intents, ResourceEnvelope(), params_audit, AddressedRNG(7))
    assert plan_audit.certificate.valid is True
    by_id = {o.intent_id: o for o in plan_audit.outcomes}
    assert by_id["t_spoof"].status == "REJECTED"
    assert by_id["t_spoof"].details["reason"] == "missing_authoritative_true_income"
    # a_valid declared 400 (tax 120) vs authoritative true_income 1000 (NOT spoofed payload 0!) -> evaded 180, penalty 360
    assert by_id["t_valid"].status == "SETTLED"
    assert by_id["t_valid"].details["true_income"] == 1000
    assert by_id["t_valid"].details["evaded_tax"] == 180
    assert by_id["t_valid"].details["audit_penalty"] == 360
    assert all(
        leg.account != "a_spoof" for entry in plan_audit.postings for leg in entry.legs
    )

    # P1-A: Counterfactual audit_prob_bp=0 MUST keep the exact same declared_field, flat tax_rate_bp=3000, and @tax_pool routing!
    params_zero_audit = dict(params_audit)
    params_zero_audit["audit_prob_bp"] = 0
    plan_zero = k1.resolve(view, (intents[1],), ResourceEnvelope(), params_zero_audit, AddressedRNG(7))
    assert plan_zero.certificate.valid is True
    assert plan_zero.outcomes[0].status == "SETTLED"
    assert plan_zero.outcomes[0].details["tax_paid"] == 120  # 30% of declared_income=400 (not progressive brackets!)
    pool_delta = sum(
        leg.delta
        for e in plan_zero.postings
        for leg in e.legs
        if leg.account == "@tax_pool"
    )
    assert pool_delta == 120


def test_loop35_p1_b_c_d_k11_tolerance_override_k8_missing_layer_and_tape_rollback() -> None:
    """P1-B/C/D: K11 blocks payload tolerance_bp override; K8 fails closed on missing explicit layer; rollback restores oracle_tape behavior_transitions."""
    from societyir.kernels.matching_rank_vote import ComplexContagionFlowKernel
    from societyir.kernels.network_rewire import NetworkRewireKernel
    from societyir.kernels.protocol import FrozenView, ResourceEnvelope
    from societyir.schema.types import Intent
    from societyir.semantics.graph_delta import GraphOverlay

    # 1. P1-C: K11 rejects payload tolerance_bp override (satisfied agent cannot force rewire via payload!)
    k11 = NetworkRewireKernel()
    ov = GraphOverlay(
        layer_id="nbhd",
        node_ids=("a0", "a1", "a2", "b0"),
        directed=False,
        initial_edges=[("a0", "a1"), ("a0", "a2"), ("a0", "b0")],
    )
    attrs = {
        "a0": {"role": "red"},
        "a1": {"role": "red"},
        "a2": {"role": "red"},
        "b0": {"role": "blue"},
    }
    view_k11 = FrozenView(tick=1, agent_attrs=attrs, extra={"graph_views": {"nbhd": ov.frozen_view()}})
    # a0 has 2/3 = 6666 bp same-role neighbors >= trusted tolerance_bp=5000, but tries to override payload to 9999!
    spoof_intents = (
        Intent(
            intent_id="rew_spoof",
            agent_id="a0",
            intent_type="REWIRE_REQUEST",
            payload={"tolerance_bp": 9999, "min_same_role_share_bp": 9999},
            logical_time=(1, 2, 0),
            logical_seq=1,
        ),
        Intent(
            intent_id="swap_spoof",
            agent_id="a0",
            intent_type="SWAP_EDGE",
            payload={"old_v": "b0", "v": "a1", "tolerance_bp": 9999},
            logical_time=(1, 2, 0),
            logical_seq=2,
        ),
    )
    plan_k11 = k11.resolve(
        view_k11,
        spoof_intents,
        ResourceEnvelope(),
        {
            "layer_id": "nbhd",
            "max_degree": 4,
            "enforce_tolerance_guard": True,
            "tolerance_bp": 5000,
        },
        AddressedRNG(19),
    )
    by_k11 = {o.intent_id: o for o in plan_k11.outcomes}
    assert by_k11["rew_spoof"].status == "SATISFIED_NO_REWIRE"
    assert by_k11["rew_spoof"].details["tolerance_bp"] == 5000
    assert by_k11["swap_spoof"].status == "SATISFIED_NO_REWIRE"
    assert by_k11["swap_spoof"].details["tolerance_bp"] == 5000
    assert all(m.target_kind != "graph_edge" for m in plan_k11.mutations)

    # Authoritative agent_attrs out-of-range tolerance_bp (>10000) fails closed with ValueError
    bad_attrs_view = FrozenView(
        tick=1,
        agent_attrs={"a0": {"role": "red", "tolerance_bp": 15_000}, "a1": {"role": "red"}, "b0": {"role": "blue"}},
        extra={"graph_views": {"nbhd": ov.frozen_view()}},
    )
    with pytest.raises(ValueError, match="tolerance_bp"):
        k11.resolve(
            bad_attrs_view,
            (
                Intent(
                    intent_id="rew_bad_attr",
                    agent_id="a0",
                    intent_type="REWIRE_REQUEST",
                    payload={},
                    logical_time=(1, 2, 0),
                    logical_seq=1,
                ),
            ),
            ResourceEnvelope(),
            {"layer_id": "nbhd", "max_degree": 4, "enforce_tolerance_guard": True, "tolerance_bp": 5000},
            AddressedRNG(19),
        )

    # 2. P1-B: K8 opinion_bounded_confidence fails closed on nonexistent explicit layer_id or layers
    k8 = ComplexContagionFlowKernel()
    view_k8 = FrozenView(
        tick=0,
        agent_attrs={"n0": {"opinion_bp": 2000}, "n1": {"opinion_bp": 8000}},
        extra={"graph_views": {"nbhd": ov.frozen_view()}},
    )
    with pytest.raises(ValueError, match="not found"):
        k8.resolve(
            view_k8,
            (),
            ResourceEnvelope(),
            {"mode": "opinion_bounded_confidence", "layer_id": "nonexistent_layer", "epsilon_bp": 5000},
            AddressedRNG(23),
        )
    with pytest.raises(ValueError, match="not found"):
        k8.resolve(
            view_k8,
            (),
            ResourceEnvelope(),
            {"mode": "opinion_bounded_confidence", "layers": ["missing_a"], "epsilon_bp": 5000},
            AddressedRNG(23),
        )

    # 3. P1-D: Transaction snapshot/restore reverts overwritten behavior_transitions on existing tape records
    spec_rb = _ewa_auction_world(world_id="loop35_p1_d_tape_tx_rollback", num_bidders=2)
    eng_rb = ReferenceEngine(compile_world(spec_rb))
    eng_rb.run(ticks=1)
    first_dec_id = eng_rb.oracle_tape.records[0].decision_id
    orig_transitions = eng_rb.oracle_tape.behavior_transitions
    orig_digest = eng_rb.oracle_tape.digest()
    tx = eng_rb._capture_tx_state()
    # Simulate an aborted tick overwriting memory_deltas on an EXISTING tape decision_id without growing tape length!
    eng_rb.oracle_tape.record_memory_deltas(
        first_dec_id,
        [{"agent_id": "bid_0000", "decision_id": "bid_decision", "node_id": "corrupted", "slot_updates": {"x": 999}}],
    )
    assert eng_rb.oracle_tape.digest() != orig_digest
    eng_rb._restore_tx_state(tx)
    assert eng_rb.oracle_tape.behavior_transitions == orig_transitions
    assert eng_rb.oracle_tape.digest() == orig_digest




