"""SocietyIR v1.1 20-Scenario Pure-JSON Coverage Suite.

Proves LIVE on ``compile_world`` + ``ReferenceEngine`` with ZERO custom Python
``policies=`` argument (strictly declarative JSON ``DecisionSpec`` using
``societyir/behavior/``) that 20 diverse real-world internet and classic social
science scenarios compile, execute cleanly, and satisfy 0 invariant violations:

  1.  Stock Call Auction + Circuit Breaker (B2 CPT + K3 + macro.circuit_breaker@1)
  2.  Concert Scalpers vs Fair Lottery Counterfactual (B10 Level-k + B1 EU + K2)
  3.  Medical Insurance Reform (B1 EU + B8 TPB + Seq(GroupBy(K2), K1))
  4.  Labor / Housing Bilateral Matching (B3 Satisficing + B1 EU + K5)
  5.  Ostrom Commons Governance (B5 Fairness/Reciprocity + K7 + K8 CPR)
  6.  Xiaohongshu Algorithmic Feed (B13 Consideration Set + B4 Conformity + K6)
  7.  Fandom Echo Chamber & Homophily Unfollowing (B12 Identity + B7 Dissonance + macro.network_rewiring@1 / K11)
  8.  Workplace Involution Arms Race (B10 Level-k + B4 Conformity + K2 + K8)
  9.  Endogenous Bank Run — Diamond-Dybvig (B4 Herd + B9 Hyperbolic + macro.endogenous_bank_run@1)
  10. Tax Evasion vs Audit Deterrence (B2 CPT + B8 TPB via policy_mixture + K1)
  11. Vaccination Hesitancy & Herd Immunity (B8 TPB + B11 Bayesian + K8)
  12. Gig-Economy Rider Dispatch & Solidarity (B5 Fehr-Schmidt + K5 + K1)
  13. Schelling Discrete Neighborhood Relocation (B3 Satisficing + B12 Identity + K2 + K11)
  14. El Farol Bar / Congestion Minority Game (B6 EWA Learning across 6 ticks + K2)
  15. Ultimatum Game (B5 Fairness + K10 Protocol FSM — fair accepted & greedy rejected)
  16. Rubinstein Alternating-Offer Wage Bargaining (B9 Hyperbolic + K10 Protocol FSM)
  17. Vickrey Second-Price & Government Reverse Procurement Auction (B10 Level-k + K9)
  18. E-Commerce Escrow Dispute Arbitration & Merchant Reputation EMA (B6 EWA + K10 + macro.reputation_ema_decay@1)
  19. Rumor Complex Contagion & Official Debunk (B11 Bayesian + B7 Bounded Confidence + K8)
  20. Dual-System Escalation (B3->B10 + habit_inertia) + End-to-End Domain Renaming
      Invariance + Chinese _section_*/$comment Invariance
"""

from __future__ import annotations

import copy
from typing import Any

from societyir import ReferenceEngine, compile_world


# ---------------------------------------------------------------------------
# Pure-JSON Spec Builder (ZERO custom Python policies!)
# ---------------------------------------------------------------------------


def _base_world(
    *,
    world_id: str,
    population: dict[str, Any],
    intents: dict[str, Any],
    decisions: dict[str, Any],
    institutions: dict[str, Any],
    resources: dict[str, Any] | None = None,
    types: dict[str, Any] | None = None,
    public_state: dict[str, Any] | None = None,
    communication: dict[str, Any] | None = None,
    observations: dict[str, Any] | None = None,
    events: list[dict[str, Any]] | None = None,
    settlement: dict[str, Any] | None = None,
    invariants: list[dict[str, Any]] | None = None,
    root_seed: int = 202620,
    total_ticks: int = 4,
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
            "CNY": {"name": "CNY", "kind": "fixed", "unit": "CNY", "scale": 2},
            "shares": {"name": "shares", "kind": "count", "unit": "shares", "scale": 0},
            "item": {"name": "item", "kind": "count", "unit": "item", "scale": 0},
            "slot": {"name": "slot", "kind": "count", "unit": "slot", "scale": 0},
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
        "intents": intents,
        "decisions": decisions,
        "institutions": institutions,
    }
    if communication is not None:
        spec["communication"] = communication
    if observations is not None:
        spec["observations"] = observations
    if events is not None:
        spec["events"] = events
    if settlement is not None:
        spec["settlement"] = settlement
    if invariants is not None:
        spec["invariants"] = invariants
    return spec


def _run_pure_json(spec: dict[str, Any], *, ticks: int) -> tuple[ReferenceEngine, Any]:
    """Compile and run strictly with ZERO custom Python policies (policies=None)."""
    compiled = compile_world(spec)
    engine = ReferenceEngine(compiled)
    result = engine.run(ticks=ticks)
    assert result.invariant_violations == [], (
        f"World '{compiled.world_id}' had invariant violations: {result.invariant_violations}"
    )
    return engine, result


# ===========================================================================
# Scenario 1: Stock Call Auction + Circuit Breaker (B2 CPT + K3 + CB Macro)
# ===========================================================================


def test_s01_stock_call_auction_circuit_breaker() -> None:
    """B2 CPT traders + K3 stock call auction + macro.circuit_breaker@1 halt/reopen."""
    spec = _base_world(
        world_id="s01_stock_call_auction_cb",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 4,
            "roles": {
                "bull_trader": {"role_id": "bull_trader", "quota": 2},
                "bear_trader": {"role_id": "bear_trader", "quota": 2},
            },
            "strata": [
                {"name": "bull", "role": "bull_trader", "prefix": "bull", "weight": 2},
                {"name": "bear", "role": "bear_trader", "prefix": "bear", "weight": 2},
            ],
            "default_ledgers": {"cash": 10_000, "shares": 20},
        },
        resources={
            "cash": {"name": "cash", "asset": "cash", "kind": "CONSERVED", "unit": "cash"},
            "shares": {"name": "shares", "asset": "shares", "kind": "CONSERVED", "unit": "shares"},
        },
        public_state={"market_halted": False, "market_return_bp": -900, "ref_price": 100, "p_ref": 100},
        intents={
            "limit_order": {"allowed_roles": ["bull_trader", "bear_trader"]},
            "risk_signal": {"allowed_roles": ["bull_trader", "bear_trader"]},
        },
        decisions={
            "bull_cpt": {
                "decision_id": "bull_cpt",
                "role": "bull_trader",
                "allowed_intents": ["limit_order"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "buy_steady",
                            "intent_type": "limit_order",
                            "payload": {"side": "BUY", "price": 102, "limit_price": 102, "qty": 3},
                            "outcomes": [{"prob": 0.7, "payoff": 30.0}, {"prob": 0.3, "payoff": -5.0}],
                        },
                        {
                            "action_id": "buy_yolo",
                            "intent_type": "limit_order",
                            "payload": {"side": "BUY", "price": 108, "limit_price": 108, "qty": 5},
                            "outcomes": [{"prob": 0.5, "payoff": 80.0}, {"prob": 0.5, "payoff": -80.0}],
                        },
                    ],
                },
                "strategy": {"op": "preset.prospect_theory@1", "loss_aversion": 2.25, "choice": "argmax"},
            },
            "bear_cpt": {
                "decision_id": "bear_cpt",
                "role": "bear_trader",
                "allowed_intents": ["limit_order"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "sell_protect",
                            "intent_type": "limit_order",
                            "payload": {"side": "SELL", "price": 100, "limit_price": 100, "qty": 3},
                            "outcomes": [{"prob": 1.0, "payoff": 15.0}],
                        },
                        {
                            "action_id": "sell_gamble",
                            "intent_type": "limit_order",
                            "payload": {"side": "SELL", "price": 109, "limit_price": 109, "qty": 1},
                            "outcomes": [{"prob": 0.5, "payoff": 60.0}, {"prob": 0.5, "payoff": -60.0}],
                        },
                    ],
                },
                "strategy": {"op": "preset.prospect_theory@1", "loss_aversion": 2.25, "choice": "argmax"},
            },
        },
        institutions={
            "cb": {
                "institution_id": "cb",
                "macro": "macro.circuit_breaker@1",
                "order": 1,
                "params": {"trigger_threshold_bp": 700, "cooldown_ticks": 2, "guarded_intents": ["limit_order"]},
            },
            "mkt": {
                "institution_id": "mkt",
                "macro": "macro.stock_call_auction@1",
                "order": 2,
                "params": {"cash_resource": "cash", "shares_resource": "shares", "price_limit_bp": 1000},
            },
        },
        events=[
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

    eng = ReferenceEngine(compile_world(spec))
    s0 = eng.step_tick(0)
    assert s0.public_state["market_halted"] is True
    assert s0.public_state["cb_state"] == "HALTED"
    shares_t0 = s0.ledger_balances["shares"]["bull_0000"]

    # Cooldown ticks 1 and 2 block trading
    s1 = eng.step_tick(1)
    s2 = eng.step_tick(2)
    assert s1.public_state["market_halted"] is True
    assert s2.ledger_balances["shares"]["bull_0000"] == shares_t0

    # Tick 3 auto-reopens and executes CPT-selected limit orders (buy_steady @ 102 vs sell_protect @ 100)
    s3 = eng.step_tick(3)
    assert s3.public_state["market_halted"] is False
    assert s3.public_state["cb_state"] == "ACTIVE"
    assert s3.ledger_balances["shares"]["bull_0000"] == shares_t0 + 3
    assert sum(s3.ledger_balances["cash"].values()) == 40_000
    assert sum(s3.ledger_balances["shares"].values()) == 80


# ===========================================================================
# Scenario 2: Concert Scalpers vs Fair Lottery Counterfactual (B10 + B1 + K2)
# ===========================================================================


def test_s02_concert_scalpers_vs_fair_lottery_counterfactual() -> None:
    """B10 Level-k scalpers sweep FIFO/speed queue; K2 seeded_lottery restores fan access."""

    def _concert_world(method: str) -> dict[str, Any]:
        return _base_world(
            world_id=f"s02_concert_{method}",
            population={
                "mode": "exact_quota_stratified",
                "total_agents": 10,
                "roles": {
                    "scalper": {"role_id": "scalper", "quota": 4},
                    "fan": {"role_id": "fan", "quota": 6},
                },
                "strata": [
                    {"name": "scalper", "role": "scalper", "prefix": "scalp", "weight": 4, "attributes": {"bot_speed": 950}},
                    {"name": "fan", "role": "fan", "prefix": "fan", "weight": 6, "attributes": {"bot_speed": 100}},
                ],
                "default_ledgers": {"cash": 5_000},
            },
            resources={
                "cash": {"name": "cash", "asset": "cash", "kind": "CONSERVED", "unit": "cash", "initial_balances": {"@treasury": 0}},
                "tickets": {"name": "tickets", "asset": "slot", "kind": "CAPACITATED", "unit": "slot", "capacity": 4},
            },
            intents={"request_ticket": {"allowed_roles": ["scalper", "fan"]}},
            decisions={
                "scalper_dec": {
                    "decision_id": "scalper_dec",
                    "role": "scalper",
                    "allowed_intents": ["request_ticket"],
                    "action_space": {
                        "generator": "static_list",
                        "candidates": [
                            {"action_id": "bot_burst", "intent_type": "request_ticket", "payload": {"qty": 1, "bot_speed": 990}},
                            {"action_id": "manual_click", "intent_type": "request_ticket", "payload": {"qty": 1, "bot_speed": 120}},
                        ],
                    },
                    "strategy": {
                        "op": "preset.level_k@1",
                        "level": 2,
                        "choice": "argmax",
                        "payoff_matrix": {
                            "bot_burst": {"bot_burst": 6.0, "manual_click": 10.0},
                            "manual_click": {"bot_burst": 0.5, "manual_click": 4.0},
                        },
                    },
                },
                "fan_dec": {
                    "decision_id": "fan_dec",
                    "role": "fan",
                    "allowed_intents": ["request_ticket"],
                    "action_space": {
                        "generator": "static_list",
                        "candidates": [
                            {
                                "action_id": "buy_ticket",
                                "intent_type": "request_ticket",
                                "payload": {"qty": 1, "bot_speed": 100},
                                "outcomes": [{"prob": 0.5, "payoff": 120.0}, {"prob": 0.5, "payoff": 0.0}],
                            },
                            {
                                "action_id": "wait_resale",
                                "intent_type": "request_ticket",
                                "payload": {"qty": 1, "bot_speed": 50},
                                "outcomes": [{"prob": 1.0, "payoff": 10.0}],
                            },
                        ],
                    },
                    "strategy": {"op": "preset.expected_utility_logit@1", "choice": "argmax"},
                },
            },
            institutions={
                "box_office": {
                    "institution_id": "box_office",
                    "kernel": "std.allocate.capacity@1",
                    "intent_types": ["request_ticket"],
                    "resource_scope": ["tickets", "cash"],
                    "params": {
                        "resource_id": "concert_tickets",
                        "capacity": 4,
                        "method": method,
                        "score_field": "bot_speed",
                        "allow_partial": False,
                        "collect_fee": True,
                        "unit_cost": 500,
                        "cash_asset": "cash",
                        "fee_account": "@treasury",
                        "enforce_agent_cash": True,
                    },
                }
            },
            total_ticks=1,
        )

    _, res_speed = _run_pure_json(_concert_world("priority_score"), ticks=1)
    _, res_lottery = _run_pure_json(_concert_world("seeded_lottery"), ticks=1)

    def _count_alloc(res: Any, prefix: str) -> int:
        return sum(
            int(attrs.get("allocated:concert_tickets", 0))
            for aid, attrs in res.final_snapshot.agent_attrs.items()
            if aid.startswith(prefix)
        )

    # Under priority/speed queue, scalpers sweep 4/4 tickets and fans get 0!
    assert _count_alloc(res_speed, "scalp_") == 4
    assert _count_alloc(res_speed, "fan_") == 0
    # Under fair seeded lottery, fans win tickets and scalper sweep is broken!
    assert _count_alloc(res_lottery, "fan_") > 0
    assert _count_alloc(res_lottery, "scalp_") + _count_alloc(res_lottery, "fan_") == 4
    assert res_lottery.final_snapshot.ledger_balances["cash"]["@treasury"] == 2000


# ===========================================================================
# Scenario 3: Medical Insurance Reform (B1 EU + B8 TPB + Seq(GroupBy(K2), K1))
# ===========================================================================


def test_s03_medical_insurance_reform() -> None:
    """B1 EU + B8 TPB residents + Seq(GroupBy(provider_id, K2), K1) + Day-2 Enact reform."""
    spec = _base_world(
        world_id="s03_medical_insurance_reform",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 8,
            "roles": {
                "urban_patient": {"role_id": "urban_patient", "quota": 3},
                "rural_patient": {"role_id": "rural_patient", "quota": 3},
                "hospital": {"role_id": "hospital", "quota": 2},
            },
            "cohorts": [
                {
                    "mode": "exact_quota_stratified",
                    "size": 6,
                    "total_agents": 6,
                    "strata": [
                        {
                            "name": "urban",
                            "role": "urban_patient",
                            "prefix": "urb",
                            "weight": 3,
                            "attributes": {"severity_bp": 7000, "rem_deductible_cent": 1000, "rem_cap_cent": 100_000},
                        },
                        {
                            "name": "rural",
                            "role": "rural_patient",
                            "prefix": "rur",
                            "weight": 3,
                            "attributes": {"severity_bp": 6500, "rem_deductible_cent": 1000, "rem_cap_cent": 100_000},
                        },
                    ],
                    "default_ledgers": {"cash": 50_000},
                },
                {
                    "mode": "explicit_manifest",
                    "entities": [
                        {"agent_id": "hosp_a", "role": "hospital", "attrs": {"tier": 3}, "balances": {"cash": 0}},
                        {"agent_id": "hosp_b", "role": "hospital", "attrs": {"tier": 1}, "balances": {"cash": 0}},
                    ],
                },
            ],
        },
        resources={
            "cash": {
                "name": "cash",
                "asset": "cash",
                "kind": "CONSERVED",
                "unit": "cash",
                "initial_balances": {"@treasury": 0},
            },
            "insurance_pool": {
                "name": "insurance_pool",
                "asset": "cash",
                "kind": "CONSERVED",
                "unit": "cash",
                "initial_minor_units": 500_000,
            },
            "hospital_slots": {
                "name": "hospital_slots",
                "asset": "slot",
                "kind": "CAPACITATED",
                "unit": "slot",
                "capacity": 6,
            },
        },
        public_state={"reimbursement_rate_bp": 7000},
        intents={
            "seek_care": {"allowed_roles": ["urban_patient", "rural_patient"]},
            "operate_hospital": {"allowed_roles": ["hospital"]},
        },
        decisions={
            "urban_eu": {
                "decision_id": "urban_eu",
                "role": "urban_patient",
                "allowed_intents": ["seek_care"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "tertiary_visit",
                            "intent_type": "seek_care",
                            "payload": {"provider_id": "hosp_a", "bill_cent": 10_000, "qty": 1, "severity_bp": 7000},
                            "outcomes": [{"prob": 0.9, "payoff": 80.0}, {"prob": 0.1, "payoff": -10.0}],
                        },
                        {
                            "action_id": "clinic_visit",
                            "intent_type": "seek_care",
                            "payload": {"provider_id": "hosp_b", "bill_cent": 6_000, "qty": 1, "severity_bp": 7000},
                            "outcomes": [{"prob": 0.7, "payoff": 40.0}, {"prob": 0.3, "payoff": 0.0}],
                        },
                    ],
                },
                "strategy": {"op": "preset.expected_utility_logit@1", "choice": "argmax"},
            },
            "rural_tpb": {
                "decision_id": "rural_tpb",
                "role": "rural_patient",
                "allowed_intents": ["seek_care"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "clinic_care",
                            "intent_type": "seek_care",
                            "payload": {"provider_id": "hosp_b", "bill_cent": 6_000, "qty": 1, "severity_bp": 6500},
                            "features": {"attitude": 3.0, "subjective_norm": 2.5, "perceived_behavioral_control": 4.0},
                        },
                        {
                            "action_id": "tertiary_care",
                            "intent_type": "seek_care",
                            "payload": {"provider_id": "hosp_a", "bill_cent": 10_000, "qty": 1, "severity_bp": 6500},
                            "features": {"attitude": 3.5, "subjective_norm": 1.0, "perceived_behavioral_control": 1.0},
                        },
                    ],
                },
                "strategy": {"op": "preset.planned_behavior@1", "beta_A": 0.3, "beta_N": 0.3, "beta_C": 0.4, "choice": "argmax"},
            },
            "hosp_ops": {
                "decision_id": "hosp_ops",
                "role": "hospital",
                "allowed_intents": ["operate_hospital"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [{"action_id": "stay_open", "intent_type": "operate_hospital", "payload": {}, "features": {"u": 1.0}}],
                },
                "strategy": {
                    "op": "std.choice.argmax@1",
                    "input": {"op": "std.value.additive@1", "terms": [{"feature": "u", "weight": 1.0}]},
                },
            },
        },
        institutions={
            "med_pipeline": {
                "institution_id": "med_pipeline",
                "intent_types": ["seek_care"],
                "resource_scope": ["cash", "insurance_pool", "hospital_slots"],
                "combinator": {
                    "op": "sequential",
                    "adapter": "allocated_only",
                    "steps": [
                        {"combinator": {"op": "groupby", "key": "provider_id", "inner": "std.allocate.capacity@1"}},
                        {"kernel": "std.formula_budgeted@1"},
                    ],
                },
                "params": {
                    "k1": {
                        "method": "priority_score",
                        "score_field": "severity_bp",
                        "allow_partial": False,
                        "capacity": 3,
                        "per_group": {"hosp_a": {"capacity": 3}, "hosp_b": {"capacity": 3}},
                    },
                    "k2": {
                        "mode": "medical_reimbursement",
                        "asset": "cash",
                        "fund_account": "insurance_pool",
                        "treasury_account": "@treasury",
                        "default_deductible_cent": 1000,
                        "default_copay_bp": 3000,
                        "default_annual_cap_cent": 100_000,
                        "insolvency_policy": "PRO_RATA_HAIRCUT",
                    },
                },
            }
        },
        events=[
            {
                "event_id": "reform_t1",
                "kind": "emit",
                "topic": "enact_rule",
                "tick": 1,
                "target_phase": 0,
                "enact_rule": True,
                "payload": {
                    "institution_id": "med_pipeline",
                    "version": 2,
                    "params": {"k2": {"default_copay_bp": 2000}},
                    "public_state": {"reimbursement_rate_bp": 8000},
                },
            }
        ],
        total_ticks=2,
    )

    _, res = _run_pure_json(spec, ticks=2)
    bal = res.final_snapshot.ledger_balances["cash"]
    assert res.final_snapshot.public_state["reimbursement_rate_bp"] == 8000
    assert bal["hosp_a"] == 60_000  # 3 urban * 10,000 * 2 ticks
    assert bal["hosp_b"] == 36_000  # 3 rural * 6,000 * 2 ticks
    assert bal["insurance_pool"] < 500_000
    # Strict cash conservation across residents + hospitals + insurance_pool
    assert sum(bal.values()) == 6 * 50_000 + 500_000


# ===========================================================================
# Scenario 4: Labor / Housing Bilateral Matching (B3 Satisficing + B1 + K5)
# ===========================================================================


def test_s04_labor_housing_bilateral_matching() -> None:
    """B3 Satisficing job seekers + B1 EU firms + K5 Gale-Shapley stable matching & wage settlement."""
    spec = _base_world(
        world_id="s04_labor_housing_matching",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 4,
            "roles": {
                "worker": {"role_id": "worker", "quota": 2},
                "firm": {"role_id": "firm", "quota": 2},
            },
            "strata": [
                {"name": "worker", "role": "worker", "prefix": "w", "weight": 2},
                {"name": "firm", "role": "firm", "prefix": "f", "weight": 2},
            ],
            "default_ledgers": {"cash": 5_000},
        },
        intents={"match_bid": {"allowed_roles": ["worker", "firm"]}},
        decisions={
            "worker_sat": {
                "decision_id": "worker_sat",
                "role": "worker",
                "allowed_intents": ["match_bid"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "apply_rank_a",
                            "intent_type": "match_bid",
                            "payload": {"side": "PROPOSER", "preferences": ["f_0000", "f_0001"]},
                            "features": {"utility": 8.0},
                        },
                        {
                            "action_id": "apply_rank_b",
                            "intent_type": "match_bid",
                            "payload": {"side": "PROPOSER", "preferences": ["f_0001", "f_0000"]},
                            "features": {"utility": 5.0},
                        },
                    ],
                },
                "strategy": {
                    "op": "preset.satisficing@1",
                    "search_order": "declared",
                    "initial_aspiration": 7.0,
                    "adaptation_rate": 0.2,
                },
                "feedback": {"reward_expr": "10.0 if feedback.successful else 2.0"},
            },
            "firm_eu": {
                "decision_id": "firm_eu",
                "role": "firm",
                "allowed_intents": ["match_bid"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "hire_offer",
                            "intent_type": "match_bid",
                            "payload": {"side": "RECEIVER", "capacity": 1, "wage": 1200, "preferences": ["w_0000", "w_0001"]},
                            "outcomes": [{"prob": 1.0, "payoff": 20.0}],
                        }
                    ],
                },
                "strategy": {"op": "preset.expected_utility_logit@1", "choice": "argmax"},
            },
        },
        institutions={
            "labor_mkt": {
                "institution_id": "labor_mkt",
                "kernel": "std.match.bilateral@1",
                "intent_types": ["match_bid"],
                "resource_scope": ["cash"],
                "params": {
                    "market_id": "tech_labor",
                    "method": "deferred_acceptance",
                    "settle_contracts": True,
                    "payer_side": "RECEIVER",
                    "cash_asset": "cash",
                },
            }
        },
        total_ticks=2,
    )

    eng, res = _run_pure_json(spec, ticks=2)
    bal = res.final_snapshot.ledger_balances["cash"]
    # Each worker earned 2 * 1200 = 2400 from their matched firm; total cash conserved!
    assert bal["w_0000"] == 7_400
    assert bal["w_0001"] == 7_400
    assert bal["f_0000"] == 2_600
    assert bal["f_0001"] == 2_600
    assert len(eng.behavior_memory.states_for("w_0000", "worker_sat")) == 1


# ===========================================================================
# Scenario 5: Ostrom Commons Governance (B5 Fairness + K7 Vote + K8 CPR)
# ===========================================================================


def test_s05_ostrom_commons_governance() -> None:
    """B5 Fairness/Reciprocity + K7 collective vote + K8 Ostrom CPR harvest & sanction."""
    spec = _base_world(
        world_id="s05_ostrom_commons",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 6,
            "roles": {
                "steward": {"role_id": "steward", "quota": 4},
                "harvester": {"role_id": "harvester", "quota": 2},
            },
            "strata": [
                {"name": "steward", "role": "steward", "prefix": "st", "weight": 4},
                {"name": "harvester", "role": "harvester", "prefix": "hv", "weight": 2},
            ],
            "default_ledgers": {"cash": 1_000},
        },
        resources={
            "cash": {
                "name": "cash",
                "asset": "cash",
                "kind": "CONSERVED",
                "unit": "cash",
                "initial_balances": {"@external_source": 100_000, "@cpr_commons_pool": 0},
            }
        },
        public_state={"cpr_stock:fishery": 500, "peer_kindness": 0.8},
        intents={
            "cast_vote": {"allowed_roles": ["steward"]},
            "harvest": {"allowed_roles": ["harvester"]},
        },
        decisions={
            "steward_vote": {
                "decision_id": "steward_vote",
                "role": "steward",
                "allowed_intents": ["cast_vote"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "vote_conserve",
                            "intent_type": "cast_vote",
                            "payload": {"proposal_id": "quota_rule_v1", "choice": "YES"},
                            "features": {"own_payoff": 10.0, "peer_payoff": 10.0, "action_kindness": 1.0},
                        },
                        {
                            "action_id": "vote_reject",
                            "intent_type": "cast_vote",
                            "payload": {"proposal_id": "quota_rule_v1", "choice": "NO"},
                            "features": {"own_payoff": 11.0, "peer_payoff": 2.0, "action_kindness": -1.0},
                        },
                    ],
                },
                "strategy": {
                    "op": "preset.fairness_reciprocity@1",
                    "alpha": 0.9,
                    "beta": 0.4,
                    "reciprocity_weight": 2.0,
                    "peer_kindness_expr": "public.peer_kindness",
                    "choice": "argmax",
                },
            },
            "harvester_fair": {
                "decision_id": "harvester_fair",
                "role": "harvester",
                "allowed_intents": ["harvest"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "sustainable_catch",
                            "intent_type": "harvest",
                            "payload": {"harvest_qty": 20},
                            "features": {"own_payoff": 20.0, "peer_payoff": 20.0, "action_kindness": 0.8},
                        },
                        {
                            "action_id": "overharvest",
                            "intent_type": "harvest",
                            "payload": {"harvest_qty": 80},
                            "features": {"own_payoff": 22.0, "peer_payoff": 2.0, "action_kindness": -1.0},
                        },
                    ],
                },
                "strategy": {
                    "op": "preset.fairness_reciprocity@1",
                    "alpha": 0.85,
                    "beta": 0.35,
                    "reciprocity_weight": 2.0,
                    "peer_kindness_expr": "public.peer_kindness",
                    "choice": "argmax",
                },
            },
        },
        institutions={
            "governance_vote": {
                "institution_id": "governance_vote",
                "kernel": "std.vote.collective@1",
                "intent_types": ["cast_vote"],
                "order": 1,
                "resource_scope": [],
                "params": {
                    "proposal_id": "quota_rule_v1",
                    "quorum_bp": 5000,
                    "threshold_bp": 6000,
                    "abstention_mode": "exclude_from_denom",
                },
            },
            "fishery_cpr": {
                "institution_id": "fishery_cpr",
                "kernel": "std.flow.contagion@1",
                "intent_types": ["harvest"],
                "order": 2,
                "resource_scope": ["cash"],
                "params": {
                    "mode": "cpr_harvest_sanction",
                    "cpr_id": "fishery",
                    "carrying_capacity": 600,
                    "regen_rate_bp": 1500,
                    "unit_revenue": 10,
                    "quota_per_agent": 25,
                    "monitor_prob_bp": 10_000,
                    "base_fine": 50,
                    "per_unit_fine": 5,
                    "cash_asset": "cash",
                },
            },
        },
        total_ticks=2,
    )

    _, res = _run_pure_json(spec, ticks=2)
    prop = res.final_snapshot.public_state["proposal_result:quota_rule_v1"]
    assert prop["passed"] is True
    assert prop["w_yes"] == 4
    # Sustainable harvest (2*20=40 per tick) earns 200/tick each with 0 fines & healthy stock!
    assert res.final_snapshot.ledger_balances["cash"]["hv_0000"] == 1_400
    assert res.final_snapshot.public_state["cpr_stock:fishery"] > 450


# ===========================================================================
# Scenario 6: Xiaohongshu Algorithmic Feed (B13 Consideration + B4 + K6)
# ===========================================================================


def test_s06_xiaohongshu_algorithmic_feed() -> None:
    """B13 Consideration Set + B4 Social Proof + K6 algorithmic feed ranking & viral promotion."""
    spec = _base_world(
        world_id="s06_xiaohongshu_feed",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 4,
            "roles": {
                "creator": {"role_id": "creator", "quota": 2},
                "viewer": {"role_id": "viewer", "quota": 2},
            },
            "strata": [
                {"name": "creator", "role": "creator", "prefix": "cr", "weight": 2},
                {
                    "name": "viewer",
                    "role": "viewer",
                    "prefix": "vw",
                    "weight": 2,
                    "attributes": {"interest_tags": ["travel", "coffee"]},
                },
            ],
        },
        public_state={
            "majority_tag_stance": 0.9,
            "contents": {
                "note_viral": {
                    "content_id": "note_viral",
                    "author_id": "cr_0000",
                    "quality_bp": 8500,
                    "engagement_bp": 9000,
                    "tags": ["travel", "coffee"],
                    "created_tick": 0,
                    "traffic_tier": "tier0",
                },
                "note_mid": {
                    "content_id": "note_mid",
                    "author_id": "cr_0001",
                    "quality_bp": 7000,
                    "engagement_bp": 5500,
                    "tags": ["coffee"],
                    "created_tick": 0,
                    "traffic_tier": "tier0",
                },
            },
        },
        intents={
            "post_content": {"allowed_roles": ["creator"]},
            "browse_feed": {"allowed_roles": ["viewer"]},
        },
        decisions={
            "creator_b4": {
                "decision_id": "creator_b4",
                "role": "creator",
                "allowed_intents": ["post_content"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "post_trend",
                            "intent_type": "post_content",
                            "payload": {"action": "PUBLISH", "quality_bp": 8000, "engagement_bp": 8500, "tags": ["travel", "coffee"]},
                            "features": {"public_expression": 0.9},
                        },
                        {
                            "action_id": "post_niche",
                            "intent_type": "post_content",
                            "payload": {"action": "PUBLISH", "quality_bp": 6000, "engagement_bp": 1500, "tags": ["math"]},
                            "features": {"public_expression": 0.1},
                        },
                    ],
                },
                "strategy": {
                    "op": "preset.social_conformity@1",
                    "mechanism": "normative_conformity",
                    "private_belief": 0.7,
                    "observed_majority_expr": "public.majority_tag_stance",
                    "conformity_weight": 2.0,
                    "choice": "argmax",
                },
            },
            "viewer_b13": {
                "decision_id": "viewer_b13",
                "role": "viewer",
                "allowed_intents": ["browse_feed"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "browse_trending",
                            "intent_type": "browse_feed",
                            "payload": {"action": "BROWSE", "interest_tags": ["travel", "coffee"], "attention_budget_k": 2},
                            "features": {"salience": 9.5, "val": 5.0},
                        },
                        {
                            "action_id": "browse_casual",
                            "intent_type": "browse_feed",
                            "payload": {"action": "BROWSE", "interest_tags": ["coffee"], "attention_budget_k": 2},
                            "features": {"salience": 6.0, "val": 3.0},
                        },
                        {
                            "action_id": "browse_hidden_gem",
                            "intent_type": "browse_feed",
                            "payload": {"action": "BROWSE", "interest_tags": ["math"], "attention_budget_k": 2},
                            "features": {"salience": 0.5, "val": 100.0},
                        },
                    ],
                },
                "strategy": {
                    "op": "preset.consideration_set@1",
                    "max_considered": 2,
                    "mode": "top_k",
                    "choice": "argmax",
                    "valuation": {"op": "std.value.additive@1", "terms": [{"feature": "val", "weight": 1.0}]},
                },
            },
        },
        institutions={
            "xhs_ranker": {
                "institution_id": "xhs_ranker",
                "kernel": "std.rank.feed_exposure@1",
                "intent_types": ["post_content", "browse_feed"],
                "resource_scope": [],
                "params": {"creator_diversity_cap": 1, "default_k": 2, "viral_threshold_bp": 8000},
            }
        },
        total_ticks=2,
    )

    _, res = _run_pure_json(spec, ticks=2)
    recs = [r for r in res.oracle_tape.records if r.agent_id == "vw_0000"]
    # B13 consideration_set pruned low-salience browse_hidden_gem despite val=100!
    assert recs[0].selected_action_id == "browse_trending"
    assert res.final_snapshot.agent_attrs["vw_0000"]["last_outcome"]["status"] == "EXPOSED"


# ===========================================================================
# Scenario 7: Fandom Echo Chamber & Homophily Unfollowing (B12 + B7 + K11)
# ===========================================================================


def test_s07_fandom_echo_chamber_homophily_rewiring() -> None:
    """B12 Social Identity + B7 Cognitive Dissonance + macro.network_rewiring@1 / K11 GraphOverlay."""
    spec = _base_world(
        world_id="s07_fandom_echo_chamber",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 4,
            "roles": {
                "fan_alpha": {"role_id": "fan_alpha", "quota": 2},
                "fan_beta": {"role_id": "fan_beta", "quota": 2},
            },
            "strata": [
                {"name": "alpha", "role": "fan_alpha", "prefix": "fa", "weight": 2, "attributes": {"belief_bp": 8500}},
                {"name": "beta", "role": "fan_beta", "prefix": "fb", "weight": 2, "attributes": {"belief_bp": 1500}},
            ],
        },
        communication={
            "layers": {
                "fandom_graph": {
                    "layer_id": "fandom_graph",
                    "generator": "sparse_erdos_renyi",
                    "directed": False,
                    "params": {"p": 0.0},
                }
            }
        },
        intents={"rewire_edge": {"allowed_roles": ["fan_alpha", "fan_beta"]}},
        decisions={
            "alpha_identity": {
                "decision_id": "alpha_identity",
                "role": "fan_alpha",
                "allowed_intents": ["rewire_edge"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "bond_ingroup",
                            "intent_type": "rewire_edge",
                            "payload": {"action": "ADD_EDGE", "v": "fa_0001"},
                            "features": {"base_u": 1.0, "identity_values": {"alpha": 1.0, "beta": -1.0}},
                        },
                        {
                            "action_id": "bond_outgroup",
                            "intent_type": "rewire_edge",
                            "payload": {"action": "ADD_EDGE", "v": "fb_0000"},
                            "features": {"base_u": 1.5, "identity_values": {"alpha": -1.0, "beta": 1.0}},
                        },
                    ],
                },
                "strategy": {
                    "op": "preset.social_identity@1",
                    "identity_weight": 3.0,
                    "base_utility_feature": "base_u",
                    "saliences": {"alpha": 0.95, "beta": 0.05},
                    "choice": "argmax",
                },
            },
            "beta_dissonance": {
                "decision_id": "beta_dissonance",
                "role": "fan_beta",
                "allowed_intents": ["rewire_edge"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "follow_beta_ally",
                            "intent_type": "rewire_edge",
                            "payload": {"action": "ADD_EDGE", "v": "fb_0001"},
                            "features": {"stance": 0.15},
                        },
                        {
                            "action_id": "follow_alpha_rival",
                            "intent_type": "rewire_edge",
                            "payload": {"action": "ADD_EDGE", "v": "fa_0000"},
                            "features": {"stance": 0.85},
                        },
                    ],
                },
                "strategy": {
                    "op": "preset.attitude_dissonance@1",
                    "initial_belief": 0.15,
                    "dissonance_weight": 2.5,
                    "choice": "argmax",
                },
            },
        },
        institutions={
            "echo_rewire": {
                "institution_id": "echo_rewire",
                "macro": "macro.network_rewiring@1",
                "params": {"graph_layer": "fandom_graph", "max_degree": 3, "allow_self_loops": False},
            }
        },
        total_ticks=2,
    )

    eng, _ = _run_pure_json(spec, ticks=2)
    ov = eng.graph_overlay("fandom_graph")
    assert ov is not None
    # Echo chamber forms: ingroup edges added, zero cross-faction edges!
    assert ov.has_edge("fa_0000", "fa_0001") is True
    assert ov.has_edge("fb_0000", "fb_0001") is True
    assert ov.has_edge("fa_0000", "fb_0000") is False


# ===========================================================================
# Scenario 8: Workplace Involution Arms Race (B10 + B4 + K2 + K8)
# ===========================================================================


def test_s08_workplace_involution_arms_race() -> None:
    """B10 Level-k + B4 Conformity + K2 promotion tournament + K8 anxiety contagion."""
    spec = _base_world(
        world_id="s08_workplace_involution",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 6,
            "roles": {
                "striver": {"role_id": "striver", "quota": 3},
                "follower": {"role_id": "follower", "quota": 3},
            },
            "strata": [
                {"name": "striver", "role": "striver", "prefix": "strv", "weight": 3, "attributes": {"anxious": True}},
                {"name": "follower", "role": "follower", "prefix": "fol", "weight": 3, "attributes": {"anxious": False}},
            ],
        },
        communication={
            "layers": {
                "office": {"layer_id": "office", "generator": "cliques", "directed": False, "params": {"group_size": 6}}
            }
        },
        public_state={"avg_overtime_norm": 0.9},
        intents={
            "compete_promo": {"allowed_roles": ["striver", "follower"]},
            "signal_anxiety": {"allowed_roles": ["striver", "follower"]},
        },
        decisions={
            "striver_l2": {
                "decision_id": "striver_l2",
                "role": "striver",
                "allowed_intents": ["compete_promo"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "overtime_996", "intent_type": "compete_promo", "payload": {"qty": 1, "overtime_hours": 14}},
                        {"action_id": "normal_955", "intent_type": "compete_promo", "payload": {"qty": 1, "overtime_hours": 8}},
                    ],
                },
                "strategy": {
                    "op": "preset.level_k@1",
                    "level": 2,
                    "choice": "argmax",
                    "payoff_matrix": {
                        "overtime_996": {"overtime_996": 3.0, "normal_955": 9.0},
                        "normal_955": {"overtime_996": 0.0, "normal_955": 6.0},
                    },
                },
            },
            "follower_b4": {
                "decision_id": "follower_b4",
                "role": "follower",
                "allowed_intents": ["compete_promo"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "join_996",
                            "intent_type": "compete_promo",
                            "payload": {"qty": 1, "overtime_hours": 12},
                            "features": {"public_expression": 0.9},
                        },
                        {
                            "action_id": "stay_955",
                            "intent_type": "compete_promo",
                            "payload": {"qty": 1, "overtime_hours": 8},
                            "features": {"public_expression": 0.1},
                        },
                    ],
                },
                "strategy": {
                    "op": "preset.social_conformity@1",
                    "mechanism": "normative_conformity",
                    "private_belief": 0.2,
                    "observed_majority_expr": "public.avg_overtime_norm",
                    "conformity_weight": 3.0,
                    "authenticity_weight": 0.5,
                    "choice": "argmax",
                },
            },
        },
        institutions={
            "promo_board": {
                "institution_id": "promo_board",
                "kernel": "std.allocate.capacity@1",
                "intent_types": ["compete_promo"],
                "order": 1,
                "resource_scope": [],
                "params": {
                    "resource_id": "senior_slots",
                    "capacity": 2,
                    "method": "priority_score",
                    "score_field": "overtime_hours",
                    "allow_partial": False,
                },
            },
            "anxiety_spread": {
                "institution_id": "anxiety_spread",
                "kernel": "std.flow.contagion@1",
                "intent_types": ["signal_anxiety"],
                "order": 2,
                "resource_scope": [],
                "params": {
                    "mode": "complex_contagion",
                    "state_field": "anxious",
                    "rule": "ABS_ONLY",
                    "default_abs_thresh": 2,
                    "in_edges": {
                        "fol_0000": [["strv_0000", 10000], ["strv_0001", 10000]],
                        "fol_0001": [["strv_0001", 10000], ["strv_0002", 10000]],
                        "fol_0002": [["strv_0000", 10000], ["strv_0002", 10000]],
                    },
                },
            },
        },
        total_ticks=2,
    )

    _, res = _run_pure_json(spec, ticks=2)
    # Strivers escalated to 996 (14h) and took the 2 promotion slots; anxiety spread to all 3 followers!
    assert res.final_snapshot.public_state["adopted_fraction_bp"] == 10_000
    assert res.final_snapshot.agent_attrs["fol_0000"]["anxious"] is True
    assert sum(
        int(a.get("allocated:senior_slots", 0))
        for aid, a in res.final_snapshot.agent_attrs.items()
        if aid.startswith("strv_")
    ) == 2


# ===========================================================================
# Scenario 9: Endogenous Bank Run — Diamond-Dybvig (B4 + B9 + Bank Run Macro)
# ===========================================================================


def test_s09_endogenous_bank_run_diamond_dybvig() -> None:
    """B4 threshold herd + B9 hyperbolic present bias + macro.endogenous_bank_run@1."""
    spec = _base_world(
        world_id="s09_diamond_dybvig_bank_run",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 4,
            "roles": {
                "impatient_dep": {"role_id": "impatient_dep", "quota": 2},
                "herd_dep": {"role_id": "herd_dep", "quota": 2},
            },
            "strata": [
                {"name": "imp", "role": "impatient_dep", "prefix": "imp", "weight": 2, "attributes": {"deposit": 400}},
                {"name": "hrd", "role": "herd_dep", "prefix": "hrd", "weight": 2, "attributes": {"deposit": 400}},
            ],
            "default_ledgers": {"CNY": 100},
        },
        resources={
            "bank_reserve": {
                "name": "bank_reserve",
                "asset": "CNY",
                "kind": "CONSERVED",
                "unit": "CNY",
                "initial_minor_units": 900,
            }
        },
        public_state={"queue_fraction": 0.65},
        intents={
            "withdraw": {"allowed_roles": ["impatient_dep", "herd_dep"]},
            "hold_deposit": {"allowed_roles": ["impatient_dep", "herd_dep"]},
        },
        decisions={
            "impatient_b9": {
                "decision_id": "impatient_b9",
                "role": "impatient_dep",
                "allowed_intents": ["withdraw", "hold_deposit"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "run_now", "intent_type": "withdraw", "payload": {"amount": 400}, "outcome_stream": [400.0, 0.0]},
                        {"action_id": "wait_maturity", "intent_type": "hold_deposit", "payload": {}, "outcome_stream": [0.0, 520.0]},
                    ],
                },
                "strategy": {"op": "preset.hyperbolic_discount@1", "beta": 0.6, "delta": 0.95, "choice": "argmax"},
            },
            "herd_b4": {
                "decision_id": "herd_b4",
                "role": "herd_dep",
                "allowed_intents": ["withdraw", "hold_deposit"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "herd_withdraw", "intent_type": "withdraw", "payload": {"amount": 400}, "features": {"is_adopt": True}},
                        {"action_id": "stay_calm", "intent_type": "hold_deposit", "payload": {}, "features": {"is_adopt": False}},
                    ],
                },
                "strategy": {
                    "op": "preset.social_conformity@1",
                    "mechanism": "threshold_adoption",
                    "adoption_rate_expr": "public.queue_fraction",
                    "threshold": 0.5,
                    "adopt_bonus": 5.0,
                    "choice": "argmax",
                },
            },
        },
        institutions={
            "bank": {
                "institution_id": "bank",
                "macro": "macro.endogenous_bank_run@1",
                "params": {"reserve_resource": "bank_reserve", "queue_method": "fifo", "deposit_field": "deposit"},
            }
        },
        total_ticks=2,
    )

    _, res = _run_pure_json(spec, ticks=2)
    bal = res.final_snapshot.ledger_balances["CNY"]
    assert res.final_snapshot.public_state["bank_suspended"] is True
    assert bal["bank_reserve"] == 0
    # Exact CNY conservation: 900 reserve + 4 * 100 initial cash = 1300
    assert sum(bal.values()) == 1_300


# ===========================================================================
# Scenario 10: Tax Evasion vs Audit Deterrence (B2 CPT + B8 TPB + K1)
# ===========================================================================


def test_s10_tax_evasion_vs_audit_deterrence() -> None:
    """B2 CPT + B8 TPB via policy_mixture + K1 progressive tax/subsidy + audit deterrence counterfactual."""

    def _tax_world(audit_prob: float) -> dict[str, Any]:
        return _base_world(
            world_id=f"s10_tax_audit_{int(audit_prob * 100)}",
            population={
                "mode": "exact_quota_stratified",
                "total_agents": 4,
                "roles": {
                    "high_earner": {"role_id": "high_earner", "quota": 2},
                    "low_earner": {"role_id": "low_earner", "quota": 2},
                },
                "strata": [
                    {"name": "hi", "role": "high_earner", "prefix": "hi", "weight": 2},
                    {"name": "lo", "role": "low_earner", "prefix": "lo", "weight": 2},
                ],
                "default_ledgers": {"cash": 500_000},
            },
            resources={
                "cash": {
                    "name": "cash",
                    "asset": "cash",
                    "kind": "CONSERVED",
                    "unit": "cash",
                    "initial_balances": {"@treasury": 0},
                }
            },
            intents={"file_tax": {"allowed_roles": ["high_earner", "low_earner"]}},
            decisions={
                "hi_mixture": {
                    "decision_id": "hi_mixture",
                    "role": "high_earner",
                    "allowed_intents": ["file_tax"],
                    "action_space": {
                        "generator": "static_list",
                        "candidates": [
                            {
                                "action_id": "report_honest",
                                "intent_type": "file_tax",
                                "payload": {"income": 1_200_000},
                                "outcomes": [{"prob": 1.0, "payoff": -100.0}],
                                "features": {"attitude": 2.0, "subjective_norm": 2.0, "perceived_behavioral_control": 2.0},
                            },
                            {
                                "action_id": "underreport",
                                "intent_type": "file_tax",
                                "payload": {"income": 400_000},
                                "outcomes": [
                                    {"prob": round(1.0 - audit_prob, 4), "payoff": 50.0},
                                    {"prob": round(audit_prob, 4), "payoff": -600.0},
                                ],
                                "features": {"attitude": 1.0, "subjective_norm": 0.0, "perceived_behavioral_control": 1.0},
                            },
                        ],
                    },
                    "strategy": {
                        "op": "std.combine.policy_mixture@1",
                        "components": [
                            {
                                "name": "cpt_risk",
                                "weight": 0.7,
                                "strategy": {"op": "preset.prospect_theory@1", "loss_aversion": 2.25, "choice": "argmax"},
                            },
                            {
                                "name": "tpb_norm",
                                "weight": 0.3,
                                "strategy": {"op": "preset.planned_behavior@1", "choice": "argmax"},
                            },
                        ],
                    },
                },
                "lo_tpb": {
                    "decision_id": "lo_tpb",
                    "role": "low_earner",
                    "allowed_intents": ["file_tax"],
                    "action_space": {
                        "generator": "static_list",
                        "candidates": [
                            {
                                "action_id": "file_low",
                                "intent_type": "file_tax",
                                "payload": {"income": 200_000},
                                "features": {"attitude": 2.0, "subjective_norm": 2.0, "perceived_behavioral_control": 2.0},
                            }
                        ],
                    },
                    "strategy": {"op": "preset.planned_behavior@1", "choice": "argmax"},
                },
            },
            institutions={
                "irs": {
                    "institution_id": "irs",
                    "kernel": "std.formula_budgeted@1",
                    "intent_types": ["file_tax"],
                    "resource_scope": ["cash"],
                    "params": {
                        "mode": "progressive_tax_subsidy",
                        "asset": "cash",
                        "treasury_account": "@treasury",
                        "brackets": [[500_000, 0], [1_000_000, 1000], [None, 2500]],
                        "redistribution_bp": 5000,
                        "target_income_floor": 400_000,
                    },
                }
            },
            total_ticks=1,
        )

    _, res_low_audit = _run_pure_json(_tax_world(0.02), ticks=1)
    _, res_high_audit = _run_pure_json(_tax_world(0.45), ticks=1)

    # High audit probability deters CPT evasion -> strictly higher tax & redistribution!
    assert res_high_audit.final_snapshot.ledger_balances["cash"]["@treasury"] > (
        res_low_audit.final_snapshot.ledger_balances["cash"]["@treasury"]
    )
    assert sum(res_high_audit.final_snapshot.ledger_balances["cash"].values()) == 2_000_000


# ===========================================================================
# Scenario 11: Vaccination Hesitancy & Herd Immunity (B8 TPB + B11 + K8)
# ===========================================================================


def test_s11_vaccination_hesitancy_and_herd_immunity() -> None:
    """B8 TPB + B11 Bayesian clinical efficacy updating + K8 social contagion toward herd immunity."""
    spec = _base_world(
        world_id="s11_vaccination_herd_immunity",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 6,
            "roles": {
                "bayesian_cit": {"role_id": "bayesian_cit", "quota": 3},
                "tpb_cit": {"role_id": "tpb_cit", "quota": 3},
            },
            "strata": [
                {"name": "bay", "role": "bayesian_cit", "prefix": "bay", "weight": 3, "attributes": {"vaccinated": False}},
                {"name": "tpb", "role": "tpb_cit", "prefix": "tpb", "weight": 3, "attributes": {"vaccinated": False}},
            ],
        },
        public_state={"signal": "clinical_safe"},
        intents={
            "vaccinate": {"allowed_roles": ["bayesian_cit", "tpb_cit"]},
            "defer": {"allowed_roles": ["bayesian_cit", "tpb_cit"]},
        },
        decisions={
            "bay_vax": {
                "decision_id": "bay_vax",
                "role": "bayesian_cit",
                "allowed_intents": ["vaccinate", "defer"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "get_shot",
                            "intent_type": "vaccinate",
                            "payload": {"action": "ACTIVATE"},
                            "features": {"payoff_by_state": {"safe": 20.0, "risky": -30.0}},
                        },
                        {
                            "action_id": "wait_out",
                            "intent_type": "defer",
                            "payload": {},
                            "features": {"payoff_by_state": {"safe": 0.0, "risky": 0.0}},
                        },
                    ],
                },
                "strategy": {
                    "op": "preset.bayesian_updater@1",
                    "prior": {"safe": 0.5, "risky": 0.5},
                    "likelihoods": {
                        "safe": {"clinical_safe": 0.9, "adverse": 0.1},
                        "risky": {"clinical_safe": 0.2, "adverse": 0.8},
                    },
                    "signal_expr": "public.signal",
                    "choice": "argmax",
                },
            },
            "tpb_vax": {
                "decision_id": "tpb_vax",
                "role": "tpb_cit",
                "allowed_intents": ["vaccinate", "defer"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "tpb_wait",
                            "intent_type": "defer",
                            "payload": {},
                            "features": {"attitude": 1.0, "subjective_norm": 1.0, "perceived_behavioral_control": 2.0},
                        },
                        {
                            "action_id": "tpb_shot",
                            "intent_type": "vaccinate",
                            "payload": {"action": "ACTIVATE"},
                            "features": {"attitude": 0.5, "subjective_norm": 0.5, "perceived_behavioral_control": 1.0},
                        },
                    ],
                },
                "strategy": {"op": "preset.planned_behavior@1", "choice": "argmax"},
            },
        },
        institutions={
            "herd_contagion": {
                "institution_id": "herd_contagion",
                "kernel": "std.flow.contagion@1",
                "intent_types": ["vaccinate"],
                "resource_scope": [],
                "params": {
                    "mode": "complex_contagion",
                    "state_field": "vaccinated",
                    "rule": "ABS_ONLY",
                    "default_abs_thresh": 2,
                    "in_edges": {
                        "tpb_0000": [["bay_0000", 10000], ["bay_0001", 10000]],
                        "tpb_0001": [["bay_0001", 10000], ["bay_0002", 10000]],
                        "tpb_0002": [["bay_0000", 10000], ["bay_0002", 10000]],
                    },
                },
            }
        },
        total_ticks=3,
    )

    eng, res = _run_pure_json(spec, ticks=3)
    # Positive clinical signal convinces Bayesian citizens first, then peer contagion triggers herd immunity!
    assert res.final_snapshot.public_state["adopted_fraction_bp"] == 10_000
    assert res.final_snapshot.agent_attrs["tpb_0000"]["vaccinated"] is True
    assert len(eng.behavior_memory.states_for("bay_0000", "bay_vax")) == 1


# ===========================================================================
# Scenario 12: Gig-Economy Rider Dispatch & Solidarity (B5 + K5 + K1)
# ===========================================================================


def test_s12_gig_economy_rider_dispatch_and_solidarity() -> None:
    """B5 Fehr-Schmidt Inequity Aversion + K5 rider-order matching + K1 solidarity pool."""
    spec = _base_world(
        world_id="s12_gig_rider_dispatch",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 4,
            "roles": {
                "rider": {"role_id": "rider", "quota": 2},
                "dispatcher": {"role_id": "dispatcher", "quota": 2},
            },
            "strata": [
                {"name": "rider", "role": "rider", "prefix": "rid", "weight": 2, "attributes": {"income": 250_000}},
                {"name": "disp", "role": "dispatcher", "prefix": "dsp", "weight": 2, "attributes": {"income": 1_200_000}},
            ],
            "default_ledgers": {"cash": 50_000},
        },
        resources={
            "cash": {
                "name": "cash",
                "asset": "cash",
                "kind": "CONSERVED",
                "unit": "cash",
                "initial_balances": {"@treasury": 10_000},
            }
        },
        intents={
            "dispatch_bid": {"allowed_roles": ["rider", "dispatcher"]},
            "solidarity_claim": {"allowed_roles": ["rider", "dispatcher"]},
        },
        decisions={
            "rider_b5": {
                "decision_id": "rider_b5",
                "role": "rider",
                "allowed_intents": ["dispatch_bid", "solidarity_claim"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "accept_fair_order",
                            "intent_type": "dispatch_bid",
                            "payload": {"side": "PROPOSER", "preferences": ["dsp_0000", "dsp_0001"]},
                            "features": {"own_payoff": 30.0, "peer_payoff": 30.0, "action_kindness": 1.0},
                        },
                        {
                            "action_id": "claim_solidarity",
                            "intent_type": "solidarity_claim",
                            "payload": {"income": 250_000},
                            "features": {"own_payoff": 15.0, "peer_payoff": 15.0, "action_kindness": 0.5},
                        },
                    ],
                },
                "strategy": {
                    "op": "std.combine.regime_switch@1",
                    "branches": [
                        {
                            "name": "dispatch_tick",
                            "guard": "tick == 0",
                            "strategy": {"op": "preset.fairness_reciprocity@1", "alpha": 1.2, "beta": 0.4, "choice": "argmax"},
                        }
                    ],
                    "default": {
                        "name": "solidarity_tick",
                        "strategy": {
                            "op": "std.choice.argmax@1",
                            "input": {
                                "op": "std.value.additive@1",
                                "terms": [{"feature": "own_payoff", "weight": -1.0}],
                            },
                        },
                    },
                },
            },
            "dispatcher_b5": {
                "decision_id": "dispatcher_b5",
                "role": "dispatcher",
                "allowed_intents": ["dispatch_bid", "solidarity_claim"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "offer_route",
                            "intent_type": "dispatch_bid",
                            "payload": {"side": "RECEIVER", "capacity": 1, "wage": 500, "preferences": ["rid_0000", "rid_0001"]},
                            "features": {"own_payoff": 40.0, "peer_payoff": 40.0, "action_kindness": 0.8},
                        },
                        {
                            "action_id": "pay_levy",
                            "intent_type": "solidarity_claim",
                            "payload": {"income": 1_200_000},
                            "features": {"own_payoff": 10.0, "peer_payoff": 30.0, "action_kindness": 0.8},
                        },
                    ],
                },
                "strategy": {
                    "op": "std.combine.regime_switch@1",
                    "branches": [
                        {
                            "name": "dispatch_tick",
                            "guard": "tick == 0",
                            "strategy": {"op": "preset.fairness_reciprocity@1", "choice": "argmax"},
                        }
                    ],
                    "default": {
                        "name": "levy_tick",
                        "strategy": {
                            "op": "std.choice.argmax@1",
                            "input": {"op": "std.value.additive@1", "terms": [{"feature": "own_payoff", "weight": -1.0}]},
                        },
                    },
                },
            },
        },
        institutions={
            "dispatch_k5": {
                "institution_id": "dispatch_k5",
                "kernel": "std.match.bilateral@1",
                "intent_types": ["dispatch_bid"],
                "order": 1,
                "resource_scope": ["cash"],
                "params": {"market_id": "gig_routes", "method": "deferred_acceptance", "settle_contracts": True, "cash_asset": "cash"},
            },
            "solidarity_k1": {
                "institution_id": "solidarity_k1",
                "kernel": "std.formula_budgeted@1",
                "intent_types": ["solidarity_claim"],
                "order": 2,
                "resource_scope": ["cash"],
                "params": {
                    "mode": "progressive_tax_subsidy",
                    "asset": "cash",
                    "treasury_account": "@treasury",
                    "brackets": [[500_000, 0], [None, 100]],
                    "redistribution_bp": 10_000,
                    "target_income_floor": 400_000,
                },
            },
        },
        settlement={"mode": "double_entry_strict", "clearing_order": ["dispatch_k5", "solidarity_k1"]},
        total_ticks=2,
    )

    _, res = _run_pure_json(spec, ticks=2)
    bal = res.final_snapshot.ledger_balances["cash"]
    # Riders received both K5 dispatch wage (500) and K1 solidarity subsidy!
    assert bal["rid_0000"] > 50_500
    assert sum(bal.values()) == 4 * 50_000 + 10_000


# ===========================================================================
# Scenario 13: Schelling Discrete Neighborhood Relocation (B3 + B12 + K2 + K11)
# ===========================================================================


def test_s13_schelling_discrete_neighborhood_relocation() -> None:
    """B3 Satisficing + B12 Social Identity + K2 housing slots + K11 neighborhood rewiring."""
    spec = _base_world(
        world_id="s13_schelling_relocation",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 4,
            "roles": {
                "dissatisfied_hh": {"role_id": "dissatisfied_hh", "quota": 2},
                "identity_hh": {"role_id": "identity_hh", "quota": 2},
            },
            "strata": [
                {"name": "dis", "role": "dissatisfied_hh", "prefix": "dh", "weight": 2},
                {"name": "idn", "role": "identity_hh", "prefix": "ih", "weight": 2},
            ],
        },
        communication={
            "layers": {
                "neighborhood": {
                    "layer_id": "neighborhood",
                    "generator": "sparse_erdos_renyi",
                    "directed": False,
                    "params": {"p": 0.0},
                }
            }
        },
        intents={
            "claim_unit": {"allowed_roles": ["dissatisfied_hh", "identity_hh"]},
            "relocate_link": {"allowed_roles": ["dissatisfied_hh", "identity_hh"]},
        },
        decisions={
            "sat_mover": {
                "decision_id": "sat_mover",
                "role": "dissatisfied_hh",
                "allowed_intents": ["claim_unit", "relocate_link"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "stay_mixed", "intent_type": "claim_unit", "payload": {"qty": 1}, "features": {"utility": 0.25}},
                        {"action_id": "move_cluster", "intent_type": "claim_unit", "payload": {"qty": 1}, "features": {"utility": 0.85}},
                    ],
                },
                "strategy": {
                    "op": "preset.satisficing@1",
                    "search_order": "declared",
                    "initial_aspiration": 0.5,
                    "adaptation_rate": 0.1,
                },
                "feedback": {"reward_expr": "0.85 if feedback.successful else 0.2"},
            },
            "id_mover": {
                "decision_id": "id_mover",
                "role": "identity_hh",
                "allowed_intents": ["relocate_link"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "link_same_group",
                            "intent_type": "relocate_link",
                            "payload": {"action": "ADD_EDGE", "v": "ih_0001"},
                            "features": {"base_u": 1.0, "identity_values": {"blue": 1.0, "red": -1.0}},
                        },
                        {
                            "action_id": "link_other_group",
                            "intent_type": "relocate_link",
                            "payload": {"action": "ADD_EDGE", "v": "dh_0000"},
                            "features": {"base_u": 1.2, "identity_values": {"blue": -1.0, "red": 1.0}},
                        },
                    ],
                },
                "strategy": {
                    "op": "preset.social_identity@1",
                    "identity_weight": 2.5,
                    "base_utility_feature": "base_u",
                    "saliences": {"blue": 0.9, "red": 0.1},
                    "choice": "argmax",
                },
            },
        },
        institutions={
            "housing_slots": {
                "institution_id": "housing_slots",
                "kernel": "std.allocate.capacity@1",
                "intent_types": ["claim_unit"],
                "order": 1,
                "resource_scope": [],
                "params": {"resource_id": "cluster_units", "capacity": 2, "method": "seeded_lottery", "allow_partial": False},
            },
            "nbr_rewire": {
                "institution_id": "nbr_rewire",
                "kernel": "std.network.rewire@1",
                "intent_types": ["relocate_link"],
                "order": 2,
                "resource_scope": [],
                "params": {"layer_id": "neighborhood", "max_degree": 3, "allow_self_loops": False},
            },
        },
        total_ticks=2,
    )

    eng, res = _run_pure_json(spec, ticks=2)
    recs = [r for r in res.oracle_tape.records if r.agent_id == "dh_0000"]
    assert recs[0].selected_action_id == "move_cluster"
    ov = eng.graph_overlay("neighborhood")
    assert ov is not None and ov.has_edge("ih_0000", "ih_0001") is True


# ===========================================================================
# Scenario 14: El Farol Bar / Congestion Minority Game (B6 EWA 6 ticks + K2)
# ===========================================================================


def test_s14_el_farol_bar_congestion_minority_game() -> None:
    """B6 EWA Learning across 6 ticks + K2 bar capacity=3 out of 6 patrons."""
    spec = _base_world(
        world_id="s14_el_farol_bar",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 6,
            "roles": {"patron": {"role_id": "patron", "quota": 6}},
            "strata": [{"name": "patron", "role": "patron", "prefix": "pat", "weight": 6}],
        },
        intents={
            "go_bar": {"allowed_roles": ["patron"]},
            "stay_home": {"allowed_roles": ["patron"]},
        },
        decisions={
            "bar_ewa": {
                "decision_id": "bar_ewa",
                "role": "patron",
                "allowed_intents": ["go_bar", "stay_home"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "attend_bar", "intent_type": "go_bar", "payload": {"qty": 1}},
                        {"action_id": "stay_home", "intent_type": "stay_home", "payload": {}},
                    ],
                },
                "strategy": {
                    "op": "preset.ewa_learning@1",
                    "rho": 0.85,
                    "phi": 0.90,
                    "temperature": 1.0,
                    "feedback_mode": "chosen_only",
                    "counterfactual_source": "none",
                },
                "feedback": {
                    "reward_expr": "10.0 if feedback.successful else -4.0",
                    "missing": "zero_reward",
                },
            }
        },
        institutions={
            "el_farol": {
                "institution_id": "el_farol",
                "kernel": "std.allocate.capacity@1",
                "intent_types": ["go_bar"],
                "resource_scope": [],
                "params": {"resource_id": "bar_seats", "capacity": 3, "method": "seeded_lottery", "allow_partial": False},
            }
        },
        total_ticks=6,
    )

    eng, res = _run_pure_json(spec, ticks=6)
    assert len(eng.behavior_memory) == 6
    st = eng.behavior_memory.states_for("pat_0000", "bar_ewa")[0]
    assert st.state_version == 6
    assert st.slots["experience_n"] > 3.0
    assert res.final_snapshot.public_state["remaining_capacity:bar_seats"] >= 0


# ===========================================================================
# Scenario 15: Ultimatum Game (B5 Fairness + K10 Protocol FSM)
# ===========================================================================


def test_s15_ultimatum_game_fairness_k10() -> None:
    """B5 Fairness + K10 Ultimatum FSM: fair offer accepted (settled); greedy offer rejected!"""

    def _ultimatum_world(proposer_share: int, responder_share: int) -> dict[str, Any]:
        return _base_world(
            world_id=f"s15_ultimatum_{proposer_share}_{responder_share}",
            population={
                "mode": "exact_quota_stratified",
                "total_agents": 2,
                "roles": {
                    "proposer": {"role_id": "proposer", "quota": 1},
                    "responder": {"role_id": "responder", "quota": 1},
                },
                "strata": [
                    {"name": "prop", "role": "proposer", "prefix": "p", "weight": 1},
                    {"name": "resp", "role": "responder", "prefix": "r", "weight": 1},
                ],
                "default_ledgers": {"cash": 0},
            },
            resources={
                "cash": {
                    "name": "cash",
                    "asset": "cash",
                    "kind": "CONSERVED",
                    "unit": "cash",
                    "initial_balances": {"@pot": 100},
                }
            },
            intents={
                "bargain": {"allowed_roles": ["proposer", "responder"]},
                "noop": {"allowed_roles": ["proposer", "responder"]},
            },
            decisions={
                "prop_dec": {
                    "decision_id": "prop_dec",
                    "role": "proposer",
                    "allowed_intents": ["bargain", "noop"],
                    "action_space": {
                        "generator": "static_list",
                        "candidates": [
                            {
                                "action_id": "send_offer",
                                "intent_type": "bargain",
                                "payload": {
                                    "action": "OFFER",
                                    "negotiation_id": "ult_1",
                                    "responder": "r_0000",
                                    "pot_size": 100,
                                    "proposer_share": proposer_share,
                                    "responder_share": responder_share,
                                },
                                "features": {"offer_score": 10.0, "wait_score": 0.0},
                            },
                            {
                                "action_id": "wait",
                                "intent_type": "noop",
                                "payload": {},
                                "features": {"offer_score": 0.0, "wait_score": 10.0},
                            },
                        ],
                    },
                    "strategy": {
                        "op": "std.combine.regime_switch@1",
                        "branches": [
                            {
                                "name": "propose_t0",
                                "guard": "tick == 0",
                                "strategy": {
                                    "op": "std.choice.argmax@1",
                                    "input": {"op": "std.value.additive@1", "terms": [{"feature": "offer_score", "weight": 1.0}]},
                                },
                            }
                        ],
                        "default": {
                            "name": "idle",
                            "strategy": {
                                "op": "std.choice.argmax@1",
                                "input": {"op": "std.value.additive@1", "terms": [{"feature": "wait_score", "weight": 1.0}]},
                            },
                        },
                    },
                },
                "resp_fairness": {
                    "decision_id": "resp_fairness",
                    "role": "responder",
                    "allowed_intents": ["bargain", "noop"],
                    "action_space": {
                        "generator": "static_list",
                        "candidates": [
                            {
                                "action_id": "accept_offer",
                                "intent_type": "bargain",
                                "payload": {"action": "ACCEPT", "negotiation_id": "ult_1"},
                                "features": {"own_payoff": float(responder_share), "peer_payoff": float(proposer_share), "wait_score": 0.0},
                            },
                            {
                                "action_id": "reject_offer",
                                "intent_type": "bargain",
                                "payload": {"action": "REJECT", "negotiation_id": "ult_1"},
                                "features": {"own_payoff": 0.0, "peer_payoff": 0.0, "wait_score": 0.0},
                            },
                            {
                                "action_id": "wait_t0",
                                "intent_type": "noop",
                                "payload": {},
                                "features": {"own_payoff": -1000.0, "peer_payoff": 0.0, "wait_score": 10.0},
                            },
                        ],
                    },
                    "strategy": {
                        "op": "std.combine.regime_switch@1",
                        "branches": [
                            {
                                "name": "respond_t1",
                                "guard": "tick == 1",
                                "strategy": {
                                    "op": "preset.fairness_reciprocity@1",
                                    "alpha": 1.5,
                                    "beta": 0.3,
                                    "inequity_weight": 1.0,
                                    "reciprocity_blend_weight": 0.0,
                                    "choice": "argmax",
                                },
                            }
                        ],
                        "default": {
                            "name": "idle",
                            "strategy": {
                                "op": "std.choice.argmax@1",
                                "input": {"op": "std.value.additive@1", "terms": [{"feature": "wait_score", "weight": 1.0}]},
                            },
                        },
                    },
                },
            },
            institutions={
                "ult": {
                    "institution_id": "ult",
                    "kernel": "std.protocol.bargain@1",
                    "intent_types": ["bargain"],
                    "resource_scope": ["cash"],
                    "params": {"institution_id": "ult", "protocol_mode": "ultimatum", "pot_account": "@pot"},
                }
            },
            total_ticks=2,
        )

    # Fair offer (55, 45): B5 Fehr-Schmidt utility = 45 - 1.5*(55-45) = +30 > 0 -> ACCEPT!
    _, res_fair = _run_pure_json(_ultimatum_world(55, 45), ticks=2)
    bal_fair = res_fair.final_snapshot.ledger_balances["cash"]
    assert bal_fair["p_0000"] == 55
    assert bal_fair["r_0000"] == 45
    assert bal_fair["@pot"] == 0

    # Greedy offer (90, 10): B5 Fehr-Schmidt utility = 10 - 1.5*(90-10) = -110 < 0 -> REJECT!
    _, res_greedy = _run_pure_json(_ultimatum_world(90, 10), ticks=2)
    bal_greedy = res_greedy.final_snapshot.ledger_balances["cash"]
    assert bal_greedy["p_0000"] == 0
    assert bal_greedy["r_0000"] == 0
    assert bal_greedy["@pot"] == 100


# ===========================================================================
# Scenario 16: Rubinstein Alternating-Offer Wage Bargaining (B9 + K10)
# ===========================================================================


def test_s16_rubinstein_alternating_offer_wage_bargaining() -> None:
    """B9 Hyperbolic Discount + K10 Rubinstein multi-round alternating offers (3 ticks)."""
    spec = _base_world(
        world_id="s16_rubinstein_wage_bargaining",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 2,
            "roles": {
                "employer": {"role_id": "employer", "quota": 1},
                "worker": {"role_id": "worker", "quota": 1},
            },
            "strata": [
                {"name": "emp", "role": "employer", "prefix": "emp", "weight": 1},
                {"name": "wrk", "role": "worker", "prefix": "wrk", "weight": 1},
            ],
            "default_ledgers": {"cash": 0},
        },
        resources={
            "cash": {"name": "cash", "asset": "cash", "kind": "CONSERVED", "unit": "cash", "initial_balances": {"@pot": 100}}
        },
        intents={
            "bargain": {"allowed_roles": ["employer", "worker"]},
            "noop": {"allowed_roles": ["employer", "worker"]},
        },
        decisions={
            "employer_b9": {
                "decision_id": "employer_b9",
                "role": "employer",
                "allowed_intents": ["bargain", "noop"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "open_75_25",
                            "intent_type": "bargain",
                            "payload": {
                                "action": "OFFER",
                                "negotiation_id": "wage_1",
                                "responder": "wrk_0000",
                                "pot_size": 100,
                                "proposer_share": 75,
                                "responder_share": 25,
                            },
                            "outcome_stream": [0.0, 0.0],
                            "features": {"t0_score": 10.0, "idle_score": 0.0},
                        },
                        {
                            "action_id": "accept_counter",
                            "intent_type": "bargain",
                            "payload": {"action": "ACCEPT", "negotiation_id": "wage_1"},
                            "outcome_stream": [55.0, 0.0],
                            "features": {"t0_score": 0.0, "idle_score": 0.0},
                        },
                        {
                            "action_id": "delay_more",
                            "intent_type": "bargain",
                            "payload": {"action": "COUNTEROFFER", "negotiation_id": "wage_1", "proposer_share": 65, "responder_share": 35},
                            "outcome_stream": [0.0, 65.0],
                            "features": {"t0_score": 0.0, "idle_score": 0.0},
                        },
                        {
                            "action_id": "emp_wait",
                            "intent_type": "noop",
                            "payload": {},
                            "outcome_stream": [-100.0, 0.0],
                            "features": {"t0_score": 0.0, "idle_score": 10.0},
                        },
                    ],
                },
                "strategy": {
                    "op": "std.combine.regime_switch@1",
                    "branches": [
                        {
                            "name": "round_0_offer",
                            "guard": "tick == 0",
                            "strategy": {
                                "op": "std.choice.argmax@1",
                                "input": {"op": "std.value.additive@1", "terms": [{"feature": "t0_score", "weight": 1.0}]},
                            },
                        },
                        {
                            "name": "round_2_b9_decide",
                            "guard": "tick == 2",
                            # B9 present bias (beta=0.7, delta=0.9): 55 now > 0.7*0.9*65 = 40.95 -> ACCEPT!
                            "strategy": {"op": "preset.hyperbolic_discount@1", "beta": 0.7, "delta": 0.9, "choice": "argmax"},
                        },
                    ],
                    "default": {
                        "name": "idle",
                        "strategy": {
                            "op": "std.choice.argmax@1",
                            "input": {"op": "std.value.additive@1", "terms": [{"feature": "idle_score", "weight": 1.0}]},
                        },
                    },
                },
            },
            "worker_b9": {
                "decision_id": "worker_b9",
                "role": "worker",
                "allowed_intents": ["bargain", "noop"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "accept_25",
                            "intent_type": "bargain",
                            "payload": {"action": "ACCEPT", "negotiation_id": "wage_1"},
                            "outcome_stream": [25.0, 0.0],
                            "features": {"idle_score": 0.0},
                        },
                        {
                            "action_id": "counter_45",
                            "intent_type": "bargain",
                            "payload": {"action": "COUNTEROFFER", "negotiation_id": "wage_1", "proposer_share": 55, "responder_share": 45},
                            "outcome_stream": [0.0, 45.0],
                            "features": {"idle_score": 0.0},
                        },
                        {
                            "action_id": "wrk_wait",
                            "intent_type": "noop",
                            "payload": {},
                            "outcome_stream": [-100.0, 0.0],
                            "features": {"idle_score": 10.0},
                        },
                    ],
                },
                "strategy": {
                    "op": "std.combine.regime_switch@1",
                    "branches": [
                        {
                            "name": "round_1_b9_counter",
                            "guard": "tick == 1",
                            # Worker patient enough (beta=0.8, delta=0.95): 0.8*0.95*45 = 34.2 > 25 -> COUNTEROFFER!
                            "strategy": {"op": "preset.hyperbolic_discount@1", "beta": 0.8, "delta": 0.95, "choice": "argmax"},
                        }
                    ],
                    "default": {
                        "name": "idle",
                        "strategy": {
                            "op": "std.choice.argmax@1",
                            "input": {"op": "std.value.additive@1", "terms": [{"feature": "idle_score", "weight": 1.0}]},
                        },
                    },
                },
            },
        },
        institutions={
            "rubinstein": {
                "institution_id": "rubinstein",
                "kernel": "std.protocol.bargain@1",
                "intent_types": ["bargain"],
                "resource_scope": ["cash"],
                "params": {"institution_id": "rubinstein", "protocol_mode": "bilateral_bargain", "max_rounds": 5, "pot_account": "@pot"},
            }
        },
        total_ticks=3,
    )

    _, res = _run_pure_json(spec, ticks=3)
    bal = res.final_snapshot.ledger_balances["cash"]
    assert bal["emp_0000"] == 55
    assert bal["wrk_0000"] == 45
    assert bal["@pot"] == 0


# ===========================================================================
# Scenario 17: Vickrey Second-Price & Reverse Procurement Auction (B10 + K9)
# ===========================================================================


def test_s17_vickrey_and_government_reverse_procurement_auction() -> None:
    """B10 Level-k + K9 Sealed-Bid Auction: BOTH forward Vickrey AND reverse procurement."""
    # 1. Forward Vickrey second-price auction
    fwd_spec = _base_world(
        world_id="s17_vickrey_forward",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 2,
            "roles": {
                "high_val_bidder": {"role_id": "high_val_bidder", "quota": 1},
                "mid_val_bidder": {"role_id": "mid_val_bidder", "quota": 1},
            },
            "strata": [
                {"name": "hi", "role": "high_val_bidder", "prefix": "hb", "weight": 1},
                {"name": "mid", "role": "mid_val_bidder", "prefix": "mb", "weight": 1},
            ],
            "default_ledgers": {"cash": 1_000, "item": 0},
        },
        resources={
            "cash": {"name": "cash", "asset": "cash", "kind": "CONSERVED", "unit": "cash", "initial_balances": {"@seller": 0}},
            "item": {"name": "item", "asset": "item", "kind": "CONSERVED", "unit": "item", "initial_balances": {"@seller": 1}},
        },
        intents={"submit_bid": {"allowed_roles": ["high_val_bidder", "mid_val_bidder"]}},
        decisions={
            "hb_l2": {
                "decision_id": "hb_l2",
                "role": "high_val_bidder",
                "allowed_intents": ["submit_bid"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "bid_420", "intent_type": "submit_bid", "payload": {"bid": 420}},
                        {"action_id": "bid_200", "intent_type": "submit_bid", "payload": {"bid": 200}},
                    ],
                },
                "strategy": {
                    "op": "preset.level_k@1",
                    "level": 2,
                    "choice": "argmax",
                    "payoff_matrix": {"bid_420": {"bid_420": 5.0, "bid_200": 12.0}, "bid_200": {"bid_420": 0.0, "bid_200": 4.0}},
                },
            },
            "mb_l1": {
                "decision_id": "mb_l1",
                "role": "mid_val_bidder",
                "allowed_intents": ["submit_bid"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "bid_310", "intent_type": "submit_bid", "payload": {"bid": 310}},
                        {"action_id": "bid_150", "intent_type": "submit_bid", "payload": {"bid": 150}},
                    ],
                },
                "strategy": {
                    "op": "preset.level_k@1",
                    "level": 1,
                    "choice": "argmax",
                    "payoff_matrix": {"bid_310": {"bid_310": 4.0, "bid_150": 9.0}, "bid_150": {"bid_310": 0.0, "bid_150": 3.0}},
                },
            },
        },
        institutions={
            "vickrey": {
                "institution_id": "vickrey",
                "kernel": "std.auction.sealed_bid@1",
                "intent_types": ["submit_bid"],
                "resource_scope": ["cash", "item"],
                "params": {
                    "auction_id": "spectrum_lot",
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
        total_ticks=1,
    )
    _, res_fwd = _run_pure_json(fwd_spec, ticks=1)
    assert res_fwd.final_snapshot.ledger_balances["cash"]["hb_0000"] == 690  # Pays 2nd price 310!
    assert res_fwd.final_snapshot.ledger_balances["cash"]["@seller"] == 310
    assert res_fwd.final_snapshot.ledger_balances["item"]["hb_0000"] == 1

    # 2. Government reverse procurement auction
    rev_spec = _base_world(
        world_id="s17_gov_reverse_procurement",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 2,
            "roles": {
                "lean_vendor": {"role_id": "lean_vendor", "quota": 1},
                "std_vendor": {"role_id": "std_vendor", "quota": 1},
            },
            "strata": [
                {"name": "lean", "role": "lean_vendor", "prefix": "lv", "weight": 1},
                {"name": "std", "role": "std_vendor", "prefix": "sv", "weight": 1},
            ],
            "default_ledgers": {"cash": 0},
        },
        resources={
            "cash": {"name": "cash", "asset": "cash", "kind": "CONSERVED", "unit": "cash", "initial_balances": {"@buyer": 1_000}}
        },
        intents={"submit_ask": {"allowed_roles": ["lean_vendor", "std_vendor"]}},
        decisions={
            "lv_l2": {
                "decision_id": "lv_l2",
                "role": "lean_vendor",
                "allowed_intents": ["submit_ask"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "ask_260", "intent_type": "submit_ask", "payload": {"ask": 260}},
                        {"action_id": "ask_450", "intent_type": "submit_ask", "payload": {"ask": 450}},
                    ],
                },
                "strategy": {
                    "op": "preset.level_k@1",
                    "level": 2,
                    "choice": "argmax",
                    "payoff_matrix": {"ask_260": {"ask_260": 5.0, "ask_450": 11.0}, "ask_450": {"ask_260": 0.0, "ask_450": 3.0}},
                },
            },
            "sv_l1": {
                "decision_id": "sv_l1",
                "role": "std_vendor",
                "allowed_intents": ["submit_ask"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "ask_340", "intent_type": "submit_ask", "payload": {"ask": 340}},
                        {"action_id": "ask_490", "intent_type": "submit_ask", "payload": {"ask": 490}},
                    ],
                },
                "strategy": {
                    "op": "preset.level_k@1",
                    "level": 1,
                    "choice": "argmax",
                    "payoff_matrix": {"ask_340": {"ask_340": 4.0, "ask_490": 9.0}, "ask_490": {"ask_340": 0.0, "ask_490": 2.0}},
                },
            },
        },
        institutions={
            "gov_rfp": {
                "institution_id": "gov_rfp",
                "kernel": "std.auction.sealed_bid@1",
                "intent_types": ["submit_ask"],
                "resource_scope": ["cash"],
                "params": {
                    "auction_id": "bridge_rfp",
                    "direction": "reverse",
                    "payment_rule": "second_price",
                    "reserve_price": 500,
                    "buyer_account": "@buyer",
                    "cash_asset": "cash",
                },
            }
        },
        total_ticks=1,
    )
    _, res_rev = _run_pure_json(rev_spec, ticks=1)
    assert res_rev.final_snapshot.ledger_balances["cash"]["lv_0000"] == 340
    assert res_rev.final_snapshot.ledger_balances["cash"]["@buyer"] == 660


# ===========================================================================
# Scenario 18: E-Commerce Escrow Dispute & Merchant Reputation EMA (B6 + K10 + Rep Macro)
# ===========================================================================


def test_s18_ecommerce_escrow_dispute_and_reputation_ema() -> None:
    """B6 EWA + K10 Escrow (CREATE->DISPUTE->ARBITRATE_REFUND) + macro.reputation_ema_decay@1."""
    spec = _base_world(
        world_id="s18_ecommerce_escrow_rep",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 3,
            "roles": {
                "buyer": {"role_id": "buyer", "quota": 1},
                "merchant": {"role_id": "merchant", "quota": 1},
                "arbitrator": {"role_id": "arbitrator", "quota": 1},
            },
            "strata": [
                {"name": "buy", "role": "buyer", "prefix": "buy", "weight": 1, "attributes": {"reputation_bp": 8000}},
                {"name": "mer", "role": "merchant", "prefix": "mer", "weight": 1, "attributes": {"reputation_bp": 8000}},
                {"name": "arb", "role": "arbitrator", "prefix": "arb", "weight": 1, "attributes": {"reputation_bp": 9000}},
            ],
            "default_ledgers": {"cash": 500},
        },
        intents={
            "escrow_op": {"allowed_roles": ["buyer", "merchant", "arbitrator"]},
            "endorse": {"allowed_roles": ["buyer", "merchant"]},
            "noop": {"allowed_roles": ["buyer", "merchant", "arbitrator"]},
        },
        decisions={
            "buyer_dec": {
                "decision_id": "buyer_dec",
                "role": "buyer",
                "allowed_intents": ["escrow_op", "endorse", "noop"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "create_order",
                            "intent_type": "escrow_op",
                            "payload": {"action": "CREATE_ESCROW", "negotiation_id": "ord_1", "seller": "mer_0000", "amount": 300, "arbitrator": "arb_0000"},
                            "features": {"t0": 10.0, "t1": 0.0, "rate": 0.0},
                        },
                        {
                            "action_id": "open_dispute",
                            "intent_type": "escrow_op",
                            "payload": {"action": "DISPUTE", "negotiation_id": "ord_1"},
                            "features": {"t0": 0.0, "t1": 10.0, "rate": 0.0},
                        },
                        {
                            "action_id": "rate_bad",
                            "intent_type": "endorse",
                            "payload": {"target_id": "mer_0000", "score_bp": 2000},
                            "features": {"t0": 0.0, "t1": 0.0, "rate": 10.0},
                        },
                    ],
                },
                "strategy": {
                    "op": "std.combine.regime_switch@1",
                    "branches": [
                        {
                            "name": "t0_create",
                            "guard": "tick == 0",
                            "strategy": {"op": "std.choice.argmax@1", "input": {"op": "std.value.additive@1", "terms": [{"feature": "t0", "weight": 1.0}]}},
                        },
                        {
                            "name": "t1_dispute",
                            "guard": "tick == 1",
                            "strategy": {"op": "std.choice.argmax@1", "input": {"op": "std.value.additive@1", "terms": [{"feature": "t1", "weight": 1.0}]}},
                        },
                    ],
                    "default": {
                        "name": "t2_rate",
                        "strategy": {"op": "std.choice.argmax@1", "input": {"op": "std.value.additive@1", "terms": [{"feature": "rate", "weight": 1.0}]}},
                    },
                },
            },
            "merchant_ewa": {
                "decision_id": "merchant_ewa",
                "role": "merchant",
                "allowed_intents": ["endorse", "noop"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "rate_buyer_high", "intent_type": "endorse", "payload": {"target_id": "buy_0000", "score_bp": 9000}},
                        {"action_id": "rate_buyer_mid", "intent_type": "endorse", "payload": {"target_id": "buy_0000", "score_bp": 6000}},
                    ],
                },
                "strategy": {"op": "preset.ewa_learning@1", "rho": 0.85, "phi": 0.9, "temperature": 0.5},
                "feedback": {"reward_expr": "10.0 if feedback.successful else 0.0"},
            },
            "arb_dec": {
                "decision_id": "arb_dec",
                "role": "arbitrator",
                "allowed_intents": ["escrow_op", "noop"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "refund_buyer",
                            "intent_type": "escrow_op",
                            "payload": {"action": "ARBITRATE_REFUND", "negotiation_id": "ord_1"},
                            "features": {"t2": 10.0, "idle": 0.0},
                        },
                        {
                            "action_id": "arb_idle",
                            "intent_type": "noop",
                            "payload": {},
                            "features": {"t2": 0.0, "idle": 10.0},
                        },
                    ],
                },
                "strategy": {
                    "op": "std.combine.regime_switch@1",
                    "branches": [
                        {
                            "name": "t2_refund",
                            "guard": "tick == 2",
                            "strategy": {"op": "std.choice.argmax@1", "input": {"op": "std.value.additive@1", "terms": [{"feature": "t2", "weight": 1.0}]}},
                        }
                    ],
                    "default": {
                        "name": "idle",
                        "strategy": {"op": "std.choice.argmax@1", "input": {"op": "std.value.additive@1", "terms": [{"feature": "idle", "weight": 1.0}]}},
                    },
                },
            },
        },
        institutions={
            "escrow": {
                "institution_id": "escrow",
                "kernel": "std.protocol.bargain@1",
                "intent_types": ["escrow_op"],
                "order": 1,
                "resource_scope": ["cash"],
                "params": {"institution_id": "escrow", "protocol_mode": "escrow_contract", "default_arbitrator": "arb_0000"},
            },
            "reputation": {
                "institution_id": "reputation",
                "macro": "macro.reputation_ema_decay@1",
                "order": 2,
                "params": {"alpha_bp": 2500, "decay_bp": 500, "baseline_bp": 5000, "no_feedback": "decay_to_baseline"},
            },
        },
        total_ticks=3,
    )

    eng, res = _run_pure_json(spec, ticks=3)
    bal = res.final_snapshot.ledger_balances["cash"]
    # Buyer got full 300 refund from @escrow; merchant reputation dropped sharply via EMA!
    assert bal["buy_0000"] == 500
    assert bal["@escrow"] == 0
    assert bal["mer_0000"] == 500
    assert res.final_snapshot.agent_attrs["mer_0000"]["reputation_bp"] < 7000
    assert len(eng.behavior_memory.states_for("mer_0000", "merchant_ewa")) == 1


# ===========================================================================
# Scenario 19: Rumor Complex Contagion & Official Debunk (B11 + B7 + K8)
# ===========================================================================


def test_s19_rumor_complex_contagion_and_official_debunk() -> None:
    """B11 Bayesian + B7 Bounded Confidence + K8 rumor contagion + tick-1 official debunk."""
    spec = _base_world(
        world_id="s19_rumor_debunk",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 4,
            "roles": {
                "fact_checker": {"role_id": "fact_checker", "quota": 2},
                "rumor_reader": {"role_id": "rumor_reader", "quota": 2},
            },
            "strata": [
                {"name": "fc", "role": "fact_checker", "prefix": "fc", "weight": 2, "attributes": {"believes_rumor": False}},
                {"name": "rr", "role": "rumor_reader", "prefix": "rr", "weight": 2, "attributes": {"believes_rumor": False}},
            ],
        },
        communication={
            "layers": {
                "official_broadcast": {
                    "layer_id": "official_broadcast",
                    "generator": "broadcast",
                    "directed": True,
                    "params": {"delay_ticks": 0, "p_del_bp": 10_000},
                }
            }
        },
        public_state={"signal": "rumor_viral"},
        intents={
            "share_rumor": {"allowed_roles": ["fact_checker", "rumor_reader"]},
            "debunk_post": {"allowed_roles": ["fact_checker", "rumor_reader"]},
        },
        decisions={
            "fc_bayesian": {
                "decision_id": "fc_bayesian",
                "role": "fact_checker",
                "allowed_intents": ["share_rumor", "debunk_post"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "amplify_rumor",
                            "intent_type": "share_rumor",
                            "payload": {"action": "ACTIVATE"},
                            "features": {"payoff_by_state": {"rumor_true": 10.0, "rumor_false": -10.0}},
                        },
                        {
                            "action_id": "post_debunk",
                            "intent_type": "debunk_post",
                            "payload": {},
                            "features": {"payoff_by_state": {"rumor_true": -5.0, "rumor_false": 10.0}},
                        },
                    ],
                },
                "strategy": {
                    "op": "preset.bayesian_updater@1",
                    "prior": {"rumor_true": 0.5, "rumor_false": 0.5},
                    "likelihoods": {
                        "rumor_true": {"rumor_viral": 0.75, "official_debunk": 0.05},
                        "rumor_false": {"rumor_viral": 0.25, "official_debunk": 0.95},
                    },
                    "signal_expr": "public.signal",
                    "choice": "argmax",
                },
            },
            "rr_b7": {
                "decision_id": "rr_b7",
                "role": "rumor_reader",
                "allowed_intents": ["share_rumor", "debunk_post"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "spread_rumor", "intent_type": "share_rumor", "payload": {"action": "ACTIVATE"}, "features": {"stance": 0.8}},
                        {"action_id": "accept_debunk", "intent_type": "debunk_post", "payload": {}, "features": {"stance": 0.2}},
                    ],
                },
                "strategy": {
                    "op": "preset.attitude_dissonance@1",
                    "initial_belief": 0.65,
                    "dissonance_weight": 2.0,
                    "epsilon": 0.6,
                    "mu": 0.6,
                    "choice": "argmax",
                },
            },
        },
        institutions={
            "rumor_flow": {
                "institution_id": "rumor_flow",
                "kernel": "std.flow.contagion@1",
                "intent_types": ["share_rumor"],
                "resource_scope": [],
                "params": {
                    "mode": "complex_contagion",
                    "state_field": "believes_rumor",
                    "rule": "ABS_ONLY",
                    "default_abs_thresh": 2,
                    "in_edges": {"rr_0000": [["fc_0000", 10000], ["fc_0001", 10000]]},
                },
            }
        },
        events=[
            {
                "event_id": "official_debunk_patch",
                "kind": "emit",
                "tick": 1,
                "target_phase": 0,
                "topic": "public_patch",
                "payload": {"public_state": {"signal": "official_debunk"}},
            },
            {
                "event_id": "official_debunk_msg",
                "kind": "emit",
                "tick": 1,
                "target_phase": 1,
                "topic": "broadcast",
                "payload": {
                    "sender_id": "@regulator",
                    "layer_id": "official_broadcast",
                    "msg_topic": "debunk",
                    "stance_bp": 1000,
                    "urgency_bp": 9500,
                },
            },
        ],
        total_ticks=3,
    )

    eng, res = _run_pure_json(spec, ticks=3)
    fc_recs = [r for r in res.oracle_tape.records if r.agent_id == "fc_0000"]
    # Tick 0 viral rumor -> amplify_rumor; Tick 1 & 2 official_debunk flips Bayesian posterior -> post_debunk!
    assert fc_recs[0].selected_action_id == "amplify_rumor"
    assert fc_recs[1].selected_action_id == "post_debunk"
    assert fc_recs[2].selected_action_id == "post_debunk"
    # B7 bounded confidence reader received official broadcast (belief=0.1) and shifted belief downward!
    rr_st = eng.behavior_memory.states_for("rr_0000", "rr_b7")[0]
    assert rr_st.slots["belief"] < 0.65


# ===========================================================================
# Scenario 20: Dual-System Escalation + Domain Renaming + Chinese Comment Invariance
# ===========================================================================


def test_s20_dual_system_escalation_domain_renaming_and_comment_invariance() -> None:
    """dual_system_switch (B3->B10) + habit_inertia + live Domain Renaming + Chinese comment invariance."""
    # Part A: Dual-System Escalation (B3 Satisficing System 1 -> B10 Level-k System 2) + habit_inertia
    ds_spec = _base_world(
        world_id="s20_dual_system_b3_to_b10",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 2,
            "roles": {"actor": {"role_id": "actor", "quota": 2}},
            "strata": [{"name": "actor", "role": "actor", "prefix": "ac", "weight": 2}],
        },
        public_state={"stakes": 10},
        intents={"choose_move": {"allowed_roles": ["actor"]}},
        decisions={
            "dual_b3_b10": {
                "decision_id": "dual_b3_b10",
                "role": "actor",
                "allowed_intents": ["choose_move"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "routine_a", "intent_type": "choose_move", "payload": {"qty": 1}, "features": {"utility": 6.0}},
                        {"action_id": "strategic_b", "intent_type": "choose_move", "payload": {"qty": 1}, "features": {"utility": 4.0}},
                    ],
                },
                "strategy": {
                    "op": "std.choice.habit_inertia@1",
                    "node_id": "habit_layer",
                    "inertia": 0.2,
                    "memory_mode": "last_admitted",
                    "input": {
                        "op": "std.combine.dual_system_switch@1",
                        "trigger_expr": "public.stakes >= 50",
                        "system_1": {
                            "op": "preset.satisficing@1",
                            "search_order": "declared",
                            "initial_aspiration": 5.0,
                            "adaptive": True,
                        },
                        "system_2": {
                            "op": "preset.level_k@1",
                            "level": 2,
                            "choice": "argmax",
                            "payoff_matrix": {
                                "routine_a": {"routine_a": 1.0, "strategic_b": 2.0},
                                "strategic_b": {"routine_a": 9.0, "strategic_b": 8.0},
                            },
                        },
                    },
                },
                "learning": [{"op": "std.learn.habit_update@1", "target_node_id": "habit_layer", "memory_mode": "all"}],
                "feedback": {"reward_expr": "5.0 if feedback.successful else 0.0"},
            }
        },
        institutions={
            "slot_pool": {
                "institution_id": "slot_pool",
                "kernel": "std.allocate.capacity@1",
                "intent_types": ["choose_move"],
                "resource_scope": [],
                "params": {"resource_id": "slots", "capacity": 2, "method": "fifo"},
            }
        },
        events=[
            {
                "event_id": "stakes_spike_t1",
                "kind": "emit",
                "tick": 1,
                "target_phase": 0,
                "topic": "public_patch",
                "payload": {"public_state": {"stakes": 90}},
            }
        ],
        total_ticks=2,
    )

    eng_ds, res_ds = _run_pure_json(ds_spec, ticks=2)
    ac0_recs = [r for r in res_ds.oracle_tape.records if r.agent_id == "ac_0000"]
    # Tick 0 (stakes=10): System 1 (B3 Satisficing) picks routine_a; Tick 1 (stakes=90): escalates to System 2 (B10)!
    assert ac0_recs[0].selected_action_id == "routine_a"
    assert ac0_recs[0].attribution is not None
    assert ac0_recs[0].attribution["cognitive_mode"] == "system_1"
    assert ac0_recs[1].attribution is not None
    assert ac0_recs[1].attribution["cognitive_mode"] == "system_2"
    assert ac0_recs[1].action_distribution["strategic_b"] >= 0.79  # 0.8 * 1.0 (B10) + 0.2 * 0.0 (habit)
    assert eng_ds.behavior_memory.get("ac_0000", "dual_b3_b10", "habit_layer") is not None

    # Part B: End-to-End Live Domain Renaming Invariance on ReferenceEngine
    def _make_renamable_world(
        *,
        world_id: str,
        role_hi: str,
        role_lo: str,
        intent_name: str,
        decision_hi: str,
        decision_lo: str,
        inst_name: str,
        act_lo: str,
        act_hi: str,
    ) -> dict[str, Any]:
        return _base_world(
            world_id=world_id,
            population={
                "mode": "exact_quota_stratified",
                "total_agents": 2,
                "roles": {
                    role_hi: {"role_id": role_hi, "quota": 1},
                    role_lo: {"role_id": role_lo, "quota": 1},
                },
                "strata": [
                    {"name": role_hi, "role": role_hi, "prefix": "ag_hi", "weight": 1},
                    {"name": role_lo, "role": role_lo, "prefix": "ag_lo", "weight": 1},
                ],
                "default_ledgers": {"cash": 1_000},
            },
            resources={
                "cash": {"name": "cash", "asset": "cash", "kind": "CONSERVED", "unit": "cash", "initial_balances": {"@seller": 0}}
            },
            intents={intent_name: {"allowed_roles": [role_hi, role_lo]}},
            decisions={
                decision_hi: {
                    "decision_id": decision_hi,
                    "role": role_hi,
                    "allowed_intents": [intent_name],
                    "action_space": {
                        "generator": "static_list",
                        "candidates": [
                            {
                                "action_id": act_lo,
                                "intent_type": intent_name,
                                "payload": {"bid": 120},
                                "outcomes": [{"prob": 1.0, "payoff": 10.0}],
                            },
                            {
                                "action_id": act_hi,
                                "intent_type": intent_name,
                                "payload": {"bid": 260},
                                "outcomes": [{"prob": 0.6, "payoff": 40.0}, {"prob": 0.4, "payoff": -5.0}],
                            },
                        ],
                    },
                    "strategy": {"op": "preset.prospect_theory@1", "loss_aversion": 2.25, "choice": "argmax"},
                },
                decision_lo: {
                    "decision_id": decision_lo,
                    "role": role_lo,
                    "allowed_intents": [intent_name],
                    "action_space": {
                        "generator": "static_list",
                        "candidates": [
                            {
                                "action_id": act_lo,
                                "intent_type": intent_name,
                                "payload": {"bid": 150},
                                "outcomes": [{"prob": 1.0, "payoff": 15.0}],
                            },
                            {
                                "action_id": act_hi,
                                "intent_type": intent_name,
                                "payload": {"bid": 260},
                                "outcomes": [{"prob": 0.5, "payoff": 40.0}, {"prob": 0.5, "payoff": -40.0}],
                            },
                        ],
                    },
                    "strategy": {"op": "preset.prospect_theory@1", "loss_aversion": 2.25, "choice": "argmax"},
                },
            },
            institutions={
                inst_name: {
                    "institution_id": inst_name,
                    "kernel": "std.auction.sealed_bid@1",
                    "intent_types": [intent_name],
                    "resource_scope": ["cash"],
                    "params": {
                        "auction_id": "lot_z",
                        "direction": "forward",
                        "payment_rule": "second_price",
                        "reserve_price": 50,
                        "seller_account": "@seller",
                        "cash_asset": "cash",
                    },
                }
            },
            total_ticks=2,
        )

    spec_orig = _make_renamable_world(
        world_id="domain_finance_auction",
        role_hi="bull_trader",
        role_lo="cautious_trader",
        intent_name="submit_bid",
        decision_hi="bull_bid_strategy",
        decision_lo="cautious_bid_strategy",
        inst_name="auction_house",
        act_lo="bid_low",
        act_hi="bid_high",
    )
    spec_renamed = _make_renamable_world(
        world_id="domain_abstract_z99",
        role_hi="role_03",
        role_lo="role_07",
        intent_name="verb_17",
        decision_hi="dec_alpha",
        decision_lo="dec_beta",
        inst_name="inst_omega",
        act_lo="act_01",
        act_hi="act_02",
    )
    _, res_orig = _run_pure_json(spec_orig, ticks=2)
    _, res_renamed = _run_pure_json(spec_renamed, ticks=2)

    # Exact structural invariance: identical cash balances & identical candidate index selection!
    assert res_orig.final_snapshot.ledger_balances == res_renamed.final_snapshot.ledger_balances
    assert res_orig.final_snapshot.ledger_balances["cash"]["@seller"] == 300  # 2 ticks * 150 second-price!
    map_orig = {"bid_low": 0, "bid_high": 1}
    map_ren = {"act_01": 0, "act_02": 1}
    assert [map_orig[r.selected_action_id] for r in res_orig.oracle_tape.records] == [
        map_ren[r.selected_action_id] for r in res_renamed.oracle_tape.records
    ]

    # Part C: Chinese _section_* / _comment* / $comment Zero-Impact Invariance
    spec_annotated = copy.deepcopy(spec_orig)
    spec_annotated["_section_01_meta"] = "=== 模块一：世界元数据与实验种子 ==="
    spec_annotated["$comment"] = "本文件用于验证中文注释对 ir_digest 与运行轨迹零影响"
    spec_annotated["population"]["_comment_zh"] = "2 名异质化竞拍者，采用纯声明式 CPT 策略"
    spec_annotated["decisions"]["bull_bid_strategy"]["_section_behavior"] = "=== 行为策略：B2 前景理论 ==="
    spec_annotated["institutions"]["auction_house"]["$comment"] = "K9 密封二价拍卖机制"

    cw_clean = compile_world(spec_orig)
    cw_annot = compile_world(spec_annotated)
    assert cw_annot.ir_digest == cw_clean.ir_digest

    res_annot = ReferenceEngine(cw_annot).run(ticks=2)
    assert res_annot.invariant_violations == []
    assert res_annot.merkle_root == res_orig.merkle_root
