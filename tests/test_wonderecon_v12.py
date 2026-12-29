"""Comprehensive verification suite for SocietyIR v1.2 & WonderEcon macroeconomy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from societyir.compiler.validator import compile_world
from societyir.experiment.random_streams import AddressedRNG
from societyir.kernels import (
    BalanceSheetKernel,
    CrossSectionAggregateKernel,
    PostedOfferKernel,
    UniformCallAuctionKernel,
)
from societyir.kernels.protocol import FrozenView, ResourceEnvelope
from societyir.schema.expr_dsl import SafeExprError, SafeExprEvaluator
from societyir.schema.types import Intent
from societyir.semantics.engine import ReferenceEngine
from societyir.semantics.ledger import FixedPointLedger


WONDERECON_PATH = (
    Path(__file__).resolve().parent.parent
    / "societyir"
    / "benchmarks"
    / "wonderecon_macroeconomy.societyir.json"
)


def _load_wonderecon_spec() -> dict[str, Any]:
    with WONDERECON_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def test_expr_dsl_ceil_div_exact_and_safe() -> None:
    ev = SafeExprEvaluator()
    assert ev.evaluate("ceil_div(0, 3)") == 0
    assert ev.evaluate("ceil_div(4, 2)") == 2
    assert ev.evaluate("ceil_div(5, 2)") == 3
    assert ev.evaluate("ceil_div(-5, 2)") == -2
    assert ev.evaluate("ceil_div(100, 12)") == 9
    for bad in ("ceil_div(5, 0)", "ceil_div(5, -2)", "ceil_div(5.0, 2)", "ceil_div(True, 2)"):
        with pytest.raises(SafeExprError):
            ev.evaluate(bad)


def test_dynamic_system_accounts_in_ledger() -> None:
    from societyir.schema.types import JournalEntry, JournalLeg

    ledger = FixedPointLedger()
    ledger.register_system_account("@production_mint")
    ledger.register_asset("goods_x", "CONSERVED")
    ledger.ensure_system_accounts("goods_x")
    ledger.register_account("goods_x", "firm_0", 0)
    ledger.freeze_baseline()

    ledger.apply_journal_batch(
        [
            JournalEntry(
                entry_id="mint_1",
                asset="goods_x",
                legs=(
                    JournalLeg(account="@production_mint", delta=-50),
                    JournalLeg(account="firm_0", delta=50),
                ),
            )
        ]
    )
    assert ledger.balance("goods_x", "@production_mint") == -50
    assert ledger.balance("goods_x", "firm_0") == 50
    assert ledger.verify_invariants() == []


def test_k12_posted_offer_permutation_invariant_and_vat_conserved() -> None:
    k12 = PostedOfferKernel()
    rng = AddressedRNG(42)
    view = FrozenView(
        tick=1,
        agent_attrs={
            "f0": {"role": "firm_nec", "posted_price": 100, "scale_level": 4, "goods_asset": "goods_nec"},
            "f1": {"role": "firm_nec", "posted_price": 115, "scale_level": 2, "goods_asset": "goods_nec"},
            "h0": {"role": "hh_lf", "beta_bp": 12000, "wealth_level": 5},
            "h1": {"role": "hh_lf", "beta_bp": 8000, "wealth_level": 2},
        },
        ledger_balances={
            "f0": {"cash": 0, "goods_nec": 5},
            "f1": {"cash": 0, "goods_nec": 10},
            "h0": {"cash": 1000, "goods_nec": 0},
            "h1": {"cash": 1000, "goods_nec": 0},
        },
    )
    intents = (
        Intent("i_h0", "h0", "goods_order", {"side": "BUY", "qty": 4, "budget": 600}, (1, 2, 0)),
        Intent("i_h1", "h1", "goods_order", {"side": "BUY", "qty": 4, "budget": 600}, (1, 2, 1)),
    )
    params = {
        "market_id": "nec",
        "cash_asset": "cash",
        "goods_asset": "goods_nec",
        "provider_role": "firm_nec",
        "provider_price_field": "posted_price",
        "fill_policy": "budget_all_or_nothing",
        "vat_bp": 1000,
        "provider_priority_field": "beta_bp",
        "max_rounds": 3,
    }
    p1 = k12.resolve(view, intents, ResourceEnvelope(), params, rng)
    p2 = k12.resolve(view, tuple(reversed(intents)), ResourceEnvelope(), params, rng)
    assert p1.certificate.valid and p2.certificate.valid
    assert p1.postings == p2.postings
    assert p1.outcomes == p2.outcomes
    assert p1.certificate.summary["total_vat"] > 0
    for entry in p1.postings:
        assert sum(leg.delta for leg in entry.legs) == 0


def test_k3_price_score_and_budget_denominated() -> None:
    k3 = UniformCallAuctionKernel()
    rng = AddressedRNG(77)
    view = FrozenView(
        tick=1,
        agent_attrs={
            "b_hi": {"beta_bp": 13000},
            "b_lo": {"beta_bp": 7000},
            "s0": {"beta_bp": 10000},
        },
        ledger_balances={
            "b_hi": {"cash": 1000, "STK": 0},
            "b_lo": {"cash": 1000, "STK": 0},
            "s0": {"cash": 0, "STK": 5},
        },
    )
    intents = (
        Intent("ord_lo", "b_lo", "stock_order", {"side": "BUY", "price_tick": 100, "budget": 500}, (1, 2, 0), logical_seq=0),
        Intent("ord_hi", "b_hi", "stock_order", {"side": "BUY", "price_tick": 100, "budget": 500}, (1, 2, 0), logical_seq=1),
        Intent("ord_s0", "s0", "stock_order", {"side": "SELL", "price_tick": 100, "qty": 5}, (1, 2, 0), logical_seq=2),
    )
    params = {
        "asset_id": "STK",
        "cash_asset": "cash",
        "allocation_policy": "PRICE_SCORE",
        "score_field": "beta_bp",
        "budget_denominated": True,
        "enforce_balances": True,
        "p_min": 50,
        "p_max": 200,
    }
    plan = k3.resolve(view, intents, ResourceEnvelope(), params, rng)
    assert plan.certificate.valid
    fills = {o.intent_id: o.filled_qty for o in plan.outcomes}
    assert fills["ord_hi"] == 5  # higher beta_bp wins tie despite later logical_seq!
    assert fills["ord_lo"] == 0
    assert fills["ord_s0"] == 5


def test_wonderecon_compiles_and_runs_13_ticks_with_conservation() -> None:
    spec = _load_wonderecon_spec()
    compiled = compile_world(spec)
    assert compiled.world_id == "wonderecon_macroeconomy_v12"
    assert compiled.canonical_spec["ir_version"] == "1.2"
    assert compiled.canonical_spec["population"]["size"] == 156

    engine = ReferenceEngine(compiled)
    assert len(engine._agent_ids) == 156
    res = engine.run(13)

    assert res.ticks_run == 13
    assert res.invariant_violations == []
    assert engine._ledger.verify_invariants() == []
    for asset in ("cash", "goods_necessity", "goods_luxury", "stock_necessity", "stock_luxury"):
        assert engine._ledger.total_supply(asset) == engine._ledger.initial_total(asset)

    # Verify Phase-3 clamp constraints exist and work
    assert any(c.get("on_violation") == "clamp" for c in compiled.canonical_spec["constraints"]["hard"])

    # Compute & inspect the 6 WonderEcon stylized macroeconomic facts (pre 0..5 vs post 6..12)
    pre = res.metrics_history[:6]
    post = res.metrics_history[6:]

    def _mean(rows: list[dict[str, Any]], key: str) -> float:
        return sum(float(r[key]) for r in rows) / len(rows)

    pre_stock = _mean(pre, "stock_price_index")
    post_stock = _mean(post, "stock_price_index")
    pre_emp = _mean(pre, "employment_rate_bp")
    post_emp = _mean(post, "employment_rate_bp")
    pre_loan = _mean(pre, "loan_volume_last")
    post_loan = _mean(post, "loan_volume_last")
    pre_dep = _mean(pre, "deposit_flow_last")
    post_dep = _mean(post, "deposit_flow_last")
    pre_dep_stock = _mean(pre, "total_deposits")
    post_dep_stock = _mean(post, "total_deposits")
    pre_gdp = _mean(pre, "gdp_proxy")
    post_gdp = _mean(post, "gdp_proxy")
    pre_infl = _mean(pre[1:], "inflation_bp")
    post_infl = _mean(post, "inflation_bp")

    print(
        f"\n[WonderEcon 13-tick Macro Summary]\n"
        f"  DDM      stock_price_index : pre={pre_stock:.2f} -> post={post_stock:.2f}\n"
        f"  Okun     employment_rate_bp: pre={pre_emp:.2f} -> post={post_emp:.2f}\n"
        f"  Credit   loan_volume_last  : pre={pre_loan:.2f} -> post={post_loan:.2f}\n"
        f"  Euler    deposit_flow_last : pre={pre_dep:.2f} -> post={post_dep:.2f} (stock: {pre_dep_stock:.2f} -> {post_dep_stock:.2f})\n"
        f"  IS Curve gdp_proxy         : pre={pre_gdp:.2f} -> post={post_gdp:.2f}\n"
        f"  Phillips inflation_bp      : pre={pre_infl:.2f} -> post={post_infl:.2f}\n"
    )

    assert post_stock < pre_stock, f"DDM violated: {pre_stock} -> {post_stock}"
    assert post_emp < pre_emp, f"Okun violated: {pre_emp} -> {post_emp}"
    assert post_loan < pre_loan, f"Credit Channel violated: {pre_loan} -> {post_loan}"
    assert post_dep > pre_dep, f"Euler flow violated: {pre_dep} -> {post_dep}"
    assert post_dep_stock > pre_dep_stock, f"Euler stock violated: {pre_dep_stock} -> {post_dep_stock}"
    assert post_gdp < pre_gdp, f"IS Curve violated: {pre_gdp} -> {post_gdp}"
    assert post_infl < pre_infl, f"Phillips Curve violated: {pre_infl} -> {post_infl}"


def test_wonderecon_theorem1_schedule_independence() -> None:
    compiled = compile_world(_load_wonderecon_spec())
    report = ReferenceEngine.verify_schedule_independence(compiled, ticks=13)
    assert report.equivalent, (
        f"Schedule independence failed at tick {report.first_divergence_tick}: "
        f"{report.merkle_root_sequential} != {report.merkle_root_reordered}"
    )
    assert report.tick_digests_match
    assert report.merkle_root_sequential == report.merkle_root_reordered


def test_phase3_clamping_and_player_mode_counterfactual() -> None:
    spec = _load_wonderecon_spec()
    # Force CB to propose an out-of-bounds liquidity_bp=999 so Phase-3 clamping triggers cleanly!
    spec["decisions"]["cb_policy_dec"]["action_space"]["candidates"][0]["payload"]["liquidity_bp"] = 999
    compiled = compile_world(spec)
    engine = ReferenceEngine(compiled)
    base_res = engine.run(4)
    clamp_facts = [f for f in base_res.facts if f.schema == "admit.clamped"]
    assert len(clamp_facts) >= 4
    assert all(f.payload["original_value"] == 999 and f.payload["clamped_value"] == 200 for f in clamp_facts)
    assert base_res.invariant_violations == []

    # Player Mode Counterfactual: override 1 household (hh_lf_0000) while replaying 155 verbatim from OracleTape!
    class BigSpenderHouseholdPolicy:
        policy_digest = "player_big_spender_v1"

        def decide(self, agent_id, role, observation, action_space, rng, logical_time):
            stage_idx = logical_time[2]
            if stage_idx == 5:  # goods_necessity: buy maximum 7 units
                return "goods_order", {"side": "BUY", "qty": 7, "budget": 50000}, {"goods_order": 1.0}
            if stage_idx == 6:  # goods_luxury: buy 3 units
                return "goods_order", {"side": "BUY", "qty": 3, "budget": 50000}, {"goods_order": 1.0}
            if stage_idx == 9:  # deposit_market: deposit 0 (consume instead of save!)
                return "deposit_order", {"side": "SEEK", "amount": 0, "ref_price": 235}, {"deposit_order": 1.0}
            if stage_idx == 3:
                return "labor_order", {"side": "SEEK", "ref_price": 3200}, {"labor_order": 1.0}
            if stage_idx in (7, 8):
                return "stock_order", {"side": "BUY", "price_tick": 250, "budget": 1000}, {"stock_order": 1.0}
            return "noop", {}, {"noop": 1.0}

    cf = engine.fork_and_intervene(
        fork_tick=1,
        intervention_patch={},
        end_tick=4,
        override_policies={"hh_lf_0000": BigSpenderHouseholdPolicy()},
        replay_tape=base_res.oracle_tape,
        replay_strict_obs_check=False,
    )
    assert cf.treatment.invariant_violations == []
    assert cf.baseline.invariant_violations == []
    b_goods = cf.baseline.final_snapshot.ledger_balances["goods_necessity"]["hh_lf_0000"]
    t_goods = cf.treatment.final_snapshot.ledger_balances["goods_necessity"]["hh_lf_0000"]
    b_cash = cf.baseline.final_snapshot.ledger_balances["cash"]["hh_lf_0000"]
    t_cash = cf.treatment.final_snapshot.ledger_balances["cash"]["hh_lf_0000"]
    assert t_goods != b_goods or t_cash != b_cash
    assert t_goods > b_goods  # Player household bought noticeably more necessity goods!
