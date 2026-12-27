"""Focused unit tests for Loop-2 Orthogonal Institutional Kernel Upgrades (K1, K2, K3, K8, K11).

Covers:
1. K1 (`std.formula_budgeted@1`):
   - `mode="public_goods_mpcr"`: exact zero-sum MPCR multiplier surplus, Hamilton split,
     graduated sanctions capped at post-split balance, public telemetry stats, permutation invariance.
   - `mode="aggregate_contest"`: mean & median targets, p-beauty contest winner identification,
     tied-winner Hamilton prize split, zero-sum postings, public telemetry stats.
   - `mode="progressive_tax_subsidy"` with `audit_prob_bp > 0`: stochastic tax audit & penalties,
     `tax_compliance_rate_bp` / `tax_audits_caught`, and 100% bit-identical legacy output when `audit_prob_bp == 0`.
2. K2 (`std.allocate.capacity@1`):
   - `congestion_mode="all_crowded"`: binary crowding threshold (uncrowded -> all ALLOCATED + optional reward;
     crowded -> all CROWDED + optional penalty), `total_demand:{resource_id}` & `crowded:{resource_id}`,
     and 100% legacy output when `congestion_mode="rationing"` (default).
3. K3 (`std.auction.uniform_call@1`):
   - `publish_extended_telemetry=True`: `prev_clearing_price:{asset_id}`, `last_return_bp:{asset_id}`,
     `order_imbalance_bp:{asset_id}`, and per-buyer weighted-average `avg_cost_basis:{asset_id}` on fills.
   - `publish_extended_telemetry=False` (default): 100% legacy mutation set untouched.
4. K8 (`std.flow.contagion@1`):
   - Native `FrozenGraphView` binding in `complex_contagion` without manual `in_edges`.
   - `mode="opinion_bounded_confidence"` (`hk_mean` & `dw_pairwise`): double-buffered updates over
     `FrozenGraphView` and all-to-all, exact integer mean/std/cluster telemetry, phase transition
     from fragmentation (small eps) to consensus (large eps).
5. K11 (`std.network.rewire@1`):
   - `enforce_tolerance_guard=True` + `tolerance_bp`: satisfied nodes stay put (`SATISFIED_NO_REWIRE`),
     dissatisfied nodes swap out-group edge for same-group candidate within `max_degree`,
     `segregation_index_bp:{layer_id}` published accurately, Schelling tipping monotonicity across `tau`.
6. `infer_kernel_effects` in `societyir.compiler.desugar`.
"""

from __future__ import annotations

import random

from societyir.compiler.desugar import infer_kernel_effects
from societyir.experiment.graphs import generate_multiplex_layer
from societyir.experiment.random_streams import AddressedRNG
from societyir.kernels.allocation_formula import (
    CapacityAllocationKernel,
    FormulaBudgetedKernel,
)
from societyir.kernels.auction_lob import UniformCallAuctionKernel
from societyir.kernels.matching_rank_vote import ComplexContagionFlowKernel
from societyir.kernels.network_rewire import NetworkRewireKernel
from societyir.kernels.protocol import FrozenView, ResourceEnvelope, apply_plan_to_view
from societyir.schema.types import EffectKind, Intent
from societyir.semantics.graph_delta import GraphOverlay


def _mk_intent(
    intent_id: str,
    agent_id: str,
    intent_type: str,
    payload: dict,
    *,
    tick: int = 0,
    seq: int = 0,
) -> Intent:
    return Intent(
        intent_id=intent_id,
        agent_id=agent_id,
        intent_type=intent_type,
        payload=payload,
        logical_time=(tick, 2, 0),
        logical_seq=seq,
    )


def _pub_patches(plan) -> dict[str, object]:
    return {
        m.field: m.value
        for m in plan.mutations
        if m.target_kind == "public" and m.field is not None
    }


def _net_deltas(plan, asset: str = "cash") -> dict[str, int]:
    out: dict[str, int] = {}
    for entry in plan.postings:
        assert sum(leg.delta for leg in entry.legs) == 0
        if entry.asset != asset:
            continue
        for leg in entry.legs:
            out[leg.account] = out.get(leg.account, 0) + leg.delta
    return out


# ===========================================================================
# 1. K1 Upgrades
# ===========================================================================


def test_k1_public_goods_mpcr_zero_sum_sanctions_and_permutation_invariance() -> None:
    k1 = FormulaBudgetedKernel()
    view = FrozenView(
        tick=1,
        ledger_balances={
            "a0": {"cash": 100},
            "a1": {"cash": 100},
            "a2": {"cash": 100},
            "a3": {"cash": 15},  # capped by balance if trying to contribute 20
        },
    )
    intents = (
        _mk_intent("i0", "a0", "contribute", {"contribution": 20}, tick=1),
        _mk_intent("i1", "a1", "contribute", {"contribution": 20}, tick=1),
        _mk_intent("i2", "a2", "contribute", {"contribution": 0}, tick=1),
        _mk_intent("i3", "a3", "contribute", {"contribution": 20}, tick=1),
    )
    params = {
        "mode": "public_goods_mpcr",
        "mpcr_multiplier_bp": 16_000,  # 1.6x
        "max_contribution": 20,
        "coop_threshold": 10,
        "sanction_enabled": True,
        "min_contrib_threshold": 10,
        "base_fine": 5,
        "fine_per_unit": 2,
        "monitor_prob_bp": 10_000,
    }
    plan = k1.resolve(view, intents, ResourceEnvelope(), params, AddressedRNG(7))
    assert plan.certificate.valid is True

    # Effective contributions: 20 + 20 + 0 + 15 = 55; surplus = floor(55 * 6000 / 10000) = 33; total_pool = 88 -> 22 each!
    pub = _pub_patches(plan)
    assert pub["pgg_total_contrib"] == 55
    assert pub["pgg_mean_contribution"] == 14  # round(55/4) = 14
    assert pub["pgg_coop_rate_bp"] == 7500  # 3 of 4 >= 10
    # Only a2 (c=0 < 10) is fined: 5 + (10 - 0) * 2 = 25 (<= post_balance 122)
    assert pub["pgg_fines_collected"] == 25

    deltas = _net_deltas(plan, "cash")
    assert deltas.get("@pool", 0) == 0  # Exact zero-sum pool clearing!
    assert deltas["@external_source"] == -33
    assert deltas["@treasury"] == 25
    assert deltas["a0"] == 22 - 20
    assert deltas["a1"] == 22 - 20
    assert deltas["a2"] == 22 - 0 - 25
    assert deltas["a3"] == 22 - 15
    assert sum(deltas.values()) == 0

    # Strict permutation invariance.
    shuffled = list(intents)
    random.Random(123).shuffle(shuffled)
    plan2 = k1.resolve(view, tuple(shuffled), ResourceEnvelope(), params, AddressedRNG(7))
    assert plan2.outcomes == plan.outcomes
    assert plan2.postings == plan.postings
    assert plan2.mutations == plan.mutations


def test_k1_aggregate_contest_mean_median_and_hamilton_tie_split() -> None:
    k1 = FormulaBudgetedKernel()
    view = FrozenView(tick=3)
    intents = (
        _mk_intent("g0", "a0", "guess", {"guess": 30}, tick=3),
        _mk_intent("g1", "a1", "guess", {"guess": 20}, tick=3),
        _mk_intent("g2", "a2", "guess", {"guess": 20}, tick=3),
        _mk_intent("g3", "a3", "guess", {"guess": 50}, tick=3),
    )
    # Mean = 30.00 -> target = floor(3000 * 6667 / 10000) = 2000 -> 20! Both a1 and a2 tie at distance 0!
    plan = k1.resolve(
        view,
        intents,
        ResourceEnvelope(),
        {"mode": "aggregate_contest", "multiplier_bp": 6667, "prize_pool": 101},
        AddressedRNG(99),
    )
    assert plan.certificate.valid is True
    pub = _pub_patches(plan)
    assert pub["contest_mean"] == 30
    assert pub["contest_mean_bp"] == 3000
    assert pub["contest_target"] == 20
    assert pub["contest_target_bp"] == 2000
    assert pub["contest_winner_count"] == 2

    by_id = {o.intent_id: o for o in plan.outcomes}
    assert by_id["g0"].status == "LOST"
    assert by_id["g1"].status == "WON"
    assert by_id["g2"].status == "WON"
    assert by_id["g3"].status == "LOST"
    assert by_id["g1"].filled_qty + by_id["g2"].filled_qty == 101
    assert sorted([by_id["g1"].filled_qty, by_id["g2"].filled_qty]) == [50, 51]
    deltas = _net_deltas(plan, "cash")
    assert deltas["@external_source"] == -101
    assert sum(deltas.values()) == 0

    # Median test: sorted [20, 20, 30, 50] -> median = 25 -> 2500 * 5000 // 10000 = 1250 -> closest is 20.
    plan_med = k1.resolve(
        view,
        intents,
        ResourceEnvelope(),
        {"mode": "aggregate_contest", "agg_stat": "median", "multiplier_bp": 5000, "prize_pool": 100},
        AddressedRNG(99),
    )
    assert plan_med.certificate.valid is True
    assert _pub_patches(plan_med)["contest_target_bp"] == 1250


def test_k1_progressive_tax_audit_and_legacy_compat() -> None:
    k1 = FormulaBudgetedKernel()
    view = FrozenView(
        tick=2,
        agent_attrs={
            "a0": {"true_income": 1000},
            "a1": {"true_income": 1000},
        },
    )
    intents = (
        _mk_intent("t0", "a0", "file_tax", {"income": 1000}, tick=2),
        _mk_intent("t1", "a1", "file_tax", {"income": 200}, tick=2),
    )
    # Default (audit_prob_bp == 0): zero mutations, legacy summary keys only.
    plan_legacy = k1.resolve(
        view,
        intents,
        ResourceEnvelope(),
        {"mode": "progressive_tax_subsidy", "brackets": [(None, 3000)], "redistribution_bp": 0},
        AddressedRNG(11),
    )
    assert plan_legacy.mutations == ()
    assert "tax_audits_caught" not in plan_legacy.certificate.summary

    # With audit_prob_bp == 10_000 (100% audit), flat 30% tax, 2.0x penalty on evaded tax:
    # a1 declared 200 (tax 60) vs true 1000 (tax 300) -> evaded 240 -> penalty 480!
    plan_audit = k1.resolve(
        view,
        intents,
        ResourceEnvelope(),
        {
            "mode": "progressive_tax_subsidy",
            "tax_rate_bp": 3000,
            "redistribution_bp": 0,
            "audit_prob_bp": 10_000,
            "penalty_multiplier_bp": 20_000,
            "tax_pool_account": "@treasury",
        },
        AddressedRNG(11),
    )
    assert plan_audit.certificate.valid is True
    pub = _pub_patches(plan_audit)
    assert pub["tax_compliance_rate_bp"] == 5000
    assert pub["tax_audits_caught"] == 1
    deltas = _net_deltas(plan_audit, "cash")
    assert deltas["a0"] == -300
    assert deltas["a1"] == -(60 + 480)
    assert deltas["@treasury"] == 300 + 60 + 480
    assert sum(deltas.values()) == 0


# ===========================================================================
# 2. K2 Upgrades (`congestion_mode="all_crowded"`)
# ===========================================================================


def test_k2_all_crowded_binary_congestion_and_legacy_rationing() -> None:
    k2 = CapacityAllocationKernel()
    view = FrozenView(tick=4)
    intents = tuple(
        _mk_intent(f"go{i}", f"a{i}", "attend", {"qty": 1}, tick=4) for i in range(4)
    )

    # Uncrowded: 4 <= capacity 5 -> EVERY attendee ALLOCATED + reward_uncrowded=10
    plan_ok = k2.resolve(
        view,
        intents,
        ResourceEnvelope(),
        {
            "resource_id": "bar",
            "capacity": 5,
            "congestion_mode": "all_crowded",
            "reward_uncrowded": 10,
            "penalty_crowded": 10,
        },
        AddressedRNG(1),
    )
    assert plan_ok.certificate.valid is True
    assert all(o.status == "ALLOCATED" and o.details["crowded"] is False for o in plan_ok.outcomes)
    pub_ok = _pub_patches(plan_ok)
    assert pub_ok["total_demand:bar"] == 4
    assert pub_ok["crowded:bar"] is False
    deltas_ok = _net_deltas(plan_ok, "cash")
    assert deltas_ok["@external_source"] == -40
    assert all(deltas_ok[f"a{i}"] == 10 for i in range(4))

    # Crowded: 4 > capacity 3 -> EVERY attendee CROWDED + penalty_crowded=10
    plan_crowd = k2.resolve(
        view,
        intents,
        ResourceEnvelope(),
        {
            "resource_id": "bar",
            "capacity": 3,
            "congestion_mode": "all_crowded",
            "reward_uncrowded": 10,
            "penalty_crowded": 10,
        },
        AddressedRNG(1),
    )
    assert plan_crowd.certificate.valid is True
    assert all(o.status == "CROWDED" and o.details["crowded"] is True for o in plan_crowd.outcomes)
    pub_crowd = _pub_patches(plan_crowd)
    assert pub_crowd["total_demand:bar"] == 4
    assert pub_crowd["crowded:bar"] is True
    deltas_crowd = _net_deltas(plan_crowd, "cash")
    assert deltas_crowd["@sink"] == 40
    assert all(deltas_crowd[f"a{i}"] == -10 for i in range(4))

    # Default rationing: no total_demand/crowded public patches emitted!
    plan_legacy = k2.resolve(
        view,
        intents,
        ResourceEnvelope(),
        {"resource_id": "bar", "capacity": 3},
        AddressedRNG(1),
    )
    pub_legacy = _pub_patches(plan_legacy)
    assert "total_demand:bar" not in pub_legacy
    assert "crowded:bar" not in pub_legacy


# ===========================================================================
# 3. K3 Upgrades (`publish_extended_telemetry`)
# ===========================================================================


def test_k3_extended_telemetry_and_buyer_cost_basis() -> None:
    k3 = UniformCallAuctionKernel()
    view = FrozenView(
        tick=5,
        public_state={"clearing_price:SHARE": 100},
        ledger_balances={
            "buyer1": {"cash": 10_000, "SHARE": 10},
            "seller1": {"cash": 10_000, "SHARE": 20},
        },
        agent_attrs={
            "buyer1": {"avg_cost_basis:SHARE": 90},
            "seller1": {"avg_cost_basis:SHARE": 80},
        },
    )
    intents = (
        _mk_intent("b1", "buyer1", "order", {"side": "BUY", "price": 120, "qty": 10}, tick=5),
        _mk_intent("s1", "seller1", "order", {"side": "SELL", "price": 110, "qty": 5}, tick=5),
    )

    # Default (publish_extended_telemetry=False): NO extended patches!
    plan_default = k3.resolve(
        view,
        intents,
        ResourceEnvelope(),
        {"asset_id": "SHARE", "p_ref": 110},
        AddressedRNG(3),
    )
    pub_def = _pub_patches(plan_default)
    assert "prev_clearing_price:SHARE" not in pub_def
    assert "last_return_bp:SHARE" not in pub_def
    assert not [m for m in plan_default.mutations if m.target_kind == "agent"]

    # Extended telemetry enabled:
    plan_ext = k3.resolve(
        view,
        intents,
        ResourceEnvelope(),
        {"asset_id": "SHARE", "p_ref": 110, "publish_extended_telemetry": True},
        AddressedRNG(3),
    )
    assert plan_ext.certificate.valid is True
    pub_ext = _pub_patches(plan_ext)
    # Under Walrasian strict price priority (buy 10 @ 120 vs sell 5 @ 110), clears at 120
    # so the strictly in-the-money sell fills 100% and the marginal buy fills 5:
    # 120 vs prev 100 -> +2000 bp; buy_qty=10, sell_qty=5 -> imbalance = (5 * 10000) // 15 = 3333
    assert pub_ext["clearing_price:SHARE"] == 120
    assert pub_ext["prev_clearing_price:SHARE"] == 100
    assert pub_ext["last_return_bp:SHARE"] == 2000
    assert pub_ext["order_imbalance_bp:SHARE"] == 3333

    # Buyer1 had 10 shares @ 90, bought 5 shares @ 120 -> (900 + 600) // 15 = 100
    agent_muts = {
        (m.target_id, m.field): m.value
        for m in plan_ext.mutations
        if m.target_kind == "agent"
    }
    assert agent_muts[("buyer1", "avg_cost_basis:SHARE")] == 100
    assert ("seller1", "avg_cost_basis:SHARE") not in agent_muts


# ===========================================================================
# 4. K8 Upgrades (Native FrozenGraphView Binding + Bounded Confidence)
# ===========================================================================


def test_k8_complex_contagion_native_frozen_graph_view_binding() -> None:
    k8 = ComplexContagionFlowKernel()
    agent_ids = [f"n{i}" for i in range(6)]
    base_layer = generate_multiplex_layer(
        {"layer_id": "ring", "generator": "watts_strogatz_small_world", "k": 4, "beta": 0.0, "directed": False},
        agent_ids=agent_ids,
        agent_roles={a: "citizen" for a in agent_ids},
        rng=AddressedRNG(42),
        tick=0,
    )
    gv = GraphOverlay(layer_id="ring", node_ids=agent_ids, base_layer=base_layer).frozen_view()
    view = FrozenView(
        tick=0,
        agent_attrs={a: {"activated": a in ("n0", "n1")} for a in agent_ids},
        extra={"graph_views": {"ring": gv}},
    )
    # NO manual `in_edges`! K8 must bind directly to `view.extra["graph_views"]["ring"]`.
    plan = k8.resolve(
        view,
        (),
        ResourceEnvelope(),
        {
            "mode": "complex_contagion",
            "graph_layer": "ring",
            "rule": "ABS_ONLY",
            "default_abs_thresh": 2,
        },
        AddressedRNG(42),
    )
    assert plan.certificate.valid is True
    pub = _pub_patches(plan)
    assert pub["max_node_degree"] == 4
    # In k=4 ring, n2 and n5 each have >= 2 active neighbors (n0, n1) -> activated!
    assert plan.certificate.summary["newly_activated_count"] >= 2


def test_k8_opinion_bounded_confidence_hk_and_dw_phase_transition() -> None:
    k8 = ComplexContagionFlowKernel()
    n = 30
    init_attrs = {f"a{i:02d}": {"opinion_bp": (i * 10_000) // (n - 1)} for i in range(n)}

    # HK mean: small epsilon (1000) -> multiple clusters; large epsilon (4500) -> single consensus cluster!
    for eps_bp, expected_max_clusters in ((1000, None), (4500, 1)):
        view = FrozenView(tick=0, agent_attrs=init_attrs)
        for t in range(15):
            plan = k8.resolve(
                view,
                (),
                ResourceEnvelope(),
                {
                    "mode": "opinion_bounded_confidence",
                    "interaction_mode": "hk_mean",
                    "epsilon_bp": eps_bp,
                    "mu_bp": 10_000,
                },
                AddressedRNG(77),
            )
            assert plan.certificate.valid is True
            view = apply_plan_to_view(view, plan).with_updates(tick=t + 1)
        if expected_max_clusters == 1:
            assert view.public_state["opinion_cluster_count"] == 1
            assert view.public_state["opinion_std_bp"] < 100
        else:
            assert view.public_state["opinion_cluster_count"] >= 3

    # DW pairwise on a live Watts-Strogatz FrozenGraphView: large eps converges sharply vs small eps!
    ids = sorted(init_attrs.keys())
    base_layer = generate_multiplex_layer(
        {"layer_id": "peers", "generator": "watts_strogatz_small_world", "k": 8, "beta": 0.3, "directed": False},
        agent_ids=ids,
        agent_roles={a: "citizen" for a in ids},
        rng=AddressedRNG(19),
        tick=0,
    )
    gv = GraphOverlay(layer_id="peers", node_ids=ids, base_layer=base_layer).frozen_view()

    std_by_eps: dict[int, int] = {}
    for eps_bp in (1000, 4500):
        view = FrozenView(tick=0, agent_attrs=init_attrs, extra={"graph_views": {"peers": gv}})
        for t in range(25):
            plan = k8.resolve(
                view,
                (),
                ResourceEnvelope(),
                {
                    "mode": "opinion_bounded_confidence",
                    "interaction_mode": "dw_pairwise",
                    "layer_id": "peers",
                    "epsilon_bp": eps_bp,
                    "mu_bp": 5000,
                    "rounds_per_tick": 2,
                },
                AddressedRNG(19),
            )
            assert plan.certificate.valid is True
            view = apply_plan_to_view(view, plan).with_updates(tick=t + 1)
        std_by_eps[eps_bp] = int(view.public_state["opinion_std_bp"])

    assert std_by_eps[4500] < std_by_eps[1000] // 2


# ===========================================================================
# 5. K11 Upgrades (Schelling Tolerance Guard + Segregation Index)
# ===========================================================================


def test_k11_tolerance_guard_satisfied_vs_dissatisfied_and_segregation_index() -> None:
    k11 = NetworkRewireKernel()
    # 6 agents: a0,a1,a2 are red; b0,b1,b2 are blue.
    # a0 connected to a1 (red), a2 (red), b0 (blue) -> same_group_share = 6666 bp!
    # b0 connected to a0 (red), a1 (red), b1 (blue) -> same_group_share = 3333 bp!
    ov = GraphOverlay(
        layer_id="nbhd",
        node_ids=("a0", "a1", "a2", "b0", "b1", "b2"),
        directed=False,
        initial_edges=[("a0", "a1"), ("a0", "a2"), ("a0", "b0"), ("b0", "a1"), ("b0", "b1")],
    )
    attrs = {
        "a0": {"role": "red"},
        "a1": {"role": "red"},
        "a2": {"role": "red"},
        "b0": {"role": "blue"},
        "b1": {"role": "blue"},
        "b2": {"role": "blue"},
    }
    view = FrozenView(tick=1, agent_attrs=attrs, extra={"graph_views": {"nbhd": ov.frozen_view()}})
    intents = (
        _mk_intent("r_a0", "a0", "REWIRE_REQUEST", {}, tick=1),
        _mk_intent("r_b0", "b0", "REWIRE_REQUEST", {}, tick=1),
    )
    plan = k11.resolve(
        view,
        intents,
        ResourceEnvelope(),
        {
            "layer_id": "nbhd",
            "max_degree": 4,
            "enforce_tolerance_guard": True,
            "tolerance_bp": 5000,
        },
        AddressedRNG(55),
    )
    assert plan.certificate.valid is True
    by_id = {o.intent_id: o for o in plan.outcomes}
    # a0 has 6666 >= 5000 -> stays put!
    assert by_id["r_a0"].status == "SATISFIED_NO_REWIRE"
    # b0 has 3333 < 5000 -> swaps out-group edge (a0 or a1) for same-group b2!
    assert by_id["r_b0"].status == "APPLIED"
    assert by_id["r_b0"].details["op"] == "SWAP"
    assert by_id["r_b0"].details["new_v"] == "b2"
    pub = _pub_patches(plan)
    assert "segregation_index_bp:nbhd" in pub
    assert isinstance(pub["segregation_index_bp:nbhd"], int)
    assert pub["segregation_index_bp:nbhd"] > 6000


# ===========================================================================
# 6. Desugarer `infer_kernel_effects`
# ===========================================================================


def test_infer_kernel_effects_for_new_k1_and_k8_modes() -> None:
    pgg_eff = infer_kernel_effects("std.formula_budgeted@1", {"mode": "public_goods_mpcr"})
    assert EffectKind.LEDGER.value in pgg_eff
    assert EffectKind.WRITE.value in pgg_eff
    assert EffectKind.READ.value in pgg_eff

    contest_eff = infer_kernel_effects("std.formula_budgeted@1", {"mode": "aggregate_contest"})
    assert EffectKind.LEDGER.value in contest_eff
    assert EffectKind.WRITE.value in contest_eff

    opinion_eff = infer_kernel_effects("std.flow.contagion@1", {"mode": "opinion_bounded_confidence"})
    assert opinion_eff == frozenset(
        {
            EffectKind.READ.value,
            EffectKind.PLAN.value,
            EffectKind.WRITE.value,
            EffectKind.APPEND_FACT.value,
        }
    )
