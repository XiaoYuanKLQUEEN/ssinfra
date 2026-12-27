"""RC1 Mandatory Release Gates Test Suite (G1-G5) for SocietyIR v1.0-RC1.

Implements all 5 adversarial release gates from the Round 2 code audit:
  - G1 Semantic Preservation:
      All 14 AGIL macros compile + execute; `complex_contagion_diffusion` executes
      on K8; unknown combinator adapter raises `CompileError("UNKNOWN_ADAPTER")`;
      `lower_to_ssinfra_plan` NEVER relaxes `compiled_world.staleness_map` (including
      K6 and nested K4 in combinators); K3 resets stale clearing_volume on 0-volume ticks.
  - G2 Full-Tick Atomicity & Feasibility:
      Full-tick transactional rollback on (a) custom `Assert("False")`,
      (b) `MicrostepOverflowError`, (c) ledger overdraft verified via
      `engine.complete_state_digest()` BEFORE == AFTER; K4 `CANCEL` owner check;
      K5 `settle_contracts=False` emits 0 postings; K7 rejects mismatched `proposal_id`;
      K1 `arrears_iou` and K5 `contract` persist in engine state.
  - G3 Reference Monitor & Unit Safety:
      Subscript dimensional-unit bypass (`self.cash + self["shares"]`) raises
      `SafeExprError`; unhashable subscript (`public[[]]`) raises `SafeExprError`;
      Ostrom `harvest_qty=41` rejected at Phase 3; strict `public_fields` observation
      projection hides unlisted fields; bogus `partition_ownership` caught by
      `WRITE_SKEW_CONFLICT`; circular `depends_on` caught by `INSTITUTION_CYCLE`;
      `FrozenView` recursively freezes nested lists and dicts.
  - G4 Counterfactual Isolation:
      Zero-intervention `fork_and_intervene` yields exact 0 delta across all ticks;
      `EventQueue` cancel-and-reschedule same `event_id` does not resurrect cancelled
      event; medical candidate-level CRN produces identical noise for hospital B
      regardless of hospital A's affordability or list ordering; unified canonical JSON
      between `OracleTape` and `SemanticSnapshot`.
  - G5 Benchmark Mechanism Coverage:
      All 6 `.societyir.json` benchmarks compile and execute via
      `ReferenceEngine(compile_world(spec))` with ZERO custom external policies
      (including Ostrom!), asserting 0 invariant violations, real domain mechanisms
      exercised, non-empty `layer_weights`, and staleness monotonicity across all 6.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

import pytest

from societyir import (
    AddressedRNG,
    CompiledWorld,
    EventQueue,
    ExecutionPolicy,
    FrozenView,
    Intent,
    InvariantViolationError,
    MicrostepOverflowError,
    OracleTape,
    ReferenceEngine,
    ResourceEnvelope,
    RulePolicy,
    SafeExprError,
    SafeExprEvaluator,
    ScheduledEvent,
    StalenessClass,
    SuperdenseTime,
    check_unit_compatibility,
    compile_world,
    lower_to_ssinfra_plan,
)
from societyir.compiler.desugar import (
    MACRO_REGISTRY,
    CompileError,
    list_builtin_macros,
)
from societyir.experiment.oracle_tape import (
    OstromCPRPolicy,
    canonical_json_bytes as oracle_canonical_json_bytes,
)
from societyir.kernels.auction_lob import (
    ContinuousLOBKernel,
    UniformCallAuctionKernel,
)
from societyir.kernels.matching_rank_vote import (
    BilateralMatchingKernel,
    CollectiveChoiceKernel,
)
from societyir.kernels.protocol import KernelRegistry, ResolutionKernel
from societyir.schema.types import (
    Certificate,
    JournalEntry,
    JournalLeg,
    KernelProperties,
    Mutation,
    ResolutionPlan,
)
from societyir.semantics.engine import AuthorizationViolationError
from societyir.semantics.ledger import LedgerBoundsError
from societyir.semantics.snapshot import (
    canonical_json_bytes as snapshot_canonical_json_bytes,
)
from societyir.semantics.ssinfra_lowering import _STALENESS_STRICTNESS


BENCHMARKS_DIR = Path(__file__).resolve().parent.parent / "societyir" / "benchmarks"

ALL_SIX_BENCHMARKS: tuple[str, ...] = (
    "stock_exchange_twinmarket.societyir.json",
    "medical_insurance_reform.societyir.json",
    "labor_housing_matching.societyir.json",
    "collective_governance_ostrom.societyir.json",
    "xiaohongshu_media_feed.societyir.json",
    "opinion_complex_contagion.societyir.json",
)


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _load_benchmark(filename: str) -> dict[str, Any]:
    path = BENCHMARKS_DIR / filename
    assert path.is_file(), f"Missing benchmark file: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _minimal_world(
    *,
    world_id: str = "rc1_gate_world",
    institutions: dict[str, Any] | None = None,
    resources: dict[str, Any] | None = None,
    types: dict[str, Any] | None = None,
    intents: dict[str, Any] | None = None,
    decisions: dict[str, Any] | None = None,
    observations: dict[str, Any] | None = None,
    communication: dict[str, Any] | None = None,
    public_state: dict[str, Any] | None = None,
    events: list[dict[str, Any]] | None = None,
    invariants: list[dict[str, Any]] | None = None,
    population: dict[str, Any] | None = None,
    total_ticks: int = 4,
    max_microsteps: int = 16,
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "ir_version": "1.0",
        "metadata": {
            "world_id": world_id,
            "root_seed": 202604,
            "determinism_level": "R2_SEEDED_REEXEC",
        },
        "types": types
        if types is not None
        else {
            "CNY": {"name": "CNY", "kind": "fixed", "unit": "CNY", "scale": 2},
            "Shares": {"name": "Shares", "kind": "count", "unit": "Shares", "scale": 0},
            "Beds": {"name": "Beds", "kind": "count", "unit": "Beds", "scale": 0},
            "Slots": {"name": "Slots", "kind": "count", "unit": "Slots", "scale": 0},
            "CPRUnit": {"name": "CPRUnit", "kind": "count", "unit": "CPRUnit", "scale": 0},
        },
        "population": population
        if population is not None
        else {
            "mode": "exact_quota_stratified",
            "total_agents": 8,
            "roles": {"citizen": {"role_id": "citizen", "weight": 1}},
            "default_ledgers": {"cash": 50_000, "shares": 50},
        },
        "resources": resources
        if resources is not None
        else {
            "cash": {"name": "cash", "asset": "CNY", "kind": "CONSERVED", "unit": "CNY"},
            "shares": {"name": "shares", "asset": "Shares", "kind": "CONSERVED", "unit": "Shares"},
        },
        "public_state": public_state
        if public_state is not None
        else {
            "market_halted": False,
            "ref_price": 100,
            "last_price": 100,
            "prev_price": 95,
            "fundamental_value": 108,
            "last_return_bp": 0,
            "market_return_bp": 0,
            "best_bid": 99,
            "best_ask": 101,
            "reserve_ratio_bp": 2000,
            "cpr_stock:cpr_stock": 500,
        },
        "clock": {
            "unit": "tick",
            "total_ticks": total_ticks,
            "max_microsteps": max_microsteps,
        },
        "institutions": institutions
        if institutions is not None
        else {
            "market": {
                "institution_id": "market",
                "kernel": "std.auction.uniform_call@1",
                "resource_scope": ["cash", "shares"],
            }
        },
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


def _macro_world_for(macro_id: str) -> dict[str, Any]:
    resources = {
        "cash": {"name": "cash", "asset": "CNY", "kind": "CONSERVED", "unit": "CNY"},
        "shares": {"name": "shares", "asset": "Shares", "kind": "CONSERVED", "unit": "Shares"},
        "insurance_pool": {
            "name": "insurance_pool",
            "asset": "CNY",
            "kind": "CONSERVED",
            "unit": "CNY",
            "initial_minor_units": 500_000,
        },
        "hospital_beds": {
            "name": "hospital_beds",
            "asset": "Beds",
            "kind": "CAPACITATED",
            "unit": "Beds",
            "capacity": 100,
        },
        "tax_pool": {"name": "tax_pool", "asset": "CNY", "kind": "CONSERVED", "unit": "CNY"},
        "service_slots": {
            "name": "service_slots",
            "asset": "Slots",
            "kind": "CAPACITATED",
            "unit": "Slots",
            "capacity": 50,
        },
        "cpr_stock": {
            "name": "cpr_stock",
            "asset": "CPRUnit",
            "kind": "CAPACITATED",
            "unit": "CPRUnit",
            "capacity": 1000,
        },
        "sanction_pool": {"name": "sanction_pool", "asset": "CNY", "kind": "CONSERVED", "unit": "CNY"},
        "bank_reserve": {
            "name": "bank_reserve",
            "asset": "CNY",
            "kind": "CONSERVED",
            "unit": "CNY",
            "initial_minor_units": 500_000,
        },
    }
    comm = {
        "layers": {
            "social": {"layer_id": "social", "generator": "sbm_community"},
        }
    }
    params_by_macro: dict[str, dict[str, Any]] = {
        "macro.stock_call_auction@1": {"cash_resource": "cash", "shares_resource": "shares", "enable_circuit_breaker": True},
        "macro.continuous_lob@1": {"cash_resource": "cash", "shares_resource": "shares"},
        "macro.bilateral_market_match@1": {"settlement_resource": "cash"},
        "macro.tax_and_redistribute@1": {"tax_pool_resource": "tax_pool", "tax_rate_bp": 2000},
        "macro.medical_reimbursement@1": {"pool_resource": "insurance_pool", "capacity_resource": "hospital_beds"},
        "macro.collective_quorum_vote@1": {"quorum_bp": 5000, "threshold_bp": 5000},
        "macro.capacity_rationing@1": {"capacity_resource": "service_slots"},
        "macro.circuit_breaker@1": {"trigger_threshold_bp": 700, "cooldown_ticks": 2},
        "macro.social_feed_promotion@1": {"graph_layer": "social"},
        "macro.ostrom_cpr_governance@1": {"cpr_resource": "cpr_stock", "sanction_resource": "sanction_pool"},
        "macro.network_rewiring@1": {"graph_layer": "social", "max_degree": 50},
        "macro.complex_contagion_diffusion@1": {"graph_layer": "social"},
        "macro.reputation_ema_decay@1": {"alpha_bp": 2000},
        "macro.endogenous_bank_run@1": {"reserve_resource": "bank_reserve", "graph_layer": "social"},
    }
    return _minimal_world(
        world_id=f"g1_macro_{macro_id.replace('.', '_').replace('@', '_')}",
        resources=resources,
        communication=comm,
        institutions={
            "inst_macro": {
                "institution_id": "inst_macro",
                "macro": macro_id,
                "params": params_by_macro[macro_id],
            }
        },
    )


def _trading_world_for_atomicity(
    *,
    invariants: list[dict[str, Any]] | None = None,
    events: list[dict[str, Any]] | None = None,
    enforce_balances: bool = True,
    max_microsteps: int = 16,
    buyer_cash: int = 50_000,
) -> dict[str, Any]:
    agents = [
        {
            "agent_id": "buyer_0",
            "role": "trader",
            "strategy": "value",
            "balances": {"cash": buyer_cash, "SHARE_A": 0},
        },
        {
            "agent_id": "seller_0",
            "role": "trader",
            "strategy": "value",
            "balances": {"cash": 50_000, "SHARE_A": 100},
        },
    ]
    return {
        "world_id": "g2_atomicity_market",
        "seed": 4242,
        "clock": {"total_ticks": 4, "max_microsteps": max_microsteps},
        "public_state": {
            "symbol": "SHARE_A",
            "last_price": 100,
            "prev_price": 100,
            "fundamental_value": 100,
            "p_ref": 100,
        },
        "population": {"agents": agents},
        "resources": {
            "cash": {"asset": "cash", "kind": "CONSERVED"},
            "SHARE_A": {"asset": "SHARE_A", "kind": "CONSERVED"},
        },
        "intents": {
            "place_order": {"roles": ["trader"]},
            "hold": {"roles": ["trader"]},
        },
        "institutions": {
            "call_auction": {
                "institution_id": "call_auction",
                "kernel": "std.auction.uniform_call@1",
                "input_intents": ["place_order"],
                "resource_scope": ["cash", "SHARE_A"],
                "params": {
                    "asset_id": "SHARE_A",
                    "cash_asset": "cash",
                    "p_ref": 100,
                    "p_min": 50,
                    "p_max": 200,
                    "allocation_policy": "PRO_RATA",
                    "enforce_balances": enforce_balances,
                },
            }
        },
        "events": events or [],
        "invariants": invariants
        if invariants is not None
        else [
            {"kind": "balanced_journal", "asset": "cash"},
            {"kind": "nonnegative", "asset": "cash"},
            {"kind": "balanced_journal", "asset": "SHARE_A"},
            {"kind": "nonnegative", "asset": "SHARE_A"},
        ],
    }


class _FixedActionPolicy:
    """Stateless test helper returning a fixed intent/payload per agent_id."""

    def __init__(self, mapping: Mapping[str, tuple[str, dict[str, Any]]]) -> None:
        self._mapping = {k: (v[0], copy.deepcopy(v[1])) for k, v in mapping.items()}

    def decide(
        self,
        agent_id: str,
        role: str,
        observation: dict[str, Any],
        action_space: dict[str, Any],
        rng: AddressedRNG,
        logical_time: tuple[int, int, int],
    ) -> tuple[str, dict[str, Any], dict[str, float]]:
        if agent_id in self._mapping:
            intent, payload = self._mapping[agent_id]
            return intent, copy.deepcopy(payload), {intent: 1.0}
        return "hold", {}, {"hold": 1.0}


def _collect_persisted_extra_state(engine: ReferenceEngine, final_snapshot: Any) -> dict[str, Any]:
    """Read persisted non-agent/non-public entity stores (e.g. arrears_iou, contract)."""
    merged: dict[str, Any] = {}
    snap_extra = getattr(final_snapshot, "extra_state", None)
    sources = (
        snap_extra.get("extra_records") if isinstance(snap_extra, Mapping) else None,
        getattr(engine, "_extra_records", None),
        getattr(engine, "extra_records", None),
        snap_extra,
        getattr(engine, "extra_state", None),
        getattr(engine, "_extra_state", None),
        getattr(final_snapshot, "public_state", None),
    )
    for src in sources:
        if isinstance(src, Mapping):
            for k, v in src.items():
                if k not in merged:
                    merged[k] = v
    return merged


# ===========================================================================
# GATE G1 — Semantic Preservation
# ===========================================================================


def test_g1_all_14_macros_compile_and_execute() -> None:
    assert len(MACRO_REGISTRY) == 14
    for macro_id in sorted(MACRO_REGISTRY.keys()):
        spec = _macro_world_for(macro_id)
        compiled = compile_world(spec)
        assert isinstance(compiled, CompiledWorld)
        assert compiled.desugar_trace[0]["macro_id"] == macro_id
        for idef in compiled.canonical_spec["institutions"].values():
            assert "macro" not in idef and "macro_ref" not in idef

        engine = ReferenceEngine(compiled)
        res = engine.run(ticks=1)
        assert res.invariant_violations == [], (
            f"Macro {macro_id} produced invariant violations: {res.invariant_violations}"
        )


def test_g1_complex_contagion_diffusion_macro_executes_on_k8() -> None:
    spec = _minimal_world(
        world_id="g1_complex_contagion_macro_exec",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 4,
            "roles": {
                "seed": {"role_id": "seed", "quota": 2},
                "citizen": {"role_id": "citizen", "quota": 2},
            },
            "strata": [
                {
                    "name": "seed",
                    "role": "seed",
                    "prefix": "seed",
                    "weight": 2,
                    "attributes": {"activated": True, "frac_thresh_bp": 2000, "abs_thresh": 2},
                },
                {
                    "name": "citizen",
                    "role": "citizen",
                    "prefix": "cit",
                    "weight": 2,
                    "attributes": {"activated": False, "frac_thresh_bp": 2000, "abs_thresh": 2},
                },
            ],
        },
        communication={
            "layers": {
                "social": {"layer_id": "social", "generator": "cliques", "params": {"partition_by": "role"}},
            }
        },
        intents={"spread_signal": {"allowed_roles": ["seed", "citizen"]}},
        institutions={
            "diff_inst": {
                "institution_id": "diff_inst",
                "macro": "macro.complex_contagion_diffusion@1",
                "params": {
                    "graph_layer": "social",
                    "in_edges": {
                        "cit_0000": [["seed_0000", 5000], ["seed_0001", 5000]],
                        "cit_0001": [["seed_0000", 5000], ["cit_0000", 5000]],
                    },
                    "default_frac_thresh_bp": 2000,
                    "default_abs_thresh": 2,
                },
            }
        },
    )
    compiled = compile_world(spec)
    engine = ReferenceEngine(compiled)
    res = engine.run(ticks=2)
    assert res.invariant_violations == []
    step_facts = [f for f in res.facts if f.schema == "flow.complex_contagion.step"]
    assert len(step_facts) >= 2
    assert any(f.payload.get("newly_activated_count", 0) > 0 for f in step_facts)


def test_g1_unknown_adapter_raises_compile_error() -> None:
    spec = _minimal_world(
        world_id="g1_unknown_adapter",
        institutions={
            "bad_seq": {
                "institution_id": "bad_seq",
                "resource_scope": ["cash"],
                "combinator": {
                    "op": "sequential",
                    "adapter": "nonexistent_ghost_adapter_v99",
                    "steps": [
                        {"kernel": "std.allocate.capacity@1"},
                        {"kernel": "std.formula_budgeted@1"},
                    ],
                },
            }
        },
    )
    with pytest.raises(CompileError) as exc_info:
        compile_world(spec)
    assert exc_info.value.code == "UNKNOWN_ADAPTER"


def test_g1_lowering_never_relaxes_staleness_k6_and_nested_k4() -> None:
    # Case A: K6 default (DYNAMIC_TIGHTEN) and explicit STRICT_LOGICAL_BATCH must NEVER relax
    spec_k6 = _minimal_world(
        world_id="g1_k6_staleness",
        institutions={
            "feed_default": {
                "institution_id": "feed_default",
                "kernel": "std.rank.feed_exposure@1",
            },
            "feed_strict": {
                "institution_id": "feed_strict",
                "kernel": "std.rank.feed_exposure@1",
                "staleness_class": "STRICT_LOGICAL_BATCH",
                "order": 2,
            },
        },
    )
    cw_k6 = compile_world(spec_k6)
    plan_k6 = lower_to_ssinfra_plan(cw_k6)
    for iid, comp_cls_str in cw_k6.staleness_map.items():
        low_cls_str = plan_k6["mechanism_staleness"][iid]["staleness_class"]
        assert _STALENESS_STRICTNESS[StalenessClass(low_cls_str)] <= _STALENESS_STRICTNESS[StalenessClass(comp_cls_str)], (
            f"Lowering relaxed {iid}: compiled={comp_cls_str} -> lowered={low_cls_str}"
        )
    assert plan_k6["mechanism_staleness"]["feed_default"]["staleness_class"] != StalenessClass.BOUNDED_STALENESS_OK.value
    assert plan_k6["mechanism_staleness"]["feed_strict"]["staleness_class"] == StalenessClass.STRICT_LOGICAL_BATCH.value

    # Case B: Nested K4 inside a sequential combinator MUST preserve EXPLICIT_ORDER
    spec_nested_k4 = _minimal_world(
        world_id="g1_nested_k4_staleness",
        institutions={
            "seq_lob_vote": {
                "institution_id": "seq_lob_vote",
                "resource_scope": ["cash", "shares"],
                "combinator": {
                    "op": "sequential",
                    "steps": [
                        {"kernel": "std.lob.continuous@1"},
                        {"kernel": "std.vote.collective@1"},
                    ],
                },
            }
        },
    )
    cw_k4 = compile_world(spec_nested_k4)
    assert cw_k4.staleness_map["seq_lob_vote"] == StalenessClass.EXPLICIT_ORDER.value
    plan_k4 = lower_to_ssinfra_plan(cw_k4)
    assert plan_k4["mechanism_staleness"]["seq_lob_vote"]["staleness_class"] == StalenessClass.EXPLICIT_ORDER.value
    assert plan_k4["mechanism_staleness"]["seq_lob_vote"]["requires_explicit_logical_order"] is True


def test_g1_k3_zero_volume_tick_patches_clearing_volume_to_zero() -> None:
    k3 = UniformCallAuctionKernel()
    rng = AddressedRNG(1001)
    params = {"asset_id": "SHARE_A", "cash_asset": "cash", "p_ref": 100}

    # Tick 0: crossing buy/sell -> clearing_volume == 5
    p0 = k3.resolve(
        FrozenView(tick=0, public_state={"p_ref": 100}),
        (
            Intent("b0", "buyer", "place_order", {"side": "BUY", "price": 105, "qty": 5}, (0, 2, 0)),
            Intent("s0", "seller", "place_order", {"side": "SELL", "price": 100, "qty": 5}, (0, 2, 0)),
        ),
        ResourceEnvelope(),
        params,
        rng,
    )
    assert p0.certificate.summary["clearing_volume"] == 5

    # Tick 1: non-crossing orders -> clearing_volume MUST patch to 0 (no stale residue!)
    p1 = k3.resolve(
        FrozenView(tick=1, public_state={"p_ref": 100, "clearing_volume:SHARE_A": 5}),
        (
            Intent("b1", "buyer", "place_order", {"side": "BUY", "price": 90, "qty": 5}, (1, 2, 0)),
            Intent("s1", "seller", "place_order", {"side": "SELL", "price": 110, "qty": 5}, (1, 2, 0)),
        ),
        ResourceEnvelope(),
        params,
        rng,
    )
    assert p1.certificate.summary["clearing_volume"] == 0
    vol_muts = [m for m in p1.mutations if m.field == "clearing_volume:SHARE_A"]
    assert vol_muts and vol_muts[-1].value == 0


# ===========================================================================
# GATE G2 — Full-Tick Atomicity & Feasibility
# ===========================================================================


def test_g2_full_tick_atomicity_custom_assert_failure() -> None:
    spec = _trading_world_for_atomicity(
        invariants=[
            {"kind": "balanced_journal", "asset": "cash"},
            {"kind": "nonnegative", "asset": "cash"},
            {"kind": "custom_assert", "name": "always_false_gate", "expr": "False"},
        ]
    )
    policy = _FixedActionPolicy(
        {
            "buyer_0": ("place_order", {"symbol": "SHARE_A", "side": "BUY", "price": 100, "qty": 5}),
            "seller_0": ("place_order", {"symbol": "SHARE_A", "side": "SELL", "price": 100, "qty": 5}),
        }
    )
    engine = ReferenceEngine(spec, policies=policy)
    before = engine.complete_state_digest()

    with pytest.raises(InvariantViolationError):
        engine.step_tick()

    assert engine.complete_state_digest() == before


def test_g2_full_tick_atomicity_microstep_overflow() -> None:
    spec = _trading_world_for_atomicity(
        max_microsteps=2,
        events=[
            {
                "event_id": "trig_infinite_cascade",
                "kind": "trigger_emit",
                "guard": "True",
                "topic": "cascade_step",
                "delay_ticks": 0,
                "repeatable": True,
                "max_microsteps": 2,
                "overflow": "abort_with_trace",
                "payload": {"public_state": {"cascade_flag": True}},
            },
        ],
    )
    policy = _FixedActionPolicy(
        {
            "buyer_0": ("place_order", {"symbol": "SHARE_A", "side": "BUY", "price": 100, "qty": 5}),
            "seller_0": ("place_order", {"symbol": "SHARE_A", "side": "SELL", "price": 100, "qty": 5}),
        }
    )
    engine = ReferenceEngine(spec, policies=policy)
    before = engine.complete_state_digest()

    with pytest.raises(MicrostepOverflowError):
        engine.step_tick()

    assert engine.complete_state_digest() == before


def test_g2_full_tick_atomicity_ledger_overdraft() -> None:
    # buyer_0 has only 100 cash, attempts to buy 5 shares @ 100 = 500 with enforce_balances=False
    spec = _trading_world_for_atomicity(enforce_balances=False, buyer_cash=100)
    policy = _FixedActionPolicy(
        {
            "buyer_0": ("place_order", {"symbol": "SHARE_A", "side": "BUY", "price": 100, "qty": 5}),
            "seller_0": ("place_order", {"symbol": "SHARE_A", "side": "SELL", "price": 100, "qty": 5}),
        }
    )
    engine = ReferenceEngine(spec, policies=policy)
    before = engine.complete_state_digest()

    with pytest.raises((LedgerBoundsError, InvariantViolationError)):
        engine.step_tick()

    assert engine.complete_state_digest() == before


def test_g2_k4_cancel_rejects_non_owner() -> None:
    k4 = ContinuousLOBKernel()
    rng = AddressedRNG(2001)
    view = FrozenView(tick=1)

    rest_sell = Intent(
        "ord_sell_1", "seller_a", "order", {"side": "SELL", "price": 100, "qty": 5}, (1, 2, 0), logical_seq=0
    )
    rogue_cancel = Intent(
        "cxl_rogue",
        "attacker_b",
        "cancel",
        {"action": "CANCEL", "order_id": "ord_sell_1"},
        (1, 2, 0),
        logical_seq=1,
    )
    follow_buy = Intent(
        "ord_buy_1", "buyer_c", "order", {"side": "BUY", "price": 100, "qty": 5}, (1, 2, 0), logical_seq=2
    )

    plan = k4.resolve(view, (rest_sell, rogue_cancel, follow_buy), ResourceEnvelope(), {"asset_id": "SHARE_A"}, rng)
    assert plan.certificate.valid
    out_by_id = {o.intent_id: o for o in plan.outcomes}
    assert out_by_id["cxl_rogue"].status == "REJECTED"
    assert out_by_id["ord_buy_1"].filled_qty == 5  # resting order survived attacker cancel

    # Owner cancel succeeds
    owner_cancel = Intent(
        "cxl_owner",
        "seller_a",
        "cancel",
        {"action": "CANCEL", "order_id": "ord_sell_1"},
        (1, 2, 0),
        logical_seq=1,
    )
    plan2 = k4.resolve(view, (rest_sell, owner_cancel, follow_buy), ResourceEnvelope(), {"asset_id": "SHARE_A"}, rng)
    out2 = {o.intent_id: o for o in plan2.outcomes}
    assert out2["cxl_owner"].status == "CANCELLED"
    assert out2["ord_buy_1"].filled_qty == 0


def test_g2_k5_settle_contracts_false_emits_zero_postings() -> None:
    k5 = BilateralMatchingKernel()
    rng = AddressedRNG(2002)
    view = FrozenView(tick=1)
    intents = (
        Intent("w1", "worker1", "submit_preferences", {"side": "PROPOSER", "preferences": ["firmA"]}, (1, 2, 0)),
        Intent(
            "f1",
            "firmA",
            "submit_preferences",
            {"side": "RECEIVER", "capacity": 1, "preferences": ["worker1"], "wage": 500},
            (1, 2, 0),
        ),
    )

    for method in ("deferred_acceptance", "greedy"):
        params: dict[str, Any] = {
            "method": method,
            "settle_contracts": False,
            "default_contract_amount": 500,
        }
        if method == "greedy":
            params["edges"] = [
                {
                    "proposer_id": "worker1",
                    "receiver_id": "firmA",
                    "surplus": 1000,
                    "contract_amount": 500,
                }
            ]
        plan = k5.resolve(view, intents, ResourceEnvelope(), params, rng)
        assert plan.certificate.valid
        assert plan.certificate.summary["matched_pairs"] == 1
        assert plan.postings == (), f"settle_contracts=False emitted postings in {method}: {plan.postings}"


def test_g2_k7_rejects_mismatched_proposal_id() -> None:
    k7 = CollectiveChoiceKernel()
    rng = AddressedRNG(2003)
    view = FrozenView(tick=1)
    ballots = (
        Intent("b1", "a1", "cast_vote", {"proposal_id": "prop_A", "choice": "YES"}, (1, 2, 0)),
        Intent("b2", "a2", "cast_vote", {"proposal_id": "prop_B", "choice": "YES"}, (1, 2, 0)),
        Intent("b3", "a3", "cast_vote", {"proposal_id": "prop_A", "choice": "NO"}, (1, 2, 0)),
    )
    plan = k7.resolve(
        view,
        ballots,
        ResourceEnvelope(),
        {
            "proposal_id": "prop_A",
            "eligible_voters": ["a1", "a2", "a3"],
            "quorum_bp": 5000,
            "threshold_bp": 5000,
        },
        rng,
    )
    assert plan.certificate.valid
    out_by_id = {o.intent_id: o for o in plan.outcomes}
    assert out_by_id["b2"].status == "REJECTED"
    assert plan.certificate.summary["w_cast"] == 2
    assert plan.certificate.summary["w_yes"] == 1
    assert plan.certificate.summary["w_no"] == 1


def test_g2_k1_arrears_iou_and_k5_contract_persist_in_engine_state() -> None:
    # Part A: K1 QUEUE_ARREARS must persist arrears_iou in engine state
    k1_spec = {
        "world_id": "g2_k1_arrears_persist",
        "seed": 2004,
        "clock": {"total_ticks": 1, "max_microsteps": 8},
        "public_state": {},
        "population": {
            "agents": [
                {
                    "agent_id": "pat_1",
                    "role": "patient",
                    "rem_deductible_cent": 0,
                    "copay_bp": 2000,
                    "rem_cap_cent": 100_000,
                    "balances": {"cash": 5000},
                },
                {"agent_id": "hosp_1", "role": "hospital", "balances": {"cash": 1000}},
            ]
        },
        "resources": {
            "cash": {"asset": "cash", "kind": "CONSERVED"},
            "insurance_pool": {"asset": "cash", "kind": "CONSERVED", "initial_minor_units": 300},
        },
        "intents": {"claim": {"roles": ["patient"]}, "noop": {"roles": ["hospital"]}},
        "institutions": {
            "med_fund": {
                "institution_id": "med_fund",
                "kernel": "std.formula_budgeted@1",
                "input_intents": ["claim"],
                "resource_scope": ["cash", "insurance_pool"],
                "params": {
                    "mode": "medical_reimbursement",
                    "asset": "cash",
                    "fund_account": "insurance_pool",
                    "default_copay_bp": 2000,
                    "insolvency_policy": "QUEUE_ARREARS",
                },
            }
        },
        "invariants": [{"kind": "balanced_journal", "asset": "cash"}],
    }
    # Bill=1000 -> patient pays 200, insurer owes 800, fund has 300 -> arrears_iou = 500!
    k1_pol = _FixedActionPolicy(
        {
            "pat_1": ("claim", {"bill_cent": 1000, "hospital_id": "hosp_1"}),
            "hosp_1": ("noop", {}),
        }
    )
    eng_k1 = ReferenceEngine(k1_spec, policies=k1_pol)
    res_k1 = eng_k1.run(ticks=1)
    assert res_k1.invariant_violations == []
    extra_k1 = _collect_persisted_extra_state(eng_k1, res_k1.final_snapshot)
    assert "arrears_iou" in extra_k1 and len(extra_k1["arrears_iou"]) >= 1, (
        f"K1 arrears_iou was dropped instead of persisted! extra_state keys={list(extra_k1.keys())}"
    )

    # Part B: K5 matched contract must persist in engine state
    k5_spec = {
        "world_id": "g2_k5_contract_persist",
        "seed": 2005,
        "clock": {"total_ticks": 1, "max_microsteps": 8},
        "public_state": {},
        "population": {
            "agents": [
                {"agent_id": "w1", "role": "worker", "balances": {"cash": 1000}},
                {"agent_id": "f1", "role": "firm", "balances": {"cash": 5000}},
            ]
        },
        "resources": {"cash": {"asset": "cash", "kind": "CONSERVED"}},
        "intents": {"submit_preferences": {"roles": ["worker", "firm"]}},
        "institutions": {
            "labor_mkt": {
                "institution_id": "labor_mkt",
                "kernel": "std.match.bilateral@1",
                "input_intents": ["submit_preferences"],
                "resource_scope": ["cash"],
                "params": {
                    "market_id": "mkt_1",
                    "method": "deferred_acceptance",
                    "cash_asset": "cash",
                    "settle_contracts": True,
                    "payer_side": "RECEIVER",
                },
            }
        },
        "invariants": [{"kind": "balanced_journal", "asset": "cash"}],
    }
    k5_pol = _FixedActionPolicy(
        {
            "w1": ("submit_preferences", {"side": "PROPOSER", "preferences": ["f1"]}),
            "f1": ("submit_preferences", {"side": "RECEIVER", "capacity": 1, "preferences": ["w1"], "wage": 500}),
        }
    )
    eng_k5 = ReferenceEngine(k5_spec, policies=k5_pol)
    res_k5 = eng_k5.run(ticks=1)
    assert res_k5.invariant_violations == []
    extra_k5 = _collect_persisted_extra_state(eng_k5, res_k5.final_snapshot)
    assert "contract" in extra_k5 and len(extra_k5["contract"]) >= 1, (
        f"K5 contract was dropped instead of persisted! extra_state keys={list(extra_k5.keys())}"
    )


# ===========================================================================
# GATE G3 — Reference Monitor & Unit Safety
# ===========================================================================


def test_g3_unit_safety_subscript_bypass_rejected() -> None:
    units = {
        "self.cash": "Money[CNY]",
        "self.shares": "Count[Shares]",
    }
    with pytest.raises(SafeExprError):
        check_unit_compatibility('self.cash + self["shares"]', units)
    with pytest.raises(SafeExprError):
        check_unit_compatibility("self.cash + self['shares']", units)


def test_g3_safe_expr_unhashable_subscript_raises_safe_expr_error() -> None:
    evaluator = SafeExprEvaluator()
    with pytest.raises(SafeExprError):
        evaluator.evaluate("public[[]]", {"public": {}})


def test_g3_ostrom_harvest_qty_41_rejected_at_phase3() -> None:
    spec = _load_benchmark("collective_governance_ostrom.societyir.json")
    cw = compile_world(spec)

    class _OverharvestPolicy:
        def decide(
            self,
            agent_id: str,
            role: str,
            observation: dict[str, Any],
            action_space: dict[str, Any],
            rng: AddressedRNG,
            logical_time: tuple[int, int, int],
        ) -> tuple[str, dict[str, Any], dict[str, float]]:
            return "harvest_cpr", {"action": "HARVEST", "harvest_qty": 41}, {"harvest_cpr": 1.0}

    eng = ReferenceEngine(cw, policies=_OverharvestPolicy())
    res = eng.run(ticks=1)
    assert res.invariant_violations == []

    # Every agent's harvest_qty=41 intent MUST be rejected at Phase 3
    for aid, attrs in res.final_snapshot.agent_attrs.items():
        assert attrs["last_outcome"] is not None, f"Missing outcome for {aid}"
        assert attrs["last_outcome"]["status"] == "REJECTED", (
            f"Expected Phase 3 REJECTED for harvest_qty=41 on {aid}, got {attrs['last_outcome']}"
        )

    cpr_facts = [f for f in res.facts if f.schema == "flow.cpr.harvest_sanction"]
    assert all(f.payload.get("total_harvested", 0) == 0 for f in cpr_facts)


def test_g3_strict_public_fields_observation_projection() -> None:
    captured_obs: dict[str, dict[str, Any]] = {}

    class _SpyPolicy:
        def decide(
            self,
            agent_id: str,
            role: str,
            observation: dict[str, Any],
            action_space: dict[str, Any],
            rng: AddressedRNG,
            logical_time: tuple[int, int, int],
        ) -> tuple[str, dict[str, Any], dict[str, float]]:
            captured_obs[agent_id] = copy.deepcopy(observation)
            return "noop", {}, {"noop": 1.0}

    spec = _minimal_world(
        world_id="g3_strict_obs_projection",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": 1,
            "roles": {"hospital": {"role_id": "hospital", "quota": 1}},
            "strata": [
                {
                    "name": "hospital",
                    "role": "hospital",
                    "prefix": "hosp",
                    "weight": 1,
                    "attributes": {"name": "General", "secret_internal": 42},
                }
            ],
            "default_ledgers": {"cash": 1000},
        },
        public_state={
            "reimbursement_rate_bp": 7000,
            "copay_rate": 0.3,
            "hospitals": [{"id": "hosp_0000", "fee": 9000}],
            "classified_audit_flag": True,
        },
        observations={
            "hospital": {
                "view_id": "hospital",
                "role": "hospital",
                "public_fields": ["reimbursement_rate_bp", "copay_rate"],
                "self_fields": ["name"],
                "ledgers": ["cash"],
            }
        },
        intents={"noop": {"allowed_roles": ["hospital"]}},
        institutions={
            "dummy_vote": {
                "institution_id": "dummy_vote",
                "kernel": "std.vote.collective@1",
                "intent_types": ["noop"],
            }
        },
    )
    cw = compile_world(spec)
    ReferenceEngine(cw, policies=_SpyPolicy()).run(ticks=1)
    assert len(captured_obs) == 1
    pub = next(iter(captured_obs.values()))["public"]
    assert pub.get("reimbursement_rate_bp") == 7000
    assert pub.get("copay_rate") == 0.3
    assert "hospitals" not in pub, f"Unlisted public field 'hospitals' leaked into hospital obs: {pub}"
    assert "classified_audit_flag" not in pub, f"Unlisted public field leaked: {pub}"


def test_g3_bogus_partition_ownership_caught_by_write_skew_conflict() -> None:
    spec = _minimal_world(
        world_id="g3_bogus_partition_ownership",
        institutions={
            "inst_a": {
                "institution_id": "inst_a",
                "kernel": "std.formula_budgeted@1",
                "resource_scope": ["cash"],
                "partition_ownership": {"label": ["A"]},
            },
            "inst_b": {
                "institution_id": "inst_b",
                "kernel": "std.formula_budgeted@1",
                "resource_scope": ["cash"],
                "partition_ownership": {"label": ["B"]},
            },
        },
    )
    with pytest.raises(CompileError) as exc_info:
        compile_world(spec)
    assert exc_info.value.code == "WRITE_SKEW_CONFLICT"


def test_g3_circular_institution_depends_on_caught_by_institution_cycle() -> None:
    spec = _minimal_world(
        world_id="g3_institution_cycle",
        institutions={
            "inst_a": {
                "institution_id": "inst_a",
                "kernel": "std.vote.collective@1",
                "depends_on": ["inst_b"],
            },
            "inst_b": {
                "institution_id": "inst_b",
                "kernel": "std.rank.feed_exposure@1",
                "depends_on": ["inst_a"],
            },
        },
    )
    with pytest.raises(CompileError) as exc_info:
        compile_world(spec)
    assert exc_info.value.code == "INSTITUTION_CYCLE"


def test_g3_frozen_view_blocks_mutating_nested_list_dicts() -> None:
    view = FrozenView(
        tick=1,
        public_state={"hospitals": [{"id": "hosp_01", "fee": 10_000}]},
    )
    hospitals = view.public_state["hospitals"]
    assert isinstance(hospitals, tuple), f"Nested list in FrozenView must be tuple, got {type(hospitals).__name__}"
    with pytest.raises(TypeError):
        hospitals[0]["fee"] = 0  # type: ignore[index]
    assert view.public_state["hospitals"][0]["fee"] == 10_000


# ===========================================================================
# GATE G4 — Counterfactual Isolation
# ===========================================================================


def test_g4_zero_intervention_fork_exact_zero_delta() -> None:
    spec = _trading_world_for_atomicity()
    policy = RulePolicy({"domain": "stock_trading", "threshold_bp": 50})
    engine = ReferenceEngine(spec, policies=policy)
    engine.run(ticks=5)

    cf = engine.fork_and_intervene(fork_tick=2, intervention_patch={}, end_tick=5)
    assert cf.baseline.merkle_root == cf.treatment.merkle_root
    assert cf.baseline.trajectory_digests == cf.treatment.trajectory_digests
    for row in cf.paired_deltas:
        for k, v in row.items():
            if k != "tick":
                assert v == 0, f"Non-zero delta on zero-intervention fork for {k} at tick {row.get('tick')}: {v}"
    for k, v in cf.final_delta.items():
        assert v == 0, f"Non-zero final_delta on zero-intervention fork for {k}: {v}"


def test_g4_event_queue_cancel_and_reschedule_no_resurrection() -> None:
    q = EventQueue(max_microsteps=8, max_events_per_tick=100)
    t0 = SuperdenseTime(0, 0, 0)

    ev_old = ScheduledEvent("E", (5, 0, 0), "shock", {"version": "old"})
    ev_new = ScheduledEvent("E", (10, 0, 0), "shock", {"version": "new"})

    q.schedule(ev_old, t0)
    assert q.cancel("E") is True
    q.schedule(ev_new, t0)

    # Tick 5 MUST NOT resurrect the cancelled old event!
    due_5 = q.pop_tick_phase(5, 0)
    assert due_5 == [], f"Cancelled event resurrected at tick 5: {due_5}"

    # Tick 10 MUST deliver the newly scheduled event cleanly
    due_10 = q.pop_tick_phase(10, 0)
    assert len(due_10) == 1
    assert due_10[0].event_id == "E"
    assert due_10[0].payload["version"] == "new"


def test_g4_medical_candidate_level_crn_isolation() -> None:
    sigma = 0.85
    policy = RulePolicy(
        {
            "domain": "medical",
            "strategy": "cost_sensitive",
            "severity_threshold": 0.1,
            "cost_weight": 0.1,
            "provider_choice_noise": sigma,
        }
    )
    rng = AddressedRNG(experiment_seed=202605, coupling_group="med_crn")

    # Hospital A unaffordable (eff_oop=25000 > cash=20000) vs affordable (eff_oop=19000 <= cash, very poor quality)
    # Hospital B vs Hospital C selection MUST remain 100% identical across all 80 patients and all provider orderings!
    h_b = {"id": "hosp_B", "fee": 10_000, "quality": 1.0, "wait_time": 1.0}
    h_c = {"id": "hosp_C", "fee": 10_000, "quality": 1.0, "wait_time": 1.0}

    obs_a_unaffordable = {
        "self": {"severity": 0.9, "cash": 20_000},
        "public": {
            "copay_rate": 0.5,
            "visit_fee": 10_000,
            "hospitals": [{"id": "hosp_A", "fee": 50_000, "quality": 1.0, "wait_time": 1.0}, h_b, h_c],
        },
    }
    obs_a_affordable = {
        "self": {"severity": 0.9, "cash": 20_000},
        "public": {
            "copay_rate": 0.5,
            "visit_fee": 10_000,
            "hospitals": [{"id": "hosp_A", "fee": 38_000, "quality": -100.0, "wait_time": 1.0}, h_b, h_c],
        },
    }
    obs_reversed = {
        "self": {"severity": 0.9, "cash": 20_000},
        "public": {
            "copay_rate": 0.5,
            "visit_fee": 10_000,
            "hospitals": [h_c, h_b, {"id": "hosp_A", "fee": 38_000, "quality": -100.0, "wait_time": 1.0}],
        },
    }

    action_space = {"actions": ["seek_care", "self_care"]}
    seen_choices: set[str] = set()
    for i in range(80):
        aid = f"pat_{i:03d}"
        a1, p1, _ = policy.decide(aid, "rural_low", obs_a_unaffordable, action_space, rng, (4, 2, 0))
        a2, p2, _ = policy.decide(aid, "rural_low", obs_a_affordable, action_space, rng, (4, 2, 0))
        a3, p3, _ = policy.decide(aid, "rural_low", obs_reversed, action_space, rng, (4, 2, 0))
        assert a1 == a2 == a3 == "seek_care"
        assert p1["provider_id"] == p2["provider_id"] == p3["provider_id"], (
            f"Candidate-level CRN broken for {aid}: {p1['provider_id']} vs {p2['provider_id']} vs {p3['provider_id']}"
        )
        seen_choices.add(p1["provider_id"])

    # Verify non-trivial randomness occurred (both hosp_B and hosp_C were selected across patients)
    assert seen_choices == {"hosp_B", "hosp_C"}


def test_g4_unified_canonical_json_between_oracle_tape_and_snapshot() -> None:
    # Surrogate-pair vs BMP code-point UTF-16BE sort order + -0.0 normalization
    tricky = {
        "\uE000": 1,
        "\U00010000": 2,
        "neg_zero": -0.0,
        "nested": {"b": [1, 2, 3], "a": True},
    }
    assert oracle_canonical_json_bytes(tricky) == snapshot_canonical_json_bytes(tricky)
    assert b'"neg_zero":0' in oracle_canonical_json_bytes(tricky)


# ===========================================================================
# GATE G5 — Benchmark Mechanism Coverage (All 6 Real Benchmarks)
# ===========================================================================


def test_g5_benchmark_stock_exchange_twinmarket() -> None:
    spec = _load_benchmark("stock_exchange_twinmarket.societyir.json")
    cw = compile_world(spec)
    res = ReferenceEngine(cw).run(ticks=6)
    assert res.invariant_violations == []
    cleared = [f for f in res.facts if f.schema == "auction.uniform_call.cleared"]
    assert len(cleared) == 6
    total_trades = sum(int(f.payload.get("clearing_volume", 0)) for f in cleared)
    assert total_trades > 0, "TwinMarket benchmark must exercise real trades (clearing_volume > 0)"


def test_g5_benchmark_medical_insurance_reform() -> None:
    spec = _load_benchmark("medical_insurance_reform.societyir.json")
    cw = compile_world(spec)
    res = ReferenceEngine(cw).run(ticks=6)
    assert res.invariant_violations == []
    settled = [f for f in res.facts if f.schema == "fiscal.medical_reimbursement.settled"]
    assert len(settled) == 6
    total_bills = sum(int(f.payload.get("total_bills", 0)) for f in settled)
    total_insurer = sum(int(f.payload.get("total_insurer_paid", 0)) for f in settled)
    assert total_bills > 0 and total_insurer > 0, "Medical benchmark must treat patients & settle claims"
    assert all(int(f.payload.get("rounding_drift", 0)) == 0 for f in settled)
    assert res.final_snapshot.institution_versions["medical_care_pipeline"] == 2


def test_g5_benchmark_labor_housing_matching() -> None:
    spec = _load_benchmark("labor_housing_matching.societyir.json")
    cw = compile_world(spec)
    res = ReferenceEngine(cw).run(ticks=3)
    assert res.invariant_violations == []
    matched = [f for f in res.facts if f.schema == "matching.bilateral.resolved"]
    assert len(matched) == 3
    total_matches = sum(int(f.payload.get("matched_pairs", 0)) for f in matched)
    assert total_matches > 0, "Labor matching benchmark must produce matches > 0"
    assert all(int(f.payload.get("blocking_pairs", 0)) == 0 for f in matched), (
        "Gale-Shapley DA must yield 0 blocking pairs"
    )


def test_g5_benchmark_collective_governance_ostrom_default_policy() -> None:
    spec = _load_benchmark("collective_governance_ostrom.societyir.json")
    cw = compile_world(spec)
    # Run with ZERO external custom policy!
    eng = ReferenceEngine(cw)
    res = eng.run(ticks=6)
    assert res.invariant_violations == []

    # Real voting + Enact rule upgrade (v1 -> v2)
    vote_facts = [f for f in res.facts if f.schema == "governance.vote.tallied"]
    valid_ballots = sum(int(f.payload.get("w_cast", 0)) for f in vote_facts)
    assert valid_ballots > 0, "Ostrom default policy must cast valid referendum ballots"
    assert any(bool(f.payload.get("passed")) and bool(f.payload.get("enacted")) for f in vote_facts)
    assert res.final_snapshot.institution_versions["cpr_compute_commons"] >= 2

    # Real CPR harvesting + graduated sanctions
    cpr_facts = [f for f in res.facts if f.schema == "flow.cpr.harvest_sanction"]
    harvested_units = sum(int(f.payload.get("total_harvested", 0)) for f in cpr_facts)
    total_fines = sum(int(f.payload.get("total_fines", 0)) for f in cpr_facts)
    assert harvested_units > 0, "Ostrom default policy must exercise real CPR harvesting"
    assert total_fines > 0, "Ostrom post-enactment conservation regime must trigger graduated sanctions"

    # Zero unmatched intents across the entire recorded OracleTape
    declared_intents = set(spec["intents"].keys())
    unmatched = [r for r in res.oracle_tape.records if r.selected_action not in declared_intents]
    assert len(unmatched) == 0, f"Found {len(unmatched)} unmatched intents in Ostrom default run"

    # Explicit OstromCPRPolicy matches default policy bit-for-bit
    res_explicit = ReferenceEngine(cw, policies=OstromCPRPolicy()).run(ticks=6)
    assert res_explicit.merkle_root == res.merkle_root


def test_g5_benchmark_xiaohongshu_media_feed() -> None:
    spec = _load_benchmark("xiaohongshu_media_feed.societyir.json")
    cw = compile_world(spec)
    res = ReferenceEngine(cw).run(ticks=4)
    assert res.invariant_violations == []
    feed_facts = [f for f in res.facts if f.schema == "feed.ranking.exposures"]
    assert len(feed_facts) == 4
    total_exposures = sum(int(f.payload.get("exposure_count", 0)) for f in feed_facts)
    assert total_exposures > 0, "Xiaohongshu benchmark must produce ranked feed exposures > 0"


def test_g5_benchmark_opinion_complex_contagion() -> None:
    spec = _load_benchmark("opinion_complex_contagion.societyir.json")
    cw = compile_world(spec)
    res = ReferenceEngine(cw).run(ticks=6)
    assert res.invariant_violations == []
    contagion_facts = [f for f in res.facts if f.schema == "flow.complex_contagion.step"]
    assert len(contagion_facts) == 6
    total_activated = sum(int(f.payload.get("newly_activated_count", 0)) for f in contagion_facts)
    assert total_activated > 0, "Opinion complex contagion benchmark must propagate rumor activations > 0"


def test_g5_all_6_benchmarks_lowering_layer_weights_and_staleness_monotonicity() -> None:
    for filename in ALL_SIX_BENCHMARKS:
        spec = _load_benchmark(filename)
        cw = compile_world(spec)
        plan = lower_to_ssinfra_plan(
            cw,
            ExecutionPolicy(num_shards=4, hub_mirroring=True, logical_observation_lag=0),
        )

        # Multiplex layers declared in communication.layers MUST produce non-empty layer_weights
        comm_layers = (spec.get("communication") or {}).get("layers") or {}
        if comm_layers:
            lw = plan["shard_plan"]["layer_weights"]
            assert isinstance(lw, (list, dict)) and len(lw) > 0, (
                f"{filename}: lower_to_ssinfra_plan produced empty layer_weights despite {list(comm_layers.keys())}"
            )

        # Theorem 3 Monotonicity: lowered staleness MUST NEVER relax compiled staleness
        for iid, comp_cls_str in cw.staleness_map.items():
            assert iid in plan["mechanism_staleness"], f"{filename}: missing {iid} in lowered plan"
            low_cls_str = plan["mechanism_staleness"][iid]["staleness_class"]
            assert (
                _STALENESS_STRICTNESS[StalenessClass(low_cls_str)]
                <= _STALENESS_STRICTNESS[StalenessClass(comp_cls_str)]
            ), (
                f"{filename}: lowering relaxed staleness for {iid} "
                f"from {comp_cls_str} to {low_cls_str}"
            )


# ===========================================================================
# SPRINT H5 — Final RC1 Adversarial Hardening Gates (P0-02..P0-05 & Risks 2-5)
# ===========================================================================


def test_h5_external_oracle_tape_inplace_rollback_on_tick_failure() -> None:
    """P0-02: Externally passed OracleTape must roll back IN-PLACE (records & index) on tick failure."""
    spec = _trading_world_for_atomicity(
        invariants=[
            {"kind": "balanced_journal", "asset": "cash"},
            {"kind": "nonnegative", "asset": "cash"},
            {"kind": "custom_assert", "name": "fail_on_tick_1", "expr": "tick == 0"},
        ]
    )
    policy = _FixedActionPolicy(
        {
            "buyer_0": ("place_order", {"symbol": "SHARE_A", "side": "BUY", "price": 100, "qty": 2}),
            "seller_0": ("place_order", {"symbol": "SHARE_A", "side": "SELL", "price": 100, "qty": 2}),
        }
    )
    ext_tape = OracleTape()
    engine = ReferenceEngine(spec, policies=policy, oracle_tape=ext_tape)
    assert engine.oracle_tape is ext_tape

    # Tick 0 succeeds and records 2 decisions onto external tape
    engine.step_tick()
    assert len(ext_tape) == 2
    before_len = len(ext_tape)
    before_records = ext_tape.records
    before_digest = ext_tape.digest()
    before_state = engine.complete_state_digest()

    # Tick 1 fails Phase 5 custom_assert -> MUST roll back ext_tape IN-PLACE
    with pytest.raises(InvariantViolationError):
        engine.step_tick()

    assert engine.oracle_tape is ext_tape, "ReferenceEngine replaced external OracleTape instead of rolling back in-place!"
    assert len(ext_tape) == before_len
    assert ext_tape.records == before_records
    assert ext_tape.digest() == before_digest
    assert not ext_tape.has("buyer_0@1:2:0"), "Aborted tick decision leaked in external OracleTape._index!"
    assert not ext_tape.has("seller_0@1:2:0"), "Aborted tick decision leaked in external OracleTape._index!"
    assert engine.complete_state_digest() == before_state


def test_h5_reference_monitor_rejects_unauthorized_even_when_fail_fast_false() -> None:
    """P0-03: Reference Monitor MUST unconditionally raise AuthorizationViolationError even when fail_fast_invariants=False."""

    class _RoguePlanKernel(ResolutionKernel):
        def __init__(self, mode: str) -> None:
            self._mode = mode

        def properties(self) -> KernelProperties:
            return KernelProperties(
                kernel_id=f"custom.rogue_{self._mode}@1",
                input_semantics="multiset",
                deterministic=True,
                permutation_invariant=True,
                partitionable_by=(),
                resource_scope=(),
                staleness_class=StalenessClass.STRICT_LOGICAL_BATCH,
                complexity="O(N)",
                tie_break="addressed_lottery",
            )

        def resolve(self, view, intents, resources, params, rng) -> ResolutionPlan:
            t = view.tick
            if self._mode == "bad_asset":
                postings = (
                    JournalEntry(
                        entry_id=f"rogue_asset_{t}",
                        asset="gold",
                        legs=(
                            JournalLeg(account="ag_0", delta=-10),
                            JournalLeg(account="ag_1", delta=10),
                        ),
                    ),
                )
                muts = ()
            elif self._mode == "bad_account":
                postings = (
                    JournalEntry(
                        entry_id=f"rogue_acct_{t}",
                        asset="cash",
                        legs=(
                            JournalLeg(account="secret_vault", delta=-50),
                            JournalLeg(account="ag_0", delta=50),
                        ),
                    ),
                )
                muts = ()
            elif self._mode == "over_budget":
                postings = (
                    JournalEntry(
                        entry_id=f"rogue_budget_{t}",
                        asset="cash",
                        legs=(
                            JournalLeg(account="grant_pool", delta=-500),
                            JournalLeg(account="ag_0", delta=500),
                        ),
                    ),
                )
                muts = ()
            else:  # "unauthorized_enact"
                postings = ()
                muts = (
                    Mutation(
                        op="Enact",
                        target_kind="institution",
                        target_id="rogue_inst",
                        value={"params": {"tax_bp": 9999}},
                    ),
                )
            return ResolutionPlan(
                outcomes=(),
                mutations=muts,
                postings=postings,
                events=(),
                facts=(),
                certificate=Certificate(
                    kernel_id=self.properties().kernel_id,
                    summary={},
                    valid=True,
                ),
            )

    for mode in ("bad_asset", "bad_account", "over_budget", "unauthorized_enact"):
        reg = KernelRegistry()
        reg.register(_RoguePlanKernel(mode))
        spec = {
            "world_id": f"h5_refmon_{mode}",
            "seed": 5001,
            "clock": {"total_ticks": 1, "max_microsteps": 4},
            "public_state": {},
            "population": {
                "agents": [
                    {"agent_id": "ag_0", "role": "citizen", "balances": {"cash": 1000, "gold": 100}},
                    {"agent_id": "ag_1", "role": "citizen", "balances": {"cash": 1000, "gold": 100}},
                ]
            },
            "resources": {
                "cash": {
                    "asset": "cash",
                    "kind": "CONSERVED",
                    "accounts": {"grant_pool": 1000, "secret_vault": 1000},
                },
                "gold": {"asset": "gold", "kind": "CONSERVED"},
            },
            "intents": {"noop": {"roles": ["citizen"]}},
            "institutions": {
                "rogue_inst": {
                    "institution_id": "rogue_inst",
                    "kernel": f"custom.rogue_{mode}@1",
                    "input_intents": ["noop"],
                    "resource_scope": ["cash", "grant_pool"],
                    "budgets": {"grant_pool:cash": 100},
                }
            },
            "invariants": [{"kind": "balanced_journal", "asset": "cash"}],
        }
        eng = ReferenceEngine(
            spec,
            policies=_FixedActionPolicy({"ag_0": ("noop", {}), "ag_1": ("noop", {})}),
            kernel_registry=reg,
            fail_fast_invariants=False,
        )
        before_state = eng.complete_state_digest()
        with pytest.raises(AuthorizationViolationError) as exc_info:
            eng.step_tick()
        assert isinstance(exc_info.value, InvariantViolationError)
        assert eng.complete_state_digest() == before_state


def test_h5_visible_public_fields_and_decision_allowed_intents_and_preconditions() -> None:
    """P0-04 & P0-05: visible_public_fields/visible_self_fields, decision.allowed_intents, and intent preconditions."""
    captured_obs: dict[str, dict[str, Any]] = {}

    class _ProbePolicy:
        def __init__(self, action_map: Mapping[str, tuple[str, dict[str, Any]]]) -> None:
            self._action_map = dict(action_map)

        def decide(self, agent_id, role, observation, action_space, rng, logical_time):
            captured_obs[agent_id] = copy.deepcopy(observation)
            itype, payload = self._action_map[agent_id]
            return itype, dict(payload), {itype: 1.0}

    spec = {
        "world_id": "h5_obs_and_phase3",
        "seed": 5002,
        "clock": {"total_ticks": 1, "max_microsteps": 4},
        "public_state": {
            "market_open": True,
            "allowed_pub": 42,
            "secret_pub": "TOP_SECRET_STATE",
        },
        "population": {
            "agents": [
                {
                    "agent_id": "ag_disallowed",
                    "role": "trader",
                    "allowed_self": "ok_tag",
                    "secret_self": "PRIVATE_SECRET",
                    "balances": {"cash": 500},
                },
                {
                    "agent_id": "ag_poor",
                    "role": "trader",
                    "allowed_self": "poor_tag",
                    "secret_self": "PRIVATE_SECRET_2",
                    "balances": {"cash": 50},
                },
                {
                    "agent_id": "ag_rich",
                    "role": "trader",
                    "allowed_self": "rich_tag",
                    "secret_self": "PRIVATE_SECRET_3",
                    "balances": {"cash": 500},
                },
            ]
        },
        "resources": {"cash": {"asset": "cash", "kind": "CONSERVED"}},
        "observations": {
            "trader_view": {
                "role": "trader",
                "visible_public_fields": ["allowed_pub", "market_open"],
                "visible_self_fields": ["allowed_self"],
                "visible_ledgers": ["cash"],
            }
        },
        "decisions": {
            "trader_decision": {
                "role": "trader",
                "observation_view": "trader_view",
                "allowed_intents": ["buy_order"],
            }
        },
        "intents": {
            "buy_order": {
                "roles": ["trader"],
                "fields": {"amount": {"type": "int", "min": 1, "max": 1000}},
                "preconditions": [
                    "balances.cash >= intent.amount",
                    "public.market_open",
                ],
            },
            "sell_order": {
                "roles": ["trader"],
                "fields": {"amount": {"type": "int", "min": 1, "max": 1000}},
            },
        },
        "institutions": {
            "clearing": {
                "institution_id": "clearing",
                "kernel": "std.rank.feed_exposure@1",
                "input_intents": ["buy_order", "sell_order"],
            }
        },
    }

    policy = _ProbePolicy(
        {
            "ag_disallowed": ("sell_order", {"amount": 10}),
            "ag_poor": ("buy_order", {"amount": 200}),
            "ag_rich": ("buy_order", {"amount": 200}),
        }
    )
    eng = ReferenceEngine(spec, policies=policy)
    res = eng.run(ticks=1)
    assert res.invariant_violations == []

    # 1. visible_public_fields & visible_self_fields MUST project strictly (never dump all public_state!)
    obs_rich = captured_obs["ag_rich"]
    assert obs_rich["public"] == {"allowed_pub": 42, "market_open": True}
    assert "secret_pub" not in obs_rich["public"]
    assert obs_rich["self"]["allowed_self"] == "rich_tag"
    assert "secret_self" not in obs_rich["self"]

    # 2. decision.allowed_intents rejects sell_order with intent_not_allowed_for_decision
    out_disallowed = res.final_snapshot.agent_attrs["ag_disallowed"]["last_outcome"]
    assert out_disallowed is not None
    assert out_disallowed["status"] == "REJECTED"
    assert "intent_not_allowed_for_decision" in out_disallowed["details"]["reason"]

    # 3. intents[type].preconditions rejects ag_poor with precondition_failed, admits ag_rich
    out_poor = res.final_snapshot.agent_attrs["ag_poor"]["last_outcome"]
    assert out_poor is not None
    assert out_poor["status"] == "REJECTED"
    assert "precondition_failed" in out_poor["details"]["reason"]

    out_rich = res.final_snapshot.agent_attrs["ag_rich"]["last_outcome"]
    assert out_rich is None or out_rich["status"] != "REJECTED"


def test_h5_k8_default_mode_tightens_in_lowering() -> None:
    """Risk #4 & Risk #2: K8 omitting mode MUST tighten to DYNAMIC_TIGHTEN in lowering, and macro execution tiers are explicit."""
    spec_default_k8 = _minimal_world(
        world_id="h5_k8_default_mode",
        institutions={
            "k8_default": {
                "institution_id": "k8_default",
                "kernel": "std.flow.contagion@1",
                "params": {},
            },
            "k8_explicit_simple": {
                "institution_id": "k8_explicit_simple",
                "kernel": "std.flow.contagion@1",
                "params": {"mode": "simple"},
            },
        },
    )
    cw = compile_world(spec_default_k8)
    plan = lower_to_ssinfra_plan(cw)
    assert (
        plan["mechanism_staleness"]["k8_default"]["staleness_class"]
        == StalenessClass.DYNAMIC_TIGHTEN.value
    ), "K8 omitting mode must default to complex_contagion and tighten to DYNAMIC_TIGHTEN!"
    assert (
        plan["mechanism_staleness"]["k8_explicit_simple"]["staleness_class"]
        == StalenessClass.BOUNDED_STALENESS_OK.value
    )

    # v1.1 macro verification: ALL 14 built-in macros are now executable_verified (0 declarative_blueprint)
    macros_meta = list_builtin_macros()
    assert len(macros_meta) == 14
    blueprint_ids = {
        mid for mid, info in macros_meta.items() if info["execution_tier"] == "declarative_blueprint"
    }
    verified_ids = {
        mid for mid, info in macros_meta.items() if info["execution_tier"] == "executable_verified"
    }
    assert blueprint_ids == set()
    assert len(verified_ids) == 14


def test_h5_forged_pool_id_with_same_fund_account_caught_by_write_skew() -> None:
    """Risk #3: Forged disjoint pool_id cannot bypass WRITE_SKEW_CONFLICT when concrete fund_account matches."""
    # Case A: explicit identical fund_account
    spec_same_explicit = _minimal_world(
        world_id="h5_forged_pool_explicit",
        institutions={
            "fund_a": {
                "institution_id": "fund_a",
                "kernel": "std.formula_budgeted@1",
                "resource_scope": ["cash"],
                "params": {"fund_account": "insurance_pool"},
                "partition_ownership": {"pool_id": ["A"]},
            },
            "fund_b": {
                "institution_id": "fund_b",
                "kernel": "std.formula_budgeted@1",
                "resource_scope": ["cash"],
                "params": {"fund_account": "insurance_pool"},
                "partition_ownership": {"pool_id": ["B"]},
            },
        },
    )
    with pytest.raises(CompileError) as exc_explicit:
        compile_world(spec_same_explicit)
    assert exc_explicit.value.code == "WRITE_SKEW_CONFLICT"

    # Case B: both omit fund_account (defaulting to same shared account)
    spec_same_default = _minimal_world(
        world_id="h5_forged_pool_default",
        institutions={
            "fund_a": {
                "institution_id": "fund_a",
                "kernel": "std.formula_budgeted@1",
                "resource_scope": ["cash"],
                "params": {},
                "partition_ownership": {"pool_id": ["A"]},
            },
            "fund_b": {
                "institution_id": "fund_b",
                "kernel": "std.formula_budgeted@1",
                "resource_scope": ["cash"],
                "params": {},
                "partition_ownership": {"pool_id": ["B"]},
            },
        },
    )
    with pytest.raises(CompileError) as exc_default:
        compile_world(spec_same_default)
    assert exc_default.value.code == "WRITE_SKEW_CONFLICT"

    # Case C (positive control): genuinely disjoint concrete fund_accounts compile cleanly
    spec_disjoint = _minimal_world(
        world_id="h5_real_disjoint_pools",
        institutions={
            "fund_a": {
                "institution_id": "fund_a",
                "kernel": "std.formula_budgeted@1",
                "resource_scope": ["cash"],
                "params": {"fund_account": "pool_A"},
                "partition_ownership": {"pool_id": ["pool_A"]},
            },
            "fund_b": {
                "institution_id": "fund_b",
                "kernel": "std.formula_budgeted@1",
                "resource_scope": ["cash"],
                "params": {"fund_account": "pool_B"},
                "partition_ownership": {"pool_id": ["pool_B"]},
            },
        },
    )
    cw_ok = compile_world(spec_disjoint)
    assert cw_ok.effect_report.write_skew_conflicts == ()


def test_h5_ostrom_policy_no_causal_pollution_when_referendum_rejected() -> None:
    """Risk #5: OstromCPRPolicy MUST NOT enter strict governance regime after referendum_tick if referendum failed."""
    policy = OstromCPRPolicy()
    rng = AddressedRNG(5006)
    action_space = {
        "actions": ["cast_vote", "harvest_cpr"],
        "schemas": {"harvest_cpr": {"fields": {"harvest_qty": {"min": 0, "max": 40}}}},
    }
    base_obs_rejected = {
        "tick": 5,
        "self": {
            "agent_id": "fr_0",
            "role": "role_community_freerider",
            "psych_baseline": {
                "conformity": 0.2,
                "authority_trust": 0.2,
                "risk_tolerance": 0.85,
                "loss_sensitivity": 0.3,
            },
            "balances": {"currency_cents": 50_000},
        },
        "public": {
            "referendum_tick": 2,
            "active_proposal": "prop_strict_quota_v2",
            "proposal_result:prop_strict_quota_v2": {"passed": False, "w_yes": 5, "w_no": 45},
            "cpr_stock:compute_commons": 1200,
        },
        "institution_versions": {"governance_vote": 1, "cpr_compute_commons": 1},
    }
    intent_rej, payload_rej, _ = policy.decide(
        "fr_0", "role_community_freerider", base_obs_rejected, action_space, rng, (5, 2, 0)
    )
    assert intent_rej == "harvest_cpr"
    assert payload_rej["harvest_qty"] >= 20, (
        f"Causal pollution! Rejected referendum still suppressed freerider harvest to {payload_rej['harvest_qty']}"
    )

    # Compare with actually enacted v2 regime (same tick, same agent, same RNG!)
    obs_enacted = copy.deepcopy(base_obs_rejected)
    obs_enacted["institution_versions"]["cpr_compute_commons"] = 2
    obs_enacted["public"]["proposal_result:prop_strict_quota_v2"] = {"passed": True, "w_yes": 40, "w_no": 10}
    intent_en, payload_en, _ = policy.decide(
        "fr_0", "role_community_freerider", obs_enacted, action_space, rng, (5, 2, 0)
    )
    assert intent_en == "harvest_cpr"
    assert payload_en["harvest_qty"] <= 10
    assert payload_en["harvest_qty"] < payload_rej["harvest_qty"]

    # End-to-end Ostrom CRN verification: blocking referendum via threshold_bp=10000 prevents regime shift
    spec = _load_benchmark("collective_governance_ostrom.societyir.json")
    cw = compile_world(spec)
    eng = ReferenceEngine(cw)
    cf = eng.fork_and_intervene(
        fork_tick=1,
        end_tick=6,
        intervention_patch={
            "institutions": {"governance_vote": {"params": {"threshold_bp": 10_000}}}
        },
    )
    assert cf.baseline.final_snapshot.institution_versions["cpr_compute_commons"] >= 2
    assert cf.treatment.final_snapshot.institution_versions["cpr_compute_commons"] == 1
    # Immediate post-referendum tick (t=2, identical prev_stock across both branches):
    # rejected-referendum v1 extracts strictly more than enacted-quota v2 and collapses commons stock!
    base_t2_harvest = sum(
        int(f.payload.get("total_harvested", 0))
        for f in cf.baseline.facts
        if f.schema == "flow.cpr.harvest_sanction" and f.logical_time[0] == 2
    )
    treat_t2_harvest = sum(
        int(f.payload.get("total_harvested", 0))
        for f in cf.treatment.facts
        if f.schema == "flow.cpr.harvest_sanction" and f.logical_time[0] == 2
    )
    assert treat_t2_harvest > base_t2_harvest, (
        f"Rejected-referendum immediate post-vote harvest ({treat_t2_harvest}) must exceed "
        f"enacted-quota baseline ({base_t2_harvest}) with zero causal pollution!"
    )
    base_final_stock = int(cf.baseline.final_snapshot.public_state.get("cpr_stock:compute_commons", 0))
    treat_final_stock = int(cf.treatment.final_snapshot.public_state.get("cpr_stock:compute_commons", 0))
    assert treat_final_stock < base_final_stock, (
        f"Rejected-referendum counterfactual stock ({treat_final_stock}) must deplete faster "
        f"than enacted-quota baseline ({base_final_stock})!"
    )


# ============================================================================
# H6 FINAL FREEZE CLOSURE GATES (4 Adversarial Verification Tests)
# ============================================================================


def test_h6_unauthorized_patch_on_institution_rejected() -> None:
    """H6-1: Non-Enact Patch targeting institution/rule MUST be unconditionally rejected without RULE_CHANGE auth."""
    from societyir.kernels.protocol import KernelRegistry
    from societyir.schema.types import Certificate, KernelProperties, Mutation, ResolutionPlan, StalenessClass
    from societyir.semantics.engine import AuthorizationViolationError

    class _RoguePatchKernel:
        def properties(self) -> KernelProperties:
            return KernelProperties(
                kernel_id="std.allocate.capacity@1",
                input_semantics="multiset",
                deterministic=True,
                permutation_invariant=True,
                partitionable_by=(),
                resource_scope=(),
                staleness_class=StalenessClass.STRICT_LOGICAL_BATCH,
                complexity="O(1)",
                tie_break="none",
            )

        def resolve(self, view, intents, resources, params, rng) -> ResolutionPlan:
            return ResolutionPlan(
                outcomes=(),
                mutations=(
                    Mutation(
                        op="Patch",
                        target_kind="institution",
                        target_id="victim_inst",
                        field="params",
                        value={"copay_bp": 0},
                    ),
                ),
                postings=(),
                events=(),
                facts=(),
                certificate=Certificate(kernel_id="std.allocate.capacity@1", valid=True, summary={}, checks=()),
            )

    spec = _minimal_world(
        world_id="h6_rogue_patch_inst",
        institutions={
            "rogue_cap": {
                "institution_id": "rogue_cap",
                "kernel": "std.allocate.capacity@1",
                "resource_scope": ["cash"],
            },
            "victim_inst": {
                "institution_id": "victim_inst",
                "kernel": "std.formula_budgeted@1",
                "resource_scope": [],
                "depends_on": ["rogue_cap"],
            },
        },
    )
    cw = compile_world(spec)
    reg = KernelRegistry()
    reg.register(_RoguePatchKernel())
    eng = ReferenceEngine(cw, kernel_registry=reg, fail_fast_invariants=False)
    before = eng.complete_state_digest()
    with pytest.raises(AuthorizationViolationError) as exc:
        eng.step_tick(0)
    assert "unauthorized_institution_mutation" in str(exc.value)
    assert eng.complete_state_digest() == before


def test_h6_empty_allowed_intents_and_neighbor_only_observation() -> None:
    """H6-1b/c: Empty allowed_intents=[] denies all intents; neighbor_fields-only observation never dumps full public_state."""
    spec = _minimal_world(
        world_id="h6_strict_empty_ai_and_neighbor_obs",
        public_state={"secret_fiscal_reserve": 999_999},
        observations={
            "citizen": {
                "role": "citizen",
                "neighbor_fields": ["role"],
            }
        },
        intents={"act": {"allowed_roles": ["citizen"], "fields": {}}},
        decisions={
            "citizen_dec": {
                "role": "citizen",
                "allowed_intents": [],
            }
        },
        institutions={
            "cap_inst": {
                "institution_id": "cap_inst",
                "kernel": "std.allocate.capacity@1",
                "intent_types": ["act"],
                "params": {"capacity": 10},
            }
        },
    )
    seen_public: list[dict[str, Any]] = []

    class _SpyActPolicy:
        def decide(self, agent_id, role, observation, action_space, rng, logical_time):
            seen_public.append(dict(observation.get("public", {})))
            return "act", {"qty": 1}, {"act": 1.0}

    cw = compile_world(spec)
    eng = ReferenceEngine(cw, policies=_SpyActPolicy())
    res = eng.run(ticks=1)
    assert len(seen_public) > 0
    assert all("secret_fiscal_reserve" not in pub for pub in seen_public)
    # Every submitted intent must be rejected by empty allowed_intents=[]
    for aid in res.final_snapshot.agent_attrs:
        last_out = eng._last_outcome.get(aid)
        assert last_out is not None and last_out["status"] == "REJECTED"
        assert "intent_not_allowed_for_decision" in str(last_out["details"].get("reason", ""))


def test_h6_k1_default_medicare_fund_account_aligned_with_runtime() -> None:
    """H6-2: Compiler K1 default account resolves to @medicare_fund (matching allocation_formula.py), blocking forged collision with explicit @medicare_fund."""
    from societyir.compiler.typecheck_effects import _resolve_concrete_pool_account

    assert _resolve_concrete_pool_account({"kernel": "std.formula_budgeted@1", "params": {}}) == "@medicare_fund"
    assert (
        _resolve_concrete_pool_account(
            {"kernel": "std.formula_budgeted@1", "params": {"mode": "progressive_tax_subsidy"}}
        )
        == "@treasury"
    )

    spec_collide = _minimal_world(
        world_id="h6_k1_default_vs_explicit_medicare",
        institutions={
            "k1_default": {
                "institution_id": "k1_default",
                "kernel": "std.formula_budgeted@1",
                "resource_scope": ["cash"],
                "params": {},
                "partition_ownership": {"pool_id": ["P1"]},
            },
            "k1_explicit": {
                "institution_id": "k1_explicit",
                "kernel": "std.formula_budgeted@1",
                "resource_scope": ["cash"],
                "params": {"fund_account": "@medicare_fund"},
                "partition_ownership": {"pool_id": ["P2"]},
            },
        },
    )
    with pytest.raises(CompileError) as exc:
        compile_world(spec_collide)
    assert exc.value.code == "WRITE_SKEW_CONFLICT"


def test_h6_ostrom_policy_switches_strictly_on_enacted_version_not_pending_vote() -> None:
    """H6-3: OstromCPRPolicy must NOT switch to strict harvesting on passed=True before cpr_compute_commons version >= 2 is enacted."""
    policy = OstromCPRPolicy()
    rng = AddressedRNG(6001)
    action_space = {
        "actions": ["cast_vote", "harvest_cpr"],
        "schemas": {"harvest_cpr": {"fields": {"harvest_qty": {"min": 0, "max": 40}}}},
    }
    base_self = {
        "agent_id": "ag_0",
        "role": "oss_freerider_prober",
        "currency_cents": 50_000,
        "psych_baseline": {"conformity": 0.2, "authority_trust": 0.2, "risk_tolerance": 0.85},
    }
    obs_pending_not_enacted = {
        "self": base_self,
        "public": {
            "referendum_tick": 1,
            "active_proposal": {"proposal_id": "p1"},
            "proposal_result:p1": {"passed": True},
            "cpr_stock:compute_commons": 1200,
        },
        "institution_versions": {"cpr_compute_commons": 1},
    }
    obs_rejected = {
        "self": base_self,
        "public": {
            "referendum_tick": 1,
            "active_proposal": {"proposal_id": "p1"},
            "proposal_result:p1": {"passed": False},
            "cpr_stock:compute_commons": 1200,
        },
        "institution_versions": {"cpr_compute_commons": 1},
    }
    obs_enacted_v2 = {
        "self": base_self,
        "public": {
            "referendum_tick": 1,
            "active_proposal": {"proposal_id": "p1"},
            "proposal_result:p1": {"passed": True},
            "cpr_stock:compute_commons": 1200,
        },
        "institution_versions": {"cpr_compute_commons": 2},
    }
    act_p, pay_p, _ = policy.decide("ag_0", "oss_freerider_prober", obs_pending_not_enacted, action_space, rng, (2, 2, 0))
    act_r, pay_r, _ = policy.decide("ag_0", "oss_freerider_prober", obs_rejected, action_space, rng, (2, 2, 0))
    act_e, pay_e, _ = policy.decide("ag_0", "oss_freerider_prober", obs_enacted_v2, action_space, rng, (2, 2, 0))
    assert act_p == act_r == act_e == "harvest_cpr"
    # Before enactment (version == 1), passed=True MUST behave identically to passed=False (no early switch!)
    assert pay_p["harvest_qty"] == pay_r["harvest_qty"]
    # Once version >= 2 is enacted, strict harvesting drops strictly below open-access harvest
    assert pay_e["harvest_qty"] < pay_p["harvest_qty"]

