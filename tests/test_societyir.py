"""Comprehensive Pytest Test Suite for SocietyIR v1.0-beta.

Covers all 5 subpackages (`schema`, `compiler`, `experiment`, `kernels`, `semantics`):
  1. Schema, Core Types, Strict Integer Fixed-Point Ledger & SuperdenseTime / EventQueue
  2. SafeExpr Terminating AST Evaluator & Static Dimensional Unit Checking
  3. 8-Stage Static Compiler, All 14 Built-in AGIL Macros (with Draft 2020-12 Closure),
     All 6 Hygiene Guarantees, Write-Skew Detection, Tarjan SCC Causal Cycle Audit & RFC 8785 Digest
  4. Addressed Counter-PRNG (Cross-Order Invariance, Lemire Unbiased Sampling, CRN),
     OracleTape R1 Replay & Tamper Detection, LLMOracleAdapter Fallback
  5. All 7 Sparse Multiplex Generative Graphs & 5-Layer ExposureFunnel
  6. Theory-Grounded Population (Hamilton Quotas, Prior DAG, Real AGIL Packs L/A/G/I)
  7. All 8 Canonical Resolution Kernels (K1..K8) & 4 Algebraic Combinators (Seq/Par/GroupBy/Fix)
  8. 7-Phase ReferenceEngine (Theorem 1 Schedule Independence, Theorem 2 Conservation,
     Separated Social Facts, CRN Counterfactual Forking, R1 Replay, ssinfra Lowering)
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from societyir import (
    CORE_OPS,
    DEFAULT_KERNEL_REGISTRY,
    KERNEL_FAMILIES,
    PHASES,
    SYSTEM_ACCOUNTS,
    AddressedRNG,
    BoundedFixpointCombinator,
    CapitalKind,
    Certificate,
    CompiledWorld,
    CounterStream,
    DeterminismLevel,
    EffectKind,
    EventQueue,
    ExecutionPolicy,
    ExposureFunnel,
    Fact,
    FixedPointLedger,
    FrozenView,
    FunnelMessage,
    GraphLayer,
    GroupByCombinator,
    Intent,
    InvariantViolationError,
    JournalEntry,
    JournalLeg,
    KernelProperties,
    LedgerKind,
    LLMOracleAdapter,
    MerkleTrajectoryLedger,
    MicrostepOverflowError,
    Mutation,
    NonMonotonicTimeError,
    OracleDecisionRecord,
    OracleReplayMismatchError,
    OracleTape,
    Outcome,
    ParallelCombinator,
    ProspectTheoryPolicy,
    ReferenceEngine,
    ReplayTapePolicy,
    ResolutionPlan,
    ResourceEnvelope,
    RulePolicy,
    SafeExprError,
    SafeExprEvaluator,
    ScheduledEvent,
    SemanticSnapshot,
    SequentialCombinator,
    StalenessClass,
    SuperdenseTime,
    UnitSpec,
    canonical_json_bytes,
    check_unit_compatibility,
    classify_institution_staleness,
    compile_world,
    generate_multiplex_layer,
    generate_population,
    hamilton_quotas,
    load_schema,
    lower_to_ssinfra_plan,
)
from societyir.compiler.desugar import (
    MACRO_REGISTRY,
    CompileError,
    desugar_macros,
)
from societyir.experiment.graphs import GraphStorageMode
from societyir.kernels.allocation_formula import (
    CapacityAllocationKernel,
    FormulaBudgetedKernel,
)
from societyir.kernels.auction_lob import (
    ContinuousLOBKernel,
    UniformCallAuctionKernel,
)
from societyir.kernels.matching_rank_vote import (
    BilateralMatchingKernel,
    CollectiveChoiceKernel,
    ComplexContagionFlowKernel,
    FeedRankingExposureKernel,
)
from societyir.kernels.protocol import (
    FixpointOverflowError,
    WriteSkewConflictError,
)
from societyir.schema.types import LANGUAGE_OPS, OP_EFFECT_MAP, RUNTIME_OPS
from societyir.semantics.ledger import LedgerBoundsError, LedgerConservationError

from societyir.experiment.population import DEFAULT_AGIL_PACK_DIR as AGIL_PACK_DIR


# ---------------------------------------------------------------------------
# Shared Helpers for Valid World Specifications
# ---------------------------------------------------------------------------


def _minimal_valid_world_spec(
    *,
    world_id: str = "test_world",
    institutions: dict[str, Any] | None = None,
    resources: dict[str, Any] | None = None,
    types: dict[str, Any] | None = None,
    intents: dict[str, Any] | None = None,
    communication: dict[str, Any] | None = None,
    public_state: dict[str, Any] | None = None,
    events: list[dict[str, Any]] | None = None,
    macros: dict[str, Any] | None = None,
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "ir_version": "1.0-beta",
        "metadata": {
            "world_id": world_id,
            "root_seed": 42,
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
        "population": {
            "mode": "exact_quota_stratified",
            "total_agents": 10,
            "roles": {
                "citizen": {"role_id": "citizen", "weight": 1},
            },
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
            "ref_price": 10000,
            "last_return_bp": 0,
            "market_return_bp": 0,
            "best_bid": 9900,
            "best_ask": 10100,
            "reserve_ratio_bp": 2000,
        },
        "clock": {
            "unit": "tick",
            "total_ticks": 10,
            "max_microsteps": 16,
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
    if communication is not None:
        spec["communication"] = communication
    if events is not None:
        spec["events"] = events
    if macros is not None:
        spec["macros"] = macros
    return spec


def _make_stock_market_runtime_spec(
    *,
    num_traders: int = 12,
    p_ref: int = 100,
    seed: int = 2026,
    admit_gates: list[str] | None = None,
) -> dict[str, Any]:
    """Executable stock call-auction world spec compatible with ReferenceEngine."""
    agents = []
    for i in range(num_traders):
        role = "momentum_trader" if i % 2 == 0 else "value_trader"
        agents.append(
            {
                "agent_id": f"trader_{i:03d}",
                "role": role,
                "strategy": "momentum" if i % 2 == 0 else "value",
                "belief_bp": 2000 if i % 2 == 0 else -2000,
                "attention_slots": 4,
                "balances": {
                    "cash": 50_000,
                    "SHARE_A": 100,
                },
            }
        )
    return {
        "world_id": "stock_call_market_v1",
        "seed": seed,
        "clock": {"total_ticks": 10, "max_microsteps": 16},
        "public_state": {
            "symbol": "SHARE_A",
            "last_price": p_ref,
            "prev_price": p_ref - 5,
            "fundamental_value": p_ref - 8,
            "p_ref": p_ref,
            "market_open": True,
        },
        "population": {"agents": agents},
        "resources": {
            "cash": {"asset": "cash", "kind": "CONSERVED"},
            "SHARE_A": {"asset": "SHARE_A", "kind": "CONSERVED"},
        },
        "graphs": {
            "market_rumor": {
                "generator": "sparse_erdos_renyi",
                "mean_degree": 3,
                "directed": True,
            },
            "kol_hub": {
                "generator": "power_law_hub",
                "mean_degree": 4,
            },
        },
        "intents": {
            "place_order": {"roles": ["momentum_trader", "value_trader"]},
            "hold": {"roles": ["momentum_trader", "value_trader"]},
        },
        "institutions": {
            "call_auction": {
                "institution_id": "call_auction",
                "kernel": "std.auction.uniform_call@1",
                "input": ["place_order"],
                "resource_scope": ["cash", "SHARE_A"],
                "admit_gates": admit_gates if admit_gates is not None else ["intent.qty > 0"],
                "params": {
                    "asset_id": "SHARE_A",
                    "cash_asset": "cash",
                    "p_ref": p_ref,
                    "p_min": 50,
                    "p_max": 200,
                    "allocation_policy": "PRO_RATA",
                    "enforce_balances": True,
                },
            }
        },
        "events": [
            {
                "event_id": "shock_tick_2",
                "tick": 2,
                "phase": 0,
                "topic": "public_patch",
                "payload": {
                    "public_state": {
                        "prev_price": p_ref,
                        "last_price": p_ref + 6,
                        "clearing_price:SHARE_A": p_ref + 6,
                        "fundamental_value": p_ref - 8,
                    }
                },
            },
            {
                "event_id": "rumor_tick_1",
                "tick": 1,
                "phase": 1,
                "topic": "message",
                "payload": {
                    "sender_id": "trader_000",
                    "layer_id": "market_rumor",
                    "msg_topic": "earnings",
                    "stance_bp": 6000,
                    "urgency_bp": 8000,
                },
            },
        ],
        "invariants": [
            {"kind": "balanced_journal", "asset": "cash"},
            {"kind": "balanced_journal", "asset": "SHARE_A"},
            {"kind": "nonnegative", "asset": "cash"},
            {"kind": "nonnegative", "asset": "SHARE_A"},
        ],
    }


# ===========================================================================
# 1. Schema, Core Types, Strict Integer Ledger & SuperdenseTime / EventQueue
# ===========================================================================


def test_core_ops_and_kernel_families() -> None:
    assert len(CORE_OPS) == 16
    assert len(LANGUAGE_OPS) == 15
    assert RUNTIME_OPS == ("Commit",)
    assert set(OP_EFFECT_MAP.keys()) == set(CORE_OPS)
    assert len(set(OP_EFFECT_MAP.values())) == 16
    assert len(KERNEL_FAMILIES) == 14
    assert tuple(KERNEL_FAMILIES.keys()) == (
        "K1",
        "K2",
        "K3",
        "K4",
        "K5",
        "K6",
        "K7",
        "K8",
        "K9",
        "K10",
        "K11",
        "K12",
        "K13",
        "K14",
    )
    for fam, kid in KERNEL_FAMILIES.items():
        assert kid.startswith("std.") and kid.endswith("@1"), f"{fam} -> {kid}"


def test_json_schema_draft2020_12_meta_validation() -> None:
    schema = load_schema()
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    Draft202012Validator.check_schema(schema)

    validator = Draft202012Validator(schema)
    valid_spec = _minimal_valid_world_spec()
    assert list(validator.iter_errors(valid_spec)) == []

    # Reject missing required top-level key
    broken = copy.deepcopy(valid_spec)
    del broken["clock"]
    errors = list(validator.iter_errors(broken))
    assert len(errors) >= 1


def test_journal_entry_balanced_and_unbalanced() -> None:
    e2 = JournalEntry(
        entry_id="je_1",
        asset="CNY",
        legs=(JournalLeg("alice", -500), JournalLeg("bob", 500)),
    )
    assert sum(leg.delta for leg in e2.legs) == 0

    e3 = JournalEntry(
        entry_id="je_2",
        asset="CNY",
        legs=(
            JournalLeg("patient", -200),
            JournalLeg("@medicare_fund", -800),
            JournalLeg("hospital", 1000),
        ),
    )
    assert sum(leg.delta for leg in e3.legs) == 0

    with pytest.raises(ValueError, match="Unbalanced JournalEntry"):
        JournalEntry(
            entry_id="je_bad",
            asset="CNY",
            legs=(JournalLeg("alice", -500), JournalLeg("bob", 499)),
        )


def test_strict_integer_minor_units_reject_float_and_bool() -> None:
    # JournalLeg rejects float & bool
    with pytest.raises(TypeError):
        JournalLeg("alice", 10.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        JournalLeg("alice", True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        JournalLeg("alice", False)  # type: ignore[arg-type]

    # Outcome.filled_qty rejects float & bool
    with pytest.raises(TypeError):
        Outcome("i1", "a1", "FILLED", filled_qty=1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Outcome("i1", "a1", "FILLED", filled_qty=True)  # type: ignore[arg-type]

    # FixedPointLedger rejects float & bool initial balances
    ledger = FixedPointLedger()
    ledger.register_asset("CNY", LedgerKind.CONSERVED)
    with pytest.raises(TypeError):
        ledger.register_account("CNY", "alice", 100.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ledger.register_account("CNY", "alice", True)  # type: ignore[arg-type]


def test_fixed_point_ledger_atomic_rollback_and_conservation() -> None:
    ledger = FixedPointLedger()
    ledger.register_asset("CNY", LedgerKind.CONSERVED)
    ledger.ensure_system_accounts("CNY")
    ledger.register_account("CNY", "alice", 1000)
    ledger.register_account("CNY", "bob", 500)
    ledger.freeze_baseline()

    # Batch where 2nd entry overdrafts alice -> 100% atomic rollback!
    e1 = JournalEntry("e1", "CNY", (JournalLeg("alice", -400), JournalLeg("bob", 400)))
    e2 = JournalEntry("e2", "CNY", (JournalLeg("alice", -700), JournalLeg("bob", 700)))
    with pytest.raises(LedgerBoundsError):
        ledger.apply_journal_batch([e1, e2], atomic=True)

    # Balances untouched after rollback
    assert ledger.balance("CNY", "alice") == 1000
    assert ledger.balance("CNY", "bob") == 500
    assert ledger.committed_count == 0
    assert ledger.verify_invariants() == []

    # Valid batch including system reserve account (@treasury allowed negative)
    e_ok = JournalEntry(
        "e_ok",
        "CNY",
        (JournalLeg("@treasury", -250), JournalLeg("alice", 250)),
    )
    ledger.apply_journal_batch([e1, e_ok], atomic=True)
    assert ledger.balance("CNY", "alice") == 850
    assert ledger.balance("CNY", "bob") == 900
    assert ledger.balance("CNY", "@treasury") == -250
    assert ledger.total_supply("CNY") == 1500
    assert ledger.verify_invariants() == []


def test_superdense_time_and_event_queue_bounds() -> None:
    assert len(PHASES) == 7
    t0 = SuperdenseTime(0, 0, 0)
    t1 = t0.next_microstep()
    assert t1 == SuperdenseTime(0, 0, 1)
    assert t0 < t1 < t0.next_phase() < t0.next_tick()

    q = EventQueue(max_microsteps=2, max_events_per_tick=10)
    ev1 = ScheduledEvent("ev_b", (0, 1, 0), "topic", {})
    ev2 = ScheduledEvent("ev_a", (0, 1, 0), "topic", {})
    q.schedule(ev1, t0)
    q.schedule(ev2, t0)

    # Canonical tie-break by event_id when target_time matches
    due = q.pop_tick_phase(0, 1)
    assert [e.event_id for e in due] == ["ev_a", "ev_b"]

    # Non-monotonic schedule rejected
    with pytest.raises(NonMonotonicTimeError):
        q.schedule(ScheduledEvent("ev_past", (0, 0, 0), "t", {}), SuperdenseTime(0, 1, 0))

    # Microstep overflow raises MicrostepOverflowError with causal chain
    q.schedule(ScheduledEvent("c1", (0, 6, 1), "cascade", {}), SuperdenseTime(0, 6, 0))
    q.schedule(
        ScheduledEvent("c2", (0, 6, 2), "cascade", {}),
        SuperdenseTime(0, 6, 1),
        cause_event_id="c1",
        cause_reason="chain",
    )
    with pytest.raises(MicrostepOverflowError) as exc_info:
        q.schedule(
            ScheduledEvent("c3", (0, 6, 3), "cascade", {}),
            SuperdenseTime(0, 6, 2),
            cause_event_id="c2",
            cause_reason="chain_overflow",
        )
    assert exc_info.value.limit_kind == "max_microsteps"
    assert len(exc_info.value.causal_chain) >= 3


# ===========================================================================
# 2. SafeExpr AST Evaluator & Dimensional Unit Checking
# ===========================================================================


def test_safe_expr_arithmetic_and_builtins() -> None:
    ev = SafeExprEvaluator()
    env = {
        "a": 10_000,
        "b": 250,
        "xs": [10, 20, 30],
        "self": {"cash": 5000, "active": True},
    }
    assert ev.evaluate("a + b * 2 - 100", env) == 10_400
    assert ev.evaluate("mul_bp(a, b)", env) == 250
    assert ev.evaluate("clamp(150, 0, 100)", env) == 100
    assert ev.evaluate("clamp(-5, 0, 100)", env) == 0
    assert ev.evaluate("floor_div(10, 3)", env) == 3
    assert ev.evaluate("round_floor(7, 2)", env) == 3
    assert ev.evaluate("sum(xs) + min(xs) + max(xs) + len(xs)", env) == 103
    assert ev.evaluate("abs(-42) if self.active and self.cash >= 1000 else 0", env) == 42


def test_safe_expr_division_and_modulo_by_zero() -> None:
    ev = SafeExprEvaluator()
    for bad in ("10 // 0", "10 % 0", "floor_div(10, 0)", "round_floor(10, 0)", "10 / 2"):
        with pytest.raises(SafeExprError):
            ev.evaluate(bad, {})


def test_safe_expr_security_rejections() -> None:
    ev = SafeExprEvaluator()
    malicious = [
        "__import__('os').system('echo pwn')",
        "x.__class__.__mro__",
        "eval('1+1')",
        "exec('x=1')",
        "open('secret.txt')",
        "[i for i in range(10)]",
        "(lambda x: x + 1)(5)",
        "s.upper()",
        "d['__builtins__']",
    ]
    for expr in malicious:
        with pytest.raises(SafeExprError):
            ev.evaluate(expr, {"x": 1, "s": "abc", "d": {"a": 1}})


def test_safe_expr_budget_bounds() -> None:
    ev_small = SafeExprEvaluator(max_nodes=8, max_depth=4)
    # Deep nesting exceeds max_depth
    with pytest.raises(SafeExprError, match="max_depth"):
        ev_small.parse("((((1 + 2) + 3) + 4) + 5)")
    # Wide flat literal exceeds max_nodes without exceeding max_depth
    with pytest.raises(SafeExprError, match="max_nodes"):
        ev_small.parse("[1, 2, 3, 4, 5, 6, 7, 8, 9]")


def test_dimensional_units_compatible_and_quotient_cancellation() -> None:
    units = {
        "cash_a": "Money[CNY]",
        "cash_b": "Money[CNY]",
        "price": "Price[CNY/Shares]",
        "qty": "Count[Shares]",
        "rate": "bp",
    }
    assert check_unit_compatibility("cash_a + cash_b", units) == "Money[CNY]"
    assert check_unit_compatibility("mul_bp(cash_a, rate)", units) == "Money[CNY]"
    assert check_unit_compatibility("price * qty", units) == "Money[CNY]"
    assert check_unit_compatibility("cash_a + price * qty", units) == "Money[CNY]"
    assert check_unit_compatibility("clamp(cash_a, 0, cash_b)", units) == "Money[CNY]"


def test_dimensional_units_incompatible_rejections() -> None:
    units = {
        "cny": "Money[CNY]",
        "usd": "Money[USD]",
        "shares": "Count[Shares]",
    }
    bad_exprs = [
        "cny + usd",
        "cny - usd",
        "cny > shares",
        "cny == usd",
        "cny + shares",
        "clamp(cny, usd, cny)",
        "mul_bp(cny, usd)",
    ]
    for expr in bad_exprs:
        with pytest.raises(SafeExprError):
            check_unit_compatibility(expr, units)


# ===========================================================================
# 3. Compiler, All 14 Built-in AGIL Macros, Hygiene, Write-Skew, SCC & JCS
# ===========================================================================


def _macro_test_world_for(macro_id: str) -> dict[str, Any]:
    """Build a complete schema-valid world invoking one of the 14 built-in AGIL macros."""
    resources = {
        "cash": {"name": "cash", "asset": "CNY", "kind": "CONSERVED", "unit": "CNY"},
        "shares": {"name": "shares", "asset": "Shares", "kind": "CONSERVED", "unit": "Shares"},
        "insurance_pool": {"name": "insurance_pool", "asset": "CNY", "kind": "CONSERVED", "unit": "CNY"},
        "hospital_beds": {"name": "hospital_beds", "asset": "Beds", "kind": "CAPACITATED", "unit": "Beds", "capacity": 100},
        "tax_pool": {"name": "tax_pool", "asset": "CNY", "kind": "CONSERVED", "unit": "CNY"},
        "service_slots": {"name": "service_slots", "asset": "Slots", "kind": "CAPACITATED", "unit": "Slots", "capacity": 50},
        "cpr_stock": {"name": "cpr_stock", "asset": "CPRUnit", "kind": "CAPACITATED", "unit": "CPRUnit", "capacity": 1000},
        "sanction_pool": {"name": "sanction_pool", "asset": "CNY", "kind": "CONSERVED", "unit": "CNY"},
        "bank_reserve": {"name": "bank_reserve", "asset": "CNY", "kind": "CONSERVED", "unit": "CNY"},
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
    return _minimal_valid_world_spec(
        world_id=f"macro_test_{macro_id.replace('.', '_').replace('@', '_')}",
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


def test_all_14_builtin_agil_macros_compile_and_schema_closure() -> None:
    assert len(MACRO_REGISTRY) == 14
    schema = load_schema()
    validator = Draft202012Validator(schema)

    for macro_id in sorted(MACRO_REGISTRY.keys()):
        spec = _macro_test_world_for(macro_id)
        compiled = compile_world(spec)
        assert isinstance(compiled, CompiledWorld)
        assert len(compiled.desugar_trace) == 1
        assert compiled.desugar_trace[0]["macro_id"] == macro_id
        assert len(compiled.ir_digest) == 64

        # Verify pure L0 closure: zero unexpanded macros & canonical_spec validates against Draft 2020-12
        for idef in compiled.canonical_spec["institutions"].values():
            assert "macro" not in idef and "macro_ref" not in idef
        schema_errors = list(validator.iter_errors(compiled.canonical_spec))
        assert schema_errors == [], f"Draft 2020-12 closure failed for {macro_id}: {schema_errors[0].message}"


def test_macro_hygiene_cycle_detection() -> None:
    spec = _minimal_valid_world_spec(
        macros={
            "m_a": {"macro_id": "m_a", "expands_to": {"macro": "m_b"}},
            "m_b": {"macro_id": "m_b", "expands_to": {"macro": "m_a"}},
        },
        institutions={"inst": {"institution_id": "inst", "macro": "m_a"}},
    )
    with pytest.raises(CompileError) as exc:
        compile_world(spec)
    assert exc.value.code == "MACRO_CYCLE"


def test_macro_hygiene_max_depth() -> None:
    # Chain of depth 5 exceeds MAX_EXPANSION_DEPTH = 4
    spec = _minimal_valid_world_spec(
        macros={
            "m1": {"macro_id": "m1", "expands_to": {"macro": "m2"}},
            "m2": {"macro_id": "m2", "expands_to": {"macro": "m3"}},
            "m3": {"macro_id": "m3", "expands_to": {"macro": "m4"}},
            "m4": {"macro_id": "m4", "expands_to": {"macro": "m5"}},
            "m5": {
                "macro_id": "m5",
                "expands_to": {"kernel": "std.auction.uniform_call@1", "resource_scope": ["cash", "shares"]},
            },
        },
        institutions={"inst": {"institution_id": "inst", "macro": "m1"}},
    )
    with pytest.raises(CompileError) as exc:
        compile_world(spec)
    assert exc.value.code == "MACRO_MAX_DEPTH"


def test_macro_hygiene_max_nodes() -> None:
    spec = _macro_test_world_for("macro.stock_call_auction@1")
    with pytest.raises(CompileError) as exc:
        desugar_macros(spec, max_expanded_nodes=2)
    assert exc.value.code == "MACRO_MAX_NODES"


def test_macro_hygiene_capability_escalation() -> None:
    spec = _macro_test_world_for("macro.stock_call_auction@1")
    spec["institutions"]["inst_macro"]["granted_resources"] = ["cash"]  # missing shares!
    with pytest.raises(CompileError) as exc:
        compile_world(spec)
    assert exc.value.code == "MACRO_CAPABILITY_ESCALATION"


def test_macro_hygiene_effect_escalation() -> None:
    spec = _macro_test_world_for("macro.stock_call_auction@1")
    # Forbid LEDGER effect on a macro that posts cash/shares journals
    spec["institutions"]["inst_macro"]["declared_effects"] = ["READ", "PLAN"]
    with pytest.raises(CompileError) as exc:
        compile_world(spec)
    assert exc.value.code == "MACRO_EFFECT_ESCALATION"


def test_macro_hygiene_type_mismatch() -> None:
    spec = _macro_test_world_for("macro.stock_call_auction@1")
    spec["institutions"]["inst_macro"]["params"]["cash_asset"] = "Shares"  # cash is CNY, not Shares!
    with pytest.raises(CompileError) as exc:
        compile_world(spec)
    assert exc.value.code == "MACRO_TYPE_MISMATCH"


def test_compiler_write_skew_conflict_detection() -> None:
    # Unordered concurrent institutions writing contested conserved 'cash' -> WRITE_SKEW_CONFLICT
    conflict_spec = _minimal_valid_world_spec(
        institutions={
            "auction_a": {
                "institution_id": "auction_a",
                "kernel": "std.auction.uniform_call@1",
                "resource_scope": ["cash", "shares"],
            },
            "auction_b": {
                "institution_id": "auction_b",
                "kernel": "std.formula_budgeted@1",
                "resource_scope": ["cash"],
            },
        }
    )
    with pytest.raises(CompileError) as exc:
        compile_world(conflict_spec)
    assert exc.value.code == "WRITE_SKEW_CONFLICT"

    # Parallel combinator with overlapping contested resource -> WRITE_SKEW_CONFLICT
    par_conflict = _minimal_valid_world_spec(
        institutions={
            "par_inst": {
                "institution_id": "par_inst",
                "combinator": {
                    "op": "parallel",
                    "branches": [
                        {"kernel": "std.auction.uniform_call@1", "resource_scope": ["cash", "shares"]},
                        {"kernel": "std.formula_budgeted@1", "resource_scope": ["cash"]},
                    ],
                },
            }
        }
    )
    with pytest.raises(CompileError) as exc2:
        compile_world(par_conflict)
    assert exc2.value.code == "WRITE_SKEW_CONFLICT"

    # Explicit sequential ordering resolves the conflict cleanly
    ordered_spec = copy.deepcopy(conflict_spec)
    ordered_spec["institutions"]["auction_a"]["order"] = 1
    ordered_spec["institutions"]["auction_b"]["order"] = 2
    compiled = compile_world(ordered_spec)
    assert compiled.effect_report.write_skew_conflicts == ()


def test_compiler_tarjan_scc_unbounded_causal_cycle() -> None:
    unbounded_spec = _minimal_valid_world_spec(
        events=[
            {
                "event_id": "margin_call",
                "kind": "trigger_emit",
                "topic": "forced_liquidation",
                "on_topic": "price_drop",
                "delay_ticks": 0,
            },
            {
                "event_id": "fire_sale",
                "kind": "trigger_emit",
                "topic": "price_drop",
                "on_topic": "forced_liquidation",
                "delay_ticks": 0,
            },
        ]
    )
    with pytest.raises(CompileError) as exc:
        compile_world(unbounded_spec)
    assert exc.value.code == "UNBOUNDED_CAUSAL_CYCLE"

    # Adding explicit max_microsteps + overflow policy resolves it and records the SCC
    bounded_spec = copy.deepcopy(unbounded_spec)
    for ev in bounded_spec["events"]:
        ev["max_microsteps"] = 8
        ev["overflow"] = "abort_with_trace"
    compiled = compile_world(bounded_spec)
    assert ("fire_sale", "margin_call") in compiled.effect_report.causal_cycles


def test_compiler_rfc8785_key_order_invariant_ir_digest_and_agency_separation() -> None:
    spec_a = _minimal_valid_world_spec()
    # Reverse top-level and nested dict key insertion orders
    spec_b = {k: spec_a[k] for k in reversed(list(spec_a.keys()))}
    spec_b["metadata"] = {k: spec_a["metadata"][k] for k in reversed(list(spec_a["metadata"].keys()))}
    spec_b["resources"] = {k: spec_a["resources"][k] for k in reversed(list(spec_a["resources"].keys()))}

    c_a = compile_world(spec_a)
    c_b = compile_world(spec_b)
    assert c_a.ir_digest == c_b.ir_digest

    # Agency-Institution Separation: decision cannot directly post ledger mutations
    bad_agency = _minimal_valid_world_spec()
    bad_agency["decisions"] = {
        "rogue_decision": {
            "decision_id": "rogue_decision",
            "role": "citizen",
            "postings": [{"asset": "CNY", "delta": 100}],
        }
    }
    with pytest.raises(CompileError) as exc:
        compile_world(bad_agency)
    assert exc.value.code == "AGENCY_VIOLATION"


# ===========================================================================
# 4. Addressed Counter-PRNG & Oracle Tape
# ===========================================================================


def test_addressed_rng_cross_order_invariance() -> None:
    rng1 = AddressedRNG(experiment_seed=123456, coupling_group="exp_A")
    rng2 = AddressedRNG(experiment_seed=123456, coupling_group="exp_A")

    coords = [(t, f"agent_{i:03d}") for t in range(5) for i in range(20)]
    fwd = {c: (rng1.u64("draw", *c), rng1.randint("pick", 0, 1000, *c), rng1.normal_approx("z", 0.0, 1.0, *c)) for c in coords}
    rev = {c: (rng2.u64("draw", *c), rng2.randint("pick", 0, 1000, *c), rng2.normal_approx("z", 0.0, 1.0, *c)) for c in reversed(coords)}
    assert fwd == rev


def test_counter_stream_lemire_unbiased_sampling() -> None:
    st = CounterStream(999, "lemire_check")
    counts = [0] * 7
    draws = 7000
    for _ in range(draws):
        val = st.next_int(7)
        assert 0 <= val < 7
        counts[val] += 1
    # Expected 1000 per bucket; generous bound to prevent false positives while catching gross bias
    for c in counts:
        assert 850 <= c <= 1150

    # Arbitrary precision n > 2^64
    big_n = (1 << 70) + 12345
    big_val = st.next_int(big_n)
    assert 0 <= big_val < big_n

    # next_unit_pos strictly positive in (0, 1]
    for _ in range(500):
        u = st.next_unit_pos()
        assert 0.0 < u <= 1.0


def test_addressed_rng_crn_with_coupling() -> None:
    base = AddressedRNG(experiment_seed=777, coupling_group="crn_pair_1")
    same = base.with_coupling("crn_pair_1")
    diff = base.with_coupling("crn_pair_2")

    vals_base = [base.u64("shock", t) for t in range(25)]
    vals_same = [same.u64("shock", t) for t in range(25)]
    vals_diff = [diff.u64("shock", t) for t in range(25)]

    assert vals_base == vals_same
    assert vals_base != vals_diff


def test_oracle_tape_r1_exact_replay_and_tamper_detection(tmp_path: Path) -> None:
    tape = OracleTape()
    policy = RulePolicy({"domain": "stock_trading", "strategy": "value"}, tape=tape)
    rng = AddressedRNG(experiment_seed=42)

    obs = {
        "market": {"last_price": 100, "fundamental_value": 120, "symbol": "SHARE_A"},
        "self": {"cash": 50_000, "shares": 20},
    }
    action_space = {"actions": ["place_order", "hold"]}
    act1, pay1, dist1 = policy.decide("ag_1", "trader", obs, action_space, rng, (0, 2, 0))
    assert len(tape) == 1

    # Round-trip JSONL persistence & order-invariant digest
    jsonl_path = tmp_path / "tape.jsonl"
    tape.to_jsonl(jsonl_path)
    reloaded = OracleTape.from_jsonl(jsonl_path)
    assert reloaded.digest() == tape.digest()

    # Exact R1 replay succeeds with identical observation
    replay = ReplayTapePolicy(reloaded, strict_obs_check=True)
    act2, pay2, dist2 = replay.decide("ag_1", "trader", obs, action_space, rng, (0, 2, 0))
    assert (act1, pay1, dist1) == (act2, pay2, dist2)

    # Tampered observation triggers OracleReplayMismatchError
    tampered_obs = copy.deepcopy(obs)
    tampered_obs["market"]["last_price"] = 101
    with pytest.raises(OracleReplayMismatchError):
        replay.decide("ag_1", "trader", tampered_obs, action_space, rng, (0, 2, 0))


def test_llm_oracle_adapter_valid_and_malformed_fallback() -> None:
    rng = AddressedRNG(experiment_seed=55)
    obs = {
        "market": {"last_price": 100, "fundamental_value": 115, "symbol": "SHARE_A"},
        "self": {"cash": 20_000, "shares": 10},
    }
    action_space = {"actions": ["place_order", "hold"]}

    # Valid LLM output
    tape_ok = OracleTape()
    adapter_ok = LLMOracleAdapter(
        llm_fn=lambda prompt, space: '{"action": "hold", "payload": {"reason": "wait"}}',
        model_revision="test-llm-v1",
        tape=tape_ok,
    )
    act, pay, _ = adapter_ok.decide("ag_1", "trader", obs, action_space, rng, (0, 2, 0))
    assert act == "hold" and pay["reason"] == "wait"
    assert tape_ok.records[0].routing_mode == "llm_live"

    # Malformed LLM output triggers deterministic fallback and records reason on tape
    tape_fb = OracleTape()
    adapter_fb = LLMOracleAdapter(
        llm_fn=lambda prompt, space: "NOT VALID JSON {{{",
        model_revision="test-llm-broken",
        tape=tape_fb,
        fallback_policy=RulePolicy({"domain": "stock_trading", "strategy": "value"}),
    )
    act_fb, pay_fb, _ = adapter_fb.decide("ag_1", "trader", obs, action_space, rng, (0, 2, 0))
    assert act_fb in ("place_order", "hold")
    assert "_fallback_reason" in pay_fb
    assert tape_fb.records[0].routing_mode == "llm_fallback"


# ===========================================================================
# 5. All 7 Sparse Multiplex Graphs & 5-Layer Exposure Funnel
# ===========================================================================


def _sample_agents(n: int = 120) -> tuple[list[str], dict[str, str]]:
    ids = [f"ag_{i:04d}" for i in range(n)]
    roles = {aid: f"role_{i % 3}" for i, aid in enumerate(ids)}
    return ids, roles


def test_graph_broadcast_o1_implicit() -> None:
    ids, roles = _sample_agents(500)
    roles[ids[0]] = "regulator"
    rng = AddressedRNG(101)
    layer = generate_multiplex_layer(
        {"layer_id": "bc", "generator": "broadcast", "sender_roles": ["regulator"]},
        ids,
        roles,
        rng,
    )
    assert layer.storage_mode == GraphStorageMode.IMPLICIT_DESCRIPTOR
    assert layer.materialized_edge_count() == 0
    assert layer.edge_count() == 499
    assert len(layer.out_neighbors(0)) == 499
    assert layer.out_neighbors(1) == []


def test_graph_cliques_group_mailbox() -> None:
    ids, roles = _sample_agents(60)
    rng = AddressedRNG(102)
    # 3 roles of 20 each, threshold=16 -> all stored implicitly in GROUP_MAILBOX with 0 CSR edges
    layer = generate_multiplex_layer(
        {"layer_id": "clq", "generator": "cliques", "partition_by": "role", "clique_threshold": 16},
        ids,
        roles,
        rng,
    )
    assert layer.storage_mode == GraphStorageMode.GROUP_MAILBOX
    assert layer.materialized_edge_count() == 0
    assert layer.edge_count() == 3 * 20 * 19
    assert len(layer.out_neighbors(0)) == 19


def test_graph_sparse_erdos_renyi() -> None:
    ids, roles = _sample_agents(300)
    rng = AddressedRNG(103)
    l1 = generate_multiplex_layer(
        {"layer_id": "er", "generator": "sparse_erdos_renyi", "mean_degree": 10.0, "directed": True},
        ids,
        roles,
        rng,
    )
    l2 = generate_multiplex_layer(
        {"layer_id": "er", "generator": "sparse_erdos_renyi", "mean_degree": 10.0, "directed": True},
        ids,
        roles,
        rng,
    )
    assert l1.storage_mode == GraphStorageMode.CSR_STATIC
    assert l1.digest() == l2.digest()
    mean_deg = l1.edge_count() / len(ids)
    assert 8.0 <= mean_deg <= 12.0
    # Zero self-loops
    for u in range(len(ids)):
        assert all(v != u for v, _ in l1.out_neighbors(u))


def test_graph_sbm_community_homophily() -> None:
    ids, roles = _sample_agents(300)
    rng = AddressedRNG(104)
    layer = generate_multiplex_layer(
        {
            "layer_id": "sbm",
            "generator": "sbm_community",
            "intra_p": 0.12,
            "inter_p": 0.01,
            "directed": True,
        },
        ids,
        roles,
        rng,
    )
    intra = 0
    inter = 0
    for u, aid_u in enumerate(ids):
        ru = roles[aid_u]
        for v, _ in layer.out_neighbors(u):
            if roles[ids[v]] == ru:
                intra += 1
            else:
                inter += 1
    assert intra > inter * 3


def test_graph_power_law_hub_heavy_tail() -> None:
    ids, roles = _sample_agents(400)
    rng = AddressedRNG(105)
    cl = generate_multiplex_layer(
        {
            "layer_id": "pl_cl",
            "generator": "power_law_hub",
            "mode": "chung_lu",
            "gamma": 2.3,
            "mean_degree": 8.0,
        },
        ids,
        roles,
        rng,
    )
    degs = [len(cl.out_neighbors(u)) for u in range(len(ids))]
    mean_d = sum(degs) / len(degs)
    assert max(degs) > mean_d * 3.0

    ba = generate_multiplex_layer(
        {"layer_id": "pl_ba", "generator": "power_law_hub", "mode": "barabasi_albert", "m": 4},
        ids,
        roles,
        rng,
    )
    degs_ba = [len(ba.out_neighbors(u)) for u in range(len(ids))]
    assert max(degs_ba) > (sum(degs_ba) / len(degs_ba)) * 3.0


def test_graph_watts_strogatz_small_world() -> None:
    ids, roles = _sample_agents(100)
    rng = AddressedRNG(106)
    ring = generate_multiplex_layer(
        {"layer_id": "ws0", "generator": "watts_strogatz_small_world", "k": 6, "beta": 0.0},
        ids,
        roles,
        rng,
    )
    sw = generate_multiplex_layer(
        {"layer_id": "ws1", "generator": "watts_strogatz_small_world", "k": 6, "beta": 0.15},
        ids,
        roles,
        rng,
    )
    assert ring.edge_count() == 100 * 6
    assert sw.edge_count() == 100 * 6
    assert ring.digest() != sw.digest()


def test_graph_dynamic_rank_exposure() -> None:
    ids, roles = _sample_agents(80)
    rng = AddressedRNG(107)
    l_t0 = generate_multiplex_layer(
        {"layer_id": "feed", "generator": "dynamic_rank_exposure", "top_k": 5},
        ids,
        roles,
        rng,
        tick=0,
    )
    l_t1 = generate_multiplex_layer(
        {"layer_id": "feed", "generator": "dynamic_rank_exposure", "top_k": 5},
        ids,
        roles,
        rng,
        tick=1,
    )
    assert l_t0.storage_mode == GraphStorageMode.EPHEMERAL_TICK
    assert l_t0.edge_count() == 80 * 5
    assert l_t0.digest() != l_t1.digest()


def test_exposure_funnel_5_layers_attention_truncation_and_delay() -> None:
    ids = [f"u_{i}" for i in range(10)]
    roles = {aid: ("kol" if i < 6 else "reader") for i, aid in enumerate(ids)}
    rng = AddressedRNG(108)

    # Broadcast layer with delay_ticks=1 so messages sent at t=0 arrive at t=1
    layer = generate_multiplex_layer(
        {
            "layer_id": "news",
            "generator": "broadcast",
            "sender_roles": ["kol"],
            "delay_ticks": 1,
            "p_del_bp": 10_000,
            "fidelity_bp": 10_000,
            "frame_bias_bp": 1_000,
        },
        ids,
        roles,
        rng,
    )
    attrs = {
        aid: {
            "attention_slots": 2,
            "belief_bp": 4000,
            "confidence_bound_bp": 8000,
            "source_trust_bp": 10_000,
            "belief_step_bp": 2500,
        }
        for aid in ids
    }
    funnel = ExposureFunnel(default_attention_slots=2)
    msgs = [
        FunnelMessage(
            msg_id=f"m_{i}",
            sender_id=ids[i],
            topic="policy",
            stance_bp=4000,
            urgency_bp=5000 + i * 500,
            created_tick=0,
            layer_id="news",
        )
        for i in range(6)
    ]

    res0 = funnel.step(0, {"news": layer}, ids, attrs, msgs, rng)
    assert res0.metrics["delayed_count"] > 0
    assert res0.inbox_by_agent == {}  # all delayed to tick 1

    res1 = funnel.step(1, {"news": layer}, ids, attrs, [], rng)
    assert res1.metrics["dropped_by_attention"] > 0
    for reader in ids[6:]:
        assert len(res1.inbox_by_agent[reader]) == 2  # strict attention slot cap K_i=2
        assert reader in res1.belief_deltas_bp
        assert res1.belief_deltas_bp[reader] > 0
        assert len(res1.distinct_sources_by_agent_topic[(reader, "policy")]) == 2


# ===========================================================================
# 6. Theory-Grounded Population
# ===========================================================================


def test_hamilton_quotas_exact_sum_and_tiebreak() -> None:
    q = hamilton_quotas(100, [("a", 1), ("b", 1), ("c", 1)])
    assert sum(q.values()) == 100
    # Equal remainders (1/3 each) -> lexicographically first key 'a' gets the extra 1
    assert q == {"a": 34, "b": 33, "c": 33}

    q2 = hamilton_quotas(17, [("x", 3), ("y", 5), ("z", 11)])
    assert sum(q2.values()) == 17
    assert all(v >= 0 for v in q2.values())

    assert hamilton_quotas(0, [("a", 5), ("b", 5)]) == {"a": 0, "b": 0}


def test_population_exact_quota_stratified_and_prior_dag() -> None:
    rng = AddressedRNG(201)
    spec = {
        "mode": "conditional_prior_dag",
        "total": 50,
        "strata": [
            {"name": "low", "role": "worker", "weight": 3},
            {"name": "high", "role": "executive", "weight": 2},
        ],
        "attribute_dag": [
            {
                "name": "income",
                "parent": "role",
                "kind": "normal_int",
                "mean": 5000,
                "std": 500,
                "min": 1000,
                "by_parent": {
                    "executive": {"mean": 25000, "std": 2000, "min": 10000},
                },
            },
            {"name": "savings", "kind": "derived_int", "source": "income", "scale": 2.0, "min": 0},
        ],
        "ledger_mapping": {"savings": "CNY"},
    }
    ids, attrs, ledgers = generate_population(spec, rng)
    assert len(ids) == 50
    exec_incomes = [attrs[a]["income"] for a in ids if attrs[a]["role"] == "executive"]
    work_incomes = [attrs[a]["income"] for a in ids if attrs[a]["role"] == "worker"]
    assert len(exec_incomes) == 20 and len(work_incomes) == 30
    assert min(exec_incomes) > max(work_incomes)
    assert all(type(ledgers[a]["CNY"]) is int for a in ids)


def test_population_agil_calibrated_all_four_domains() -> None:
    for dom in ("L", "A", "G", "I"):
        assert (AGIL_PACK_DIR / f"domain_{dom}.json").is_file()

    rng = AddressedRNG(202)
    # Generate balanced cohorts across all 4 AGIL packs (L, A, G, I)
    ids, attrs, ledgers = generate_population(
        {
            "cohorts": [
                {"mode": "agil_calibrated", "domains": [dom], "total": 20}
                for dom in ("L", "A", "G", "I")
            ]
        },
        rng,
        agil_pack_dir=str(AGIL_PACK_DIR),
    )
    assert len(ids) == 80
    domains_seen = {attrs[aid]["agil_domain"] for aid in ids}
    assert domains_seen == {"L", "A", "G", "I"}

    for aid in ids:
        a = attrs[aid]
        # Parsons AGIL functional links
        fl = a["functional_links"]
        assert fl["primary_subsystem"] in {"L", "A", "G", "I"}
        assert fl["primary_medium"] in {"money", "power", "influence", "value_commitments"}
        assert sum(fl["subsystem_couplings_bp"].values()) == 10_000
        # Merton role relations
        rr = a["role_relations"]
        assert {"peer_roles", "hub_counterparts", "audience_counterparts"} <= set(rr.keys())
        # Bourdieu 4 forms of capital
        caps = a["capitals"]
        assert set(caps.keys()) == {"economic", "cultural", "social", "symbolic"}
        assert all(isinstance(v, int) and 500 <= v <= 10_000 for v in caps.values())
        # Psychological baseline
        pb = a["psych_baseline"]
        assert {"authority_trust", "risk_tolerance", "loss_sensitivity", "conformity", "attention_slots"} <= set(pb.keys())
        # Exact integer currency_cents ledger
        assert type(ledgers[aid]["currency_cents"]) is int and ledgers[aid]["currency_cents"] >= 10_000


# ===========================================================================
# 7. All 8 Canonical Resolution Kernels (K1..K8) & 4 Combinators
# ===========================================================================


def test_default_kernel_registry_complete() -> None:
    assert len(DEFAULT_KERNEL_REGISTRY) == 14
    for kid in KERNEL_FAMILIES.values():
        assert kid in DEFAULT_KERNEL_REGISTRY
        props = DEFAULT_KERNEL_REGISTRY.properties(kid)
        assert props.kernel_id == kid
        assert props.deterministic is True


def test_k1_formula_budgeted_medical_and_tax_conservation_and_perm_inv() -> None:
    k1 = FormulaBudgetedKernel()
    rng = AddressedRNG(301)
    view = FrozenView(
        tick=1,
        ledger_balances={"@medicare_fund": {"cash": 1000}},
        agent_attrs={
            "p1": {"rem_deductible_cent": 100, "copay_bp": 2000, "rem_cap_cent": 5000},
            "p2": {"rem_deductible_cent": 0, "copay_bp": 2000, "rem_cap_cent": 5000},
        },
    )
    intents = (
        Intent("c1", "p1", "claim", {"bill_cent": 1000, "hospital_id": "hosp_1"}, (1, 2, 0)),
        Intent("c2", "p2", "claim", {"bill_cent": 1000, "hospital_id": "hosp_1"}, (1, 2, 0)),
    )
    # Fund has 1000, claims due = 720 + 800 = 1520 -> PRO_RATA_HAIRCUT
    plan_a = k1.resolve(view, intents, ResourceEnvelope(), {"mode": "medical_reimbursement", "insolvency_policy": "PRO_RATA_HAIRCUT"}, rng)
    plan_b = k1.resolve(view, tuple(reversed(intents)), ResourceEnvelope(), {"mode": "medical_reimbursement", "insolvency_policy": "PRO_RATA_HAIRCUT"}, rng)
    assert plan_a.certificate.valid
    assert plan_a.certificate.summary["rounding_drift"] == 0
    assert plan_a.certificate.summary["total_insurer_paid"] == 1000
    assert plan_a.certificate.summary["total_patient_paid"] == 1000
    assert plan_a.outcomes == plan_b.outcomes
    assert plan_a.postings == plan_b.postings

    # DEFICIT_TREASURY_BACKSTOP covers full 1520 via @treasury
    plan_bs = k1.resolve(view, intents, ResourceEnvelope(), {"mode": "medical_reimbursement", "insolvency_policy": "DEFICIT_TREASURY_BACKSTOP"}, rng)
    assert plan_bs.certificate.valid
    assert plan_bs.certificate.summary["backstop_amount"] == 520
    assert all(sum(l.delta for l in e.legs) == 0 for e in plan_bs.postings)

    # Progressive tax + UBI mode
    tax_intents = (
        Intent("t1", "rich", "tax", {"income": 2_000_000}, (1, 2, 0)),
        Intent("t2", "poor", "tax", {"income": 200_000}, (1, 2, 0)),
    )
    plan_tax = k1.resolve(
        view,
        tax_intents,
        ResourceEnvelope(),
        {"mode": "progressive_tax_subsidy", "universal_dividend": True},
        rng,
    )
    assert plan_tax.certificate.valid
    assert plan_tax.certificate.summary["total_tax_collected"] > 0
    assert plan_tax.certificate.summary["total_subsidy_paid"] == plan_tax.certificate.summary["total_tax_collected"]


def test_k2_capacity_allocation_all_4_methods_and_perm_inv() -> None:
    k2 = CapacityAllocationKernel()
    rng = AddressedRNG(302)
    view = FrozenView(tick=1)
    intents = (
        Intent("i1", "a1", "req", {"qty": 4, "priority_score": 10, "weight": 3}, (1, 2, 0), logical_seq=2),
        Intent("i2", "a2", "req", {"qty": 4, "priority_score": 50, "weight": 1}, (1, 2, 0), logical_seq=0),
        Intent("i3", "a3", "req", {"qty": 4, "priority_score": 30, "weight": 2}, (1, 2, 0), logical_seq=1),
    )
    for method in ("fifo", "seeded_lottery", "priority_score", "proportional_hamilton"):
        params = {"method": method, "capacity": 5, "allow_partial": True}
        p1 = k2.resolve(view, intents, ResourceEnvelope(), params, rng)
        p2 = k2.resolve(view, tuple(reversed(intents)), ResourceEnvelope(), params, rng)
        assert p1.certificate.valid
        assert p1.outcomes == p2.outcomes
        assert sum(o.filled_qty for o in p1.outcomes) == 5

    # Verify priority_score awards highest score first (a2=4, a3=1, a1=0)
    p_prio = k2.resolve(view, intents, ResourceEnvelope(), {"method": "priority_score", "capacity": 5, "allow_partial": True}, rng)
    fills = {o.agent_id: o.filled_qty for o in p_prio.outcomes}
    assert fills == {"a2": 4, "a3": 1, "a1": 0}


def test_k3_uniform_call_auction_conservation_and_perm_inv() -> None:
    k3 = UniformCallAuctionKernel()
    rng = AddressedRNG(303)
    view = FrozenView(tick=1, public_state={"p_ref": 105})
    intents = (
        Intent("b1", "buyer1", "order", {"side": "BUY", "price": 110, "qty": 10}, (1, 2, 0)),
        Intent("b2", "buyer2", "order", {"side": "BUY", "price": 105, "qty": 10}, (1, 2, 0)),
        Intent("s1", "seller1", "order", {"side": "SELL", "price": 100, "qty": 10}, (1, 2, 0)),
        Intent("s2", "seller2", "order", {"side": "SELL", "price": 105, "qty": 5}, (1, 2, 0)),
    )
    params = {"asset_id": "SHARE", "cash_asset": "cash", "p_ref": 105, "allocation_policy": "PRO_RATA"}
    p1 = k3.resolve(view, intents, ResourceEnvelope(), params, rng)
    p2 = k3.resolve(view, tuple(reversed(intents)), ResourceEnvelope(), params, rng)
    assert p1.certificate.valid
    assert p1.certificate.summary["clearing_price"] == 105
    assert p1.certificate.summary["clearing_volume"] == 15
    assert p1.outcomes == p2.outcomes
    assert p1.postings == p2.postings
    # Exact zero-drift conservation
    assert all(sum(leg.delta for leg in e.legs) == 0 for e in p1.postings)


def test_k4_continuous_lob_order_sensitivity_tif_and_stp() -> None:
    k4 = ContinuousLOBKernel()
    rng = AddressedRNG(304)
    view = FrozenView(tick=1)

    # Order sensitivity: two competing buys at 100 vs one resting sell at 100 for qty 5
    # Earlier logical_seq wins fill!
    sell = Intent("s1", "seller", "order", {"side": "SELL", "price": 100, "qty": 5}, (1, 2, 0), logical_seq=0)
    buy_a = Intent("b_a", "buyer_a", "order", {"side": "BUY", "price": 100, "qty": 5}, (1, 2, 0), logical_seq=1)
    buy_b = Intent("b_b", "buyer_b", "order", {"side": "BUY", "price": 100, "qty": 5}, (1, 2, 0), logical_seq=2)
    p_ab = k4.resolve(view, (sell, buy_a, buy_b), ResourceEnvelope(), {"asset_id": "S"}, rng)
    out_ab = {o.agent_id: o.filled_qty for o in p_ab.outcomes}
    assert out_ab["buyer_a"] == 5 and out_ab["buyer_b"] == 0

    # Swap logical_seq -> buyer_b wins instead (proving explicit order sensitivity!)
    buy_a_late = Intent("b_a", "buyer_a", "order", {"side": "BUY", "price": 100, "qty": 5}, (1, 2, 0), logical_seq=2)
    buy_b_early = Intent("b_b", "buyer_b", "order", {"side": "BUY", "price": 100, "qty": 5}, (1, 2, 0), logical_seq=1)
    p_ba = k4.resolve(view, (sell, buy_a_late, buy_b_early), ResourceEnvelope(), {"asset_id": "S"}, rng)
    out_ba = {o.agent_id: o.filled_qty for o in p_ba.outcomes}
    assert out_ba["buyer_b"] == 5 and out_ba["buyer_a"] == 0

    # FOK fails if insufficient liquidity; STP blocks self-trade
    fok_big = Intent("fok1", "buyer_x", "order", {"side": "BUY", "price": 100, "qty": 10, "tif": "FOK"}, (1, 2, 0), logical_seq=1)
    self_buy = Intent("stp1", "seller", "order", {"side": "BUY", "price": 100, "qty": 3}, (1, 2, 0), logical_seq=2)
    p_stp = k4.resolve(view, (sell, fok_big, self_buy), ResourceEnvelope(), {"asset_id": "S", "stp_mode": "CANCEL_NEWEST"}, rng)
    assert p_stp.certificate.valid
    out_stp = {o.intent_id: o.status for o in p_stp.outcomes}
    assert out_stp["fok1"] == "UNFILLED"
    assert "stp_no_self_trades" in p_stp.certificate.checks
    assert p_stp.certificate.summary["stp_triggered_count"] == 1
    assert p_stp.certificate.summary["trade_count"] == 0


def test_k5_bilateral_matching_da_and_greedy_perm_inv() -> None:
    k5 = BilateralMatchingKernel()
    rng = AddressedRNG(305)
    view = FrozenView(tick=1)
    intents = (
        Intent("w1", "worker1", "pref", {"side": "PROPOSER", "preferences": ["firmA", "firmB"]}, (1, 2, 0)),
        Intent("w2", "worker2", "pref", {"side": "PROPOSER", "preferences": ["firmA", "firmB"]}, (1, 2, 0)),
        Intent("f1", "firmA", "pref", {"side": "RECEIVER", "capacity": 1, "preferences": ["worker2", "worker1"], "wage": 500}, (1, 2, 0)),
        Intent("f2", "firmB", "pref", {"side": "RECEIVER", "capacity": 1, "preferences": ["worker1", "worker2"], "wage": 400}, (1, 2, 0)),
    )
    p1 = k5.resolve(view, intents, ResourceEnvelope(), {"method": "deferred_acceptance", "settle_contracts": True}, rng)
    p2 = k5.resolve(view, tuple(reversed(intents)), ResourceEnvelope(), {"method": "deferred_acceptance", "settle_contracts": True}, rng)
    assert p1.certificate.valid
    assert p1.certificate.summary["blocking_pairs"] == 0
    assert p1.certificate.summary["pairs"] == [["worker1", "firmB"], ["worker2", "firmA"]]
    assert p1.outcomes == p2.outcomes
    assert p1.postings == p2.postings
    assert all(sum(leg.delta for leg in e.legs) == 0 for e in p1.postings)


def test_k6_feed_ranking_diversity_cap_and_viral_pool() -> None:
    k6 = FeedRankingExposureKernel()
    rng = AddressedRNG(306)
    contents = {
        "c1": {"content_id": "c1", "author_id": "kol_1", "quality_bp": 9000, "engagement_bp": 9000, "tags": ["tech"]},
        "c2": {"content_id": "c2", "author_id": "kol_1", "quality_bp": 8800, "engagement_bp": 8500, "tags": ["tech"]},
        "c3": {"content_id": "c3", "author_id": "kol_1", "quality_bp": 8700, "engagement_bp": 8200, "tags": ["tech"]},
        "c4": {"content_id": "c4", "author_id": "kol_2", "quality_bp": 7000, "engagement_bp": 5500, "tags": ["tech"]},
    }
    view = FrozenView(tick=1, public_state={"contents": contents})
    intents = (
        Intent("v1", "viewer_1", "REQUEST_FEED", {"interest_tags": ["tech"], "attention_budget_k": 3}, (1, 2, 0)),
    )
    plan = k6.resolve(view, intents, ResourceEnvelope(), {"creator_diversity_cap": 1}, rng)
    assert plan.certificate.valid
    assert "c1" in plan.certificate.summary["viral_pool"]
    shown = plan.outcomes[0].details["exposed_content_ids"]
    # Diversity cap = 1 allows at most 1 item from kol_1 and 1 from kol_2
    assert len(shown) == 2
    authors = [contents[cid]["author_id"] for cid in shown]
    assert len(set(authors)) == 2


def test_k7_collective_choice_abstention_mode_flip_and_enact() -> None:
    k7 = CollectiveChoiceKernel()
    rng = AddressedRNG(307)
    view = FrozenView(tick=1)
    # 3 YES, 2 NO, 3 ABSTAIN out of 8 eligible (quorum 50% met since 8/8 cast)
    ballots = (
        Intent("v1", "a1", "vote", {"choice": "YES"}, (1, 2, 0)),
        Intent("v2", "a2", "vote", {"choice": "YES"}, (1, 2, 0)),
        Intent("v3", "a3", "vote", {"choice": "YES"}, (1, 2, 0)),
        Intent("v4", "a4", "vote", {"choice": "NO"}, (1, 2, 0)),
        Intent("v5", "a5", "vote", {"choice": "NO"}, (1, 2, 0)),
        Intent("v6", "a6", "vote", {"choice": "ABSTAIN"}, (1, 2, 0)),
        Intent("v7", "a7", "vote", {"choice": "ABSTAIN"}, (1, 2, 0)),
        Intent("v8", "a8", "vote", {"choice": "ABSTAIN"}, (1, 2, 0)),
    )
    common = {"proposal_id": "prop_tax", "eligible_voters": [f"a{i}" for i in range(1, 9)], "quorum_bp": 5000, "threshold_bp": 5000}

    # exclude_from_denom -> 3 / 5 = 60% > 50% -> PASSED + Enact mutation
    p_excl = k7.resolve(view, ballots, ResourceEnvelope(), {**common, "abstention_mode": "exclude_from_denom"}, rng)
    assert p_excl.certificate.valid
    assert p_excl.certificate.summary["passed"] is True
    assert any(m.op == "Enact" for m in p_excl.mutations)

    # count_as_no -> 3 / 8 = 37.5% < 50% -> REJECTED + NO Enact mutation
    p_cnt = k7.resolve(view, ballots, ResourceEnvelope(), {**common, "abstention_mode": "count_as_no"}, rng)
    assert p_cnt.certificate.valid
    assert p_cnt.certificate.summary["passed"] is False
    assert not any(m.op == "Enact" for m in p_cnt.mutations)


def test_k8_complex_contagion_double_buffered_and_cpr() -> None:
    k8 = ComplexContagionFlowKernel()
    rng = AddressedRNG(308)

    # Chain A -> B -> C with abs_thresh=1: only A active at t -> B activates, C MUST NOT activate in same tick!
    view = FrozenView(
        tick=1,
        agent_attrs={"A": {"activated": True}, "B": {"activated": False}, "C": {"activated": False}},
    )
    in_edges = {"B": [("A", 10_000)], "C": [("B", 10_000)]}
    plan1 = k8.resolve(
        view,
        (),
        ResourceEnvelope(),
        {"mode": "complex_contagion", "rule": "ABS_ONLY", "default_abs_thresh": 1, "in_edges": in_edges},
        rng,
    )
    assert plan1.certificate.valid
    assert plan1.certificate.summary["newly_activated"] == ["B"]  # C not activated due to double-buffering!

    # Centola complex contagion (abs_thresh=2): D needs 2 active neighbors
    view_cc = FrozenView(
        tick=1,
        agent_attrs={"s1": {"activated": True}, "s2": {"activated": True}, "d1": {"activated": False}, "d2": {"activated": False}},
    )
    plan_cc = k8.resolve(
        view_cc,
        (),
        ResourceEnvelope(),
        {
            "mode": "complex_contagion",
            "rule": "ABS_ONLY",
            "default_abs_thresh": 2,
            "in_edges": {"d1": [("s1", 10_000)], "d2": [("s1", 10_000), ("s2", 10_000)]},
        },
        rng,
    )
    assert plan_cc.certificate.summary["newly_activated"] == ["d2"]

    # Ostrom CPR harvest + graduated sanction
    cpr_intents = (
        Intent("h1", "fisher_1", "harvest", {"qty": 10}, (1, 2, 0)),
        Intent("h2", "fisher_2", "harvest", {"qty": 25}, (1, 2, 0)),  # violates quota=15
    )
    plan_cpr = k8.resolve(
        FrozenView(tick=1),
        cpr_intents,
        ResourceEnvelope(),
        {
            "mode": "cpr_harvest_sanction",
            "stock": 100,
            "carrying_capacity": 100,
            "regen_rate_bp": 1000,
            "quota_per_agent": 15,
            "monitor_prob_bp": 10_000,
            "base_fine": 50,
            "per_unit_fine": 10,
            "unit_revenue": 20,
        },
        rng,
    )
    assert plan_cpr.certificate.valid
    assert plan_cpr.certificate.summary["total_harvested"] == 35
    assert plan_cpr.certificate.summary["violators_fined"] == 1
    assert plan_cpr.certificate.summary["total_fines"] == 150
    assert all(sum(l.delta for l in e.legs) == 0 for e in plan_cpr.postings)


def test_combinator_sequential_composition() -> None:
    k2 = CapacityAllocationKernel()
    k1 = FormulaBudgetedKernel()

    def _adapter(mid_view: FrozenView, plan1: ResolutionPlan, orig: tuple[Intent, ...]) -> tuple[Intent, ...]:
        # Only patients who got a hospital slot proceed to medical reimbursement
        admitted_agents = {o.agent_id for o in plan1.outcomes if o.filled_qty > 0}
        return tuple(
            Intent(f"bill_{i.intent_id}", i.agent_id, "claim", {"bill_cent": 1000, "hospital_id": "h1"}, i.logical_time)
            for i in orig
            if i.agent_id in admitted_agents
        )

    seq = SequentialCombinator(k2, k1, intent_adapter=_adapter)
    view = FrozenView(tick=1, ledger_balances={"@medicare_fund": {"cash": 10_000}})
    intents = (
        Intent("r1", "p1", "visit", {"qty": 1, "priority_score": 90}, (1, 2, 0)),
        Intent("r2", "p2", "visit", {"qty": 1, "priority_score": 10}, (1, 2, 0)),
    )
    plan = seq.resolve(
        view,
        intents,
        ResourceEnvelope(),
        {
            "k1": {"method": "priority_score", "capacity": 1},
            "k2": {"mode": "medical_reimbursement", "default_copay_bp": 2000},
        },
        AddressedRNG(309),
    )
    assert plan.certificate.valid
    assert len(plan.postings) == 1  # only p1 got admitted & billed
    assert all(sum(l.delta for l in e.legs) == 0 for e in plan.postings)


def test_combinator_parallel_disjoint_and_write_skew_error() -> None:
    k3 = UniformCallAuctionKernel()
    k1 = FormulaBudgetedKernel()
    k6 = FeedRankingExposureKernel()
    k7 = CollectiveChoiceKernel()

    # Overlapping resource_scope ('ledger.cash') raises WriteSkewConflictError statically!
    with pytest.raises(WriteSkewConflictError) as exc:
        ParallelCombinator(k3, k1)
    assert "ledger.cash" in exc.value.overlap

    # Disjoint resource_scope succeeds cleanly
    par = ParallelCombinator(
        k6,
        k7,
        intent_router=lambda xs: (
            tuple(i for i in xs if i.intent_type == "REQUEST_FEED"),
            tuple(i for i in xs if i.intent_type == "VOTE"),
        ),
    )
    view = FrozenView(
        tick=1,
        public_state={"contents": {"c1": {"content_id": "c1", "author_id": "a1", "quality_bp": 8000, "engagement_bp": 5000, "tags": []}}},
    )
    intents = (
        Intent("f1", "u1", "REQUEST_FEED", {"attention_budget_k": 1}, (1, 2, 0)),
        Intent("v1", "u1", "VOTE", {"choice": "YES"}, (1, 2, 0)),
    )
    plan = par.resolve(
        view,
        intents,
        ResourceEnvelope(),
        {"k1": {}, "k2": {"eligible_voters": ["u1"], "quorum_bp": 5000, "threshold_bp": 5000}},
        AddressedRNG(310),
    )
    assert plan.certificate.valid
    assert "parallel_disjoint_resource_scope_verified" in plan.certificate.checks


def test_combinator_groupby_canonical_partition() -> None:
    k3 = UniformCallAuctionKernel()
    gb = GroupByCombinator(lambda i: str(i.payload["symbol"]), k3, key_name="asset_id")
    view = FrozenView(tick=1, public_state={"p_ref": 100})
    intents = (
        Intent("b_b", "u1", "order", {"symbol": "SYM_B", "side": "BUY", "price": 200, "qty": 2}, (1, 2, 0)),
        Intent("s_b", "u2", "order", {"symbol": "SYM_B", "side": "SELL", "price": 200, "qty": 2}, (1, 2, 0)),
        Intent("b_a", "u1", "order", {"symbol": "SYM_A", "side": "BUY", "price": 100, "qty": 3}, (1, 2, 0)),
        Intent("s_a", "u2", "order", {"symbol": "SYM_A", "side": "SELL", "price": 100, "qty": 3}, (1, 2, 0)),
    )
    plan = gb.resolve(view, intents, ResourceEnvelope(), {"cash_asset": "cash"}, AddressedRNG(311))
    assert plan.certificate.valid
    assert plan.certificate.summary["groups"] == ["SYM_A", "SYM_B"]
    assert all(sum(l.delta for l in e.legs) == 0 for e in plan.postings)


def test_combinator_bounded_fixpoint_convergence_and_overflow() -> None:
    k8 = ComplexContagionFlowKernel()
    view = FrozenView(
        tick=1,
        agent_attrs={"A": {"activated": True}, "B": {"activated": False}, "C": {"activated": False}},
    )
    params = {
        "mode": "complex_contagion",
        "rule": "ABS_ONLY",
        "default_abs_thresh": 1,
        "in_edges": {"B": [("A", 10_000)], "C": [("B", 10_000)]},
    }

    # Converges in 3 steps (step 0: B, step 1: C, step 2: none -> converged)
    fix_ok = BoundedFixpointCombinator(
        k8,
        max_microsteps=5,
        converged_fn=lambda prev_v, next_v, step_plan: step_plan.certificate.summary["newly_activated_count"] == 0,
    )
    plan = fix_ok.resolve(view, (), ResourceEnvelope(), params, AddressedRNG(312))
    assert plan.certificate.valid
    assert plan.certificate.summary["converged"] is True
    assert plan.certificate.summary["microsteps_run"] == 3

    # Overflow when max_microsteps=1 -> raises FixpointOverflowError with causal trace
    fix_ov = BoundedFixpointCombinator(
        k8,
        max_microsteps=1,
        converged_fn=lambda prev_v, next_v, step_plan: step_plan.certificate.summary["newly_activated_count"] == 0,
        overflow="abort_with_trace",
    )
    with pytest.raises(FixpointOverflowError) as exc:
        fix_ov.resolve(view, (), ResourceEnvelope(), params, AddressedRNG(312))
    assert len(exc.value.trace) == 1


# ===========================================================================
# 8. 7-Phase Reference Engine, Theorems 1 & 2, CRN & ssinfra Lowering
# ===========================================================================


def test_engine_theorem1_schedule_independence() -> None:
    spec = _make_stock_market_runtime_spec(num_traders=14, p_ref=100, seed=4242)
    policy = RulePolicy({"domain": "stock_trading", "threshold_bp": 100})
    report = ReferenceEngine.verify_schedule_independence(spec, ticks=6, policies=policy, shuffle_seed=777)

    assert report.equivalent is True
    assert report.tick_digests_match is True
    assert report.first_divergence_tick is None
    assert report.merkle_root_sequential == report.merkle_root_reordered
    assert report.sequential_result.invariant_violations == []
    assert report.reordered_result.invariant_violations == []


def test_engine_theorem2_compositional_conservation_zero_drift() -> None:
    spec = _make_stock_market_runtime_spec(num_traders=12, p_ref=100, seed=1337)
    policy = RulePolicy({"domain": "stock_trading", "threshold_bp": 100})
    engine = ReferenceEngine(spec, policies=policy)
    res = engine.run(ticks=6)

    assert res.invariant_violations == []
    assert engine._merkle.verify_chain() is True

    # Exact zero drift at every single tick for both cash and SHARE_A
    expected_cash = 12 * 50_000
    expected_shares = 12 * 100
    for m in res.metrics_history:
        assert m["ledger_total_cash"] == expected_cash
        assert m["ledger_total_SHARE_A"] == expected_shares
    # Ensure actual trading happened (non-trivial test!)
    assert sum(m["volume_SHARE_A"] for m in res.metrics_history) > 0


def test_engine_separated_social_facts_intent_outcome_settlement() -> None:
    # Gate rejects all orders with qty > 0 -> agents submit intent, get REJECTED outcome, zero settlement!
    spec = _make_stock_market_runtime_spec(
        num_traders=4,
        p_ref=100,
        seed=555,
        admit_gates=["intent.qty < 0"],  # always rejects place_order
    )
    policy = RulePolicy({"domain": "stock_trading", "strategy": "value", "threshold_bp": 50})
    engine = ReferenceEngine(spec, policies=policy)
    res = engine.run(ticks=1)

    snap_agents = res.final_snapshot.agent_attrs
    rejected_seen = False
    for aid, a in snap_agents.items():
        assert a["last_intent"] is not None
        if a["last_intent"]["intent_type"] == "place_order":
            rejected_seen = True
            assert a["last_outcome"]["status"] == "REJECTED"
            assert a["last_settlement"] is None
    assert rejected_seen is True


def test_engine_crn_fork_and_intervene() -> None:
    spec = _make_stock_market_runtime_spec(num_traders=12, p_ref=100, seed=2025)
    policy = RulePolicy({"domain": "stock_trading", "threshold_bp": 100})
    engine = ReferenceEngine(spec, policies=policy)
    pre_run = engine.run(ticks=5)
    orig_merkle = pre_run.merkle_root

    # Fork at tick 2 and impose a tight price ceiling (p_max=90) that blocks trades >= 91
    cf = engine.fork_and_intervene(
        fork_tick=2,
        intervention_patch={"institutions": {"call_auction": {"params": {"p_max": 90}}}},
        end_tick=5,
    )
    # Original engine was not mutated
    assert engine._merkle.merkle_root == orig_merkle
    # Pre-fork ticks (0, 1) are bit-identical with exact 0 delta
    assert cf.baseline.trajectory_digests[:2] == cf.treatment.trajectory_digests[:2]
    for pre_tick in (0, 1):
        d = cf.paired_deltas[pre_tick]
        for k, v in d.items():
            if k != "tick":
                assert v == 0, f"Pre-fork tick {pre_tick} had non-zero delta for {k}: {v}"
    # Post-fork trajectories diverge cleanly under the policy intervention
    assert cf.baseline.merkle_root != cf.treatment.merkle_root


def test_engine_r1_exact_replay_from_oracle_tape() -> None:
    spec = _make_stock_market_runtime_spec(num_traders=10, p_ref=100, seed=8080)
    policy = RulePolicy({"domain": "stock_trading", "threshold_bp": 100})
    eng_rec = ReferenceEngine(
        spec,
        execution_policy=ExecutionPolicy(replay_profile="R2_SEEDED_REEXEC"),
        policies=policy,
    )
    res_rec = eng_rec.run(ticks=4)
    assert len(res_rec.oracle_tape) == 40

    # Replay with R1_EXACT_REPLAY using ONLY the recorded tape (no live policy needed!)
    eng_rep = ReferenceEngine(
        spec,
        execution_policy=ExecutionPolicy(replay_profile="R1_EXACT_REPLAY"),
        oracle_tape=res_rec.oracle_tape,
    )
    res_rep = eng_rep.run(ticks=4)
    assert res_rep.merkle_root == res_rec.merkle_root
    assert res_rep.trajectory_digests == res_rec.trajectory_digests


def test_lower_to_ssinfra_plan_staleness_and_no_silent_downgrade() -> None:
    # Verify Mechanism-Aware Staleness classification directly
    c_k3 = classify_institution_staleness("m_k3", {"kernel": "std.auction.uniform_call@1"})
    c_k4 = classify_institution_staleness("m_k4", {"kernel": "std.lob.continuous@1"})
    c_k2 = classify_institution_staleness("m_k2", {"kernel": "std.allocate.capacity@1"})
    c_k8_simple = classify_institution_staleness("m_k8s", {"kernel": "std.flow.contagion@1", "params": {"mode": "simple"}})
    c_k8_complex = classify_institution_staleness("m_k8c", {"kernel": "std.flow.contagion@1", "params": {"mode": "complex"}})

    assert c_k3["staleness_class"] == StalenessClass.STRICT_LOGICAL_BATCH.value
    assert c_k4["staleness_class"] == StalenessClass.EXPLICIT_ORDER.value
    assert c_k2["staleness_class"] == StalenessClass.STRICT_CONSISTENT_OR_QUOTA.value
    assert c_k8_simple["staleness_class"] == StalenessClass.BOUNDED_STALENESS_OK.value
    assert c_k8_complex["staleness_class"] == StalenessClass.DYNAMIC_TIGHTEN.value

    # Full plan lowering
    spec = _make_stock_market_runtime_spec(num_traders=10)
    plan = lower_to_ssinfra_plan(
        spec,
        ExecutionPolicy(num_shards=4, hub_mirroring=True, logical_observation_lag=0),
    )
    assert plan["system15_routing_contract"]["allow_silent_load_downgrade"] is False
    assert plan["checkpoint_wal_alignment"]["export_triggers_physical_block"] is False
    assert plan["schedule_independence_preconditions"]["preconditions_satisfied"] is True
    assert any(m["source_layer"] == "kol_hub" for m in plan["hub_mirrors"])

    # Requesting observation lag > effective_max_s triggers explicit Theorem 3 warning
    plan_stale = lower_to_ssinfra_plan(
        spec,
        ExecutionPolicy(num_shards=4, logical_observation_lag=2),
    )
    assert plan_stale["schedule_independence_preconditions"]["preconditions_satisfied"] is False
    assert len(plan_stale["schedule_independence_preconditions"]["warnings"]) >= 1


def test_semantic_snapshot_forbids_physical_metadata() -> None:
    snap = SemanticSnapshot(
        logical_time=(0, 6, 0),
        public_state={"price": 100, "wall_clock": 1700000000.0},
        agent_attrs={},
        ledger_balances={},
        institution_versions={"m": 1},
    )
    with pytest.raises(ValueError, match="Physical runtime metadata key"):
        snap.semantic_digest()
