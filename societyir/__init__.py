"""SocietyIR v1.0-beta: Effect-Typed Institutional Intermediate Representation for Social Simulation.

Top-level package exports covering:
  - Schema & Safe Pure Expression DSL (`societyir.schema`)
  - Compiler: Validation, Hygienic Desugaring & Static Effect Checking (`societyir.compiler`)
  - Canonical Resolution Kernels K1..K8 & 4 Algebraic Combinators (`societyir.kernels`)
  - Experiment Subsystem: AddressedRNG, OracleTape, Multiplex Graphs & Population (`societyir.experiment`)
  - Operational Semantics: 7-Phase ReferenceEngine, SuperdenseTime, FixedPointLedger,
    SemanticSnapshot/MerkleTrajectoryLedger & ssinfra Lowering (`societyir.semantics`)
"""

from __future__ import annotations

from typing import Any

from societyir.experiment import (
    AddressedRNG,
    CounterStream,
    ExposureFunnel,
    FunnelMessage,
    GraphLayer,
    LLMOracleAdapter,
    OracleDecisionRecord,
    OracleReplayMismatchError,
    OracleTape,
    PolicyProtocol,
    ProspectTheoryPolicy,
    ReplayTapePolicy,
    RulePolicy,
    generate_multiplex_layer,
    generate_population,
    hamilton_quotas,
)
from societyir.kernels import (
    DEFAULT_KERNEL_REGISTRY,
    BoundedFixpointCombinator,
    FrozenView,
    GroupByCombinator,
    KernelRegistry,
    ParallelCombinator,
    ResolutionKernel,
    ResourceEnvelope,
    SequentialCombinator,
    create_default_registry,
)
from societyir.schema import (
    CORE_OPS,
    KERNEL_FAMILIES,
    CapitalKind,
    Certificate,
    DeterminismLevel,
    EffectKind,
    ExecutionPolicy,
    Fact,
    Intent,
    JournalEntry,
    JournalLeg,
    KernelProperties,
    LedgerKind,
    Mutation,
    Outcome,
    ResolutionPlan,
    SafeExprError,
    SafeExprEvaluator,
    ScheduledEvent,
    StalenessClass,
    UnitSpec,
    check_unit_compatibility,
    load_schema,
)
from societyir.semantics import (
    PHASES,
    SYSTEM_ACCOUNTS,
    CounterfactualResult,
    EventQueue,
    FixedPointLedger,
    InvariantViolationError,
    MerkleTrajectoryLedger,
    MicrostepOverflowError,
    NonMonotonicTimeError,
    ReferenceEngine,
    ScheduleIndependenceReport,
    SemanticSnapshot,
    SimulationResult,
    SuperdenseTime,
    canonical_json_bytes,
    classify_institution_staleness,
    lower_to_ssinfra_plan,
    sha256_canonical,
)

__version__ = "1.0.0b1"

# Eagerly bind compiler entrypoints if available; otherwise resolve lazily via __getattr__
try:
    from societyir.compiler.validator import CompiledWorld, compile_world
except ImportError:
    pass


def __getattr__(name: str) -> Any:
    if name in ("compile_world", "CompiledWorld"):
        from societyir.compiler import validator as _validator

        val = getattr(_validator, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    # Compiler
    "compile_world",
    "CompiledWorld",
    # Schema & Core Types
    "CORE_OPS",
    "KERNEL_FAMILIES",
    "EffectKind",
    "LedgerKind",
    "DeterminismLevel",
    "CapitalKind",
    "StalenessClass",
    "ExecutionPolicy",
    "UnitSpec",
    "Intent",
    "JournalLeg",
    "JournalEntry",
    "Mutation",
    "Outcome",
    "ScheduledEvent",
    "Fact",
    "Certificate",
    "ResolutionPlan",
    "KernelProperties",
    "SafeExprError",
    "SafeExprEvaluator",
    "check_unit_compatibility",
    "load_schema",
    # Kernels & Combinators
    "DEFAULT_KERNEL_REGISTRY",
    "create_default_registry",
    "KernelRegistry",
    "FrozenView",
    "ResourceEnvelope",
    "ResolutionKernel",
    "SequentialCombinator",
    "ParallelCombinator",
    "GroupByCombinator",
    "BoundedFixpointCombinator",
    # Experiment Subsystem
    "AddressedRNG",
    "CounterStream",
    "OracleTape",
    "OracleDecisionRecord",
    "OracleReplayMismatchError",
    "PolicyProtocol",
    "RulePolicy",
    "ProspectTheoryPolicy",
    "ReplayTapePolicy",
    "LLMOracleAdapter",
    "GraphLayer",
    "ExposureFunnel",
    "FunnelMessage",
    "generate_multiplex_layer",
    "generate_population",
    "hamilton_quotas",
    # Semantics & Runtime
    "PHASES",
    "SuperdenseTime",
    "NonMonotonicTimeError",
    "MicrostepOverflowError",
    "EventQueue",
    "SYSTEM_ACCOUNTS",
    "FixedPointLedger",
    "canonical_json_bytes",
    "sha256_canonical",
    "SemanticSnapshot",
    "MerkleTrajectoryLedger",
    "InvariantViolationError",
    "SimulationResult",
    "CounterfactualResult",
    "ScheduleIndependenceReport",
    "ReferenceEngine",
    "classify_institution_staleness",
    "lower_to_ssinfra_plan",
]
