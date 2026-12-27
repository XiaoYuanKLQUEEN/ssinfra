"""SocietyIR v1.0-beta Formal Operational Semantics, Reference Runtime & ssinfra Lowering."""

from __future__ import annotations

from societyir.semantics.engine import (
    CounterfactualResult,
    InvariantViolationError,
    ReferenceEngine,
    ScheduleIndependenceReport,
    SimulationResult,
)
from societyir.semantics.ledger import (
    SYSTEM_ACCOUNTS,
    AccountConfig,
    FixedPointLedger,
    LedgerBoundsError,
    LedgerConservationError,
    LedgerError,
)
from societyir.semantics.logical_time import (
    PHASE_INDEX,
    PHASES,
    EventQueue,
    MicrostepOverflowError,
    NonMonotonicTimeError,
    SuperdenseTime,
)
from societyir.semantics.snapshot import (
    FORBIDDEN_PHYSICAL_KEYS,
    MerkleTrajectoryLedger,
    SemanticSnapshot,
    canonical_json_bytes,
    sha256_canonical,
)
from societyir.semantics.ssinfra_lowering import (
    classify_institution_staleness,
    lower_to_ssinfra_plan,
)

__all__ = [
    # Logical time & event queue
    "PHASES",
    "PHASE_INDEX",
    "SuperdenseTime",
    "NonMonotonicTimeError",
    "MicrostepOverflowError",
    "EventQueue",
    # Fixed-point balanced ledger
    "SYSTEM_ACCOUNTS",
    "LedgerError",
    "LedgerConservationError",
    "LedgerBoundsError",
    "AccountConfig",
    "FixedPointLedger",
    # Canonical serialization, snapshots & Merkle trajectory
    "FORBIDDEN_PHYSICAL_KEYS",
    "canonical_json_bytes",
    "sha256_canonical",
    "SemanticSnapshot",
    "MerkleTrajectoryLedger",
    # 7-phase reference runtime engine
    "InvariantViolationError",
    "SimulationResult",
    "CounterfactualResult",
    "ScheduleIndependenceReport",
    "ReferenceEngine",
    # ssinfra distributed lowering bridge
    "classify_institution_staleness",
    "lower_to_ssinfra_plan",
]
