"""Core types, enums, operation sets, and frozen records for SocietyIR v1.0-beta.

All ledger quantities use exact integer fixed-point minor units (never floats)
so double-entry conservation invariants hold to exact zero drift.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field as dc_field, fields, is_dataclass
from decimal import Decimal
from enum import Enum
import math
from typing import Any

# ---------------------------------------------------------------------------
# Core Operations & Canonical Kernel Registry IDs
# ---------------------------------------------------------------------------

CORE_OPS: tuple[str, ...] = (
    # 15 Core Language Ops
    "Read",
    "Observe",
    "Draw",
    "Decide",
    "Submit",
    "Resolve",
    "Insert",
    "Retire",
    "Patch",
    "Post",
    "Enact",
    "Schedule",
    "Cancel",
    "Assert",
    "Emit",
    # 1 Runtime Commit Op
    "Commit",
)

LANGUAGE_OPS: tuple[str, ...] = CORE_OPS[:15]
RUNTIME_OPS: tuple[str, ...] = (CORE_OPS[15],)

KERNEL_FAMILIES: dict[str, str] = {
    "K1": "std.formula_budgeted@1",
    "K2": "std.allocate.capacity@1",
    "K3": "std.auction.uniform_call@1",
    "K4": "std.lob.continuous@1",
    "K5": "std.match.bilateral@1",
    "K6": "std.rank.feed_exposure@1",
    "K7": "std.vote.collective@1",
    "K8": "std.flow.contagion@1",
    "K9": "std.auction.sealed_bid@1",
    "K10": "std.protocol.bargain@1",
    "K11": "std.network.rewire@1",
    "K12": "std.match.posted_offer@1",
    "K13": "std.finance.balance_sheet@1",
    "K14": "std.aggregate.cross_section@1",
}

CANONICAL_KERNEL_IDS: frozenset[str] = frozenset(KERNEL_FAMILIES.values())
KERNEL_ID_TO_FAMILY: dict[str, str] = {v: k for k, v in KERNEL_FAMILIES.items()}


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class EffectKind(str, Enum):
    """Static and runtime effect kinds aligned 1-to-1 with CORE_OPS."""

    READ = "READ"
    RESTRICTED_READ = "RESTRICTED_READ"
    RANDOM = "RANDOM"
    ORACLE = "ORACLE"
    APPEND_INTENT = "APPEND_INTENT"
    PLAN = "PLAN"
    CREATE = "CREATE"
    TOMBSTONE = "TOMBSTONE"
    WRITE = "WRITE"
    LEDGER = "LEDGER"
    RULE_CHANGE = "RULE_CHANGE"
    ENQUEUE = "ENQUEUE"
    CANCEL = "CANCEL"
    VERIFY = "VERIFY"
    APPEND_FACT = "APPEND_FACT"
    ATOMIC_COMMIT = "ATOMIC_COMMIT"


OP_EFFECT_MAP: dict[str, EffectKind] = {
    "Read": EffectKind.READ,
    "Observe": EffectKind.RESTRICTED_READ,
    "Draw": EffectKind.RANDOM,
    "Decide": EffectKind.ORACLE,
    "Submit": EffectKind.APPEND_INTENT,
    "Resolve": EffectKind.PLAN,
    "Insert": EffectKind.CREATE,
    "Retire": EffectKind.TOMBSTONE,
    "Patch": EffectKind.WRITE,
    "Post": EffectKind.LEDGER,
    "Enact": EffectKind.RULE_CHANGE,
    "Schedule": EffectKind.ENQUEUE,
    "Cancel": EffectKind.CANCEL,
    "Assert": EffectKind.VERIFY,
    "Emit": EffectKind.APPEND_FACT,
    "Commit": EffectKind.ATOMIC_COMMIT,
}


class LedgerKind(str, Enum):
    """Conservation and accounting semantics for resources/ledgers."""

    CONSERVED = "CONSERVED"
    CAPACITATED = "CAPACITATED"
    MONOTONIC_COUNTER = "MONOTONIC_COUNTER"
    EPHEMERAL = "EPHEMERAL"


class DeterminismLevel(str, Enum):
    """Reproducibility contract levels (R1 exact, R2 seeded, R3 distributional)."""

    R1_EXACT_REPLAY = "R1_EXACT_REPLAY"
    R2_SEEDED_REEXEC = "R2_SEEDED_REEXEC"
    R3_DISTRIBUTIONAL = "R3_DISTRIBUTIONAL"


class CapitalKind(str, Enum):
    """Bourdieu-grounded classification of agent capitals and attributes."""

    CONSERVED_RESOURCE = "CONSERVED_RESOURCE"
    NONCONSERVED_ATTRIBUTE = "NONCONSERVED_ATTRIBUTE"
    RELATIONAL_MEASURE = "RELATIONAL_MEASURE"
    SYMBOLIC_STATUS = "SYMBOLIC_STATUS"


class StalenessClass(str, Enum):
    """Mechanism-aware staleness classification for distributed lowering."""

    STRICT_LOGICAL_BATCH = "STRICT_LOGICAL_BATCH"
    EXPLICIT_ORDER = "EXPLICIT_ORDER"
    STRICT_CONSISTENT_OR_QUOTA = "STRICT_CONSISTENT_OR_QUOTA"
    DYNAMIC_TIGHTEN = "DYNAMIC_TIGHTEN"
    BOUNDED_STALENESS_OK = "BOUNDED_STALENESS_OK"


# ---------------------------------------------------------------------------
# Internal validation helpers
# ---------------------------------------------------------------------------


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_logical_time(value: Any, field_name: str) -> tuple[int, int, int]:
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise ValueError(f"{field_name} must be a 3-tuple of ints (tick, phase, microstep)")
    t0, t1, t2 = value
    if not (_is_strict_int(t0) and _is_strict_int(t1) and _is_strict_int(t2)):
        raise ValueError(f"{field_name} elements must be strict ints, got {value!r}")
    if t0 < 0 or t1 < 0 or t2 < 0:
        raise ValueError(f"{field_name} elements must be non-negative, got {value!r}")
    return (t0, t1, t2)


# ---------------------------------------------------------------------------
# Frozen IR Core Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnitSpec:
    """Typed dimensional unit specification (e.g., Money/fixed/CNY/scale=2)."""

    name: str
    kind: str
    unit: str
    scale: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("UnitSpec.name must be a non-empty string")
        if not isinstance(self.kind, str) or not self.kind:
            raise ValueError("UnitSpec.kind must be a non-empty string")
        if not isinstance(self.unit, str) or not self.unit:
            raise ValueError("UnitSpec.unit must be a non-empty string")
        if not _is_strict_int(self.scale) or self.scale < 0:
            raise ValueError(f"UnitSpec.scale must be a non-negative int, got {self.scale!r}")


@dataclass(frozen=True)
class Intent:
    """Typed action intent submitted by an agent at a logical time."""

    intent_id: str
    agent_id: str
    intent_type: str
    payload: dict[str, Any]
    logical_time: tuple[int, int, int]
    institution_version: int = 1
    snapshot_tick: int = 0
    logical_seq: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.intent_id, str) or not self.intent_id:
            raise ValueError("Intent.intent_id must be a non-empty string")
        if not isinstance(self.agent_id, str) or not self.agent_id:
            raise ValueError("Intent.agent_id must be a non-empty string")
        if not isinstance(self.intent_type, str) or not self.intent_type:
            raise ValueError("Intent.intent_type must be a non-empty string")
        if not isinstance(self.payload, dict):
            raise TypeError("Intent.payload must be a dict")
        object.__setattr__(
            self, "logical_time", _validate_logical_time(self.logical_time, "Intent.logical_time")
        )
        if not _is_strict_int(self.institution_version) or self.institution_version < 1:
            raise ValueError("Intent.institution_version must be an int >= 1")
        if not _is_strict_int(self.snapshot_tick) or self.snapshot_tick < 0:
            raise ValueError("Intent.snapshot_tick must be an int >= 0")
        if not _is_strict_int(self.logical_seq) or self.logical_seq < 0:
            raise ValueError("Intent.logical_seq must be an int >= 0")


@dataclass(frozen=True)
class JournalLeg:
    """Single double-entry ledger leg in exact integer minor units."""

    account: str
    delta: int

    def __post_init__(self) -> None:
        if not isinstance(self.account, str) or not self.account:
            raise ValueError("JournalLeg.account must be a non-empty string")
        if not _is_strict_int(self.delta):
            raise TypeError(
                f"JournalLeg.delta must be an exact integer (not bool/float), got {self.delta!r}"
            )


@dataclass(frozen=True)
class JournalEntry:
    """Balanced double-entry ledger posting enforcing sum(leg.delta) == 0."""

    entry_id: str
    asset: str
    legs: tuple[JournalLeg, ...]
    memo: str = ""
    institution_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.entry_id, str) or not self.entry_id:
            raise ValueError("JournalEntry.entry_id must be a non-empty string")
        if not isinstance(self.asset, str) or not self.asset:
            raise ValueError("JournalEntry.asset must be a non-empty string")
        if not isinstance(self.legs, tuple):
            if isinstance(self.legs, Sequence) and not isinstance(self.legs, (str, bytes)):
                object.__setattr__(self, "legs", tuple(self.legs))
            else:
                raise TypeError("JournalEntry.legs must be a tuple of JournalLeg")
        for leg in self.legs:
            if not isinstance(leg, JournalLeg):
                raise TypeError(f"JournalEntry.legs elements must be JournalLeg, got {type(leg).__name__}")
        imbalance = sum(leg.delta for leg in self.legs)
        if imbalance != 0:
            raise ValueError(
                f"Unbalanced JournalEntry '{self.entry_id}' for asset '{self.asset}': "
                f"sum(leg.delta) == {imbalance} != 0"
            )


@dataclass(frozen=True)
class Mutation:
    """Planned state mutation emitted by a resolution kernel."""

    op: str
    target_kind: str
    target_id: str
    field: str = ""
    value: object = None
    metadata: dict[str, Any] = dc_field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or not self.op:
            raise ValueError("Mutation.op must be a non-empty string")
        if not isinstance(self.target_kind, str) or not self.target_kind:
            raise ValueError("Mutation.target_kind must be a non-empty string")
        if not isinstance(self.target_id, str) or not self.target_id:
            raise ValueError("Mutation.target_id must be a non-empty string")
        if not isinstance(self.metadata, dict):
            raise TypeError("Mutation.metadata must be a dict")


@dataclass(frozen=True)
class Outcome:
    """Per-intent resolution outcome recorded for agent feedback and auditing."""

    intent_id: str
    agent_id: str
    status: str
    filled_qty: int = 0
    details: dict[str, Any] = dc_field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.intent_id, str) or not self.intent_id:
            raise ValueError("Outcome.intent_id must be a non-empty string")
        if not isinstance(self.agent_id, str) or not self.agent_id:
            raise ValueError("Outcome.agent_id must be a non-empty string")
        if not isinstance(self.status, str) or not self.status:
            raise ValueError("Outcome.status must be a non-empty string")
        if not _is_strict_int(self.filled_qty):
            raise TypeError("Outcome.filled_qty must be a strict int")
        if not isinstance(self.details, dict):
            raise TypeError("Outcome.details must be a dict")


@dataclass(frozen=True)
class ScheduledEvent:
    """Future logical-time event enqueued by an institution or event generator."""

    event_id: str
    target_time: tuple[int, int, int]
    topic: str
    payload: dict[str, Any]
    source_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.event_id, str) or not self.event_id:
            raise ValueError("ScheduledEvent.event_id must be a non-empty string")
        object.__setattr__(
            self,
            "target_time",
            _validate_logical_time(self.target_time, "ScheduledEvent.target_time"),
        )
        if not isinstance(self.topic, str) or not self.topic:
            raise ValueError("ScheduledEvent.topic must be a non-empty string")
        if not isinstance(self.payload, dict):
            raise TypeError("ScheduledEvent.payload must be a dict")


@dataclass(frozen=True)
class Fact:
    """Immutable audit fact emitted during resolution or settlement."""

    fact_id: str
    schema: str
    payload: dict[str, Any]
    logical_time: tuple[int, int, int]

    def __post_init__(self) -> None:
        if not isinstance(self.fact_id, str) or not self.fact_id:
            raise ValueError("Fact.fact_id must be a non-empty string")
        if not isinstance(self.schema, str) or not self.schema:
            raise ValueError("Fact.schema must be a non-empty string")
        if not isinstance(self.payload, dict):
            raise TypeError("Fact.payload must be a dict")
        object.__setattr__(
            self, "logical_time", _validate_logical_time(self.logical_time, "Fact.logical_time")
        )


@dataclass(frozen=True)
class Certificate:
    """Verification certificate returned by a resolution kernel."""

    kernel_id: str
    valid: bool
    summary: dict[str, Any]
    checks: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.kernel_id, str) or not self.kernel_id:
            raise ValueError("Certificate.kernel_id must be a non-empty string")
        if not isinstance(self.valid, bool):
            raise TypeError("Certificate.valid must be a bool")
        if not isinstance(self.summary, dict):
            raise TypeError("Certificate.summary must be a dict")
        if not isinstance(self.checks, tuple):
            object.__setattr__(self, "checks", tuple(self.checks))


@dataclass(frozen=True)
class ResolutionPlan:
    """Pure, inspectable output of a ResolutionKernel before atomic settlement."""

    outcomes: tuple[Outcome, ...]
    mutations: tuple[Mutation, ...]
    postings: tuple[JournalEntry, ...]
    events: tuple[ScheduledEvent, ...]
    facts: tuple[Fact, ...]
    certificate: Certificate

    def __post_init__(self) -> None:
        for attr in ("outcomes", "mutations", "postings", "events", "facts"):
            val = getattr(self, attr)
            if not isinstance(val, tuple):
                object.__setattr__(self, attr, tuple(val))
        if not isinstance(self.certificate, Certificate):
            raise TypeError("ResolutionPlan.certificate must be a Certificate")


@dataclass(frozen=True)
class KernelProperties:
    """Static algebraic and concurrency metadata for a resolution kernel."""

    kernel_id: str
    input_semantics: str
    deterministic: bool
    permutation_invariant: bool
    partitionable_by: tuple[str, ...]
    resource_scope: tuple[str, ...]
    staleness_class: StalenessClass
    complexity: str
    tie_break: str

    def __post_init__(self) -> None:
        if not isinstance(self.kernel_id, str) or not self.kernel_id:
            raise ValueError("KernelProperties.kernel_id must be a non-empty string")
        if not isinstance(self.partitionable_by, tuple):
            object.__setattr__(self, "partitionable_by", tuple(self.partitionable_by))
        if not isinstance(self.resource_scope, tuple):
            object.__setattr__(self, "resource_scope", tuple(self.resource_scope))
        if isinstance(self.staleness_class, str) and not isinstance(
            self.staleness_class, StalenessClass
        ):
            object.__setattr__(self, "staleness_class", StalenessClass(self.staleness_class))
        elif not isinstance(self.staleness_class, StalenessClass):
            raise TypeError("KernelProperties.staleness_class must be a StalenessClass")


@dataclass(frozen=True)
class ExecutionPolicy:
    """Runtime execution, sharding, and reproducibility configuration."""

    execution_version: str = "1.0"
    backend: str = "reference"
    partitioner: str = "community"
    num_shards: int = 1
    hub_mirroring: bool = True
    logical_observation_lag: int = 0
    oracle_mode: str = "seeded"
    replay_profile: str = "R2_SEEDED_REEXEC"
    coupling_group: str = "default"

    def __post_init__(self) -> None:
        if not _is_strict_int(self.num_shards) or self.num_shards < 1:
            raise ValueError(f"ExecutionPolicy.num_shards must be >= 1, got {self.num_shards!r}")
        if not _is_strict_int(self.logical_observation_lag) or self.logical_observation_lag < 0:
            raise ValueError(
                "ExecutionPolicy.logical_observation_lag must be >= 0, "
                f"got {self.logical_observation_lag!r}"
            )
        if isinstance(self.replay_profile, DeterminismLevel):
            object.__setattr__(self, "replay_profile", self.replay_profile.value)


# ---------------------------------------------------------------------------
# Fallback SuperdenseTime & Lazy Canonical Re-Export
# ---------------------------------------------------------------------------


@dataclass(frozen=True, order=True)
class _FallbackSuperdenseTime:
    """Fallback superdense logical timestamp (tick, phase, microstep)."""

    tick: int
    phase: int = 0
    microstep: int = 0

    def __post_init__(self) -> None:
        _validate_logical_time((self.tick, self.phase, self.microstep), "SuperdenseTime")

    def as_tuple(self) -> tuple[int, int, int]:
        return (self.tick, self.phase, self.microstep)


def __getattr__(name: str) -> Any:
    """Lazily re-export canonical SuperdenseTime from semantics.logical_time."""
    if name == "SuperdenseTime":
        try:
            from societyir.semantics.logical_time import SuperdenseTime as _CanonicalST

            return _CanonicalST
        except ImportError:
            return _FallbackSuperdenseTime
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------------------
# JSON-Safe Deterministic Serialization Helper
# ---------------------------------------------------------------------------


def to_serializable(obj: Any) -> Any:
    """Convert dataclasses, enums, frozensets, and nested structures into JSON-safe types.

    Guarantees deterministic ordering for sets/frozensets and rejects non-finite floats
    (NaN / Infinity) for RFC 8785 JCS compatibility.
    """
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float is not JSON-serializable: {obj!r}")
        return obj
    if isinstance(obj, Decimal):
        if not obj.is_finite():
            raise ValueError(f"Non-finite Decimal is not JSON-serializable: {obj!r}")
        return str(obj)
    if isinstance(obj, Enum):
        return to_serializable(obj.value)
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_serializable(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Mapping):
        return {str(k): to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(item) for item in obj]
    if isinstance(obj, (set, frozenset)):
        converted = [to_serializable(item) for item in obj]
        return sorted(converted, key=lambda item: (type(item).__name__, repr(item)))
    if isinstance(obj, (bytes, bytearray)):
        return obj.hex()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON-serializable")


__all__ = [
    "CANONICAL_KERNEL_IDS",
    "CORE_OPS",
    "CapitalKind",
    "Certificate",
    "DeterminismLevel",
    "EffectKind",
    "ExecutionPolicy",
    "Fact",
    "Intent",
    "JournalEntry",
    "JournalLeg",
    "KERNEL_FAMILIES",
    "KERNEL_ID_TO_FAMILY",
    "KernelProperties",
    "LANGUAGE_OPS",
    "LedgerKind",
    "Mutation",
    "OP_EFFECT_MAP",
    "Outcome",
    "RUNTIME_OPS",
    "ResolutionPlan",
    "ScheduledEvent",
    "StalenessClass",
    "UnitSpec",
    "to_serializable",
]
