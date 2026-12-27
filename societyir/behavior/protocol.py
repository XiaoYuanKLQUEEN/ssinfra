"""Core typed data contracts for the SocietyIR v1.1 Behavioral Strategy Algebra.

Guarantees:
- Pure functional evaluation contracts: policies never mutate internal state.
- Deeply immutable state and proposal records via `MappingProxyType` and `tuple`.
- Canonical JSON serialization and SHA-256 digests aligned with SocietyIR snapshots.
- Semantically stable CRN random addressing (never keyed by array index, shard ID,
  or full strategy digest) with strict open-interval `(0.0, 1.0)` uniform draws.
- Strictly domain-agnostic: zero domain/intent/role/world hardcoding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from societyir.experiment.random_streams import AddressedRNG
from societyir.schema.expr_dsl import SafeExprEvaluator


class BehaviorError(ValueError):
    """Base exception for behavioral strategy algebra configuration and evaluation errors."""


class BehaviorConfigError(BehaviorError):
    """Raised on invalid operator configuration, static type mismatch, or parameter violation."""


class BehaviorEvaluationError(BehaviorError):
    """Raised on runtime numerical, probability, or expression evaluation failure."""


class OperatorKind(str, Enum):
    """Strict algebraic stage typing for behavioral operators."""

    BELIEF = "belief"
    VALUATION = "valuation"
    REASONING = "reasoning"
    CHOICE = "choice"
    LEARNING = "learning"


_EMPTY_MAPPING: MappingProxyType[str, Any] = MappingProxyType({})
_INV_2_52: float = 1.0 / (1 << 52)


def _jcs_key_sort(key: str) -> bytes:
    """RFC 8785 Section 3.2.3 UTF-16BE key sort."""
    return key.encode("utf-16-be")


def freeze_value(obj: Any) -> Any:
    """Recursively freeze dicts/lists/sets into immutable `MappingProxyType` / `tuple`."""
    if obj is None or isinstance(obj, (bool, int, str, bytes)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise BehaviorEvaluationError(f"Non-finite float {obj!r} is forbidden")
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, MappingProxyType):
        return MappingProxyType({str(k): freeze_value(v) for k, v in obj.items()})
    if isinstance(obj, Mapping):
        return MappingProxyType({str(k): freeze_value(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)):
        return tuple(freeze_value(v) for v in obj)
    if isinstance(obj, (set, frozenset)):
        frozen_items = [freeze_value(v) for v in obj]
        return tuple(sorted(frozen_items, key=lambda x: canonical_json_str(x)))
    if isinstance(obj, Enum):
        return obj.value
    return obj


def unfreeze_value(obj: Any) -> Any:
    """Recursively convert frozen structures into plain canonical JSON-native Python types."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise BehaviorEvaluationError(f"Non-finite float {obj!r} is forbidden")
        return 0 if obj == 0.0 else obj
    if isinstance(obj, Enum):
        return unfreeze_value(obj.value)
    if isinstance(obj, Mapping):
        items = [(str(k), unfreeze_value(v)) for k, v in obj.items()]
        items.sort(key=lambda kv: _jcs_key_sort(kv[0]))
        return {k: v for k, v in items}
    if isinstance(obj, (list, tuple)):
        return [unfreeze_value(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        items = [unfreeze_value(v) for v in obj]
        return sorted(items, key=lambda x: json.dumps(x, separators=(",", ":"), ensure_ascii=False))
    return obj


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize `obj` to canonical UTF-8 JSON bytes with RFC 8785 key ordering."""
    clean = unfreeze_value(obj)
    return json.dumps(
        clean,
        sort_keys=False,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_json_str(obj: Any) -> str:
    """Serialize `obj` to a canonical JSON string."""
    return canonical_json_bytes(obj).decode("utf-8")


def canonical_digest(obj: Any) -> str:
    """Compute SHA-256 hex digest over canonical JSON encoding of `obj`."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def ensure_finite_float(val: Any, name: str = "value") -> float:
    """Convert `val` to a finite float, rejecting bools, NaN, and Inf."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise BehaviorEvaluationError(f"Expected numeric {name}, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f):
        raise BehaviorEvaluationError(f"Non-finite numeric {name}: {val!r}")
    return f


def open_unit_uniform_from_u64(u64: int) -> float:
    """Map an unsigned 64-bit integer strictly into the open interval `(0.0, 1.0)`.

    Uses 52-bit midpoints `(k + 0.5) / 2^52` so the minimum is `2^-53 > 0.0`
    and the maximum is `1.0 - 2^-53 < 1.0`, both exactly representable in IEEE 754 float64.
    Guarantees `-math.log(-math.log(u))` is strictly finite for all 64-bit inputs.
    """
    k = (u64 & 0xFFFFFFFFFFFFFFFF) >> 12
    return (k + 0.5) * _INV_2_52


def gumbel_noise_from_u64(u64: int) -> float:
    """Transform a 64-bit unsigned draw into a standard Gumbel(0, 1) variate `-ln(-ln(U))`."""
    u = open_unit_uniform_from_u64(u64)
    return -math.log(-math.log(u))


# ---------------------------------------------------------------------------
# Engine-Owned Immutable Memory Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BehaviorState:
    """Immutable private behavioral memory record owned by the runtime engine.

    Keyed canonically by `(agent_id, decision_id, node_id)`.
    """

    agent_id: str
    decision_id: str
    node_id: str
    state_version: int = 0
    updated_tick: int = -1
    slots: MappingProxyType[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING)

    def __post_init__(self) -> None:
        if not isinstance(self.agent_id, str) or not self.agent_id:
            raise BehaviorConfigError("BehaviorState.agent_id must be a non-empty string")
        if not isinstance(self.decision_id, str) or not self.decision_id:
            raise BehaviorConfigError("BehaviorState.decision_id must be a non-empty string")
        if not isinstance(self.node_id, str) or not self.node_id:
            raise BehaviorConfigError("BehaviorState.node_id must be a non-empty string")
        if isinstance(self.state_version, bool) or not isinstance(self.state_version, int) or self.state_version < 0:
            raise BehaviorConfigError("BehaviorState.state_version must be a non-negative integer")
        if isinstance(self.updated_tick, bool) or not isinstance(self.updated_tick, int):
            raise BehaviorConfigError("BehaviorState.updated_tick must be an integer")
        frozen_slots = freeze_value(dict(self.slots) if isinstance(self.slots, Mapping) else {})
        object.__setattr__(self, "slots", frozen_slots)

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.agent_id, self.decision_id, self.node_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "decision_id": self.decision_id,
            "node_id": self.node_id,
            "state_version": self.state_version,
            "updated_tick": self.updated_tick,
            "slots": unfreeze_value(self.slots),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BehaviorState:
        return cls(
            agent_id=str(data["agent_id"]),
            decision_id=str(data["decision_id"]),
            node_id=str(data["node_id"]),
            state_version=int(data.get("state_version", 0)),
            updated_tick=int(data.get("updated_tick", -1)),
            slots=freeze_value(data.get("slots", {})),
        )

    def digest(self) -> str:
        return canonical_digest(self.to_dict())


@dataclass(frozen=True)
class BehaviorStateDelta:
    """Proposed atomic slot update for a single `(agent_id, decision_id, node_id)` state entry."""

    agent_id: str
    decision_id: str
    node_id: str
    slot_updates: MappingProxyType[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING)
    expected_version: int | None = None
    updated_tick: int = 0

    def __post_init__(self) -> None:
        if not self.agent_id or not self.decision_id or not self.node_id:
            raise BehaviorConfigError("BehaviorStateDelta requires non-empty agent_id, decision_id, and node_id")
        if self.expected_version is not None and (
            isinstance(self.expected_version, bool) or not isinstance(self.expected_version, int) or self.expected_version < 0
        ):
            raise BehaviorConfigError("BehaviorStateDelta.expected_version must be None or a non-negative integer")
        frozen_updates = freeze_value(dict(self.slot_updates) if isinstance(self.slot_updates, Mapping) else {})
        object.__setattr__(self, "slot_updates", frozen_updates)

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.agent_id, self.decision_id, self.node_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "decision_id": self.decision_id,
            "node_id": self.node_id,
            "slot_updates": unfreeze_value(self.slot_updates),
            "expected_version": self.expected_version,
            "updated_tick": self.updated_tick,
        }


# ---------------------------------------------------------------------------
# Candidate Action & Outcome Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OutcomeBranch:
    """A single probabilistic outcome branch `(prob, payoff)` for risk/EU/CPT valuation."""

    prob: float
    payoff: float
    label: str = ""

    def __post_init__(self) -> None:
        p = ensure_finite_float(self.prob, "outcome.prob")
        x = ensure_finite_float(self.payoff, "outcome.payoff")
        object.__setattr__(self, "prob", p)
        object.__setattr__(self, "payoff", x)
        object.__setattr__(self, "label", str(self.label))

    def to_dict(self) -> dict[str, Any]:
        return {"prob": self.prob, "payoff": self.payoff, "label": self.label}


@dataclass(frozen=True)
class CandidateAction:
    """Strictly typed candidate separating `action_id`, `intent_type`, `payload`, and features."""

    action_id: str
    intent_type: str
    payload: MappingProxyType[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING)
    features: MappingProxyType[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING)
    outcomes: tuple[OutcomeBranch, ...] = ()
    outcome_stream: tuple[float, ...] = ()
    is_outside_option: bool = False
    meta: MappingProxyType[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING)

    def __post_init__(self) -> None:
        if not isinstance(self.action_id, str) or not self.action_id:
            raise BehaviorConfigError("CandidateAction.action_id must be a non-empty string")
        if not isinstance(self.intent_type, str) or not self.intent_type:
            raise BehaviorConfigError("CandidateAction.intent_type must be a non-empty string")
        object.__setattr__(
            self,
            "payload",
            freeze_value(dict(self.payload) if isinstance(self.payload, Mapping) else {}),
        )
        object.__setattr__(
            self,
            "features",
            freeze_value(dict(self.features) if isinstance(self.features, Mapping) else {}),
        )
        norm_outcomes: list[OutcomeBranch] = []
        for item in self.outcomes:
            if isinstance(item, OutcomeBranch):
                norm_outcomes.append(item)
            elif isinstance(item, Mapping):
                norm_outcomes.append(
                    OutcomeBranch(
                        prob=item["prob"],
                        payoff=item["payoff"],
                        label=str(item.get("label", "")),
                    )
                )
            else:
                raise BehaviorConfigError(f"Invalid outcome branch: {item!r}")
        object.__setattr__(self, "outcomes", tuple(norm_outcomes))
        object.__setattr__(
            self,
            "outcome_stream",
            tuple(ensure_finite_float(v, "outcome_stream element") for v in self.outcome_stream),
        )
        object.__setattr__(self, "is_outside_option", bool(self.is_outside_option))
        object.__setattr__(
            self,
            "meta",
            freeze_value(dict(self.meta) if isinstance(self.meta, Mapping) else {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "intent_type": self.intent_type,
            "payload": unfreeze_value(self.payload),
            "features": unfreeze_value(self.features),
            "outcomes": [b.to_dict() for b in self.outcomes],
            "outcome_stream": list(self.outcome_stream),
            "is_outside_option": self.is_outside_option,
            "meta": unfreeze_value(self.meta),
        }


# ---------------------------------------------------------------------------
# Authorized Feedback & Decision Proposal Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeedbackBundle:
    """Authorized Phase-5 institutional feedback delivered to learning operators."""

    decision_key: tuple[Any, ...] | str
    intent_id: str
    institution_id: str
    admitted: bool
    outcomes: tuple[MappingProxyType[str, Any], ...] = ()
    settlement_deltas: MappingProxyType[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING)
    realized_reward: float | None = None
    feedback_time: tuple[int, int, int] = (0, 5, 0)
    selected_action_id: str = ""
    counterfactual_rewards: MappingProxyType[str, float] | None = None
    signals: MappingProxyType[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING)
    peer_messages: tuple[MappingProxyType[str, Any], ...] = ()
    successful: bool | None = None
    public: MappingProxyType[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING)
    outcome_status: str = ""
    outcome_details: MappingProxyType[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING)
    self_attrs: MappingProxyType[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING)

    def __post_init__(self) -> None:
        if isinstance(self.decision_key, list):
            object.__setattr__(self, "decision_key", tuple(self.decision_key))
        object.__setattr__(self, "admitted", bool(self.admitted))
        object.__setattr__(
            self,
            "outcomes",
            tuple(freeze_value(dict(o) if isinstance(o, Mapping) else {"value": o}) for o in self.outcomes),
        )
        object.__setattr__(
            self,
            "settlement_deltas",
            freeze_value(dict(self.settlement_deltas) if isinstance(self.settlement_deltas, Mapping) else {}),
        )
        if self.realized_reward is not None:
            object.__setattr__(self, "realized_reward", ensure_finite_float(self.realized_reward, "realized_reward"))
        t = tuple(int(x) for x in self.feedback_time)
        if len(t) != 3:
            raise BehaviorConfigError("feedback_time must be a 3-tuple (tick, phase, microstep)")
        object.__setattr__(self, "feedback_time", t)
        if self.counterfactual_rewards is not None:
            cf = {
                str(k): ensure_finite_float(v, f"counterfactual_rewards[{k}]")
                for k, v in self.counterfactual_rewards.items()
            }
            object.__setattr__(self, "counterfactual_rewards", MappingProxyType(cf))
        object.__setattr__(
            self,
            "signals",
            freeze_value(dict(self.signals) if isinstance(self.signals, Mapping) else {}),
        )
        object.__setattr__(
            self,
            "peer_messages",
            tuple(freeze_value(dict(m) if isinstance(m, Mapping) else {"value": m}) for m in self.peer_messages),
        )
        object.__setattr__(
            self,
            "public",
            freeze_value(dict(self.public) if isinstance(self.public, Mapping) else {}),
        )
        object.__setattr__(self, "outcome_status", str(self.outcome_status))
        object.__setattr__(
            self,
            "outcome_details",
            freeze_value(dict(self.outcome_details) if isinstance(self.outcome_details, Mapping) else {}),
        )
        object.__setattr__(
            self,
            "self_attrs",
            freeze_value(dict(self.self_attrs) if isinstance(self.self_attrs, Mapping) else {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_key": list(self.decision_key) if isinstance(self.decision_key, tuple) else self.decision_key,
            "intent_id": self.intent_id,
            "institution_id": self.institution_id,
            "admitted": self.admitted,
            "outcomes": [unfreeze_value(o) for o in self.outcomes],
            "settlement_deltas": unfreeze_value(self.settlement_deltas),
            "realized_reward": self.realized_reward,
            "feedback_time": list(self.feedback_time),
            "selected_action_id": self.selected_action_id,
            "counterfactual_rewards": (
                unfreeze_value(self.counterfactual_rewards)
                if self.counterfactual_rewards is not None
                else None
            ),
            "signals": unfreeze_value(self.signals),
            "peer_messages": [unfreeze_value(m) for m in self.peer_messages],
            "successful": self.successful,
            "public": unfreeze_value(self.public),
            "outcome_status": self.outcome_status,
            "outcome_details": unfreeze_value(self.outcome_details),
            "self_attrs": unfreeze_value(self.self_attrs),
        }


@dataclass(frozen=True)
class DecisionAttribution:
    """Complete auditable explanation of how a behavioral operator tree reached a decision."""

    selected_action_id: str
    intent_type: str
    cognitive_mode: str = "system_1"
    routing_mode: str = "deterministic_algebra"
    probabilities: MappingProxyType[str, float] = field(default_factory=lambda: _EMPTY_MAPPING)
    utilities: MappingProxyType[str, float] = field(default_factory=lambda: _EMPTY_MAPPING)
    component_contributions: MappingProxyType[str, MappingProxyType[str, float]] = field(
        default_factory=lambda: _EMPTY_MAPPING
    )
    active_regime: str | None = None
    reason: str = ""
    diagnostics: MappingProxyType[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "probabilities",
            MappingProxyType(
                {str(k): ensure_finite_float(v, f"probabilities[{k}]") for k, v in self.probabilities.items()}
            ),
        )
        object.__setattr__(
            self,
            "utilities",
            MappingProxyType(
                {str(k): ensure_finite_float(v, f"utilities[{k}]") for k, v in self.utilities.items()}
            ),
        )
        frozen_contrib: dict[str, MappingProxyType[str, float]] = {}
        for comp_name, per_act in self.component_contributions.items():
            frozen_contrib[str(comp_name)] = MappingProxyType(
                {str(aid): ensure_finite_float(v, f"contribution[{comp_name}][{aid}]") for aid, v in per_act.items()}
            )
        object.__setattr__(self, "component_contributions", MappingProxyType(frozen_contrib))
        object.__setattr__(
            self,
            "diagnostics",
            freeze_value(dict(self.diagnostics) if isinstance(self.diagnostics, Mapping) else {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_action_id": self.selected_action_id,
            "intent_type": self.intent_type,
            "cognitive_mode": self.cognitive_mode,
            "routing_mode": self.routing_mode,
            "probabilities": unfreeze_value(self.probabilities),
            "utilities": unfreeze_value(self.utilities),
            "component_contributions": unfreeze_value(self.component_contributions),
            "active_regime": self.active_regime,
            "reason": self.reason,
            "diagnostics": unfreeze_value(self.diagnostics),
        }


@dataclass(frozen=True)
class DecisionProposal:
    """Pure output of behavioral evaluation during Phase 2 (Decide)."""

    selected_action_id: str
    intent_type: str
    payload: MappingProxyType[str, Any]
    action_distribution: MappingProxyType[str, float]
    attribution: DecisionAttribution
    proposed_memory_deltas: tuple[BehaviorStateDelta, ...] = ()
    cognitive_mode: str = "system_1"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "payload",
            freeze_value(dict(self.payload) if isinstance(self.payload, Mapping) else {}),
        )
        object.__setattr__(
            self,
            "action_distribution",
            MappingProxyType(
                {str(k): ensure_finite_float(v, f"action_distribution[{k}]") for k, v in self.action_distribution.items()}
            ),
        )
        object.__setattr__(self, "proposed_memory_deltas", tuple(self.proposed_memory_deltas))

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_action_id": self.selected_action_id,
            "intent_type": self.intent_type,
            "payload": unfreeze_value(self.payload),
            "action_distribution": unfreeze_value(self.action_distribution),
            "attribution": self.attribution.to_dict(),
            "proposed_memory_deltas": [d.to_dict() for d in self.proposed_memory_deltas],
            "cognitive_mode": self.cognitive_mode,
        }


# ---------------------------------------------------------------------------
# Pure Functional Evaluation Context
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalContext:
    """Read-only context threaded purely through the 6-stage behavioral operator tree."""

    agent_id: str
    decision_id: str
    logical_time: tuple[int, int, int]
    observation: Mapping[str, Any]
    memory: Any  # BehaviorMemoryStore (avoid circular import)
    rng: AddressedRNG
    expr_eval: SafeExprEvaluator = field(default_factory=SafeExprEvaluator)
    routing_mode: str = "deterministic_algebra"
    belief_overrides: MappingProxyType[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING)

    def with_belief_overrides(self, updates: Mapping[str, Any]) -> EvalContext:
        merged = dict(self.belief_overrides)
        merged.update(updates)
        return EvalContext(
            agent_id=self.agent_id,
            decision_id=self.decision_id,
            logical_time=self.logical_time,
            observation=self.observation,
            memory=self.memory,
            rng=self.rng,
            expr_eval=self.expr_eval,
            routing_mode=self.routing_mode,
            belief_overrides=freeze_value(merged),
        )

    @property
    def tick(self) -> int:
        return int(self.logical_time[0])

    @property
    def phase(self) -> int:
        return int(self.logical_time[1])

    @property
    def microstep(self) -> int:
        return int(self.logical_time[2])

    def rng_u64(
        self,
        node_id: str,
        draw_purpose: str,
        candidate_id: str = "",
        draw_index: int = 0,
    ) -> int:
        """Semantically stable CRN-addressed 64-bit random integer.

        Address:
        `(experiment_seed, coupling_group, "behavior", agent_id, decision_id,
          tick, phase, microstep, node_id, draw_purpose, candidate_id, draw_index)`
        """
        return self.rng.u64(
            "behavior",
            self.agent_id,
            self.decision_id,
            self.tick,
            self.phase,
            self.microstep,
            node_id,
            draw_purpose,
            candidate_id,
            draw_index,
        )

    def open_unit_uniform(
        self,
        node_id: str,
        draw_purpose: str,
        candidate_id: str = "",
        draw_index: int = 0,
    ) -> float:
        """Draw a uniform float strictly in `(0.0, 1.0)` at a CRN-stable address."""
        return open_unit_uniform_from_u64(self.rng_u64(node_id, draw_purpose, candidate_id, draw_index))

    def gumbel(
        self,
        node_id: str,
        candidate_id: str,
        draw_purpose: str = "gumbel",
        draw_index: int = 0,
    ) -> float:
        """Draw a per-candidate CRN-stable standard Gumbel(0, 1) variate."""
        return gumbel_noise_from_u64(self.rng_u64(node_id, draw_purpose, candidate_id, draw_index))

    def build_expr_env(
        self,
        *,
        candidate: Any = None,
        node_id: str = "root",
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build the restricted SafeExpr evaluation environment.

        Exposes strictly authorized views:
        `obs`, `self`, `public`, `ledgers`, `memory`, `candidate`, `tick`, `beliefs`,
        plus lowercase JSON boolean/null aliases (`true`, `false`, `null`).
        """
        obs = self.observation if isinstance(self.observation, Mapping) else {}
        self_view = obs.get("self", {})
        public_view = obs.get("public", {})
        ledgers_view = obs.get("ledgers", obs.get("balances", {}))

        # Collect this agent+decision's read-only memory view (root + node + all node_ids)
        mem_slots: dict[str, Any] = {}
        if self.memory is not None:
            for st in self.memory.states_for(self.agent_id, self.decision_id):
                mem_slots[st.node_id] = st.slots
                # Surface flat slots for ergonomic access; exact node_id takes priority below
                for k, v in st.slots.items():
                    if k not in mem_slots:
                        mem_slots[k] = v
            node_st = self.memory.get(self.agent_id, self.decision_id, node_id)
            if node_st is not None:
                for k, v in node_st.slots.items():
                    mem_slots[k] = v
        # Overlay pure in-tick belief updates
        for k, v in self.belief_overrides.items():
            mem_slots[k] = v

        env: dict[str, Any] = {
            "obs": obs,
            "self": self_view,
            "public": public_view,
            "ledgers": ledgers_view,
            "memory": mem_slots,
            "beliefs": self.belief_overrides,
            "candidate": candidate if candidate is not None else {},
            "tick": self.tick,
            "true": True,
            "false": False,
            "null": None,
        }
        if extra:
            for k, v in extra.items():
                if not k.startswith("_"):
                    env[k] = v
        return env


__all__ = [
    "BehaviorConfigError",
    "BehaviorError",
    "BehaviorEvaluationError",
    "BehaviorState",
    "BehaviorStateDelta",
    "CandidateAction",
    "DecisionAttribution",
    "DecisionProposal",
    "EvalContext",
    "FeedbackBundle",
    "OperatorKind",
    "OutcomeBranch",
    "canonical_digest",
    "canonical_json_bytes",
    "canonical_json_str",
    "ensure_finite_float",
    "freeze_value",
    "gumbel_noise_from_u64",
    "open_unit_uniform_from_u64",
    "unfreeze_value",
]
