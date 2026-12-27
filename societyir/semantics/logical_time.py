"""Superdense Logical Time and Deterministic Event Queue for SocietyIR v1.0-beta.

Implements the superdense time domain (Lee & Zheng 2005; Zeigler et al. DEVS):
    lambda = (tick, phase, microstep) in N x {0..6} x N

Strictly separates logical simulation time from physical wall-clock execution,
shard scheduling order, or network arrival order (Theorem 1: Schedule Independence).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import heapq
from typing import TYPE_CHECKING, Any, Iterable, Sequence

if TYPE_CHECKING:
    from societyir.schema.types import ScheduledEvent


PHASES: tuple[str, ...] = (
    "activate",  # Phase 0: Enact versioned rules & exogenous events
    "observe",   # Phase 1: Freeze logical snapshot & deliver observations
    "decide",    # Phase 2: Invoke behavioral / oracle policies -> typed Intents
    "admit",     # Phase 3: Bind snapshot/version & run eligibility gates
    "resolve",   # Phase 4: Execute pure Resolution Kernels & combinators
    "settle",    # Phase 5: Atomic ledger postings, mutations & invariant assertions
    "publish",   # Phase 6: Emit facts, bounded endogenous triggers & Merkle digest
)

PHASE_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(PHASES)}


class NonMonotonicTimeError(ValueError):
    """Raised when an event attempts to target a logical time <= current_time."""


class MicrostepOverflowError(RuntimeError):
    """Raised when endogenous event cascades exceed max_microsteps or max_events_per_tick.

    Carries the exact causal chain so non-terminating feedback loops (e.g. margin call
    cascades) fail fast with full diagnostics rather than silently dropping events.
    """

    def __init__(
        self,
        message: str,
        *,
        tick: int,
        phase: int,
        limit_kind: str,
        limit: int,
        causal_chain: Sequence[dict[str, Any]] = (),
    ) -> None:
        self.tick = tick
        self.phase = phase
        self.limit_kind = limit_kind
        self.limit = limit
        self.causal_chain: tuple[dict[str, Any], ...] = tuple(causal_chain)
        chain_preview = " -> ".join(
            f"{step.get('event_id', '?')}@{step.get('target_time', '?')}"
            f"({step.get('topic', '?')})"
            for step in self.causal_chain[-10:]
        )
        full_msg = f"{message} [limit={limit_kind}:{limit}, tick={tick}, phase={phase}]"
        if chain_preview:
            full_msg = f"{full_msg} | causal_chain: {chain_preview}"
        super().__init__(full_msg)


def _validate_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


@dataclass(frozen=True, order=True)
class SuperdenseTime:
    """Total-ordered superdense logical time (tick, phase, microstep)."""

    tick: int
    phase: int = 0
    microstep: int = 0

    def __post_init__(self) -> None:
        _validate_nonneg_int(self.tick, "tick")
        _validate_nonneg_int(self.phase, "phase")
        _validate_nonneg_int(self.microstep, "microstep")
        if self.phase >= len(PHASES):
            raise ValueError(
                f"phase must be in [0, {len(PHASES) - 1}], got {self.phase}"
            )

    @property
    def phase_name(self) -> str:
        return PHASES[self.phase]

    def as_tuple(self) -> tuple[int, int, int]:
        return (self.tick, self.phase, self.microstep)

    @classmethod
    def from_tuple(
        cls, value: SuperdenseTime | tuple[int, int, int] | Sequence[int]
    ) -> SuperdenseTime:
        if isinstance(value, cls):
            return value
        if len(value) != 3:
            raise ValueError(
                f"SuperdenseTime tuple must have length 3, got {len(value)}"
            )
        return cls(int(value[0]), int(value[1]), int(value[2]))

    def next_phase(self) -> SuperdenseTime:
        if self.phase + 1 < len(PHASES):
            return SuperdenseTime(self.tick, self.phase + 1, 0)
        return SuperdenseTime(self.tick + 1, 0, 0)

    def next_microstep(self) -> SuperdenseTime:
        return SuperdenseTime(self.tick, self.phase, self.microstep + 1)

    def next_tick(self, phase: int = 0) -> SuperdenseTime:
        return SuperdenseTime(self.tick + 1, phase, 0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tick": self.tick,
            "phase": self.phase,
            "phase_name": self.phase_name,
            "microstep": self.microstep,
        }

    def __str__(self) -> str:
        return f"({self.tick}, {self.phase}:{self.phase_name}, {self.microstep})"


class EventQueue:
    """Deterministic min-heap event queue ordered strictly by (target_time, event_id).

    Guarantees:
    1. Strict monotonicity: every scheduled event must satisfy target_time > current_time.
    2. Bounded cascades: enforces max_microsteps and max_events_per_tick with
       overflow='abort_with_trace' raising MicrostepOverflowError + causal chain.
    3. Zero physical tie-breaking: heap key is strictly (target_time_tuple, event_id).
    """

    def __init__(
        self,
        *,
        max_microsteps: int = 100,
        max_events_per_tick: int = 1_000_000,
        overflow: str = "abort_with_trace",
    ) -> None:
        if max_microsteps < 0:
            raise ValueError("max_microsteps must be >= 0")
        if max_events_per_tick < 1:
            raise ValueError("max_events_per_tick must be >= 1")
        if overflow not in ("abort_with_trace",):
            raise ValueError(
                f"Unsupported overflow policy {overflow!r}; must be 'abort_with_trace'"
            )
        self.max_microsteps = max_microsteps
        self.max_events_per_tick = max_events_per_tick
        self.overflow = overflow

        self._heap: list[tuple[tuple[int, int, int], str, int, Any]] = []
        self._active: dict[str, Any] = {}
        self._active_gen: dict[str, int] = {}
        self._generation: int = 0
        self._events_scheduled_in_tick: dict[int, int] = {}
        self._causal_nodes: dict[str, dict[str, Any]] = {}
        self._tick_trace: dict[int, list[dict[str, Any]]] = {}

    def _build_causal_chain(
        self,
        event: Any,
        target: SuperdenseTime,
        cause_event_id: str,
        cause_reason: str,
    ) -> list[dict[str, Any]]:
        chain: list[dict[str, Any]] = []
        visited: set[str] = set()
        cursor = cause_event_id
        while cursor and cursor not in visited:
            visited.add(cursor)
            node = self._causal_nodes.get(cursor)
            if node is None:
                break
            chain.append(node)
            cursor = str(node.get("cause_event_id", ""))
        chain.reverse()
        if not chain and target.tick in self._tick_trace:
            chain.extend(self._tick_trace[target.tick][-20:])
        chain.append(
            {
                "event_id": str(event.event_id),
                "topic": str(event.topic),
                "source_id": str(getattr(event, "source_id", "")),
                "target_time": target.as_tuple(),
                "cause_event_id": cause_event_id,
                "cause_reason": cause_reason,
            }
        )
        return chain

    def _enqueue_checked(
        self,
        event: ScheduledEvent,
        target: SuperdenseTime,
        *,
        cause_event_id: str = "",
        cause_reason: str = "",
    ) -> None:
        event_id = str(event.event_id)
        if not event_id:
            raise ValueError("ScheduledEvent.event_id must be non-empty")

        # 1. Microstep budget enforcement
        if target.microstep > self.max_microsteps:
            chain = self._build_causal_chain(event, target, cause_event_id, cause_reason)
            raise MicrostepOverflowError(
                f"Microstep limit exceeded when scheduling event {event_id!r} "
                f"at {target}",
                tick=target.tick,
                phase=target.phase,
                limit_kind="max_microsteps",
                limit=self.max_microsteps,
                causal_chain=chain,
            )

        # 2. Per-tick event volume budget enforcement
        tick_count = self._events_scheduled_in_tick.get(target.tick, 0)
        if tick_count >= self.max_events_per_tick:
            chain = self._build_causal_chain(event, target, cause_event_id, cause_reason)
            raise MicrostepOverflowError(
                f"Per-tick event limit exceeded when scheduling event {event_id!r} "
                f"at {target}",
                tick=target.tick,
                phase=target.phase,
                limit_kind="max_events_per_tick",
                limit=self.max_events_per_tick,
                causal_chain=chain,
            )

        # 3. Deterministic uniqueness of active event IDs
        if event_id in self._active:
            raise ValueError(f"Duplicate active event_id: {event_id!r}")

        node = {
            "event_id": event_id,
            "topic": str(event.topic),
            "source_id": str(getattr(event, "source_id", "")),
            "target_time": target.as_tuple(),
            "cause_event_id": cause_event_id,
            "cause_reason": cause_reason,
        }
        self._causal_nodes[event_id] = node
        trace = self._tick_trace.setdefault(target.tick, [])
        if len(trace) < 256:
            trace.append(node)

        self._events_scheduled_in_tick[target.tick] = tick_count + 1
        self._generation += 1
        gen = self._generation
        self._active[event_id] = event
        self._active_gen[event_id] = gen
        heapq.heappush(self._heap, (target.as_tuple(), event_id, gen, event))

    def schedule(
        self,
        event: ScheduledEvent,
        current_time: SuperdenseTime | tuple[int, int, int],
        *,
        cause_event_id: str = "",
        cause_reason: str = "",
    ) -> None:
        """Schedule an event strictly in the logical future (target_time > current_time)."""
        cur = SuperdenseTime.from_tuple(current_time)
        target = SuperdenseTime.from_tuple(event.target_time)
        if target <= cur:
            raise NonMonotonicTimeError(
                f"Cannot schedule event {event.event_id!r} at {target} "
                f"<= current logical time {cur}"
            )
        self._enqueue_checked(
            event,
            target,
            cause_event_id=cause_event_id,
            cause_reason=cause_reason,
        )

    def schedule_initial(
        self,
        event: ScheduledEvent,
        *,
        cause_reason: str = "exogenous_init",
    ) -> None:
        """Schedule an initial exogenous event before tick 0 starts."""
        target = SuperdenseTime.from_tuple(event.target_time)
        self._enqueue_checked(event, target, cause_event_id="", cause_reason=cause_reason)

    def cancel(self, event_id: str) -> bool:
        """Cancel a pending event by ID (generation-invalidated lazy heap removal).

        Cancelling an event and later rescheduling another event with the same
        ``event_id`` increments the generation counter so the stale cancelled
        heap entry can never be resurrected.
        """
        if event_id not in self._active:
            return False
        del self._active[event_id]
        self._active_gen.pop(event_id, None)
        return True

    def _discard_stale_top(self) -> None:
        while self._heap:
            _, eid, gen, ev = self._heap[0]
            if self._active_gen.get(eid) != gen or self._active.get(eid) is not ev:
                heapq.heappop(self._heap)
            else:
                break

    def peek(self) -> ScheduledEvent | None:
        self._discard_stale_top()
        if not self._heap:
            return None
        return self._heap[0][3]

    def pop_due(
        self, up_to: SuperdenseTime | tuple[int, int, int]
    ) -> list[ScheduledEvent]:
        """Pop all active events with target_time <= up_to in (target_time, event_id) order."""
        bound = SuperdenseTime.from_tuple(up_to).as_tuple()
        due: list[ScheduledEvent] = []
        while True:
            self._discard_stale_top()
            if not self._heap:
                break
            t_tuple, eid, _gen, ev = self._heap[0]
            if t_tuple > bound:
                break
            heapq.heappop(self._heap)
            self._active.pop(eid, None)
            self._active_gen.pop(eid, None)
            due.append(ev)
        return due

    def pop_tick_phase(self, tick: int, phase: int) -> list[ScheduledEvent]:
        """Pop all active events scheduled up to the end of (tick, phase)."""
        return self.pop_due(SuperdenseTime(tick, phase, self.max_microsteps))

    def prune_trace_before(self, tick: int) -> None:
        """Free old diagnostic trace records for completed ticks."""
        old_ticks = [t for t in self._tick_trace if t < tick]
        for t in old_ticks:
            self._tick_trace.pop(t, None)
            self._events_scheduled_in_tick.pop(t, None)

    def pending_count(self) -> int:
        return len(self._active)

    def pending_events(self) -> tuple[ScheduledEvent, ...]:
        """Return all active pending events in canonical (target_time, event_id) order."""
        items: list[tuple[tuple[int, int, int], str, Any]] = []
        for eid, ev in self._active.items():
            items.append((SuperdenseTime.from_tuple(ev.target_time).as_tuple(), eid, ev))
        items.sort(key=lambda x: (x[0], x[1]))
        return tuple(ev for _, _, ev in items)

    def __len__(self) -> int:
        return len(self._active)

    def clone(self) -> EventQueue:
        """Create an isolated deep copy for zero-interference counterfactual forking."""
        q = EventQueue(
            max_microsteps=self.max_microsteps,
            max_events_per_tick=self.max_events_per_tick,
            overflow=self.overflow,
        )
        q._generation = self._generation
        for ev in self.pending_events():
            ev_copy = copy.deepcopy(ev)
            t_tuple = SuperdenseTime.from_tuple(ev_copy.target_time).as_tuple()
            eid = str(ev_copy.event_id)
            gen = self._active_gen.get(eid, 1)
            q._active[eid] = ev_copy
            q._active_gen[eid] = gen
            heapq.heappush(q._heap, (t_tuple, eid, gen, ev_copy))
        q._events_scheduled_in_tick = dict(self._events_scheduled_in_tick)
        q._causal_nodes = copy.deepcopy(self._causal_nodes)
        q._tick_trace = copy.deepcopy(self._tick_trace)
        return q


__all__ = [
    "PHASES",
    "PHASE_INDEX",
    "SuperdenseTime",
    "NonMonotonicTimeError",
    "MicrostepOverflowError",
    "EventQueue",
]
