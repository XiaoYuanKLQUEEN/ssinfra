"""Engine-owned copy-on-write (COW) immutable behavioral memory store.

Keyed strictly by `(agent_id, decision_id, node_id)` so multiple decisions or
operator branches belonging to the same agent never collide.

Supports:
- Fast O(N_entries) shallow COW `.clone()` (values are deeply immutable `BehaviorState`)
- Pure functional `.apply_deltas(...)` returning a new store (rollback-safe!)
- Optimistic version checking via `expected_version`
- Canonical JSON `.snapshot_dict()` / `.from_snapshot_dict()` for `SemanticSnapshot`
- Order-independent SHA-256 `.digest()` for Merkle trajectory verification
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Iterator, Mapping, Sequence

from societyir.behavior.protocol import (
    BehaviorConfigError,
    BehaviorEvaluationError,
    BehaviorState,
    BehaviorStateDelta,
    canonical_digest,
    freeze_value,
)

_EMPTY_SLOTS: MappingProxyType[str, Any] = MappingProxyType({})


class BehaviorMemoryStore:
    """Copy-on-write store of immutable `BehaviorState` records keyed by `(agent_id, decision_id, node_id)`."""

    __slots__ = ("_entries",)

    def __init__(
        self,
        entries: Mapping[tuple[str, str, str], BehaviorState] | None = None,
    ) -> None:
        self._entries: dict[tuple[str, str, str], BehaviorState] = {}
        if entries:
            for k, v in entries.items():
                if not isinstance(v, BehaviorState):
                    raise BehaviorConfigError(f"Expected BehaviorState value, got {type(v).__name__}")
                if v.key != k:
                    raise BehaviorConfigError(f"Key mismatch: {k} != {v.key}")
                self._entries[k] = v

    def get(
        self,
        agent_id: str,
        decision_id: str,
        node_id: str,
    ) -> BehaviorState | None:
        """Retrieve immutable `BehaviorState` for `(agent_id, decision_id, node_id)` or `None`."""
        return self._entries.get((agent_id, decision_id, node_id))

    def get_slots(
        self,
        agent_id: str,
        decision_id: str,
        node_id: str,
    ) -> MappingProxyType[str, Any]:
        """Retrieve read-only slots mapping (empty if absent)."""
        st = self._entries.get((agent_id, decision_id, node_id))
        return st.slots if st is not None else _EMPTY_SLOTS

    def get_slot(
        self,
        agent_id: str,
        decision_id: str,
        node_id: str,
        slot_name: str,
        default: Any = None,
    ) -> Any:
        """Retrieve a single slot value with fallback `default`."""
        st = self._entries.get((agent_id, decision_id, node_id))
        if st is None:
            return default
        return st.slots.get(slot_name, default)

    def states_for(self, agent_id: str, decision_id: str) -> tuple[BehaviorState, ...]:
        """Return all states belonging to `(agent_id, decision_id)` in canonical `node_id` order."""
        matched = [
            st
            for (aid, did, _nid), st in self._entries.items()
            if aid == agent_id and did == decision_id
        ]
        matched.sort(key=lambda s: s.node_id)
        return tuple(matched)

    def apply_deltas(
        self,
        deltas: Sequence[BehaviorStateDelta],
        *,
        strict_version: bool = True,
    ) -> BehaviorMemoryStore:
        """Purely apply `deltas` and return a new COW `BehaviorMemoryStore`.

        The original store is never modified, guaranteeing full-tick rollback and
        CRN counterfactual fork isolation.
        """
        if not deltas:
            return self.clone()
        next_entries = dict(self._entries)
        for delta in deltas:
            if not isinstance(delta, BehaviorStateDelta):
                raise BehaviorConfigError(f"Expected BehaviorStateDelta, got {type(delta).__name__}")
            key = delta.key
            existing = next_entries.get(key)
            current_ver = existing.state_version if existing is not None else 0
            if strict_version and delta.expected_version is not None and delta.expected_version != current_ver:
                raise BehaviorEvaluationError(
                    f"BehaviorState version conflict for {key}: "
                    f"expected={delta.expected_version}, actual={current_ver}"
                )
            merged_slots = dict(existing.slots) if existing is not None else {}
            for sk, sv in delta.slot_updates.items():
                merged_slots[sk] = sv
            next_entries[key] = BehaviorState(
                agent_id=delta.agent_id,
                decision_id=delta.decision_id,
                node_id=delta.node_id,
                state_version=current_ver + 1,
                updated_tick=delta.updated_tick,
                slots=freeze_value(merged_slots),
            )
        return BehaviorMemoryStore(next_entries)

    def clone(self) -> BehaviorMemoryStore:
        """Fast copy-on-write shallow clone (all stored `BehaviorState` objects are deeply immutable)."""
        cloned = BehaviorMemoryStore.__new__(BehaviorMemoryStore)
        cloned._entries = dict(self._entries)
        return cloned

    def keys(self) -> tuple[tuple[str, str, str], ...]:
        """Return all stored keys in canonical sorted order."""
        return tuple(sorted(self._entries.keys()))

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def __iter__(self) -> Iterator[BehaviorState]:
        for k in sorted(self._entries.keys()):
            yield self._entries[k]

    def snapshot_dict(self) -> dict[str, Any]:
        """Serialize to canonical JSON-safe dict suitable for `SemanticSnapshot` and Merkle hashing."""
        records = [self._entries[k].to_dict() for k in sorted(self._entries.keys())]
        return {
            "schema_version": "behavior_memory_v1",
            "count": len(records),
            "states": records,
        }

    @classmethod
    def from_snapshot_dict(cls, data: Mapping[str, Any]) -> BehaviorMemoryStore:
        """Reconstruct a `BehaviorMemoryStore` from `snapshot_dict()`."""
        states_raw = data.get("states", [])
        entries: dict[tuple[str, str, str], BehaviorState] = {}
        for item in states_raw:
            st = BehaviorState.from_dict(item)
            entries[st.key] = st
        return cls(entries)

    def digest(self) -> str:
        """Compute order-independent SHA-256 digest of the entire behavioral memory store."""
        return canonical_digest(self.snapshot_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BehaviorMemoryStore):
            return NotImplemented
        return self._entries == other._entries


__all__ = ["BehaviorMemoryStore"]
