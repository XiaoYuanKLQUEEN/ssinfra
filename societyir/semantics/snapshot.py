"""SocietyIR Canonical JSON v1 Serialization, Semantic Snapshots, and Merkle Trajectory Ledger.

Implements ``SocietyIR Canonical JSON v1``:
  - RFC 8785 Section 3.2.3 UTF-16 code-unit key ordering for object properties
  - Compact JSON separators ``(',', ':')`` and UTF-8 encoding
  - Strictly rejects non-finite floats (``NaN``, ``+Infinity``, ``-Infinity``)
  - Normalizes ``-0.0`` to integer ``0``
  - Uses Python's deterministic shortest-repr float serialization (distinct from
    full ES6/RFC 8785 JCS number formatting for floats like ``1.0`` vs ``1``;
    all conserved resource/ledger values use exact integers for cross-runtime identity)

Implements the strict separation between:
  - Physical Block Hash (storage, recovery, wall-clock audit), and
  - Semantic State / Trace Digest (purely logical, hardware/shard/schedule-invariant)

Used to verify Theorem 1 (Schedule Independence):
    SemTrace(Exec_{Lambda_1}(W)) == SemTrace(Exec_{Lambda_2}(W)) bit-for-bit.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
import hashlib
import json
import math
from typing import Any, Mapping

from societyir.semantics.logical_time import SuperdenseTime


FORBIDDEN_PHYSICAL_KEYS: frozenset[str] = frozenset(
    {
        "wall_clock",
        "wall_time",
        "wall_timestamp",
        "elapsed_sec",
        "worker_id",
        "shard_id",
        "lease_id",
        "physical_block_hash",
        "hostname",
        "pid",
    }
)


def _jcs_key_sort(key: str) -> bytes:
    """RFC 8785 Section 3.2.3: sort object property names by UTF-16 code units."""
    return key.encode("utf-16-be")


def _normalize_for_jcs(obj: Any) -> Any:
    """Recursively normalize Python objects into RFC 8785 JCS-safe JSON structures."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(
                f"Non-finite float {obj!r} is strictly forbidden in canonical JSON"
            )
        if obj == 0.0:
            # RFC 8785: -0.0 serializes as 0
            return 0
        return obj
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Enum):
        return _normalize_for_jcs(obj.value)
    if isinstance(obj, SuperdenseTime):
        return [obj.tick, obj.phase, obj.microstep]
    if is_dataclass(obj) and not isinstance(obj, type):
        raw = {f.name: getattr(obj, f.name) for f in fields(obj)}
        return _normalize_for_jcs(raw)
    if isinstance(obj, Mapping):
        str_items: list[tuple[str, Any]] = []
        for k, v in obj.items():
            if not isinstance(k, str):
                if isinstance(k, (int, Enum)) and not isinstance(k, bool):
                    ks = str(k.value if isinstance(k, Enum) else k)
                else:
                    raise TypeError(
                        f"Canonical JSON dict keys must be str (or int/Enum), "
                        f"got {type(k).__name__}"
                    )
            else:
                ks = k
            str_items.append((ks, _normalize_for_jcs(v)))
        str_items.sort(key=lambda kv: _jcs_key_sort(kv[0]))
        return {k: v for k, v in str_items}
    if isinstance(obj, (list, tuple)):
        return [_normalize_for_jcs(item) for item in obj]
    if isinstance(obj, (set, frozenset)):
        normalized_items = [_normalize_for_jcs(item) for item in obj]
        normalized_items.sort(key=lambda item: canonical_json_bytes(item))
        return normalized_items
    raise TypeError(
        f"Object of type {type(obj).__name__} is not serializable in canonical JSON"
    )


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize obj to SocietyIR Canonical JSON v1 UTF-8 bytes.

    Conventions (SocietyIR Canonical JSON v1):
    - Object property names sorted by RFC 8785 UTF-16BE code-unit order
    - Compact separators (',', ':') with UTF-8 encoding
    - Strictly rejects NaN / +Infinity / -Infinity
    - Normalizes -0.0 -> 0
    - Preserves exact integer representation (preferred for all fixed-point ledgers)
      and deterministic Python float serialization
    """
    normalized = _normalize_for_jcs(obj)
    text = json.dumps(
        normalized,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=False,  # dict insertion order already sorted by UTF-16BE
    )
    return text.encode("utf-8")


def sha256_canonical(obj: Any) -> str:
    """Compute SHA-256 hex digest of canonical_json_bytes(obj)."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def _assert_no_physical_metadata(obj: Any, path: str = "root") -> None:
    """Guard against accidental contamination of semantic state with physical runtime keys."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = str(k)
            if ks in FORBIDDEN_PHYSICAL_KEYS:
                raise ValueError(
                    f"Physical runtime metadata key {ks!r} is forbidden inside "
                    f"SemanticSnapshot at {path}.{ks}"
                )
            _assert_no_physical_metadata(v, f"{path}.{ks}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_no_physical_metadata(item, f"{path}[{idx}]")


@dataclass(frozen=True)
class SemanticSnapshot:
    """Complete logical world state at a superdense time point.

    Contains strictly logical simulation state — ZERO wall-clock timestamps,
    worker IDs, shard IDs, or lease IDs.
    """

    logical_time: tuple[int, int, int]
    public_state: dict[str, Any]
    agent_attrs: dict[str, dict[str, Any]]
    ledger_balances: dict[str, dict[str, int]]
    institution_versions: dict[str, int]
    pending_events_count: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)
    pending_events_digest: str = ""
    extra_state: dict[str, Any] = field(default_factory=dict)
    behavior_memory: dict[str, Any] | None = None
    graph_overlays: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        lt = SuperdenseTime.from_tuple(self.logical_time).as_tuple()
        object.__setattr__(self, "logical_time", lt)
        if isinstance(self.pending_events_count, bool) or not isinstance(
            self.pending_events_count, int
        ):
            raise TypeError("pending_events_count must be an int")
        if self.pending_events_count < 0:
            raise ValueError("pending_events_count must be >= 0")

    @property
    def pending_event_count(self) -> int:
        """Alias for pending_events_count."""
        return self.pending_events_count

    def to_canonical_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "logical_time": list(self.logical_time),
            "public_state": self.public_state,
            "agent_attrs": self.agent_attrs,
            "ledger_balances": self.ledger_balances,
            "institution_versions": self.institution_versions,
            "pending_events_count": self.pending_events_count,
            "pending_events_digest": self.pending_events_digest,
            "metrics": self.metrics,
            "extra_state": self.extra_state,
        }
        # RC1 backward-compatibility invariant: omit v1.1 fields when empty/None
        if self.behavior_memory:
            payload["behavior_memory"] = self.behavior_memory
        if self.graph_overlays:
            payload["graph_overlays"] = self.graph_overlays
        _assert_no_physical_metadata(payload, "SemanticSnapshot")
        return payload

    def semantic_digest(self) -> str:
        """SHA-256 hex digest of the canonical logical world state."""
        return sha256_canonical(self.to_canonical_dict())

    def clone(self) -> SemanticSnapshot:
        return SemanticSnapshot(
            logical_time=self.logical_time,
            public_state=copy.deepcopy(self.public_state),
            agent_attrs=copy.deepcopy(self.agent_attrs),
            ledger_balances=copy.deepcopy(self.ledger_balances),
            institution_versions=dict(self.institution_versions),
            pending_events_count=self.pending_events_count,
            metrics=copy.deepcopy(self.metrics),
            pending_events_digest=self.pending_events_digest,
            extra_state=copy.deepcopy(self.extra_state),
            behavior_memory=(
                copy.deepcopy(self.behavior_memory)
                if self.behavior_memory is not None
                else None
            ),
            graph_overlays=(
                copy.deepcopy(self.graph_overlays)
                if self.graph_overlays is not None
                else None
            ),
        )


class MerkleTrajectoryLedger:
    """Rolling cryptographic Merkle chain over logical tick deltas & snapshots.

    Recurrence:
        H_0 = SHA256(genesis_seed)
        H_t = SHA256(H_{t-1} || canonical_json(delta_t))

    Provides tamper-evident, bit-exact proof of trajectory equivalence across
    heterogeneous execution schedules and hardware backends (Theorem 1).
    """

    def __init__(self, genesis_label: str = "societyir:merkle:v1") -> None:
        self.genesis_label = genesis_label
        self.genesis_hash: str = hashlib.sha256(
            genesis_label.encode("utf-8")
        ).hexdigest()
        self._chain_head: str = self.genesis_hash
        self.tick_digests: list[str] = []
        self.merkle_steps: list[str] = []
        self._records: list[dict[str, Any]] = []

    @property
    def merkle_root(self) -> str:
        return self._chain_head

    def record_tick(
        self,
        tick: int,
        snapshot: SemanticSnapshot,
        delta: Mapping[str, Any] | None = None,
    ) -> tuple[str, str]:
        """Append a tick's semantic snapshot and delta to the Merkle chain."""
        snap_digest = snapshot.semantic_digest()
        delta_payload = {
            "tick": int(tick),
            "logical_time": list(snapshot.logical_time),
            "snapshot_digest": snap_digest,
            "delta": dict(delta) if delta is not None else {},
        }
        delta_bytes = canonical_json_bytes(delta_payload)
        delta_digest = hashlib.sha256(delta_bytes).hexdigest()

        hasher = hashlib.sha256()
        hasher.update(bytes.fromhex(self._chain_head))
        hasher.update(delta_bytes)
        new_head = hasher.hexdigest()

        self._chain_head = new_head
        self.tick_digests.append(snap_digest)
        self.merkle_steps.append(new_head)
        self._records.append(
            {
                "tick": int(tick),
                "snapshot_digest": snap_digest,
                "delta_digest": delta_digest,
                "delta_payload": delta_payload,
                "chain_hash": new_head,
            }
        )
        return snap_digest, new_head

    def verify_chain(self) -> bool:
        """Recompute the full Merkle chain from genesis and verify bit-exact match."""
        head = hashlib.sha256(self.genesis_label.encode("utf-8")).hexdigest()
        if head != self.genesis_hash:
            return False
        for rec in self._records:
            delta_bytes = canonical_json_bytes(rec["delta_payload"])
            hasher = hashlib.sha256()
            hasher.update(bytes.fromhex(head))
            hasher.update(delta_bytes)
            head = hasher.hexdigest()
            if head != rec["chain_hash"]:
                return False
        return head == self._chain_head

    def summary(self) -> list[dict[str, Any]]:
        return [
            {
                "tick": r["tick"],
                "snapshot_digest": r["snapshot_digest"],
                "delta_digest": r["delta_digest"],
                "chain_hash": r["chain_hash"],
            }
            for r in self._records
        ]

    def clone(self) -> MerkleTrajectoryLedger:
        copy_ledger = MerkleTrajectoryLedger(genesis_label=self.genesis_label)
        copy_ledger.genesis_hash = self.genesis_hash
        copy_ledger._chain_head = self._chain_head
        copy_ledger.tick_digests = list(self.tick_digests)
        copy_ledger.merkle_steps = list(self.merkle_steps)
        copy_ledger._records = copy.deepcopy(self._records)
        return copy_ledger


__all__ = [
    "FORBIDDEN_PHYSICAL_KEYS",
    "canonical_json_bytes",
    "sha256_canonical",
    "SemanticSnapshot",
    "MerkleTrajectoryLedger",
]
