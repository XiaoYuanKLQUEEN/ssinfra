"""Immutable-Base + Committed-Edge-Overlay Dynamic Graph Engine for SocietyIR v1.1.

Implements the dynamic network state architecture specified in the v1.1 architecture audit:

    Immutable Base CSR (GraphLayer)
               +
    Committed Edge Overlay (added_edges, removed_edges, edge_weights)
               +
    Staged GraphDelta (ADD / REMOVE / SWAP / PATCH_WEIGHT)

Design guarantees:
- Zero mutation of the underlying immutable CSR base arrays (`GraphLayer`).
- Read-only `FrozenGraphView` projection for kernels (`neighbors`, `degree`,
  `has_edge`, `node_ids`, `digest`) immune to subsequent overlay mutations.
- Copy-on-write `.clone()` sharing the immutable base CSR in O(1) memory while
  isolating overlay mutations completely for rollback and counterfactual forks.
- Strict enforcement of:
    1. No duplicate edges
    2. Self-loop rejection when `allow_self_loops=False`
    3. Undirected symmetry (`(u, v) <=> (v, u)`) by construction
    4. Atomic swap (`remove(u, old_v)` + `add(u, new_v)`) with rollback on failure
    5. Exact batch post-commit degree bounds `0 <= d_t(v) + Delta_d(v) <= d_max(v)`
- Canonical SHA-256 `.digest()` and deterministic `.to_snapshot_dict()` /
  `.from_snapshot_dict()` for Merkle trajectories and transaction rollback.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import json
from types import MappingProxyType
from typing import Any, Literal, Mapping, Sequence

from societyir.experiment.graphs import GraphLayer, GraphStorageMode

__all__ = [
    "EdgeOp",
    "GraphDelta",
    "GraphApplyResult",
    "FrozenGraphView",
    "GraphOverlay",
    "MutableGraphOverlay",
    "canonical_edge",
]

EdgeOpKind = Literal["ADD", "REMOVE", "SWAP", "PATCH_WEIGHT"]


def _assert_strict_int(value: Any, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an exact int (got {type(value).__name__}: {value!r})")
    return value


def _clamp_bp(value: int, lo: int = 0, hi: int = 10_000) -> int:
    v = _assert_strict_int(value, "weight_bp")
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def canonical_edge(u: str, v: str, *, directed: bool) -> tuple[str, str]:
    """Return canonical edge tuple: `(u, v)` for directed, `(min(u, v), max(u, v))` for undirected."""
    if directed or u <= v:
        return (u, v)
    return (v, u)


def _base_edges_from_layer(
    base_layer: GraphLayer | None,
    node_ids: tuple[str, ...],
    directed: bool,
) -> tuple[frozenset[tuple[str, str]], Mapping[tuple[str, str], int], str]:
    """Extract canonical base edge set and weights from a GraphLayer without mutating it."""
    if base_layer is None:
        return frozenset(), MappingProxyType({}), "empty_base"

    n = len(node_ids)
    if base_layer.num_nodes != n:
        raise ValueError(
            f"base_layer.num_nodes ({base_layer.num_nodes}) != len(node_ids) ({n})"
        )

    edges: set[tuple[str, str]] = set()
    weights: dict[tuple[str, str], int] = {}
    for u_idx in range(n):
        u_id = node_ids[u_idx]
        for v_idx, w_bp in base_layer.out_neighbors(u_idx):
            v_id = node_ids[v_idx]
            e = canonical_edge(u_id, v_id, directed=directed)
            edges.add(e)
            prev = weights.get(e)
            w_int = int(w_bp)
            if prev is None or w_int > prev:
                weights[e] = w_int

    return frozenset(edges), MappingProxyType(weights), base_layer.digest()


def _resolve_node_cap(
    max_degree: int | Mapping[str, int] | None,
    node_id: str,
) -> int | None:
    if max_degree is None:
        return None
    if isinstance(max_degree, Mapping):
        if node_id not in max_degree:
            return None
        val = max_degree[node_id]
        return None if val is None else _assert_strict_int(val, f"max_degree[{node_id!r}]")
    return _assert_strict_int(max_degree, "max_degree")


def _compute_graph_digest(
    *,
    layer_id: str,
    directed: bool,
    version: int,
    default_weight_bp: int,
    node_ids: tuple[str, ...],
    base_digest: str,
    added_edges: frozenset[tuple[str, str]],
    removed_edges: frozenset[tuple[str, str]],
    edge_weights: Mapping[tuple[str, str], int],
) -> str:
    """Compute canonical SHA-256 hex digest over immutable base digest + normalized overlay."""
    payload = {
        "layer_id": layer_id,
        "directed": directed,
        "version": version,
        "default_weight_bp": default_weight_bp,
        "node_ids": list(node_ids),
        "base_digest": base_digest,
        "added_edges": [[u, v] for u, v in sorted(added_edges)],
        "removed_edges": [[u, v] for u, v in sorted(removed_edges)],
        "edge_weights": [[u, v, edge_weights[(u, v)]] for u, v in sorted(edge_weights)],
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class EdgeOp:
    """Typed atomic graph edge operation inside a `GraphDelta`."""

    op: EdgeOpKind
    u: str
    v: str
    old_v: str | None = None
    weight_bp: int | None = None
    op_id: str = ""

    def __post_init__(self) -> None:
        if self.op not in ("ADD", "REMOVE", "SWAP", "PATCH_WEIGHT"):
            raise ValueError(f"Unsupported EdgeOp.op: {self.op!r}")
        if not isinstance(self.u, str) or not self.u:
            raise ValueError("EdgeOp.u must be a non-empty string")
        if not isinstance(self.v, str) or not self.v:
            raise ValueError("EdgeOp.v must be a non-empty string")
        if self.op == "SWAP":
            if not isinstance(self.old_v, str) or not self.old_v:
                raise ValueError("SWAP EdgeOp requires non-empty old_v")
        if self.weight_bp is not None:
            _assert_strict_int(self.weight_bp, "EdgeOp.weight_bp")


@dataclass(frozen=True)
class GraphDelta:
    """Staged batch of typed graph operations targeting a single graph layer."""

    layer_id: str
    ops: tuple[EdgeOp, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.layer_id, str) or not self.layer_id:
            raise ValueError("GraphDelta.layer_id must be a non-empty string")
        if not isinstance(self.ops, tuple):
            object.__setattr__(self, "ops", tuple(self.ops))


@dataclass(frozen=True)
class GraphApplyResult:
    """Deterministic outcome of applying a `GraphDelta` to a `GraphOverlay`."""

    applied: bool
    new_version: int
    applied_ops: tuple[EdgeOp, ...]
    rejected_ops: tuple[tuple[EdgeOp, str], ...]
    degree_deltas: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "degree_deltas", MappingProxyType(dict(self.degree_deltas)))


class FrozenGraphView:
    """Strictly immutable, read-only graph projection passed to resolution kernels.

    Because `FrozenGraphView` captures immutable frozensets and MappingProxyType
    copies of the overlay at creation time, later commits to the originating
    `GraphOverlay` can never mutate an already-issued `FrozenGraphView`.
    """

    __slots__ = (
        "_layer_id",
        "_directed",
        "_version",
        "_default_weight_bp",
        "_node_ids",
        "_node_set",
        "_base_edges",
        "_base_weights",
        "_base_digest",
        "_added_edges",
        "_removed_edges",
        "_edge_weights",
        "_out_adj",
        "_in_adj",
        "_digest_cache",
    )

    def __init__(
        self,
        *,
        layer_id: str,
        directed: bool,
        version: int,
        default_weight_bp: int,
        node_ids: Sequence[str],
        base_edges: frozenset[tuple[str, str]],
        base_weights: Mapping[tuple[str, str], int],
        base_digest: str,
        added_edges: frozenset[tuple[str, str]],
        removed_edges: frozenset[tuple[str, str]],
        edge_weights: Mapping[tuple[str, str], int],
    ) -> None:
        self._layer_id = str(layer_id)
        self._directed = bool(directed)
        self._version = _assert_strict_int(version, "FrozenGraphView.version")
        self._default_weight_bp = _clamp_bp(default_weight_bp)
        canon_nodes = tuple(sorted({str(n) for n in node_ids}))
        self._node_ids = canon_nodes
        self._node_set = frozenset(canon_nodes)
        self._base_edges = frozenset(base_edges)
        self._base_weights = MappingProxyType(dict(base_weights))
        self._base_digest = str(base_digest)
        self._added_edges = frozenset(added_edges)
        self._removed_edges = frozenset(removed_edges)
        self._edge_weights = MappingProxyType(dict(edge_weights))
        self._digest_cache: str | None = None

        # Precompute immutable sorted adjacency tuples for fast O(1) kernel queries.
        out_sets: dict[str, set[str]] = {n: set() for n in canon_nodes}
        in_sets: dict[str, set[str]] = {n: set() for n in canon_nodes}
        effective = (self._base_edges - self._removed_edges) | self._added_edges
        for u, v in effective:
            if u in out_sets and v in in_sets:
                out_sets[u].add(v)
                in_sets[v].add(u)
                if not self._directed and u != v:
                    out_sets[v].add(u)
                    in_sets[u].add(v)
        self._out_adj: Mapping[str, tuple[str, ...]] = MappingProxyType(
            {n: tuple(sorted(nbrs)) for n, nbrs in out_sets.items()}
        )
        self._in_adj: Mapping[str, tuple[str, ...]] = MappingProxyType(
            {n: tuple(sorted(nbrs)) for n, nbrs in in_sets.items()}
        )

    @property
    def layer_id(self) -> str:
        return self._layer_id

    @property
    def directed(self) -> bool:
        return self._directed

    @property
    def version(self) -> int:
        return self._version

    @property
    def default_weight_bp(self) -> int:
        return self._default_weight_bp

    @property
    def added_edges(self) -> frozenset[tuple[str, str]]:
        return self._added_edges

    @property
    def removed_edges(self) -> frozenset[tuple[str, str]]:
        return self._removed_edges

    def node_ids(self) -> tuple[str, ...]:
        """Return canonical sorted tuple of all node IDs in this graph layer."""
        return self._node_ids

    def has_node(self, u: str) -> bool:
        return u in self._node_set

    def neighbors(self, u: str) -> tuple[str, ...]:
        """Return canonical sorted tuple of neighbors (out-neighbors if directed)."""
        if u not in self._node_set:
            raise KeyError(f"Unknown node_id {u!r} in graph layer {self._layer_id!r}")
        return self._out_adj[u]

    def in_neighbors(self, u: str) -> tuple[str, ...]:
        """Return canonical sorted tuple of in-neighbors (identical to `neighbors` if undirected)."""
        if u not in self._node_set:
            raise KeyError(f"Unknown node_id {u!r} in graph layer {self._layer_id!r}")
        return self._in_adj[u]

    def degree(self, u: str) -> int:
        """Return degree (undirected) or out-degree (directed) of node `u`."""
        return len(self.neighbors(u))

    def in_degree(self, u: str) -> int:
        """Return in-degree of node `u` (equals `degree(u)` for undirected graphs)."""
        return len(self.in_neighbors(u))

    def has_edge(self, u: str, v: str) -> bool:
        """Return True iff edge `(u, v)` is present in the effective graph."""
        if u not in self._node_set or v not in self._node_set:
            return False
        e = canonical_edge(u, v, directed=self._directed)
        if e in self._removed_edges:
            return False
        return (e in self._added_edges) or (e in self._base_edges)

    def edge_weight(self, u: str, v: str) -> int | None:
        """Return integer weight in basis points for edge `(u, v)`, or None if absent."""
        if not self.has_edge(u, v):
            return None
        e = canonical_edge(u, v, directed=self._directed)
        if e in self._edge_weights:
            return self._edge_weights[e]
        if e in self._base_weights:
            return self._base_weights[e]
        return self._default_weight_bp

    def neighbors_with_weights(self, u: str) -> tuple[tuple[str, int], ...]:
        """Return canonical sorted `((v, weight_bp), ...)` for node `u`."""
        nbrs = self.neighbors(u)
        out: list[tuple[str, int]] = []
        for v in nbrs:
            w = self.edge_weight(u, v)
            out.append((v, self._default_weight_bp if w is None else w))
        return tuple(out)

    def edges(self) -> tuple[tuple[str, str], ...]:
        """Return canonical sorted tuple of all effective edges."""
        effective = (self._base_edges - self._removed_edges) | self._added_edges
        return tuple(sorted(effective))

    def edge_count(self) -> int:
        """Return number of canonical effective edges."""
        return len((self._base_edges - self._removed_edges) | self._added_edges)

    def digest(self) -> str:
        """Canonical SHA-256 hex digest of this immutable graph view."""
        if self._digest_cache is None:
            self._digest_cache = _compute_graph_digest(
                layer_id=self._layer_id,
                directed=self._directed,
                version=self._version,
                default_weight_bp=self._default_weight_bp,
                node_ids=self._node_ids,
                base_digest=self._base_digest,
                added_edges=self._added_edges,
                removed_edges=self._removed_edges,
                edge_weights=self._edge_weights,
            )
        return self._digest_cache

    def to_overlay(self) -> GraphOverlay:
        """Create a detached mutable `GraphOverlay` initialized from this view."""
        return GraphOverlay._from_internal(
            layer_id=self._layer_id,
            directed=self._directed,
            version=self._version,
            default_weight_bp=self._default_weight_bp,
            node_ids=self._node_ids,
            base_layer=None,
            base_edges=self._base_edges,
            base_weights=self._base_weights,
            base_digest=self._base_digest,
            added_edges=self._added_edges,
            removed_edges=self._removed_edges,
            edge_weights=dict(self._edge_weights),
        )

    def __setattr__(self, name: str, value: Any) -> None:
        if name in FrozenGraphView.__slots__ and not hasattr(self, name):
            object.__setattr__(self, name, value)
            return
        if name == "_digest_cache" and getattr(self, "_digest_cache", None) is None:
            object.__setattr__(self, name, value)
            return
        raise AttributeError("FrozenGraphView is strictly immutable")


class GraphOverlay:
    """Copy-on-write dynamic edge overlay backed by an immutable CSR `GraphLayer`.

    Invariants maintained at all times:
    - `base_layer` is NEVER mutated.
    - `added_edges` contains ONLY edges not present in `base_edges`.
    - `removed_edges` contains ONLY edges present in `base_edges`.
    - `added_edges & removed_edges == frozenset()`.
    - When `directed=False`, every edge is stored canonically as `(min(u, v), max(u, v))`,
      guaranteeing exact undirected symmetry.
    """

    def __init__(
        self,
        *,
        layer_id: str = "default",
        node_ids: Sequence[str] = (),
        base_layer: GraphLayer | None = None,
        directed: bool | None = None,
        default_weight_bp: int | None = None,
        initial_edges: Sequence[tuple[str, str] | tuple[str, str, int]] = (),
        version: int = 0,
    ) -> None:
        if base_layer is not None:
            eff_layer_id = base_layer.layer_id if layer_id == "default" else str(layer_id)
            eff_directed = base_layer.directed if directed is None else bool(directed)
            eff_weight = (
                base_layer.default_weight_bp
                if default_weight_bp is None
                else _clamp_bp(default_weight_bp)
            )
            if not node_ids:
                raw_nodes = tuple(f"node_{i}" for i in range(base_layer.num_nodes))
            else:
                raw_nodes = tuple(str(n) for n in node_ids)
            base_edges, base_weights, base_digest = _base_edges_from_layer(
                base_layer, raw_nodes, eff_directed
            )
            canon_nodes = tuple(sorted(set(raw_nodes)))
            if len(canon_nodes) != len(raw_nodes):
                raise ValueError("Duplicate node_ids provided to GraphOverlay")
        else:
            eff_layer_id = str(layer_id)
            eff_directed = False if directed is None else bool(directed)
            eff_weight = 5_000 if default_weight_bp is None else _clamp_bp(default_weight_bp)
            canon_nodes = tuple(sorted({str(n) for n in node_ids}))
            base_edges = frozenset()
            base_weights = MappingProxyType({})
            base_digest = "empty_base"

        self._layer_id: str = eff_layer_id
        self._directed: bool = eff_directed
        self._version: int = _assert_strict_int(version, "GraphOverlay.version")
        self._default_weight_bp: int = eff_weight
        self._node_ids: tuple[str, ...] = canon_nodes
        self._base_node_order: tuple[str, ...] = raw_nodes if base_layer is not None else canon_nodes
        self._node_set: frozenset[str] = frozenset(canon_nodes)
        self._base_layer: GraphLayer | None = base_layer
        self._base_edges: frozenset[tuple[str, str]] = base_edges
        self._base_weights: Mapping[tuple[str, str], int] = base_weights
        self._base_digest: str = base_digest

        self._added_edges: frozenset[tuple[str, str]] = frozenset()
        self._removed_edges: frozenset[tuple[str, str]] = frozenset()
        self._edge_weights: dict[tuple[str, str], int] = {}

        if initial_edges:
            added_mut: set[tuple[str, str]] = set()
            for item in initial_edges:
                u, v = str(item[0]), str(item[1])
                if u not in self._node_set or v not in self._node_set:
                    raise ValueError(f"Initial edge ({u!r}, {v!r}) references unknown node")
                e = canonical_edge(u, v, directed=self._directed)
                if e not in self._base_edges:
                    added_mut.add(e)
                if len(item) >= 3:
                    self._edge_weights[e] = _clamp_bp(item[2])
            self._added_edges = frozenset(added_mut)

        self._rebuild_degree_tables()

    @classmethod
    def _from_internal(
        cls,
        *,
        layer_id: str,
        directed: bool,
        version: int,
        default_weight_bp: int,
        node_ids: tuple[str, ...],
        base_layer: GraphLayer | None,
        base_edges: frozenset[tuple[str, str]],
        base_weights: Mapping[tuple[str, str], int],
        base_digest: str,
        added_edges: frozenset[tuple[str, str]],
        removed_edges: frozenset[tuple[str, str]],
        edge_weights: dict[tuple[str, str], int],
        base_node_order: tuple[str, ...] | None = None,
    ) -> GraphOverlay:
        obj = cls.__new__(cls)
        obj._layer_id = layer_id
        obj._directed = directed
        obj._version = version
        obj._default_weight_bp = default_weight_bp
        obj._node_ids = node_ids
        obj._base_node_order = node_ids if base_node_order is None else base_node_order
        obj._node_set = frozenset(node_ids)
        obj._base_layer = base_layer
        obj._base_edges = base_edges
        obj._base_weights = base_weights
        obj._base_digest = base_digest
        obj._added_edges = added_edges
        obj._removed_edges = removed_edges
        obj._edge_weights = edge_weights
        obj._rebuild_degree_tables()
        return obj

    def _rebuild_degree_tables(self) -> None:
        out_deg: dict[str, int] = {n: 0 for n in self._node_ids}
        in_deg: dict[str, int] = {n: 0 for n in self._node_ids}
        effective = (self._base_edges - self._removed_edges) | self._added_edges
        for u, v in effective:
            out_deg[u] += 1
            in_deg[v] += 1
            if not self._directed and u != v:
                out_deg[v] += 1
                in_deg[u] += 1
        self._out_deg = out_deg
        self._in_deg = in_deg

    @property
    def layer_id(self) -> str:
        return self._layer_id

    @property
    def directed(self) -> bool:
        return self._directed

    @property
    def version(self) -> int:
        return self._version

    @property
    def default_weight_bp(self) -> int:
        return self._default_weight_bp

    @property
    def base_layer(self) -> GraphLayer | None:
        return self._base_layer

    @property
    def added_edges(self) -> frozenset[tuple[str, str]]:
        return self._added_edges

    @property
    def removed_edges(self) -> frozenset[tuple[str, str]]:
        return self._removed_edges

    def node_ids(self) -> tuple[str, ...]:
        return self._node_ids

    def has_edge(self, u: str, v: str) -> bool:
        if u not in self._node_set or v not in self._node_set:
            return False
        e = canonical_edge(u, v, directed=self._directed)
        if e in self._removed_edges:
            return False
        return (e in self._added_edges) or (e in self._base_edges)

    def degree(self, u: str) -> int:
        if u not in self._node_set:
            raise KeyError(f"Unknown node_id {u!r} in graph layer {self._layer_id!r}")
        return self._out_deg[u]

    def in_degree(self, u: str) -> int:
        if u not in self._node_set:
            raise KeyError(f"Unknown node_id {u!r} in graph layer {self._layer_id!r}")
        return self._in_deg[u]

    def neighbors(self, u: str) -> tuple[str, ...]:
        if u not in self._node_set:
            raise KeyError(f"Unknown node_id {u!r} in graph layer {self._layer_id!r}")
        effective = (self._base_edges - self._removed_edges) | self._added_edges
        nbrs: list[str] = []
        for a, b in effective:
            if a == u:
                nbrs.append(b)
            elif not self._directed and b == u:
                nbrs.append(a)
        nbrs.sort()
        return tuple(nbrs)

    def edge_weight(self, u: str, v: str) -> int | None:
        if not self.has_edge(u, v):
            return None
        e = canonical_edge(u, v, directed=self._directed)
        if e in self._edge_weights:
            return self._edge_weights[e]
        if e in self._base_weights:
            return self._base_weights[e]
        return self._default_weight_bp

    def edges(self) -> tuple[tuple[str, str], ...]:
        effective = (self._base_edges - self._removed_edges) | self._added_edges
        return tuple(sorted(effective))

    def edge_count(self) -> int:
        return len((self._base_edges - self._removed_edges) | self._added_edges)

    def frozen_view(self) -> FrozenGraphView:
        """Issue an immutable read-only `FrozenGraphView` snapshot of current state."""
        return FrozenGraphView(
            layer_id=self._layer_id,
            directed=self._directed,
            version=self._version,
            default_weight_bp=self._default_weight_bp,
            node_ids=self._node_ids,
            base_edges=self._base_edges,
            base_weights=self._base_weights,
            base_digest=self._base_digest,
            added_edges=self._added_edges,
            removed_edges=self._removed_edges,
            edge_weights=self._edge_weights,
        )

    def clone(self) -> GraphOverlay:
        """Fast copy-on-write clone sharing immutable base CSR & frozensets."""
        return GraphOverlay._from_internal(
            layer_id=self._layer_id,
            directed=self._directed,
            version=self._version,
            default_weight_bp=self._default_weight_bp,
            node_ids=self._node_ids,
            base_layer=self._base_layer,
            base_edges=self._base_edges,
            base_weights=self._base_weights,
            base_digest=self._base_digest,
            added_edges=self._added_edges,
            removed_edges=self._removed_edges,
            edge_weights=dict(self._edge_weights),
            base_node_order=self._base_node_order,
        )

    def apply_delta(
        self,
        delta: GraphDelta,
        *,
        directed: bool | None = None,
        allow_self_loops: bool = False,
        max_degree: int | Mapping[str, int] | None = None,
        max_in_degree: int | Mapping[str, int] | None = None,
        enforce_in_degree_with_max_degree: bool = True,
        atomic_batch: bool = False,
    ) -> GraphApplyResult:
        """Apply a staged `GraphDelta` enforcing all structural and degree invariants.

        Enforced invariants:
        - No unknown nodes
        - No self-loops when `allow_self_loops=False`
        - No duplicate edges on ADD / SWAP
        - Undirected symmetry when `directed=False`
        - Atomic SWAP rollback if either remove or add fails (or violates degree cap)
        - Exact batch post-commit degree check: `0 <= d_t(v) + Delta_d(v) <= d_max(v)`
        """
        eff_directed = self._directed if directed is None else bool(directed)
        if eff_directed != self._directed:
            raise ValueError(
                f"Direction mismatch: overlay.directed={self._directed}, "
                f"apply_delta(directed={eff_directed})"
            )
        if delta.layer_id != self._layer_id:
            raise ValueError(
                f"Layer mismatch: overlay.layer_id={self._layer_id!r}, "
                f"delta.layer_id={delta.layer_id!r}"
            )

        # Shadow working state for atomic rollback safety.
        work_added: set[tuple[str, str]] = set(self._added_edges)
        work_removed: set[tuple[str, str]] = set(self._removed_edges)
        work_weights: dict[tuple[str, str], int] = dict(self._edge_weights)
        work_out_deg: dict[str, int] = dict(self._out_deg)
        work_in_deg: dict[str, int] = dict(self._in_deg)

        def _has_edge(u: str, v: str) -> bool:
            e = canonical_edge(u, v, directed=eff_directed)
            if e in work_removed:
                return False
            return (e in work_added) or (e in self._base_edges)

        def _stage_add(u: str, v: str, weight_bp: int | None) -> None:
            e = canonical_edge(u, v, directed=eff_directed)
            if e in work_removed:
                work_removed.remove(e)
            elif e not in self._base_edges:
                work_added.add(e)
            if weight_bp is not None:
                work_weights[e] = _clamp_bp(weight_bp)
            work_out_deg[u] += 1
            work_in_deg[v] += 1
            if not eff_directed and u != v:
                work_out_deg[v] += 1
                work_in_deg[u] += 1

        def _stage_remove(u: str, v: str) -> None:
            e = canonical_edge(u, v, directed=eff_directed)
            if e in work_added:
                work_added.remove(e)
            elif e in self._base_edges:
                work_removed.add(e)
            work_weights.pop(e, None)
            work_out_deg[u] -= 1
            work_in_deg[v] -= 1
            if not eff_directed and u != v:
                work_out_deg[v] -= 1
                work_in_deg[u] -= 1

        def _check_caps_for_nodes(nodes_to_check: Sequence[str]) -> bool:
            for nid in nodes_to_check:
                od = work_out_deg[nid]
                ind = work_in_deg[nid]
                if od < 0 or ind < 0:
                    return False
                cap_out = _resolve_node_cap(max_degree, nid)
                if cap_out is not None and od > cap_out:
                    return False
                if eff_directed:
                    in_cap_src = (
                        max_in_degree
                        if max_in_degree is not None
                        else (max_degree if enforce_in_degree_with_max_degree else None)
                    )
                    cap_in = _resolve_node_cap(in_cap_src, nid)
                    if cap_in is not None and ind > cap_in:
                        return False
                else:
                    # Undirected: out_deg == in_deg == degree
                    if cap_out is not None and ind > cap_out:
                        return False
            return True

        applied_ops: list[EdgeOp] = []
        rejected_ops: list[tuple[EdgeOp, str]] = []
        touched_nodes: set[str] = set()

        for op in delta.ops:
            if op.op == "ADD":
                if op.u not in self._node_set or op.v not in self._node_set:
                    rejected_ops.append((op, "unknown_node"))
                    continue
                if not allow_self_loops and op.u == op.v:
                    rejected_ops.append((op, "self_loop_forbidden"))
                    continue
                if _has_edge(op.u, op.v):
                    rejected_ops.append((op, "duplicate_edge"))
                    continue

                # Tentatively stage and check post-op degree bounds
                _stage_add(op.u, op.v, op.weight_bp)
                if not _check_caps_for_nodes((op.u, op.v)):
                    _stage_remove(op.u, op.v)
                    rejected_ops.append((op, "max_degree_exceeded"))
                    continue
                applied_ops.append(op)
                touched_nodes.update((op.u, op.v))

            elif op.op == "REMOVE":
                if op.u not in self._node_set or op.v not in self._node_set:
                    rejected_ops.append((op, "unknown_node"))
                    continue
                if not _has_edge(op.u, op.v):
                    rejected_ops.append((op, "edge_not_found"))
                    continue
                _stage_remove(op.u, op.v)
                applied_ops.append(op)
                touched_nodes.update((op.u, op.v))

            elif op.op == "SWAP":
                assert op.old_v is not None
                if (
                    op.u not in self._node_set
                    or op.old_v not in self._node_set
                    or op.v not in self._node_set
                ):
                    rejected_ops.append((op, "unknown_node"))
                    continue
                if not allow_self_loops and op.u == op.v:
                    rejected_ops.append((op, "self_loop_forbidden"))
                    continue
                if op.old_v == op.v:
                    rejected_ops.append((op, "noop_swap"))
                    continue
                if not _has_edge(op.u, op.old_v):
                    rejected_ops.append((op, "swap_remove_not_found"))
                    continue
                if _has_edge(op.u, op.v):
                    rejected_ops.append((op, "swap_add_duplicate"))
                    continue

                # Preserve old weight in case of atomic rollback.
                old_edge = canonical_edge(op.u, op.old_v, directed=eff_directed)
                had_old_weight = old_edge in work_weights
                old_weight_val = work_weights.get(old_edge)

                _stage_remove(op.u, op.old_v)
                _stage_add(op.u, op.v, op.weight_bp)
                if not _check_caps_for_nodes((op.u, op.old_v, op.v)):
                    # Atomic rollback of BOTH add and remove!
                    _stage_remove(op.u, op.v)
                    _stage_add(op.u, op.old_v, old_weight_val if had_old_weight else None)
                    rejected_ops.append((op, "max_degree_exceeded"))
                    continue
                applied_ops.append(op)
                touched_nodes.update((op.u, op.old_v, op.v))

            elif op.op == "PATCH_WEIGHT":
                if op.u not in self._node_set or op.v not in self._node_set:
                    rejected_ops.append((op, "unknown_node"))
                    continue
                if not _has_edge(op.u, op.v):
                    rejected_ops.append((op, "edge_not_found"))
                    continue
                if op.weight_bp is None:
                    rejected_ops.append((op, "missing_weight_bp"))
                    continue
                e = canonical_edge(op.u, op.v, directed=eff_directed)
                work_weights[e] = _clamp_bp(op.weight_bp)
                applied_ops.append(op)
                touched_nodes.update((op.u, op.v))

        # Exact batch post-commit invariant verification over all touched nodes.
        if atomic_batch and rejected_ops:
            return GraphApplyResult(
                applied=False,
                new_version=self._version,
                applied_ops=(),
                rejected_ops=tuple(rejected_ops),
                degree_deltas={},
            )

        if touched_nodes and not _check_caps_for_nodes(sorted(touched_nodes)):
            return GraphApplyResult(
                applied=False,
                new_version=self._version,
                applied_ops=(),
                rejected_ops=tuple(rejected_ops) + tuple((op, "batch_degree_invariant_violated") for op in applied_ops),
                degree_deltas={},
            )

        # Compute exact degree deltas before committing.
        degree_deltas: dict[str, int] = {}
        for nid in sorted(touched_nodes):
            dd = work_out_deg[nid] - self._out_deg[nid]
            if dd != 0:
                degree_deltas[nid] = dd

        if applied_ops:
            self._added_edges = frozenset(work_added)
            self._removed_edges = frozenset(work_removed)
            self._edge_weights = work_weights
            self._out_deg = work_out_deg
            self._in_deg = work_in_deg
            self._version += 1

        return GraphApplyResult(
            applied=bool(applied_ops),
            new_version=self._version,
            applied_ops=tuple(applied_ops),
            rejected_ops=tuple(rejected_ops),
            degree_deltas=degree_deltas,
        )

    def digest(self) -> str:
        """Compute canonical SHA-256 hex digest over immutable base + overlay state."""
        return _compute_graph_digest(
            layer_id=self._layer_id,
            directed=self._directed,
            version=self._version,
            default_weight_bp=self._default_weight_bp,
            node_ids=self._node_ids,
            base_digest=self._base_digest,
            added_edges=self._added_edges,
            removed_edges=self._removed_edges,
            edge_weights=self._edge_weights,
        )

    def to_snapshot_dict(self) -> dict[str, Any]:
        """Serialize overlay state into a deterministic, JSON-safe snapshot dict."""
        return {
            "layer_id": self._layer_id,
            "directed": self._directed,
            "version": self._version,
            "default_weight_bp": self._default_weight_bp,
            "node_ids": list(self._node_ids),
            "base_node_order": list(self._base_node_order),
            "base_digest": self._base_digest,
            "added_edges": [[u, v] for u, v in sorted(self._added_edges)],
            "removed_edges": [[u, v] for u, v in sorted(self._removed_edges)],
            "edge_weights": [
                [u, v, self._edge_weights[(u, v)]] for u, v in sorted(self._edge_weights)
            ],
            "effective_edges": [[u, v] for u, v in self.edges()],
            "digest": self.digest(),
        }

    @classmethod
    def from_snapshot_dict(
        cls,
        data: Mapping[str, Any],
        *,
        base_layer: GraphLayer | None = None,
    ) -> GraphOverlay:
        """Reconstruct a `GraphOverlay` deterministically from `to_snapshot_dict()`.

        When `base_layer` is supplied, its digest is verified against `data["base_digest"]`
        and only the overlay diff (`added_edges`, `removed_edges`, `edge_weights`) is
        restored on top of the immutable CSR base. When `base_layer` is None, the
        overlay is reconstructed from `effective_edges` (or `added_edges`) directly.
        """
        layer_id = str(data["layer_id"])
        directed = bool(data["directed"])
        version = _assert_strict_int(data["version"], "snapshot.version")
        default_weight_bp = _clamp_bp(int(data.get("default_weight_bp", 5_000)))
        node_ids = tuple(sorted(str(n) for n in data["node_ids"]))
        raw_base_order = data.get("base_node_order")
        base_node_order = (
            tuple(str(n) for n in raw_base_order)
            if isinstance(raw_base_order, Sequence) and raw_base_order
            else node_ids
        )

        weights_map: dict[tuple[str, str], int] = {}
        for item in data.get("edge_weights", ()):
            u, v, w = str(item[0]), str(item[1]), _clamp_bp(int(item[2]))
            weights_map[canonical_edge(u, v, directed=directed)] = w

        if base_layer is not None:
            expected_base_digest = str(data.get("base_digest", ""))
            base_edges, base_weights, actual_base_digest = _base_edges_from_layer(
                base_layer, base_node_order, directed
            )
            if expected_base_digest and expected_base_digest != actual_base_digest:
                raise ValueError(
                    f"Base layer digest mismatch: snapshot expects {expected_base_digest!r}, "
                    f"got {actual_base_digest!r}"
                )
            added = frozenset(
                canonical_edge(str(u), str(v), directed=directed)
                for u, v in data.get("added_edges", ())
            )
            removed = frozenset(
                canonical_edge(str(u), str(v), directed=directed)
                for u, v in data.get("removed_edges", ())
            )
            return cls._from_internal(
                layer_id=layer_id,
                directed=directed,
                version=version,
                default_weight_bp=default_weight_bp,
                node_ids=node_ids,
                base_layer=base_layer,
                base_edges=base_edges,
                base_weights=base_weights,
                base_digest=actual_base_digest,
                added_edges=added,
                removed_edges=removed,
                edge_weights=weights_map,
                base_node_order=base_node_order,
            )

        # Standalone reconstruction without a CSR base_layer.
        raw_effective = data.get("effective_edges", data.get("added_edges", ()))
        added = frozenset(
            canonical_edge(str(u), str(v), directed=directed)
            for u, v in raw_effective
        )
        return cls._from_internal(
            layer_id=layer_id,
            directed=directed,
            version=version,
            default_weight_bp=default_weight_bp,
            node_ids=node_ids,
            base_layer=None,
            base_edges=frozenset(),
            base_weights=MappingProxyType({}),
            base_digest="empty_base",
            added_edges=added,
            removed_edges=frozenset(),
            edge_weights=weights_map,
        )


# Explicit public alias matching audit and API documentation.
MutableGraphOverlay = GraphOverlay
