"""K11: Atomic Dynamic Network Rewiring Kernel (`std.network.rewire@1`).

Pure, deterministic, permutation-invariant graph mutation kernel operating over
read-only `FrozenGraphView` projections and staging atomic `GraphDelta` updates.

Supported intents:
- `ADD_EDGE`:    add edge `(u, v)` with optional `weight_bp`
- `REMOVE_EDGE`: remove edge `(u, v)`
- `SWAP_EDGE`:   atomically remove `(u, old_v)` and add `(u, new_v)` (full rollback if either fails)
- `PATCH_EDGE`:  update integer `weight_bp` of an existing edge `(u, v)`
- `REWIRE_REQUEST`: homophily-driven deterministic rewiring using integer basis-point
  attribute similarity (`similarity_threshold_bp`, `max_degree`, `allow_self_loops=False`)

Enforced batch invariants (Audit §8.3 & §11.3):
- Strictly permutation-invariant resolution via canonical addressed BLAKE2b tie-breaking.
- Enforces post-commit degree bounds `0 <= d_t(v) + Delta_d(v) <= d_max(v)` across ALL
  endpoints simultaneously (eliminating concurrent target-slot race conditions).
- Undirected symmetry, duplicate-edge prevention, self-loop rejection, and atomic swaps.
- Emits typed `Mutation(op="Insert"|"Retire"|"Patch", target_kind="graph_edge", ...)` records.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from societyir.experiment.random_streams import AddressedRNG
from societyir.kernels.protocol import FrozenView, ResourceEnvelope, assert_int
from societyir.schema.types import (
    Certificate,
    Fact,
    Intent,
    KernelProperties,
    Mutation,
    Outcome,
    ResolutionPlan,
    StalenessClass,
)
from societyir.semantics.graph_delta import (
    EdgeOp,
    FrozenGraphView,
    GraphDelta,
    GraphOverlay,
    canonical_edge,
)

__all__ = [
    "NetworkRewireKernel",
]


@dataclass(frozen=True)
class _ParsedRewireIntent:
    intent: Intent
    action: str  # "ADD_EDGE" | "REMOVE_EDGE" | "SWAP_EDGE" | "PATCH_EDGE" | "REWIRE_REQUEST"
    u: str
    v: str | None
    old_v: str | None
    weight_bp: int | None
    candidates: tuple[str, ...]
    priority_u64: int


def _resolve_graph_view(
    view: FrozenView,
    layer_id: str,
    params: Mapping[str, Any],
) -> FrozenGraphView:
    """Resolve read-only `FrozenGraphView` from `view.extra` or fallback snapshots."""
    graph_views = view.extra.get("graph_views")
    if isinstance(graph_views, Mapping) and layer_id in graph_views:
        candidate = graph_views[layer_id]
        if isinstance(candidate, FrozenGraphView):
            return candidate
        if isinstance(candidate, GraphOverlay):
            return candidate.frozen_view()

    # Fallback: explicit snapshot dictionary in public_state, extra, or params.
    snap = (
        view.public_state.get(f"graph_snapshot:{layer_id}")
        or view.extra.get(f"graph_snapshot:{layer_id}")
        or view.extra.get("graph_snapshot")
        or params.get("initial_graph")
    )
    if isinstance(snap, FrozenGraphView):
        return snap
    if isinstance(snap, GraphOverlay):
        return snap.frozen_view()
    if isinstance(snap, Mapping):
        if "version" in snap and "node_ids" in snap:
            return GraphOverlay.from_snapshot_dict(snap).frozen_view()
        node_ids = tuple(str(n) for n in snap.get("node_ids", ()))
        if not node_ids and view.agent_attrs:
            node_ids = tuple(sorted(str(k) for k in view.agent_attrs.keys()))
        directed = bool(snap.get("directed", params.get("directed", False)))
        raw_edges = snap.get("edges", ())
        init_edges = []
        for item in raw_edges:
            if len(item) >= 3:
                init_edges.append((str(item[0]), str(item[1]), int(item[2])))
            else:
                init_edges.append((str(item[0]), str(item[1])))
        return GraphOverlay(
            layer_id=layer_id,
            node_ids=node_ids,
            directed=directed,
            default_weight_bp=int(snap.get("default_weight_bp", params.get("default_weight_bp", 5_000))),
            initial_edges=init_edges,
        ).frozen_view()

    # Minimal empty graph over known agents if no snapshot provided.
    node_ids = tuple(sorted(str(k) for k in view.agent_attrs.keys()))
    directed = bool(params.get("directed", False))
    return GraphOverlay(
        layer_id=layer_id,
        node_ids=node_ids,
        directed=directed,
        default_weight_bp=int(params.get("default_weight_bp", 5_000)),
    ).frozen_view()


def _integer_similarity_bp(
    view: FrozenView,
    u: str,
    v: str,
    attr_key: str,
    attr_range_bp: int,
) -> int:
    """Compute exact integer attribute similarity in `[0, 10000]` basis points."""
    attrs_u = view.agent_attrs.get(u, {})
    attrs_v = view.agent_attrs.get(v, {})
    raw_u = attrs_u.get(attr_key, 0) if isinstance(attrs_u, Mapping) else 0
    raw_v = attrs_v.get(attr_key, 0) if isinstance(attrs_v, Mapping) else 0
    val_u = raw_u if type(raw_u) is int else 0
    val_v = raw_v if type(raw_v) is int else 0
    dist = abs(val_u - val_v)
    sim = 10_000 - (dist * 10_000) // attr_range_bp
    if sim < 0:
        return 0
    if sim > 10_000:
        return 10_000
    return sim


def _same_group(
    view: FrozenView,
    u: str,
    v: str,
    group_field: str,
    attr_key: str,
    attr_range_bp: int,
    similarity_threshold_bp: int,
) -> bool:
    """Determine whether nodes `u` and `v` belong to the same group (categorical or integer similarity)."""
    attrs_u = view.agent_attrs.get(u, {})
    attrs_v = view.agent_attrs.get(v, {})
    if isinstance(attrs_u, Mapping) and isinstance(attrs_v, Mapping):
        candidate_keys = (
            (group_field, "group", "group_id") if group_field == "role" else (group_field,)
        )
        for key in candidate_keys:
            gu = attrs_u.get(key)
            gv = attrs_v.get(key)
            if gu is not None and gv is not None:
                return bool(gu == gv)
    return _integer_similarity_bp(view, u, v, attr_key, attr_range_bp) >= similarity_threshold_bp


def _same_group_share_bp(
    graph: FrozenGraphView | GraphOverlay,
    view: FrozenView,
    u: str,
    group_field: str,
    attr_key: str,
    attr_range_bp: int,
    similarity_threshold_bp: int,
) -> int:
    """Return exact integer basis-point share `[0, 10000]` of same-group neighbors of `u`."""
    nbrs = graph.neighbors(u)
    if not nbrs:
        return 0
    same_cnt = sum(
        1
        for nbr in nbrs
        if _same_group(view, u, nbr, group_field, attr_key, attr_range_bp, similarity_threshold_bp)
    )
    return (same_cnt * 10_000) // len(nbrs)


def _node_cap(max_degree: int | Mapping[str, int] | None, node_id: str) -> int | None:
    if max_degree is None:
        return None
    if isinstance(max_degree, Mapping):
        val = max_degree.get(node_id)
        return None if val is None else assert_int(val, f"max_degree[{node_id!r}]")
    return assert_int(max_degree, "max_degree")


class NetworkRewireKernel:
    """K11: Atomic Dynamic Network Rewiring Kernel (`std.network.rewire@1`)."""

    KERNEL_ID = "std.network.rewire@1"

    def properties(self) -> KernelProperties:
        return KernelProperties(
            kernel_id=self.KERNEL_ID,
            input_semantics="multiset",
            deterministic=True,
            permutation_invariant=True,
            partitionable_by=("layer_id",),
            resource_scope=("graph.edges",),
            staleness_class=StalenessClass.STRICT_LOGICAL_BATCH,
            complexity="O(M log M)",
            tie_break="addressed_blake2b_then_intent_id",
        )

    def resolve(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        layer_id = str(params.get("layer_id", params.get("_group_key", "social")))
        allow_self_loops = bool(params.get("allow_self_loops", False))
        allow_third_party = bool(params.get("allow_third_party_rewire", False))
        raw_max_degree = params.get("max_degree")
        max_degree: int | Mapping[str, int] | None = raw_max_degree
        if isinstance(max_degree, int) and not isinstance(max_degree, bool):
            if max_degree < 0:
                raise ValueError(f"max_degree must be >= 0, got {max_degree}")
        elif isinstance(max_degree, Mapping):
            for k, v in max_degree.items():
                if v is not None:
                    assert_int(v, f"max_degree[{k!r}]")
                    if v < 0:
                        raise ValueError(f"max_degree[{k!r}] must be >= 0, got {v}")
        elif max_degree is not None:
            raise TypeError(f"max_degree must be int, Mapping, or None, got {type(max_degree).__name__}")

        max_in_degree = params.get("max_in_degree")
        enforce_in_degree = bool(params.get("enforce_in_degree_with_max_degree", True))

        similarity_threshold_bp = assert_int(
            params.get("similarity_threshold_bp", 5_000), "similarity_threshold_bp"
        )
        attr_key = str(params.get("attr_key", "belief_bp"))
        attr_range_bp = assert_int(params.get("attr_range_bp", 20_000), "attr_range_bp")
        if attr_range_bp <= 0:
            raise ValueError(f"attr_range_bp must be > 0, got {attr_range_bp}")
        drop_without_replacement = bool(params.get("drop_without_replacement", False))

        enforce_tolerance_guard = bool(params.get("enforce_tolerance_guard", False))
        raw_tol = params.get("tolerance_bp", params.get("min_same_role_share_bp"))
        if raw_tol is not None:
            tolerance_bp = assert_int(raw_tol, "tolerance_bp")
            if tolerance_bp < 0 or tolerance_bp > 10_000:
                raise ValueError(f"tolerance_bp must be in [0, 10000], got {tolerance_bp}")
        else:
            tolerance_bp = max(0, min(10_000, similarity_threshold_bp))
        group_field = str(params.get("group_field", "role"))

        # Obtain read-only FrozenGraphView and build a detached working overlay for pure staging.
        base_view = _resolve_graph_view(view, layer_id, params)
        directed = base_view.directed
        working = base_view.to_overlay()
        initial_digest = base_view.digest()

        # Canonicalize input intents by intent_id for strict permutation invariance.
        ordered_intents = sorted(intents, key=lambda x: x.intent_id)
        outcomes_by_id: dict[str, Outcome] = {}

        remove_queue: list[_ParsedRewireIntent] = []
        patch_queue: list[_ParsedRewireIntent] = []
        add_swap_queue: list[_ParsedRewireIntent] = []

        for intent in ordered_intents:
            payload = intent.payload
            intent_layer = str(payload.get("layer_id", layer_id))
            if intent_layer != layer_id:
                outcomes_by_id[intent.intent_id] = Outcome(
                    intent_id=intent.intent_id,
                    agent_id=intent.agent_id,
                    status="REJECTED",
                    filled_qty=0,
                    details={"reason": "layer_mismatch", "layer_id": intent_layer, "expected": layer_id},
                )
                continue

            if not resources.allows_account(intent.agent_id):
                outcomes_by_id[intent.intent_id] = Outcome(
                    intent_id=intent.intent_id,
                    agent_id=intent.agent_id,
                    status="REJECTED",
                    filled_qty=0,
                    details={"reason": "account_not_allowed", "layer_id": layer_id},
                )
                continue

            action = str(payload.get("action", intent.intent_type)).upper()
            u = str(payload.get("u", payload.get("source", intent.agent_id)))
            if not allow_third_party and u != intent.agent_id:
                outcomes_by_id[intent.intent_id] = Outcome(
                    intent_id=intent.intent_id,
                    agent_id=intent.agent_id,
                    status="REJECTED",
                    filled_qty=0,
                    details={"reason": "unauthorized_endpoint", "u": u, "agent_id": intent.agent_id},
                )
                continue

            raw_weight = payload.get("weight_bp")
            weight_bp: int | None = None
            if raw_weight is not None:
                if type(raw_weight) is not int or raw_weight < 0 or raw_weight > 10_000:
                    outcomes_by_id[intent.intent_id] = Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status="REJECTED",
                        filled_qty=0,
                        details={"reason": "invalid_weight_bp", "layer_id": layer_id},
                    )
                    continue
                weight_bp = raw_weight

            prio_u64 = rng.u64("k11_rewire_prio", view.tick, layer_id, intent.agent_id, intent.intent_id)

            if action == "ADD_EDGE":
                raw_v = payload.get("v", payload.get("target", payload.get("target_id")))
                if not isinstance(raw_v, str) or not raw_v:
                    outcomes_by_id[intent.intent_id] = Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status="REJECTED",
                        filled_qty=0,
                        details={"reason": "missing_target_node", "layer_id": layer_id},
                    )
                    continue
                add_swap_queue.append(
                    _ParsedRewireIntent(
                        intent=intent,
                        action=action,
                        u=u,
                        v=raw_v,
                        old_v=None,
                        weight_bp=weight_bp,
                        candidates=(),
                        priority_u64=prio_u64,
                    )
                )
            elif action == "REMOVE_EDGE":
                raw_v = payload.get("v", payload.get("target", payload.get("target_id")))
                if not isinstance(raw_v, str) or not raw_v:
                    outcomes_by_id[intent.intent_id] = Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status="REJECTED",
                        filled_qty=0,
                        details={"reason": "missing_target_node", "layer_id": layer_id},
                    )
                    continue
                remove_queue.append(
                    _ParsedRewireIntent(
                        intent=intent,
                        action=action,
                        u=u,
                        v=raw_v,
                        old_v=None,
                        weight_bp=None,
                        candidates=(),
                        priority_u64=prio_u64,
                    )
                )
            elif action == "SWAP_EDGE":
                raw_old = payload.get("old_v", payload.get("remove_v", payload.get("drop_target")))
                raw_new = payload.get("new_v", payload.get("add_v", payload.get("add_target", payload.get("v"))))
                if not isinstance(raw_old, str) or not raw_old or not isinstance(raw_new, str) or not raw_new:
                    outcomes_by_id[intent.intent_id] = Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status="REJECTED",
                        filled_qty=0,
                        details={"reason": "missing_swap_endpoints", "layer_id": layer_id},
                    )
                    continue
                add_swap_queue.append(
                    _ParsedRewireIntent(
                        intent=intent,
                        action=action,
                        u=u,
                        v=raw_new,
                        old_v=raw_old,
                        weight_bp=weight_bp,
                        candidates=(),
                        priority_u64=prio_u64,
                    )
                )
            elif action == "PATCH_EDGE":
                raw_v = payload.get("v", payload.get("target", payload.get("target_id")))
                if not isinstance(raw_v, str) or not raw_v or weight_bp is None:
                    outcomes_by_id[intent.intent_id] = Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status="REJECTED",
                        filled_qty=0,
                        details={"reason": "invalid_patch_edge_payload", "layer_id": layer_id},
                    )
                    continue
                patch_queue.append(
                    _ParsedRewireIntent(
                        intent=intent,
                        action=action,
                        u=u,
                        v=raw_v,
                        old_v=None,
                        weight_bp=weight_bp,
                        candidates=(),
                        priority_u64=prio_u64,
                    )
                )
            elif action == "REWIRE_REQUEST":
                raw_cands = payload.get("candidates")
                if isinstance(raw_cands, (list, tuple)):
                    cands = tuple(sorted({str(c) for c in raw_cands}))
                else:
                    cands = ()
                add_swap_queue.append(
                    _ParsedRewireIntent(
                        intent=intent,
                        action=action,
                        u=u,
                        v=None,
                        old_v=None,
                        weight_bp=weight_bp,
                        candidates=cands,
                        priority_u64=prio_u64,
                    )
                )
            else:
                outcomes_by_id[intent.intent_id] = Outcome(
                    intent_id=intent.intent_id,
                    agent_id=intent.agent_id,
                    status="REJECTED",
                    filled_qty=0,
                    details={"reason": f"unknown_rewire_action:{action}", "layer_id": layer_id},
                )

        mutations: list[Mutation] = []
        accepted_edge_ops: list[EdgeOp] = []
        committed_adds = 0
        committed_removes = 0
        committed_swaps = 0
        committed_patches = 0
        rejected_count = 0
        touched_nodes: set[str] = set()
        atomic_swaps_ok = True

        def _edge_target_id(u: str, v: str) -> str:
            a, b = canonical_edge(u, v, directed=directed)
            sep = "->" if directed else "--"
            return f"{layer_id}:{a}{sep}{b}"

        def _stage_and_record(
            item: _ParsedRewireIntent,
            edge_op: EdgeOp,
        ) -> bool:
            nonlocal committed_adds, committed_removes, committed_swaps, committed_patches, rejected_count
            res = working.apply_delta(
                GraphDelta(layer_id=layer_id, ops=(edge_op,)),
                directed=directed,
                allow_self_loops=allow_self_loops,
                max_degree=max_degree,
                max_in_degree=max_in_degree,
                enforce_in_degree_with_max_degree=enforce_in_degree,
            )
            if not res.applied:
                reason = res.rejected_ops[0][1] if res.rejected_ops else "delta_rejected"
                rejected_count += 1
                outcomes_by_id[item.intent.intent_id] = Outcome(
                    intent_id=item.intent.intent_id,
                    agent_id=item.intent.agent_id,
                    status="REJECTED",
                    filled_qty=0,
                    details={
                        "reason": reason,
                        "action": item.action,
                        "layer_id": layer_id,
                        "u": edge_op.u,
                        "v": edge_op.v,
                        "old_v": edge_op.old_v,
                    },
                )
                return False

            accepted_edge_ops.append(edge_op)
            if edge_op.op == "ADD":
                committed_adds += 1
                touched_nodes.update((edge_op.u, edge_op.v))
                w_eff = working.edge_weight(edge_op.u, edge_op.v)
                mutations.append(
                    Mutation(
                        op="Insert",
                        target_kind="graph_edge",
                        target_id=_edge_target_id(edge_op.u, edge_op.v),
                        field="edge",
                        value={
                            "layer_id": layer_id,
                            "u": edge_op.u,
                            "v": edge_op.v,
                            "directed": directed,
                            "weight_bp": w_eff,
                        },
                        metadata={"layer_id": layer_id, "intent_id": item.intent.intent_id},
                    )
                )
                outcomes_by_id[item.intent.intent_id] = Outcome(
                    intent_id=item.intent.intent_id,
                    agent_id=item.intent.agent_id,
                    status="APPLIED",
                    filled_qty=1,
                    details={
                        "action": item.action,
                        "op": "ADD",
                        "layer_id": layer_id,
                        "u": edge_op.u,
                        "v": edge_op.v,
                        "weight_bp": w_eff,
                    },
                )
            elif edge_op.op == "REMOVE":
                committed_removes += 1
                touched_nodes.update((edge_op.u, edge_op.v))
                mutations.append(
                    Mutation(
                        op="Retire",
                        target_kind="graph_edge",
                        target_id=_edge_target_id(edge_op.u, edge_op.v),
                        field="edge",
                        value={
                            "layer_id": layer_id,
                            "u": edge_op.u,
                            "v": edge_op.v,
                            "directed": directed,
                        },
                        metadata={"layer_id": layer_id, "intent_id": item.intent.intent_id},
                    )
                )
                outcomes_by_id[item.intent.intent_id] = Outcome(
                    intent_id=item.intent.intent_id,
                    agent_id=item.intent.agent_id,
                    status="APPLIED",
                    filled_qty=1,
                    details={
                        "action": item.action,
                        "op": "REMOVE",
                        "layer_id": layer_id,
                        "u": edge_op.u,
                        "v": edge_op.v,
                    },
                )
            elif edge_op.op == "SWAP":
                assert edge_op.old_v is not None
                committed_swaps += 1
                touched_nodes.update((edge_op.u, edge_op.old_v, edge_op.v))
                w_eff = working.edge_weight(edge_op.u, edge_op.v)
                mutations.append(
                    Mutation(
                        op="Retire",
                        target_kind="graph_edge",
                        target_id=_edge_target_id(edge_op.u, edge_op.old_v),
                        field="edge",
                        value={
                            "layer_id": layer_id,
                            "u": edge_op.u,
                            "v": edge_op.old_v,
                            "directed": directed,
                        },
                        metadata={
                            "layer_id": layer_id,
                            "intent_id": item.intent.intent_id,
                            "swap_group": item.intent.intent_id,
                            "atomic_swap": True,
                        },
                    )
                )
                mutations.append(
                    Mutation(
                        op="Insert",
                        target_kind="graph_edge",
                        target_id=_edge_target_id(edge_op.u, edge_op.v),
                        field="edge",
                        value={
                            "layer_id": layer_id,
                            "u": edge_op.u,
                            "v": edge_op.v,
                            "directed": directed,
                            "weight_bp": w_eff,
                        },
                        metadata={
                            "layer_id": layer_id,
                            "intent_id": item.intent.intent_id,
                            "swap_group": item.intent.intent_id,
                            "atomic_swap": True,
                        },
                    )
                )
                outcomes_by_id[item.intent.intent_id] = Outcome(
                    intent_id=item.intent.intent_id,
                    agent_id=item.intent.agent_id,
                    status="APPLIED",
                    filled_qty=1,
                    details={
                        "action": item.action,
                        "op": "SWAP",
                        "layer_id": layer_id,
                        "u": edge_op.u,
                        "old_v": edge_op.old_v,
                        "new_v": edge_op.v,
                        "weight_bp": w_eff,
                    },
                )
            elif edge_op.op == "PATCH_WEIGHT":
                committed_patches += 1
                touched_nodes.update((edge_op.u, edge_op.v))
                mutations.append(
                    Mutation(
                        op="Patch",
                        target_kind="graph_edge",
                        target_id=_edge_target_id(edge_op.u, edge_op.v),
                        field="weight_bp",
                        value=edge_op.weight_bp,
                        metadata={
                            "layer_id": layer_id,
                            "u": edge_op.u,
                            "v": edge_op.v,
                            "directed": directed,
                            "intent_id": item.intent.intent_id,
                        },
                    )
                )
                outcomes_by_id[item.intent.intent_id] = Outcome(
                    intent_id=item.intent.intent_id,
                    agent_id=item.intent.agent_id,
                    status="APPLIED",
                    filled_qty=1,
                    details={
                        "action": item.action,
                        "op": "PATCH_WEIGHT",
                        "layer_id": layer_id,
                        "u": edge_op.u,
                        "v": edge_op.v,
                        "weight_bp": edge_op.weight_bp,
                    },
                )
            return True

        # Phase A: Deterministic canonical removals first (frees slots cleanly & permutation-invariantly).
        remove_queue.sort(key=lambda r: (r.u, r.v or "", r.intent.intent_id))
        for item in remove_queue:
            assert item.v is not None
            _stage_and_record(
                item,
                EdgeOp(op="REMOVE", u=item.u, v=item.v, op_id=item.intent.intent_id),
            )

        # Phase B: Deterministic addressed-RNG priority for ADD_EDGE, SWAP_EDGE, and REWIRE_REQUEST.
        add_swap_queue.sort(key=lambda r: (r.priority_u64, r.intent.agent_id, r.intent.intent_id))
        all_nodes = working.node_ids()
        def _trusted_tolerance_bp(node_id: str) -> int:
            """Read tolerance_bp strictly from authoritative agent_attrs or trusted institution params."""
            attrs_u = view.agent_attrs.get(node_id, {})
            raw_attr_tol: Any = None
            if isinstance(attrs_u, Mapping):
                if "tolerance_bp" in attrs_u and attrs_u["tolerance_bp"] is not None:
                    raw_attr_tol = attrs_u["tolerance_bp"]
                elif "min_same_role_share_bp" in attrs_u and attrs_u["min_same_role_share_bp"] is not None:
                    raw_attr_tol = attrs_u["min_same_role_share_bp"]
            if raw_attr_tol is not None:
                if type(raw_attr_tol) is not int or raw_attr_tol < 0 or raw_attr_tol > 10_000:
                    raise ValueError(
                        f"authoritative tolerance_bp for '{node_id}' must be int in [0, 10000], got {raw_attr_tol!r}"
                    )
                return raw_attr_tol
            return tolerance_bp

        for item in add_swap_queue:
            if item.action == "ADD_EDGE":
                assert item.v is not None
                _stage_and_record(
                    item,
                    EdgeOp(
                        op="ADD",
                        u=item.u,
                        v=item.v,
                        weight_bp=item.weight_bp,
                        op_id=item.intent.intent_id,
                    ),
                )
            elif item.action == "SWAP_EDGE":
                assert item.old_v is not None and item.v is not None
                if enforce_tolerance_guard and base_view.has_node(item.u) and working.degree(item.u) > 0:
                    req_tol = _trusted_tolerance_bp(item.u)
                    live_share_bp = _same_group_share_bp(
                        working,
                        view,
                        item.u,
                        group_field,
                        attr_key,
                        attr_range_bp,
                        similarity_threshold_bp,
                    )
                    if live_share_bp >= req_tol:
                        outcomes_by_id[item.intent.intent_id] = Outcome(
                            intent_id=item.intent.intent_id,
                            agent_id=item.intent.agent_id,
                            status="SATISFIED_NO_REWIRE",
                            filled_qty=0,
                            details={
                                "action": item.action,
                                "layer_id": layer_id,
                                "u": item.u,
                                "same_group_share_bp": live_share_bp,
                                "tolerance_bp": req_tol,
                            },
                        )
                        continue
                had_old_before = working.has_edge(item.u, item.old_v)
                applied = _stage_and_record(
                    item,
                    EdgeOp(
                        op="SWAP",
                        u=item.u,
                        v=item.v,
                        old_v=item.old_v,
                        weight_bp=item.weight_bp,
                        op_id=item.intent.intent_id,
                    ),
                )
                if not applied and had_old_before and not working.has_edge(item.u, item.old_v):
                    atomic_swaps_ok = False
            elif item.action == "REWIRE_REQUEST":
                if not base_view.has_node(item.u):
                    rejected_count += 1
                    outcomes_by_id[item.intent.intent_id] = Outcome(
                        intent_id=item.intent.intent_id,
                        agent_id=item.intent.agent_id,
                        status="REJECTED",
                        filled_qty=0,
                        details={"reason": "unknown_node", "u": item.u, "layer_id": layer_id},
                    )
                    continue

                req_threshold = item.intent.payload.get("similarity_threshold_bp", similarity_threshold_bp)
                if type(req_threshold) is not int:
                    req_threshold = similarity_threshold_bp

                curr_nbrs = working.neighbors(item.u)
                if enforce_tolerance_guard:
                    req_tol = _trusted_tolerance_bp(item.u)
                    live_share_bp = _same_group_share_bp(
                        working,
                        view,
                        item.u,
                        group_field,
                        attr_key,
                        attr_range_bp,
                        similarity_threshold_bp,
                    )
                    if curr_nbrs and live_share_bp >= req_tol:
                        outcomes_by_id[item.intent.intent_id] = Outcome(
                            intent_id=item.intent.intent_id,
                            agent_id=item.intent.agent_id,
                            status="SATISFIED_NO_REWIRE",
                            filled_qty=0,
                            details={
                                "action": item.action,
                                "layer_id": layer_id,
                                "u": item.u,
                                "same_group_share_bp": live_share_bp,
                                "tolerance_bp": req_tol,
                            },
                        )
                        continue

                # Find lowest-similarity (or out-group under tolerance guard) existing neighbor to sever.
                drop_candidates: list[tuple[int, int, str]] = []
                for nbr in curr_nbrs:
                    sim = _integer_similarity_bp(view, item.u, nbr, attr_key, attr_range_bp)
                    if enforce_tolerance_guard:
                        is_drop = not _same_group(
                            view, item.u, nbr, group_field, attr_key, attr_range_bp, req_threshold
                        )
                    else:
                        is_drop = sim < req_threshold
                    if is_drop:
                        tie = rng.u64("k11_drop_tie", view.tick, layer_id, item.u, nbr)
                        drop_candidates.append((sim, tie, nbr))
                drop_candidates.sort()
                chosen_drop = drop_candidates[0][2] if drop_candidates else None

                # Find highest-similarity (or same-group under tolerance guard) non-neighbor within max_degree.
                pool = item.candidates if item.candidates else all_nodes
                add_candidates: list[tuple[int, int, str]] = []
                for cand in pool:
                    if not allow_self_loops and cand == item.u:
                        continue
                    if not base_view.has_node(cand):
                        continue
                    if working.has_edge(item.u, cand):
                        continue
                    # Check target capacity before proposing so homophily picks a feasible neighbor.
                    cand_cap = (
                        _node_cap(max_in_degree if (directed and max_in_degree is not None) else max_degree, cand)
                        if (not directed or enforce_in_degree or max_in_degree is not None)
                        else None
                    )
                    cand_deg = working.in_degree(cand) if directed else working.degree(cand)
                    if cand_cap is not None and cand_deg >= cand_cap:
                        continue
                    sim = _integer_similarity_bp(view, item.u, cand, attr_key, attr_range_bp)
                    if enforce_tolerance_guard:
                        is_add = _same_group(
                            view, item.u, cand, group_field, attr_key, attr_range_bp, req_threshold
                        )
                    else:
                        is_add = sim >= req_threshold
                    if is_add:
                        tie = rng.u64("k11_add_tie", view.tick, layer_id, item.u, cand)
                        add_candidates.append((-sim, tie, cand))
                add_candidates.sort()
                chosen_add = add_candidates[0][2] if add_candidates else None

                if chosen_drop is not None and chosen_add is not None:
                    _stage_and_record(
                        item,
                        EdgeOp(
                            op="SWAP",
                            u=item.u,
                            v=chosen_add,
                            old_v=chosen_drop,
                            weight_bp=item.weight_bp,
                            op_id=item.intent.intent_id,
                        ),
                    )
                elif chosen_drop is None and chosen_add is not None:
                    u_cap = _node_cap(max_degree, item.u)
                    if u_cap is None or working.degree(item.u) < u_cap:
                        _stage_and_record(
                            item,
                            EdgeOp(
                                op="ADD",
                                u=item.u,
                                v=chosen_add,
                                weight_bp=item.weight_bp,
                                op_id=item.intent.intent_id,
                            ),
                        )
                    else:
                        outcomes_by_id[item.intent.intent_id] = Outcome(
                            intent_id=item.intent.intent_id,
                            agent_id=item.intent.agent_id,
                            status="NOOP",
                            filled_qty=0,
                            details={"reason": "at_max_degree_and_satisfied", "layer_id": layer_id},
                        )
                elif chosen_drop is not None and drop_without_replacement:
                    _stage_and_record(
                        item,
                        EdgeOp(
                            op="REMOVE",
                            u=item.u,
                            v=chosen_drop,
                            op_id=item.intent.intent_id,
                        ),
                    )
                else:
                    outcomes_by_id[item.intent.intent_id] = Outcome(
                        intent_id=item.intent.intent_id,
                        agent_id=item.intent.agent_id,
                        status="NOOP",
                        filled_qty=0,
                        details={"reason": "no_qualifying_rewire_target", "layer_id": layer_id},
                    )

        # Phase C: Canonical weight patches.
        patch_queue.sort(key=lambda r: (r.u, r.v or "", r.intent.intent_id))
        for item in patch_queue:
            assert item.v is not None and item.weight_bp is not None
            _stage_and_record(
                item,
                EdgeOp(
                    op="PATCH_WEIGHT",
                    u=item.u,
                    v=item.v,
                    weight_bp=item.weight_bp,
                    op_id=item.intent.intent_id,
                ),
            )

        # Verify and commit all accepted ops as a single atomic batch delta so that
        # final_view.version == base_view.version + (1 if accepted_edge_ops else 0),
        # matching ReferenceEngine single-batch commit digests bit-for-bit.
        batch_verified = True
        if accepted_edge_ops:
            batch_overlay = base_view.to_overlay()
            batch_res = batch_overlay.apply_delta(
                GraphDelta(layer_id=layer_id, ops=tuple(accepted_edge_ops)),
                directed=directed,
                allow_self_loops=allow_self_loops,
                max_degree=max_degree,
                max_in_degree=max_in_degree,
                enforce_in_degree_with_max_degree=enforce_in_degree,
                atomic_batch=True,
            )
            batch_verified = batch_res.applied and not batch_res.rejected_ops
            final_view = batch_overlay.frozen_view()
        else:
            final_view = base_view
        final_digest = final_view.digest()

        # Public state digest & max_node_degree tracking mutations.
        max_node_deg = max(
            (final_view.degree(nid) for nid in final_view.node_ids()),
            default=0,
        )
        mutations.append(
            Mutation(
                op="Patch",
                target_kind="public",
                target_id=layer_id,
                field=f"graph_digest:{layer_id}",
                value=final_digest,
                metadata={
                    "layer_id": layer_id,
                    "previous_digest": initial_digest,
                    "edge_count": final_view.edge_count(),
                },
            )
        )
        mutations.append(
            Mutation(
                op="Patch",
                target_kind="public",
                target_id=layer_id,
                field="max_node_degree",
                value=max_node_deg,
                metadata={"layer_id": layer_id},
            )
        )

        # Publish exact integer segregation index (mean same-group neighbor share across nodes with degree > 0).
        seg_shares: list[int] = []
        for nid in final_view.node_ids():
            if final_view.degree(nid) <= 0:
                continue
            seg_shares.append(
                _same_group_share_bp(
                    final_view,
                    view,
                    nid,
                    group_field,
                    attr_key,
                    attr_range_bp,
                    similarity_threshold_bp,
                )
            )
        segregation_index_bp = sum(seg_shares) // len(seg_shares) if seg_shares else 0
        mutations.append(
            Mutation(
                op="Patch",
                target_kind="public",
                target_id=layer_id,
                field=f"segregation_index_bp:{layer_id}",
                value=segregation_index_bp,
                metadata={"layer_id": layer_id, "nodes_with_degree": len(seg_shares)},
            )
        )

        # Batch-level post-commit invariant verification over ALL nodes.
        degree_bounds_ok = True
        for nid in final_view.node_ids():
            od = final_view.degree(nid)
            ind = final_view.in_degree(nid)
            if od < 0 or ind < 0:
                degree_bounds_ok = False
                break
            cap_out = _node_cap(max_degree, nid)
            if cap_out is not None and od > cap_out:
                degree_bounds_ok = False
                break
            if directed:
                in_cap_src = (
                    max_in_degree
                    if max_in_degree is not None
                    else (max_degree if enforce_in_degree else None)
                )
                cap_in = _node_cap(in_cap_src, nid)
                if cap_in is not None and ind > cap_in:
                    degree_bounds_ok = False
                    break
            else:
                if od != ind:
                    degree_bounds_ok = False
                    break

        no_self_loops_ok = True
        if not allow_self_loops:
            for u, v in final_view.edges():
                if u == v:
                    no_self_loops_ok = False
                    break

        symmetry_ok = True
        if not directed:
            for u, v in final_view.edges():
                if not (final_view.has_edge(u, v) and final_view.has_edge(v, u)):
                    symmetry_ok = False
                    break

        no_duplicates_ok = len(final_view.edges()) == len(set(final_view.edges()))
        outcomes = tuple(outcomes_by_id[i.intent_id] for i in ordered_intents)
        all_outcomes_present = len(outcomes) == len(intents)

        checks: list[str] = []
        if degree_bounds_ok:
            checks.append("post_commit_degree_bounds_verified")
        if no_self_loops_ok:
            checks.append("no_self_loops_verified")
        if symmetry_ok:
            checks.append("undirected_symmetry_verified")
        if no_duplicates_ok:
            checks.append("no_duplicate_edges_verified")
        if atomic_swaps_ok:
            checks.append("atomic_swaps_verified")
        if all_outcomes_present:
            checks.append("every_intent_has_outcome")

        facts = (
            Fact(
                fact_id=f"k11:{view.tick}:{layer_id}:rewired",
                schema="network.rewire.committed",
                payload={
                    "layer_id": layer_id,
                    "directed": directed,
                    "committed_adds": committed_adds,
                    "committed_removes": committed_removes,
                    "committed_swaps": committed_swaps,
                    "committed_patches": committed_patches,
                    "rejected_count": rejected_count,
                    "edge_count_before": base_view.edge_count(),
                    "edge_count_after": final_view.edge_count(),
                    "digest_before": initial_digest,
                    "digest_after": final_digest,
                },
                logical_time=(view.tick, 0, 0),
            ),
        )

        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=(
                batch_verified
                and degree_bounds_ok
                and no_self_loops_ok
                and symmetry_ok
                and no_duplicates_ok
                and atomic_swaps_ok
                and all_outcomes_present
            ),
            summary={
                "layer_id": layer_id,
                "committed_adds": committed_adds,
                "committed_removes": committed_removes,
                "committed_swaps": committed_swaps,
                "committed_patches": committed_patches,
                "rejected_count": rejected_count,
                "edge_count": final_view.edge_count(),
                "digest_after": final_digest,
            },
            checks=tuple(checks),
        )

        return ResolutionPlan(
            outcomes=outcomes,
            mutations=tuple(mutations),
            postings=(),
            events=(),
            facts=facts,
            certificate=cert,
        )
