"""O(E) Sparse Multiplex Generative Graphs and 5-Layer Exposure Funnel for SocietyIR v1.0.

Implements all 7 deterministic, shard-invariant generative graph primitives and
the 4 physical memory layouts from the SocietyIR specification, grounded in:
- Kivelä et al. (2014), *Multilayer networks*, J. Complex Networks.
- Batagelj & Brandes (2005), *Efficient generation of large random networks*, Phys. Rev. E 71.
- Holland, Laskey & Leinhardt (1983), *Stochastic blockmodels: First steps*, Social Networks.
- Chung & Lu (2002) & Miller & Hagberg (2011), *Efficient Generation of Networks with Given Expected Degrees*, WAW.
- Barabási & Albert (1999), *Emergence of Scaling in Random Networks*, Science.
- Watts & Strogatz (1998), *Collective dynamics of 'small-world' networks*, Nature.
- Simon (1971), Deffuant et al. (2000), Centola (2010), Bakshy et al. (2015) for the 5-Layer Exposure Funnel.
"""

from __future__ import annotations

import array
import ast
import hashlib
import heapq
import math
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

from societyir.experiment.random_streams import AddressedRNG, CounterStream


class GraphStorageMode(str, Enum):
    """Physical memory layout for a multiplex graph layer."""

    IMPLICIT_DESCRIPTOR = "IMPLICIT_DESCRIPTOR"
    GROUP_MAILBOX = "GROUP_MAILBOX"
    CSR_STATIC = "CSR_STATIC"
    EPHEMERAL_TICK = "EPHEMERAL_TICK"


def _clamp_bp(val: int, lo: int = 0, hi: int = 10_000) -> int:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _safe_eval_simple_predicate(expr: str, env: Mapping[str, Any]) -> bool:
    """Safely evaluate simple boolean predicates over agent attributes without `eval()`."""
    expr = expr.strip()
    if not expr or expr.lower() == "true":
        return True
    if expr.lower() == "false":
        return False
    tree = ast.parse(expr, mode="eval")

    def _eval_node(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return env.get(node.id)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            vals = [_eval_node(elt) for elt in node.elts]
            return set(vals) if isinstance(node, ast.Set) else tuple(vals)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not bool(_eval_node(node.operand))
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return all(bool(_eval_node(v)) for v in node.values)
            if isinstance(node.op, ast.Or):
                return any(bool(_eval_node(v)) for v in node.values)
        if isinstance(node, ast.Compare):
            left = _eval_node(node.left)
            for op, comp in zip(node.ops, node.comparators):
                right = _eval_node(comp)
                if isinstance(op, ast.Eq):
                    ok = left == right
                elif isinstance(op, ast.NotEq):
                    ok = left != right
                elif isinstance(op, ast.Lt):
                    ok = left < right
                elif isinstance(op, ast.LtE):
                    ok = left <= right
                elif isinstance(op, ast.Gt):
                    ok = left > right
                elif isinstance(op, ast.GtE):
                    ok = left >= right
                elif isinstance(op, ast.In):
                    ok = left in right
                elif isinstance(op, ast.NotIn):
                    ok = left not in right
                else:
                    raise ValueError(f"Unsupported comparison operator: {type(op).__name__}")
                if not ok:
                    return False
                left = right
            return True
        raise ValueError(f"Unsupported AST node in graph predicate: {type(node).__name__}")

    return bool(_eval_node(tree))


def _build_csr_from_rows(
    num_nodes: int,
    rows: list[list[int]],
    default_weight_bp: int,
    weights_rows: list[list[int]] | None = None,
    already_sorted: bool = False,
) -> tuple[array.array, array.array, array.array]:
    """Assemble compact CSR arrays `(indptr: uint32, indices: uint32, weights_bp: uint16)`."""
    indptr = array.array("I", [0]) * (num_nodes + 1)
    total_edges = 0
    if already_sorted and weights_rows is None:
        for u in range(num_nodes):
            total_edges += len(rows[u])
            indptr[u + 1] = total_edges
        indices = array.array("I")
        for u in range(num_nodes):
            if rows[u]:
                indices.extend(rows[u])
        w_clamped = _clamp_bp(default_weight_bp)
        weights_bp = array.array("H", [w_clamped]) * total_edges
        return indptr, indices, weights_bp

    indices = array.array("I")
    weights_bp = array.array("H")
    w_default = _clamp_bp(default_weight_bp)
    for u in range(num_nodes):
        row = rows[u]
        if not row:
            indptr[u + 1] = len(indices)
            continue
        if weights_rows is None:
            uniq = sorted(set(row)) if not already_sorted else row
            indices.extend(uniq)
            weights_bp.extend([w_default] * len(uniq))
        else:
            w_row = weights_rows[u]
            # Deduplicate keeping max weight on duplicate (u, v)
            best: dict[int, int] = {}
            for v, w in zip(row, w_row):
                wc = _clamp_bp(w)
                prev = best.get(v)
                if prev is None or wc > prev:
                    best[v] = wc
            for v in sorted(best.keys()):
                indices.append(v)
                weights_bp.append(best[v])
        indptr[u + 1] = len(indices)
    return indptr, indices, weights_bp


@dataclass
class GraphLayer:
    """Compact, deterministic multiplex graph layer supporting 4 storage backends."""

    layer_id: str
    generator_kind: str
    storage_mode: GraphStorageMode
    num_nodes: int
    directed: bool = True
    tick: int = 0
    delay_ticks: int = 0
    p_del_bp: int = 10_000
    fidelity_bp: int = 10_000
    frame_bias_bp: int = 0
    default_weight_bp: int = 5_000
    indptr: array.array = field(default_factory=lambda: array.array("I"))
    indices: array.array = field(default_factory=lambda: array.array("I"))
    weights_bp: array.array = field(default_factory=lambda: array.array("H"))
    broadcast_senders: tuple[int, ...] = ()
    broadcast_receivers: tuple[int, ...] = ()
    broadcast_all_receivers: bool = False
    sender_filter: str = ""
    receiver_filter: str = ""
    group_members: dict[str, tuple[int, ...]] = field(default_factory=dict)
    agent_groups: dict[int, tuple[str, ...]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def _broadcast_sender_set(self) -> frozenset[int]:
        cached = self.metadata.get("_sender_set_cache")
        if cached is None:
            cached = frozenset(self.broadcast_senders)
            self.metadata["_sender_set_cache"] = cached
        return cached

    def out_neighbors(self, u_idx: int) -> list[tuple[int, int]]:
        """Return canonical sorted `(v_idx, weight_bp)` out-neighbors of node `u_idx`."""
        if u_idx < 0 or u_idx >= self.num_nodes:
            raise IndexError(f"Node index {u_idx} out of range [0, {self.num_nodes})")

        if self.storage_mode in (GraphStorageMode.CSR_STATIC, GraphStorageMode.EPHEMERAL_TICK):
            if len(self.indptr) == 0:
                return []
            start = self.indptr[u_idx]
            end = self.indptr[u_idx + 1]
            return [(self.indices[i], self.weights_bp[i]) for i in range(start, end)]

        if self.storage_mode == GraphStorageMode.IMPLICIT_DESCRIPTOR:
            if u_idx not in self._broadcast_sender_set():
                return []
            w = self.default_weight_bp
            if self.broadcast_all_receivers:
                return [(v, w) for v in range(self.num_nodes) if v != u_idx]
            return [(v, w) for v in self.broadcast_receivers if v != u_idx]

        # GROUP_MAILBOX: combine small-clique CSR edges + implicit large-group co-members
        merged: dict[int, int] = {}
        if len(self.indptr) > u_idx + 1:
            start = self.indptr[u_idx]
            end = self.indptr[u_idx + 1]
            for i in range(start, end):
                merged[self.indices[i]] = self.weights_bp[i]
        groups = self.agent_groups.get(u_idx, ())
        if groups:
            w = self.default_weight_bp
            for gid in groups:
                for v in self.group_members.get(gid, ()):
                    if v != u_idx and v not in merged:
                        merged[v] = w
        return sorted(merged.items())

    def materialized_edge_count(self) -> int:
        """Number of physically materialized edges stored in CSR arrays."""
        return len(self.indices)

    def edge_count(self) -> int:
        """Logical directed edge count represented by this layer."""
        if self.storage_mode in (GraphStorageMode.CSR_STATIC, GraphStorageMode.EPHEMERAL_TICK):
            return len(self.indices)
        if self.storage_mode == GraphStorageMode.IMPLICIT_DESCRIPTOR:
            if not self.broadcast_senders:
                return 0
            if self.broadcast_all_receivers:
                return len(self.broadcast_senders) * max(0, self.num_nodes - 1)
            recv_set = set(self.broadcast_receivers)
            return sum(len(recv_set) - (1 if s in recv_set else 0) for s in self.broadcast_senders)
        # GROUP_MAILBOX
        logical_group_edges = sum(len(m) * (len(m) - 1) for m in self.group_members.values())
        return len(self.indices) + logical_group_edges

    def digest(self) -> str:
        """Compute canonical SHA-256 hex digest over topology, weights, and descriptors."""
        h = hashlib.sha256()
        header = (
            f"{self.layer_id}|{self.generator_kind}|{self.storage_mode.value}|"
            f"{self.num_nodes}|{int(self.directed)}|{self.tick}|"
            f"{self.delay_ticks}|{self.p_del_bp}|{self.fidelity_bp}|{self.default_weight_bp}\n"
        )
        h.update(header.encode("utf-8"))

        # Normalize endianness to little-endian for cross-platform bit-exact digests
        for arr in (self.indptr, self.indices, self.weights_bp):
            h.update(len(arr).to_bytes(8, "little"))
            if arr:
                h.update(arr.tobytes())

        if self.storage_mode == GraphStorageMode.IMPLICIT_DESCRIPTOR:
            h.update(f"bc|{int(self.broadcast_all_receivers)}|{self.sender_filter}|{self.receiver_filter}|".encode("utf-8"))
            h.update(array.array("I", self.broadcast_senders).tobytes())
            h.update(b"|")
            h.update(array.array("I", self.broadcast_receivers).tobytes())

        if self.storage_mode == GraphStorageMode.GROUP_MAILBOX:
            for gid in sorted(self.group_members.keys()):
                h.update(gid.encode("utf-8"))
                h.update(b":")
                h.update(array.array("I", self.group_members[gid]).tobytes())
                h.update(b";")

        return h.hexdigest()


def _generate_broadcast(
    layer_id: str,
    spec: Mapping[str, Any],
    agent_ids: list[str],
    agent_roles: Mapping[str, str],
    tick: int,
) -> GraphLayer:
    n = len(agent_ids)
    sender_roles = set(spec.get("sender_roles", []))
    sender_ids = set(spec.get("sender_ids", []))
    receiver_roles = set(spec.get("receiver_roles", []))
    receiver_ids = set(spec.get("receiver_ids", []))
    sender_filter = str(spec.get("sender_filter", ""))
    receiver_filter = str(spec.get("receiver_filter", ""))

    senders: list[int] = []
    for i, aid in enumerate(agent_ids):
        role = agent_roles.get(aid, "")
        matched = False
        if sender_ids or sender_roles:
            matched = (aid in sender_ids) or (role in sender_roles)
        elif sender_filter:
            matched = _safe_eval_simple_predicate(sender_filter, {"agent_id": aid, "id": aid, "role": role})
        else:
            # Default: first agent is broadcaster if no sender constraint given
            matched = (i == 0)
        if matched:
            senders.append(i)

    has_receiver_constraint = bool(receiver_ids or receiver_roles or receiver_filter)
    receivers: list[int] = []
    if has_receiver_constraint:
        for i, aid in enumerate(agent_ids):
            role = agent_roles.get(aid, "")
            if receiver_ids or receiver_roles:
                ok = (aid in receiver_ids) or (role in receiver_roles)
            else:
                ok = _safe_eval_simple_predicate(receiver_filter, {"agent_id": aid, "id": aid, "role": role})
            if ok:
                receivers.append(i)

    return GraphLayer(
        layer_id=layer_id,
        generator_kind="broadcast",
        storage_mode=GraphStorageMode.IMPLICIT_DESCRIPTOR,
        num_nodes=n,
        directed=True,
        tick=tick,
        delay_ticks=int(spec.get("delay_ticks", 0)),
        p_del_bp=_clamp_bp(int(spec.get("p_del_bp", 10_000))),
        fidelity_bp=_clamp_bp(int(spec.get("fidelity_bp", 10_000))),
        frame_bias_bp=_clamp_bp(int(spec.get("frame_bias_bp", 0)), -10_000, 10_000),
        default_weight_bp=_clamp_bp(int(spec.get("weight_bp", 7_000))),
        broadcast_senders=tuple(senders),
        broadcast_receivers=tuple(receivers),
        broadcast_all_receivers=not has_receiver_constraint,
        sender_filter=sender_filter,
        receiver_filter=receiver_filter,
    )


def _generate_cliques(
    layer_id: str,
    spec: Mapping[str, Any],
    agent_ids: list[str],
    agent_roles: Mapping[str, str],
    rng: AddressedRNG,
    tick: int,
) -> GraphLayer:
    n = len(agent_ids)
    id_to_idx = {aid: i for i, aid in enumerate(agent_ids)}
    clique_threshold = max(0, int(spec.get("clique_threshold", 16)))
    weight_bp = _clamp_bp(int(spec.get("weight_bp", 8_000)))

    raw_groups: dict[str, list[int]] = {}
    if "groups" in spec and isinstance(spec["groups"], Mapping):
        for gid, members in spec["groups"].items():
            idxs = sorted({id_to_idx[m] for m in members if m in id_to_idx})
            if idxs:
                raw_groups[str(gid)] = idxs
    elif spec.get("partition_by") == "role":
        by_role: dict[str, list[int]] = defaultdict(list)
        for i, aid in enumerate(agent_ids):
            by_role[agent_roles.get(aid, "default")].append(i)
        group_size = spec.get("group_size")
        if group_size is not None and int(group_size) > 0:
            gs = int(group_size)
            for role in sorted(by_role.keys()):
                members = by_role[role]
                # Deterministic addressed permutation within role
                members_sorted = sorted(members, key=lambda idx: (rng.u64("clique_perm", layer_id, role, agent_ids[idx]), agent_ids[idx]))
                for chunk_i in range(0, len(members_sorted), gs):
                    raw_groups[f"{role}_g{chunk_i // gs}"] = sorted(members_sorted[chunk_i : chunk_i + gs])
        else:
            for role in sorted(by_role.keys()):
                raw_groups[f"role:{role}"] = sorted(by_role[role])
    else:
        gs = max(2, int(spec.get("group_size", 8)))
        order = sorted(range(n), key=lambda idx: (rng.u64("clique_perm", layer_id, agent_ids[idx]), agent_ids[idx]))
        for chunk_i in range(0, n, gs):
            raw_groups[f"g{chunk_i // gs}"] = sorted(order[chunk_i : chunk_i + gs])

    rows: list[list[int]] = [[] for _ in range(n)]
    group_members: dict[str, tuple[int, ...]] = {}
    agent_groups_mut: dict[int, list[str]] = defaultdict(list)

    for gid in sorted(raw_groups.keys()):
        members = raw_groups[gid]
        if len(members) <= 1:
            continue
        if len(members) <= clique_threshold:
            for u in members:
                row_u = rows[u]
                for v in members:
                    if v != u:
                        row_u.append(v)
        else:
            group_members[gid] = tuple(members)
            for u in members:
                agent_groups_mut[u].append(gid)

    has_explicit = any(rows)
    if has_explicit:
        indptr, indices, weights_bp = _build_csr_from_rows(n, rows, weight_bp, already_sorted=False)
    else:
        indptr = array.array("I")
        indices = array.array("I")
        weights_bp = array.array("H")

    agent_groups = {u: tuple(sorted(gids)) for u, gids in agent_groups_mut.items()}
    return GraphLayer(
        layer_id=layer_id,
        generator_kind="cliques",
        storage_mode=GraphStorageMode.GROUP_MAILBOX,
        num_nodes=n,
        directed=False,
        tick=tick,
        delay_ticks=int(spec.get("delay_ticks", 0)),
        p_del_bp=_clamp_bp(int(spec.get("p_del_bp", 10_000))),
        fidelity_bp=_clamp_bp(int(spec.get("fidelity_bp", 10_000))),
        frame_bias_bp=_clamp_bp(int(spec.get("frame_bias_bp", 0)), -10_000, 10_000),
        default_weight_bp=weight_bp,
        indptr=indptr,
        indices=indices,
        weights_bp=weights_bp,
        group_members=group_members,
        agent_groups=agent_groups,
        metadata={"clique_threshold": clique_threshold, "num_groups": len(raw_groups)},
    )


def _generate_sparse_er(
    layer_id: str,
    spec: Mapping[str, Any],
    agent_ids: list[str],
    rng: AddressedRNG,
    tick: int,
) -> GraphLayer:
    """Batagelj-Brandes (2005) O(N + E) per-row geometric skip-sampling."""
    n = len(agent_ids)
    directed = bool(spec.get("directed", True))
    no_self_loops = bool(spec.get("no_self_loops", True))
    weight_bp = _clamp_bp(int(spec.get("weight_bp", 5_000)))

    if "p" in spec and spec["p"] is not None:
        p = float(spec["p"])
    else:
        mean_deg = float(spec.get("mean_degree", 10.0))
        p = mean_deg / max(1, n - 1) if n > 1 else 0.0

    rows: list[list[int]] = [[] for _ in range(n)]
    if n > 1 and p > 0.0:
        if p >= 1.0:
            for u in range(n):
                start_v = 0 if directed else (u + 1)
                for v in range(start_v, n):
                    if no_self_loops and v == u:
                        continue
                    rows[u].append(v)
                    if not directed:
                        rows[v].append(u)
        else:
            log = math.log
            log_q = math.log1p(-p)
            inv_log_q = 1.0 / log_q
            stream_fn = rng.stream
            for u in range(n):
                start_v = 0 if directed else (u + 1)
                if start_v >= n:
                    continue
                st = stream_fn("er_row", layer_id, agent_ids[u])
                next_pos = st.next_unit_pos
                row_u = rows[u]
                v = start_v - 1
                while True:
                    v += 1 + int(log(next_pos()) * inv_log_q)
                    if v >= n:
                        break
                    if no_self_loops and v == u:
                        continue
                    row_u.append(v)
                    if not directed:
                        rows[v].append(u)

    # Note: both directed and undirected rows are already strictly sorted!
    indptr, indices, weights_bp = _build_csr_from_rows(n, rows, weight_bp, already_sorted=True)
    return GraphLayer(
        layer_id=layer_id,
        generator_kind="sparse_erdos_renyi",
        storage_mode=GraphStorageMode.CSR_STATIC,
        num_nodes=n,
        directed=directed,
        tick=tick,
        delay_ticks=int(spec.get("delay_ticks", 0)),
        p_del_bp=_clamp_bp(int(spec.get("p_del_bp", 10_000))),
        fidelity_bp=_clamp_bp(int(spec.get("fidelity_bp", 10_000))),
        frame_bias_bp=_clamp_bp(int(spec.get("frame_bias_bp", 0)), -10_000, 10_000),
        default_weight_bp=weight_bp,
        indptr=indptr,
        indices=indices,
        weights_bp=weights_bp,
        metadata={"p": p},
    )


def _generate_sbm_community(
    layer_id: str,
    spec: Mapping[str, Any],
    agent_ids: list[str],
    agent_roles: Mapping[str, str],
    rng: AddressedRNG,
    tick: int,
) -> GraphLayer:
    """Stochastic Block Model (Holland et al. 1983) via per-block Batagelj-Brandes O(N + E)."""
    n = len(agent_ids)
    directed = bool(spec.get("directed", True))
    no_self_loops = bool(spec.get("no_self_loops", True))
    weight_bp = _clamp_bp(int(spec.get("weight_bp", 6_000)))
    block_probs: Mapping[str, Mapping[str, float]] = (
        spec.get("block_probs") or spec.get("affinity_matrix") or {}
    )
    intra_p = spec.get("intra_p", spec.get("p_in"))
    inter_p = spec.get("inter_p", spec.get("p_out"))
    default_p = float(spec.get("default_p", 0.0))

    blocks_by_role: dict[str, list[int]] = defaultdict(list)
    for i, aid in enumerate(agent_ids):
        blocks_by_role[agent_roles.get(aid, "default")].append(i)
    roles_sorted = sorted(blocks_by_role.keys())
    # Canonical ordering inside each block by agent_id
    for r in roles_sorted:
        blocks_by_role[r].sort(key=lambda idx: (agent_ids[idx], idx))

    def _block_p(r1: str, r2: str) -> float:
        if r1 in block_probs and r2 in block_probs[r1]:
            return float(block_probs[r1][r2])
        if (not directed) and r2 in block_probs and r1 in block_probs[r2]:
            return float(block_probs[r2][r1])
        if r1 == r2 and intra_p is not None:
            return float(intra_p)
        if r1 != r2 and inter_p is not None:
            return float(inter_p)
        return default_p

    rows: list[list[int]] = [[] for _ in range(n)]
    log = math.log
    sqrt = math.sqrt
    floor = math.floor
    stream_fn = rng.stream

    for idx_r1, r1 in enumerate(roles_sorted):
        src_nodes = blocks_by_role[r1]
        n1 = len(src_nodes)
        if n1 == 0:
            continue
        start_r2 = 0 if directed else idx_r1
        for idx_r2 in range(start_r2, len(roles_sorted)):
            r2 = roles_sorted[idx_r2]
            dst_nodes = blocks_by_role[r2]
            n2 = len(dst_nodes)
            if n2 == 0:
                continue
            p = _block_p(r1, r2)
            if p <= 0.0:
                continue

            is_undirected_diag = (not directed) and (r1 == r2)
            total_pairs = (n1 * (n1 - 1) // 2) if is_undirected_diag else (n1 * n2)
            if total_pairs <= 0:
                continue

            if p >= 1.0:
                if is_undirected_diag:
                    for i in range(n1):
                        u = src_nodes[i]
                        row_u = rows[u]
                        for j in range(i + 1, n1):
                            v = src_nodes[j]
                            row_u.append(v)
                            rows[v].append(u)
                else:
                    for u in src_nodes:
                        row_u = rows[u]
                        for v in dst_nodes:
                            if no_self_loops and u == v:
                                continue
                            row_u.append(v)
                            if not directed:
                                rows[v].append(u)
                continue

            st = stream_fn("sbm_blk", layer_id, r1, r2)
            next_pos = st.next_unit_pos
            inv_log_q = 1.0 / math.log1p(-p)
            idx = -1
            if is_undirected_diag:
                c_const = 4 * n1 * (n1 - 1) - 7
                while True:
                    idx += 1 + int(log(next_pos()) * inv_log_q)
                    if idx >= total_pairs:
                        break
                    # Upper-triangular linear index decoding with O(1) exact integer calibration
                    i = n1 - 2 - int(floor(sqrt(-8 * idx + c_const) * 0.5 - 0.5))
                    if i < 0:
                        i = 0
                    elif i >= n1 - 1:
                        i = n1 - 2
                    row_start = i * n1 - (i * (i + 1)) // 2
                    while row_start > idx:
                        i -= 1
                        row_start = i * n1 - (i * (i + 1)) // 2
                    while idx >= row_start + (n1 - 1 - i):
                        i += 1
                        row_start = i * n1 - (i * (i + 1)) // 2
                    j = idx - row_start + i + 1
                    u = src_nodes[i]
                    v = src_nodes[j]
                    rows[u].append(v)
                    rows[v].append(u)
            else:
                while True:
                    idx += 1 + int(log(next_pos()) * inv_log_q)
                    if idx >= total_pairs:
                        break
                    i, j = divmod(idx, n2)
                    u = src_nodes[i]
                    v = dst_nodes[j]
                    if no_self_loops and u == v:
                        continue
                    rows[u].append(v)
                    if not directed:
                        rows[v].append(u)

    indptr, indices, weights_bp = _build_csr_from_rows(n, rows, weight_bp, already_sorted=False)
    return GraphLayer(
        layer_id=layer_id,
        generator_kind="sbm_community",
        storage_mode=GraphStorageMode.CSR_STATIC,
        num_nodes=n,
        directed=directed,
        tick=tick,
        delay_ticks=int(spec.get("delay_ticks", 0)),
        p_del_bp=_clamp_bp(int(spec.get("p_del_bp", 10_000))),
        fidelity_bp=_clamp_bp(int(spec.get("fidelity_bp", 10_000))),
        frame_bias_bp=_clamp_bp(int(spec.get("frame_bias_bp", 0)), -10_000, 10_000),
        default_weight_bp=weight_bp,
        indptr=indptr,
        indices=indices,
        weights_bp=weights_bp,
        metadata={"num_blocks": len(roles_sorted)},
    )


def _generate_power_law_hub(
    layer_id: str,
    spec: Mapping[str, Any],
    agent_ids: list[str],
    agent_roles: Mapping[str, str],
    rng: AddressedRNG,
    tick: int,
) -> GraphLayer:
    """Miller-Hagberg (2011) O(N log N + E) Chung-Lu hub graph or Barabási-Albert O(Nm)."""
    n = len(agent_ids)
    mode = str(spec.get("mode", "chung_lu"))
    directed = bool(spec.get("directed", False))
    weight_bp = _clamp_bp(int(spec.get("weight_bp", 6_500)))
    rows: list[list[int]] = [[] for _ in range(n)]

    if mode == "barabasi_albert":
        m = max(1, min(int(spec.get("m", max(1, int(spec.get("mean_degree", 8)) // 2))), max(1, n - 1)))
        if n >= 2:
            m0 = max(m + 1, 2)
            m0 = min(m0, n)
            endpoints = array.array("I")
            # Seed complete core of size m0
            for u in range(m0):
                for v in range(u + 1, m0):
                    rows[u].append(v)
                    rows[v].append(u)
                    endpoints.append(u)
                    endpoints.append(v)
            st = rng.stream("ba_attach", layer_id)
            next_int = st.next_int
            for new_u in range(m0, n):
                targets: set[int] = set()
                ep_len = len(endpoints)
                while len(targets) < m:
                    targets.add(endpoints[next_int(ep_len)])
                for t in sorted(targets):
                    rows[new_u].append(t)
                    if not directed:
                        rows[t].append(new_u)
                    endpoints.append(new_u)
                    endpoints.append(t)
    else:
        # Miller-Hagberg (2011) Chung-Lu expected-degree O(N log N + E)
        if n >= 2:
            gamma = max(2.05, float(spec.get("gamma", 2.5)))
            mean_degree = max(0.1, float(spec.get("mean_degree", 10.0)))
            hub_roles = set(spec.get("hub_roles", []))
            hub_boost = float(spec.get("hub_boost", 5.0))
            explicit_weights = spec.get("weights")

            if isinstance(explicit_weights, Mapping):
                weights = [max(0.0, float(explicit_weights.get(aid, 1.0))) for aid in agent_ids]
            elif isinstance(explicit_weights, Sequence) and len(explicit_weights) == n:
                weights = [max(0.0, float(w)) for w in explicit_weights]
            else:
                alpha = 1.0 / (gamma - 1.0)
                i0 = float(spec.get("rank_offset", 1.0))
                # Deterministic addressed rank permutation so hubs aren't solely index 0..k
                perm = sorted(
                    range(n),
                    key=lambda idx: (
                        0 if agent_roles.get(agent_ids[idx], "") in hub_roles else 1,
                        rng.u64("cl_rank", layer_id, agent_ids[idx]),
                        agent_ids[idx],
                    ),
                )
                raw_w = [0.0] * n
                for rank, node_idx in enumerate(perm):
                    base_w = (rank + i0) ** (-alpha)
                    if agent_roles.get(agent_ids[node_idx], "") in hub_roles:
                        base_w *= hub_boost
                    raw_w[node_idx] = base_w
                sum_raw = math.fsum(raw_w)
                scale = (mean_degree * n) / sum_raw if sum_raw > 0.0 else 0.0
                max_cap = float(spec.get("max_expected_degree", min(n - 1, max(mean_degree * 25.0, math.sqrt(n) * 4.0))))
                weights = [min(max_cap, w * scale) for w in raw_w]

            order = sorted(range(n), key=lambda i: (-weights[i], agent_ids[i], i))
            w_sorted = [weights[i] for i in order]
            vol = math.fsum(w_sorted)
            if vol > 0.0:
                log = math.log
                log1p = math.log1p
                inv_vol = 1.0 / vol
                stream_fn = rng.stream
                for u_pos in range(n - 1):
                    wu = w_sorted[u_pos]
                    if wu <= 0.0:
                        break
                    u_node = order[u_pos]
                    st = stream_fn("chung_lu", layer_id, agent_ids[u_node])
                    next_pos = st.next_unit_pos
                    v_pos = u_pos + 1
                    p = wu * w_sorted[v_pos] * inv_vol
                    if p > 1.0:
                        p = 1.0
                    row_u = rows[u_node]
                    while v_pos < n and p > 0.0:
                        if p >= 1.0:
                            v_node = order[v_pos]
                            row_u.append(v_node)
                            if not directed:
                                rows[v_node].append(u_node)
                            v_pos += 1
                            if v_pos < n:
                                p = wu * w_sorted[v_pos] * inv_vol
                                if p > 1.0:
                                    p = 1.0
                            continue
                        skip = int(log(next_pos()) / log1p(-p))
                        v_pos += skip
                        if v_pos >= n:
                            break
                        q = wu * w_sorted[v_pos] * inv_vol
                        if q > 1.0:
                            q = 1.0
                        if next_pos() <= (q / p):
                            v_node = order[v_pos]
                            row_u.append(v_node)
                            if not directed:
                                rows[v_node].append(u_node)
                        p = q
                        v_pos += 1

    indptr, indices, weights_bp = _build_csr_from_rows(n, rows, weight_bp, already_sorted=False)
    return GraphLayer(
        layer_id=layer_id,
        generator_kind="power_law_hub",
        storage_mode=GraphStorageMode.CSR_STATIC,
        num_nodes=n,
        directed=directed,
        tick=tick,
        delay_ticks=int(spec.get("delay_ticks", 0)),
        p_del_bp=_clamp_bp(int(spec.get("p_del_bp", 10_000))),
        fidelity_bp=_clamp_bp(int(spec.get("fidelity_bp", 10_000))),
        frame_bias_bp=_clamp_bp(int(spec.get("frame_bias_bp", 0)), -10_000, 10_000),
        default_weight_bp=weight_bp,
        indptr=indptr,
        indices=indices,
        weights_bp=weights_bp,
        metadata={"mode": mode},
    )


def _generate_watts_strogatz(
    layer_id: str,
    spec: Mapping[str, Any],
    agent_ids: list[str],
    rng: AddressedRNG,
    tick: int,
) -> GraphLayer:
    """Watts & Strogatz (1998) O(NK) = O(E) deterministic small-world network."""
    n = len(agent_ids)
    directed = bool(spec.get("directed", False))
    weight_bp = _clamp_bp(int(spec.get("weight_bp", 7_000)))
    raw_k = int(spec.get("k", spec.get("mean_degree", 6)))
    k = max(2, min(raw_k, n - 1)) if n > 2 else 0
    if k % 2 == 1:
        k = max(0, k - 1)
    beta = max(0.0, min(1.0, float(spec.get("beta", 0.1))))

    adj: list[set[int]] = [set() for _ in range(n)]
    if n > 2 and k >= 2:
        half_k = k // 2
        for u in range(n):
            for d in range(1, half_k + 1):
                v = (u + d) % n
                adj[u].add(v)
                if not directed:
                    adj[v].add(u)

        if beta > 0.0:
            stream_fn = rng.stream
            for d in range(1, half_k + 1):
                for u in range(n):
                    v = (u + d) % n
                    if v not in adj[u]:
                        continue
                    st = stream_fn("ws_rewire", layer_id, d, agent_ids[u])
                    if st.next_unit_pos() <= beta:
                        if len(adj[u]) >= n - 1:
                            continue
                        adj[u].remove(v)
                        if not directed:
                            adj[v].discard(u)
                        while True:
                            w = st.next_int(n)
                            if w != u and w not in adj[u]:
                                adj[u].add(w)
                                if not directed:
                                    adj[w].add(u)
                                break

    rows = [sorted(s) for s in adj]
    indptr, indices, weights_bp = _build_csr_from_rows(n, rows, weight_bp, already_sorted=True)
    return GraphLayer(
        layer_id=layer_id,
        generator_kind="watts_strogatz_small_world",
        storage_mode=GraphStorageMode.CSR_STATIC,
        num_nodes=n,
        directed=directed,
        tick=tick,
        delay_ticks=int(spec.get("delay_ticks", 0)),
        p_del_bp=_clamp_bp(int(spec.get("p_del_bp", 10_000))),
        fidelity_bp=_clamp_bp(int(spec.get("fidelity_bp", 10_000))),
        frame_bias_bp=_clamp_bp(int(spec.get("frame_bias_bp", 0)), -10_000, 10_000),
        default_weight_bp=weight_bp,
        indptr=indptr,
        indices=indices,
        weights_bp=weights_bp,
        metadata={"k": k, "beta": beta},
    )


def _generate_dynamic_rank_exposure(
    layer_id: str,
    spec: Mapping[str, Any],
    agent_ids: list[str],
    agent_roles: Mapping[str, str],
    rng: AddressedRNG,
    tick: int,
) -> GraphLayer:
    """Ephemeral per-tick algorithmic feed exposure layer (O(N * K_bar))."""
    n = len(agent_ids)
    id_to_idx = {aid: i for i, aid in enumerate(agent_ids)}
    weight_bp = _clamp_bp(int(spec.get("weight_bp", 6_000)))
    rows: list[list[int]] = [[] for _ in range(n)]
    w_rows: list[list[int]] = [[] for _ in range(n)]

    precomputed = spec.get("exposures")
    if isinstance(precomputed, Sequence) and precomputed:
        for edge in precomputed:
            u_raw, v_raw = edge[0], edge[1]
            score = int(edge[2]) if len(edge) > 2 else weight_bp
            u = u_raw if isinstance(u_raw, int) else id_to_idx.get(str(u_raw), -1)
            v = v_raw if isinstance(v_raw, int) else id_to_idx.get(str(v_raw), -1)
            if 0 <= u < n and 0 <= v < n and u != v:
                rows[u].append(v)
                w_rows[u].append(_clamp_bp(score))
    elif n >= 2:
        top_k = max(1, min(int(spec.get("top_k", 6)), n - 1))
        creator_roles = set(spec.get("creator_roles", []))
        creators = [
            i for i, aid in enumerate(agent_ids)
            if (not creator_roles or agent_roles.get(aid, "") in creator_roles)
        ]
        if not creators:
            creators = list(range(n))
        pool_size = min(len(creators), max(top_k * 4, int(spec.get("candidate_pool", 32))))
        for viewer_idx, viewer_id in enumerate(agent_ids):
            st = rng.stream("rank_exp", layer_id, tick, viewer_id)
            chosen: dict[int, int] = {}
            attempts = 0
            max_attempts = pool_size * 2
            while len(chosen) < min(pool_size, len(creators) - (1 if viewer_idx in creators else 0)) and attempts < max_attempts:
                attempts += 1
                c_idx = creators[st.next_int(len(creators))]
                if c_idx == viewer_idx or c_idx in chosen:
                    continue
                chosen[c_idx] = st.next_bp()
            ranked = sorted(chosen.items(), key=lambda kv: (-kv[1], agent_ids[kv[0]]))[:top_k]
            for author_idx, score_bp in ranked:
                rows[author_idx].append(viewer_idx)
                w_rows[author_idx].append(score_bp)

    indptr, indices, weights_bp = _build_csr_from_rows(
        n, rows, weight_bp, weights_rows=w_rows, already_sorted=False
    )
    return GraphLayer(
        layer_id=layer_id,
        generator_kind="dynamic_rank_exposure",
        storage_mode=GraphStorageMode.EPHEMERAL_TICK,
        num_nodes=n,
        directed=True,
        tick=tick,
        delay_ticks=int(spec.get("delay_ticks", 0)),
        p_del_bp=_clamp_bp(int(spec.get("p_del_bp", 10_000))),
        fidelity_bp=_clamp_bp(int(spec.get("fidelity_bp", 9_500))),
        frame_bias_bp=_clamp_bp(int(spec.get("frame_bias_bp", 0)), -10_000, 10_000),
        default_weight_bp=weight_bp,
        indptr=indptr,
        indices=indices,
        weights_bp=weights_bp,
        metadata={"ttl_ticks": int(spec.get("ttl_ticks", 1))},
    )


def generate_multiplex_layer(
    layer_spec: Mapping[str, Any],
    agent_ids: list[str],
    agent_roles: Mapping[str, str],
    rng: AddressedRNG,
    tick: int = 0,
) -> GraphLayer:
    """Generate one deterministic multiplex graph layer from `layer_spec`.

    Supported `generator` / `kind` values:
    - `broadcast`
    - `cliques`
    - `sparse_erdos_renyi`
    - `sbm_community`
    - `power_law_hub`
    - `watts_strogatz_small_world`
    - `dynamic_rank_exposure`
    """
    layer_id = str(layer_spec.get("layer_id", layer_spec.get("id", "layer_0")))
    kind = str(layer_spec.get("generator", layer_spec.get("kind", "sparse_erdos_renyi")))

    if kind == "broadcast":
        return _generate_broadcast(layer_id, layer_spec, agent_ids, agent_roles, tick)
    if kind == "cliques":
        return _generate_cliques(layer_id, layer_spec, agent_ids, agent_roles, rng, tick)
    if kind == "sparse_erdos_renyi":
        return _generate_sparse_er(layer_id, layer_spec, agent_ids, rng, tick)
    if kind == "sbm_community":
        return _generate_sbm_community(layer_id, layer_spec, agent_ids, agent_roles, rng, tick)
    if kind == "power_law_hub":
        return _generate_power_law_hub(layer_id, layer_spec, agent_ids, agent_roles, rng, tick)
    if kind == "watts_strogatz_small_world":
        return _generate_watts_strogatz(layer_id, layer_spec, agent_ids, rng, tick)
    if kind == "dynamic_rank_exposure":
        return _generate_dynamic_rank_exposure(layer_id, layer_spec, agent_ids, agent_roles, rng, tick)
    raise ValueError(f"Unknown multiplex graph generator kind: '{kind}'")


# ---------------------------------------------------------------------------
# 5-Layer Exposure Funnel (Connectivity -> Delivery/Delay -> Top-K Attention
# -> Absorption & Belief Fidelity -> Role-Scoped Inbox Observation)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FunnelMessage:
    """Structured message traversing the SocietyIR 5-layer exposure funnel."""

    msg_id: str
    sender_id: str
    topic: str
    stance_bp: int  # [-10000, +10000]
    urgency_bp: int  # [0, 10000]
    created_tick: int
    layer_id: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DeliveredExposure:
    """Single message exposure after passing Layers 1-4 of the ExposureFunnel."""

    msg: FunnelMessage
    receiver_id: str
    layer_id: str
    deliver_at_tick: int
    tie_strength_bp: int
    salience_bp: int
    perceived_stance_bp: int
    absorbed: bool


@dataclass
class FunnelTickResult:
    """Double-buffered output of one ExposureFunnel tick."""

    tick: int
    inbox_by_agent: dict[str, list[dict[str, Any]]]
    belief_deltas_bp: dict[str, int]
    distinct_sources_by_agent_topic: dict[tuple[str, str], tuple[str, ...]]
    metrics: dict[str, int]


class ExposureFunnel:
    """Implements the SocietyIR 5-Layer Exposure Pipeline.

    1. Connectivity (`GraphLayer` routing across broadcast/cliques/CSR/ephemeral layers)
    2. Delivery & Delay (`p_del_bp` + deterministic ring-buffer delay queue `t + delay_ticks`)
    3. Attention Slot Cap (Top-`K_i` fixed-point integer salience heap with canonical tie-break)
    4. Absorption & Belief Fidelity (Deffuant-Weisbuch bounded confidence + deterministic framing noise)
    5. Role-Scoped Inbox Observation & Double-Buffered Belief/Contagion Delta
    """

    def __init__(
        self,
        max_delay_ticks: int = 32,
        w_tie: int = 3_500,
        w_urg: int = 2_500,
        w_rel: int = 2_500,
        w_rec: int = 1_500,
        default_attention_slots: int = 6,
        default_confidence_bound_bp: int = 6_000,
        default_trust_bp: int = 7_500,
        wearout_threshold: int = 3,
    ) -> None:
        self.max_delay_ticks = max(1, int(max_delay_ticks))
        self.w_tie = int(w_tie)
        self.w_urg = int(w_urg)
        self.w_rel = int(w_rel)
        self.w_rec = int(w_rec)
        self.default_attention_slots = max(1, int(default_attention_slots))
        self.default_confidence_bound_bp = max(1, int(default_confidence_bound_bp))
        self.default_trust_bp = _clamp_bp(int(default_trust_bp))
        self.wearout_threshold = max(1, int(wearout_threshold))
        # Delay ring-buffer: deliver_tick -> receiver_id -> list[(FunnelMessage, tie_bp, layer_fidelity, frame_bias)]
        self._delay_buffer: dict[int, dict[str, list[tuple[FunnelMessage, int, int, int]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        # Wear-out tracking: (agent_id, topic) -> repeat count
        self._exposure_counts: dict[tuple[str, str], int] = defaultdict(int)
        # Complex contagion independent source set: (agent_id, topic) -> set[sender_id]
        self._reinforced_sources: dict[tuple[str, str], set[str]] = defaultdict(set)

    def step(
        self,
        tick: int,
        layers: Mapping[str, GraphLayer],
        agent_ids: list[str],
        agent_attrs: Mapping[str, Mapping[str, Any]],
        outgoing_messages: Sequence[FunnelMessage],
        rng: AddressedRNG,
    ) -> FunnelTickResult:
        """Execute all 5 layers synchronously without mutating `agent_attrs` (double-buffered)."""
        id_to_idx = {aid: i for i, aid in enumerate(agent_ids)}
        routed_count = 0
        delivered_count = 0
        delayed_count = 0
        dropped_by_delivery = 0
        dropped_by_attention = 0
        absorbed_count = 0

        # --- Layer 1 (Connectivity) + Layer 2 (Delivery & Delay RingBuffer) ---
        for msg in sorted(outgoing_messages, key=lambda m: (m.layer_id, m.sender_id, m.msg_id)):
            layer = layers.get(msg.layer_id)
            if layer is None:
                continue
            sender_idx = id_to_idx.get(msg.sender_id)
            if sender_idx is None:
                if (
                    layer.storage_mode == GraphStorageMode.IMPLICIT_DESCRIPTOR
                    and msg.sender_id.startswith("@")
                ):
                    w = layer.default_weight_bp
                    if layer.broadcast_all_receivers:
                        neighbors = [(v, w) for v in range(layer.num_nodes)]
                    else:
                        neighbors = [(v, w) for v in layer.broadcast_receivers]
                else:
                    continue
            else:
                neighbors = layer.out_neighbors(sender_idx)
            delay = min(self.max_delay_ticks - 1, max(0, layer.delay_ticks))
            deliver_tick = tick + delay

            for v_idx, tie_bp in neighbors:
                routed_count += 1
                recv_id = agent_ids[v_idx]
                if layer.p_del_bp < 10_000:
                    draw = rng.stream("L2_deliv", tick, msg.msg_id, recv_id).next_int(10_000)
                    if draw >= layer.p_del_bp:
                        dropped_by_delivery += 1
                        continue
                delivered_count += 1
                if delay > 0:
                    delayed_count += 1
                self._delay_buffer[deliver_tick][recv_id].append(
                    (msg, tie_bp, layer.fidelity_bp, layer.frame_bias_bp)
                )

        # Pop arrivals scheduled for this tick
        arrivals_now = self._delay_buffer.pop(tick, {})

        # --- Layer 3 (Attention Top-K) + Layer 4 (Absorption/Fidelity) + Layer 5 (Inbox + Delta) ---
        inbox_by_agent: dict[str, list[dict[str, Any]]] = {}
        belief_deltas_bp: dict[str, int] = {}

        for recv_id in sorted(arrivals_now.keys()):
            candidates = arrivals_now[recv_id]
            attrs = agent_attrs.get(recv_id, {})
            psych = attrs.get("psych_baseline", {}) if isinstance(attrs, Mapping) else {}
            k_slots = max(
                1,
                int(
                    attrs.get(
                        "attention_slots",
                        psych.get("attention_slots", self.default_attention_slots),
                    )
                ),
            )
            agent_topics = set(attrs.get("topics", [])) if isinstance(attrs.get("topics"), (list, tuple, set)) else set()
            belief_bp = int(attrs.get("belief_bp", round(float(attrs.get("stance", 0.0)) * 10_000)))
            eps_bp = max(1, int(attrs.get("confidence_bound_bp", self.default_confidence_bound_bp)))
            trust_bp = _clamp_bp(
                int(
                    attrs.get(
                        "source_trust_bp",
                        round(float(psych.get("authority_trust", self.default_trust_bp / 10_000.0)) * 10_000),
                    )
                )
            )
            step_mu_bp = _clamp_bp(int(attrs.get("belief_step_bp", 2_000)))

            # Score and select Top-K_i deterministically using fixed-point salience
            scored: list[tuple[tuple[int, int, int, str], tuple[FunnelMessage, int, int, int], int]] = []
            for entry in candidates:
                msg, tie_bp, fidelity_bp, frame_bias_bp = entry
                topic_match_bp = 10_000 if (not agent_topics or msg.topic in agent_topics) else 2_500
                age = max(0, tick - msg.created_tick)
                recency_bp = max(0, 10_000 - age * 1_500)
                repeats = self._exposure_counts[(recv_id, msg.topic)]
                wearout_penalty = max(0, repeats - self.wearout_threshold + 1) * 1_500
                salience_bp = (
                    self.w_tie * tie_bp
                    + self.w_urg * msg.urgency_bp
                    + self.w_rel * topic_match_bp
                    + self.w_rec * recency_bp
                ) // 10_000 - wearout_penalty
                salience_bp = max(0, salience_bp)
                tie_u64 = rng.u64("L3_tie", tick, recv_id, msg.msg_id)
                sort_key = (-salience_bp, -msg.created_tick, tie_u64, msg.msg_id)
                scored.append((sort_key, entry, salience_bp))

            if len(scored) > k_slots:
                dropped_by_attention += len(scored) - k_slots
                top_k = heapq.nsmallest(k_slots, scored, key=lambda x: x[0])
            else:
                top_k = sorted(scored, key=lambda x: x[0])

            agent_inbox: list[dict[str, Any]] = []
            delta_acc = 0
            absorbed_here = 0

            for _, (msg, tie_bp, fidelity_bp, frame_bias_bp), salience_bp in top_k:
                self._exposure_counts[(recv_id, msg.topic)] += 1
                dist_bp = abs(msg.stance_bp - belief_bp)
                if dist_bp <= eps_bp:
                    p_abs_bp = (trust_bp * (10_000 - (dist_bp * 10_000) // (2 * eps_bp))) // 10_000
                else:
                    p_abs_bp = 0

                absorbed = p_abs_bp > 0 and (
                    rng.stream("L4_abs", tick, recv_id, msg.msg_id).next_int(10_000) < p_abs_bp
                )
                perceived_stance_bp = msg.stance_bp
                if absorbed:
                    absorbed_count += 1
                    absorbed_here += 1
                    if fidelity_bp < 10_000 or frame_bias_bp != 0:
                        noise_span = max(0, 10_000 - fidelity_bp)
                        noise = (
                            rng.stream("L4_noise", tick, recv_id, msg.msg_id).next_int(2 * noise_span + 1) - noise_span
                            if noise_span > 0
                            else 0
                        )
                        perceived_stance_bp = _clamp_bp(msg.stance_bp + noise + frame_bias_bp, -10_000, 10_000)
                    self._reinforced_sources[(recv_id, msg.topic)].add(msg.sender_id)
                    delta_acc += ((perceived_stance_bp - belief_bp) * step_mu_bp) // 10_000

                agent_inbox.append(
                    {
                        "msg_id": msg.msg_id,
                        "sender_id": msg.sender_id,
                        "topic": msg.topic,
                        "layer_id": msg.layer_id,
                        "created_tick": msg.created_tick,
                        "tie_strength_bp": tie_bp,
                        "salience_bp": salience_bp,
                        "stance_bp": perceived_stance_bp,
                        "stance": round(perceived_stance_bp / 10_000.0, 4),
                        "absorbed": absorbed,
                        "distinct_sources_count": len(self._reinforced_sources[(recv_id, msg.topic)]),
                        "payload": dict(msg.payload),
                    }
                )

            inbox_by_agent[recv_id] = agent_inbox
            if absorbed_here > 0:
                belief_deltas_bp[recv_id] = delta_acc // absorbed_here

        distinct_snapshot = {
            k: tuple(sorted(v)) for k, v in self._reinforced_sources.items() if v
        }
        return FunnelTickResult(
            tick=tick,
            inbox_by_agent=inbox_by_agent,
            belief_deltas_bp=belief_deltas_bp,
            distinct_sources_by_agent_topic=distinct_snapshot,
            metrics={
                "routed_count": routed_count,
                "delivered_count": delivered_count,
                "delayed_count": delayed_count,
                "dropped_by_delivery": dropped_by_delivery,
                "dropped_by_attention": dropped_by_attention,
                "absorbed_count": absorbed_count,
                "pending_delayed_ticks": len(self._delay_buffer),
            },
        )


__all__ = [
    "DeliveredExposure",
    "ExposureFunnel",
    "FunnelMessage",
    "FunnelTickResult",
    "GraphLayer",
    "GraphStorageMode",
    "generate_multiplex_layer",
]
