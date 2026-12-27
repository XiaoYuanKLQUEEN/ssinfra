"""ssinfra v3 Upgrade #1: User-Defined Multiplex Graph DSL & Weighted Folding Co-Partitioner.

Enables researchers to declaratively define multiple interacting social graphs
(e.g., private family circles + workplace/industry network + public super-hub media)
and inter-graph bridges in a clean JSON/YAML-compatible schema, while automatically
co-partitioning all layers by communication weight:

    w(u, v) = Sum_{g=1..G} f_g * b_g * I[(u, v) in E_g]

Supports Hybrid Edge-Cut + Vertex-Cut (stripping super-hubs into read-only worker
mirrors before community partitioning) and Batched Compressed Cross-Node Envelopes.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field
import json
import math
import random
import time
import zlib
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ssinfra.eval.sim_metrics import compute_hub_skewness


@dataclass
class GraphLayerSpec:
    """Declarative specification for one social graph layer."""

    name: str
    topology: str = "community_small_world"  # community_small_world | scale_free_hub | spatial_grid | custom
    num_communities: int = 16
    intra_degree: int = 8
    inter_degree: int = 1
    hub_count: int = 0
    hub_follower_ratio: float = 0.0  # Fraction of population following each super-hub (for scale_free_hub)
    interaction_freq: float = 1.0    # Expected interaction frequency per simulation step
    msg_bytes: int = 128             # Average logical payload size per message on this layer
    custom_edges: List[Tuple[int, int]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class InterGraphBridgeSpec:
    """Declarative specification for cross-layer connections between two graph layers."""

    name: str
    src_layer: str
    dst_layer: str
    bridge_type: str = "role_bridge"  # role_bridge | random_bridge | broadcast_channel
    bridge_ratio: float = 0.08        # Fraction of nodes acting as inter-graph bridges
    edges_per_bridge: int = 3
    interaction_freq: float = 0.35
    msg_bytes: int = 160
    attenuation: float = 0.7          # Signal attenuation across layers (for domain dynamics)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MultiplexGraphSpec:
    """Top-level user-facing DSL for multi-graph social simulation topology."""

    name: str
    num_agents: int
    layers: List[GraphLayerSpec] = field(default_factory=list)
    bridges: List[InterGraphBridgeSpec] = field(default_factory=list)
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "num_agents": self.num_agents,
            "layers": [l.to_dict() for l in self.layers],
            "bridges": [b.to_dict() for b in self.bridges],
            "seed": self.seed,
        }

    @classmethod
    def default_3layer_society(
        cls,
        num_agents: int,
        hub_count: int = 6,
        hub_follower_ratio: float = 0.22,
        seed: int = 42,
    ) -> "MultiplexGraphSpec":
        """Canonical 3-layer society: Private Circle + Workplace/Domain + Public Super-Hub Media."""
        n_comm = max(4, min(64, num_agents // 40))
        return cls(
            name="society_3layer_multiplex",
            num_agents=num_agents,
            layers=[
                GraphLayerSpec(
                    name="private_circle",
                    topology="community_small_world",
                    num_communities=n_comm,
                    intra_degree=8,
                    inter_degree=1,
                    interaction_freq=1.0,
                    msg_bytes=160,
                ),
                GraphLayerSpec(
                    name="workplace_network",
                    topology="community_small_world",
                    num_communities=max(2, n_comm // 2),
                    intra_degree=5,
                    inter_degree=1,
                    interaction_freq=0.6,
                    msg_bytes=140,
                ),
                GraphLayerSpec(
                    name="public_superhub_media",
                    topology="scale_free_hub",
                    hub_count=hub_count,
                    hub_follower_ratio=hub_follower_ratio,
                    intra_degree=2,
                    interaction_freq=0.85,
                    msg_bytes=220,
                ),
            ],
            bridges=[
                InterGraphBridgeSpec(
                    name="work_to_family_spillover",
                    src_layer="workplace_network",
                    dst_layer="private_circle",
                    bridge_type="role_bridge",
                    bridge_ratio=0.12,
                    edges_per_bridge=3,
                    interaction_freq=0.5,
                    msg_bytes=150,
                ),
                InterGraphBridgeSpec(
                    name="kol_media_to_private_groups",
                    src_layer="public_superhub_media",
                    dst_layer="private_circle",
                    bridge_type="broadcast_channel",
                    bridge_ratio=0.06,
                    edges_per_bridge=4,
                    interaction_freq=0.75,
                    msg_bytes=192,
                ),
            ],
            seed=seed,
        )


@dataclass
class MultiplexGraphInstance:
    """Materialized multi-layer social graph with per-layer edges, bridges, and hub metadata."""

    spec: MultiplexGraphSpec
    num_agents: int
    layer_edges: Dict[str, List[Tuple[int, int]]]
    bridge_edges: Dict[str, List[Tuple[int, int]]]
    hub_nodes: List[int]
    hub_followers: Dict[int, List[int]]
    node_total_degree: List[int]
    degree_stats: Dict[str, float]
    build_time_s: float

    def total_logical_edges(self) -> int:
        return sum(len(v) for v in self.layer_edges.values()) + sum(len(v) for v in self.bridge_edges.values())


def build_multiplex_graph(spec: MultiplexGraphSpec) -> MultiplexGraphInstance:
    """Materialize a MultiplexGraphSpec into concrete per-layer & bridge edge lists."""
    t0 = time.perf_counter()
    rng = random.Random(spec.seed)
    n = spec.num_agents

    layer_edges: Dict[str, List[Tuple[int, int]]] = {}
    bridge_edges: Dict[str, List[Tuple[int, int]]] = {}
    hub_nodes_set: Set[int] = set()
    hub_followers: Dict[int, List[int]] = {}
    deg = [0] * n

    # Assign stable community IDs per layer (correlated partially across layers to mimic real life)
    base_perm = list(range(n))

    for l_idx, layer in enumerate(spec.layers):
        edges: List[Tuple[int, int]] = []
        if layer.topology == "community_small_world":
            c = max(1, min(layer.num_communities, n))
            # Layer 0 uses contiguous communities; Layer 1+ partially permutes 35% of memberships
            # to create realistic cross-layer overlap tension!
            if l_idx == 0:
                membership = [i % c for i in range(n)]
            else:
                membership = []
                for i in range(n):
                    if rng.random() < 0.65:
                        membership.append((i // max(1, (n // c))) % c)
                    else:
                        membership.append(rng.randrange(c))
            comms: List[List[int]] = [[] for _ in range(c)]
            for i, cid in enumerate(membership):
                comms[cid].append(i)

            k_intra = max(1, layer.intra_degree)
            for cid, members in enumerate(comms):
                m = len(members)
                if m <= 1:
                    continue
                # Fast ring + random intra chords (O(m * k) deterministic & super fast)
                half_k = max(1, min(k_intra // 2, (m - 1) // 2))
                for idx_u, u in enumerate(members):
                    for step in range(1, half_k + 1):
                        v = members[(idx_u + step) % m]
                        if u < v:
                            edges.append((u, v))
                            deg[u] += 1
                            deg[v] += 1
                    # Extra random chord inside community
                    if k_intra > 2 * half_k and m > 3:
                        v = members[rng.randrange(m)]
                        if v != u:
                            a, b = (u, v) if u < v else (v, u)
                            edges.append((a, b))
                            deg[a] += 1
                            deg[b] += 1
                # Weak inter-community ties
                if c > 1 and layer.inter_degree > 0:
                    for u in members:
                        if rng.random() < 0.55:
                            other_c = (cid + rng.randint(1, c - 1)) % c
                            if comms[other_c]:
                                v = comms[other_c][rng.randrange(len(comms[other_c]))]
                                a, b = (u, v) if u < v else (v, u)
                                edges.append((a, b))
                                deg[a] += 1
                                deg[b] += 1

        elif layer.topology == "scale_free_hub":
            h_cnt = max(0, min(layer.hub_count, max(1, n // 10)))
            chosen_hubs = [i * max(1, n // max(h_cnt, 1)) for i in range(h_cnt)]
            chosen_hubs = [min(n - 1, h) for h in chosen_hubs]
            for h in chosen_hubs:
                hub_nodes_set.add(h)
                f_cnt = max(1, min(n - 1, int(n * layer.hub_follower_ratio)))
                # Sample followers across the entire population (global reach!)
                if f_cnt >= n - 1:
                    foll = [u for u in range(n) if u != h]
                else:
                    foll = rng.sample(base_perm, f_cnt)
                    foll = [u for u in foll if u != h]
                hub_followers[h] = foll
                for v in foll:
                    a, b = (h, v) if h < v else (v, h)
                    edges.append((a, b))
                    deg[a] += 1
                    deg[b] += 1
            # Optional background peer edges on public media
            if layer.intra_degree > 0:
                for u in range(n):
                    if u in hub_nodes_set:
                        continue
                    v = (u + rng.randint(1, max(1, min(64, n - 1)))) % n
                    if v != u:
                        a, b = (u, v) if u < v else (v, u)
                        edges.append((a, b))
                        deg[a] += 1
                        deg[b] += 1

        elif layer.topology == "spatial_grid":
            side = max(2, int(math.sqrt(n)))
            for u in range(n):
                r, col = divmod(u, side)
                for dr, dc in ((0, 1), (1, 0)):
                    nr, nc = r + dr, col + dc
                    v = nr * side + nc
                    if 0 <= v < n and nr < side and nc < side:
                        edges.append((u, v))
                        deg[u] += 1
                        deg[v] += 1

        elif layer.topology == "custom":
            for u, v in layer.custom_edges:
                if 0 <= u < n and 0 <= v < n and u != v:
                    a, b = (u, v) if u < v else (v, u)
                    edges.append((a, b))
                    deg[a] += 1
                    deg[b] += 1

        layer_edges[layer.name] = edges

    # Build explicit inter-graph bridges
    for br in spec.bridges:
        b_edges: List[Tuple[int, int]] = []
        num_bridges = max(1, int(n * br.bridge_ratio))
        bridge_nodes = rng.sample(base_perm, min(num_bridges, n))
        for u in bridge_nodes:
            for _ in range(br.edges_per_bridge):
                if br.bridge_type == "broadcast_channel" and hub_nodes_set:
                    # Bridge relays from nearby community cluster
                    v = (u + rng.randint(1, max(1, n // 8))) % n
                else:
                    v = rng.randrange(n)
                if v != u:
                    a, b = (u, v) if u < v else (v, u)
                    b_edges.append((a, b))
                    deg[a] += 1
                    deg[b] += 1
        bridge_edges[br.name] = b_edges

    deg_stats = compute_hub_skewness(deg)
    return MultiplexGraphInstance(
        spec=spec,
        num_agents=n,
        layer_edges=layer_edges,
        bridge_edges=bridge_edges,
        hub_nodes=sorted(hub_nodes_set),
        hub_followers=hub_followers,
        node_total_degree=deg,
        degree_stats=deg_stats,
        build_time_s=round(time.perf_counter() - t0, 4),
    )


@dataclass
class MultiplexPartitionResult:
    """Result of partitioning a multiplex graph across M distributed workers."""

    mode: str
    num_workers: int
    node_to_worker: List[int]
    worker_nodes: Dict[int, List[int]]
    stripped_hubs: List[int]
    total_weighted_comm_bytes: float
    cross_worker_weighted_bytes: float
    weighted_cut_ratio: float
    edge_cut_ratio_all: float
    edge_cut_ratio_non_hub: float
    partition_time_s: float

    def summary(self) -> Dict[str, Any]:
        sizes = [len(v) for v in self.worker_nodes.values()]
        return {
            "mode": self.mode,
            "num_workers": self.num_workers,
            "stripped_hubs": len(self.stripped_hubs),
            "min_worker_agents": min(sizes) if sizes else 0,
            "max_worker_agents": max(sizes) if sizes else 0,
            "weighted_cut_ratio": round(self.weighted_cut_ratio, 4),
            "edge_cut_ratio_all": round(self.edge_cut_ratio_all, 4),
            "edge_cut_ratio_non_hub": round(self.edge_cut_ratio_non_hub, 4),
            "total_weighted_mb": round(self.total_weighted_comm_bytes / (1024 * 1024), 4),
            "cross_worker_weighted_mb": round(self.cross_worker_weighted_bytes / (1024 * 1024), 4),
            "partition_time_s": round(self.partition_time_s, 4),
        }


def _weighted_label_propagation(
    num_nodes: int,
    weighted_adj: List[Dict[int, float]],
    active_nodes: Sequence[int],
    max_iters: int = 8,
    seed: int = 42,
) -> Dict[int, List[int]]:
    """Fast weighted Label Propagation on folded multiplex communication graph."""
    rng = random.Random(seed)
    labels = list(range(num_nodes))
    order = list(active_nodes)

    for _ in range(max_iters):
        rng.shuffle(order)
        changed = 0
        for u in order:
            neis = weighted_adj[u]
            if not neis:
                continue
            scores: Dict[int, float] = defaultdict(float)
            for v, w in neis.items():
                scores[labels[v]] += w
            best_lbl = max(scores.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            if best_lbl != labels[u]:
                labels[u] = best_lbl
                changed += 1
        if changed < max(1, int(0.005 * len(order))):
            break

    groups: Dict[int, List[int]] = defaultdict(list)
    for u in active_nodes:
        groups[labels[u]].append(u)
    return groups


def _pack_communities_to_workers(
    groups: Dict[int, List[int]],
    num_nodes: int,
    num_workers: int,
    stripped_hubs: Sequence[int],
    worker_weights: Optional[Sequence[float]] = None,
) -> Tuple[List[int], Dict[int, List[int]]]:
    """Balance community groups into M (possibly heterogeneous) workers using capacity-weighted greedy bin packing."""
    if worker_weights is not None and len(worker_weights) == num_workers and sum(worker_weights) > 0:
        tot_w = float(sum(worker_weights))
        norm_w = [max(0.01, float(w) / tot_w) for w in worker_weights]
        tot_nw = sum(norm_w)
        target_caps = [max(1.0, num_nodes * (w / tot_nw)) for w in norm_w]
    else:
        target_caps = [max(1.0, num_nodes / max(1, num_workers)) for _ in range(num_workers)]

    # Split communities larger than the smallest worker's target capacity (keeps fine packing balance)
    split_cap = max(1, int(math.ceil(min(target_caps))))
    chunks: List[List[int]] = []
    for members in groups.values():
        if len(members) <= split_cap:
            chunks.append(members)
        else:
            for i in range(0, len(members), split_cap):
                chunks.append(members[i : i + split_cap])

    chunks.sort(key=len, reverse=True)
    worker_nodes: Dict[int, List[int]] = {w: [] for w in range(num_workers)}
    node_to_worker = [0] * num_nodes

    for ch in chunks:
        # Pick worker with lowest relative load ratio len / target_cap (exact equal-load when homogeneous!)
        best_w = min(range(num_workers), key=lambda w: (len(worker_nodes[w]) + 0.5 * len(ch)) / target_caps[w])
        worker_nodes[best_w].extend(ch)
        for u in ch:
            node_to_worker[u] = best_w

    # Place stripped hub primaries on highest-capacity / least-loaded workers first
    ranked_workers = sorted(range(num_workers), key=lambda w: -target_caps[w])
    for idx, h in enumerate(stripped_hubs):
        w = ranked_workers[idx % num_workers]
        worker_nodes[w].append(h)
        node_to_worker[h] = w

    return node_to_worker, worker_nodes


def partition_multiplex_graph(
    graph: MultiplexGraphInstance,
    num_workers: int = 4,
    mode: str = "v3_multiplex_hub_strip",
    hub_degree_threshold: Optional[int] = None,
    seed: int = 42,
    worker_weights: Optional[Sequence[float]] = None,
) -> MultiplexPartitionResult:
    """Partition a multiplex graph using v0 (random), v2 (single-layer), or v3 (weighted folding + hub strip).

    Modes:
      - 'v0_random': Uniform random assignment across workers (naive baseline).
      - 'v2_single_layer': Static LP on layer 0 only without hub stripping (ssinfra v2 baseline).
      - 'v3_multiplex_folded': Weighted folding across all layers + bridges, no hub stripping.
      - 'v3_multiplex_hub_strip': Weighted folding + automatic Super-Hub stripping (Vertex-Cut mirrors).
    """
    t0 = time.perf_counter()
    n = graph.num_agents
    num_workers = max(1, num_workers)

    # Identify super-hubs automatically if hub stripping is enabled
    stripped_hubs: Set[int] = set()
    if mode == "v3_multiplex_hub_strip":
        if hub_degree_threshold is None:
            mean_d = graph.degree_stats["mean_degree"]
            std_d = graph.degree_stats["std_degree"]
            hub_degree_threshold = max(64, int(mean_d + 4.0 * std_d))
        for u, d in enumerate(graph.node_total_degree):
            if d >= hub_degree_threshold:
                stripped_hubs.add(u)

    if mode == "v0_random":
        rng = random.Random(seed + 101)
        order = list(range(n))
        rng.shuffle(order)
        worker_nodes = {w: [] for w in range(num_workers)}
        node_to_worker = [0] * n
        for idx, u in enumerate(order):
            w = idx % num_workers
            worker_nodes[w].append(u)
            node_to_worker[u] = w
    else:
        weighted_adj: List[Dict[int, float]] = [defaultdict(float) for _ in range(n)]
        layer_spec_map = {l.name: l for l in graph.spec.layers}
        bridge_spec_map = {b.name: b for b in graph.spec.bridges}

        if mode == "v2_single_layer":
            # v2 only saw the first layer without communication weighting or hub stripping
            first_layer_name = graph.spec.layers[0].name
            for u, v in graph.layer_edges.get(first_layer_name, []):
                weighted_adj[u][v] += 1.0
                weighted_adj[v][u] += 1.0
        else:
            # v3 Weighted Multiplex Folding: w(u, v) = Sum_g f_g * b_g * I[(u, v) in E_g]
            for lname, edges in graph.layer_edges.items():
                lspec = layer_spec_map[lname]
                w_edge = float(lspec.interaction_freq) * float(lspec.msg_bytes)
                for u, v in edges:
                    if u in stripped_hubs or v in stripped_hubs:
                        continue
                    weighted_adj[u][v] += w_edge
                    weighted_adj[v][u] += w_edge
            for bname, edges in graph.bridge_edges.items():
                bspec = bridge_spec_map[bname]
                w_edge = float(bspec.interaction_freq) * float(bspec.msg_bytes)
                for u, v in edges:
                    if u in stripped_hubs or v in stripped_hubs:
                        continue
                    weighted_adj[u][v] += w_edge
                    weighted_adj[v][u] += w_edge

        active_nodes = [u for u in range(n) if u not in stripped_hubs]
        groups = _weighted_label_propagation(n, weighted_adj, active_nodes, max_iters=8, seed=seed)
        node_to_worker, worker_nodes = _pack_communities_to_workers(
            groups, n, num_workers, sorted(stripped_hubs), worker_weights=worker_weights
        )

    # Evaluate exact cut ratios and expected cross-worker weighted bytes
    layer_spec_map = {l.name: l for l in graph.spec.layers}
    bridge_spec_map = {b.name: b for b in graph.spec.bridges}

    tot_edges_all = 0
    cross_edges_all = 0
    tot_edges_non_hub = 0
    cross_edges_non_hub = 0
    tot_w_bytes = 0.0
    cross_w_bytes = 0.0
    all_hub_set = set(graph.hub_nodes)

    for lname, edges in graph.layer_edges.items():
        lspec = layer_spec_map[lname]
        w_edge = float(lspec.interaction_freq) * float(lspec.msg_bytes)
        for u, v in edges:
            tot_edges_all += 1
            tot_w_bytes += w_edge
            is_cross = node_to_worker[u] != node_to_worker[v]
            is_hub_edge = (u in all_hub_set) or (v in all_hub_set)
            if not is_hub_edge:
                tot_edges_non_hub += 1
                if is_cross:
                    cross_edges_non_hub += 1
            if is_cross:
                cross_edges_all += 1
                # If hub is stripped into local mirrors, cross-node edge weight is replaced by O(M) mirror sync
                if not ((u in stripped_hubs) or (v in stripped_hubs)):
                    cross_w_bytes += w_edge

    # Add O(M) mirror broadcast bytes for stripped hubs
    for h in stripped_hubs:
        cross_w_bytes += max(0, num_workers - 1) * 220.0 * 0.85

    for bname, edges in graph.bridge_edges.items():
        bspec = bridge_spec_map[bname]
        w_edge = float(bspec.interaction_freq) * float(bspec.msg_bytes)
        for u, v in edges:
            tot_edges_all += 1
            tot_edges_non_hub += 1
            tot_w_bytes += w_edge
            if node_to_worker[u] != node_to_worker[v]:
                cross_edges_all += 1
                cross_edges_non_hub += 1
                cross_w_bytes += w_edge

    return MultiplexPartitionResult(
        mode=mode,
        num_workers=num_workers,
        node_to_worker=node_to_worker,
        worker_nodes=worker_nodes,
        stripped_hubs=sorted(stripped_hubs),
        total_weighted_comm_bytes=tot_w_bytes,
        cross_worker_weighted_bytes=cross_w_bytes,
        weighted_cut_ratio=cross_w_bytes / max(tot_w_bytes, 1.0),
        edge_cut_ratio_all=cross_edges_all / max(tot_edges_all, 1),
        edge_cut_ratio_non_hub=cross_edges_non_hub / max(tot_edges_non_hub, 1),
        partition_time_s=time.perf_counter() - t0,
    )


def encode_batched_envelope(messages: Sequence[Dict[str, Any]], compress: bool = True) -> bytes:
    """Pack cross-worker messages into a single compressed binary envelope (v3 optimization)."""
    raw = json.dumps(messages, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if not compress:
        return raw
    return zlib.compress(raw, level=3)


def decode_batched_envelope(payload: bytes, compressed: bool = True) -> List[Dict[str, Any]]:
    raw = zlib.decompress(payload) if compressed else payload
    return json.loads(raw.decode("utf-8"))
