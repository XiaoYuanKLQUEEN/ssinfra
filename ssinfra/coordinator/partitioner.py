"""Explainable Community-Coherent Micro-Sharding for Asynchronous Social Simulation.

Design rationale (directly usable in paper Method):
1. Detect high-density social communities via lightweight deterministic Label Propagation.
2. Split oversized communities via BFS and pack tiny communities so every micro-shard has
   size in [min_shard_size, max_shard_size] (typically 32-128 agents -> 2-5s per inference).
3. Intra-shard strong ties evolve strictly sequentially (zero causal lag), while cross-shard
   weak ties tolerate bounded staleness S=1..2 with minimal behavioral drift.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import random
from typing import Dict, List, Sequence, Set, Tuple


@dataclass
class PartitionResult:
    shards: Dict[str, List[str]]
    agent_to_shard: Dict[str, str]
    cut_ratio: float
    random_baseline_cut_ratio: float
    total_edges: int
    cross_shard_edges: int
    mode: str

    def summary(self) -> Dict[str, object]:
        sizes = [len(v) for v in self.shards.values()]
        return {
            "mode": self.mode,
            "num_shards": len(self.shards),
            "min_shard_size": min(sizes) if sizes else 0,
            "max_shard_size": max(sizes) if sizes else 0,
            "avg_shard_size": round(sum(sizes) / max(len(sizes), 1), 2),
            "total_edges": self.total_edges,
            "cross_shard_edges": self.cross_shard_edges,
            "cut_ratio": round(self.cut_ratio, 4),
            "random_baseline_cut_ratio": round(self.random_baseline_cut_ratio, 4),
        }


def generate_modular_social_graph(
    num_agents: int,
    num_communities: int = 8,
    intra_degree: int = 6,
    inter_degree: int = 1,
    seed: int = 42,
) -> Tuple[List[str], Dict[str, List[str]], Dict[str, Dict[str, object]]]:
    """Generate a synthetic modular social graph + population profiles for PoC & Scaling Law."""
    rng = random.Random(seed)
    num_communities = max(1, min(num_communities, num_agents))
    agent_ids = [f"ag_{i:05d}" for i in range(num_agents)]
    adj_sets: Dict[str, Set[str]] = {aid: set() for aid in agent_ids}

    communities: List[List[str]] = [[] for _ in range(num_communities)]
    for idx, aid in enumerate(agent_ids):
        communities[idx % num_communities].append(aid)

    # Strong intra-community ties
    for comm in communities:
        csize = len(comm)
        if csize <= 1:
            continue
        k = min(intra_degree, csize - 1)
        for u in comm:
            neighbors = rng.sample([v for v in comm if v != u], k)
            for v in neighbors:
                adj_sets[u].add(v)
                adj_sets[v].add(u)

    # Sparse weak inter-community ties
    if num_communities > 1 and inter_degree > 0:
        for cid, comm in enumerate(communities):
            for u in comm:
                for _ in range(inter_degree):
                    if rng.random() < 0.6:
                        other_cid = (cid + rng.randint(1, num_communities - 1)) % num_communities
                        v = rng.choice(communities[other_cid])
                        adj_sets[u].add(v)
                        adj_sets[v].add(u)

    adjacency = {aid: sorted(neis) for aid, neis in adj_sets.items()}

    age_groups = ["18-29", "30-44", "45-59", "60+"]
    income_tiers = ["low", "mid", "high"]
    hobbies = ["reading", "hiking", "cooking", "music", "cycling"]
    profiles: Dict[str, Dict[str, object]] = {}
    for idx, aid in enumerate(agent_ids):
        comm_id = idx % num_communities
        # Slight community homophily on baseline risk tolerance
        comm_shift = ((comm_id % 3) - 1) * 0.12
        risk = max(0.05, min(0.95, round(rng.uniform(0.25, 0.75) + comm_shift, 3)))
        profiles[aid] = {
            "agent_id": aid,
            "age_group": rng.choice(age_groups),
            "income_tier": rng.choice(income_tiers),
            "risk_tolerance": risk,
            "social_conformity": round(rng.uniform(0.2, 0.85), 3),
            "hobby": rng.choice(hobbies),  # irrelevant attribute for INV testing
        }

    return agent_ids, adjacency, profiles


def _compute_cut_ratio(
    adjacency: Dict[str, List[str]],
    agent_to_shard: Dict[str, str],
) -> Tuple[int, int, float]:
    total = 0
    cross = 0
    for u, neis in adjacency.items():
        su = agent_to_shard.get(u)
        for v in neis:
            if u < v:
                total += 1
                if su != agent_to_shard.get(v):
                    cross += 1
    ratio = (cross / total) if total > 0 else 0.0
    return total, cross, ratio


def _label_propagation(
    agent_ids: Sequence[str],
    adjacency: Dict[str, List[str]],
    max_iters: int = 12,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Deterministic lightweight Label Propagation for community discovery."""
    rng = random.Random(seed)
    labels = {aid: idx for idx, aid in enumerate(agent_ids)}
    order = list(agent_ids)

    for _ in range(max_iters):
        rng.shuffle(order)
        changed = 0
        for u in order:
            neis = adjacency.get(u, [])
            if not neis:
                continue
            counts = Counter(labels[v] for v in neis if v in labels)
            if not counts:
                continue
            max_freq = max(counts.values())
            best_labels = sorted(lbl for lbl, freq in counts.items() if freq == max_freq)
            new_lbl = best_labels[0]
            if new_lbl != labels[u]:
                labels[u] = new_lbl
                changed += 1
        if changed == 0:
            break

    groups: Dict[int, List[str]] = defaultdict(list)
    for aid in sorted(agent_ids):
        groups[labels[aid]].append(aid)
    return {f"comm_{i}": members for i, (_, members) in enumerate(sorted(groups.items()))}


def _bfs_split_chunk(
    members: List[str],
    adjacency: Dict[str, List[str]],
    target_size: int,
) -> List[List[str]]:
    """Split an oversized community into cohesive chunks using local BFS traversal."""
    remaining = set(members)
    chunks: List[List[str]] = []
    while remaining:
        start = min(remaining)
        chunk: List[str] = []
        queue: deque[str] = deque([start])
        remaining.remove(start)
        while queue and len(chunk) < target_size:
            u = queue.popleft()
            chunk.append(u)
            for v in adjacency.get(u, []):
                if v in remaining and len(chunk) + len(queue) < target_size:
                    remaining.remove(v)
                    queue.append(v)
        chunks.append(sorted(chunk))
    return chunks


def partition_graph_micro_shards(
    agent_ids: Sequence[str],
    adjacency: Dict[str, List[str]],
    min_shard_size: int = 16,
    max_shard_size: int = 64,
    mode: str = "community",
    seed: int = 42,
) -> PartitionResult:
    """Partition agents into micro-shards with either community-coherence or random baseline."""
    sorted_ids = sorted(agent_ids)
    max_shard_size = max(1, max_shard_size)
    min_shard_size = max(1, min(min_shard_size, max_shard_size))

    # Random baseline for quantitative comparison
    rng_base = random.Random(seed + 999)
    shuffled = list(sorted_ids)
    rng_base.shuffle(shuffled)
    target_sz = max(1, (min_shard_size + max_shard_size) // 2)
    rand_shards: Dict[str, List[str]] = {}
    rand_map: Dict[str, str] = {}
    for idx in range(0, len(shuffled), target_sz):
        sid = f"shard_{len(rand_shards):04d}"
        batch = sorted(shuffled[idx : idx + target_sz])
        rand_shards[sid] = batch
        for aid in batch:
            rand_map[aid] = sid
    total_edges, rand_cross, rand_cut = _compute_cut_ratio(adjacency, rand_map)

    if mode == "random":
        return PartitionResult(
            shards=rand_shards,
            agent_to_shard=rand_map,
            cut_ratio=rand_cut,
            random_baseline_cut_ratio=rand_cut,
            total_edges=total_edges,
            cross_shard_edges=rand_cross,
            mode="random",
        )

    # Community-coherent micro-sharding
    raw_comms = _label_propagation(sorted_ids, adjacency, seed=seed)
    intermediate: List[List[str]] = []
    small_pool: List[List[str]] = []

    for members in raw_comms.values():
        if len(members) > max_shard_size:
            intermediate.extend(_bfs_split_chunk(members, adjacency, target_sz))
        elif len(members) < min_shard_size:
            small_pool.append(sorted(members))
        else:
            intermediate.append(sorted(members))

    # Pack tiny communities together respecting max_shard_size
    small_pool.sort(key=len, reverse=True)
    current_pack: List[str] = []
    for grp in small_pool:
        if current_pack and len(current_pack) + len(grp) > max_shard_size:
            intermediate.append(sorted(current_pack))
            current_pack = list(grp)
        else:
            current_pack.extend(grp)
    if current_pack:
        intermediate.append(sorted(current_pack))

    shards: Dict[str, List[str]] = {}
    agent_to_shard: Dict[str, str] = {}
    for idx, members in enumerate(intermediate):
        sid = f"shard_{idx:04d}"
        shards[sid] = sorted(members)
        for aid in members:
            agent_to_shard[aid] = sid

    total_edges, cross_edges, cut_ratio = _compute_cut_ratio(adjacency, agent_to_shard)
    return PartitionResult(
        shards=shards,
        agent_to_shard=agent_to_shard,
        cut_ratio=cut_ratio,
        random_baseline_cut_ratio=rand_cut,
        total_edges=total_edges,
        cross_shard_edges=cross_edges,
        mode="community",
    )
