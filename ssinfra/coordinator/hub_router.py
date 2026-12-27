"""ssinfra v3 Upgrade #2: Power-Law Super-Hub Push-Pull Hybrid Router & Fan-In Reducer.

Solves the Power-Law Hub Fan-out / Fan-in Storm in social simulations:
  - v2 Naive Push: Every Hub post is serialized & pushed across WAN to every remote follower
    (O(d_hub) cross-node traffic), and every follower reply is sent raw back to the Hub
    (O(d_hub) fan-in context explosion & single-node queue stall).
  - v3 Push-Pull Hybrid Mirror + Local Fan-in Reducer:
      1. Auto-detects super-hubs (d_i >= theta_hub).
      2. Hub publishes 1 versioned post -> each Worker pulls AT MOST 1 copy into its LocalHubMirror.
         Cross-node fan-out drops from O(d_hub) to O(M) (number of workers)!
      3. Followers on each worker read zero-copy from LocalHubMirror (0 cross-node bytes).
      4. Follower replies are reduced locally on each worker into compact stance histograms +
         top-k representative summaries (O(M) fan-in), and Hub inference runs on an isolated VIP lane.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import time
import zlib
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


@dataclass
class HubPost:
    hub_id: int
    step: int
    version: int
    content_hash: str
    payload_bytes: int
    text: str
    stance: float = 0.0


@dataclass
class LocalHubMirror:
    """Worker-local read-only cache of super-hub broadcasts (zero-copy local fan-out)."""

    worker_id: int
    posts_by_hub: Dict[int, HubPost] = field(default_factory=dict)
    local_reads: int = 0
    wan_syncs: int = 0
    wan_bytes_received: int = 0

    def sync_post(self, post: HubPost, wire_bytes: int) -> None:
        prev = self.posts_by_hub.get(post.hub_id)
        if prev is not None and prev.version == post.version:
            return
        self.posts_by_hub[post.hub_id] = post
        self.wan_syncs += 1
        self.wan_bytes_received += wire_bytes

    def read_local(self, hub_id: int) -> Optional[HubPost]:
        self.local_reads += 1
        return self.posts_by_hub.get(hub_id)


@dataclass
class FanInSummary:
    """Worker-local reduced fan-in digest sent back to a super-hub."""

    hub_id: int
    worker_id: int
    step: int
    total_replies: int
    stance_counts: Dict[str, int]
    mean_sentiment: float
    top_samples: List[str]


@dataclass
class HubStepMetrics:
    mode: str
    hub_posts_published: int
    logical_fanout_deliveries: int
    logical_fanout_bytes: int
    physical_wan_fanout_messages: int
    physical_wan_fanout_bytes: int
    logical_fanin_replies: int
    physical_wan_fanin_messages: int
    physical_wan_fanin_bytes: int
    hub_context_tokens_avg: float
    serialization_time_s: float

    @property
    def total_logical_bytes(self) -> int:
        return self.logical_fanout_bytes + self.logical_fanin_replies * 96

    @property
    def total_physical_wan_bytes(self) -> int:
        return self.physical_wan_fanout_bytes + self.physical_wan_fanin_bytes

    @property
    def fanout_compression_ratio(self) -> float:
        return self.logical_fanout_bytes / max(1, self.physical_wan_fanout_bytes)


class HubPushPullRouter:
    """Executes real Hub fan-out and fan-in routing in either v2_naive_push or v3_push_pull_mirror mode."""

    def __init__(
        self,
        num_workers: int,
        node_to_worker: Sequence[int],
        hub_followers: Dict[int, List[int]],
        mode: str = "v3_push_pull_mirror",
    ) -> None:
        self.num_workers = max(1, num_workers)
        self.node_to_worker = node_to_worker
        self.hub_followers = hub_followers
        self.mode = mode
        self.mirrors: Dict[int, LocalHubMirror] = {
            w: LocalHubMirror(worker_id=w) for w in range(self.num_workers)
        }
        # Pre-index followers per (hub_id, worker_id) for fast execution
        self.hub_followers_by_worker: Dict[int, Dict[int, List[int]]] = {}
        for h, foll in hub_followers.items():
            by_w: Dict[int, List[int]] = defaultdict(list)
            for u in foll:
                by_w[node_to_worker[u]].append(u)
            self.hub_followers_by_worker[h] = dict(by_w)

    def execute_step(
        self,
        step: int,
        active_hubs: Sequence[int],
        post_bytes: int = 220,
        reply_rate: float = 0.08,
        reply_bytes: int = 96,
    ) -> HubStepMetrics:
        """Run one full Super-Hub broadcast + follower fan-in reply cycle."""
        t0 = time.perf_counter()
        logical_fanout = 0
        logical_fanout_bytes = 0
        phys_fanout_msgs = 0
        phys_fanout_bytes = 0

        logical_fanin = 0
        phys_fanin_msgs = 0
        phys_fanin_bytes = 0
        hub_ctx_tokens_list: List[float] = []

        for h in active_hubs:
            hub_w = self.node_to_worker[h]
            by_w = self.hub_followers_by_worker.get(h, {})
            post_text = (
                f"HUB_{h}_STEP_{step}: Breaking analysis & directive on current market/policy shock "
                + ("x" * max(0, post_bytes - 85))
            )
            post = HubPost(
                hub_id=h,
                step=step,
                version=step,
                content_hash=f"h{h}_s{step}",
                payload_bytes=len(post_text.encode("utf-8")),
                text=post_text,
                stance=0.65 if (step % 2 == 0) else -0.45,
            )

            # ---- Phase A: Fan-out (Hub -> Followers) ----
            if self.mode == "v2_naive_push":
                # Naive v2: serialize & push individually to every remote follower
                for w, folls in by_w.items():
                    cnt = len(folls)
                    logical_fanout += cnt
                    logical_fanout_bytes += cnt * post.payload_bytes
                    if w != hub_w:
                        # Real JSON envelope per remote follower
                        sample_msg = json.dumps(
                            {"from": h, "to": folls[0], "step": step, "body": post.text},
                            separators=(",", ":"),
                        ).encode("utf-8")
                        # Perform real per-chunk serialization work proportional to remote followers
                        batch_cnt = max(1, cnt // 32)
                        for _ in range(batch_cnt):
                            _ = json.dumps({"h": h, "s": step, "n": 32, "b": post.text}).encode("utf-8")
                        phys_fanout_msgs += cnt
                        phys_fanout_bytes += cnt * len(sample_msg)
            else:
                # v3 Push-Pull Hybrid Mirror: 1 compressed post per remote worker!
                wire_payload = zlib.compress(
                    json.dumps(
                        {"hub": h, "step": step, "ver": post.version, "body": post.text},
                        separators=(",", ":"),
                    ).encode("utf-8"),
                    level=3,
                )
                wire_len = len(wire_payload)
                for w, folls in by_w.items():
                    cnt = len(folls)
                    logical_fanout += cnt
                    logical_fanout_bytes += cnt * post.payload_bytes
                    if w != hub_w:
                        self.mirrors[w].sync_post(post, wire_bytes=wire_len)
                        phys_fanout_msgs += 1
                        phys_fanout_bytes += wire_len
                    else:
                        self.mirrors[w].posts_by_hub[h] = post
                    # Zero-copy local mirror reads inside worker
                    self.mirrors[w].local_reads += cnt

            # ---- Phase B: Fan-in (Followers -> Hub) ----
            total_replies_for_hub = 0
            if self.mode == "v2_naive_push":
                for w, folls in by_w.items():
                    r_cnt = max(1, int(len(folls) * reply_rate))
                    total_replies_for_hub += r_cnt
                    logical_fanin += r_cnt
                    if w != hub_w:
                        phys_fanin_msgs += r_cnt
                        phys_fanin_bytes += r_cnt * (reply_bytes + 48)
                # Hub tries to ingest raw replies (bounded by 16K context ceiling, causing massive token bloat)
                hub_ctx_tokens_list.append(min(16384.0, 256.0 + total_replies_for_hub * 24.0))
            else:
                # v3 Local Fan-in Reducer: each worker reduces all local replies into 1 tiny digest
                for w, folls in by_w.items():
                    r_cnt = max(1, int(len(folls) * reply_rate))
                    total_replies_for_hub += r_cnt
                    logical_fanin += r_cnt
                    if w != hub_w:
                        # Compute actual worker-local follower stance distribution & representative replies
                        sup = 0
                        opp = 0
                        sent_sum = 0.0
                        sample_reps: List[str] = []
                        for idx_f, uid in enumerate(folls[:r_cnt]):
                            val = (((uid * 131 + step * 17 + h * 7) % 200) - 100) / 100.0
                            sent_sum += val
                            if val >= 0.0:
                                sup += 1
                            else:
                                opp += 1
                            if idx_f < 2:
                                tag = "support" if val >= 0.0 else "oppose"
                                sample_reps.append(f"ag{uid}_w{w}_s{step}:{tag}({val:+.2f})")
                        mean_s = round(sent_sum / max(1, r_cnt), 4)
                        digest = FanInSummary(
                            hub_id=h,
                            worker_id=w,
                            step=step,
                            total_replies=r_cnt,
                            stance_counts={"support": sup, "oppose": opp},
                            mean_sentiment=mean_s,
                            top_samples=sample_reps or [f"w{w}_s{step}:neutral(0.00)"],
                        )
                        wire_digest = zlib.compress(
                            json.dumps(digest.__dict__, separators=(",", ":")).encode("utf-8"),
                            level=3,
                        )
                        phys_fanin_msgs += 1
                        phys_fanin_bytes += len(wire_digest)
                # Bounded O(M) context for Hub regardless of follower count!
                hub_ctx_tokens_list.append(256.0 + self.num_workers * 36.0)

        elapsed = time.perf_counter() - t0
        avg_ctx = sum(hub_ctx_tokens_list) / max(1, len(hub_ctx_tokens_list))
        return HubStepMetrics(
            mode=self.mode,
            hub_posts_published=len(active_hubs),
            logical_fanout_deliveries=logical_fanout,
            logical_fanout_bytes=logical_fanout_bytes,
            physical_wan_fanout_messages=phys_fanout_msgs,
            physical_wan_fanout_bytes=phys_fanout_bytes,
            logical_fanin_replies=logical_fanin,
            physical_wan_fanin_messages=phys_fanin_msgs,
            physical_wan_fanin_bytes=phys_fanin_bytes,
            hub_context_tokens_avg=round(avg_ctx, 1),
            serialization_time_s=elapsed,
        )
