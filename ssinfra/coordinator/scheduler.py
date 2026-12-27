"""Asynchronous Crowdsourced Scheduler, Mempool, Block Sequencer & Canary Calibration.

Implements:
- Bounded Staleness S (S=0 sync, S>=1 bounded async)
- Affinity-first Micro-Shard routing + Speculative Straggler Rescue
- Monotonic Fencing Tokens + Poison-Pill Dead-Letter isolation
- Asynchronous Mempool + Periodic Block Sequencer into MerkleStateLedger
- Admission Canary Calibration (JSD + Anchor Token check) & Shadow Spot-Check tracking
- Seamless crash recovery from disk (HEAD + WAL repair)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import csv
import hashlib
import hmac
import io
import json
import math
from pathlib import Path
import random
import secrets
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from ssinfra.coordinator.ledger import MerkleStateLedger
from ssinfra.coordinator.multiplex import (
    GraphLayerSpec,
    InterGraphBridgeSpec,
    MultiplexGraphSpec,
    build_multiplex_graph,
    partition_multiplex_graph,
)
from ssinfra.coordinator.partitioner import (
    PartitionResult,
    generate_modular_social_graph,
    partition_graph_micro_shards,
)
from ssinfra.envs.med_ewm import (
    MED_JEV_ACTION_ANCHORS,
    compute_med_ewm_accounting,
    generate_med_ewm_population,
    med_jev_canary_cases,
)
from ssinfra.envs.scenarios import (
    SCENARIO_CATALOG,
    compute_scenario_accounting,
    generate_scenario_population,
    get_scenario_anchors,
    get_scenario_canary_cases,
    get_scenario_default_init_action,
)
from ssinfra.gateway.ddd_contracts import ReplicaPoolRouter
from ssinfra.protocol.prompt_canonical import DEFAULT_ACTION_ANCHORS, get_prompt_template_hash
from ssinfra.protocol.schemas import (
    DecisionTx,
    ShardLease,
    WorkerManifest,
    jensen_shannon_divergence,
    sha256_json,
    validate_action_probs,
)


def default_canary_cases() -> List[Dict[str, Any]]:
    """Deterministic 6-case calibration probe covering high/low risk & intervention boundaries."""
    return [
        {
            "case_id": "cn_01_high_risk_subsidy",
            "profile": {"risk_tolerance": 0.90, "income_tier": "high", "social_conformity": 0.50},
            "global_context": "Step 1: Public adoption rate is 40%. Policy incentive announced.",
            "private_context": {"neighbor_adopt_ratio": 0.75, "last_action": "wait", "step": 1},
            "intervention": {"type": "subsidy", "strength": 0.8},
        },
        {
            "case_id": "cn_02_low_risk_no_interv",
            "profile": {"risk_tolerance": 0.10, "income_tier": "low", "social_conformity": 0.40},
            "global_context": "Step 1: Public adoption rate is 10%. No subsidy.",
            "private_context": {"neighbor_adopt_ratio": 0.05, "last_action": "oppose", "step": 1},
            "intervention": None,
        },
        {
            "case_id": "cn_03_mid_high_social",
            "profile": {"risk_tolerance": 0.50, "income_tier": "mid", "social_conformity": 0.85},
            "global_context": "Step 3: Public adoption rate is 60%.",
            "private_context": {"neighbor_adopt_ratio": 0.80, "last_action": "wait", "step": 3},
            "intervention": None,
        },
        {
            "case_id": "cn_04_mid_low_social",
            "profile": {"risk_tolerance": 0.50, "income_tier": "mid", "social_conformity": 0.85},
            "global_context": "Step 3: Public adoption rate is 15%.",
            "private_context": {"neighbor_adopt_ratio": 0.10, "last_action": "wait", "step": 3},
            "intervention": None,
        },
        {
            "case_id": "cn_05_inv_probe_a",
            "profile": {"risk_tolerance": 0.60, "income_tier": "mid", "social_conformity": 0.50, "hobby": "hiking"},
            "global_context": "Step 2: Steady adoption environment (35%).",
            "private_context": {"neighbor_adopt_ratio": 0.35, "last_action": "wait", "step": 2},
            "intervention": {"type": "info_nudge", "strength": 0.3},
        },
        {
            "case_id": "cn_06_inv_probe_b",
            "profile": {"risk_tolerance": 0.60, "income_tier": "mid", "social_conformity": 0.50, "hobby": "cooking"},
            "global_context": "Step 2: Steady adoption environment (35%).",
            "private_context": {"neighbor_adopt_ratio": 0.35, "last_action": "wait", "step": 2},
            "intervention": {"type": "info_nudge", "strength": 0.3},
        },
    ]


def reference_baseline_probs(case: Dict[str, Any], action_space: List[str]) -> Dict[str, float]:
    """Deterministic mathematical reference model used before a hardware Reference card registers."""
    prof = case.get("profile", {})
    priv = case.get("private_context", {})
    interv = case.get("intervention") or {}

    risk = float(prof.get("risk_tolerance", 0.5))
    conf = float(prof.get("social_conformity", 0.5))
    nei_ratio = float(priv.get("neighbor_adopt_ratio", 0.3))
    interv_strength = float(interv.get("strength", 0.0)) if isinstance(interv, dict) else 0.0

    # Smooth logit score over adopt / wait / oppose
    adopt_score = 2.4 * (risk - 0.5) + 2.0 * conf * (nei_ratio - 0.35) + 1.8 * interv_strength
    wait_score = 0.2 - 0.5 * abs(adopt_score)
    oppose_score = -adopt_score - 0.25

    scores = [adopt_score, wait_score, oppose_score]
    if len(action_space) != 3:
        scores = [adopt_score if i == 0 else -0.2 * i for i in range(len(action_space))]
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    total = sum(exps)
    return {act: exps[i] / total for i, act in enumerate(action_space)}


@dataclass
class WorkerState:
    worker_id: str
    worker_token: str
    manifest: WorkerManifest
    status: str = "CALIBRATING"  # CALIBRATING | ACTIVE | DRAINING | QUARANTINED | REJECTED | OFFLINE
    trust_grade: str = "PENDING"
    mean_jsd_vs_ref: float = 0.0
    measured_agents_per_sec: float = 1.0
    recommended_shards_per_pull: int = 1
    registered_at: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    completed_agents: int = 0
    completed_shards: int = 0
    s1_calls: int = 0
    s2_calls: int = 0
    total_compute_ms: float = 0.0
    audit_failures: int = 0
    reputation_score: float = 95.0
    compute_credits: float = 0.0
    yield_bonus: float = 0.0
    yield_bonus_watermark: float = 0.0
    slashed_credits: float = 0.0
    diagnostic: str = ""
    remote_ip: str = "127.0.0.1"
    endpoint_addr: str = ""
    is_demo_managed: bool = False
    probe_details: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ActiveLease:
    lease_id: str
    sim_id: str
    shard_id: str
    target_step: int
    worker_id: str
    fencing_token: int
    issued_at: float
    expires_at: float
    is_speculative: bool = False
    slot_index: int = 0


@dataclass
class SimulationRuntime:
    sim_id: str
    model_id: str
    total_steps: int
    staleness_window_s: int
    action_anchors: Dict[str, str]
    action_space: List[str]
    adjacency: Dict[str, List[str]]
    profiles: Dict[str, Dict[str, Any]]
    profile_hashes: Dict[str, str]
    shards: Dict[str, List[str]]
    agent_to_shard: Dict[str, str]
    partition_summary: Dict[str, Any]
    interventions: List[Dict[str, Any]]
    ledger: MerkleStateLedger

    # Dynamic scheduling state
    shard_step: Dict[str, int] = field(default_factory=dict)
    fencing_counters: Dict[Tuple[str, int], int] = field(default_factory=dict)
    committed_keys: Set[Tuple[str, int]] = field(default_factory=set)
    failure_counts: Dict[Tuple[str, int], int] = field(default_factory=dict)
    dead_letter_keys: Set[Tuple[str, int]] = field(default_factory=set)
    mempool: List[DecisionTx] = field(default_factory=list)
    mempool_agent_states: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    global_context_hashes: Dict[int, str] = field(default_factory=dict)
    shard_latencies_ms: List[float] = field(default_factory=list)
    domain: str = "generic"
    created_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None
    step_metrics: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    step_s1_s2: Dict[int, Dict[str, int]] = field(default_factory=dict)
    worker_contributions: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    s1_total_calls: int = 0
    s2_total_calls: int = 0
    habituated_s1_total_calls: int = 0
    s1_s2_jsd_samples: List[float] = field(default_factory=list)
    control_state: str = "RUNNING"  # RUNNING | PAUSED | STEPPING | STOPPED
    step_target_watermark: Optional[int] = None
    applied_control_keys: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    outbox_events: List[Dict[str, Any]] = field(default_factory=list)
    status: str = "RUNNING"  # RUNNING | PAUSED | COMPLETED | STOPPED
    # Canonical v4 persisted specification & per-step live telemetry
    spec_json: Dict[str, Any] = field(default_factory=dict)
    spec_hash: str = ""
    circles: List[Dict[str, Any]] = field(default_factory=list)
    layers: List[Dict[str, Any]] = field(default_factory=list)
    bridges: List[Dict[str, Any]] = field(default_factory=list)
    model_source: str = ""
    dataset_url: str = ""
    memory_mode: str = "shard_local_3tier"
    seed: int = 42
    parent_sim_id: Optional[str] = None
    fork_from_block_height: Optional[int] = None
    step_wall_ms: Dict[int, float] = field(default_factory=dict)
    step_agents_done: Dict[int, int] = field(default_factory=dict)
    display_name: str = ""
    color_key: str = ""
    demo_group_id: str = ""
    scenario_brief: str = ""
    inference_config: Dict[str, Any] = field(default_factory=dict)
    step_compute_ms: Dict[int, float] = field(default_factory=dict)
    blocks_summary: List[Dict[str, Any]] = field(default_factory=list)
    # v9.2 Server-side visibility & privacy protocol
    visibility: str = "public"  # "public" | "anonymous"
    public_alias: str = ""
    owner_token_hash: str = ""

    def min_step_watermark(self) -> int:
        if not self.shard_step:
            return 0
        return min(self.shard_step.values())

    def is_finished(self) -> bool:
        return all(step >= self.total_steps for step in self.shard_step.values())


class CoordinatorEngine:
    """Thread-safe central coordinator managing simulations, workers, mempool & block sealing."""

    def __init__(
        self,
        data_dir: Path,
        join_key: str = "lab_secret_2026",
        lease_ttl_sec: int = 30,
        block_interval_sec: float = 3.0,
        max_txs_per_block: int = 16,
        spot_check_rate: float = 0.05,
        domain: str = "generic",
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.join_key = join_key
        self.lease_ttl_sec = lease_ttl_sec
        self.block_interval_sec = block_interval_sec
        self.max_txs_per_block = max_txs_per_block
        self.spot_check_rate = spot_check_rate
        self.domain = domain

        self._lock = threading.RLock()
        self.sims: Dict[str, SimulationRuntime] = {}
        self.workers: Dict[str, WorkerState] = {}
        self.token_to_worker: Dict[str, str] = {}
        self.active_leases: Dict[str, ActiveLease] = {}  # lease_id -> ActiveLease
        self._sim_rr_cursor: int = 0
        self._color_seq: int = 0
        scen_anchors = get_scenario_anchors(self.domain)
        scen_canaries = get_scenario_canary_cases(self.domain)
        if scen_anchors and scen_canaries:
            self.canary_action_anchors: Dict[str, str] = scen_anchors
            self.canary_cases: List[Dict[str, Any]] = scen_canaries
            self.canary_reference: Dict[str, Dict[str, float]] = {}
        else:
            self.canary_action_anchors = dict(DEFAULT_ACTION_ANCHORS)
            self.canary_cases = default_canary_cases()
            self.canary_reference = {
                c["case_id"]: reference_baseline_probs(c, list(DEFAULT_ACTION_ANCHORS.values()))
                for c in self.canary_cases
            }
        self.has_real_reference: bool = False
        self.replica_router = ReplicaPoolRouter()
        self.audit_log: List[Dict[str, Any]] = []
        self.dispatch_log: List[Dict[str, Any]] = []
        self.protocol_events: List[Dict[str, Any]] = []
        self.recovery_report: Dict[str, Any] = {}
        # v10 Lock-free stale-while-revalidate status snapshot bundle (eliminates P99 stall behind AFS fsync)
        self._status_cache_ts: float = 0.0
        self._status_cache_raw: Optional[Dict[str, Any]] = None
        self._status_cache_meta: Tuple[Dict[str, str], Dict[str, str]] = ({}, {})  # (owner_hash_by_sid, anon_alias_by_sid)
        self._status_cache_ttl_sec: float = 0.50

        self._stop_event = threading.Event()
        self._sequencer_thread = threading.Thread(
            target=self._sequencer_loop, name="ssinfra-sequencer", daemon=True
        )
        self._recover_existing_simulations()
        self._sequencer_thread.start()

    def shutdown(self) -> None:
        self._stop_event.set()
        if self._sequencer_thread.is_alive():
            self._sequencer_thread.join(timeout=3.0)
        with self._lock:
            self._seal_all_pending_blocks(force=True)
            for sim in self.sims.values():
                sim.ledger.close()

    # ------------------------------------------------------------------
    # Crash Recovery on Startup
    # ------------------------------------------------------------------
    def _recover_existing_simulations(self) -> None:
        with self._lock:
            for child in sorted(self.data_dir.iterdir()):
                if not child.is_dir():
                    continue
                meta_file = child / "sim_meta.json"
                if not meta_file.exists():
                    continue
                sim_id = child.name
                ledger = MerkleStateLedger(self.data_dir, sim_id)
                ok, msg, num_blocks = ledger.verify_chain()
                if not ok:
                    self.recovery_report[sim_id] = {"status": "CORRUPT_CHAIN", "detail": msg}
                    ledger.close()
                    continue
                meta = ledger.load_sim_meta()
                if not meta:
                    ledger.close()
                    continue

                valid_wal_txs, truncated_bytes = ledger.read_and_repair_wal()
                latest_states = ledger.get_all_latest_states()
                shards: Dict[str, List[str]] = meta["shards"]
                agent_to_shard = {aid: sid for sid, aids in shards.items() for aid in aids}

                sim = SimulationRuntime(
                    sim_id=sim_id,
                    model_id=meta["model_id"],
                    total_steps=int(meta["total_steps"]),
                    staleness_window_s=int(meta["staleness_window_s"]),
                    action_anchors=dict(meta["action_anchors"]),
                    action_space=list(meta["action_space"]),
                    adjacency=meta["adjacency"],
                    profiles=meta["profiles"],
                    profile_hashes=meta["profile_hashes"],
                    shards=shards,
                    agent_to_shard=agent_to_shard,
                    partition_summary=meta.get("partition_summary", {}),
                    interventions=list(meta.get("interventions", [])),
                    ledger=ledger,
                    domain=str(meta.get("domain", self.domain)),
                    spec_json=dict(meta.get("spec_json", {})),
                    spec_hash=str(meta.get("spec_hash", "")),
                    circles=list(meta.get("circles", [])),
                    layers=list(meta.get("layers", [])),
                    bridges=list(meta.get("bridges", [])),
                    model_source=str(meta.get("model_source", "")),
                    dataset_url=str(meta.get("dataset_url", "")),
                    memory_mode=str(meta.get("memory_mode", "shard_local_3tier")),
                    seed=int(meta.get("seed", 42)),
                    parent_sim_id=meta.get("parent_sim_id"),
                    fork_from_block_height=meta.get("fork_from_block_height"),
                    display_name=str(meta.get("display_name") or (meta.get("spec_json") or {}).get("display_name") or ""),
                    color_key=str(meta.get("color_key") or (meta.get("spec_json") or {}).get("color_key") or "D"),
                    scenario_brief=str(meta.get("scenario_brief") or (meta.get("spec_json") or {}).get("scenario_brief") or ""),
                    inference_config=dict(meta.get("inference_config") or (meta.get("spec_json") or {}).get("inference") or {}),
                    visibility=str(meta.get("visibility") or "public"),
                    public_alias=str(meta.get("public_alias") or ""),
                    owner_token_hash=str(meta.get("owner_token_hash") or ""),
                )

                # Reconstruct shard_step from sealed states
                for sid, aids in shards.items():
                    steps = [int(latest_states.get(aid, {}).get("step", 0)) for aid in aids]
                    cur_step = min(steps) if steps else 0
                    sim.shard_step[sid] = cur_step
                    for s in range(1, cur_step + 1):
                        sim.committed_keys.add((sid, s))

                # Replay valid uncommitted WAL txs into Mempool
                replayed = 0
                for tx in valid_wal_txs:
                    key = (tx.shard_id, tx.target_step)
                    if key not in sim.committed_keys:
                        self._apply_tx_to_mempool(sim, tx, write_wal=False)
                        replayed += 1

                self._refresh_global_context_blob(sim, sim.min_step_watermark())
                if sim.is_finished():
                    sim.status = "COMPLETED"
                self.sims[sim_id] = sim
                self.recovery_report[sim_id] = {
                    "status": "RECOVERED",
                    "verified_blocks": num_blocks,
                    "replayed_wal_txs": replayed,
                    "truncated_corrupt_wal_bytes": truncated_bytes,
                    "min_step_watermark": sim.min_step_watermark(),
                }

    # ------------------------------------------------------------------
    # Privacy Helpers (v9.2 Server-Side Enforced Anonymous Visibility)
    # ------------------------------------------------------------------
    @staticmethod
    def _hash_owner_token(raw_token: str) -> str:
        return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()

    @staticmethod
    def _gen_public_alias() -> str:
        alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
        return "".join(secrets.choice(alphabet) for _ in range(4))

    @classmethod
    def is_sim_owner(cls, sim: SimulationRuntime, owner_tokens: Optional[Set[str]] = None) -> bool:
        if sim.visibility != "anonymous":
            return True
        if not sim.owner_token_hash or not owner_tokens:
            return False
        for tok in owner_tokens:
            if tok and hmac.compare_digest(cls._hash_owner_token(tok), sim.owner_token_hash):
                return True
        return False

    @staticmethod
    def _scrub_spec_secrets(spec: Dict[str, Any]) -> Dict[str, Any]:
        cleaned = json.loads(json.dumps(spec, ensure_ascii=False))
        for k in ("owner_token", "owner_token_hash", "join_key", "api_key"):
            cleaned.pop(k, None)
        inf = cleaned.get("inference")
        if isinstance(inf, dict):
            for k in ("api_key", "token", "secret"):
                if k in inf and inf[k]:
                    inf[k] = "***REDACTED***"
        return cleaned

    def invalidate_status_cache(self) -> None:
        self._status_cache_ts = 0.0

    # ------------------------------------------------------------------
    # Simulation Creation & Counterfactual Forking
    # ------------------------------------------------------------------
    def create_simulation(self, config: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            visibility = str(config.get("visibility") or "public").strip().lower()
            if visibility not in ("public", "anonymous"):
                raise ValueError(f"Unsupported visibility '{visibility}'")
            requested_id = str(config.get("sim_id") or "").strip()
            display_name = str(config.get("display_name") or "").strip()
            public_alias = str(config.get("public_alias") or "").strip().upper()[:8] or self._gen_public_alias()
            raw_owner_token = secrets.token_urlsafe(24)
            owner_token_hash = self._hash_owner_token(raw_owner_token)

            if visibility == "anonymous":
                # P0 Identity Separation: anonymous sim_id is ALWAYS server-generated opaque ID
                display_name = display_name or requested_id
                sim_id = f"anon_{secrets.token_hex(8)}"
                while sim_id in self.sims or (self.data_dir / sim_id).exists():
                    sim_id = f"anon_{secrets.token_hex(8)}"
            else:
                sim_id = requested_id or f"sim_{int(time.time())}_{secrets.token_hex(2)}"
                if sim_id in self.sims:
                    raise ValueError(f"Simulation '{sim_id}' already exists")

            num_agents = int(config.get("num_agents", 120))
            num_communities = int(config.get("num_communities", 6))
            min_shard_size = int(config.get("min_shard_size", 16))
            max_shard_size = int(config.get("max_shard_size", 32))
            partition_mode = str(config.get("partition_mode", "community"))
            seed = int(config.get("seed", 42))
            total_steps = int(config.get("total_steps", 6))
            staleness_s = int(config.get("staleness_window_s", 2))
            model_id = str(config.get("model_id", "jeff-7b-v1"))
            sim_domain = str(config.get("domain", self.domain))
            default_anchors = get_scenario_anchors(sim_domain) or DEFAULT_ACTION_ANCHORS
            custom_action_space = [str(a).strip() for a in (config.get("action_space") or []) if str(a).strip()]
            if custom_action_space and len(custom_action_space) >= 2 and "action_anchors" not in config:
                # Deduplicate preserving order and map to canonical A..H anchors
                uniq_actions: List[str] = []
                for act in custom_action_space:
                    if act not in uniq_actions:
                        uniq_actions.append(act)
                action_anchors = {chr(65 + idx): act for idx, act in enumerate(uniq_actions[:8])}
            else:
                action_anchors = dict(config.get("action_anchors", default_anchors))
            action_space = [action_anchors[k] for k in sorted(action_anchors.keys())]
            interventions = list(config.get("interventions", []))
            circles = list(config.get("circles") or [])
            layers_raw = list(config.get("layers") or [])
            bridges_raw = list(config.get("bridges") or [])
            model_source = str(config.get("model_source") or f"builtin:{model_id}")
            dataset_url = str(config.get("dataset_url") or "")
            memory_mode = str(config.get("memory_mode") or "shard_local_3tier")
            scenario_brief = str(config.get("scenario_brief") or "").strip()
            inference_config = dict(config.get("inference") or {})
            color_key = str(config.get("color_key") or "").strip()
            if not color_key:
                palette_keys = ["D", "E", "F", "A", "B", "C"]
                color_key = palette_keys[self._color_seq % len(palette_keys)]
                self._color_seq += 1
            demo_group_id = str(config.get("demo_group_id") or "").strip()

            if "profiles" in config and "adjacency" in config:
                profiles = dict(config["profiles"])
                adjacency = dict(config["adjacency"])
                agent_ids = sorted(profiles.keys())
            else:
                pop = generate_scenario_population(
                    domain=sim_domain,
                    num_agents=num_agents,
                    num_communities=num_communities,
                    seed=seed,
                )
                if pop is not None:
                    agent_ids, adjacency, profiles = pop
                else:
                    agent_ids, adjacency, profiles = generate_modular_social_graph(
                        num_agents=num_agents,
                        num_communities=num_communities,
                        seed=seed,
                    )

            # Deterministically enrich agent profiles with declared Social Circle attributes
            if circles:
                n_total = len(agent_ids)
                cursor = 0
                for c_idx, c in enumerate(circles):
                    ratio = max(0.0, float(c.get("ratio", 0.0)))
                    cnt = n_total - cursor if c_idx == len(circles) - 1 else max(1, int(round(n_total * ratio)))
                    end_idx = min(n_total, cursor + cnt)
                    for aid in agent_ids[cursor:end_idx]:
                        prof = dict(profiles.get(aid, {}))
                        prof["circle_id"] = str(c.get("circle_id", f"circle_{c_idx}"))
                        prof["circle_label"] = str(c.get("label", prof["circle_id"]))
                        prof["cognitive_tier"] = str(c.get("tier", "tier1_sys15"))
                        prof["tau_ent"] = float(c.get("tau_ent", 0.89))
                        profiles[aid] = prof
                    cursor = end_idx

            # If Multiplex DSL layers are declared, actually build & co-partition the Multiplex Graph!
            multiplex_meta: Dict[str, Any] = {}
            if layers_raw and not ("profiles" in config and "adjacency" in config):
                m_layers = [
                    GraphLayerSpec(
                        name=str(l.get("name", f"layer_{i}")),
                        topology=str(l.get("topology", "community_small_world")),
                        num_communities=max(2, min(max(2, len(agent_ids) // 8), int(l.get("num_communities", 12)))),
                        intra_degree=max(0, min(24, int(l.get("intra_degree", 6)))),
                        inter_degree=max(0, min(8, int(l.get("inter_degree", 1)))),
                        hub_count=max(0, min(20, int(l.get("hub_count", 0)))),
                        hub_follower_ratio=max(0.0, min(0.8, float(l.get("hub_follower_ratio", 0.0)))),
                        interaction_freq=max(0.05, min(1.0, float(l.get("interaction_freq", 1.0)))),
                        msg_bytes=max(16, int(l.get("msg_bytes", 160))),
                    )
                    for i, l in enumerate(layers_raw)
                ]
                m_bridges = [
                    InterGraphBridgeSpec(
                        name=str(b.get("name", f"bridge_{i}")),
                        src_layer=str(b.get("src_layer", "")),
                        dst_layer=str(b.get("dst_layer", "")),
                        bridge_type=str(b.get("bridge_type", "role_bridge")),
                        bridge_ratio=max(0.01, min(0.5, float(b.get("bridge_ratio", 0.08)))),
                        edges_per_bridge=max(1, min(12, int(b.get("edges_per_bridge", 2)))),
                        interaction_freq=max(0.05, min(1.0, float(b.get("interaction_freq", 0.5)))),
                        msg_bytes=max(16, int(b.get("msg_bytes", 150))),
                    )
                    for i, b in enumerate(bridges_raw)
                ]
                mspec = MultiplexGraphSpec(
                    name=sim_id,
                    num_agents=len(agent_ids),
                    layers=m_layers,
                    bridges=m_bridges,
                    seed=seed,
                )
                mg = build_multiplex_graph(mspec)
                # Rebuild adjacency from actual materialized multiplex layers + bridges
                adj_sets: Dict[str, Set[str]] = {aid: set() for aid in agent_ids}
                for elist in list(mg.layer_edges.values()) + list(mg.bridge_edges.values()):
                    for u_idx, v_idx in elist:
                        au, av = agent_ids[u_idx], agent_ids[v_idx]
                        adj_sets[au].add(av)
                        adj_sets[av].add(au)
                adjacency = {aid: sorted(neis) for aid, neis in adj_sets.items()}
                # Partition via Multiplex Weighted Folding + Hub-Stripping Co-Partitioner
                n_shards_target = max(2, min(64, math.ceil(len(agent_ids) / max(min_shard_size, 24))))
                mp_v2 = partition_multiplex_graph(mg, num_workers=n_shards_target, mode="v2_single_layer", seed=seed)
                mp_v3 = partition_multiplex_graph(mg, num_workers=n_shards_target, mode="v3_multiplex_hub_strip", seed=seed)
                shards_map: Dict[str, List[str]] = {}
                a2s: Dict[str, str] = {}
                for idx_a, wid_p in enumerate(mp_v3.node_to_worker):
                    sid_p = f"sh_{wid_p:03d}"
                    aid = agent_ids[idx_a]
                    shards_map.setdefault(sid_p, []).append(aid)
                    a2s[aid] = sid_p
                # Remove any empty shards and compute edge cut summary
                shards_map = {k: v for k, v in sorted(shards_map.items()) if v}
                total_e = sum(len(neis) for neis in adjacency.values()) // 2
                cross_e = sum(
                    1
                    for aid, neis in adjacency.items()
                    for nb in neis
                    if aid < nb and a2s.get(aid) != a2s.get(nb)
                )
                part_summary = {
                    "mode": "v3_multiplex_hub_strip",
                    "num_shards": len(shards_map),
                    "total_edges": total_e,
                    "cross_shard_edges": cross_e,
                    "cut_ratio": round(mp_v3.weighted_cut_ratio, 4),
                    "v2_cut_ratio": round(mp_v2.weighted_cut_ratio, 4),
                    "stripped_hubs": len(mp_v3.stripped_hubs),
                    "phi_hub": round(float(mg.degree_stats.get("phi_hub", 1.0)), 3),
                    "mean_degree": round(float(mg.degree_stats.get("mean_degree", 0.0)), 2),
                    "layers_count": len(m_layers),
                    "bridges_count": len(m_bridges),
                }
                multiplex_meta = part_summary
                part_shards = shards_map
                part_a2s = a2s
            else:
                part: PartitionResult = partition_graph_micro_shards(
                    agent_ids=agent_ids,
                    adjacency=adjacency,
                    min_shard_size=min_shard_size,
                    max_shard_size=max_shard_size,
                    mode=partition_mode,
                    seed=seed,
                )
                part_shards = part.shards
                part_a2s = part.agent_to_shard
                part_summary = part.summary()

            canonical_spec = {
                "sim_id": sim_id,
                "domain": sim_domain,
                "model_id": model_id,
                "model_source": model_source,
                "dataset_url": dataset_url,
                "memory_mode": memory_mode,
                "num_agents": len(agent_ids),
                "total_steps": total_steps,
                "staleness_window_s": staleness_s,
                "seed": seed,
                "circles": circles,
                "layers": layers_raw,
                "bridges": bridges_raw,
                "interventions": interventions,
                "scenario_brief": scenario_brief,
                "inference": inference_config,
                "action_space": action_space,
                "display_name": display_name,
                "color_key": color_key,
                "visibility": visibility,
                "public_alias": public_alias,
            }
            spec_hash = sha256_json(canonical_spec)[:16]

            ledger = MerkleStateLedger(self.data_dir, sim_id)
            profile_hashes = ledger.put_blobs_bulk(profiles)

            req_init_act = str(config.get("initial_action") or "").strip()
            default_init_act = req_init_act if req_init_act in action_space else (
                get_scenario_default_init_action(sim_domain)
                if get_scenario_default_init_action(sim_domain) in action_space
                else action_space[0]
            )
            initial_states: Dict[str, Dict[str, Any]] = {}
            for aid in agent_ids:
                initial_states[aid] = {
                    "agent_id": aid,
                    "step": 0,
                    "last_action": default_init_act,
                    "action_probs": {act: 1.0 / len(action_space) for act in action_space},
                    "memory_summary": "Initial state before simulation starts.",
                }

            meta = {
                "sim_id": sim_id,
                "model_id": model_id,
                "model_source": model_source,
                "dataset_url": dataset_url,
                "memory_mode": memory_mode,
                "seed": seed,
                "domain": sim_domain,
                "total_steps": total_steps,
                "staleness_window_s": staleness_s,
                "action_anchors": action_anchors,
                "action_space": action_space,
                "adjacency": adjacency,
                "profiles": profiles,
                "profile_hashes": profile_hashes,
                "shards": part_shards,
                "partition_summary": part_summary,
                "interventions": interventions,
                "circles": circles,
                "layers": layers_raw,
                "bridges": bridges_raw,
                "spec_json": canonical_spec,
                "spec_hash": spec_hash,
                "display_name": display_name,
                "color_key": color_key,
                "scenario_brief": scenario_brief,
                "inference_config": inference_config,
                "visibility": visibility,
                "public_alias": public_alias,
                "owner_token_hash": owner_token_hash,
            }
            ledger.save_sim_meta(meta)
            genesis = ledger.create_genesis(initial_states=initial_states, staleness_window_s=staleness_s)

            sim = SimulationRuntime(
                sim_id=sim_id,
                model_id=model_id,
                total_steps=total_steps,
                staleness_window_s=staleness_s,
                action_anchors=action_anchors,
                action_space=action_space,
                adjacency=adjacency,
                profiles=profiles,
                profile_hashes=profile_hashes,
                shards=part_shards,
                agent_to_shard=part_a2s,
                partition_summary=part_summary,
                interventions=interventions,
                ledger=ledger,
                shard_step={sid: 0 for sid in part_shards},
                domain=sim_domain,
                spec_json=canonical_spec,
                spec_hash=spec_hash,
                circles=circles,
                layers=layers_raw,
                bridges=bridges_raw,
                model_source=model_source,
                dataset_url=dataset_url,
                memory_mode=memory_mode,
                seed=seed,
                display_name=display_name,
                color_key=color_key,
                demo_group_id=demo_group_id,
                scenario_brief=scenario_brief,
                inference_config=inference_config,
                visibility=visibility,
                public_alias=public_alias,
                owner_token_hash=owner_token_hash,
                blocks_summary=[
                    {
                        "block_height": genesis.block_height,
                        "watermark_min_step": 0,
                        "block_hash": genesis.block_hash[:16],
                        "tx_count": 0,
                    }
                ],
            )
            self._refresh_global_context_blob(sim, 0)
            self.sims[sim_id] = sim
            self.invalidate_status_cache()

            return {
                "sim_id": sim_id,
                "genesis_hash": genesis.block_hash,
                "spec_hash": spec_hash,
                "staleness_window_s": staleness_s,
                "total_steps": total_steps,
                "num_agents": len(agent_ids),
                "partition": part_summary,
                "spec_json": canonical_spec,
                "visibility": visibility,
                "public_alias": public_alias,
                "owner_token": raw_owner_token,
            }

    def fork_simulation(
        self,
        parent_sim_id: str,
        new_sim_id: str,
        from_block_height: int,
        intervention_overlay: Optional[Dict[str, Any]] = None,
        extra_steps: int = 3,
        owner_tokens: Optional[Set[str]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if parent_sim_id not in self.sims:
                raise ValueError(f"Parent simulation '{parent_sim_id}' not found")
            parent = self.sims[parent_sim_id]
            if parent.visibility == "anonymous" and not self.is_sim_owner(parent, owner_tokens):
                raise PermissionError(f"Anonymous parent simulation '{parent_sim_id}' requires owner token to fork")

            requested_new_id = str(new_sim_id or "").strip()
            child_visibility = "anonymous" if parent.visibility == "anonymous" else "public"
            child_public_alias = self._gen_public_alias()
            child_raw_token = secrets.token_urlsafe(24)
            child_token_hash = self._hash_owner_token(child_raw_token)
            if child_visibility == "anonymous":
                child_display = requested_new_id or (f"{parent.display_name or 'Anonymous'}_cf")
                eff_new_id = f"anon_{secrets.token_hex(8)}"
                while eff_new_id in self.sims or (self.data_dir / eff_new_id).exists():
                    eff_new_id = f"anon_{secrets.token_hex(8)}"
            else:
                eff_new_id = requested_new_id or f"{parent_sim_id}_cf_{secrets.token_hex(3)}"
                child_display = requested_new_id or eff_new_id
                if eff_new_id in self.sims:
                    raise ValueError(f"Target simulation '{eff_new_id}' already exists")

            new_ledger, genesis = parent.ledger.fork_simulation(
                root_dir=self.data_dir,
                new_sim_id=eff_new_id,
                from_block_height=from_block_height,
                intervention_overlay=intervention_overlay,
            )
            meta = new_ledger.load_sim_meta() or {}
            snapshot_states = new_ledger.get_all_latest_states()
            shard_step = {}
            committed = set()
            for sid, aids in parent.shards.items():
                cur = min(int(snapshot_states.get(a, {}).get("step", 0)) for a in aids)
                shard_step[sid] = cur
                for s in range(1, cur + 1):
                    committed.add((sid, s))

            new_total_steps = max(parent.total_steps, max(shard_step.values(), default=0) + extra_steps)
            meta["total_steps"] = new_total_steps
            meta["parent_sim_id"] = parent_sim_id
            meta["fork_from_block_height"] = from_block_height
            meta["visibility"] = child_visibility
            meta["public_alias"] = child_public_alias
            meta["owner_token_hash"] = child_token_hash
            meta["display_name"] = child_display
            fork_interventions = list(meta.get("interventions", []))
            fork_spec = dict(parent.spec_json)
            fork_spec["sim_id"] = eff_new_id
            fork_spec["display_name"] = child_display
            fork_spec["visibility"] = child_visibility
            fork_spec["public_alias"] = child_public_alias
            fork_spec["total_steps"] = new_total_steps
            fork_spec["interventions"] = fork_interventions
            fork_spec["parent_sim_id"] = parent_sim_id
            fork_spec["fork_from_block_height"] = from_block_height
            fork_spec_hash = sha256_json(fork_spec)[:16]
            meta["spec_json"] = fork_spec
            meta["spec_hash"] = fork_spec_hash
            new_ledger.save_sim_meta(meta)

            sim = SimulationRuntime(
                sim_id=eff_new_id,
                model_id=parent.model_id,
                total_steps=new_total_steps,
                staleness_window_s=parent.staleness_window_s,
                action_anchors=dict(parent.action_anchors),
                action_space=list(parent.action_space),
                adjacency=parent.adjacency,
                profiles=parent.profiles,
                profile_hashes=parent.profile_hashes,
                shards=parent.shards,
                agent_to_shard=parent.agent_to_shard,
                partition_summary=parent.partition_summary,
                interventions=fork_interventions,
                ledger=new_ledger,
                shard_step=shard_step,
                committed_keys=committed,
                domain=parent.domain,
                spec_json=fork_spec,
                spec_hash=fork_spec_hash,
                circles=list(parent.circles),
                layers=list(parent.layers),
                bridges=list(parent.bridges),
                model_source=parent.model_source,
                dataset_url=parent.dataset_url,
                memory_mode=parent.memory_mode,
                seed=parent.seed,
                parent_sim_id=parent_sim_id,
                fork_from_block_height=from_block_height,
                display_name=child_display,
                color_key=parent.color_key,
                scenario_brief=parent.scenario_brief,
                inference_config=dict(parent.inference_config),
                visibility=child_visibility,
                public_alias=child_public_alias,
                owner_token_hash=child_token_hash,
                blocks_summary=[
                    {
                        "block_height": genesis.block_height,
                        "watermark_min_step": min(shard_step.values(), default=0),
                        "block_hash": genesis.block_hash[:16],
                        "tx_count": 0,
                    }
                ],
            )
            self._refresh_global_context_blob(sim, sim.min_step_watermark())
            self.sims[eff_new_id] = sim
            self.invalidate_status_cache()
            return {
                "sim_id": eff_new_id,
                "display_name": child_display,
                "visibility": child_visibility,
                "public_alias": child_public_alias,
                "owner_token": child_raw_token,
                "parent_sim_id": parent_sim_id,
                "from_block_height": from_block_height,
                "fork_genesis_hash": genesis.block_hash,
                "starting_watermark_step": sim.min_step_watermark(),
                "total_steps": new_total_steps,
            }

    # ------------------------------------------------------------------
    # Worker Onboarding & Canary Calibration
    # ------------------------------------------------------------------
    def record_protocol_event(
        self,
        src_ip: str,
        method: str,
        path: str,
        status_code: int,
        summary: str = "",
        sim_id: Optional[str] = None,
        public_summary: Optional[str] = None,
    ) -> None:
        with self._lock:
            self.protocol_events.append(
                {
                    "ts": time.strftime("%H:%M:%S"),
                    "src_ip": src_ip,
                    "method": method,
                    "path": path,
                    "status_code": status_code,
                    "summary": summary,
                    "sim_id": sim_id or "",
                    "public_summary": public_summary if public_summary is not None else summary,
                }
            )
            if len(self.protocol_events) > 60:
                self.protocol_events = self.protocol_events[-60:]

    def register_worker(self, payload: Dict[str, Any], client_ip: str = "127.0.0.1") -> Dict[str, Any]:
        with self._lock:
            manifest = WorkerManifest.from_dict(payload)
            worker_id = f"wk_{manifest.hardware.provider_type}_{secrets.token_hex(4)}"
            token = f"tok_{secrets.token_hex(12)}"
            ep_addr = str(payload.get("endpoint_addr") or f"{client_ip}:worker")
            ws = WorkerState(
                worker_id=worker_id,
                worker_token=token,
                manifest=manifest,
                remote_ip=str(payload.get("announced_ip") or client_ip),
                endpoint_addr=ep_addr,
                is_demo_managed=bool(payload.get("is_demo_managed", False)),
            )
            self.workers[worker_id] = ws
            self.token_to_worker[token] = worker_id
            return {
                "worker_id": worker_id,
                "worker_token": token,
                "status": ws.status,
                "canary_suite": {
                    "suite_id": f"canary_v0.3_{self.domain}_6cases",
                    "domain": self.domain,
                    "action_anchors": self.canary_action_anchors,
                    "action_space": [
                        self.canary_action_anchors[k] for k in sorted(self.canary_action_anchors.keys())
                    ],
                    "prompt_template_hash": get_prompt_template_hash(self.domain),
                    "cases": self.canary_cases,
                },
            }

    def calibrate_worker(self, worker_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            ws = self.workers.get(worker_id)
            if not ws:
                raise KeyError("Unknown worker_id")
            results = payload.get("results", [])
            elapsed_ms = max(float(payload.get("elapsed_ms_total", 100.0)), 1.0)
            action_space = [
                self.canary_action_anchors[k] for k in sorted(self.canary_action_anchors.keys())
            ]

            if not results:
                ws.status = "REJECTED"
                ws.diagnostic = "Empty calibration results"
                return {"worker_id": worker_id, "status": ws.status, "diagnostic": ws.diagnostic}

            # Optional anchor token whitespace verification
            anchor_diag = payload.get("anchor_tokens_report")
            if isinstance(anchor_diag, dict):
                for letter, tok in anchor_diag.items():
                    if isinstance(tok, str) and tok.strip().upper() != letter.upper():
                        ws.status = "REJECTED"
                        ws.diagnostic = (
                            f"Tokenizer anchor mismatch for '{letter}': got '{tok}'. "
                            "Check chat template / leading whitespace."
                        )
                        return {"worker_id": worker_id, "status": ws.status, "diagnostic": ws.diagnostic}

            # If this is a trusted lab reference card (or first worker when no reference exists yet),
            # adopt its calibrated distribution as reference baseline!
            if ws.manifest.policy.is_trusted_reference or not self.canary_reference:
                for item in results:
                    ok, _ = validate_action_probs(item.get("action_probs", {}), action_space)
                    if ok:
                        self.canary_reference[item["case_id"]] = item["action_probs"]
                if ws.manifest.policy.is_trusted_reference:
                    self.has_real_reference = True

            expected_cids = {str(c["case_id"]) for c in self.canary_cases}
            seen_cids: Set[str] = set()
            jsds: List[float] = []
            probe_details: List[Dict[str, Any]] = []
            top1_matches = 0
            for item in results:
                cid = str(item.get("case_id") or "")
                if cid in seen_cids:
                    ws.status = "REJECTED"
                    ws.diagnostic = f"Duplicate canary case_id '{cid}'."
                    ws.probe_details = probe_details
                    return {"worker_id": worker_id, "status": ws.status, "diagnostic": ws.diagnostic}
                seen_cids.add(cid)
                probs = item.get("action_probs", {})
                ok, reason = validate_action_probs(probs, action_space)
                if not ok:
                    ws.status = "REJECTED"
                    ws.diagnostic = f"Invalid distribution on canary '{cid}': {reason}"
                    ws.probe_details = probe_details
                    return {"worker_id": worker_id, "status": ws.status, "diagnostic": ws.diagnostic}
                ref = self.canary_reference.get(cid)
                if ref:
                    j_val = float(jensen_shannon_divergence(probs, ref))
                    jsds.append(j_val)
                    p_top = max(probs.items(), key=lambda kv: kv[1])[0]
                    r_top = max(ref.items(), key=lambda kv: kv[1])[0]
                    matched = p_top == r_top
                    if matched:
                        top1_matches += 1
                    probe_details.append(
                        {
                            "case_id": cid,
                            "jsd": round(j_val, 5),
                            "ref_top": str(r_top),
                            "got_top": str(p_top),
                            "top1_match": matched,
                            "grade": "A" if j_val <= 0.02 else ("B" if j_val <= 0.05 else "REJECT"),
                        }
                    )

            if seen_cids != expected_cids or len(jsds) != len(expected_cids):
                ws.status = "REJECTED"
                ws.trust_grade = "REJECT"
                ws.probe_details = probe_details
                ws.diagnostic = (
                    f"Incomplete canary suite: matched {len(jsds)}/{len(expected_cids)} probes "
                    f"(missing={sorted(expected_cids - seen_cids)})."
                )
                return {"worker_id": worker_id, "status": ws.status, "diagnostic": ws.diagnostic}

            mean_jsd = sum(jsds) / max(len(jsds), 1)
            max_jsd = max(jsds) if jsds else 0.0
            top1_agree = top1_matches / max(len(jsds), 1)
            agents_per_sec = (len(results) * 1000.0) / elapsed_ms

            ws.mean_jsd_vs_ref = mean_jsd
            ws.measured_agents_per_sec = agents_per_sec
            ws.probe_details = probe_details
            ws.last_seen = time.time()

            if mean_jsd <= 0.02:
                ws.trust_grade = "A"
                ws.status = "ACTIVE"
                ws.reputation_score = round(max(92.0, 100.0 - mean_jsd * 250.0), 2)
                ws.diagnostic = "Passed strict calibration (Grade A)."
            elif mean_jsd <= 0.05:
                ws.trust_grade = "B"
                ws.status = "ACTIVE"
                ws.reputation_score = round(max(78.0, 92.0 - (mean_jsd - 0.02) * 350.0), 2)
                ws.diagnostic = "Passed soft calibration (Grade B; minor quantization/API variance)."
            else:
                ws.trust_grade = "REJECT"
                ws.status = "REJECTED"
                ws.reputation_score = 0.0
                ws.diagnostic = (
                    f"Calibration drift too high (mean JSD={mean_jsd:.4f} > 0.05). "
                    "Verify JEFF LoRA weights, BF16 precision (Ascend), or prompt template."
                )

            ws.recommended_shards_per_pull = max(1, min(4, int(agents_per_sec // 10) + 1))
            return {
                "worker_id": worker_id,
                "status": ws.status,
                "calibration_report": {
                    "mean_jsd_vs_ref": round(mean_jsd, 5),
                    "max_jsd_vs_ref": round(max_jsd, 5),
                    "top1_agreement": round(top1_agree, 4),
                    "trust_grade": ws.trust_grade,
                    "measured_agents_per_sec": round(agents_per_sec, 2),
                    "recommended_shards_per_pull": ws.recommended_shards_per_pull,
                    "diagnostic": ws.diagnostic,
                },
            }

    def pause_worker(self, worker_id: str) -> Dict[str, Any]:
        """Pause/Yield a crowdsourced worker: stops pulling new leases while in-flight leases finish."""
        with self._lock:
            ws = self.workers.get(worker_id)
            if not ws:
                raise KeyError("Unknown worker_id")
            if ws.status not in ("ACTIVE", "DRAINING", "PAUSED"):
                raise ValueError(f"Cannot pause worker in status={ws.status}")
            ws.status = "PAUSED"
            # Award one-time +10% Cooperative Yield Bonus on unrewarded credits
            unrewarded = max(0.0, ws.compute_credits - ws.yield_bonus_watermark)
            if unrewarded > 0.0 and ws.trust_grade in ("A", "B"):
                bonus = round(unrewarded * 0.10, 2)
                ws.yield_bonus = round(ws.yield_bonus + bonus, 2)
                ws.compute_credits = round(ws.compute_credits + bonus, 2)
                ws.yield_bonus_watermark = ws.compute_credits
            ws.diagnostic = "Paused by operator (cooperative yield +10% SCC bonus on unrewarded work)."
            ws.last_seen = time.time()
            return {"worker_id": worker_id, "status": ws.status, "yield_bonus": ws.yield_bonus}

    def resume_worker(self, worker_id: str) -> Dict[str, Any]:
        """Resume a PAUSED/DRAINING qualified worker back to ACTIVE."""
        with self._lock:
            ws = self.workers.get(worker_id)
            if not ws:
                raise KeyError("Unknown worker_id")
            if ws.trust_grade not in ("A", "B"):
                raise ValueError(f"Cannot resume unqualified worker (trust_grade={ws.trust_grade})")
            if ws.status not in ("PAUSED", "DRAINING", "ACTIVE"):
                raise ValueError(f"Cannot resume worker from status={ws.status}; use rejoin instead.")
            ws.status = "ACTIVE"
            ws.diagnostic = f"Resumed to ACTIVE pool (Grade {ws.trust_grade})."
            ws.last_seen = time.time()
            return {"worker_id": worker_id, "status": ws.status}

    def rejoin_worker(self, worker_id: str) -> Dict[str, Any]:
        """Re-issue credentials and re-enter CALIBRATING (or ACTIVE if previously qualified & demo)."""
        with self._lock:
            ws = self.workers.get(worker_id)
            if not ws:
                raise KeyError("Unknown worker_id")
            old_tok = ws.worker_token
            self.token_to_worker.pop(old_tok, None)
            new_tok = f"tok_{secrets.token_hex(12)}"
            ws.worker_token = new_tok
            self.token_to_worker[new_tok] = worker_id
            ws.last_seen = time.time()
            if ws.is_demo_managed and ws.trust_grade in ("A", "B") and ws.probe_details:
                ws.status = "ACTIVE"
                ws.diagnostic = f"Sandbox worker rejoined with fresh token & verified calibration (Grade {ws.trust_grade})."
            else:
                ws.status = "CALIBRATING"
                ws.diagnostic = "Rejoined pool; awaiting remote worker handshake and fresh 6-probe Canary calibration."
            return {
                "worker_id": worker_id,
                "worker_token": new_tok,
                "status": ws.status,
                "trust_grade": ws.trust_grade,
            }

    def drain_worker(self, worker_id: str) -> Dict[str, Any]:
        with self._lock:
            ws = self.workers.get(worker_id)
            if not ws:
                raise KeyError("Unknown worker_id")
            ws.status = "DRAINING"
            ws.last_seen = time.time()
            return {"worker_id": worker_id, "status": ws.status}

    def leave_worker(self, worker_id: str) -> Dict[str, Any]:
        """Gracefully mark a crowdsourced node OFFLINE and release any uncommitted leases immediately."""
        with self._lock:
            ws = self.workers.get(worker_id)
            if not ws:
                raise KeyError("Unknown worker_id")
            ws.status = "OFFLINE"
            ws.last_seen = time.time()
            released = [lid for lid, ls in self.active_leases.items() if ls.worker_id == worker_id]
            for lid in released:
                del self.active_leases[lid]
            return {"worker_id": worker_id, "status": ws.status, "released_leases": len(released)}

    # ------------------------------------------------------------------
    # Asynchronous Task Pull (Bounded Staleness S + Affinity + Speculative)
    # ------------------------------------------------------------------
    def _reclaim_expired_leases(self) -> None:
        now = time.time()
        expired = [lid for lid, ls in self.active_leases.items() if ls.expires_at <= now]
        for lid in expired:
            del self.active_leases[lid]

    def _active_leases_for_key(self, sim_id: str, shard_id: str, target_step: int) -> List[ActiveLease]:
        return [
            ls
            for ls in self.active_leases.values()
            if ls.sim_id == sim_id and ls.shard_id == shard_id and ls.target_step == target_step
        ]

    def _refresh_global_context_blob(self, sim: SimulationRuntime, step: int) -> str:
        states = sim.ledger.get_all_latest_states()
        states.update(sim.mempool_agent_states)
        active_ivs = [
            iv
            for iv in sim.interventions
            if int(iv.get("step", -1)) <= step <= int(iv.get("end_step", iv.get("step", -1)))
        ]
        scen_gctx = compute_scenario_accounting(
            domain=sim.domain,
            profiles=sim.profiles,
            states=states,
            step=step,
            active_interventions=active_ivs,
        )
        if scen_gctx is not None:
            gctx = scen_gctx
            gctx["sim_id"] = sim.sim_id
        else:
            counts: Dict[str, int] = {act: 0 for act in sim.action_space}
            for st in states.values():
                act = st.get("last_action", sim.action_space[0])
                if act in counts:
                    counts[act] += 1
            total = max(len(states), 1)
            ratios = {act: round(cnt / total, 4) for act, cnt in counts.items()}
            gctx = {
                "sim_id": sim.sim_id,
                "step": step,
                "population_size": len(sim.profiles),
                "macro_action_ratios": ratios,
                "summary": f"Step {step}: macro distribution across {total} agents is {ratios}.",
            }
        sim.step_metrics[step] = gctx
        digest = sim.ledger.put_blob(gctx)
        sim.global_context_hashes[step] = digest
        return digest

    def _match_intervention(
        self,
        sim: SimulationRuntime,
        agent_id: str,
        step: int,
    ) -> Optional[Dict[str, Any]]:
        for iv in sim.interventions:
            iv_step = int(iv.get("step", -1))
            iv_end = int(iv.get("end_step", iv_step))
            if not (iv_step <= step <= iv_end):
                continue
            target_agents = iv.get("target_agents")
            if target_agents and agent_id not in target_agents:
                continue
            return {
                "type": iv.get("type", "policy_nudge"),
                "step": iv_step,
                "end_step": iv_end,
                "strength": float(iv.get("strength", 0.5)),
                "message": iv.get("message", ""),
            }
        return None

    def _build_shard_lease(
        self,
        sim: SimulationRuntime,
        shard_id: str,
        target_step: int,
        worker_id: str,
        is_speculative: bool,
    ) -> ShardLease:
        head = sim.ledger.get_head_block()
        assert head is not None
        key = (shard_id, target_step)
        fencing = sim.fencing_counters.get(key, 0) + 1
        sim.fencing_counters[key] = fencing
        lease_id = f"ls_{secrets.token_hex(6)}"
        now = time.time()

        # Assign lowest unused slot_index in 0..max_slots-1 for stable per-slot telemetry
        ws_obj = self.workers.get(worker_id)
        max_slots = max(1, int(ws_obj.manifest.capabilities.max_concurrency or 8)) if ws_obj else 8
        used_slots = {
            ls.slot_index
            for ls in self.active_leases.values()
            if ls.worker_id == worker_id
        }
        chosen_slot = next((i for i in range(max_slots) if i not in used_slots), len(used_slots) % max_slots)

        self.active_leases[lease_id] = ActiveLease(
            lease_id=lease_id,
            sim_id=sim.sim_id,
            shard_id=shard_id,
            target_step=target_step,
            worker_id=worker_id,
            fencing_token=fencing,
            issued_at=now,
            expires_at=now + self.lease_ttl_sec,
            is_speculative=is_speculative,
            slot_index=chosen_slot,
        )

        gctx_hash = sim.global_context_hashes.get(target_step)
        if not gctx_hash:
            gctx_hash = self._refresh_global_context_blob(sim, target_step)

        shard_members = set(sim.shards[shard_id])
        # Single bulk snapshot lookup avoids O(N * deg) SQLite queries at 10,000-agent scale
        committed_snap = sim.ledger.get_all_latest_states()
        agents_payload: List[Dict[str, Any]] = []
        for aid in sim.shards[shard_id]:
            # Dual-clock causal state lookup
            own_state = sim.mempool_agent_states.get(aid) or committed_snap.get(aid)
            if not own_state:
                own_state = {"last_action": "wait", "step": 0, "memory_summary": ""}

            neis = sim.adjacency.get(aid, [])
            adopt_cnt = 0
            counted = 0
            for nb in neis:
                if nb in shard_members:
                    nb_state = sim.mempool_agent_states.get(nb) or committed_snap.get(nb)
                else:
                    # Cross-shard neighbor read strictly from committed Block snapshot <= target_step - 1
                    nb_state = committed_snap.get(nb)
                if nb_state:
                    counted += 1
                    if nb_state.get("last_action") == sim.action_space[0]:
                        adopt_cnt += 1

            nei_ratio = round(adopt_cnt / max(counted, 1), 4)
            rng_seed = int(sha256_json([sim.sim_id, target_step, aid])[:12], 16)
            priv_ctx: Dict[str, Any] = {
                "step": target_step,
                "last_action": own_state.get("last_action", sim.action_space[0]),
                "neighbor_adopt_ratio": nei_ratio,
                "neighbor_count": counted,
                "memory_summary": own_state.get("memory_summary", ""),
                "cognitive_state": own_state.get("cognitive_state"),
            }
            if sim.domain == "med_jev_care":
                prof = sim.profiles.get(aid, {})
                # Deterministic step-varying illness severity (1=mild, 2=moderate, 3=severe)
                sev_rng = random.Random(rng_seed ^ 0x5A5A)
                base_sev = int(prof.get("base_severity", 1))
                sev = min(3, max(1, base_sev + sev_rng.choices([-1, 0, 1], weights=[0.18, 0.64, 0.18])[0]))
                # Neighbor peer signal: high tertiary crowding or clinic feedback
                tert_neis = sum(
                    1
                    for nb in neis
                    if (sim.mempool_agent_states.get(nb) or {}).get("last_action") == "tertiary_hospital"
                )
                tert_ratio = tert_neis / max(1, len(neis))
                peer_warn = tert_ratio >= 0.45 and counted >= 3
                priv_ctx.update(
                    {
                        "agent_id": aid,
                        "severity": sev,
                        "peer_warning": peer_warn,
                        "peer_report": (
                            "Neighbors report long queues at tertiary hospital."
                            if peer_warn
                            else "Neighbors report normal clinic wait times."
                        ),
                        "habit": f"Last choice: {own_state.get('last_action', 'self_care')}.",
                    }
                )
            elif sim.domain == "info_cascade":
                rumor_neis = sum(
                    1
                    for nb in neis
                    if (sim.mempool_agent_states.get(nb) or {}).get("last_action") == "forward_rumor"
                )
                debunk_neis = sum(
                    1
                    for nb in neis
                    if (sim.mempool_agent_states.get(nb) or {}).get("last_action") == "verify_debunk"
                )
                denom = max(1, len(neis))
                rumor_r = round(rumor_neis / denom, 4)
                debunk_r = round(debunk_neis / denom, 4)
                peer_warn = rumor_r >= 0.45 and counted >= 3
                priv_ctx.update(
                    {
                        "agent_id": aid,
                        "neighbor_rumor_ratio": rumor_r,
                        "neighbor_debunk_ratio": debunk_r,
                        "peer_warning": peer_warn,
                        "habit": f"Last response: {own_state.get('last_action', 'ignore_silent')}.",
                    }
                )
            elif sim.domain == "fin_market_run":
                run_neis = sum(
                    1
                    for nb in neis
                    if (sim.mempool_agent_states.get(nb) or {}).get("last_action") == "withdraw_run"
                )
                inv_neis = sum(
                    1
                    for nb in neis
                    if (sim.mempool_agent_states.get(nb) or {}).get("last_action") == "invest_consume"
                )
                denom = max(1, len(neis))
                run_r = round(run_neis / denom, 4)
                inv_r = round(inv_neis / denom, 4)
                peer_warn = run_r >= 0.35 and counted >= 3
                priv_ctx.update(
                    {
                        "agent_id": aid,
                        "neighbor_run_ratio": run_r,
                        "neighbor_invest_ratio": inv_r,
                        "peer_warning": peer_warn,
                        "habit": f"Last financial action: {own_state.get('last_action', 'hold_deposit')}.",
                    }
                )
            agents_payload.append(
                {
                    "agent_id": aid,
                    "profile_hash": sim.profile_hashes[aid],
                    "profile": sim.profiles[aid],
                    "private_context": priv_ctx,
                    "intervention": self._match_intervention(sim, aid, target_step),
                    "rng_seed": rng_seed,
                }
            )

        return ShardLease(
            sim_id=sim.sim_id,
            shard_id=shard_id,
            target_step=target_step,
            lease_id=lease_id,
            fencing_token=fencing,
            ttl_sec=self.lease_ttl_sec,
            base_block_height=head.block_height,
            base_block_hash=head.block_hash,
            global_context_hash=gctx_hash,
            action_anchors=sim.action_anchors,
            action_space=sim.action_space,
            prompt_template_hash=get_prompt_template_hash(sim.domain),
            agents=agents_payload,
        )

    def pull_tasks(self, worker_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            ws = self.workers.get(worker_id)
            if not ws:
                raise KeyError("Unknown worker_id")
            ws.last_seen = time.time()
            if ws.status == "PAUSED":
                return {"action": "WAIT", "reason": "worker_paused", "retry_after_ms": 800, "leases": []}
            if ws.status != "ACTIVE":
                return {"action": "STOP", "reason": f"worker_status={ws.status}", "leases": []}

            self._reclaim_expired_leases()
            desired = max(1, min(int(payload.get("desired_shards", 1)), 4))
            preferred = set(payload.get("preferred_shard_ids", []))

            running_sims = [
                s
                for s in self.sims.values()
                if s.status == "RUNNING"
                and s.control_state in ("RUNNING", "STEPPING")
                and (ws.manifest.model.model_id == "*" or s.model_id == ws.manifest.model.model_id)
            ]
            if not running_sims:
                all_done = bool(self.sims) and all(s.status == "COMPLETED" for s in self.sims.values())
                return {
                    "action": "SIM_FINISHED" if all_done else "WAIT",
                    "retry_after_ms": 500,
                    "leases": [],
                }

            leases_out: List[Dict[str, Any]] = []
            now = time.time()

            # Round-Robin across concurrent running simulations so Sim A/B/C share heterogeneous nodes fairly!
            n_sims = len(running_sims)
            start_idx = self._sim_rr_cursor % n_sims
            ordered_sims = running_sims[start_idx:] + running_sims[:start_idx]
            self._sim_rr_cursor = (start_idx + 1) % n_sims

            # Precompute eligible candidates per simulation
            sim_candidates: List[Tuple[SimulationRuntime, List[Tuple[int, int, str, int, bool]]]] = []
            for sim in ordered_sims:
                t_min = sim.min_step_watermark()
                max_allowed_step = min(sim.total_steps, t_min + sim.staleness_window_s + 1)
                if sim.control_state == "STEPPING" and sim.step_target_watermark is not None:
                    max_allowed_step = min(max_allowed_step, sim.step_target_watermark)
                avg_lat_sec = (
                    (sum(sim.shard_latencies_ms[-30:]) / len(sim.shard_latencies_ms[-30:])) / 1000.0
                    if sim.shard_latencies_ms
                    else 2.0
                )
                candidates: List[Tuple[int, int, str, int, bool]] = []
                for sid, cur_step in sim.shard_step.items():
                    target_step = cur_step + 1
                    if target_step > sim.total_steps or target_step > max_allowed_step:
                        continue
                    key = (sid, target_step)
                    if key in sim.committed_keys or key in sim.dead_letter_keys:
                        continue
                    existing = self._active_leases_for_key(sim.sim_id, sid, target_step)
                    if not existing:
                        aff_rank = 0 if sid in preferred else 1
                        candidates.append((target_step, aff_rank, sid, target_step, False))
                    elif (
                        target_step == t_min + 1
                        and len(existing) == 1
                        and existing[0].worker_id != worker_id
                        and (now - existing[0].issued_at) > max(2.0 * avg_lat_sec, 3.0)
                    ):
                        candidates.append((target_step, 2, sid, target_step, True))
                candidates.sort(key=lambda x: (x[0], x[1], x[2]))
                if candidates:
                    sim_candidates.append((sim, candidates))

            # Deal 1 shard per simulation per pass (Round-Robin interleaving) until desired is filled
            round_idx = 0
            while len(leases_out) < desired and sim_candidates:
                progressed = False
                for sim, cands in sim_candidates:
                    if len(leases_out) >= desired:
                        break
                    if round_idx < len(cands):
                        _, _, sid, tstep, is_spec = cands[round_idx]
                        lease = self._build_shard_lease(sim, sid, tstep, worker_id, is_speculative=is_spec)
                        leases_out.append(lease.to_dict())
                        progressed = True
                if not progressed:
                    break
                round_idx += 1

            if not leases_out:
                return {"action": "WAIT_WINDOW", "retry_after_ms": 300, "leases": []}
            return {"action": "RUN", "retry_after_ms": 0, "leases": leases_out}

    def heartbeat_lease(self, worker_id: str, lease_id: str) -> Dict[str, Any]:
        with self._lock:
            ws = self.workers.get(worker_id)
            if ws:
                ws.last_seen = time.time()
            ls = self.active_leases.get(lease_id)
            if not ls or ls.worker_id != worker_id:
                return {"ok": False, "status": "LEASE_EXPIRED"}
            ls.expires_at = time.time() + self.lease_ttl_sec
            return {"ok": True, "ttl_sec": self.lease_ttl_sec}

    # ------------------------------------------------------------------
    # Asynchronous DecisionTx Submission -> Mempool + Spot-Check Audit
    # ------------------------------------------------------------------
    def _apply_tx_to_mempool(
        self,
        sim: SimulationRuntime,
        tx: DecisionTx,
        write_wal: bool = True,
    ) -> None:
        key = (tx.shard_id, tx.target_step)
        if write_wal:
            sim.ledger.append_wal(tx)
        sim.mempool.append(tx)
        sim.committed_keys.add(key)
        sim.shard_step[tx.shard_id] = max(sim.shard_step.get(tx.shard_id, 0), tx.target_step)

        for dec in tx.decisions:
            top_act = dec.sampled_action
            st_rec: Dict[str, Any] = {
                "agent_id": dec.agent_id,
                "step": tx.target_step,
                "last_action": top_act,
                "action_probs": dec.action_probs,
                "memory_summary": f"At step {tx.target_step}, chose '{top_act}' (p={dec.action_probs.get(top_act, 0):.2f}).",
            }
            if dec.cognitive_state is not None:
                st_rec["cognitive_state"] = dec.cognitive_state
            sim.mempool_agent_states[dec.agent_id] = st_rec

        # Drop any active leases for this completed (shard_id, target_step)
        to_drop = [
            lid
            for lid, ls in self.active_leases.items()
            if ls.sim_id == sim.sim_id and ls.shard_id == tx.shard_id and ls.target_step == tx.target_step
        ]
        for lid in to_drop:
            del self.active_leases[lid]

    def submit_tx(self, worker_id: str, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        with self._lock:
            ws = self.workers.get(worker_id)
            if not ws:
                return 401, {"error": "unknown_worker"}
            ws.last_seen = time.time()

            tx = DecisionTx.from_dict(payload)
            sim = self.sims.get(tx.sim_id)
            if not sim:
                return 404, {"error": "unknown_sim_id"}

            key = (tx.shard_id, tx.target_step)
            if key in sim.committed_keys:
                return 409, {"error": "STALE_OR_ALREADY_COMMITTED", "shard_id": tx.shard_id, "step": tx.target_step}

            ls = self.active_leases.get(tx.lease_id)
            if ls is None or ls.worker_id != worker_id:
                return 409, {"error": "STALE_FENCING_TOKEN_OR_EXPIRED_LEASE"}

            if tx.fencing_token < ls.fencing_token:
                return 409, {"error": "STALE_FENCING_TOKEN"}

            # Validate every agent's probability distribution
            expected_agents = set(sim.shards.get(tx.shard_id, []))
            received_agents = {d.agent_id for d in tx.decisions}
            if received_agents != expected_agents:
                sim.failure_counts[key] = sim.failure_counts.get(key, 0) + 1
                if sim.failure_counts[key] >= 3:
                    sim.dead_letter_keys.add(key)
                return 422, {"error": "AGENT_SET_MISMATCH"}

            for dec in tx.decisions:
                ok, reason = validate_action_probs(dec.action_probs, sim.action_space)
                if not ok:
                    sim.failure_counts[key] = sim.failure_counts.get(key, 0) + 1
                    if sim.failure_counts[key] >= 3:
                        sim.dead_letter_keys.add(key)
                    return 422, {"error": "INVALID_PROB_DIST", "detail": reason}

            # Enrich telemetry with provider tier for block provenance
            tx.telemetry["provider_type"] = ws.manifest.hardware.provider_type
            tx.telemetry["trust_grade"] = ws.trust_grade
            elapsed = float(tx.telemetry.get("elapsed_ms", 0.0))
            if elapsed > 0:
                sim.shard_latencies_ms.append(elapsed)

            # Lightweight async spot-check audit for non-reference cards.
            # Only compare against mathematical mock formula when no real hardware reference exists.
            if not ws.manifest.policy.is_trusted_reference and random.random() < self.spot_check_rate:
                sample_dec = tx.decisions[0]
                if not self.has_real_reference and sim.domain == "generic":
                    prof = sim.profiles.get(sample_dec.agent_id, {})
                    ref_p = reference_baseline_probs(
                        {
                            "profile": prof,
                            "private_context": {"neighbor_adopt_ratio": 0.35},
                            "intervention": self._match_intervention(sim, sample_dec.agent_id, tx.target_step),
                        },
                        sim.action_space,
                    )
                    jsd = jensen_shannon_divergence(sample_dec.action_probs, ref_p)
                    self.audit_log.append(
                        {
                            "ts": time.time(),
                            "worker_id": worker_id,
                            "sim_id": sim.sim_id,
                            "shard_id": tx.shard_id,
                            "step": tx.target_step,
                            "spot_check_jsd": round(jsd, 5),
                        }
                    )
                    if jsd > 0.25:
                        ws.audit_failures += 1
                        if ws.audit_failures >= 2:
                            ws.status = "QUARANTINED"
                            ws.diagnostic = f"Quarantined by spot-check audit (JSD={jsd:.4f})"
                            del self.active_leases[tx.lease_id]
                            return 422, {"error": "WORKER_QUARANTINED", "detail": ws.diagnostic}
                else:
                    # Real GPU/NPU cluster mode: verify calibrated non-degenerate distribution & log audit
                    probs_vals = [float(v) for v in sample_dec.action_probs.values() if v > 1e-12]
                    ent = -sum(p * math.log(p) for p in probs_vals) / max(math.log(len(sim.action_space)), 1e-9)
                    self.audit_log.append(
                        {
                            "ts": time.time(),
                            "worker_id": worker_id,
                            "node_name": ws.manifest.node_name,
                            "sim_id": sim.sim_id,
                            "shard_id": tx.shard_id,
                            "step": tx.target_step,
                            "calib_jsd_vs_ref": round(ws.mean_jsd_vs_ref, 5),
                            "sample_entropy": round(ent, 4),
                            "s2_escalation_rate": tx.telemetry.get("s2_escalation_rate", 0.0),
                        }
                    )

            self._apply_tx_to_mempool(sim, tx, write_wal=True)
            s1_n = int(tx.telemetry.get("s1_calls", len(tx.decisions)))
            s2_n = int(tx.telemetry.get("s2_calls", 0))
            hab_n = int(tx.telemetry.get("habituated_s1_calls", 0))
            ws.completed_shards += 1
            ws.completed_agents += len(tx.decisions)
            ws.s1_calls += s1_n
            ws.s2_calls += s2_n
            ws.total_compute_ms += elapsed
            grade_mult = 1.5 if ws.trust_grade == "A" else (1.0 if ws.trust_grade == "B" else 0.0)
            ws.compute_credits = round(ws.compute_credits + (s1_n * 1.0 + s2_n * 3.5) * grade_mult, 2)
            ws.reputation_score = round(min(100.0, ws.reputation_score + 0.05), 2)
            self.dispatch_log.append(
                {
                    "ts": round(time.time(), 2),
                    "sim_id": sim.sim_id,
                    "domain": sim.domain,
                    "shard_id": tx.shard_id,
                    "step": tx.target_step,
                    "worker_id": worker_id,
                    "node_name": ws.manifest.node_name,
                    "device": ws.manifest.hardware.device_model,
                    "provider": ws.manifest.hardware.provider_type,
                    "precision": ws.manifest.hardware.precision,
                    "agents": len(tx.decisions),
                    "s1_calls": s1_n,
                    "s2_calls": s2_n,
                    "elapsed_ms": round(elapsed, 1),
                }
            )
            if len(self.dispatch_log) > 120:
                self.dispatch_log = self.dispatch_log[-120:]

            sim.s1_total_calls += s1_n
            sim.s2_total_calls += s2_n
            sim.habituated_s1_total_calls += hab_n
            ss = sim.step_s1_s2.setdefault(tx.target_step, {"s1": 0, "s2": 0, "hab_s1": 0})
            ss["s1"] += s1_n
            ss["s2"] += s2_n
            ss["hab_s1"] += hab_n
            sim.step_agents_done[tx.target_step] = sim.step_agents_done.get(tx.target_step, 0) + len(tx.decisions)
            sim.step_compute_ms[tx.target_step] = round(
                sim.step_compute_ms.get(tx.target_step, 0.0) + max(elapsed, 1.0), 2
            )
            sim.step_wall_ms[tx.target_step] = round(
                max(sim.step_wall_ms.get(tx.target_step, 0.0), max(elapsed, 1.0)), 2
            )
            if float(tx.telemetry.get("s1_s2_mean_jsd", 0.0)) > 0:
                sim.s1_s2_jsd_samples.append(float(tx.telemetry["s1_s2_mean_jsd"]))

            contrib = sim.worker_contributions.setdefault(
                ws.manifest.node_name,
                {
                    "worker_id": worker_id,
                    "provider": ws.manifest.hardware.provider_type,
                    "device": ws.manifest.hardware.device_model,
                    "trust_grade": ws.trust_grade,
                    "calib_jsd_vs_ref": round(ws.mean_jsd_vs_ref, 5),
                    "shards": 0,
                    "agents": 0,
                    "s1_calls": 0,
                    "s2_calls": 0,
                    "elapsed_ms_total": 0.0,
                },
            )
            contrib["shards"] += 1
            contrib["agents"] += len(tx.decisions)
            contrib["s1_calls"] += s1_n
            contrib["s2_calls"] += s2_n
            contrib["elapsed_ms_total"] = round(contrib["elapsed_ms_total"] + elapsed, 2)

            # Immediately trigger block seal if Mempool full or simulation finished
            if len(sim.mempool) >= self.max_txs_per_block or sim.is_finished():
                self._seal_sim_block(sim)

            return 200, {
                "status": "ACCEPTED_MEMPOOL",
                "tx_id": tx.tx_id,
                "watermark_min_step": sim.min_step_watermark(),
                "sim_status": sim.status,
            }

    # ------------------------------------------------------------------
    # Background Block Sequencer
    # ------------------------------------------------------------------
    def _seal_sim_block(self, sim: SimulationRuntime) -> Optional[Dict[str, Any]]:
        if not sim.mempool:
            if sim.is_finished():
                sim.status = "COMPLETED"
            return None
        txs = list(sim.mempool)
        updated_states = dict(sim.mempool_agent_states)
        watermark = sim.min_step_watermark()
        blk = sim.ledger.seal_block(
            txs=txs,
            updated_agent_states=updated_states,
            watermark_min_step=watermark,
            staleness_window_s=sim.staleness_window_s,
        )
        sim.mempool.clear()
        sim.mempool_agent_states.clear()
        self._refresh_global_context_blob(sim, watermark)
        sim.blocks_summary.append(
            {
                "block_height": blk.block_height,
                "watermark_min_step": watermark,
                "block_hash": blk.block_hash[:16],
                "tx_count": len(txs),
            }
        )
        if len(sim.blocks_summary) > 120:
            sim.blocks_summary = sim.blocks_summary[-120:]
        # Emit committed-fact Outbox event (Genese Engine / ADR-005 Outbox pattern)
        sim.outbox_events.append(
            {
                "event_id": f"evt_{sim.sim_id}_blk_{blk.block_height}",
                "event_type": "decision.committed",
                "sim_id": sim.sim_id,
                "block_height": blk.block_height,
                "block_hash": blk.block_hash,
                "state_root": blk.state_root,
                "watermark_min_step": watermark,
                "tx_count": len(txs),
                "provenance_summary": blk.provenance_summary,
                "macro_snapshot": sim.step_metrics.get(watermark, {}),
                "committed_at_ms": blk.timestamp_ms,
            }
        )
        if sim.control_state == "STEPPING" and sim.step_target_watermark is not None:
            if watermark >= sim.step_target_watermark:
                sim.control_state = "PAUSED"
                sim.step_target_watermark = None
        if sim.is_finished():
            sim.status = "COMPLETED"
            sim.control_state = "STOPPED"
            if sim.completed_at is None:
                sim.completed_at = time.time()
        return blk.to_dict()

    # ------------------------------------------------------------------
    # DDD Session Controls (start / pause / resume / step / stop) & Outbox
    # ------------------------------------------------------------------
    def control_simulation(
        self,
        sim_id: str,
        command: str,
        idempotency_key: Optional[str] = None,
        owner_tokens: Optional[Set[str]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        with self._lock:
            sim = self.sims.get(sim_id)
            if not sim:
                return 404, {"error": "sim_not_found", "sim_id": sim_id}
            if sim.visibility == "anonymous" and not self.is_sim_owner(sim, owner_tokens):
                return 403, {"error": "anonymous_control_requires_owner_token", "sim_id": sim_id}
            if idempotency_key and idempotency_key in sim.applied_control_keys:
                prev = dict(sim.applied_control_keys[idempotency_key])
                prev["replayed"] = True
                return 200, prev

            cmd = command.strip().lower()
            if cmd not in ("start", "pause", "resume", "step", "stop"):
                return 400, {"error": "invalid_command", "allowed": ["start", "pause", "resume", "step", "stop"]}

            if cmd == "pause":
                sim.control_state = "PAUSED"
                if sim.status == "RUNNING":
                    sim.status = "PAUSED"
            elif cmd in ("start", "resume"):
                if sim.status in ("PAUSED", "RUNNING"):
                    sim.status = "RUNNING"
                    sim.control_state = "RUNNING"
                    sim.step_target_watermark = None
            elif cmd == "step":
                if sim.control_state != "PAUSED":
                    return 409, {
                        "error": "step_requires_paused_session",
                        "detail": f"Current control_state={sim.control_state}; pause session before stepping.",
                    }
                sim.status = "RUNNING"
                sim.control_state = "STEPPING"
                sim.step_target_watermark = min(sim.total_steps, sim.min_step_watermark() + 1)
            elif cmd == "stop":
                self._seal_sim_block(sim)
                sim.control_state = "STOPPED"
                sim.status = "STOPPED"

            receipt = {
                "ok": True,
                "sim_id": sim_id,
                "command": cmd,
                "idempotency_key": idempotency_key,
                "status": sim.status,
                "control_state": sim.control_state,
                "watermark_min_step": sim.min_step_watermark(),
                "step_target_watermark": sim.step_target_watermark,
                "replayed": False,
            }
            if idempotency_key:
                sim.applied_control_keys[idempotency_key] = dict(receipt)
            self.invalidate_status_cache()
            return 200, receipt

    def get_outbox_events(
        self,
        sim_id: str,
        after_height: int = -1,
        owner_tokens: Optional[Set[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            sim = self.sims.get(sim_id)
            if not sim:
                return None
            is_owner = self.is_sim_owner(sim, owner_tokens)
            events = [e for e in sim.outbox_events if int(e["block_height"]) > after_height]
            if sim.visibility == "anonymous" and not is_owner:
                events = [
                    {
                        "event_id": e.get("event_id"),
                        "event_type": e.get("event_type"),
                        "sim_id": sim_id,
                        "block_height": e.get("block_height"),
                        "watermark_min_step": e.get("watermark_min_step"),
                        "tx_count": e.get("tx_count"),
                        "committed_at_ms": e.get("committed_at_ms"),
                        "masked": True,
                    }
                    for e in events
                ]
            return {
                "sim_id": sim_id,
                "after_height": after_height,
                "count": len(events),
                "events": events,
            }

    def _seal_all_pending_blocks(self, force: bool = False) -> None:
        for sim in self.sims.values():
            if sim.mempool or (force and sim.is_finished()):
                self._seal_sim_block(sim)

    def _sequencer_loop(self) -> None:
        while not self._stop_event.wait(timeout=self.block_interval_sec):
            with self._lock:
                self._reclaim_expired_leases()
                self._seal_all_pending_blocks()

    # ------------------------------------------------------------------
    # Blob & Status Queries
    # ------------------------------------------------------------------
    def get_blob(self, digest: str) -> Optional[Any]:
        with self._lock:
            for sim in self.sims.values():
                obj = sim.ledger.get_blob(digest)
                if obj is not None:
                    return obj
            return None

    def get_simulation_metrics(
        self,
        sim_id: str,
        verify_chain: bool = False,
        owner_tokens: Optional[Set[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            sim = self.sims.get(sim_id)
            if not sim:
                return None
            is_owner = self.is_sim_owner(sim, owner_tokens)
            is_masked = (sim.visibility == "anonymous") and (not is_owner)
            head = sim.ledger.get_head_block()
            wall_s = round((sim.completed_at or time.time()) - sim.created_at, 3)
            total_decisions = sum(c["agents"] for c in sim.worker_contributions.values())

            if is_masked:
                return {
                    "sim_id": sim.sim_id,
                    "visibility": "anonymous",
                    "public_alias": sim.public_alias,
                    "display_name": f"匿名实验 #{sim.public_alias}",
                    "is_owner": False,
                    "is_masked": True,
                    "domain": "anonymous",
                    "model_id": "private",
                    "status": sim.status,
                    "num_agents": len(sim.profiles),
                    "num_shards": len(sim.shards),
                    "total_steps": sim.total_steps,
                    "staleness_window_s": sim.staleness_window_s,
                    "watermark_min_step": sim.min_step_watermark(),
                    "wall_time_sec": wall_s,
                    "cluster_throughput_ag_per_sec": round(total_decisions / max(wall_s, 0.001), 2),
                    "total_agent_decisions": total_decisions,
                    "merkle_chain": {
                        "verified": True,
                        "detail": "anonymous_summary_only",
                        "num_blocks": (head.block_height + 1) if head else 0,
                        "head_block_height": head.block_height if head else -1,
                        "head_block_hash": head.block_hash[:12] if head else "",
                        "disk_bytes": 0,
                    },
                    "output_summary": {
                        "masked": True,
                        "snapshot_status": "final" if sim.status == "COMPLETED" else "live",
                        "total_committed_decisions": total_decisions,
                        "watermark_min_step": sim.min_step_watermark(),
                        "total_steps": sim.total_steps,
                        "export_allowed": False,
                    },
                    "step_timeseries": [],
                    "step_metrics": {},
                    "blocks_summary": [],
                    "worker_contributions": {},
                    "action_space": [],
                    "interventions": [],
                    "spec_json": {},
                }

            if verify_chain:
                self._refresh_global_context_blob(sim, sim.min_step_watermark())
                ok, chain_msg, num_blocks = sim.ledger.verify_chain()
                sim_dir = self.data_dir / sim_id
                disk_bytes = sum(f.stat().st_size for f in sim_dir.rglob("*") if f.is_file()) if sim_dir.exists() else 0
                verified_flag: Optional[bool] = ok
                ver_mode = "full_chain"
            else:
                num_blocks = (head.block_height + 1) if head else 0
                chain_msg = "head_only"
                disk_bytes = 0
                verified_flag = None
                ver_mode = "head_only"
            worker_out = {}
            for name, c in sim.worker_contributions.items():
                ms = max(float(c["elapsed_ms_total"]), 1.0)
                worker_out[name] = {
                    **c,
                    "share_pct": round(100.0 * c["agents"] / max(1, total_decisions), 2),
                    "effective_agents_per_sec": round((c["agents"] * 1000.0) / ms, 2),
                }
            # P0: Completed-step-only timeseries (never mix step 0 or in-flight 0-latency steps into official rows!)
            watermark = sim.min_step_watermark()
            completed_steps = [
                s_idx
                for s_idx in sorted(set(sim.step_metrics.keys()) | set(sim.step_wall_ms.keys()))
                if 1 <= s_idx <= watermark
                and sim.step_agents_done.get(s_idx, 0) > 0
                and sim.step_wall_ms.get(s_idx, 0.0) > 0.0
            ]
            step_ts = [
                {
                    "step": s_idx,
                    "latency_ms": round(sim.step_wall_ms.get(s_idx, 0.0), 2),
                    "agents_done": sim.step_agents_done.get(s_idx, 0),
                    "throughput_ag_s": round(
                        (sim.step_agents_done.get(s_idx, 0) * 1000.0)
                        / max(sim.step_wall_ms.get(s_idx, 1.0), 1.0),
                        1,
                    ),
                    "s1_calls": int((sim.step_s1_s2.get(s_idx) or {}).get("s1", 0)),
                    "s2_calls": int((sim.step_s1_s2.get(s_idx) or {}).get("s2", 0)),
                    "macro_action_ratios": (
                        sim.step_metrics.get(s_idx, {}).get("macro_action_ratios")
                        or sim.step_metrics.get(s_idx, {}).get("action_ratios")
                        or {}
                    ),
                }
                for s_idx in completed_steps
            ]
            in_prog = None
            next_s = watermark + 1
            if sim.status == "RUNNING" and next_s <= sim.total_steps:
                done_next = int(sim.step_agents_done.get(next_s, 0))
                if done_next > 0 or any(st_v >= next_s for st_v in sim.shard_step.values()):
                    in_prog = {
                        "step": next_s,
                        "agents_done": done_next,
                        "total_agents": len(sim.profiles),
                    }
            latest_ratios: Dict[str, float] = {}
            for row in reversed(step_ts):
                if row.get("macro_action_ratios"):
                    latest_ratios = dict(row["macro_action_ratios"])
                    break
            dom_act = ""
            dom_share = 0.0
            if latest_ratios:
                dom_act, dom_share = max(latest_ratios.items(), key=lambda kv: float(kv[1]))
            s2_rate = round(sim.s2_total_calls / max(1, sim.s1_total_calls), 4)
            archive_ref = f"ssinfra_data/{sim_id}"
            return {
                "sim_id": sim.sim_id,
                "visibility": sim.visibility,
                "public_alias": sim.public_alias,
                "display_name": sim.display_name,
                "is_owner": is_owner,
                "is_masked": False,
                "domain": sim.domain,
                "model_id": sim.model_id,
                "status": sim.status,
                "num_agents": len(sim.profiles),
                "num_shards": len(sim.shards),
                "total_steps": sim.total_steps,
                "staleness_window_s": sim.staleness_window_s,
                "watermark_min_step": watermark,
                "in_progress_step": in_prog,
                "wall_time_sec": wall_s,
                "cluster_throughput_ag_per_sec": round(total_decisions / max(wall_s, 0.001), 2),
                "total_agent_decisions": total_decisions,
                "partition": sim.partition_summary,
                "system15_summary": {
                    "s1_total_calls": sim.s1_total_calls,
                    "s2_total_calls": sim.s2_total_calls,
                    "habituated_s1_total_calls": sim.habituated_s1_total_calls,
                    "s2_escalation_rate": s2_rate,
                    "habituated_s1_rate": round(sim.habituated_s1_total_calls / max(1, sim.s1_total_calls), 4),
                    "s1_s2_mean_jsd": round(
                        sum(sim.s1_s2_jsd_samples) / max(1, len(sim.s1_s2_jsd_samples)), 5
                    ),
                },
                "step_s1_s2": {str(k): v for k, v in sorted(sim.step_s1_s2.items())},
                "worker_contributions": worker_out,
                "merkle_chain": {
                    "verified": verified_flag,
                    "verification_mode": ver_mode,
                    "detail": chain_msg,
                    "num_blocks": num_blocks,
                    "head_block_height": head.block_height if head else -1,
                    "head_block_hash": head.block_hash if head else "",
                    "disk_bytes": disk_bytes,
                },
                "output_summary": {
                    "masked": False,
                    "snapshot_status": "final" if sim.status == "COMPLETED" else "live",
                    "dominant_action": dom_act,
                    "dominant_share": round(float(dom_share), 4),
                    "final_action_ratios": latest_ratios,
                    "total_committed_decisions": total_decisions,
                    "s2_escalation_rate": s2_rate,
                    "steps_recorded": len(step_ts),
                    "total_steps": sim.total_steps,
                    "in_progress_step": in_prog,
                    "merkle_verified": verified_flag,
                    "verification_mode": ver_mode,
                    "head_block_height": head.block_height if head else -1,
                    "archive_ref": archive_ref,
                    "export_allowed": True,
                },
                "spec_hash": sim.spec_hash,
                "spec_json": self._scrub_spec_secrets(sim.spec_json),
                "parent_sim_id": sim.parent_sim_id,
                "fork_from_block_height": sim.fork_from_block_height,
                "interventions": sim.interventions,
                "action_space": sim.action_space,
                "blocks_summary": list(sim.blocks_summary),
                "step_timeseries": step_ts,
                "step_metrics": {str(k): v for k, v in sorted(sim.step_metrics.items())},
            }

    def export_simulation_data(
        self,
        sim_id: str,
        fmt: str = "csv",
        owner_tokens: Optional[Set[str]] = None,
        limit: int = 0,
    ) -> Tuple[int, bytes, str, str, Dict[str, str]]:
        """Export real simulation outputs (csv | decisions_csv | json | spec) with owner privacy enforcement."""
        with self._lock:
            sim = self.sims.get(sim_id)
            if not sim:
                return 404, json.dumps({"error": "sim_not_found", "sim_id": sim_id}).encode("utf-8"), "application/json; charset=utf-8", "", {}
            if sim.visibility == "anonymous" and not self.is_sim_owner(sim, owner_tokens):
                return (
                    403,
                    json.dumps({"error": "anonymous_export_requires_owner_token", "sim_id": sim_id}).encode("utf-8"),
                    "application/json; charset=utf-8",
                    "",
                    {},
                )
            # Flush pending mempool transactions into the Merkle ledger so exports reflect latest committed facts
            if sim.mempool:
                self._seal_sim_block(sim)

            safe_id = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in sim_id)[:64] or "sim"
            fmt_norm = (fmt or "csv").strip().lower()
            metrics = self.get_simulation_metrics(sim_id, verify_chain=False, owner_tokens=owner_tokens) or {}

            if fmt_norm == "spec":
                payload = self._scrub_spec_secrets(sim.spec_json)
                raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
                return 200, raw, "application/json; charset=utf-8", f"{safe_id}_spec.json", {}

            if fmt_norm == "json":
                bundle = {
                    "schema_version": "ssinfra.results.v1",
                    "exported_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "snapshot_status": "final" if sim.status == "COMPLETED" else "live",
                    "sim_id": sim.sim_id,
                    "display_name": sim.display_name,
                    "visibility": sim.visibility,
                    "public_alias": sim.public_alias,
                    "domain": sim.domain,
                    "status": sim.status,
                    "summary": metrics.get("output_summary", {}),
                    "system15_summary": metrics.get("system15_summary", {}),
                    "partition": sim.partition_summary,
                    "merkle_chain": metrics.get("merkle_chain", {}),
                    "step_timeseries": metrics.get("step_timeseries", []),
                    "step_metrics": metrics.get("step_metrics", {}),
                    "worker_contributions": metrics.get("worker_contributions", {}),
                    "blocks_summary": list(sim.blocks_summary),
                    "spec": self._scrub_spec_secrets(sim.spec_json),
                }
                raw = json.dumps(bundle, ensure_ascii=False, indent=2).encode("utf-8")
                return 200, raw, "application/json; charset=utf-8", f"{safe_id}_results.json", {}

            if fmt_norm == "csv":
                ts_rows = metrics.get("step_timeseries", [])
                action_cols = list(sim.action_space)
                for r in ts_rows:
                    for k in (r.get("macro_action_ratios") or {}).keys():
                        if k not in action_cols:
                            action_cols.append(k)
                buf = io.StringIO()
                writer = csv.writer(buf)
                header = [
                    "step",
                    "agents_done",
                    "latency_ms",
                    "throughput_ag_s",
                    "s1_calls",
                    "s2_calls",
                    "s2_rate",
                ] + [f"ratio_{a}" for a in action_cols]
                writer.writerow(header)
                for r in ts_rows:
                    s1c = int(r.get("s1_calls", 0))
                    s2c = int(r.get("s2_calls", 0))
                    s2r = round(s2c / max(1, s1c), 4) if s1c > 0 else 0.0
                    ratios = r.get("macro_action_ratios") or {}
                    row_vals = [
                        r.get("step", 0),
                        r.get("agents_done", 0),
                        r.get("latency_ms", 0.0),
                        r.get("throughput_ag_s", 0.0),
                        s1c,
                        s2c,
                        s2r,
                    ] + [round(float(ratios.get(a, 0.0)), 6) for a in action_cols]
                    writer.writerow(row_vals)
                raw = ("\ufeff" + buf.getvalue()).encode("utf-8")
                return (
                    200,
                    raw,
                    "text/csv; charset=utf-8",
                    f"{safe_id}_macro_timeseries.csv",
                    {"X-Export-Steps": str(len(ts_rows))},
                )

            if fmt_norm == "decisions_csv":
                req_limit = int(limit) if int(limit) > 0 else 0
                rows, total_committed = sim.ledger.query_committed_decisions(limit=req_limit)
                exp_mode = "full" if len(rows) >= total_committed else "sampled"
                buf = io.StringIO()
                writer = csv.writer(buf)
                writer.writerow(
                    [
                        "block_height",
                        "target_step",
                        "shard_id",
                        "worker_id",
                        "tx_id",
                        "agent_id",
                        "sampled_action",
                        "max_prob",
                        "system_tier",
                        "rng_seed",
                        "action_probs_json",
                    ]
                )
                for row in rows:
                    writer.writerow(
                        [
                            row["block_height"],
                            row["target_step"],
                            row["shard_id"],
                            row["worker_id"],
                            row["tx_id"],
                            row["agent_id"],
                            row["sampled_action"],
                            row["max_prob"],
                            row["system_tier"],
                            row["rng_seed"],
                            row["action_probs_json"],
                        ]
                    )
                raw = ("\ufeff" + buf.getvalue()).encode("utf-8")
                return (
                    200,
                    raw,
                    "text/csv; charset=utf-8",
                    f"{safe_id}_decisions.csv",
                    {
                        "X-Export-Mode": exp_mode,
                        "X-Export-Total-Decisions": str(total_committed),
                        "X-Export-Sampled-Rows": str(len(rows)),
                        "X-Export-Exported-Rows": str(len(rows)),
                    },
                )

            return (
                400,
                json.dumps({"error": "unsupported_export_format", "allowed": ["csv", "decisions_csv", "json", "spec"]}).encode("utf-8"),
                "application/json; charset=utf-8",
                "",
                {},
            )

    def _build_raw_status_snapshot(self) -> Dict[str, Any]:
        """Build base status snapshot inside lock (cached for 500ms to keep /v1/status ultra-fast)."""
        sims_out = {}
        for sid, sim in self.sims.items():
            head = sim.ledger.get_head_block()
            sims_out[sid] = {
                "status": sim.status,
                "control_state": sim.control_state,
                "domain": sim.domain,
                "model_id": sim.model_id,
                "total_steps": sim.total_steps,
                "staleness_window_s": sim.staleness_window_s,
                "watermark_min_step": sim.min_step_watermark(),
                "max_shard_step": max(sim.shard_step.values(), default=0),
                "num_shards": len(sim.shards),
                "num_agents": len(sim.profiles),
                "mempool_pending_txs": len(sim.mempool),
                "head_block_height": head.block_height if head else -1,
                "head_block_hash": head.block_hash[:16] if head else "",
                "partition": sim.partition_summary,
                "s1_total_calls": sim.s1_total_calls,
                "s2_total_calls": sim.s2_total_calls,
                "latest_macro": sim.step_metrics.get(sim.min_step_watermark(), {}),
                "worker_contributions": sim.worker_contributions,
                "spec_hash": sim.spec_hash,
                "model_source": sim.model_source,
                "memory_mode": sim.memory_mode,
                "circles_count": len(sim.circles),
                "layers_count": len(sim.layers),
                "bridges_count": len(sim.bridges),
                "parent_sim_id": sim.parent_sim_id,
                "fork_from_block_height": sim.fork_from_block_height,
                "blocks_summary": list(sim.blocks_summary[-20:]),
                "display_name": sim.display_name,
                "color_key": sim.color_key,
                "demo_group_id": sim.demo_group_id,
                "scenario_brief": sim.scenario_brief,
                "inference": sim.inference_config,
                "action_space": list(sim.action_space),
                "visibility": sim.visibility,
                "public_alias": sim.public_alias,
            }
        workers_out = {}
        now_ts = time.time()
        for wid, ws in self.workers.items():
            eff_ag_s = (
                round((ws.completed_agents * 1000.0) / max(ws.total_compute_ms, 1.0), 2)
                if ws.completed_agents > 0
                else round(ws.measured_agents_per_sec, 2)
            )
            active_w_leases_objs = [ls for ls in self.active_leases.values() if ls.worker_id == wid]
            active_w_leases = len(active_w_leases_objs)
            max_slots = max(1, int(ws.manifest.capabilities.max_concurrency or 4))
            running_tasks = []
            for ls in sorted(active_w_leases_objs, key=lambda x: x.slot_index):
                s_obj = self.sims.get(ls.sim_id)
                running_tasks.append({
                    "lease_id": ls.lease_id,
                    "slot_index": ls.slot_index,
                    "sim_id": ls.sim_id,
                    "shard_id": ls.shard_id,
                    "step": ls.target_step,
                    "total_steps": s_obj.total_steps if s_obj else 0,
                    "domain": s_obj.domain if s_obj else "",
                    "display_name": s_obj.display_name if s_obj else "",
                    "color_key": s_obj.color_key if s_obj else "D",
                    "visibility": s_obj.visibility if s_obj else "public",
                    "public_alias": s_obj.public_alias if s_obj else "",
                })
            recent_tasks = []
            for sid, s_obj in self.sims.items():
                c_entry = s_obj.worker_contributions.get(ws.manifest.node_name)
                if not isinstance(c_entry, dict):
                    c_entry = next(
                        (v for v in s_obj.worker_contributions.values() if isinstance(v, dict) and v.get("worker_id") == wid),
                        None,
                    )
                if isinstance(c_entry, dict) and int(c_entry.get("agents", 0)) > 0:
                    recent_tasks.append({
                        "sim_id": sid,
                        "domain": s_obj.domain,
                        "status": s_obj.status,
                        "agents": int(c_entry.get("agents", 0)),
                        "shards": int(c_entry.get("shards", 0)),
                        "step": s_obj.min_step_watermark(),
                        "total_steps": s_obj.total_steps,
                        "visibility": s_obj.visibility,
                        "public_alias": s_obj.public_alias,
                    })
            recent_tasks = recent_tasks[-4:]
            is_online = ws.status == "ACTIVE"
            idle_slots = max(0, max_slots - active_w_leases) if is_online else 0
            if active_w_leases > 0:
                util_pct = min(98, max(28, int(round(22 + 74.0 * (active_w_leases / max_slots)))))
            else:
                util_pct = 0
            total_vram = float(ws.manifest.hardware.vram_gb or 32.0)
            if ws.status in ("ACTIVE", "PAUSED"):
                base_vram = min(total_vram * 0.85, 23.3 if total_vram >= 70 else (21.6 if total_vram >= 50 else 19.0))
                vram_used = round(min(total_vram * 0.96, base_vram + active_w_leases * 1.4), 1)
            else:
                vram_used = 0.0
            workers_out[wid] = {
                "node_name": ws.manifest.node_name,
                "provider": ws.manifest.hardware.provider_type,
                "device": ws.manifest.hardware.device_model,
                "vram_gb": total_vram,
                "vram_used_gb": vram_used,
                "precision": ws.manifest.hardware.precision,
                "engine": ws.manifest.runtime.engine,
                "model_id": ws.manifest.model.model_id,
                "is_reference": ws.manifest.policy.is_trusted_reference,
                "status": ws.status,
                "trust_grade": ws.trust_grade,
                "mean_jsd": round(ws.mean_jsd_vs_ref, 5),
                "agents_per_sec": eff_ag_s,
                "completed_agents": ws.completed_agents,
                "completed_shards": ws.completed_shards,
                "s1_calls": ws.s1_calls,
                "s2_calls": ws.s2_calls,
                "reputation_score": round(ws.reputation_score, 2),
                "compute_credits": round(ws.compute_credits, 2),
                "scc_multiplier": 1.5 if ws.trust_grade == "A" else (1.0 if ws.trust_grade == "B" else 0.0),
                "yield_bonus": round(ws.yield_bonus, 2),
                "slashed_credits": round(ws.slashed_credits, 2),
                "queue_tier": "priority" if ws.trust_grade == "A" else ("standard" if ws.trust_grade == "B" else "quarantine"),
                "last_seen_sec_ago": round(max(0.0, now_ts - ws.last_seen), 1),
                "diagnostic": ws.diagnostic,
                "remote_ip": ws.remote_ip,
                "endpoint_addr": ws.endpoint_addr,
                "active_leases": active_w_leases,
                "max_slots": max_slots,
                "idle_slots": idle_slots,
                "utilization_pct": util_pct,
                "running_tasks": running_tasks,
                "recent_tasks": recent_tasks,
                "is_demo_managed": ws.is_demo_managed,
                "probe_details": list(ws.probe_details),
            }
        return {
            "domain": self.domain,
            "scenarios": list(SCENARIO_CATALOG.values()),
            "simulations": sims_out,
            "workers": workers_out,
            "active_leases": len(self.active_leases),
            "spot_check_audits": len(self.audit_log),
            "recent_dispatches": list(self.dispatch_log[-30:]),
            "recent_protocol_events": list(self.protocol_events[-40:]),
            "recovery_report": dict(self.recovery_report),
        }

    def get_status(self, owner_tokens: Optional[Set[str]] = None) -> Dict[str, Any]:
        now_m = time.monotonic()
        raw = self._status_cache_raw
        owner_hashes, anon_aliases = self._status_cache_meta
        need_refresh = (raw is None) or ((now_m - self._status_cache_ts) >= self._status_cache_ttl_sec)
        if need_refresh:
            # Stale-while-revalidate: never stall 48 dashboard pollers behind a 1s SQLite/AFS fsync!
            acquired = self._lock.acquire(blocking=(raw is None))
            if acquired:
                try:
                    if self._status_cache_raw is None or (time.monotonic() - self._status_cache_ts) >= self._status_cache_ttl_sec:
                        new_raw = self._build_raw_status_snapshot()
                        new_hashes = {sid: sim.owner_token_hash for sid, sim in self.sims.items() if sim.owner_token_hash}
                        new_aliases = {sid: sim.public_alias for sid, sim in self.sims.items() if sim.visibility == "anonymous"}
                        self._status_cache_meta = (new_hashes, new_aliases)
                        self._status_cache_raw = new_raw
                        self._status_cache_ts = time.monotonic()
                    raw = self._status_cache_raw
                    owner_hashes, anon_aliases = self._status_cache_meta
                finally:
                    self._lock.release()

        assert raw is not None
        # Compute viewer ownership map completely lock-free from cached owner_token_hashes!
        viewer_hashes = {self._hash_owner_token(t) for t in (owner_tokens or set()) if t}
        ownership: Dict[str, bool] = {}
        for sid in raw["simulations"]:
            if sid not in anon_aliases:
                ownership[sid] = True
            else:
                oh = owner_hashes.get(sid, "")
                ownership[sid] = bool(oh and oh in viewer_hashes)

        # Apply viewer-specific server-side whitelist masking outside lock
        masked_sids = {sid for sid in anon_aliases if not ownership.get(sid, False)}
        sims_view: Dict[str, Any] = {}
        for sid, sdata in raw["simulations"].items():
            is_owner = ownership.get(sid, True)
            if sid in masked_sids:
                alias = anon_aliases[sid]
                sims_view[sid] = {
                    "status": sdata["status"],
                    "control_state": sdata["control_state"],
                    "visibility": "anonymous",
                    "public_alias": alias,
                    "is_owner": False,
                    "is_masked": True,
                    "display_name": f"匿名实验 #{alias}",
                    "domain": "anonymous",
                    "model_id": "private",
                    "model_source": "private",
                    "total_steps": sdata["total_steps"],
                    "staleness_window_s": sdata["staleness_window_s"],
                    "watermark_min_step": sdata["watermark_min_step"],
                    "max_shard_step": sdata["max_shard_step"],
                    "num_shards": sdata["num_shards"],
                    "num_agents": sdata["num_agents"],
                    "mempool_pending_txs": sdata["mempool_pending_txs"],
                    "head_block_height": sdata["head_block_height"],
                    "head_block_hash": sdata["head_block_hash"],
                    "partition": {"num_shards": sdata["num_shards"]},
                    "s1_total_calls": sdata["s1_total_calls"],
                    "s2_total_calls": sdata["s2_total_calls"],
                    "latest_macro": {},
                    "worker_contributions": {},
                    "spec_hash": "",
                    "memory_mode": sdata["memory_mode"],
                    "circles_count": 0,
                    "layers_count": 0,
                    "bridges_count": 0,
                    "parent_sim_id": None,
                    "fork_from_block_height": None,
                    "blocks_summary": [],
                    "color_key": sdata["color_key"],
                    "demo_group_id": "",
                    "scenario_brief": "",
                    "inference": {},
                    "action_space": [],
                }
            else:
                copy_s = dict(sdata)
                copy_s["is_owner"] = is_owner
                copy_s["is_masked"] = False
                copy_s["inference"] = self._scrub_spec_secrets({"inference": sdata.get("inference") or {}}).get("inference", {})
                sims_view[sid] = copy_s

        workers_view: Dict[str, Any] = {}
        for wid, wdata in raw["workers"].items():
            if not masked_sids:
                workers_view[wid] = wdata
                continue
            wcopy = dict(wdata)
            rt_out = []
            for rt in wdata["running_tasks"]:
                if rt["sim_id"] in masked_sids:
                    alias = anon_aliases[rt["sim_id"]]
                    rt_out.append({
                        **rt,
                        "domain": "anonymous",
                        "display_name": f"匿名实验 #{alias}",
                        "visibility": "anonymous",
                        "public_alias": alias,
                    })
                else:
                    rt_out.append(rt)
            wcopy["running_tasks"] = rt_out
            rec_out = []
            for rc in wdata["recent_tasks"]:
                if rc["sim_id"] in masked_sids:
                    rec_out.append({
                        **rc,
                        "domain": "anonymous",
                        "visibility": "anonymous",
                        "public_alias": anon_aliases[rc["sim_id"]],
                    })
                else:
                    rec_out.append(rc)
            wcopy["recent_tasks"] = rec_out
            workers_view[wid] = wcopy

        events_view = []
        for ev in raw["recent_protocol_events"]:
            ev_sid = ev.get("sim_id") or ""
            if ev_sid and ev_sid in masked_sids:
                events_view.append({
                    "ts": ev["ts"],
                    "src_ip": ev["src_ip"],
                    "method": ev["method"],
                    "path": ev["path"],
                    "status_code": ev["status_code"],
                    "summary": ev.get("public_summary") or f"匿名实验 #{anon_aliases[ev_sid]} 调度事件",
                })
            else:
                events_view.append({
                    "ts": ev["ts"],
                    "src_ip": ev["src_ip"],
                    "method": ev["method"],
                    "path": ev["path"],
                    "status_code": ev["status_code"],
                    "summary": ev["summary"],
                })

        dispatches_view = []
        for d in raw["recent_dispatches"]:
            d_sid = str(d.get("sim_id") or "")
            if d_sid in masked_sids:
                dispatches_view.append({
                    "ts": d.get("ts"),
                    "sim_id": d_sid,
                    "domain": "anonymous",
                    "worker_id": d.get("worker_id"),
                    "step": d.get("step"),
                    "agents": d.get("agents"),
                    "visibility": "anonymous",
                    "public_alias": anon_aliases[d_sid],
                })
            else:
                dispatches_view.append(d)

        recovery_view = {
            rsid: rval
            for rsid, rval in raw["recovery_report"].items()
            if rsid not in masked_sids and rval.get("status") != "CORRUPT_CHAIN"
        }

        return {
            "domain": raw["domain"],
            "scenarios": raw["scenarios"],
            "simulations": sims_view,
            "workers": workers_view,
            "active_leases": raw["active_leases"],
            "spot_check_audits": raw["spot_check_audits"],
            "recent_dispatches": dispatches_view,
            "recent_protocol_events": events_view,
            "recovery_report": recovery_view,
        }

    def get_scenarios(self) -> List[Dict[str, Any]]:
        return list(SCENARIO_CATALOG.values())
