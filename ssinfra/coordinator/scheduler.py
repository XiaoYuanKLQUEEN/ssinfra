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
import math
from pathlib import Path
import random
import secrets
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from ssinfra.coordinator.ledger import MerkleStateLedger
from ssinfra.coordinator.partitioner import (
    PartitionResult,
    generate_modular_social_graph,
    partition_graph_micro_shards,
)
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
    audit_failures: int = 0
    diagnostic: str = ""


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
    status: str = "RUNNING"  # RUNNING | COMPLETED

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
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.join_key = join_key
        self.lease_ttl_sec = lease_ttl_sec
        self.block_interval_sec = block_interval_sec
        self.max_txs_per_block = max_txs_per_block
        self.spot_check_rate = spot_check_rate

        self._lock = threading.RLock()
        self.sims: Dict[str, SimulationRuntime] = {}
        self.workers: Dict[str, WorkerState] = {}
        self.token_to_worker: Dict[str, str] = {}
        self.active_leases: Dict[str, ActiveLease] = {}  # lease_id -> ActiveLease
        self.canary_cases: List[Dict[str, Any]] = default_canary_cases()
        self.canary_reference: Dict[str, Dict[str, float]] = {
            c["case_id"]: reference_baseline_probs(c, list(DEFAULT_ACTION_ANCHORS.values()))
            for c in self.canary_cases
        }
        self.audit_log: List[Dict[str, Any]] = []
        self.recovery_report: Dict[str, Any] = {}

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
    # Simulation Creation & Counterfactual Forking
    # ------------------------------------------------------------------
    def create_simulation(self, config: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            sim_id = config.get("sim_id") or f"sim_{int(time.time())}"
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
            action_anchors = dict(config.get("action_anchors", DEFAULT_ACTION_ANCHORS))
            action_space = [action_anchors[k] for k in sorted(action_anchors.keys())]
            interventions = list(config.get("interventions", []))

            if "profiles" in config and "adjacency" in config:
                profiles = dict(config["profiles"])
                adjacency = dict(config["adjacency"])
                agent_ids = sorted(profiles.keys())
            else:
                agent_ids, adjacency, profiles = generate_modular_social_graph(
                    num_agents=num_agents,
                    num_communities=num_communities,
                    seed=seed,
                )

            part: PartitionResult = partition_graph_micro_shards(
                agent_ids=agent_ids,
                adjacency=adjacency,
                min_shard_size=min_shard_size,
                max_shard_size=max_shard_size,
                mode=partition_mode,
                seed=seed,
            )

            ledger = MerkleStateLedger(self.data_dir, sim_id)
            profile_hashes = {aid: ledger.put_blob(prof) for aid, prof in profiles.items()}

            initial_states: Dict[str, Dict[str, Any]] = {}
            for aid in agent_ids:
                initial_states[aid] = {
                    "agent_id": aid,
                    "step": 0,
                    "last_action": "wait",
                    "action_probs": {act: 1.0 / len(action_space) for act in action_space},
                    "memory_summary": "Initial state before simulation starts.",
                }

            meta = {
                "sim_id": sim_id,
                "model_id": model_id,
                "total_steps": total_steps,
                "staleness_window_s": staleness_s,
                "action_anchors": action_anchors,
                "action_space": action_space,
                "adjacency": adjacency,
                "profiles": profiles,
                "profile_hashes": profile_hashes,
                "shards": part.shards,
                "partition_summary": part.summary(),
                "interventions": interventions,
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
                shards=part.shards,
                agent_to_shard=part.agent_to_shard,
                partition_summary=part.summary(),
                interventions=interventions,
                ledger=ledger,
                shard_step={sid: 0 for sid in part.shards},
            )
            self._refresh_global_context_blob(sim, 0)
            self.sims[sim_id] = sim

            return {
                "sim_id": sim_id,
                "genesis_hash": genesis.block_hash,
                "staleness_window_s": staleness_s,
                "total_steps": total_steps,
                "partition": part.summary(),
            }

    def fork_simulation(
        self,
        parent_sim_id: str,
        new_sim_id: str,
        from_block_height: int,
        intervention_overlay: Optional[Dict[str, Any]] = None,
        extra_steps: int = 3,
    ) -> Dict[str, Any]:
        with self._lock:
            if parent_sim_id not in self.sims:
                raise ValueError(f"Parent simulation '{parent_sim_id}' not found")
            if new_sim_id in self.sims:
                raise ValueError(f"Target simulation '{new_sim_id}' already exists")
            parent = self.sims[parent_sim_id]
            new_ledger, genesis = parent.ledger.fork_simulation(
                root_dir=self.data_dir,
                new_sim_id=new_sim_id,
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
            new_ledger.save_sim_meta(meta)

            sim = SimulationRuntime(
                sim_id=new_sim_id,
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
                interventions=list(meta.get("interventions", [])),
                ledger=new_ledger,
                shard_step=shard_step,
                committed_keys=committed,
            )
            self._refresh_global_context_blob(sim, sim.min_step_watermark())
            self.sims[new_sim_id] = sim
            return {
                "sim_id": new_sim_id,
                "parent_sim_id": parent_sim_id,
                "from_block_height": from_block_height,
                "fork_genesis_hash": genesis.block_hash,
                "starting_watermark_step": sim.min_step_watermark(),
                "total_steps": new_total_steps,
            }

    # ------------------------------------------------------------------
    # Worker Onboarding & Canary Calibration
    # ------------------------------------------------------------------
    def register_worker(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            manifest = WorkerManifest.from_dict(payload)
            worker_id = f"wk_{manifest.hardware.provider_type}_{secrets.token_hex(4)}"
            token = f"tok_{secrets.token_hex(12)}"
            ws = WorkerState(worker_id=worker_id, worker_token=token, manifest=manifest)
            self.workers[worker_id] = ws
            self.token_to_worker[token] = worker_id
            return {
                "worker_id": worker_id,
                "worker_token": token,
                "status": ws.status,
                "canary_suite": {
                    "suite_id": "canary_v0.2_6cases",
                    "action_anchors": DEFAULT_ACTION_ANCHORS,
                    "action_space": [DEFAULT_ACTION_ANCHORS[k] for k in sorted(DEFAULT_ACTION_ANCHORS.keys())],
                    "prompt_template_hash": get_prompt_template_hash(),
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
            action_space = [DEFAULT_ACTION_ANCHORS[k] for k in sorted(DEFAULT_ACTION_ANCHORS.keys())]

            if not results:
                ws.status = "REJECTED"
                ws.diagnostic = "Empty calibration results"
                return {"worker_id": worker_id, "status": ws.status, "diagnostic": ws.diagnostic}

            # Optional anchor token whitespace verification
            anchor_diag = payload.get("anchor_tokens_report")
            if isinstance(anchor_diag, dict):
                for letter, tok in anchor_diag.items():
                    if isinstance(tok, str) and tok.strip() != letter:
                        ws.status = "REJECTED"
                        ws.diagnostic = (
                            f"Tokenizer anchor mismatch for '{letter}': got '{tok}'. "
                            "Check chat template / leading whitespace."
                        )
                        return {"worker_id": worker_id, "status": ws.status, "diagnostic": ws.diagnostic}

            # If this is a trusted lab reference card, adopt its distribution as reference baseline
            if ws.manifest.policy.is_trusted_reference:
                for item in results:
                    ok, _ = validate_action_probs(item.get("action_probs", {}), action_space)
                    if ok:
                        self.canary_reference[item["case_id"]] = item["action_probs"]

            jsds: List[float] = []
            top1_matches = 0
            for item in results:
                cid = item.get("case_id")
                probs = item.get("action_probs", {})
                ok, reason = validate_action_probs(probs, action_space)
                if not ok:
                    ws.status = "REJECTED"
                    ws.diagnostic = f"Invalid distribution on canary '{cid}': {reason}"
                    return {"worker_id": worker_id, "status": ws.status, "diagnostic": ws.diagnostic}
                ref = self.canary_reference.get(cid)
                if ref:
                    jsds.append(jensen_shannon_divergence(probs, ref))
                    p_top = max(probs.items(), key=lambda kv: kv[1])[0]
                    r_top = max(ref.items(), key=lambda kv: kv[1])[0]
                    if p_top == r_top:
                        top1_matches += 1

            mean_jsd = sum(jsds) / max(len(jsds), 1)
            max_jsd = max(jsds) if jsds else 0.0
            top1_agree = top1_matches / max(len(jsds), 1)
            agents_per_sec = (len(results) * 1000.0) / elapsed_ms

            ws.mean_jsd_vs_ref = mean_jsd
            ws.measured_agents_per_sec = agents_per_sec
            ws.last_seen = time.time()

            if mean_jsd <= 0.02:
                ws.trust_grade = "A"
                ws.status = "ACTIVE"
                ws.diagnostic = "Passed strict calibration (Grade A)."
            elif mean_jsd <= 0.05:
                ws.trust_grade = "B"
                ws.status = "ACTIVE"
                ws.diagnostic = "Passed soft calibration (Grade B; minor quantization/API variance)."
            else:
                ws.trust_grade = "REJECT"
                ws.status = "REJECTED"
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

    def drain_worker(self, worker_id: str) -> Dict[str, Any]:
        with self._lock:
            ws = self.workers.get(worker_id)
            if not ws:
                raise KeyError("Unknown worker_id")
            ws.status = "DRAINING"
            ws.last_seen = time.time()
            return {"worker_id": worker_id, "status": ws.status}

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
        )

        gctx_hash = sim.global_context_hashes.get(target_step)
        if not gctx_hash:
            gctx_hash = self._refresh_global_context_blob(sim, target_step)

        shard_members = set(sim.shards[shard_id])
        agents_payload: List[Dict[str, Any]] = []
        for aid in sim.shards[shard_id]:
            # Dual-clock causal state lookup
            own_state = sim.mempool_agent_states.get(aid) or sim.ledger.get_agent_state_snapshot(
                aid, max_step=target_step - 1, max_block_height=head.block_height
            )
            if not own_state:
                own_state = {"last_action": "wait", "step": 0, "memory_summary": ""}

            neis = sim.adjacency.get(aid, [])
            adopt_cnt = 0
            counted = 0
            for nb in neis:
                if nb in shard_members:
                    nb_state = sim.mempool_agent_states.get(nb) or sim.ledger.get_agent_state_snapshot(
                        nb, max_step=target_step - 1, max_block_height=head.block_height
                    )
                else:
                    # Cross-shard neighbor read strictly from committed Block snapshot <= target_step - 1
                    nb_state = sim.ledger.get_agent_state_snapshot(
                        nb, max_step=target_step - 1, max_block_height=head.block_height
                    )
                if nb_state:
                    counted += 1
                    if nb_state.get("last_action") == sim.action_space[0]:
                        adopt_cnt += 1

            nei_ratio = round(adopt_cnt / max(counted, 1), 4)
            rng_seed = int(sha256_json([sim.sim_id, target_step, aid])[:12], 16)
            agents_payload.append(
                {
                    "agent_id": aid,
                    "profile_hash": sim.profile_hashes[aid],
                    "private_context": {
                        "step": target_step,
                        "last_action": own_state.get("last_action", "wait"),
                        "neighbor_adopt_ratio": nei_ratio,
                        "neighbor_count": counted,
                        "memory_summary": own_state.get("memory_summary", ""),
                    },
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
            prompt_template_hash=get_prompt_template_hash(),
            agents=agents_payload,
        )

    def pull_tasks(self, worker_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            ws = self.workers.get(worker_id)
            if not ws:
                raise KeyError("Unknown worker_id")
            ws.last_seen = time.time()
            if ws.status != "ACTIVE":
                return {"action": "STOP", "reason": f"worker_status={ws.status}", "leases": []}

            self._reclaim_expired_leases()
            desired = max(1, min(int(payload.get("desired_shards", 1)), 4))
            preferred = set(payload.get("preferred_shard_ids", []))

            running_sims = [
                s
                for s in self.sims.values()
                if s.status == "RUNNING" and s.model_id == ws.manifest.model.model_id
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

            for sim in running_sims:
                if len(leases_out) >= desired:
                    break
                t_min = sim.min_step_watermark()
                max_allowed_step = min(sim.total_steps, t_min + sim.staleness_window_s + 1)
                avg_lat_sec = (
                    (sum(sim.shard_latencies_ms[-30:]) / len(sim.shard_latencies_ms[-30:])) / 1000.0
                    if sim.shard_latencies_ms
                    else 2.0
                )

                # Prioritize: (1) affinity shards, (2) lowest target_step to push watermark forward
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
                        # Speculative backup rescue for a straggler blocking t_min watermark
                        candidates.append((target_step, 2, sid, target_step, True))

                candidates.sort(key=lambda x: (x[0], x[1], x[2]))
                for _, _, sid, tstep, is_spec in candidates:
                    if len(leases_out) >= desired:
                        break
                    lease = self._build_shard_lease(sim, sid, tstep, worker_id, is_speculative=is_spec)
                    leases_out.append(lease.to_dict())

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
            sim.mempool_agent_states[dec.agent_id] = {
                "agent_id": dec.agent_id,
                "step": tx.target_step,
                "last_action": top_act,
                "action_probs": dec.action_probs,
                "memory_summary": f"At step {tx.target_step}, chose '{top_act}' (p={dec.action_probs.get(top_act, 0):.2f}).",
            }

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

            # Lightweight async spot-check simulation against reference model for non-reference cards
            if not ws.manifest.policy.is_trusted_reference and random.random() < self.spot_check_rate:
                sample_dec = tx.decisions[0]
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

            self._apply_tx_to_mempool(sim, tx, write_wal=True)
            ws.completed_shards += 1
            ws.completed_agents += len(tx.decisions)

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
        if sim.is_finished():
            sim.status = "COMPLETED"
        return blk.to_dict()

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

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            sims_out = {}
            for sid, sim in self.sims.items():
                head = sim.ledger.get_head_block()
                sims_out[sid] = {
                    "status": sim.status,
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
                }
            workers_out = {}
            for wid, ws in self.workers.items():
                workers_out[wid] = {
                    "node_name": ws.manifest.node_name,
                    "provider": ws.manifest.hardware.provider_type,
                    "device": ws.manifest.hardware.device_model,
                    "status": ws.status,
                    "trust_grade": ws.trust_grade,
                    "mean_jsd": round(ws.mean_jsd_vs_ref, 5),
                    "agents_per_sec": round(ws.measured_agents_per_sec, 2),
                    "completed_agents": ws.completed_agents,
                    "completed_shards": ws.completed_shards,
                    "diagnostic": ws.diagnostic,
                }
            return {
                "simulations": sims_out,
                "workers": workers_out,
                "active_leases": len(self.active_leases),
                "spot_check_audits": len(self.audit_log),
                "recovery_report": self.recovery_report,
            }
