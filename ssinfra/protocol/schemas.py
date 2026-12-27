"""Protocol v0.2 data contracts, cryptographic hashing, and probability helpers.

Zero third-party dependencies so heterogeneous contributors (Huawei Ascend ARM64,
AMD ROCm, NVIDIA CUDA, laptops, API proxies) can run immediately via Python stdlib.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize an object to deterministic compact UTF-8 JSON bytes."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    return sha256_bytes(canonical_json_bytes(obj))


def normalize_probs(raw: Dict[str, float], action_space: Sequence[str], eps: float = 1e-9) -> Dict[str, float]:
    """Normalize non-negative action weights into a valid probability simplex."""
    cleaned: Dict[str, float] = {}
    total = 0.0
    for act in action_space:
        val = float(raw.get(act, 0.0))
        if math.isnan(val) or math.isinf(val) or val < 0.0:
            val = 0.0
        cleaned[act] = val
        total += val
    if total <= eps:
        uniform = 1.0 / max(len(action_space), 1)
        return {act: uniform for act in action_space}
    return {act: cleaned[act] / total for act in action_space}


def validate_action_probs(
    probs: Dict[str, float],
    action_space: Sequence[str],
    tol: float = 1e-2,
) -> Tuple[bool, str]:
    """Verify that action_probs forms a valid distribution over action_space."""
    if not isinstance(probs, dict):
        return False, "action_probs must be a dict"
    expected = set(action_space)
    if set(probs.keys()) != expected:
        return False, f"action keys mismatch: got {sorted(probs.keys())}, expected {sorted(expected)}"
    total = 0.0
    for act, val in probs.items():
        if not isinstance(val, (int, float)) or math.isnan(val) or math.isinf(val):
            return False, f"invalid probability for action '{act}': {val}"
        if val < -1e-6 or val > 1.0 + 1e-6:
            return False, f"probability out of [0,1] for action '{act}': {val}"
        total += float(val)
    if abs(total - 1.0) > tol:
        return False, f"probabilities sum to {total:.6f}, expected 1.0"
    return True, "ok"


def jensen_shannon_divergence(p: Dict[str, float], q: Dict[str, float], eps: float = 1e-12) -> float:
    """Compute base-2 Jensen-Shannon Divergence in [0.0, 1.0]."""
    keys = sorted(set(p.keys()) | set(q.keys()))
    if not keys:
        return 0.0
    p_norm = normalize_probs(p, keys)
    q_norm = normalize_probs(q, keys)
    m = {k: 0.5 * (p_norm[k] + q_norm[k]) for k in keys}

    def _kl(a: Dict[str, float], b: Dict[str, float]) -> float:
        s = 0.0
        for k in keys:
            ak = max(a[k], eps)
            bk = max(b[k], eps)
            if a[k] > 0.0:
                s += a[k] * math.log2(ak / bk)
        return s

    jsd = 0.5 * _kl(p_norm, m) + 0.5 * _kl(q_norm, m)
    return max(0.0, min(1.0, jsd))


def sample_action_deterministic(
    action_probs: Dict[str, float],
    action_space: Sequence[str],
    rng_seed: int,
) -> str:
    """Deterministically sample an action from action_probs using rng_seed."""
    probs = normalize_probs(action_probs, action_space)
    rng = random.Random(rng_seed)
    u = rng.random()
    cumulative = 0.0
    for act in action_space:
        cumulative += probs[act]
        if u <= cumulative:
            return act
    return action_space[-1]


@dataclass
class HardwareProfile:
    provider_type: str = "local_cuda"  # local_cuda | local_rocm | local_npu | local_cpu | remote_api | mock
    device_model: str = "unknown"
    device_count: int = 1
    vram_gb: float = 0.0
    precision: str = "bf16"  # fp16 | bf16 | fp8 | int8 | w4a16 | api_opaque

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HardwareProfile":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class RuntimeProfile:
    engine: str = "vllm"  # vllm | vllm-ascend | mindie | vllm-rocm | llama.cpp | ollama | openai-api | mock
    engine_version: str = "0.0"
    openai_compat: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RuntimeProfile":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class ModelBinding:
    model_id: str = "jeff-7b-v1"
    base_model: str = "Qwen/Qwen2.5-7B-Instruct"
    adapter_sha256: Optional[str] = None
    tokenizer_sha256: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelBinding":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class WorkerCapabilities:
    prob_mode: str = "topk_logprobs"  # guided_logprobs | topk_logprobs | mc_sampling
    max_top_logprobs: int = 20
    supports_guided_choice: bool = False
    max_concurrency: int = 4
    rpm_limit: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkerCapabilities":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class NodePolicy:
    """Research-friendly volunteer compute constraints (non-commercial)."""

    yield_on_local_busy: bool = False
    active_hours: Optional[str] = None  # e.g. "22:00-08:00"
    max_requests: Optional[int] = None  # e.g. API key contribution cap
    is_trusted_reference: bool = False  # Lab baseline card used for canary & 2% spot-check

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NodePolicy":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class WorkerManifest:
    node_name: str
    hardware: HardwareProfile = field(default_factory=HardwareProfile)
    runtime: RuntimeProfile = field(default_factory=RuntimeProfile)
    model: ModelBinding = field(default_factory=ModelBinding)
    capabilities: WorkerCapabilities = field(default_factory=WorkerCapabilities)
    policy: NodePolicy = field(default_factory=NodePolicy)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_name": self.node_name,
            "hardware": self.hardware.to_dict(),
            "runtime": self.runtime.to_dict(),
            "model": self.model.to_dict(),
            "capabilities": self.capabilities.to_dict(),
            "policy": self.policy.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkerManifest":
        return cls(
            node_name=data.get("node_name", "unnamed-worker"),
            hardware=HardwareProfile.from_dict(data.get("hardware", {})),
            runtime=RuntimeProfile.from_dict(data.get("runtime", {})),
            model=ModelBinding.from_dict(data.get("model", {})),
            capabilities=WorkerCapabilities.from_dict(data.get("capabilities", {})),
            policy=NodePolicy.from_dict(data.get("policy", {})),
        )


@dataclass
class ShardLease:
    sim_id: str
    shard_id: str
    target_step: int
    lease_id: str
    fencing_token: int
    ttl_sec: int
    base_block_height: int
    base_block_hash: str
    global_context_hash: str
    action_anchors: Dict[str, str]
    action_space: List[str]
    prompt_template_hash: str
    agents: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ShardLease":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class DecisionRecord:
    agent_id: str
    action_probs: Dict[str, float]
    sampled_action: str
    rng_seed: int
    utterance: Optional[str] = None
    fallback_flag: bool = False
    cognitive_state: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DecisionRecord":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class DecisionTx:
    """Asynchronous decision transaction submitted by a worker into the Mempool."""

    sim_id: str
    worker_id: str
    lease_id: str
    fencing_token: int
    base_block_height: int
    base_block_hash: str
    shard_id: str
    target_step: int
    prob_mode_used: str
    decisions: List[DecisionRecord]
    telemetry: Dict[str, Any] = field(default_factory=dict)
    tx_id: str = ""

    def compute_tx_id(self) -> str:
        payload = {
            "sim_id": self.sim_id,
            "worker_id": self.worker_id,
            "lease_id": self.lease_id,
            "fencing_token": self.fencing_token,
            "base_block_hash": self.base_block_hash,
            "shard_id": self.shard_id,
            "target_step": self.target_step,
            "decisions": [d.to_dict() for d in self.decisions],
        }
        return sha256_json(payload)

    def to_dict(self) -> Dict[str, Any]:
        tx_id = self.tx_id or self.compute_tx_id()
        return {
            "tx_id": tx_id,
            "sim_id": self.sim_id,
            "worker_id": self.worker_id,
            "lease_id": self.lease_id,
            "fencing_token": self.fencing_token,
            "base_block_height": self.base_block_height,
            "base_block_hash": self.base_block_hash,
            "shard_id": self.shard_id,
            "target_step": self.target_step,
            "prob_mode_used": self.prob_mode_used,
            "decisions": [d.to_dict() for d in self.decisions],
            "telemetry": self.telemetry,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DecisionTx":
        tx = cls(
            sim_id=data["sim_id"],
            worker_id=data["worker_id"],
            lease_id=data["lease_id"],
            fencing_token=int(data["fencing_token"]),
            base_block_height=int(data["base_block_height"]),
            base_block_hash=data["base_block_hash"],
            shard_id=data["shard_id"],
            target_step=int(data["target_step"]),
            prob_mode_used=data.get("prob_mode_used", "unknown"),
            decisions=[DecisionRecord.from_dict(d) for d in data.get("decisions", [])],
            telemetry=data.get("telemetry", {}),
            tx_id=data.get("tx_id", ""),
        )
        if not tx.tx_id:
            tx.tx_id = tx.compute_tx_id()
        return tx


@dataclass
class SimulationBlock:
    """Periodic sealed block linking the Merkle State Chain."""

    sim_id: str
    block_height: int
    prev_block_hash: str
    timestamp_ms: int
    staleness_window_s: int
    watermark_min_step: int
    tx_ids: List[str]
    tx_root: str
    state_root: str
    provenance_summary: Dict[str, int]
    fork_meta: Optional[Dict[str, Any]] = None
    block_hash: str = ""

    def compute_block_hash(self) -> str:
        header = {
            "sim_id": self.sim_id,
            "block_height": self.block_height,
            "prev_block_hash": self.prev_block_hash,
            "timestamp_ms": self.timestamp_ms,
            "staleness_window_s": self.staleness_window_s,
            "watermark_min_step": self.watermark_min_step,
            "tx_root": self.tx_root,
            "state_root": self.state_root,
            "provenance_summary": self.provenance_summary,
            "fork_meta": self.fork_meta,
        }
        return sha256_json(header)

    def to_dict(self) -> Dict[str, Any]:
        bhash = self.block_hash or self.compute_block_hash()
        return {
            "sim_id": self.sim_id,
            "block_height": self.block_height,
            "block_hash": bhash,
            "prev_block_hash": self.prev_block_hash,
            "timestamp_ms": self.timestamp_ms,
            "staleness_window_s": self.staleness_window_s,
            "watermark_min_step": self.watermark_min_step,
            "tx_count": len(self.tx_ids),
            "tx_ids": self.tx_ids,
            "tx_root": self.tx_root,
            "state_root": self.state_root,
            "provenance_summary": self.provenance_summary,
            "fork_meta": self.fork_meta,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SimulationBlock":
        blk = cls(
            sim_id=data["sim_id"],
            block_height=int(data["block_height"]),
            prev_block_hash=data["prev_block_hash"],
            timestamp_ms=int(data["timestamp_ms"]),
            staleness_window_s=int(data["staleness_window_s"]),
            watermark_min_step=int(data["watermark_min_step"]),
            tx_ids=list(data.get("tx_ids", [])),
            tx_root=data["tx_root"],
            state_root=data["state_root"],
            provenance_summary=dict(data.get("provenance_summary", {})),
            fork_meta=data.get("fork_meta"),
            block_hash=data.get("block_hash", ""),
        )
        if not blk.block_hash:
            blk.block_hash = blk.compute_block_hash()
        return blk
