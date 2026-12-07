"""Protocol v0.2 schemas and prompt canonicalization."""

from ssinfra.protocol.schemas import (
    DecisionRecord,
    DecisionTx,
    HardwareProfile,
    ModelBinding,
    NodePolicy,
    RuntimeProfile,
    ShardLease,
    SimulationBlock,
    WorkerCapabilities,
    WorkerManifest,
    jensen_shannon_divergence,
    normalize_probs,
    sample_action_deterministic,
    sha256_bytes,
    sha256_json,
    validate_action_probs,
)
from ssinfra.protocol.prompt_canonical import (
    DEFAULT_ACTION_ANCHORS,
    build_canonical_prompt,
    get_prompt_template_hash,
)

__all__ = [
    "DecisionRecord",
    "DecisionTx",
    "HardwareProfile",
    "ModelBinding",
    "NodePolicy",
    "RuntimeProfile",
    "ShardLease",
    "SimulationBlock",
    "WorkerCapabilities",
    "WorkerManifest",
    "DEFAULT_ACTION_ANCHORS",
    "build_canonical_prompt",
    "get_prompt_template_hash",
    "jensen_shannon_divergence",
    "normalize_probs",
    "sample_action_deterministic",
    "sha256_bytes",
    "sha256_json",
    "validate_action_probs",
]
