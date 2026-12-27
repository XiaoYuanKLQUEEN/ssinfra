"""SocietyIR v1.0 Experiment Subsystem.

Provides:
- Addressed Counter-Based PRNG (`random_streams`)
- Oracle Tape R1/R2/R3 & Pluggable Policy Backends (`oracle_tape`)
- O(E) Sparse Multiplex Generative Graphs & 5-Layer Exposure Funnel (`graphs`)
- Theory-Grounded Population Generator & Exact Hamilton Apportionment (`population`)
"""

from societyir.experiment.graphs import (
    DeliveredExposure,
    ExposureFunnel,
    FunnelMessage,
    FunnelTickResult,
    GraphLayer,
    GraphStorageMode,
    generate_multiplex_layer,
)
from societyir.experiment.oracle_tape import (
    LLMOracleAdapter,
    OracleDecisionRecord,
    OracleReplayMismatchError,
    OracleTape,
    PolicyProtocol,
    ProspectTheoryPolicy,
    ReplayTapePolicy,
    RulePolicy,
    canonical_json_bytes,
    canonical_sha256,
    compute_observation_digest,
    make_decision_id,
)
from societyir.experiment.population import (
    DEFAULT_AGIL_PACK_DIR,
    generate_population,
    hamilton_quotas,
)
from societyir.experiment.random_streams import (
    AddressedRNG,
    CounterStream,
    keyed_bp,
    keyed_u64,
    u64_to_unit_float,
    u64_to_unit_pos,
)

__all__ = [
    # random_streams
    "AddressedRNG",
    "CounterStream",
    "keyed_bp",
    "keyed_u64",
    "u64_to_unit_float",
    "u64_to_unit_pos",
    # oracle_tape
    "LLMOracleAdapter",
    "OracleDecisionRecord",
    "OracleReplayMismatchError",
    "OracleTape",
    "PolicyProtocol",
    "ProspectTheoryPolicy",
    "ReplayTapePolicy",
    "RulePolicy",
    "canonical_json_bytes",
    "canonical_sha256",
    "compute_observation_digest",
    "make_decision_id",
    # graphs
    "DeliveredExposure",
    "ExposureFunnel",
    "FunnelMessage",
    "FunnelTickResult",
    "GraphLayer",
    "GraphStorageMode",
    "generate_multiplex_layer",
    # population
    "DEFAULT_AGIL_PACK_DIR",
    "generate_population",
    "hamilton_quotas",
]
