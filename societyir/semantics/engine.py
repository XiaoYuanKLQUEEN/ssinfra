"""7-Phase Deterministic Reference Runtime Engine for SocietyIR v1.0-beta.

Executes compiled SocietyIR worlds with exact formal operational semantics:
    Phase 0 (Activate) -> Phase 1 (Observe) -> Phase 2 (Decide) ->
    Phase 3 (Admit)    -> Phase 4 (Resolve) -> Phase 5 (Settle) ->
    Phase 6 (Publish)

Guarantees:
  - Theorem 1 (Schedule Independence): Strict separation of logical snapshot X_{t-1}
    from physical traversal order; canonical Intent ordering & AddressedRNG yield
    bit-exact Merkle roots across sequential vs reversed/shuffled shard schedules.
  - Theorem 2 (Compositional Conservation): Exact integer fixed-point double-entry
    settlement with atomic rollback and fail-fast Assert invariant verification.
  - Theorem 3 / CRN Counterfactuals: Zero-interference fork_and_intervene() preserving
    AddressedRNG coupling_group for paired causal estimation Delta(t) = Y_treat(t) - Y_ctrl(t).
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, is_dataclass
import heapq
import math
import random
import time
from typing import Any, Callable, Mapping, Sequence

from societyir.behavior import (
    BehaviorMemoryStore,
    BehaviorStateDelta,
    DeclarativeBehaviorPolicy,
    DecisionProposal,
    FeedbackBundle,
    freeze_value,
    unfreeze_value,
)
from societyir.experiment.graphs import (
    ExposureFunnel,
    FunnelMessage,
    GraphLayer,
    GraphStorageMode,
    generate_multiplex_layer,
)
from societyir.experiment.oracle_tape import (
    OracleDecisionRecord,
    OracleTape,
    PolicyProtocol,
    ReplayTapePolicy,
    RulePolicy,
    compute_observation_digest,
    make_decision_id,
)
from societyir.experiment.population import generate_population
from societyir.experiment.random_streams import AddressedRNG
from societyir.kernels.protocol import (
    BoundKernel,
    BoundedFixpointCombinator,
    FrozenView,
    GroupByCombinator,
    KernelRegistry,
    ParallelCombinator,
    ResolutionKernel,
    ResourceEnvelope,
    SequentialCombinator,
    apply_plan_to_view,
)
from societyir.schema.expr_dsl import SafeExprError, SafeExprEvaluator
from societyir.schema.types import (
    ExecutionPolicy,
    Fact,
    Intent,
    JournalEntry,
    KERNEL_FAMILIES,
    LedgerKind,
    Mutation,
    Outcome,
    ResolutionPlan,
    ScheduledEvent,
)
from societyir.semantics.graph_delta import (
    EdgeOp,
    FrozenGraphView,
    GraphDelta,
    GraphOverlay,
)
from societyir.semantics.ledger import FixedPointLedger, SYSTEM_ACCOUNTS
from societyir.semantics.logical_time import (
    EventQueue,
    MicrostepOverflowError,
    PHASES,
    SuperdenseTime,
)
from societyir.semantics.snapshot import (
    MerkleTrajectoryLedger,
    SemanticSnapshot,
    sha256_canonical,
)


class InvariantViolationError(RuntimeError):
    """Raised during Phase 5 (Settle) when fail-fast Assert invariants fail."""

    def __init__(self, tick: int, violations: Sequence[str]) -> None:
        self.tick = tick
        self.violations = tuple(violations)
        super().__init__(
            f"Invariant violation(s) at tick {tick}: " + "; ".join(self.violations)
        )


class AuthorizationViolationError(InvariantViolationError):
    """Raised unconditionally by the Phase 4 Reference Monitor on any capability/authorization violation."""

    def __init__(self, tick: int, violations: Sequence[str]) -> None:
        self.tick = tick
        self.violations = tuple(violations)
        RuntimeError.__init__(
            self,
            f"Authorization violation(s) at tick {tick}: " + "; ".join(self.violations),
        )


@dataclass
class SimulationResult:
    """Complete deterministic audit output of a ReferenceEngine simulation run."""

    world_id: str
    ticks_run: int
    final_snapshot: SemanticSnapshot
    trajectory_digests: list[str]
    merkle_root: str
    metrics_history: list[dict[str, Any]]
    facts_count: int
    invariant_violations: list[str]
    oracle_tape: OracleTape
    elapsed_sec: float
    checkpoints: dict[int, SemanticSnapshot] = field(default_factory=dict)
    facts: list[Fact] = field(default_factory=list)


@dataclass
class CounterfactualResult:
    """Paired CRN counterfactual experiment output from fork_and_intervene()."""

    fork_tick: int
    end_tick: int
    coupling_group: str
    intervention_patch: dict[str, Any]
    baseline: SimulationResult
    treatment: SimulationResult
    paired_deltas: list[dict[str, Any]]
    final_delta: dict[str, int | float]
    post_fork_deltas: list[dict[str, Any]] = field(default_factory=list)
    pre_fork_delta_max: float = 0.0


@dataclass(frozen=True)
class BoundIntent:
    """Intent explicitly bound to a target institution and its observed rule version."""

    intent: Intent
    institution_id: str
    institution_version: int


@dataclass
class ScheduleIndependenceReport:
    """Verification report for Theorem 1 (Schedule Independence / Agent Visit-Order Invariance)."""

    equivalent: bool
    merkle_root_sequential: str
    merkle_root_reordered: str
    tick_digests_match: bool
    first_divergence_tick: int | None
    sequential_result: SimulationResult
    reordered_result: SimulationResult


@dataclass
class _InstitutionRuntime:
    """Runtime representation of a versioned institution."""

    institution_id: str
    version: int
    kernel_spec: Any
    input_intents: tuple[str, ...]
    params: dict[str, Any]
    resource_scope: tuple[str, ...]
    admit_gates: tuple[str, ...]
    priority: int
    enacts_rule: bool = False
    raw_spec: dict[str, Any] = field(default_factory=dict)
    has_explicit_resource_scope: bool = False
    granted_resources: tuple[str, ...] | None = None
    order: int = 100
    depends_on: tuple[str, ...] = ()


_PERSISTENT_EXTRA_KINDS: frozenset[str] = frozenset(
    {"arrears_iou", "contract", "content"}
)


_NON_LEDGER_GRAPH_KERNELS: frozenset[str] = frozenset(
    {
        "std.network.rewire@1",
        "std.flow.contagion@1",
        "std.rank.feed_exposure@1",
        "std.vote.collective@1",
    }
)


def _uses_non_ledger_k11(raw_spec: Mapping[str, Any]) -> bool:
    """Return True if an institution or combinator contains K11 and uses only non-ledger graph/social kernels."""
    found_k11 = False
    ok = True

    def _walk(node: Any) -> None:
        nonlocal found_k11, ok
        if not ok:
            return
        if isinstance(node, str):
            norm = KERNEL_FAMILIES.get(node, node)
            if norm == "std.network.rewire@1":
                found_k11 = True
            elif norm not in _NON_LEDGER_GRAPH_KERNELS:
                ok = False
            return
        if not isinstance(node, Mapping):
            return
        k = node.get("kernel") or node.get("kernel_id")
        if isinstance(k, str):
            norm = KERNEL_FAMILIES.get(k, k)
            if norm == "std.network.rewire@1":
                found_k11 = True
            elif norm == "std.flow.contagion@1":
                mode = str((node.get("params") or {}).get("mode", "complex_contagion")).lower()
                if mode in ("cpr_harvest_sanction", "cpr", "capacitated_flow", "flow"):
                    ok = False
            elif norm not in _NON_LEDGER_GRAPH_KERNELS:
                ok = False
        comb = node.get("combinator")
        if isinstance(comb, Mapping):
            _walk(comb)
        for list_key in ("steps", "stages", "branches"):
            children = node.get(list_key)
            if isinstance(children, Sequence) and not isinstance(children, (str, bytes)):
                for child in children:
                    _walk(child)
        for single_key in ("inner", "body", "left", "right"):
            if single_key in node:
                _walk(node[single_key])

    _walk(raw_spec)
    return found_k11 and ok


def _has_active_graph_overlay(overlay: GraphOverlay) -> bool:
    """Return True iff `overlay` has committed dynamic mutations beyond its immutable base CSR."""
    return bool(
        overlay.added_edges
        or overlay.removed_edges
        or overlay._edge_weights
        or overlay.version > 0
    )


class _OverlayLayerAdapter:
    """Read-only GraphLayer adapter exposing committed GraphOverlay adjacency to ExposureFunnel."""

    def __init__(
        self,
        base_layer: GraphLayer,
        frozen_view: FrozenGraphView,
        agent_ids: Sequence[str],
    ) -> None:
        self._base = base_layer
        self._view = frozen_view
        self._agent_ids = tuple(agent_ids)
        self._id_to_idx = {aid: idx for idx, aid in enumerate(self._agent_ids)}
        self.layer_id = base_layer.layer_id
        self.storage_mode = base_layer.storage_mode
        self.num_nodes = len(self._agent_ids)
        self.directed = frozen_view.directed
        self.delay_ticks = base_layer.delay_ticks
        self.p_del_bp = base_layer.p_del_bp
        self.fidelity_bp = base_layer.fidelity_bp
        self.frame_bias_bp = base_layer.frame_bias_bp
        self.default_weight_bp = frozen_view.default_weight_bp
        self.broadcast_all_receivers = base_layer.broadcast_all_receivers
        self.broadcast_receivers = base_layer.broadcast_receivers

    def out_neighbors(self, u_idx: int) -> list[tuple[int, int]]:
        if u_idx < 0 or u_idx >= len(self._agent_ids):
            return []
        u_id = self._agent_ids[u_idx]
        if not self._view.has_node(u_id):
            return []
        out: list[tuple[int, int]] = []
        for v_id, w_bp in self._view.neighbors_with_weights(u_id):
            v_idx = self._id_to_idx.get(v_id)
            if v_idx is not None:
                out.append((v_idx, int(w_bp)))
        return out


def _safe_deepcopy_policies(
    policies: Mapping[str, PolicyProtocol] | PolicyProtocol | None,
) -> Mapping[str, PolicyProtocol] | PolicyProtocol | None:
    """Deep-copy policy instances so forked branches / invariance runs share zero state.

    Falls back gracefully to the original object only if a policy holds an
    uncopyable handle (e.g., an external closure or live socket/LLM client).
    """
    if policies is None:
        return None
    if isinstance(policies, Mapping):
        cloned: dict[str, Any] = {}
        for k, v in policies.items():
            try:
                cloned[k] = copy.deepcopy(v)
            except Exception:
                cloned[k] = v
        return cloned
    try:
        return copy.deepcopy(policies)
    except Exception:
        return policies


@dataclass
class _PendingEnactment:
    effective_time: SuperdenseTime
    institution_id: str
    patch: dict[str, Any]
    new_version: int | None = None
    source_id: str = ""


def _extract_world_spec(compiled_world: Any) -> dict[str, Any]:
    if isinstance(compiled_world, Mapping):
        return copy.deepcopy(dict(compiled_world))
    for attr in ("canonical_spec", "spec", "world_spec", "raw_spec"):
        val = getattr(compiled_world, attr, None)
        if isinstance(val, Mapping):
            return copy.deepcopy(dict(val))
    if is_dataclass(compiled_world) and not isinstance(compiled_world, type):
        return copy.deepcopy(asdict(compiled_world))
    raise TypeError(
        f"compiled_world must be a CompiledWorld or Mapping, got {type(compiled_world).__name__}"
    )


def _get_default_kernel_registry() -> KernelRegistry:
    try:
        from societyir.kernels import DEFAULT_KERNEL_REGISTRY

        return DEFAULT_KERNEL_REGISTRY
    except Exception:
        return KernelRegistry()


def _resolve_dotted(mapping: Mapping[str, Any], path: str, default: Any = None) -> Any:
    cur: Any = mapping
    for part in path.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return default
    return cur


def _set_nested(mapping: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    cur = mapping
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = copy.deepcopy(value)


def _deep_merge_dict(target: dict[str, Any], patch: Mapping[str, Any]) -> None:
    for k, v in patch.items():
        if isinstance(v, Mapping) and isinstance(target.get(k), dict):
            _deep_merge_dict(target[k], v)
        else:
            target[k] = copy.deepcopy(v)


def _normalize_graph_layer_cfg(lid: str, lcfg: Mapping[str, Any]) -> dict[str, Any]:
    full_cfg: dict[str, Any] = {}
    if isinstance(lcfg.get("params"), Mapping):
        full_cfg.update(copy.deepcopy(dict(lcfg["params"])))
    for k, v in lcfg.items():
        if k != "params":
            full_cfg[k] = copy.deepcopy(v)
    full_cfg.setdefault("layer_id", str(lid))
    if "generator" not in full_cfg and "topology" in full_cfg:
        full_cfg["generator"] = full_cfg["topology"]
    if "p_del_bp" not in full_cfg and "p_deliver_bp" in full_cfg:
        full_cfg["p_del_bp"] = full_cfg["p_deliver_bp"]
    if "sender_roles" not in full_cfg and "source_roles" in full_cfg:
        full_cfg["sender_roles"] = full_cfg["source_roles"]
    if "receiver_roles" not in full_cfg and "target_roles" in full_cfg:
        full_cfg["receiver_roles"] = full_cfg["target_roles"]
    return full_cfg


def _flatten_events_spec(raw_events: Any) -> list[Any]:
    if isinstance(raw_events, Mapping):
        out: list[Any] = []
        for bucket in ("emit", "sample", "trigger_emit"):
            items = raw_events.get(bucket)
            if isinstance(items, Sequence):
                for item in items:
                    if isinstance(item, Mapping) and "kind" not in item:
                        copied = dict(item)
                        copied["kind"] = bucket
                        out.append(copied)
                    else:
                        out.append(item)
        return out
    if isinstance(raw_events, Sequence) and not isinstance(raw_events, (str, bytes)):
        return list(raw_events)
    return []


def _compute_paired_delta(
    treat_metrics: Mapping[str, Any],
    ctrl_metrics: Mapping[str, Any],
) -> dict[str, int | float]:
    delta: dict[str, int | float] = {}
    keys = sorted(set(treat_metrics.keys()) | set(ctrl_metrics.keys()))
    for k in keys:
        tv = treat_metrics.get(k)
        cv = ctrl_metrics.get(k)
        if (
            isinstance(tv, (int, float))
            and not isinstance(tv, bool)
            and isinstance(cv, (int, float))
            and not isinstance(cv, bool)
        ):
            diff = tv - cv
            delta[k] = diff if isinstance(diff, int) else round(float(diff), 8)
    return delta


class ReferenceEngine:
    """Single-machine canonical reference interpreter for SocietyIR v1.0-beta."""

    def __init__(
        self,
        compiled_world: Any,
        execution_policy: ExecutionPolicy | Mapping[str, Any] | None = None,
        policies: Mapping[str, PolicyProtocol] | PolicyProtocol | None = None,
        oracle_tape: OracleTape | None = None,
        agil_pack_dir: str | None = None,
        *,
        kernel_registry: KernelRegistry | None = None,
        fail_fast_invariants: bool = True,
        save_fork_states: bool = True,
        override_policies: Mapping[str, PolicyProtocol] | None = None,
        replay_strict_obs_check: bool = True,
        _skip_init: bool = False,
    ) -> None:
        self._compiled_world = compiled_world
        self._world_spec = _extract_world_spec(compiled_world)
        meta = self._world_spec.get("metadata") or {}
        self.world_id: str = str(
            getattr(compiled_world, "world_id", None)
            or (meta.get("world_id") if isinstance(meta, Mapping) else None)
            or self._world_spec.get("world_id")
            or self._world_spec.get("id")
            or "societyir_world"
        )

        if execution_policy is None:
            self.execution_policy = ExecutionPolicy()
        elif isinstance(execution_policy, ExecutionPolicy):
            self.execution_policy = execution_policy
        elif isinstance(execution_policy, Mapping):
            self.execution_policy = ExecutionPolicy(**dict(execution_policy))
        else:
            raise TypeError(
                f"execution_policy must be ExecutionPolicy or Mapping, got {type(execution_policy).__name__}"
            )

        self._policies_input = policies
        self._override_policies: dict[str, PolicyProtocol] = (
            dict(override_policies) if override_policies else {}
        )
        self._replay_strict_obs_check: bool = bool(replay_strict_obs_check)
        self._agil_pack_dir = agil_pack_dir
        self._kernel_registry: KernelRegistry = (
            kernel_registry if kernel_registry is not None else _get_default_kernel_registry()
        )
        self.fail_fast_invariants = bool(fail_fast_invariants)
        self.save_fork_states = bool(save_fork_states)
        self._expr_eval = SafeExprEvaluator()

        # Reproducibility: separate input replay tape (if R1) from output audit tape
        self._replay_source_tape: OracleTape | None = (
            oracle_tape
            if (
                oracle_tape is not None
                and self.execution_policy.replay_profile == "R1_EXACT_REPLAY"
            )
            else None
        )
        self.oracle_tape: OracleTape = (
            oracle_tape
            if (
                oracle_tape is not None
                and self.execution_policy.replay_profile != "R1_EXACT_REPLAY"
            )
            else OracleTape()
        )

        # Deterministic seed + CRN AddressedRNG
        pop_spec = self._world_spec.get("population", {}) or {}
        meta_seed = meta.get("root_seed", 42) if isinstance(meta, Mapping) else 42
        self.experiment_seed: int = int(
            self._world_spec.get(
                "seed",
                pop_spec.get("seed", meta_seed) if isinstance(pop_spec, Mapping) else meta_seed,
            )
        )
        self.rng = AddressedRNG(
            experiment_seed=self.experiment_seed,
            coupling_group=self.execution_policy.coupling_group,
        )

        # Core logical state containers (strictly free of physical metadata)
        self._next_tick: int = 0
        self._agent_ids: list[str] = []
        self._agent_attrs: dict[str, dict[str, Any]] = {}
        self._retired_agents: set[str] = set()
        self._public_state: dict[str, Any] = {}
        self._extra_records: dict[str, dict[str, Any]] = {}
        self._resource_to_asset: dict[str, str] = {}
        self._ledger = FixedPointLedger()
        self._layers: dict[str, GraphLayer] = {}
        self._layer_specs: dict[str, dict[str, Any]] = {}
        self._graph_overlays: dict[str, GraphOverlay] = {}
        self._behavior_memory: BehaviorMemoryStore = BehaviorMemoryStore()
        self._declarative_policy_cache: dict[tuple[str, str], DeclarativeBehaviorPolicy] = {}
        self._funnel = ExposureFunnel()
        self._institutions: dict[str, _InstitutionRuntime] = {}
        self._pending_enactments: list[_PendingEnactment] = []
        self._event_queue = EventQueue()
        self._merkle = MerkleTrajectoryLedger(genesis_label=f"societyir:{self.world_id}:v1")
        self._facts: list[Fact] = []
        self._metrics_history: list[dict[str, Any]] = []
        self._invariant_violations: list[str] = []
        self._checkpoints: dict[int, SemanticSnapshot] = {}
        self._pre_tick_states: dict[int, dict[str, Any]] = {}
        self._staged_messages: list[FunnelMessage] = []

        # Per-agent separated social fact tracking (R1 Section 10)
        self._last_intent: dict[str, dict[str, Any] | None] = {}
        self._last_outcome: dict[str, dict[str, Any] | None] = {}
        self._last_settlement: dict[str, dict[str, Any] | None] = {}

        if not _skip_init:
            self._initialize_world()

    # ------------------------------------------------------------------
    # World Initialization
    # ------------------------------------------------------------------

    def _initialize_world(self) -> None:
        spec = self._world_spec

        # 1. Clock & EventQueue limits
        clock = spec.get("clock", {}) or {}
        limits = spec.get("event_limits", {}) or {}
        max_microsteps = int(
            limits.get("max_microsteps", clock.get("max_microsteps", 100))
        )
        max_events = int(
            limits.get("max_events_per_tick", clock.get("max_events_per_tick", 1_000_000))
        )
        overflow = str(limits.get("overflow", clock.get("overflow", "abort_with_trace")))
        self._event_queue = EventQueue(
            max_microsteps=max_microsteps,
            max_events_per_tick=max_events,
            overflow=overflow,
        )

        # 2. Public state
        self._public_state = copy.deepcopy(dict(spec.get("public_state", {}) or {}))

        # 3. Population initialization
        pop_spec = spec.get("population", {}) or {}
        if isinstance(pop_spec, Mapping) and pop_spec:
            if "agents" in pop_spec and "generator" not in pop_spec and "mode" not in pop_spec:
                # Shorthand explicit agent list/dict in lightweight specs
                raw_agents = pop_spec["agents"]
                initial_balances: dict[str, dict[str, int]] = {}
                if isinstance(raw_agents, Mapping):
                    for aid in sorted(raw_agents):
                        a_data = copy.deepcopy(dict(raw_agents[aid]))
                        a_data.setdefault("agent_id", str(aid))
                        a_data.setdefault("role", "citizen")
                        bal = a_data.pop("balances", {}) or {}
                        self._agent_ids.append(str(aid))
                        self._agent_attrs[str(aid)] = a_data
                        initial_balances[str(aid)] = {
                            str(k): int(v) for k, v in bal.items()
                        }
                elif isinstance(raw_agents, Sequence):
                    for idx, raw in enumerate(raw_agents):
                        a_data = copy.deepcopy(dict(raw))
                        aid = str(a_data.get("agent_id") or a_data.get("id") or f"ag_{idx:04d}")
                        a_data.setdefault("agent_id", aid)
                        a_data.setdefault("role", "citizen")
                        bal = a_data.pop("balances", {}) or {}
                        self._agent_ids.append(aid)
                        self._agent_attrs[aid] = a_data
                        initial_balances[aid] = {
                            str(k): int(v) for k, v in bal.items()
                        }
                    self._agent_ids.sort()
            else:
                ordered_ids, attrs, initial_balances = generate_population(
                    dict(pop_spec),
                    self.rng,
                    agil_pack_dir=self._agil_pack_dir,
                )
                self._agent_ids = list(ordered_ids)
                self._agent_attrs = {aid: copy.deepcopy(attrs[aid]) for aid in ordered_ids}
        else:
            initial_balances = {}

        for aid in self._agent_ids:
            self._last_intent[aid] = None
            self._last_outcome[aid] = None
            self._last_settlement[aid] = None

        # 4. Typed Fixed-Point Ledger initialization (supports both dict and list resources)
        meta = spec.get("metadata") or {}
        meta_sys_accts = meta.get("system_accounts") if isinstance(meta, Mapping) else None
        if isinstance(meta_sys_accts, Sequence) and not isinstance(meta_sys_accts, (str, bytes)):
            for sa in meta_sys_accts:
                if isinstance(sa, str) and sa.startswith("@"):
                    self._ledger.register_system_account(sa)
        resources_spec = spec.get("resources", {}) or {}
        resource_items: list[tuple[str, Mapping[str, Any]]] = []
        if isinstance(resources_spec, Mapping):
            for rname, rcfg in sorted(resources_spec.items()):
                if isinstance(rcfg, Mapping):
                    resource_items.append((str(rname), rcfg))
        elif isinstance(resources_spec, Sequence) and not isinstance(
            resources_spec, (str, bytes)
        ):
            for idx, rcfg in enumerate(resources_spec):
                if isinstance(rcfg, Mapping):
                    rname = str(
                        rcfg.get("name")
                        or rcfg.get("resource_id")
                        or rcfg.get("asset")
                        or f"resource_{idx}"
                    )
                    resource_items.append((rname, rcfg))

        for _, rcfg in resource_items:
            rsys = rcfg.get("system_accounts")
            if isinstance(rsys, Mapping):
                for sa in rsys.keys():
                    if isinstance(sa, str) and sa.startswith("@"):
                        self._ledger.register_system_account(sa)

        for rname, rcfg in resource_items:
            kind_raw = rcfg.get("kind", rcfg.get("ledger_kind", "CONSERVED"))
            asset_name = str(rcfg.get("asset", rname))
            self._resource_to_asset[rname] = asset_name
            cap_raw = rcfg.get("capacity")
            cap_val: int | None = None
            if cap_raw is not None:
                if isinstance(cap_raw, str):
                    cap_val = int(
                        self._expr_eval.evaluate(
                            cap_raw,
                            {
                                "public": self._public_state,
                                "agent_count": len(self._agent_ids),
                                "tick": 0,
                            },
                        )
                    )
                else:
                    cap_val = int(cap_raw)
            self._ledger.register_asset(
                asset_name,
                kind_raw,
                capacity=cap_val,
            )
            self._ledger.ensure_system_accounts(asset_name)
            if "initial_minor_units" in rcfg or "initial_balance" in rcfg:
                init_val = rcfg.get(
                    "initial_minor_units", rcfg.get("initial_balance", 0)
                )
                allow_neg = rcfg.get("allow_negative", False)
                acc_name = str(rcfg.get("account", rname))
                self._ledger.register_account(
                    asset_name,
                    acc_name,
                    init_val,
                    allow_negative=bool(allow_neg),
                    capacity=cap_val,
                )
            for acct_map_key in ("accounts", "initial_balances", "system_accounts"):
                if isinstance(rcfg.get(acct_map_key), Mapping):
                    for acc_name, acc_val in sorted(rcfg[acct_map_key].items()):
                        if isinstance(acc_val, Mapping):
                            self._ledger.register_account(
                                asset_name,
                                str(acc_name),
                                acc_val.get(
                                    "initial_minor_units", acc_val.get("balance", 0)
                                ),
                                allow_negative=acc_val.get("allow_negative"),
                                capacity=acc_val.get("capacity"),
                            )
                        else:
                            self._ledger.register_account(
                                asset_name, str(acc_name), acc_val
                            )

        # Register agent initial ledger balances
        for aid in self._agent_ids:
            for asset_name, bal in sorted(initial_balances.get(aid, {}).items()):
                if asset_name not in self._ledger._asset_kinds:
                    self._ledger.register_asset(asset_name, LedgerKind.CONSERVED)
                    self._ledger.ensure_system_accounts(asset_name)
                self._ledger.register_account(aid_asset := str(asset_name), aid, bal)
                # Ensure system accounts exist for every agent asset
                self._ledger.ensure_system_accounts(aid_asset)

        self._ledger.freeze_baseline()

        # 5. Multiplex Graph Layers & ExposureFunnel
        comm_spec = spec.get("communication")
        funnel_cfg = spec.get("exposure_funnel") or (
            comm_spec.get("exposure_funnel") if isinstance(comm_spec, Mapping) else {}
        ) or {}
        if isinstance(funnel_cfg, Mapping) and funnel_cfg:
            self._funnel = ExposureFunnel(**{
                k: v
                for k, v in funnel_cfg.items()
                if k
                in {
                    "max_delay_ticks",
                    "w_tie",
                    "w_urg",
                    "w_rel",
                    "w_rec",
                    "default_attention_slots",
                    "default_confidence_bound_bp",
                    "default_trust_bp",
                    "wearout_threshold",
                }
            })

        agent_roles = {
            aid: str(self._agent_attrs[aid].get("role", "citizen"))
            for aid in self._agent_ids
        }
        graphs_spec = spec.get("graphs") or spec.get("layers")
        if not graphs_spec and comm_spec is not None:
            if isinstance(comm_spec, Mapping):
                graphs_spec = comm_spec.get("layers") or {}
            elif isinstance(comm_spec, Sequence) and not isinstance(comm_spec, (str, bytes)):
                graphs_spec = comm_spec
        graphs_spec = graphs_spec or {}
        if isinstance(graphs_spec, Mapping):
            for lid, lcfg in sorted(graphs_spec.items()):
                if isinstance(lcfg, Mapping):
                    full_cfg = _normalize_graph_layer_cfg(str(lid), lcfg)
                    self._layer_specs[str(lid)] = full_cfg
                    if self._agent_ids:
                        layer_obj = generate_multiplex_layer(
                            full_cfg, self._agent_ids, agent_roles, self.rng, tick=0
                        )
                        self._layers[str(lid)] = layer_obj
                        self._graph_overlays[str(lid)] = GraphOverlay(
                            layer_id=str(lid),
                            node_ids=self._agent_ids,
                            base_layer=layer_obj,
                        )
        elif isinstance(graphs_spec, Sequence):
            for idx, lcfg in enumerate(graphs_spec):
                if isinstance(lcfg, Mapping):
                    lid = str(lcfg.get("layer_id") or lcfg.get("id") or lcfg.get("name") or f"layer_{idx}")
                    full_cfg = _normalize_graph_layer_cfg(lid, lcfg)
                    self._layer_specs[lid] = full_cfg
                    if self._agent_ids:
                        layer_obj = generate_multiplex_layer(
                            full_cfg, self._agent_ids, agent_roles, self.rng, tick=0
                        )
                        self._layers[lid] = layer_obj
                        self._graph_overlays[lid] = GraphOverlay(
                            layer_id=lid,
                            node_ids=self._agent_ids,
                            base_layer=layer_obj,
                        )

        # 6. Versioned Institutions
        raw_insts = spec.get("institutions", {}) or {}
        if isinstance(raw_insts, Mapping):
            for iid, icfg in sorted(raw_insts.items()):
                if isinstance(icfg, Mapping):
                    self._institutions[str(iid)] = self._build_institution_runtime(
                        str(iid), icfg
                    )
        elif isinstance(raw_insts, Sequence):
            for idx, icfg in enumerate(raw_insts):
                if isinstance(icfg, Mapping):
                    iid = str(icfg.get("id") or icfg.get("institution_id") or f"inst_{idx}")
                    self._institutions[iid] = self._build_institution_runtime(iid, icfg)

        # 7. Initial Exogenous Scheduled Events
        raw_events = _flatten_events_spec(spec.get("events", []) or [])
        for idx, ev_cfg in enumerate(raw_events):
            if isinstance(ev_cfg, ScheduledEvent):
                self._event_queue.schedule_initial(ev_cfg)
            elif isinstance(ev_cfg, Mapping):
                if ev_cfg.get("kind") == "trigger_emit" or "guard" in ev_cfg:
                    continue  # Endogenous trigger rule handled in Phase 6
                target_raw = ev_cfg.get("target_time")
                if target_raw is None:
                    t_val = int(ev_cfg.get("tick", ev_cfg.get("at_tick", 0)))
                    p_val = int(ev_cfg.get("phase", ev_cfg.get("target_phase", 0)))
                    m_val = int(ev_cfg.get("microstep", 0))
                    target_tuple = (t_val, p_val, m_val)
                else:
                    target_tuple = SuperdenseTime.from_tuple(target_raw).as_tuple()
                ev = ScheduledEvent(
                    event_id=str(ev_cfg.get("event_id") or ev_cfg.get("id") or f"init_ev_{idx:04d}"),
                    target_time=target_tuple,
                    topic=str(ev_cfg.get("topic") or ev_cfg.get("kind") or "exogenous_emit"),
                    payload=copy.deepcopy(dict(ev_cfg.get("payload", ev_cfg))),
                    source_id=str(ev_cfg.get("source_id", "world_init")),
                )
                self._event_queue.schedule_initial(ev)

        if self.save_fork_states:
            self._pre_tick_states[0] = self._capture_fork_state()

    def _build_institution_runtime(
        self, iid: str, icfg: Mapping[str, Any]
    ) -> _InstitutionRuntime:
        inp = icfg.get(
            "input",
            icfg.get(
                "input_intents",
                icfg.get("intent_types", icfg.get("accepts_intents", "*")),
            ),
        )
        if isinstance(inp, str):
            input_intents = (inp,)
        elif isinstance(inp, Sequence):
            input_intents = tuple(str(x) for x in inp)
        else:
            input_intents = ("*",)

        gates_raw = icfg.get("admit_gates", icfg.get("gates", icfg.get("validate")))
        if isinstance(gates_raw, str):
            gates: tuple[str, ...] = (gates_raw,)
        elif isinstance(gates_raw, Sequence):
            gates = tuple(str(g) for g in gates_raw)
        else:
            expr_gates: list[str] = []
            for gkey in ("gate_expr", "admit_expr"):
                gval = icfg.get(gkey)
                if isinstance(gval, str) and gval.strip():
                    expr_gates.append(gval)
            gates = tuple(expr_gates)

        has_explicit_scope = (
            "resource_scope" in icfg and icfg.get("resource_scope") is not None
        )
        scope_raw = icfg.get("resource_scope", ())
        if isinstance(scope_raw, str):
            scope = (scope_raw,)
        elif isinstance(scope_raw, Sequence):
            scope = tuple(str(s) for s in scope_raw)
        else:
            scope = ()

        granted_raw = icfg.get("granted_resources")
        if granted_raw is None:
            granted_raw = icfg.get("capability_cap")
        granted_resources: tuple[str, ...] | None = None
        if isinstance(granted_raw, Sequence) and not isinstance(granted_raw, (str, bytes)):
            granted_resources = tuple(str(g) for g in granted_raw)

        deps_raw = icfg.get("depends_on") or icfg.get("after") or ()
        if isinstance(deps_raw, str):
            depends_on: tuple[str, ...] = (deps_raw,)
        elif isinstance(deps_raw, Sequence):
            depends_on = tuple(str(d) for d in deps_raw)
        else:
            depends_on = ()

        priority_val = int(icfg.get("priority", 100))
        order_val = int(icfg.get("order", icfg.get("stage", priority_val)))

        kernel_spec = icfg.get("combinator_spec") or (
            dict(icfg) if "combinator" in icfg else icfg.get("kernel", icfg.get("kernel_id"))
        )

        return _InstitutionRuntime(
            institution_id=iid,
            version=int(icfg.get("version", 1)),
            kernel_spec=copy.deepcopy(kernel_spec)
            if isinstance(kernel_spec, Mapping)
            else kernel_spec,
            input_intents=input_intents,
            params=copy.deepcopy(dict(icfg.get("params", {}) or {})),
            resource_scope=scope,
            admit_gates=gates,
            priority=priority_val,
            enacts_rule=bool(icfg.get("enacts_rule", False)),
            raw_spec=copy.deepcopy(dict(icfg)),
            has_explicit_resource_scope=has_explicit_scope,
            granted_resources=granted_resources,
            order=order_val,
            depends_on=depends_on,
        )

    def _ordered_institutions(self) -> list[_InstitutionRuntime]:
        """Return institutions in canonical execution order (P1-02).

        Consumes ``compiled_world.execution_order`` when present; otherwise
        computes a deterministic topological order honoring ``clearing_order``,
        ``depends_on`` / ``after``, and ``(order, priority, institution_id)``.
        """
        raw_exec = getattr(self._compiled_world, "execution_order", None)
        if (
            isinstance(raw_exec, Sequence)
            and not isinstance(raw_exec, (str, bytes))
            and len(raw_exec) > 0
        ):
            ordered: list[_InstitutionRuntime] = []
            seen: set[str] = set()
            for iid in raw_exec:
                key = str(iid)
                if key in self._institutions and key not in seen:
                    ordered.append(self._institutions[key])
                    seen.add(key)
            remaining = [
                inst
                for iid, inst in self._institutions.items()
                if iid not in seen
            ]
            remaining.sort(key=lambda ins: (ins.order, ins.priority, ins.institution_id))
            ordered.extend(remaining)
            return ordered

        # Build dependency DAG from depends_on / after + settlement.clearing_order
        inst_ids = set(self._institutions.keys())
        adj: dict[str, set[str]] = {iid: set() for iid in inst_ids}
        indeg: dict[str, int] = {iid: 0 for iid in inst_ids}

        def _add_edge(u: str, v: str) -> None:
            if u in inst_ids and v in inst_ids and u != v and v not in adj[u]:
                adj[u].add(v)
                indeg[v] += 1

        for iid, inst in self._institutions.items():
            for dep in inst.depends_on:
                _add_edge(dep, iid)

        settlement = self._world_spec.get("settlement")
        if isinstance(settlement, Mapping):
            clearing = settlement.get("clearing_order")
            if isinstance(clearing, Sequence) and not isinstance(clearing, (str, bytes)):
                seq = [str(x) for x in clearing if str(x) in inst_ids]
                for a, b in zip(seq, seq[1:]):
                    _add_edge(a, b)

        ready: list[tuple[int, int, str]] = [
            (self._institutions[iid].order, self._institutions[iid].priority, iid)
            for iid, deg in indeg.items()
            if deg == 0
        ]
        heapq.heapify(ready)
        result: list[_InstitutionRuntime] = []
        while ready:
            _, _, iid = heapq.heappop(ready)
            result.append(self._institutions[iid])
            for nxt in sorted(adj[iid]):
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    n_inst = self._institutions[nxt]
                    heapq.heappush(ready, (n_inst.order, n_inst.priority, nxt))

        if len(result) < len(self._institutions):
            # Fallback for cyclic raw specs that bypassed compiler
            placed = {ins.institution_id for ins in result}
            rest = [
                inst
                for iid, inst in self._institutions.items()
                if iid not in placed
            ]
            rest.sort(key=lambda ins: (ins.priority, ins.institution_id))
            result.extend(rest)
        return result

    # ------------------------------------------------------------------
    # Kernel & Algebraic Combinator Resolution
    # ------------------------------------------------------------------

    @staticmethod
    def _build_sequential_adapter(
        adapter_name: str | None,
    ) -> Callable[[FrozenView, ResolutionPlan, tuple[Intent, ...]], tuple[Intent, ...]] | None:
        if adapter_name is None:
            return None
        key = str(adapter_name).strip().lower()
        if not key or key in ("none", "passthrough", "identity"):
            return None
        if key in (
            "allocated_only",
            "filled_only",
            "matched_only",
            "positive_fill",
            "admitted_only",
        ):
            def _filter_filled(
                _mid_view: FrozenView,
                plan1: ResolutionPlan,
                intents: tuple[Intent, ...],
            ) -> tuple[Intent, ...]:
                passed_ids = {
                    out.intent_id for out in plan1.outcomes if int(out.filled_qty) > 0
                }
                return tuple(u for u in intents if u.intent_id in passed_ids)

            return _filter_filled
        if key in ("rejected_only", "unfilled_only"):
            def _filter_unfilled(
                _mid_view: FrozenView,
                plan1: ResolutionPlan,
                intents: tuple[Intent, ...],
            ) -> tuple[Intent, ...]:
                passed_ids = {
                    out.intent_id for out in plan1.outcomes if int(out.filled_qty) == 0
                }
                return tuple(u for u in intents if u.intent_id in passed_ids)

            return _filter_unfilled
        if key in ("violators_only",):
            def _filter_violators(
                _mid_view: FrozenView,
                plan1: ResolutionPlan,
                intents: tuple[Intent, ...],
            ) -> tuple[Intent, ...]:
                viol_ids = {
                    out.intent_id
                    for out in plan1.outcomes
                    if out.details.get("violator") or out.details.get("violation")
                }
                return tuple(u for u in intents if u.intent_id in viol_ids)

            return _filter_violators
        raise ValueError(f"Unknown sequential combinator adapter: {adapter_name!r}")

    def _wrap_bound_kernel(
        self,
        kernel: ResolutionKernel,
        spec: Mapping[str, Any],
    ) -> ResolutionKernel:
        step_params = spec.get("params")
        step_scope_raw = spec.get("resource_scope")
        step_scope: tuple[str, ...] | None = None
        if isinstance(step_scope_raw, Sequence) and not isinstance(
            step_scope_raw, (str, bytes)
        ):
            step_scope = tuple(str(s) for s in step_scope_raw)
        step_name = str(spec.get("id", ""))
        has_params = isinstance(step_params, Mapping) and len(step_params) > 0
        if has_params or step_scope is not None or step_name:
            return BoundKernel(
                kernel=kernel,
                bound_params=copy.deepcopy(dict(step_params)) if has_params else {},
                bound_resource_scope=step_scope,
                bound_name=step_name,
            )
        return kernel

    def _resolve_kernel_object(
        self, spec: Any, *, _is_root: bool = True
    ) -> ResolutionKernel:
        if isinstance(spec, ResolutionKernel):
            return spec
        if isinstance(spec, str):
            norm = KERNEL_FAMILIES.get(spec, KERNEL_FAMILIES.get(spec.upper(), spec))
            return self._kernel_registry.get(norm)
        if isinstance(spec, Mapping):
            # Support schema CombinatorSpec object: {"combinator": {"op": "...", ...}}
            if isinstance(spec.get("combinator"), Mapping):
                resolved = self._resolve_kernel_object(spec["combinator"], _is_root=False)
                if not _is_root:
                    return self._wrap_bound_kernel(resolved, spec)
                return resolved
            if "op" in spec or "combinator" in spec:
                comb = str(spec.get("op", spec.get("combinator"))).lower()
                if comb == "sequential":
                    steps = spec.get("steps") or spec.get("stages") or spec.get("kernels") or []
                    if len(steps) < 2:
                        raise ValueError("sequential combinator requires >= 2 kernels")
                    adapter_fn = self._build_sequential_adapter(spec.get("adapter"))
                    k = self._resolve_kernel_object(steps[0], _is_root=False)
                    for nxt in steps[1:]:
                        k = SequentialCombinator(
                            k,
                            self._resolve_kernel_object(nxt, _is_root=False),
                            intent_adapter=adapter_fn,
                        )
                    return k if _is_root else self._wrap_bound_kernel(k, spec)
                if comb == "parallel":
                    branches = spec.get("branches") or spec.get("kernels") or []
                    if len(branches) < 2:
                        raise ValueError("parallel combinator requires >= 2 kernels")
                    k = self._resolve_kernel_object(branches[0], _is_root=False)
                    for nxt in branches[1:]:
                        k = ParallelCombinator(
                            k, self._resolve_kernel_object(nxt, _is_root=False)
                        )
                    return k if _is_root else self._wrap_bound_kernel(k, spec)
                if comb in ("group_by", "groupby"):
                    key_field = str(spec.get("key", spec.get("group_key", "symbol")))
                    sub_spec = spec.get("inner", spec.get("body", spec.get("kernel")))
                    sub = self._resolve_kernel_object(sub_spec, _is_root=False)
                    gb = GroupByCombinator(
                        key_fn=lambda intent, kf=key_field: str(
                            intent.payload.get(kf, "default")
                        ),
                        kernel=sub,
                        key_name=key_field,
                    )
                    return gb if _is_root else self._wrap_bound_kernel(gb, spec)
                if comb in ("bounded_fixpoint", "fixpoint"):
                    sub_spec = spec.get("inner", spec.get("body", spec.get("kernel")))
                    sub = self._resolve_kernel_object(sub_spec, _is_root=False)
                    max_ms = int(spec.get("max_microsteps", self._event_queue.max_microsteps))
                    fx = BoundedFixpointCombinator(
                        kernel=sub,
                        max_microsteps=max_ms,
                        converged_fn=lambda _prev, _nxt, plan: not plan.mutations,
                        overflow=str(spec.get("overflow", "abort_with_trace")),
                    )
                    return fx if _is_root else self._wrap_bound_kernel(fx, spec)
                raise ValueError(f"Unknown combinator type: {comb!r}")
            if "kernel" in spec or "kernel_id" in spec:
                base = self._resolve_kernel_object(
                    spec.get("kernel", spec.get("kernel_id")), _is_root=False
                )
                return base if _is_root else self._wrap_bound_kernel(base, spec)
        raise ValueError(f"Cannot resolve kernel from spec: {spec!r}")

    # ------------------------------------------------------------------
    # Policy Lookup & Action Space
    # ------------------------------------------------------------------

    @property
    def behavior_memory(self) -> BehaviorMemoryStore:
        """Read-only COW clone of the engine-owned behavioral memory store."""
        return self._behavior_memory.clone()

    def graph_overlay(self, layer_id: str) -> FrozenGraphView | None:
        """Return immutable read-only `FrozenGraphView` for `layer_id` if present."""
        ov = self._graph_overlays.get(layer_id)
        return ov.frozen_view() if ov is not None else None

    def _declarative_decision_spec_for_role(
        self,
        role: str,
        allowed_decision_ids: frozenset[str] | None = None,
    ) -> tuple[str, dict[str, Any]] | None:
        """Locate and normalize a v1.1 declarative `DecisionSpec` (with `strategy` or `preset`) for `role`."""
        raw_decs = self._world_spec.get("decisions")
        if not raw_decs:
            return None
        entries: list[tuple[str, Mapping[str, Any]]] = []
        if isinstance(raw_decs, Mapping):
            for k, v in sorted(raw_decs.items()):
                if isinstance(v, Mapping):
                    entries.append((str(v.get("decision_id") or k), v))
        elif isinstance(raw_decs, Sequence) and not isinstance(raw_decs, (str, bytes)):
            for idx, v in enumerate(raw_decs):
                if isinstance(v, Mapping):
                    entries.append((str(v.get("decision_id") or v.get("role") or f"decision_{idx}"), v))

        def _normalize(did: str, d: Mapping[str, Any]) -> dict[str, Any]:
            norm = copy.deepcopy(dict(d))
            norm.setdefault("decision_id", did)
            if "strategy" not in norm and "preset" in norm:
                raw_preset = norm["preset"]
                if isinstance(raw_preset, str):
                    strat: dict[str, Any] = {"op": raw_preset}
                    if isinstance(norm.get("preset_params"), Mapping):
                        strat.update(copy.deepcopy(dict(norm["preset_params"])))
                    norm["strategy"] = strat
                elif isinstance(raw_preset, Mapping):
                    norm["strategy"] = copy.deepcopy(dict(raw_preset))
            return norm

        fallback: tuple[str, dict[str, Any]] | None = None
        for did, d in entries:
            if d.get("enabled") is False:
                continue
            if allowed_decision_ids is not None and did not in allowed_decision_ids:
                continue
            if "strategy" not in d and "preset" not in d:
                continue
            d_role = d.get("role")
            d_roles = d.get("roles")
            matched = False
            if isinstance(d_role, str) and d_role == role:
                matched = True
            elif isinstance(d_roles, Sequence) and not isinstance(d_roles, (str, bytes)) and role in d_roles:
                matched = True
            if matched:
                return did, _normalize(did, d)
            if not d_role and not d_roles and fallback is None:
                fallback = (did, _normalize(did, d))
        return fallback

    def _get_declarative_policy_for_role(
        self,
        role: str,
        allowed_decision_ids: frozenset[str] | None = None,
    ) -> DeclarativeBehaviorPolicy | None:
        found = self._declarative_decision_spec_for_role(role, allowed_decision_ids=allowed_decision_ids)
        if found is None:
            return None
        did, norm_spec = found
        cache_key = (did, role)
        cached = self._declarative_policy_cache.get(cache_key)
        if cached is None:
            cached = DeclarativeBehaviorPolicy(norm_spec, evaluator=self._expr_eval)
            self._declarative_policy_cache[cache_key] = cached
        return cached

    def _policy_config_from_decisions(
        self,
        role: str,
        allowed_decision_ids: frozenset[str] | None = None,
    ) -> dict[str, Any] | None:
        raw_decs = self._world_spec.get("decisions")
        if not raw_decs:
            return None
        entries: list[Mapping[str, Any]] = []
        if isinstance(raw_decs, Mapping):
            for k, v in sorted(raw_decs.items()):
                if isinstance(v, Mapping):
                    did = str(v.get("decision_id") or k)
                    if allowed_decision_ids is not None and did not in allowed_decision_ids:
                        continue
                    entries.append(v)
        elif isinstance(raw_decs, Sequence):
            for idx, v in enumerate(raw_decs):
                if isinstance(v, Mapping):
                    did = str(v.get("decision_id") or v.get("role") or f"decision_{idx}")
                    if allowed_decision_ids is not None and did not in allowed_decision_ids:
                        continue
                    entries.append(v)
        fallback: dict[str, Any] | None = None
        for d in entries:
            if d.get("enabled") is False:
                continue
            d_role = d.get("role")
            d_roles = d.get("roles")
            matched = False
            if isinstance(d_role, str) and d_role == role:
                matched = True
            elif isinstance(d_roles, Sequence) and not isinstance(d_roles, (str, bytes)) and role in d_roles:
                matched = True
            cfg = d.get("policy_binding") or (d.get("policy") if isinstance(d.get("policy"), Mapping) else None)
            if isinstance(cfg, Mapping):
                if matched:
                    return copy.deepcopy(dict(cfg))
                if not d_role and not d_roles and fallback is None:
                    fallback = copy.deepcopy(dict(cfg))
        return fallback

    def _select_policy(
        self,
        agent_id: str,
        role: str,
        *,
        allowed_decision_ids: frozenset[str] | None = None,
    ) -> PolicyProtocol:
        # Player Mode / selective tape-override counterfactuals take highest precedence!
        if self._override_policies:
            if agent_id in self._override_policies:
                return self._override_policies[agent_id]
            if role in self._override_policies:
                return self._override_policies[role]
        if self._replay_source_tape is not None:
            return ReplayTapePolicy(
                tape=self._replay_source_tape,
                strict_obs_check=self._replay_strict_obs_check,
            )
        p = self._policies_input
        if p is None:
            decl_pol = self._get_declarative_policy_for_role(
                role, allowed_decision_ids=allowed_decision_ids
            )
            if decl_pol is not None:
                return decl_pol
            dec_cfg = self._policy_config_from_decisions(
                role, allowed_decision_ids=allowed_decision_ids
            )
            if dec_cfg is not None:
                return RulePolicy(dec_cfg)
            return RulePolicy(self._world_spec.get("policy_config"))
        if isinstance(p, Mapping):
            if agent_id in p:
                return p[agent_id]
            if role in p:
                return p[role]
            if "default" in p:
                return p["default"]
            decl_pol = self._get_declarative_policy_for_role(
                role, allowed_decision_ids=allowed_decision_ids
            )
            if decl_pol is not None:
                return decl_pol
            dec_cfg = self._policy_config_from_decisions(
                role, allowed_decision_ids=allowed_decision_ids
            )
            if dec_cfg is not None:
                return RulePolicy(dec_cfg)
            return RulePolicy(self._world_spec.get("policy_config"))
        return p

    def _action_space_for_role(self, role: str) -> dict[str, Any]:
        raw_intents = self._world_spec.get("intents", {}) or {}
        if isinstance(raw_intents, Mapping) and raw_intents:
            allowed: list[str] = []
            schemas: dict[str, Any] = {}
            for itype, icfg in sorted(raw_intents.items()):
                if isinstance(icfg, Mapping):
                    roles = icfg.get("roles") or icfg.get("allowed_roles")
                    if roles and role not in roles:
                        continue
                    allowed.append(str(itype))
                    schemas[str(itype)] = dict(icfg)
                else:
                    allowed.append(str(itype))
            return {"actions": allowed, "schemas": schemas}
        return {"actions": ["noop"], "schemas": {}}

    # ------------------------------------------------------------------
    # Role-Scoped Observation Projection (Phase 1 — P0-04)
    # ------------------------------------------------------------------

    def _lookup_role_observation_spec(
        self,
        role: str,
        *,
        obs_views_override: Mapping[str, str] | Sequence[str] | None = None,
    ) -> Mapping[str, Any] | None:
        raw_obs = self._world_spec.get("observations")
        if not raw_obs:
            return None

        obs_map: dict[str, Mapping[str, Any]] = {}
        obs_list: list[Mapping[str, Any]] = []
        if isinstance(raw_obs, Mapping):
            for k, v in raw_obs.items():
                if isinstance(v, Mapping):
                    obs_map[str(k)] = v
                    obs_list.append(v)
        elif isinstance(raw_obs, Sequence) and not isinstance(raw_obs, (str, bytes)):
            for idx, v in enumerate(raw_obs):
                if isinstance(v, Mapping):
                    vid = str(v.get("view_id") or v.get("id") or v.get("role") or f"view_{idx}")
                    obs_map[vid] = v
                    obs_list.append(v)
        else:
            return None

        if not obs_map:
            return None

        # 0. Stage-scoped observation_views override (SocietyIR v1.2 clock.stages)
        if obs_views_override is not None:
            if isinstance(obs_views_override, Mapping):
                ov_vid = obs_views_override.get(role) or obs_views_override.get("*")
                if isinstance(ov_vid, str) and ov_vid in obs_map:
                    return obs_map[ov_vid]
            elif isinstance(obs_views_override, Sequence) and not isinstance(obs_views_override, (str, bytes)):
                for vid in obs_views_override:
                    spec = obs_map.get(str(vid))
                    if spec is None:
                        continue
                    s_role = spec.get("role")
                    s_roles = spec.get("roles")
                    if (isinstance(s_role, str) and s_role == role) or (
                        isinstance(s_roles, Sequence)
                        and not isinstance(s_roles, (str, bytes))
                        and role in s_roles
                    ):
                        return spec
                if len(obs_views_override) == 1 and str(obs_views_override[0]) in obs_map:
                    return obs_map[str(obs_views_override[0])]

        # 1. Check decisions for explicit observation_view binding for this role
        raw_decs = self._world_spec.get("decisions")
        dec_entries: list[Mapping[str, Any]] = []
        if isinstance(raw_decs, Mapping):
            dec_entries = [v for _, v in sorted(raw_decs.items()) if isinstance(v, Mapping)]
        elif isinstance(raw_decs, Sequence) and not isinstance(raw_decs, (str, bytes)):
            dec_entries = [v for v in raw_decs if isinstance(v, Mapping)]
        for dec in dec_entries:
            if dec.get("enabled") is False:
                continue
            d_role = dec.get("role")
            d_roles = dec.get("roles")
            role_match = (isinstance(d_role, str) and d_role == role) or (
                isinstance(d_roles, Sequence)
                and not isinstance(d_roles, (str, bytes))
                and role in d_roles
            )
            if role_match:
                view_ref = dec.get("observation_view")
                if isinstance(view_ref, str) and view_ref in obs_map:
                    return obs_map[view_ref]

        # 2. Direct key lookup by role / "<role>_view"
        for candidate in (role, f"{role}_view"):
            if candidate in obs_map:
                return obs_map[candidate]

        # 3. Match by explicit role / roles property inside view spec
        for spec in obs_list:
            s_role = spec.get("role")
            s_roles = spec.get("roles")
            if isinstance(s_role, str) and s_role == role:
                return spec
            if (
                isinstance(s_roles, Sequence)
                and not isinstance(s_roles, (str, bytes))
                and role in s_roles
            ):
                return spec

        # 4. Explicit "default" view
        if "default" in obs_map:
            return obs_map["default"]

        # 5. Single unrestricted view fallback
        if len(obs_list) == 1:
            only = obs_list[0]
            if not only.get("role") and not only.get("roles"):
                return only
        return None

    @staticmethod
    def _has_schema_projection(role_obs_spec: Mapping[str, Any] | None) -> bool:
        """Return True when an ObservationViewSpec declares any v1/v1.1 projection directive."""
        return role_obs_spec is not None and any(
            k in role_obs_spec
            for k in (
                "public_fields",
                "visible_public_fields",
                "self_fields",
                "visible_self_fields",
                "neighbor_fields",
                "visible_neighbor_fields",
                "visible_ledgers",
                "ledgers",
                "channels",
                "layers",
                "include_graph_stats",
                "group_field",
                "public_directory_roles",
                "include_last_intent",
                "include_last_outcome",
                "include_last_settlement",
            )
        )

    def _project_public_state_for_role(
        self,
        role: str,
        raw_public: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Project public_state strictly through the role's ObservationViewSpec allowlist."""
        role_obs_spec = self._lookup_role_observation_spec(role)
        has_schema_projection = self._has_schema_projection(role_obs_spec)
        has_legacy_fields = (
            role_obs_spec is not None
            and not has_schema_projection
            and "fields" in role_obs_spec
            and role_obs_spec.get("fields") is not None
        )
        if has_schema_projection and role_obs_spec is not None:
            projected_public: dict[str, Any] = {}
            if "public_fields" in role_obs_spec or "visible_public_fields" in role_obs_spec:
                pub_allow = list(role_obs_spec.get("public_fields") or ()) + list(
                    role_obs_spec.get("visible_public_fields") or ()
                )
                for fname in pub_allow:
                    fk = str(fname)
                    if fk in raw_public:
                        projected_public[fk] = copy.deepcopy(raw_public[fk])
                    else:
                        val = _resolve_dotted(raw_public, fk)
                        if val is not None:
                            projected_public[fk] = copy.deepcopy(val)
            return projected_public
        if has_legacy_fields and role_obs_spec is not None:
            projected_public = {}
            for field_path in role_obs_spec["fields"]:
                fpath = str(field_path)
                if fpath.startswith("public."):
                    sub = fpath[7:]
                    val = _resolve_dotted(raw_public, sub)
                    if val is not None:
                        projected_public[sub] = copy.deepcopy(val)
                elif not fpath.startswith(("self.", "balances.")) and fpath in raw_public:
                    projected_public[fpath] = copy.deepcopy(raw_public[fpath])
            return projected_public
        # Backward-compatible default ONLY when no role observation projection is declared
        return copy.deepcopy(dict(raw_public))

    def _build_observation(
        self,
        agent_id: str,
        role: str,
        tick: int,
        frozen_public: Mapping[str, Any],
        frozen_agent_attrs: Mapping[str, Mapping[str, Any]],
        frozen_balances_by_acc: Mapping[str, Mapping[str, int]],
        inbox: list[dict[str, Any]],
        *,
        frozen_graph_views: Mapping[str, FrozenGraphView] | None = None,
        obs_views_override: Mapping[str, str] | Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Construct strictly role-scoped observation from frozen snapshot X_{t-1}.

        Honors Schema ``public_fields``, ``self_fields``, ``visible_ledgers`` /
        ``ledgers``, and ``include_last_intent`` / ``include_last_outcome`` /
        ``include_last_settlement``. NEVER leaks undeclared fields or hidden
        private attributes of other agents.
        """
        role_obs_spec = self._lookup_role_observation_spec(role, obs_views_override=obs_views_override)

        self_raw = dict(frozen_agent_attrs.get(agent_id, {}))
        self_balances = dict(frozen_balances_by_acc.get(agent_id, {}))

        # Separate social facts visible to self
        self_social = {
            "last_intent": copy.deepcopy(self._last_intent.get(agent_id)),
            "last_outcome": copy.deepcopy(self._last_outcome.get(agent_id)),
            "last_settlement": copy.deepcopy(self._last_settlement.get(agent_id)),
        }

        has_schema_projection = self._has_schema_projection(role_obs_spec)
        has_legacy_fields = (
            role_obs_spec is not None
            and not has_schema_projection
            and "fields" in role_obs_spec
            and role_obs_spec.get("fields") is not None
        )

        if has_schema_projection and role_obs_spec is not None:
            projected_self: dict[str, Any] = {"agent_id": agent_id, "role": role}
            projected_public: dict[str, Any] = {}

            # 1. Strict allowlist projection of public_fields / visible_public_fields (empty [] -> empty {})
            if "public_fields" in role_obs_spec or "visible_public_fields" in role_obs_spec:
                pub_allow = list(role_obs_spec.get("public_fields") or ()) + list(
                    role_obs_spec.get("visible_public_fields") or ()
                )
                for fname in pub_allow:
                    fk = str(fname)
                    if fk in frozen_public:
                        projected_public[fk] = copy.deepcopy(frozen_public[fk])
                    else:
                        val = _resolve_dotted(frozen_public, fk)
                        if val is not None:
                            projected_public[fk] = copy.deepcopy(val)

            # 2. Strict allowlist projection of self_fields / visible_self_fields (empty [] -> identity only)
            if "self_fields" in role_obs_spec or "visible_self_fields" in role_obs_spec:
                self_allow = list(role_obs_spec.get("self_fields") or ()) + list(
                    role_obs_spec.get("visible_self_fields") or ()
                )
                for fname in self_allow:
                    fk = str(fname)
                    if fk in self_raw:
                        projected_self[fk] = copy.deepcopy(self_raw[fk])
                    elif fk in self_balances:
                        projected_self[fk] = self_balances[fk]
                    else:
                        val = _resolve_dotted(self_raw, fk)
                        if val is not None:
                            projected_self[fk] = copy.deepcopy(val)

            # 3. Strict allowlist projection of visible_ledgers / ledgers
            if "visible_ledgers" in role_obs_spec or "ledgers" in role_obs_spec:
                raw_ledgers = (
                    role_obs_spec.get("visible_ledgers")
                    if "visible_ledgers" in role_obs_spec
                    else role_obs_spec.get("ledgers")
                )
                allowed_ledgers = [
                    str(x)
                    for x in (raw_ledgers or ())
                ]
                projected_balances: dict[str, int] = {}
                for lname in allowed_ledgers:
                    mapped_asset = self._resource_to_asset.get(lname, lname)
                    if lname in self_balances:
                        projected_balances[lname] = self_balances[lname]
                        projected_self.setdefault(lname, self_balances[lname])
                    elif mapped_asset in self_balances:
                        projected_balances[mapped_asset] = self_balances[mapped_asset]
                        projected_self.setdefault(mapped_asset, self_balances[mapped_asset])
                        projected_self.setdefault(lname, self_balances[mapped_asset])
                projected_self["balances"] = projected_balances
            else:
                projected_self["balances"] = {}

            # 4. Social feedback projection honoring include_last_* flags
            if bool(role_obs_spec.get("include_last_intent", True)):
                projected_self["last_intent"] = self_social["last_intent"]
            if bool(role_obs_spec.get("include_last_outcome", True)):
                projected_self["last_outcome"] = self_social["last_outcome"]
            if bool(role_obs_spec.get("include_last_settlement", True)):
                projected_self["last_settlement"] = self_social["last_settlement"]

        elif has_legacy_fields and role_obs_spec is not None:
            projected_self = {"agent_id": agent_id, "role": role}
            projected_public = {}
            for field_path in role_obs_spec["fields"]:
                fpath = str(field_path)
                if fpath.startswith("self."):
                    sub = fpath[5:]
                    if sub in self_raw:
                        projected_self[sub] = copy.deepcopy(self_raw[sub])
                    elif sub in self_balances:
                        projected_self[sub] = self_balances[sub]
                    elif sub in self_social:
                        projected_self[sub] = self_social[sub]
                    else:
                        val = _resolve_dotted(self_raw, sub)
                        if val is not None:
                            projected_self[sub] = copy.deepcopy(val)
                elif fpath.startswith("public."):
                    sub = fpath[7:]
                    val = _resolve_dotted(frozen_public, sub)
                    if val is not None:
                        projected_public[sub] = copy.deepcopy(val)
                elif fpath.startswith("balances."):
                    sub = fpath[9:]
                    if sub in self_balances:
                        projected_self[sub] = self_balances[sub]
                elif fpath in self_raw:
                    projected_self[fpath] = copy.deepcopy(self_raw[fpath])
                elif fpath in frozen_public:
                    projected_public[fpath] = copy.deepcopy(frozen_public[fpath])

            if "balances" not in projected_self:
                projected_self["balances"] = self_balances
            projected_self.update(self_social)
        else:
            # Backward-compatible default ONLY when no role observation spec is declared
            projected_self = copy.deepcopy(self_raw)
            projected_self["balances"] = self_balances
            for asset_k, bal_v in self_balances.items():
                projected_self.setdefault(asset_k, bal_v)
            projected_self.update(self_social)
            projected_public = copy.deepcopy(dict(frozen_public))

        obs_dict: dict[str, Any] = {
            "tick": tick,
            "snapshot_tick": max(0, tick - 1),
            "self": projected_self,
            "public": projected_public,
            "inbox": copy.deepcopy(inbox),
            "institution_versions": {
                iid: inst.version for iid, inst in sorted(self._institutions.items())
            },
        }
        # Optional role-scoped public directory (exposes ONLY explicitly declared public fields)
        if role_obs_spec is not None and isinstance(role_obs_spec.get("public_directory_roles"), Mapping):
            dir_rows: list[dict[str, Any]] = []
            pub_dir_cfg = role_obs_spec["public_directory_roles"]
            for other_id in sorted(frozen_agent_attrs.keys()):
                if other_id == agent_id:
                    continue
                other_attrs = frozen_agent_attrs[other_id]
                other_role = str(other_attrs.get("role", ""))
                if other_role in pub_dir_cfg:
                    allowed_fields = pub_dir_cfg[other_role]
                    row: dict[str, Any] = {"agent_id": other_id, "id": other_id, "role": other_role}
                    if isinstance(allowed_fields, Sequence) and not isinstance(allowed_fields, (str, bytes)):
                        for fname in allowed_fields:
                            if fname in other_attrs:
                                row[str(fname)] = copy.deepcopy(other_attrs[fname])
                    dir_rows.append(row)
            obs_dict["candidates"] = dir_rows

        # Optional live read-only GraphOverlay neighbor projection (strictly opt-in for RC1/v1.1 digest compat)
        if role_obs_spec is not None:
            include_graph_stats = bool(role_obs_spec.get("include_graph_stats", False))
            nb_fields: list[str] = []
            for kf in ("neighbor_fields", "visible_neighbor_fields"):
                raw_nf = role_obs_spec.get(kf)
                if isinstance(raw_nf, Sequence) and not isinstance(raw_nf, (str, bytes)):
                    for fn in raw_nf:
                        fs = str(fn)
                        if fs and fs not in nb_fields:
                            nb_fields.append(fs)
            if include_graph_stats or nb_fields:
                group_field_raw = role_obs_spec.get("group_field")
                group_field = (
                    str(group_field_raw)
                    if isinstance(group_field_raw, str) and group_field_raw
                    else None
                )
                self_group = self_raw.get(group_field) if group_field is not None else None
                all_layer_id_set = (
                    set(self._graph_overlays.keys()) | set(self._layers.keys())
                )
                declared_layers = role_obs_spec.get("layers")
                target_layers: list[str] = []
                if (
                    isinstance(declared_layers, Sequence)
                    and not isinstance(declared_layers, (str, bytes))
                    and declared_layers
                ):
                    seen_lids: set[str] = set()
                    for lid in declared_layers:
                        lid_s = str(lid)
                        if lid_s in all_layer_id_set and lid_s not in seen_lids:
                            seen_lids.add(lid_s)
                            target_layers.append(lid_s)

                graph_proj: dict[str, Any] = {}
                for lid in target_layers:
                    gview: FrozenGraphView | None = (
                        frozen_graph_views.get(lid) if frozen_graph_views is not None else None
                    )
                    if gview is None:
                        if lid in self._graph_overlays:
                            gview = self._graph_overlays[lid].frozen_view()
                        elif lid in self._layers:
                            gview = GraphOverlay(
                                layer_id=lid,
                                node_ids=sorted(frozen_agent_attrs.keys()),
                                base_layer=self._layers[lid],
                            ).frozen_view()
                    if gview is None:
                        continue
                    nbr_ids: tuple[str, ...] = (
                        gview.neighbors(agent_id) if gview.has_node(agent_id) else ()
                    )
                    deg = len(nbr_ids)
                    same_role_cnt = 0
                    same_group_cnt = 0
                    num_sums: dict[str, int | float] = {}
                    num_counts: dict[str, int] = {}
                    num_has_float: dict[str, bool] = {}

                    for nb in nbr_ids:
                        nb_attrs = frozen_agent_attrs.get(nb, {})
                        nb_role = str(nb_attrs.get("role", ""))
                        if nb_role == role:
                            same_role_cnt += 1
                        if (
                            group_field is not None
                            and self_group is not None
                            and group_field in nb_attrs
                            and nb_attrs[group_field] == self_group
                        ):
                            same_group_cnt += 1
                        for fname in nb_fields:
                            if fname in nb_attrs:
                                fval = nb_attrs[fname]
                            else:
                                fval = _resolve_dotted(nb_attrs, fname)
                            if isinstance(fval, (int, float)) and not isinstance(fval, bool):
                                if isinstance(fval, float):
                                    if not math.isfinite(fval):
                                        continue
                                    num_has_float[fname] = True
                                num_sums[fname] = num_sums.get(fname, 0) + fval
                                num_counts[fname] = num_counts.get(fname, 0) + 1

                    if deg == 0:
                        same_role_bp = 10_000
                        same_group_bp = 10_000
                    else:
                        same_role_bp = (same_role_cnt * 10_000) // deg
                        same_group_bp = (
                            (same_group_cnt * 10_000) // deg
                            if group_field is not None
                            else same_role_bp
                        )

                    layer_proj: dict[str, Any] = {
                        "degree": deg,
                        "neighbor_count": deg,
                        "same_role_neighbor_share_bp": same_role_bp,
                    }
                    if group_field is not None:
                        layer_proj["same_group_neighbor_share_bp"] = same_group_bp

                    if nb_fields:
                        attr_means: dict[str, int] = {}
                        for fname in nb_fields:
                            cnt = num_counts.get(fname, 0)
                            if cnt > 0:
                                tot = num_sums[fname]
                                if num_has_float.get(fname, False):
                                    attr_means[fname] = int(math.floor(tot / cnt))
                                else:
                                    attr_means[fname] = int(tot // cnt)

                        nb_list: list[dict[str, Any]] = []
                        for nb in nbr_ids[:64]:
                            nb_attrs = frozen_agent_attrs.get(nb, {})
                            nb_role = str(nb_attrs.get("role", ""))
                            row_nb: dict[str, Any] = {}
                            for fname in nb_fields:
                                if fname == "agent_id":
                                    row_nb["agent_id"] = nb
                                elif fname == "role":
                                    row_nb["role"] = nb_role
                                elif fname in nb_attrs:
                                    row_nb[fname] = copy.deepcopy(nb_attrs[fname])
                                else:
                                    val = _resolve_dotted(nb_attrs, fname)
                                    if val is not None:
                                        row_nb[fname] = copy.deepcopy(val)
                            nb_list.append(row_nb)

                        layer_proj["neighbor_attr_means"] = attr_means
                        layer_proj["neighbors"] = nb_list

                    graph_proj[lid] = layer_proj

                obs_dict["graph"] = graph_proj
        return obs_dict

    # ------------------------------------------------------------------
    # Snapshot, Complete State Digest, Transaction & Fork Helpers
    # ------------------------------------------------------------------

    def _serialize_pending_enactments(self) -> list[dict[str, Any]]:
        return [
            {
                "effective_time": list(en.effective_time.as_tuple()),
                "institution_id": en.institution_id,
                "patch": copy.deepcopy(en.patch),
                "new_version": en.new_version,
                "source_id": en.source_id,
            }
            for en in self._pending_enactments
        ]

    def _serialize_funnel_state(self) -> dict[str, Any]:
        delay_buf: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for tk, by_recv in sorted(self._funnel._delay_buffer.items()):
            recv_map: dict[str, list[dict[str, Any]]] = {}
            for rid, entries in sorted(by_recv.items()):
                if not entries:
                    continue
                recv_map[rid] = [
                    {
                        "msg_id": m.msg_id,
                        "sender_id": m.sender_id,
                        "topic": m.topic,
                        "stance_bp": m.stance_bp,
                        "urgency_bp": m.urgency_bp,
                        "created_tick": m.created_tick,
                        "layer_id": m.layer_id,
                        "payload": m.payload,
                        "tie_bp": tie,
                        "fidelity_bp": fid,
                        "frame_bias_bp": fb,
                    }
                    for (m, tie, fid, fb) in entries
                ]
            if recv_map:
                delay_buf[str(tk)] = recv_map
        return {
            "delay_buffer": delay_buf,
            "exposure_counts": {
                f"{a}:{top}": cnt
                for (a, top), cnt in sorted(self._funnel._exposure_counts.items())
                if cnt
            },
            "reinforced_sources": {
                f"{a}:{top}": sorted(srcs)
                for (a, top), srcs in sorted(self._funnel._reinforced_sources.items())
                if srcs
            },
        }

    def complete_state_digest(self) -> str:
        """SHA-256 digest of ALL future-determining engine state (P0-02 & P1-06).

        Hashes ledger balances, agent attributes, retired agents, public state,
        extra records (arrears_iou/contract/content), institution versions & params,
        pending enactments, event queue entries, ExposureFunnel buffers/counters,
        staged messages, graph layers, social feedback, facts count, Merkle root,
        oracle tape digest, and next_tick.
        """
        inst_state: dict[str, Any] = {}
        for iid, inst in sorted(self._institutions.items()):
            kspec = (
                inst.kernel_spec
                if isinstance(
                    inst.kernel_spec,
                    (str, dict, list, int, float, bool, type(None)),
                )
                else str(inst.kernel_spec)
            )
            inst_state[iid] = {
                "version": inst.version,
                "params": inst.params,
                "kernel_spec": kspec,
                "admit_gates": list(inst.admit_gates),
                "resource_scope": list(inst.resource_scope),
                "priority": inst.priority,
            }
        payload = {
            "next_tick": self._next_tick,
            "agent_ids": list(self._agent_ids),
            "retired_agents": sorted(self._retired_agents),
            "agent_attrs": self._agent_attrs,
            "public_state": self._public_state,
            "extra_records": self._extra_records,
            "ledger_balances": self._ledger.all_balances(),
            "ledger_committed_count": self._ledger.committed_count,
            "institutions": inst_state,
            "pending_enactments": self._serialize_pending_enactments(),
            "event_queue": [
                {
                    "event_id": ev.event_id,
                    "target_time": list(ev.target_time),
                    "topic": ev.topic,
                    "payload": ev.payload,
                    "source_id": ev.source_id,
                }
                for ev in self._event_queue.pending_events()
            ],
            "funnel_state": self._serialize_funnel_state(),
            "staged_messages": [
                {
                    "msg_id": m.msg_id,
                    "sender_id": m.sender_id,
                    "topic": m.topic,
                    "stance_bp": m.stance_bp,
                    "urgency_bp": m.urgency_bp,
                    "created_tick": m.created_tick,
                    "layer_id": m.layer_id,
                    "payload": m.payload,
                }
                for m in self._staged_messages
            ],
            "layers": {lid: lyr.digest() for lid, lyr in sorted(self._layers.items())},
            "last_intent": self._last_intent,
            "last_outcome": self._last_outcome,
            "last_settlement": self._last_settlement,
            "facts_count": len(self._facts),
            "invariant_violations": list(self._invariant_violations),
            "merkle_root": self._merkle.merkle_root,
            "oracle_tape_digest": self.oracle_tape.digest(),
        }
        # RC1 backward-compatibility invariant: only include v1.1 stores when non-empty
        if len(self._behavior_memory) > 0:
            payload["behavior_memory"] = self._behavior_memory.snapshot_dict()
        active_overlays = {
            lid: ov.to_snapshot_dict()
            for lid, ov in sorted(self._graph_overlays.items())
            if _has_active_graph_overlay(ov)
        }
        if active_overlays:
            payload["graph_overlays"] = active_overlays
        return sha256_canonical(payload)

    def _build_snapshot(
        self,
        logical_time: SuperdenseTime,
        metrics: Mapping[str, Any],
    ) -> SemanticSnapshot:
        pending = self._event_queue.pending_events()
        pending_digest = sha256_canonical(
            [
                {
                    "event_id": ev.event_id,
                    "target_time": list(ev.target_time),
                    "topic": ev.topic,
                    "payload": ev.payload,
                    "source_id": ev.source_id,
                }
                for ev in pending
            ]
        )
        # Embed separated last_intent/last_outcome/last_settlement in canonical agent view
        agent_state_view: dict[str, dict[str, Any]] = {}
        for aid in sorted(self._agent_attrs):
            if aid in self._retired_agents:
                continue
            row = copy.deepcopy(self._agent_attrs[aid])
            row["last_intent"] = copy.deepcopy(self._last_intent.get(aid))
            row["last_outcome"] = copy.deepcopy(self._last_outcome.get(aid))
            row["last_settlement"] = copy.deepcopy(self._last_settlement.get(aid))
            agent_state_view[aid] = row

        funnel_pending_count = sum(
            len(entries)
            for by_recv in self._funnel._delay_buffer.values()
            for entries in by_recv.values()
        )
        extra_state = {
            "pending_enactments": self._serialize_pending_enactments(),
            "extra_records": copy.deepcopy(self._extra_records),
            "funnel_pending_count": funnel_pending_count,
            "staged_messages_count": len(self._staged_messages),
            "institution_params_digest": sha256_canonical(
                {iid: inst.params for iid, inst in sorted(self._institutions.items())}
            ),
        }

        active_overlays = {
            lid: ov.to_snapshot_dict()
            for lid, ov in sorted(self._graph_overlays.items())
            if _has_active_graph_overlay(ov)
        }
        return SemanticSnapshot(
            logical_time=logical_time.as_tuple(),
            public_state=copy.deepcopy(self._public_state),
            agent_attrs=agent_state_view,
            ledger_balances=self._ledger.all_balances(),
            institution_versions={
                iid: inst.version for iid, inst in sorted(self._institutions.items())
            },
            pending_events_count=len(pending),
            metrics=copy.deepcopy(dict(metrics)),
            pending_events_digest=pending_digest,
            extra_state=extra_state,
            behavior_memory=(
                self._behavior_memory.snapshot_dict()
                if len(self._behavior_memory) > 0
                else None
            ),
            graph_overlays=active_overlays if active_overlays else None,
        )

    def _capture_tx_state(self) -> dict[str, Any]:
        """Capture complete mutable engine state for full-tick atomic rollback (P0-02)."""
        return {
            "next_tick": self._next_tick,
            "agent_ids": list(self._agent_ids),
            "agent_attrs": copy.deepcopy(self._agent_attrs),
            "retired_agents": set(self._retired_agents),
            "public_state": copy.deepcopy(self._public_state),
            "extra_records": copy.deepcopy(self._extra_records),
            "ledger": self._ledger.clone(),
            "layers": copy.deepcopy(self._layers),
            "layer_specs": copy.deepcopy(self._layer_specs),
            "graph_overlays": {lid: ov.clone() for lid, ov in self._graph_overlays.items()},
            "behavior_memory": self._behavior_memory.clone(),
            "funnel": copy.deepcopy(self._funnel),
            "institutions": {
                iid: copy.deepcopy(inst) for iid, inst in self._institutions.items()
            },
            "pending_enactments": copy.deepcopy(self._pending_enactments),
            "event_queue": self._event_queue.clone(),
            "merkle": self._merkle.clone(),
            "facts": copy.deepcopy(self._facts),
            "metrics_history": copy.deepcopy(self._metrics_history),
            "invariant_violations": list(self._invariant_violations),
            "checkpoint_keys": set(self._checkpoints.keys()),
            "pre_tick_state_keys": set(self._pre_tick_states.keys()),
            "staged_messages": copy.deepcopy(self._staged_messages),
            "last_intent": copy.deepcopy(self._last_intent),
            "last_outcome": copy.deepcopy(self._last_outcome),
            "last_settlement": copy.deepcopy(self._last_settlement),
            "oracle_tape_len": len(self.oracle_tape.records),
            "oracle_tape_state": (
                self.oracle_tape.snapshot_state()
                if hasattr(self.oracle_tape, "snapshot_state")
                else {
                    "records": list(self.oracle_tape.records),
                    "behavior_transitions": (
                        self.oracle_tape.behavior_transitions
                        if hasattr(self.oracle_tape, "behavior_transitions")
                        else {}
                    ),
                }
            ),
        }

    def _restore_tx_state(self, tx: Mapping[str, Any]) -> None:
        """100% roll back all mutable engine state after an aborted tick (P0-02)."""
        self._next_tick = int(tx["next_tick"])
        self._agent_ids = list(tx["agent_ids"])
        self._agent_attrs = tx["agent_attrs"]
        self._retired_agents = set(tx["retired_agents"])
        self._public_state = tx["public_state"]
        self._extra_records = tx["extra_records"]
        self._ledger = tx["ledger"]
        self._layers = tx["layers"]
        self._layer_specs = tx["layer_specs"]
        self._graph_overlays = {lid: ov.clone() for lid, ov in tx["graph_overlays"].items()}
        self._behavior_memory = tx["behavior_memory"].clone()
        self._funnel = tx["funnel"]
        self._institutions = tx["institutions"]
        self._pending_enactments = tx["pending_enactments"]
        self._event_queue = tx["event_queue"]
        self._merkle = tx["merkle"]
        self._facts = tx["facts"]
        self._metrics_history = tx["metrics_history"]
        self._invariant_violations = list(tx["invariant_violations"])
        for k in list(self._checkpoints.keys()):
            if k not in tx["checkpoint_keys"]:
                self._checkpoints.pop(k, None)
        for k in list(self._pre_tick_states.keys()):
            if k not in tx["pre_tick_state_keys"]:
                self._pre_tick_states.pop(k, None)
        self._staged_messages = tx["staged_messages"]
        self._last_intent = tx["last_intent"]
        self._last_outcome = tx["last_outcome"]
        self._last_settlement = tx["last_settlement"]
        # Roll back OracleTape IN-PLACE (records, index, AND behavior_transitions)
        if hasattr(self.oracle_tape, "restore_state") and "oracle_tape_state" in tx:
            self.oracle_tape.restore_state(tx["oracle_tape_state"])
        else:
            target_tape_len = int(tx["oracle_tape_len"])
            if hasattr(self.oracle_tape, "truncate"):
                self.oracle_tape.truncate(target_tape_len)
            elif hasattr(self.oracle_tape, "_records"):
                del self.oracle_tape._records[target_tape_len:]
                if hasattr(self.oracle_tape, "_index") and isinstance(
                    self.oracle_tape._index, dict
                ):
                    self.oracle_tape._index.clear()
                    for rec in self.oracle_tape._records:
                        self.oracle_tape._index[rec.decision_id] = rec
            elif isinstance(getattr(self.oracle_tape, "records", None), list):
                del self.oracle_tape.records[target_tape_len:]
            if (
                "oracle_tape_state" in tx
                and hasattr(self.oracle_tape, "_behavior_transitions")
                and isinstance(self.oracle_tape._behavior_transitions, dict)
            ):
                self.oracle_tape._behavior_transitions.clear()
                self.oracle_tape._behavior_transitions.update(
                    copy.deepcopy(tx["oracle_tape_state"].get("behavior_transitions", {}))
                )

    def _capture_fork_state(self) -> dict[str, Any]:
        """Capture O(N) isolated fork state (no nested checkpoint-of-checkpoints — P2-06)."""
        return {
            "next_tick": self._next_tick,
            "agent_ids": list(self._agent_ids),
            "agent_attrs": copy.deepcopy(self._agent_attrs),
            "retired_agents": set(self._retired_agents),
            "public_state": copy.deepcopy(self._public_state),
            "extra_records": copy.deepcopy(self._extra_records),
            "ledger": self._ledger.clone(),
            "layers": copy.deepcopy(self._layers),
            "layer_specs": copy.deepcopy(self._layer_specs),
            "graph_overlays": {lid: ov.clone() for lid, ov in self._graph_overlays.items()},
            "behavior_memory": self._behavior_memory.clone(),
            "funnel": copy.deepcopy(self._funnel),
            "institutions": {
                iid: copy.deepcopy(inst) for iid, inst in self._institutions.items()
            },
            "pending_enactments": copy.deepcopy(self._pending_enactments),
            "event_queue": self._event_queue.clone(),
            "merkle": self._merkle.clone(),
            "facts": copy.deepcopy(self._facts),
            "metrics_history": copy.deepcopy(self._metrics_history),
            "invariant_violations": list(self._invariant_violations),
            "staged_messages": copy.deepcopy(self._staged_messages),
            "last_intent": copy.deepcopy(self._last_intent),
            "last_outcome": copy.deepcopy(self._last_outcome),
            "last_settlement": copy.deepcopy(self._last_settlement),
            "oracle_tape_records": copy.deepcopy(self.oracle_tape.records),
            "oracle_tape_transitions": self.oracle_tape.behavior_transitions,
        }

    def _clone_from_state(
        self,
        state: Mapping[str, Any],
        *,
        coupling_group: str | None = None,
    ) -> ReferenceEngine:
        eff_coupling = (
            coupling_group
            if coupling_group is not None
            else self.execution_policy.coupling_group
        )
        new_policy = ExecutionPolicy(
            execution_version=self.execution_policy.execution_version,
            backend=self.execution_policy.backend,
            partitioner=self.execution_policy.partitioner,
            num_shards=self.execution_policy.num_shards,
            hub_mirroring=self.execution_policy.hub_mirroring,
            logical_observation_lag=self.execution_policy.logical_observation_lag,
            oracle_mode=self.execution_policy.oracle_mode,
            replay_profile=self.execution_policy.replay_profile,
            coupling_group=eff_coupling,
        )
        # Preserve R1 replay source tape separately from branch-local audit tape (P1-05)
        replay_source_copy = (
            OracleTape(
                copy.deepcopy(self._replay_source_tape.records),
                behavior_transitions=self._replay_source_tape.behavior_transitions,
            )
            if self._replay_source_tape is not None
            else None
        )
        branch_audit_tape = OracleTape(
            copy.deepcopy(state["oracle_tape_records"]),
            behavior_transitions=state.get("oracle_tape_transitions"),
        )
        clone = ReferenceEngine(
            compiled_world=self._compiled_world,
            execution_policy=new_policy,
            policies=_safe_deepcopy_policies(self._policies_input),
            oracle_tape=replay_source_copy if replay_source_copy is not None else branch_audit_tape,
            agil_pack_dir=self._agil_pack_dir,
            kernel_registry=self._kernel_registry,
            fail_fast_invariants=self.fail_fast_invariants,
            save_fork_states=False,
            override_policies=_safe_deepcopy_policies(self._override_policies),
            replay_strict_obs_check=self._replay_strict_obs_check,
            _skip_init=True,
        )
        clone._replay_source_tape = replay_source_copy
        clone.oracle_tape = branch_audit_tape
        clone._resource_to_asset = dict(self._resource_to_asset)
        clone.rng = self.rng.with_coupling(eff_coupling)
        clone._next_tick = int(state["next_tick"])
        clone._agent_ids = list(state["agent_ids"])
        clone._agent_attrs = copy.deepcopy(state["agent_attrs"])
        clone._retired_agents = set(state["retired_agents"])
        clone._public_state = copy.deepcopy(state["public_state"])
        clone._extra_records = copy.deepcopy(state.get("extra_records", {}))
        clone._ledger = state["ledger"].clone()
        clone._layers = copy.deepcopy(state["layers"])
        clone._layer_specs = copy.deepcopy(state["layer_specs"])
        clone._graph_overlays = {
            lid: ov.clone() for lid, ov in state.get("graph_overlays", {}).items()
        }
        clone._behavior_memory = (
            state["behavior_memory"].clone()
            if "behavior_memory" in state and state["behavior_memory"] is not None
            else BehaviorMemoryStore()
        )
        clone._funnel = copy.deepcopy(state["funnel"])
        clone._institutions = {
            iid: copy.deepcopy(inst) for iid, inst in state["institutions"].items()
        }
        clone._pending_enactments = copy.deepcopy(state["pending_enactments"])
        clone._event_queue = state["event_queue"].clone()
        clone._merkle = state["merkle"].clone()
        clone._facts = copy.deepcopy(state["facts"])
        clone._metrics_history = copy.deepcopy(state["metrics_history"])
        clone._invariant_violations = list(state["invariant_violations"])
        fork_tick_bound = int(state["next_tick"])
        if "checkpoints" in state:
            clone._checkpoints = {k: v.clone() for k, v in state["checkpoints"].items()}
        else:
            clone._checkpoints = {
                k: v.clone()
                for k, v in self._checkpoints.items()
                if k < fork_tick_bound
            }
        clone._staged_messages = copy.deepcopy(state["staged_messages"])
        clone._last_intent = copy.deepcopy(state["last_intent"])
        clone._last_outcome = copy.deepcopy(state["last_outcome"])
        clone._last_settlement = copy.deepcopy(state["last_settlement"])
        return clone

    # ------------------------------------------------------------------
    # Phase 3 Intent Schema & Global Hard Constraint Helpers (P0-05)
    # ------------------------------------------------------------------

    def _lookup_intent_spec(self, intent_type: str) -> Mapping[str, Any] | None:
        raw_intents = self._world_spec.get("intents")
        if isinstance(raw_intents, Mapping):
            val = raw_intents.get(intent_type)
            return val if isinstance(val, Mapping) else None
        if isinstance(raw_intents, Sequence) and not isinstance(raw_intents, (str, bytes)):
            for item in raw_intents:
                if isinstance(item, Mapping):
                    itype = item.get("intent_type") or item.get("name") or item.get("id")
                    if str(itype) == intent_type:
                        return item
        return None

    def _extract_hard_constraints(self) -> list[Mapping[str, Any]]:
        raw = self._world_spec.get("constraints")
        if not raw:
            return []
        out: list[Mapping[str, Any]] = []
        if isinstance(raw, Mapping):
            hard = raw.get("hard")
            if isinstance(hard, Sequence) and not isinstance(hard, (str, bytes)):
                out.extend(c for c in hard if isinstance(c, Mapping))
            elif isinstance(hard, Mapping):
                out.extend(c for _, c in sorted(hard.items()) if isinstance(c, Mapping))
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            for c in raw:
                if isinstance(c, Mapping) and str(c.get("kind", "hard")).lower() == "hard":
                    out.append(c)
        return out

    def _allowed_intents_from_decisions(
        self,
        role: str,
        allowed_decision_ids: frozenset[str] | None = None,
    ) -> set[str] | None:
        """Return union of ``allowed_intents`` declared on enabled decisions matched for ``role``."""
        raw_decs = self._world_spec.get("decisions")
        if not raw_decs:
            return None
        entries: list[Mapping[str, Any]] = []
        if isinstance(raw_decs, Mapping):
            for k, v in sorted(raw_decs.items()):
                if isinstance(v, Mapping):
                    did = str(v.get("decision_id") or k)
                    if allowed_decision_ids is not None and did not in allowed_decision_ids:
                        continue
                    entries.append(v)
        elif isinstance(raw_decs, Sequence) and not isinstance(raw_decs, (str, bytes)):
            for idx, v in enumerate(raw_decs):
                if isinstance(v, Mapping):
                    did = str(v.get("decision_id") or v.get("role") or f"decision_{idx}")
                    if allowed_decision_ids is not None and did not in allowed_decision_ids:
                        continue
                    entries.append(v)

        matched_allowed: set[str] = set()
        found_role_match = False
        fallback_allowed: set[str] = set()
        found_fallback = False

        for d in entries:
            if d.get("enabled") is False:
                continue
            d_role = d.get("role")
            d_roles = d.get("roles")
            role_matched = (isinstance(d_role, str) and d_role == role) or (
                isinstance(d_roles, Sequence)
                and not isinstance(d_roles, (str, bytes))
                and role in d_roles
            )
            raw_ai = d.get("allowed_intents")
            has_ai = (
                "allowed_intents" in d
                and isinstance(raw_ai, Sequence)
                and not isinstance(raw_ai, (str, bytes))
            )
            if role_matched:
                if has_ai:
                    found_role_match = True
                    matched_allowed.update(str(x) for x in raw_ai)
            elif not d_role and not d_roles and has_ai:
                found_fallback = True
                fallback_allowed.update(str(x) for x in raw_ai)

        if found_role_match:
            return matched_allowed
        if found_fallback:
            return fallback_allowed
        return None

    def _apply_clamp_constraints(
        self,
        intent: Intent,
        role: str,
        constraints: Sequence[Mapping[str, Any]],
        frozen_agent_attrs: Mapping[str, Mapping[str, Any]],
        frozen_public: Mapping[str, Any],
        frozen_balances_by_acc: Mapping[str, Mapping[str, int]],
        tick: int,
        logical_time: tuple[int, int, int],
        tick_facts: list[Fact] | None = None,
        extra_env: Mapping[str, Any] | None = None,
    ) -> Intent:
        """Declaratively clamp numeric intent payload fields for hard constraints with on_violation='clamp'."""
        if not constraints:
            return intent
        payload_copy: dict[str, Any] | None = None
        for c in constraints:
            if str(c.get("on_violation", "reject")).lower() != "clamp":
                continue
            field_name = c.get("field")
            if not isinstance(field_name, str) or not field_name:
                continue
            c_itypes = c.get("intent_types") or c.get("intents")
            if (
                isinstance(c_itypes, Sequence)
                and not isinstance(c_itypes, (str, bytes))
                and len(c_itypes) > 0
                and intent.intent_type not in c_itypes
            ):
                continue
            c_roles = c.get("roles")
            if (
                isinstance(c_roles, Sequence)
                and not isinstance(c_roles, (str, bytes))
                and len(c_roles) > 0
                and role not in c_roles
            ):
                continue
            cur_payload = payload_copy if payload_copy is not None else intent.payload
            if field_name not in cur_payload:
                continue
            orig_val = cur_payload[field_name]
            if isinstance(orig_val, bool) or not isinstance(orig_val, (int, float)):
                continue
            self_attrs = frozen_agent_attrs.get(intent.agent_id, {})
            env: dict[str, Any] = {
                "self": self_attrs,
                "agent": self_attrs,
                "public": frozen_public,
                "intent": cur_payload,
                "balances": frozen_balances_by_acc.get(intent.agent_id, {}),
                "tick": tick,
            }
            if extra_env:
                env.update(extra_env)
            new_val = orig_val
            min_expr = c.get("min_expr")
            max_expr = c.get("max_expr")
            lo_bound: Any = None
            hi_bound: Any = None
            if isinstance(min_expr, str) and min_expr.strip():
                lo_bound = self._expr_eval.evaluate(min_expr, env)
                if not isinstance(lo_bound, bool) and isinstance(lo_bound, (int, float)):
                    if new_val < lo_bound:
                        new_val = int(lo_bound) if isinstance(orig_val, int) else float(lo_bound)
            if isinstance(max_expr, str) and max_expr.strip():
                hi_bound = self._expr_eval.evaluate(max_expr, env)
                if not isinstance(hi_bound, bool) and isinstance(hi_bound, (int, float)):
                    if new_val > hi_bound:
                        new_val = int(hi_bound) if isinstance(orig_val, int) else float(hi_bound)
            if new_val != orig_val:
                if payload_copy is None:
                    payload_copy = copy.deepcopy(intent.payload)
                payload_copy[field_name] = new_val
                if tick_facts is not None:
                    cid = str(c.get("id") or c.get("name") or field_name)
                    tick_facts.append(
                        Fact(
                            fact_id=f"clamp:{tick}:{logical_time[2]}:{intent.intent_id}:{cid}:{field_name}",
                            schema="admit.clamped",
                            payload={
                                "constraint_id": cid,
                                "intent_id": intent.intent_id,
                                "agent_id": intent.agent_id,
                                "intent_type": intent.intent_type,
                                "field": field_name,
                                "original_value": orig_val,
                                "clamped_value": new_val,
                                "min_bound": lo_bound,
                                "max_bound": hi_bound,
                            },
                            logical_time=logical_time,
                        )
                    )
        if payload_copy is not None:
            return Intent(
                intent_id=intent.intent_id,
                agent_id=intent.agent_id,
                intent_type=intent.intent_type,
                payload=payload_copy,
                logical_time=intent.logical_time,
                institution_version=intent.institution_version,
                snapshot_tick=intent.snapshot_tick,
                logical_seq=intent.logical_seq,
            )
        return intent

    def _validate_intent_schema_and_hard_constraints(
        self,
        intent: Intent,
        role: str,
        frozen_agent_attrs: Mapping[str, Mapping[str, Any]],
        frozen_public: Mapping[str, Any],
        frozen_balances_by_acc: Mapping[str, Mapping[str, int]],
        tick: int,
        allowed_decision_ids: frozenset[str] | None = None,
    ) -> str | None:
        """Enforce decision.allowed_intents, intents[type].allowed_roles/fields/preconditions, and constraints.hard."""
        # 1. Decision-level allowed_intents enforcement (P0-05)
        dec_allowed = self._allowed_intents_from_decisions(role, allowed_decision_ids=allowed_decision_ids)
        if dec_allowed is not None and intent.intent_type not in dec_allowed:
            return f"intent_not_allowed_for_decision:{role}:{intent.intent_type}"

        intent_spec = self._lookup_intent_spec(intent.intent_type)
        if intent_spec is not None:
            allowed_roles = intent_spec.get("allowed_roles") or intent_spec.get("roles")
            if (
                isinstance(allowed_roles, Sequence)
                and not isinstance(allowed_roles, (str, bytes))
                and len(allowed_roles) > 0
                and role not in allowed_roles
            ):
                return f"role_not_allowed:{role}:{intent.intent_type}"

            fields_spec = intent_spec.get("fields")
            if isinstance(fields_spec, Mapping):
                for fname, fspec in sorted(fields_spec.items()):
                    if not isinstance(fspec, Mapping):
                        continue
                    present = fname in intent.payload and intent.payload[fname] is not None
                    if fspec.get("required") is True and not present:
                        return f"missing_required_field:{fname}"
                    if not present:
                        continue
                    val = intent.payload[fname]
                    ftype = str(fspec.get("type", "")).lower()
                    if ftype in ("int", "fixed", "bp", "count"):
                        if isinstance(val, bool) or not isinstance(val, int):
                            return f"field_type_mismatch:{fname}:expected_{ftype}"
                    elif ftype == "bool":
                        if not isinstance(val, bool):
                            return f"field_type_mismatch:{fname}:expected_bool"
                    elif ftype == "str":
                        if not isinstance(val, str):
                            return f"field_type_mismatch:{fname}:expected_str"
                    elif ftype == "array":
                        if not isinstance(val, (list, tuple)):
                            return f"field_type_mismatch:{fname}:expected_array"
                    elif ftype == "object":
                        if not isinstance(val, Mapping):
                            return f"field_type_mismatch:{fname}:expected_object"

                    fmin = fspec.get("min", fspec.get("min_value"))
                    if (
                        fmin is not None
                        and isinstance(val, (int, float))
                        and not isinstance(val, bool)
                        and val < fmin
                    ):
                        return f"field_below_min:{fname}:{val}<{fmin}"

                    fmax = fspec.get("max", fspec.get("max_value"))
                    if (
                        fmax is not None
                        and isinstance(val, (int, float))
                        and not isinstance(val, bool)
                        and val > fmax
                    ):
                        return f"field_above_max:{fname}:{val}>{fmax}"

                    fenum = fspec.get("enum")
                    if (
                        isinstance(fenum, Sequence)
                        and not isinstance(fenum, (str, bytes))
                        and len(fenum) > 0
                        and val not in fenum
                    ):
                        return f"field_invalid_enum:{fname}:{val}"

            # 2. Intent-level preconditions (SafeExpr) enforcement (P0-05)
            raw_preconds = intent_spec.get("preconditions")
            if isinstance(raw_preconds, str) and raw_preconds.strip():
                precond_list: Sequence[Any] = (raw_preconds,)
            elif isinstance(raw_preconds, Sequence) and not isinstance(
                raw_preconds, (str, bytes)
            ):
                precond_list = raw_preconds
            else:
                precond_list = ()
            if precond_list:
                self_attrs = frozen_agent_attrs.get(intent.agent_id, {})
                pre_env = {
                    "self": self_attrs,
                    "agent": self_attrs,
                    "public": frozen_public,
                    "balances": frozen_balances_by_acc.get(intent.agent_id, {}),
                    "intent": intent.payload,
                    "tick": tick,
                }
                for pexpr in precond_list:
                    if isinstance(pexpr, str) and pexpr.strip():
                        try:
                            ok = bool(self._expr_eval.evaluate(pexpr, pre_env))
                        except SafeExprError as exc:
                            return f"precondition_failed:{pexpr}:{exc}"
                        if not ok:
                            return f"precondition_failed:{pexpr}"

        # Enforce global hard constraints (constraints.hard) before Phase 4
        hard_constraints = self._extract_hard_constraints()
        if hard_constraints:
            self_attrs = frozen_agent_attrs.get(intent.agent_id, {})
            global_env = {
                "self": self_attrs,
                "agent": self_attrs,
                "public": frozen_public,
                "intent": intent.payload,
                "balances": frozen_balances_by_acc.get(intent.agent_id, {}),
                "tick": tick,
            }
            for c in hard_constraints:
                # Institution-scoped hard constraints are evaluated per-institution below
                if c.get("institution"):
                    continue
                if str(c.get("on_violation", "reject")).lower() == "clamp" and c.get("field"):
                    continue
                c_itypes = c.get("intent_types") or c.get("intents")
                if (
                    isinstance(c_itypes, Sequence)
                    and not isinstance(c_itypes, (str, bytes))
                    and len(c_itypes) > 0
                    and intent.intent_type not in c_itypes
                ):
                    continue
                c_roles = c.get("roles")
                if (
                    isinstance(c_roles, Sequence)
                    and not isinstance(c_roles, (str, bytes))
                    and len(c_roles) > 0
                    and role not in c_roles
                ):
                    continue
                cexpr = c.get("expr") or c.get("condition") or c.get("predicate")
                if isinstance(cexpr, str) and cexpr.strip():
                    cid = str(c.get("id") or c.get("name") or cexpr)
                    try:
                        ok = bool(self._expr_eval.evaluate(cexpr, global_env))
                    except SafeExprError as exc:
                        return f"hard_constraint_eval_error({cid}): {exc}"
                    if not ok:
                        return f"hard_constraint_failed:{cid}"

        return None

    def _admit_intents(
        self,
        canonical_intents: Sequence[Intent],
        *,
        tick: int,
        ordered_insts: Sequence[_InstitutionRuntime],
        agent_roles: Mapping[str, str],
        frozen_agent_attrs: Mapping[str, Mapping[str, Any]],
        frozen_public: Mapping[str, Any],
        frozen_balances_by_acc: Mapping[str, Mapping[str, int]],
        bound_versions: Mapping[tuple[str, str], int] | None = None,
        tick_facts: list[Fact] | None = None,
        logical_time: tuple[int, int, int] | None = None,
        allowed_decision_ids: frozenset[str] | None = None,
        stage_inst_ids: frozenset[str] | None = None,
    ) -> tuple[dict[str, list[Intent]], list[Outcome]]:
        """Phase 3 admission monitor: clamp, schema, global hard constraints, version binding, gates."""
        clamp_lt = logical_time if logical_time is not None else (tick, 3, 0)
        admitted_by_inst: dict[str, list[Intent]] = {
            iid: [] for iid in self._institutions
        }
        rejected_outcomes: list[Outcome] = []
        global_clamp_constraints: list[Mapping[str, Any]] = []
        inst_hard_constraints: dict[str, list[Mapping[str, Any]]] = {}
        for c in self._extract_hard_constraints():
            ci = c.get("institution")
            if ci:
                inst_hard_constraints.setdefault(str(ci), []).append(c)
            elif str(c.get("on_violation", "reject")).lower() == "clamp" and c.get("field"):
                global_clamp_constraints.append(c)

        candidate_insts = (
            [inst for inst in ordered_insts if inst.institution_id in stage_inst_ids]
            if stage_inst_ids is not None
            else list(ordered_insts)
        )

        for intent in canonical_intents:
            role = agent_roles.get(intent.agent_id, "")
            # Apply declarative global on_violation="clamp" bounds BEFORE validation
            if global_clamp_constraints:
                intent = self._apply_clamp_constraints(
                    intent=intent,
                    role=role,
                    constraints=global_clamp_constraints,
                    frozen_agent_attrs=frozen_agent_attrs,
                    frozen_public=frozen_public,
                    frozen_balances_by_acc=frozen_balances_by_acc,
                    tick=tick,
                    logical_time=clamp_lt,
                    tick_facts=tick_facts,
                )
            schema_err = self._validate_intent_schema_and_hard_constraints(
                intent=intent,
                role=role,
                frozen_agent_attrs=frozen_agent_attrs,
                frozen_public=frozen_public,
                frozen_balances_by_acc=frozen_balances_by_acc,
                tick=tick,
                allowed_decision_ids=allowed_decision_ids,
            )
            if schema_err is not None:
                rejected_outcomes.append(
                    Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status="REJECTED",
                        filled_qty=0,
                        details={"reason": schema_err},
                    )
                )
                continue

            matched_insts = [
                inst
                for inst in candidate_insts
                if "*" in inst.input_intents or intent.intent_type in inst.input_intents
            ]
            if not matched_insts:
                continue

            for inst in matched_insts:
                inst_intent = intent
                local_cs = inst_hard_constraints.get(inst.institution_id, ())
                local_clamps = [
                    c for c in local_cs
                    if str(c.get("on_violation", "reject")).lower() == "clamp" and c.get("field")
                ]
                if local_clamps:
                    inst_intent = self._apply_clamp_constraints(
                        intent=inst_intent,
                        role=role,
                        constraints=local_clamps,
                        frozen_agent_attrs=frozen_agent_attrs,
                        frozen_public=frozen_public,
                        frozen_balances_by_acc=frozen_balances_by_acc,
                        tick=tick,
                        logical_time=clamp_lt,
                        tick_facts=tick_facts,
                        extra_env={"params": inst.params},
                    )
                # Per-institution version binding (validated even when len(matched_insts) > 1!)
                bound_ver = (
                    bound_versions.get(
                        (intent.intent_id, inst.institution_id),
                        inst_intent.institution_version,
                    )
                    if bound_versions is not None
                    else inst_intent.institution_version
                )
                bound = BoundIntent(
                    intent=inst_intent,
                    institution_id=inst.institution_id,
                    institution_version=bound_ver,
                )
                if bound.institution_version != inst.version:
                    rejected_outcomes.append(
                        Outcome(
                            intent_id=inst_intent.intent_id,
                            agent_id=inst_intent.agent_id,
                            status="REJECTED",
                            filled_qty=0,
                            details={
                                "institution_id": inst.institution_id,
                                "reason": (
                                    f"institution_version_mismatch:"
                                    f"{bound.institution_version}!={inst.version}"
                                ),
                            },
                        )
                    )
                    continue

                # Evaluate institution-local hard constraints & admit gates
                self_attrs = frozen_agent_attrs.get(inst_intent.agent_id, {})
                gate_env = {
                    "self": self_attrs,
                    "agent": self_attrs,
                    "public": frozen_public,
                    "intent": inst_intent.payload,
                    "balances": frozen_balances_by_acc.get(inst_intent.agent_id, {}),
                    "params": inst.params,
                    "tick": tick,
                }
                gate_failed: str | None = None
                for c in local_cs:
                    if str(c.get("on_violation", "reject")).lower() == "clamp" and c.get("field"):
                        continue
                    cexpr = c.get("expr") or c.get("condition") or c.get("predicate")
                    if isinstance(cexpr, str) and cexpr.strip():
                        cid = str(c.get("id") or c.get("name") or cexpr)
                        try:
                            passed = bool(self._expr_eval.evaluate(cexpr, gate_env))
                        except SafeExprError as exc:
                            gate_failed = f"hard_constraint_eval_error({cid}): {exc}"
                            break
                        if not passed:
                            gate_failed = f"hard_constraint_failed:{cid}"
                            break

                if gate_failed is None:
                    for gate_expr in inst.admit_gates:
                        try:
                            passed = bool(self._expr_eval.evaluate(gate_expr, gate_env))
                        except SafeExprError as exc:
                            passed = False
                            gate_failed = f"gate_eval_error({gate_expr}): {exc}"
                            break
                        if not passed:
                            gate_failed = f"gate_failed:{gate_expr}"
                            break

                if gate_failed is not None:
                    rejected_outcomes.append(
                        Outcome(
                            intent_id=inst_intent.intent_id,
                            agent_id=inst_intent.agent_id,
                            status="REJECTED",
                            filled_qty=0,
                            details={
                                "institution_id": inst.institution_id,
                                "reason": gate_failed,
                            },
                        )
                    )
                else:
                    admitted_by_inst[inst.institution_id].append(inst_intent)

        return admitted_by_inst, rejected_outcomes

    @staticmethod
    def _spec_uses_k7(spec: Any) -> bool:
        """Recursively check whether a kernel/combinator specification invokes K7 (std.vote.collective@1)."""
        if isinstance(spec, str):
            return spec in ("std.vote.collective@1", "K7")
        if isinstance(spec, BoundKernel):
            props = spec.kernel.properties() if callable(spec.kernel.properties) else spec.kernel.properties
            return props.kernel_id == "std.vote.collective@1"
        if isinstance(spec, ResolutionKernel):
            props = spec.properties() if callable(spec.properties) else spec.properties
            return props.kernel_id == "std.vote.collective@1"
        if isinstance(spec, SequentialCombinator):
            return any(ReferenceEngine._spec_uses_k7(s) for s in spec.steps)
        if isinstance(spec, ParallelCombinator):
            return any(ReferenceEngine._spec_uses_k7(b) for b in spec.branches)
        if isinstance(spec, (GroupByCombinator, BoundedFixpointCombinator)):
            return ReferenceEngine._spec_uses_k7(spec.inner)
        if isinstance(spec, Mapping):
            for key in ("kernel", "kernel_id", "combinator", "combinator_spec", "inner", "body", "left", "right"):
                if key in spec and ReferenceEngine._spec_uses_k7(spec[key]):
                    return True
            for list_key in ("steps", "stages", "branches"):
                vals = spec.get(list_key)
                if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                    if any(ReferenceEngine._spec_uses_k7(item) for item in vals):
                        return True
        return False

    @classmethod
    def _institution_allows_enact(cls, inst: _InstitutionRuntime) -> bool:
        """Return True iff ``inst`` is authorized to emit ``Enact`` rule-upgrade mutations."""
        if inst.enacts_rule or bool(inst.raw_spec.get("enact_hook")):
            return True
        for cap_key in ("capabilities", "declared_effects", "effects", "effect_cap"):
            vals = inst.raw_spec.get(cap_key)
            if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                for v in vals:
                    s = str(v)
                    if s in ("RULE_CHANGE", "enacts_rule") or s.startswith("EnactCapability"):
                        return True
        return cls._spec_uses_k7(inst.kernel_spec)

    # ------------------------------------------------------------------
    # 7-Phase Deterministic Tick Execution (Full-Tick Atomic Transaction)
    # ------------------------------------------------------------------

    def step_tick(
        self,
        tick: int | None = None,
        *,
        agent_visit_order: Sequence[str] | None = None,
    ) -> SemanticSnapshot:
        """Execute one complete 7-phase deterministic logical tick atomically (P0-02).

        Any exception raised anywhere in Phases 0-6 rolls back 100% of engine state
        (ledger, agent_attrs, public_state, extra_records, institutions, pending
        enactments, event_queue, funnel, facts, merkle, metrics, oracle_tape, _next_tick).
        """
        t = self._next_tick if tick is None else int(tick)
        tx_state = self._capture_tx_state()
        try:
            if self.save_fork_states and t not in self._pre_tick_states:
                self._pre_tick_states[t] = self._capture_fork_state()
            return self._execute_tick_phases(t, agent_visit_order=agent_visit_order)
        except Exception:
            self._restore_tx_state(tx_state)
            raise

    def _execute_tick_phases(
        self,
        t: int,
        *,
        agent_visit_order: Sequence[str] | None = None,
    ) -> SemanticSnapshot:
        clock_stages = (self._world_spec.get("clock") or {}).get("stages")
        if isinstance(clock_stages, Sequence) and not isinstance(clock_stages, (str, bytes)) and len(clock_stages) > 0:
            return self._execute_staged_tick_phases(
                t,
                clock_stages,
                agent_visit_order=agent_visit_order,
            )

        tick_facts: list[Fact] = []
        tick_outcomes: list[Outcome] = []
        tick_postings: list[JournalEntry] = []
        tick_mutations: list[Mutation] = []

        # ==============================================================
        # Phase 0: ACTIVATE (pending Enactments & exogenous events)
        # ==============================================================
        now_p0 = SuperdenseTime(t, 0, 0)
        remaining_enactments: list[_PendingEnactment] = []
        for en in self._pending_enactments:
            if en.effective_time <= now_p0:
                inst = self._institutions.get(en.institution_id)
                if inst is not None:
                    inst.version = (
                        en.new_version
                        if en.new_version is not None
                        else inst.version + 1
                    )
                    if "params" in en.patch and isinstance(en.patch["params"], Mapping):
                        inst.params.update(copy.deepcopy(dict(en.patch["params"])))
                    if "kernel" in en.patch:
                        inst.kernel_spec = copy.deepcopy(en.patch["kernel"])
                    for k, v in en.patch.items():
                        if k not in ("params", "kernel", "version"):
                            inst.params[k] = copy.deepcopy(v)
                    tick_facts.append(
                        Fact(
                            fact_id=f"enact:{t}:{inst.institution_id}:v{inst.version}",
                            schema="rule_enacted",
                            payload={
                                "institution_id": inst.institution_id,
                                "version": inst.version,
                                "patch": copy.deepcopy(en.patch),
                            },
                            logical_time=now_p0.as_tuple(),
                        )
                    )
            else:
                remaining_enactments.append(en)
        self._pending_enactments = remaining_enactments

        due_p0 = self._event_queue.pop_tick_phase(t, 0)
        for ev in due_p0:
            self._handle_exogenous_event(ev, now_p0, tick_facts)

        # ==============================================================
        # Phase 1: OBSERVE (freeze X_{t-1}, ExposureFunnel, role views)
        # ==============================================================
        now_p1 = SuperdenseTime(t, 1, 0)
        frozen_public = copy.deepcopy(self._public_state)
        frozen_agent_attrs = {
            aid: copy.deepcopy(self._agent_attrs[aid])
            for aid in self._agent_ids
            if aid not in self._retired_agents
        }
        frozen_balances_by_acc = self._ledger.all_balances_by_account()
        active_agent_ids = [
            aid for aid in self._agent_ids if aid not in self._retired_agents
        ]
        canonical_index = {aid: idx for idx, aid in enumerate(active_agent_ids)}

        # Refresh any EPHEMERAL_TICK dynamic rank layers
        agent_roles = {
            aid: str(frozen_agent_attrs[aid].get("role", "citizen"))
            for aid in active_agent_ids
        }
        for lid, lspec in sorted(self._layer_specs.items()):
            existing_layer = self._layers.get(lid)
            if (
                existing_layer is not None
                and existing_layer.storage_mode == GraphStorageMode.EPHEMERAL_TICK
                and t > 0
            ):
                self._layers[lid] = generate_multiplex_layer(
                    lspec, active_agent_ids, agent_roles, self.rng, tick=t
                )

        # Collect any Phase-1 scheduled message events + staged messages
        due_p1 = self._event_queue.pop_tick_phase(t, 1)
        outgoing_msgs: list[FunnelMessage] = list(self._staged_messages)
        self._staged_messages.clear()
        for ev in due_p1:
            if ev.topic in ("message", "broadcast"):
                outgoing_msgs.append(self._event_to_funnel_msg(ev, t))
            else:
                self._handle_exogenous_event(ev, now_p1, tick_facts)

        funnel_layers: dict[str, Any] = {}
        for lid, lyr in self._layers.items():
            ov = self._graph_overlays.get(lid)
            if ov is not None and _has_active_graph_overlay(ov):
                funnel_layers[lid] = _OverlayLayerAdapter(
                    lyr, ov.frozen_view(), active_agent_ids
                )
            else:
                funnel_layers[lid] = lyr

        funnel_res = self._funnel.step(
            tick=t,
            layers=funnel_layers,
            agent_ids=active_agent_ids,
            agent_attrs=frozen_agent_attrs,
            outgoing_messages=outgoing_msgs,
            rng=self.rng,
        )

        # Physical visit order (default canonical; can be permuted to test Theorem 1!)
        visit_order = (
            [aid for aid in agent_visit_order if aid in frozen_agent_attrs]
            if agent_visit_order is not None
            else active_agent_ids
        )

        # Precompute frozen graph views once per tick ONLY for layers explicitly declared on role views
        obs_graph_views: dict[str, FrozenGraphView] | None = None
        if self._graph_overlays or self._layers:
            unique_roles = {agent_roles[aid] for aid in visit_order}
            needed_obs_layers: set[str] = set()
            available_layers = set(self._graph_overlays.keys()) | set(self._layers.keys())
            for rname in unique_roles:
                rspec = self._lookup_role_observation_spec(rname)
                if rspec is not None and (
                    bool(rspec.get("include_graph_stats", False))
                    or bool(rspec.get("neighbor_fields"))
                    or bool(rspec.get("visible_neighbor_fields"))
                ):
                    decl_layers = rspec.get("layers")
                    if (
                        isinstance(decl_layers, Sequence)
                        and not isinstance(decl_layers, (str, bytes))
                        and decl_layers
                    ):
                        for lid in decl_layers:
                            lid_s = str(lid)
                            if lid_s in available_layers:
                                needed_obs_layers.add(lid_s)
            if needed_obs_layers:
                obs_graph_views = {}
                for lid in sorted(needed_obs_layers):
                    if lid in self._graph_overlays:
                        obs_graph_views[lid] = self._graph_overlays[lid].frozen_view()
                    elif lid in self._layers:
                        obs_graph_views[lid] = GraphOverlay(
                            layer_id=lid,
                            node_ids=active_agent_ids,
                            base_layer=self._layers[lid],
                        ).frozen_view()

        observations: dict[str, dict[str, Any]] = {}
        for aid in visit_order:
            role = agent_roles[aid]
            observations[aid] = self._build_observation(
                agent_id=aid,
                role=role,
                tick=t,
                frozen_public=frozen_public,
                frozen_agent_attrs=frozen_agent_attrs,
                frozen_balances_by_acc=frozen_balances_by_acc,
                inbox=funnel_res.inbox_by_agent.get(aid, []),
                frozen_graph_views=obs_graph_views,
            )

        # ==============================================================
        # Phase 2: DECIDE (PolicyProtocol / ReplayTape -> typed Intents)
        # ==============================================================
        now_p2 = SuperdenseTime(t, 2, 0)
        due_p2 = self._event_queue.pop_tick_phase(t, 2)
        for ev in due_p2:
            self._handle_exogenous_event(ev, now_p2, tick_facts)

        ordered_insts = self._ordered_institutions()
        raw_intents: list[Intent] = []
        tick_intents_by_agent: dict[str, Intent] = {}
        bound_versions: dict[tuple[str, str], int] = {}
        pre_memory = self._behavior_memory.clone()
        declarative_decisions: dict[
            str, tuple[DeclarativeBehaviorPolicy, DecisionProposal, dict[str, Any], str]
        ] = {}
        replayed_decisions: dict[str, str] = {}

        for aid in visit_order:
            role = agent_roles[aid]
            obs = observations[aid]
            action_space = self._action_space_for_role(role)
            policy = self._select_policy(aid, role)
            dec_id = make_decision_id(aid, now_p2.as_tuple())

            if isinstance(policy, DeclarativeBehaviorPolicy):
                proposal = policy.evaluate(
                    agent_id=aid,
                    observation=copy.deepcopy(obs),
                    memory=pre_memory,
                    rng=self.rng,
                    logical_time=now_p2.as_tuple(),
                )
                intent_type = proposal.intent_type
                payload = unfreeze_value(proposal.payload)
                action_dist = dict(proposal.action_distribution)
                declarative_decisions[aid] = (policy, proposal, obs, dec_id)

                if not self.oracle_tape.has(dec_id):
                    self.oracle_tape.record(
                        OracleDecisionRecord(
                            decision_id=dec_id,
                            agent_id=aid,
                            logical_time=now_p2.as_tuple(),
                            observation_digest=compute_observation_digest(obs),
                            policy_digest=policy.parameter_digest,
                            model_revision="behavior_algebra_v11",
                            routing_mode=proposal.attribution.routing_mode,
                            action_distribution={
                                str(k): float(v) for k, v in sorted((action_dist or {}).items())
                            },
                            selected_action=str(intent_type),
                            action_payload=copy.deepcopy(dict(payload or {})),
                            selected_action_id=proposal.selected_action_id,
                            decision_spec_id=policy.decision_id,
                            attribution=proposal.attribution.to_dict(),
                            proposed_memory_deltas=[
                                d.to_dict() for d in proposal.proposed_memory_deltas
                            ],
                        )
                    )
            else:
                intent_type, payload, action_dist = policy.decide(
                    agent_id=aid,
                    role=role,
                    observation=copy.deepcopy(obs),
                    action_space=copy.deepcopy(action_space),
                    rng=self.rng,
                    logical_time=now_p2.as_tuple(),
                )

                # Record decision onto OracleTape if not already recorded by policy
                if not self.oracle_tape.has(dec_id):
                    rec_selected_action_id: str | None = None
                    rec_decision_spec_id: str | None = None
                    rec_attribution: dict[str, Any] | None = None
                    rec_proposed_deltas: list[dict[str, Any]] | None = None
                    rec_policy_digest = str(getattr(policy, "policy_digest", type(policy).__name__))
                    rec_model_rev = str(getattr(policy, "model_revision", "policy_v1"))
                    rec_routing_mode = str(
                        getattr(policy, "routing_mode", self.execution_policy.oracle_mode)
                    )
                    if self._replay_source_tape is not None and isinstance(policy, ReplayTapePolicy):
                        replayed_decisions[aid] = dec_id
                        src_rec = self._replay_source_tape.lookup(dec_id, expected_obs_digest=None)
                        rec_selected_action_id = src_rec.selected_action_id
                        rec_decision_spec_id = src_rec.decision_spec_id
                        rec_attribution = copy.deepcopy(src_rec.attribution)
                        rec_proposed_deltas = copy.deepcopy(src_rec.proposed_memory_deltas)
                        if src_rec.selected_action_id is not None or src_rec.decision_spec_id is not None:
                            rec_policy_digest = src_rec.policy_digest
                            rec_model_rev = src_rec.model_revision
                            rec_routing_mode = src_rec.routing_mode

                    self.oracle_tape.record(
                        OracleDecisionRecord(
                            decision_id=dec_id,
                            agent_id=aid,
                            logical_time=now_p2.as_tuple(),
                            observation_digest=compute_observation_digest(obs),
                            policy_digest=rec_policy_digest,
                            model_revision=rec_model_rev,
                            routing_mode=rec_routing_mode,
                            action_distribution={
                                str(k): float(v) for k, v in sorted((action_dist or {}).items())
                            },
                            selected_action=str(intent_type),
                            action_payload=copy.deepcopy(dict(payload or {})),
                            selected_action_id=rec_selected_action_id,
                            decision_spec_id=rec_decision_spec_id,
                            attribution=rec_attribution,
                            proposed_memory_deltas=rec_proposed_deltas,
                        )
                    )

            payload_dict = copy.deepcopy(dict(payload or {}))
            explicit_ver = payload_dict.get("_institution_version")
            obs_inst_vers = obs.get("institution_versions", {})
            intent_id = f"int:{t}:{aid}:{intent_type}"

            target_version = 1
            first_bound = False
            for inst in ordered_insts:
                if "*" in inst.input_intents or intent_type in inst.input_intents:
                    ver = (
                        int(explicit_ver)
                        if explicit_ver is not None
                        else int(obs_inst_vers.get(inst.institution_id, inst.version))
                    )
                    bound_versions[(intent_id, inst.institution_id)] = ver
                    if not first_bound:
                        target_version = ver
                        first_bound = True

            intent_obj = Intent(
                intent_id=intent_id,
                agent_id=aid,
                intent_type=str(intent_type),
                payload=payload_dict,
                logical_time=now_p2.as_tuple(),
                institution_version=max(1, target_version),
                snapshot_tick=max(0, t - 1),
                logical_seq=canonical_index[aid],
            )
            raw_intents.append(intent_obj)
            tick_intents_by_agent[aid] = intent_obj

        # ==============================================================
        # Phase 3: ADMIT (canonical sort, schema, hard constraints, version bind, gates)
        # ==============================================================
        now_p3 = SuperdenseTime(t, 3, 0)
        due_p3 = self._event_queue.pop_tick_phase(t, 3)
        for ev in due_p3:
            self._handle_exogenous_event(ev, now_p3, tick_facts)

        # Canonicalize intents strictly by logical key (destroys physical visit order!)
        canonical_intents = sorted(
            raw_intents,
            key=lambda u: (u.logical_time, u.logical_seq, u.intent_id),
        )

        admitted_by_inst, rejected_outcomes = self._admit_intents(
            canonical_intents,
            tick=t,
            ordered_insts=ordered_insts,
            agent_roles=agent_roles,
            frozen_agent_attrs=frozen_agent_attrs,
            frozen_public=frozen_public,
            frozen_balances_by_acc=frozen_balances_by_acc,
            bound_versions=bound_versions,
            tick_facts=tick_facts,
            logical_time=now_p3.as_tuple(),
        )
        tick_outcomes.extend(rejected_outcomes)

        # ==============================================================
        # Phase 4: RESOLVE (pure Kernels, Combinators & Reference Monitor — P0-03/P1-02)
        # ==============================================================
        now_p4 = SuperdenseTime(t, 4, 0)
        due_p4 = self._event_queue.pop_tick_phase(t, 4)
        if due_p4:
            for ev in due_p4:
                self._handle_exogenous_event(ev, now_p4, tick_facts)
            # Reflect Phase 4 event patches into working_view inputs
            frozen_public = copy.deepcopy(self._public_state)
            frozen_agent_attrs = {
                aid: copy.deepcopy(self._agent_attrs[aid])
                for aid in active_agent_ids
                if aid in self._agent_attrs
            }

        ordered_insts = self._ordered_institutions()

        view_extra: dict[str, Any] = copy.deepcopy(self._extra_records)
        view_extra["layers"] = {
            lid: lyr.digest() for lid, lyr in sorted(self._layers.items())
        }
        graph_views: dict[str, FrozenGraphView] = {}
        for lid in sorted(set(self._layers.keys()) | set(self._graph_overlays.keys())):
            if lid in self._graph_overlays:
                graph_views[lid] = self._graph_overlays[lid].frozen_view()
            elif lid in self._layers:
                graph_views[lid] = GraphOverlay(
                    layer_id=lid,
                    node_ids=active_agent_ids,
                    base_layer=self._layers[lid],
                ).frozen_view()
        view_extra["graph_views"] = graph_views
        working_view = FrozenView(
            tick=t,
            public_state=frozen_public,
            agent_attrs=frozen_agent_attrs,
            ledger_balances=frozen_balances_by_acc,
            institution_params={
                ins.institution_id: copy.deepcopy(ins.params) for ins in ordered_insts
            },
            extra=view_extra,
        )

        plans: list[tuple[_InstitutionRuntime, ResolutionPlan]] = []
        planned_events: list[ScheduledEvent] = []

        for inst in ordered_insts:
            inst_intents = tuple(admitted_by_inst.get(inst.institution_id, ()))
            kernel_obj = self._resolve_kernel_object(inst.kernel_spec)

            # Build explicit ResourceEnvelope from institution resource_scope (P0-03)
            # None == explicitly unrestricted; empty frozenset() == deny-all!
            allowed_assets_set: set[str] = set()
            allowed_accounts_set: set[str] = set()
            budgets: dict[str, int] = {}
            for scope_item in inst.resource_scope:
                mapped_asset = self._resource_to_asset.get(scope_item)
                if mapped_asset is not None:
                    allowed_assets_set.add(mapped_asset)
                if scope_item in self._ledger._asset_kinds:
                    allowed_assets_set.add(scope_item)
                else:
                    allowed_accounts_set.add(scope_item)
                    for asset_name in sorted(self._ledger._balances):
                        if scope_item in self._ledger._balances[asset_name]:
                            allowed_assets_set.add(asset_name)
                            bal = working_view.balance_of(scope_item, asset_name, 0)
                            budgets[scope_item] = bal
                            budgets[f"{scope_item}:{asset_name}"] = bal
            if allowed_accounts_set:
                allowed_accounts_set.update(self._ledger.system_accounts)
                allowed_accounts_set.update(active_agent_ids)
                for p_acct_key in (
                    "reserve_account",
                    "pot_account",
                    "escrow_account",
                    "seller_account",
                    "buyer_account",
                    "fund_account",
                    "treasury_account",
                ):
                    val_acct = inst.params.get(p_acct_key)
                    if isinstance(val_acct, str) and val_acct:
                        allowed_accounts_set.add(val_acct)
                comb_raw = inst.raw_spec.get("combinator")
                if isinstance(comb_raw, Mapping):
                    for step in comb_raw.get("steps", ()):
                        if isinstance(step, Mapping) and isinstance(step.get("params"), Mapping):
                            for p_acct_key in (
                                "reserve_account",
                                "pot_account",
                                "escrow_account",
                                "seller_account",
                                "buyer_account",
                                "fund_account",
                                "treasury_account",
                            ):
                                val_acct = step["params"].get(p_acct_key)
                                if isinstance(val_acct, str) and val_acct:
                                    allowed_accounts_set.add(val_acct)

            kernel_props = kernel_obj.properties()
            is_non_ledger_k11 = (
                kernel_props.kernel_id == "std.network.rewire@1"
                or _uses_non_ledger_k11(inst.raw_spec)
            )
            explicit_allowed_accounts = inst.raw_spec.get("allowed_accounts")
            if isinstance(explicit_allowed_accounts, Sequence) and not isinstance(
                explicit_allowed_accounts, (str, bytes)
            ):
                env_accounts: frozenset[str] | None = frozenset(
                    str(a) for a in explicit_allowed_accounts
                )
            elif inst.has_explicit_resource_scope and not inst.resource_scope:
                # Non-ledger K11 graph institutions (and pure K8+K11 combinators) declare
                # resource_scope=[] to indicate zero ledger asset access (allowed_assets=frozenset());
                # without an explicit allowed_accounts restriction, graph endpoints stay unrestricted (None).
                env_accounts = None if is_non_ledger_k11 else frozenset()
            elif allowed_accounts_set:
                env_accounts = frozenset(allowed_accounts_set)
            else:
                env_accounts = None

            explicit_budgets = inst.raw_spec.get("budgets")
            if isinstance(explicit_budgets, Mapping):
                for bk, bv in explicit_budgets.items():
                    bval = int(bv)
                    if str(bk) in budgets:
                        budgets[str(bk)] = min(budgets[str(bk)], bval)
                    else:
                        budgets[str(bk)] = bval

            env_assets: frozenset[str] | None = (
                frozenset(allowed_assets_set)
                if inst.has_explicit_resource_scope
                else None
            )
            envelope = ResourceEnvelope(
                allowed_assets=env_assets,
                allowed_accounts=env_accounts,
                budgets=budgets,
            )

            inst_view = working_view.with_updates(
                institution_params=copy.deepcopy(inst.params)
            )
            plan = kernel_obj.resolve(
                view=inst_view,
                intents=inst_intents,
                resources=envelope,
                params=copy.deepcopy(inst.params),
                rng=self.rng,
            )

            # Reference Monitor (P0-03): UNCONDITIONAL capability & authorization verification BEFORE applying plan!
            monitor_violations: list[str] = []
            if not plan.certificate.valid:
                monitor_violations.append(
                    f"invalid_certificate:{inst.institution_id}:{plan.certificate.kernel_id}"
                )

            granted_assets: set[str] | None = None
            if inst.granted_resources is not None:
                granted_assets = {
                    self._resource_to_asset.get(r, r) for r in inst.granted_resources
                } | set(inst.granted_resources)

            net_delta_acct_asset: dict[tuple[str, str], int] = {}
            for entry in plan.postings:
                if not envelope.allows_asset(entry.asset):
                    monitor_violations.append(
                        f"unauthorized_posting_asset:{inst.institution_id}:{entry.entry_id}:{entry.asset}"
                    )
                if granted_assets is not None and entry.asset not in granted_assets:
                    monitor_violations.append(
                        f"unauthorized_posting_granted_resources:{inst.institution_id}:{entry.entry_id}:{entry.asset}"
                    )
                leg_sum = 0
                for leg in entry.legs:
                    leg_sum += leg.delta
                    if not envelope.allows_account(leg.account):
                        monitor_violations.append(
                            f"unauthorized_posting_account:{inst.institution_id}:{entry.entry_id}:{leg.account}"
                        )
                    aa_key = (leg.account, entry.asset)
                    net_delta_acct_asset[aa_key] = net_delta_acct_asset.get(aa_key, 0) + leg.delta
                if leg_sum != 0:
                    monitor_violations.append(
                        f"unbalanced_plan_posting:{inst.institution_id}:{entry.entry_id}:{leg_sum}"
                    )

            # Verify net debits against envelope.budgets
            if envelope.budgets:
                for (acct, asset), net_delta in sorted(net_delta_acct_asset.items()):
                    net_debit = max(0, -net_delta)
                    if net_debit <= 0:
                        continue
                    acct_asset_key = f"{acct}:{asset}"
                    if acct_asset_key in envelope.budgets:
                        limit = envelope.budgets[acct_asset_key]
                        if net_debit > limit:
                            monitor_violations.append(
                                f"unauthorized_budget_exceeded:{inst.institution_id}:{acct_asset_key}:{net_debit}>{limit}"
                            )
                    elif acct in envelope.budgets:
                        limit = envelope.budgets[acct]
                        if net_debit > limit:
                            monitor_violations.append(
                                f"unauthorized_budget_exceeded:{inst.institution_id}:{acct}:{net_debit}>{limit}"
                            )

            # Verify Enact mutations AND any mutation targeting institution/rule require RULE_CHANGE authorization
            for mut in plan.mutations:
                if mut.op == "Enact" and not self._institution_allows_enact(inst):
                    monitor_violations.append(
                        f"unauthorized_enact_mutation:{inst.institution_id}:{mut.target_id}"
                    )
                elif (
                    mut.op != "Enact"
                    and mut.target_kind in ("institution", "rule")
                    and not self._institution_allows_enact(inst)
                ):
                    monitor_violations.append(
                        f"unauthorized_institution_mutation:{inst.institution_id}:{mut.op}:{mut.target_kind}:{mut.target_id}"
                    )

            if monitor_violations:
                self._invariant_violations.extend(monitor_violations)
                # CRITICAL (P0-03): Authorization violations are UNCONDITIONAL — NEVER bypass when fail_fast_invariants=False!
                raise AuthorizationViolationError(t, monitor_violations)

            plans.append((inst, plan))
            tick_outcomes.extend(plan.outcomes)
            tick_mutations.extend(plan.mutations)
            tick_postings.extend(plan.postings)
            planned_events.extend(plan.events)
            tick_facts.extend(plan.facts)

            # Purely project plan into working_view for any subsequent ordered institution
            working_view = apply_plan_to_view(working_view, plan)

        # ==============================================================
        # Phase 5: SETTLE (atomic ledger, mutations, separated social facts, Assert)
        # ==============================================================
        now_p5 = SuperdenseTime(t, 5, 0)
        due_p5 = self._event_queue.pop_tick_phase(t, 5)
        for ev in due_p5:
            self._handle_exogenous_event(ev, now_p5, tick_facts)

        # 5a. Atomic double-entry ledger commit (all-or-nothing)
        committed_postings = self._ledger.apply_journal_batch(
            tick_postings, atomic=True
        )

        # 5b. Apply structured Mutations (Patch, Insert, Retire, Enact, Cancel, GraphEdge)
        graph_edge_muts: list[Mutation] = []
        for mut in tick_mutations:
            if mut.target_kind == "graph_edge":
                graph_edge_muts.append(mut)
            else:
                self._apply_mutation(mut, now_p5, tick_facts)
        if graph_edge_muts:
            self._apply_graph_edge_mutations(
                graph_edge_muts, active_agent_ids, now_p5, tick_facts
            )

        # 5c. Apply double-buffered ExposureFunnel belief deltas
        for aid, delta_bp in sorted(funnel_res.belief_deltas_bp.items()):
            if aid in self._agent_attrs and aid not in self._retired_agents and delta_bp != 0:
                cur_bp = int(self._agent_attrs[aid].get("belief_bp", 0))
                new_bp = max(-10_000, min(10_000, cur_bp + int(delta_bp)))
                self._agent_attrs[aid]["belief_bp"] = new_bp

        # 5d. Track per-agent last_intent, last_outcome, last_settlement SEPARATELY
        for aid, intent_obj in tick_intents_by_agent.items():
            self._last_intent[aid] = {
                "tick": t,
                "intent_id": intent_obj.intent_id,
                "intent_type": intent_obj.intent_type,
                "payload": copy.deepcopy(intent_obj.payload),
            }

        outcomes_by_agent: dict[str, list[Outcome]] = {}
        for out in tick_outcomes:
            outcomes_by_agent.setdefault(out.agent_id, []).append(out)
        for aid, outs in outcomes_by_agent.items():
            primary = outs[-1]
            self._last_outcome[aid] = {
                "tick": t,
                "intent_id": primary.intent_id,
                "status": primary.status,
                "filled_qty": primary.filled_qty,
                "details": copy.deepcopy(primary.details),
                "count": len(outs),
            }

        settlements_by_agent: dict[str, dict[str, Any]] = {}
        for entry in committed_postings:
            for leg in entry.legs:
                if leg.account in self._agent_attrs:
                    rec = settlements_by_agent.setdefault(
                        leg.account,
                        {"tick": t, "entry_ids": [], "net_deltas": {}},
                    )
                    if entry.entry_id not in rec["entry_ids"]:
                        rec["entry_ids"].append(entry.entry_id)
                    rec["net_deltas"][entry.asset] = (
                        rec["net_deltas"].get(entry.asset, 0) + leg.delta
                    )
        for aid, srec in settlements_by_agent.items():
            self._last_settlement[aid] = srec

        # 5d-v1.1. Atomic Phase-5 Behavioral Memory Transitions & R1 Memory Replay
        if self._replay_source_tape is not None and replayed_decisions:
            next_memory = self._behavior_memory.clone()
            for aid in sorted(replayed_decisions.keys()):
                dec_id = replayed_decisions[aid]
                raw_deltas = self._replay_source_tape.get_memory_deltas(dec_id)
                if raw_deltas:
                    reconstructed = [
                        BehaviorStateDelta(
                            agent_id=str(d["agent_id"]),
                            decision_id=str(d["decision_id"]),
                            node_id=str(d["node_id"]),
                            slot_updates=dict(d.get("slot_updates", {})),
                            expected_version=d.get("expected_version"),
                            updated_tick=int(d.get("updated_tick", t)),
                        )
                        for d in raw_deltas
                    ]
                    next_memory = next_memory.apply_deltas(reconstructed)
                    self.oracle_tape.record_memory_deltas(dec_id, raw_deltas)
            self._behavior_memory = next_memory
        elif declarative_decisions:
            admitted_intent_ids: set[str] = {
                u.intent_id
                for inst_intents in admitted_by_inst.values()
                for u in inst_intents
            }
            post_tick_public_by_role: dict[str, Any] = {}
            explicit_success_statuses = {
                "ACCEPTED",
                "ALLOCATED",
                "WON",
                "FILLED",
                "MATCHED",
                "PASSED",
                "SETTLED",
                "CONFIRMED",
            }
            fail_statuses = {
                "REJECTED",
                "REJECTED_UNAUTHORIZED",
                "REJECTED_RESERVE",
                "REJECTED_FUNDS",
                "REJECTED_BANK_SUSPENDED",
                "REJECTED_OFFER",
                "DEFERRED_NO_CAPACITY",
                "DEFERRED_NO_RESERVE",
                "DEFERRED_DEPLETED",
                "DEFERRED_INSUFFICIENT_PATIENT_CASH",
                "OVERCROWDED",
                "CROWDED",
                "LOST",
                "EXPIRED",
                "CANCELLED",
                "UNMATCHED",
                "EMPTY_FEED",
                "NOOP",
                "DISPUTED",
                "FAILED",
                "DENIED",
            }
            fail_prefixes = (
                "REJECTED",
                "DEFERRED",
                "FAILED",
                "DENIED",
                "OVERCROWDED",
                "CROWDED",
            )
            next_memory = self._behavior_memory.clone()
            for aid in sorted(declarative_decisions.keys()):
                policy, proposal, obs, dec_id = declarative_decisions[aid]
                role_aid = agent_roles.get(
                    aid, str(self._agent_attrs.get(aid, {}).get("role", ""))
                )
                role_post_public = post_tick_public_by_role.get(role_aid)
                if role_post_public is None:
                    role_post_public = freeze_value(
                        self._project_public_state_for_role(role_aid, self._public_state)
                    )
                    post_tick_public_by_role[role_aid] = role_post_public
                intent_obj = tick_intents_by_agent.get(aid)
                intent_id_str = intent_obj.intent_id if intent_obj is not None else ""
                agent_outs = outcomes_by_agent.get(aid, [])
                agent_settle = settlements_by_agent.get(aid, {})
                net_deltas = dict(agent_settle.get("net_deltas", {}))
                selected_action_str = str(proposal.selected_action_id)
                self_obs_attrs = (
                    obs.get("self", {}) if isinstance(obs.get("self"), Mapping) else {}
                )

                was_admitted = (
                    intent_id_str in admitted_intent_ids
                    if admitted_intent_ids or not agent_outs
                    else any(not str(o.status).startswith("REJECTED") for o in agent_outs)
                )

                outcome_dicts: list[dict[str, Any]] = []
                primary_inst_id = ""
                for o in agent_outs:
                    od = {
                        "intent_id": o.intent_id,
                        "status": o.status,
                        "filled_qty": int(o.filled_qty),
                    }
                    od.update(copy.deepcopy(o.details))
                    outcome_dicts.append(od)
                    if not primary_inst_id and isinstance(o.details.get("institution_id"), str):
                        primary_inst_id = str(o.details["institution_id"])

                outcome_status_str = ""
                outcome_details_dict: dict[str, Any] = {}
                successful_flag: bool | None = None
                if agent_outs:
                    last_out_obj = agent_outs[-1]
                    outcome_status_str = str(last_out_obj.status)
                    outcome_details_dict = copy.deepcopy(dict(last_out_obj.details))
                    st_last = outcome_status_str.upper()
                    if st_last in explicit_success_statuses:
                        successful_flag = was_admitted
                    elif st_last in fail_statuses or st_last.startswith(fail_prefixes):
                        successful_flag = False
                    else:
                        successful_flag = was_admitted

                # Extract authorized signals strictly from outcomes, inbox, and role-scoped obs.public
                signals_map: dict[str, Any] = {}
                obs_pub = obs.get("public", {})
                if isinstance(obs_pub, Mapping):
                    if "signal" in obs_pub and obs_pub["signal"] is not None:
                        signals_map["signal"] = copy.deepcopy(obs_pub["signal"])
                    if isinstance(obs_pub.get("signals"), Mapping):
                        signals_map.update(copy.deepcopy(dict(obs_pub["signals"])))
                obs_inbox = obs.get("inbox", [])
                peer_msgs: list[dict[str, Any]] = []
                if isinstance(obs_inbox, Sequence) and not isinstance(obs_inbox, (str, bytes)):
                    for m in obs_inbox:
                        if isinstance(m, Mapping):
                            md = copy.deepcopy(dict(m))
                            if "belief" not in md and "stance_bp" in md:
                                md["belief"] = float(md["stance_bp"]) / 10_000.0
                            peer_msgs.append(md)
                            mp = md.get("payload")
                            if isinstance(mp, Mapping) and "signal" in mp:
                                signals_map["signal"] = copy.deepcopy(mp["signal"])
                for od in outcome_dicts:
                    if "signal" in od and od["signal"] is not None:
                        signals_map["signal"] = copy.deepcopy(od["signal"])
                    if isinstance(od.get("signals"), Mapping):
                        signals_map.update(copy.deepcopy(dict(od["signals"])))

                cf_rewards: dict[str, float] | None = None
                for od in outcome_dicts:
                    if isinstance(od.get("counterfactual_rewards"), Mapping):
                        cf_rewards = {
                            str(k): float(v)
                            for k, v in od["counterfactual_rewards"].items()
                            if isinstance(v, (int, float)) and not isinstance(v, bool)
                        }
                        break
                if cf_rewards is None and isinstance(obs_pub, Mapping) and isinstance(
                    obs_pub.get("counterfactual_rewards"), Mapping
                ):
                    cf_rewards = {
                        str(k): float(v)
                        for k, v in obs_pub["counterfactual_rewards"].items()
                        if isinstance(v, (int, float)) and not isinstance(v, bool)
                    }

                # Derive realized_reward strictly from authorized feedback (outcomes/settlement/public)
                # Respect explicit feedback.reward_expr / feedback.reward_asset when configured;
                # NEVER privilege a hardcoded literal asset name such as "cash"!
                fb_cfg = (
                    policy.compiled.feedback_config
                    if hasattr(policy, "compiled") and hasattr(policy.compiled, "feedback_config")
                    else {}
                )
                explicit_reward_expr = (
                    str(fb_cfg["reward_expr"])
                    if isinstance(fb_cfg, Mapping) and fb_cfg.get("reward_expr") is not None
                    else None
                )
                explicit_reward_asset = (
                    str(fb_cfg["reward_asset"])
                    if isinstance(fb_cfg, Mapping) and fb_cfg.get("reward_asset") is not None
                    else None
                )

                realized_reward: float | None = None
                if explicit_reward_expr is not None:
                    fb_expr_env = {
                        "feedback": {
                            "intent_id": intent_id_str,
                            "institution_id": primary_inst_id,
                            "admitted": was_admitted,
                            "outcomes": tuple(outcome_dicts),
                            "settlement_deltas": net_deltas,
                            "selected_action_id": selected_action_str,
                            "signals": signals_map,
                            "peer_messages": tuple(peer_msgs),
                            "successful": successful_flag,
                            "public": role_post_public,
                            "outcome_status": outcome_status_str,
                            "outcome_details": outcome_details_dict,
                        },
                        "outcomes": tuple(outcome_dicts),
                        "settlement": net_deltas,
                        "signals": signals_map,
                        "public": role_post_public,
                        "self": self_obs_attrs,
                        "successful": bool(successful_flag) if successful_flag is not None else False,
                        "selected_action_id": selected_action_str,
                        "outcome_status": outcome_status_str,
                        "outcome_details": outcome_details_dict,
                        "tick": int(t),
                        "true": True,
                        "false": False,
                        "null": None,
                    }
                    try:
                        rv_expr = self._expr_eval.evaluate(explicit_reward_expr, fb_expr_env)
                        if isinstance(rv_expr, (int, float)) and not isinstance(rv_expr, bool):
                            realized_reward = float(rv_expr)
                    except SafeExprError:
                        realized_reward = None
                if realized_reward is None and explicit_reward_asset is not None:
                    if explicit_reward_asset in net_deltas:
                        rv_asset = net_deltas[explicit_reward_asset]
                        if isinstance(rv_asset, (int, float)) and not isinstance(rv_asset, bool):
                            realized_reward = float(rv_asset)
                if realized_reward is None and outcome_dicts:
                    last_od = outcome_dicts[-1]
                    for rk in ("realized_reward", "reward", "payoff", "satisfaction_bp", "utility"):
                        rv = last_od.get(rk)
                        if isinstance(rv, (int, float)) and not isinstance(rv, bool):
                            realized_reward = float(rv)
                            break
                if realized_reward is None and net_deltas:
                    if len(net_deltas) == 1:
                        realized_reward = float(next(iter(net_deltas.values())))
                    else:
                        # Domain-renaming invariant default for multi-asset settlements:
                        # deterministically sum all numeric asset deltas (independent of asset names).
                        realized_reward = float(
                            sum(
                                v
                                for _, v in sorted(net_deltas.items())
                                if isinstance(v, (int, float)) and not isinstance(v, bool)
                            )
                        )
                if realized_reward is None and outcome_dicts:
                    fq = outcome_dicts[-1].get("filled_qty")
                    if isinstance(fq, int) and fq > 0:
                        realized_reward = float(fq)

                fb_bundle = FeedbackBundle(
                    decision_key=(aid, policy.decision_id, t, 2, 0, 0),
                    intent_id=intent_id_str,
                    institution_id=primary_inst_id,
                    admitted=was_admitted,
                    outcomes=tuple(outcome_dicts),
                    settlement_deltas=net_deltas,
                    realized_reward=realized_reward,
                    feedback_time=(t, 5, 0),
                    selected_action_id=selected_action_str,
                    counterfactual_rewards=cf_rewards,
                    signals=signals_map,
                    peer_messages=tuple(peer_msgs),
                    successful=successful_flag,
                    public=role_post_public,
                    outcome_status=outcome_status_str,
                    outcome_details=outcome_details_dict,
                    self_attrs=self_obs_attrs,
                )

                committed_agent_deltas: list[BehaviorStateDelta] = []
                if proposal.proposed_memory_deltas:
                    next_memory = next_memory.apply_deltas(proposal.proposed_memory_deltas)
                    committed_agent_deltas.extend(proposal.proposed_memory_deltas)
                learn_deltas = policy.transition(
                    agent_id=aid,
                    pre_memory=next_memory,
                    proposal=proposal,
                    feedback=fb_bundle,
                )
                if learn_deltas:
                    next_memory = next_memory.apply_deltas(learn_deltas)
                    committed_agent_deltas.extend(learn_deltas)
                if committed_agent_deltas:
                    self.oracle_tape.record_memory_deltas(
                        dec_id, [d.to_dict() for d in committed_agent_deltas]
                    )
            self._behavior_memory = next_memory

        # 5e. Reset EPHEMERAL ledgers
        self._ledger.reset_ephemeral()

        # 5f. Fail-fast Assert invariant verification
        declared_invariants = list(self._world_spec.get("invariants", []) or [])
        violations = self._ledger.verify_invariants(declared_invariants)

        # Verify plan certificates & custom expression Assert invariants
        for inst, plan in plans:
            if not plan.certificate.valid:
                violations.append(
                    f"invalid_certificate:{inst.institution_id}:{plan.certificate.kernel_id}"
                )

        assert_env = {
            "public": self._public_state,
            "balances": self._ledger.all_balances(),
            "tick": t,
            "agent_count": len(active_agent_ids),
        }
        for inv in declared_invariants:
            if isinstance(inv, Mapping) and str(inv.get("kind", "")).lower() in (
                "assert",
                "custom_assert",
                "expr",
                "predicate",
            ):
                expr = str(inv.get("expr") or inv.get("predicate") or "")
                if expr:
                    try:
                        ok = bool(self._expr_eval.evaluate(expr, assert_env))
                    except SafeExprError as exc:
                        ok = False
                        violations.append(f"assert_eval_error({expr}): {exc}")
                    if not ok:
                        violations.append(f"assert_failed:{inv.get('name', expr)}")

        if violations:
            self._invariant_violations.extend(violations)
            if self.fail_fast_invariants:
                raise InvariantViolationError(t, violations)

        # ==============================================================
        # Phase 6: PUBLISH (Events, bounded trigger_emit, Facts, Metrics, Merkle)
        # ==============================================================
        now_p6 = SuperdenseTime(t, 6, 0)

        # Drain any events explicitly scheduled for Phase 6 microstep 0
        due_p6_m0 = self._event_queue.pop_due(now_p6)
        for ev in due_p6_m0:
            self._handle_exogenous_event(ev, now_p6, tick_facts)

        # Enqueue events emitted by ResolutionPlans
        for ev in planned_events:
            target = SuperdenseTime.from_tuple(ev.target_time)
            if target <= now_p6:
                target = now_p6.next_tick(phase=0)
                ev = ScheduledEvent(
                    event_id=ev.event_id,
                    target_time=target.as_tuple(),
                    topic=ev.topic,
                    payload=ev.payload,
                    source_id=ev.source_id,
                )
            self._event_queue.schedule(
                ev,
                now_p6,
                cause_event_id="",
                cause_reason=f"plan_emit:{ev.source_id}",
            )

        # Evaluate endogenous trigger_emit rules with bounded microsteps!
        final_p6_time = self._run_endogenous_triggers(t, now_p6, tick_facts)

        # Drain any remaining Phase 6 scheduled events for this tick
        due_p6_rem = self._event_queue.pop_tick_phase(t, 6)
        for ev in due_p6_rem:
            ev_t = SuperdenseTime.from_tuple(ev.target_time)
            if ev_t > final_p6_time:
                final_p6_time = ev_t
            self._handle_exogenous_event(ev, ev_t, tick_facts)

        # Append ALL tick facts (including trigger-emitted facts!) BEFORE Merkle delta (P1-07)
        self._facts.extend(tick_facts)

        # Compute tick metrics
        tick_metrics = self._compute_tick_metrics(
            tick=t,
            active_agent_ids=active_agent_ids,
            outcomes=tick_outcomes,
            postings=committed_postings,
            funnel_metrics=funnel_res.metrics,
        )
        self._metrics_history.append(tick_metrics)

        # Build purely logical SemanticSnapshot & update MerkleTrajectoryLedger
        snapshot = self._build_snapshot(final_p6_time, tick_metrics)
        tick_delta = {
            "postings_count": len(committed_postings),
            "outcomes_count": len(tick_outcomes),
            "mutations_count": len(tick_mutations),
            "facts_count": len(tick_facts),
            "metrics": tick_metrics,
        }
        self._merkle.record_tick(t, snapshot, tick_delta)
        self._checkpoints[t] = snapshot
        self._event_queue.prune_trace_before(t)

        self._next_tick = t + 1
        if self.save_fork_states:
            self._pre_tick_states[self._next_tick] = self._capture_fork_state()

        return snapshot

    def _resolve_stage_institutions(
        self,
        *,
        t: int,
        stage_insts: Sequence[_InstitutionRuntime],
        admitted_by_inst: Mapping[str, Sequence[Intent]],
        working_view: FrozenView,
        active_agent_ids: Sequence[str],
    ) -> tuple[
        list[tuple[_InstitutionRuntime, ResolutionPlan]],
        list[Outcome],
        list[Mutation],
        list[JournalEntry],
        list[ScheduledEvent],
        list[Fact],
    ]:
        """Execute a stage's institutions with the unconditional Phase-4 Reference Monitor."""
        plans: list[tuple[_InstitutionRuntime, ResolutionPlan]] = []
        out_outcomes: list[Outcome] = []
        out_mutations: list[Mutation] = []
        out_postings: list[JournalEntry] = []
        out_events: list[ScheduledEvent] = []
        out_facts: list[Fact] = []
        cur_view = working_view

        for inst in stage_insts:
            inst_intents = tuple(admitted_by_inst.get(inst.institution_id, ()))
            kernel_obj = self._resolve_kernel_object(inst.kernel_spec)

            allowed_assets_set: set[str] = set()
            allowed_accounts_set: set[str] = set()
            budgets: dict[str, int] = {}
            for scope_item in inst.resource_scope:
                mapped_asset = self._resource_to_asset.get(scope_item)
                if mapped_asset is not None:
                    allowed_assets_set.add(mapped_asset)
                if scope_item in self._ledger._asset_kinds:
                    allowed_assets_set.add(scope_item)
                else:
                    allowed_accounts_set.add(scope_item)
                    for asset_name in sorted(self._ledger._balances):
                        if scope_item in self._ledger._balances[asset_name]:
                            allowed_assets_set.add(asset_name)
                            bal = cur_view.balance_of(scope_item, asset_name, 0)
                            budgets[scope_item] = bal
                            budgets[f"{scope_item}:{asset_name}"] = bal
            if allowed_accounts_set:
                allowed_accounts_set.update(self._ledger.system_accounts)
                allowed_accounts_set.update(active_agent_ids)
                for p_acct_key in (
                    "reserve_account",
                    "pot_account",
                    "escrow_account",
                    "seller_account",
                    "buyer_account",
                    "fund_account",
                    "treasury_account",
                    "tax_account",
                    "mint_account",
                    "vat_account",
                    "rnd_sink_account",
                ):
                    val_acct = inst.params.get(p_acct_key)
                    if isinstance(val_acct, str) and val_acct:
                        allowed_accounts_set.add(val_acct)

            kernel_props = kernel_obj.properties()
            is_non_ledger_k11 = (
                kernel_props.kernel_id == "std.network.rewire@1"
                or _uses_non_ledger_k11(inst.raw_spec)
            )
            explicit_allowed_accounts = inst.raw_spec.get("allowed_accounts")
            if isinstance(explicit_allowed_accounts, Sequence) and not isinstance(
                explicit_allowed_accounts, (str, bytes)
            ):
                env_accounts: frozenset[str] | None = frozenset(
                    str(a) for a in explicit_allowed_accounts
                )
            elif inst.has_explicit_resource_scope and not inst.resource_scope:
                env_accounts = None if is_non_ledger_k11 else frozenset()
            elif allowed_accounts_set:
                env_accounts = frozenset(allowed_accounts_set)
            else:
                env_accounts = None

            explicit_budgets = inst.raw_spec.get("budgets")
            if isinstance(explicit_budgets, Mapping):
                for bk, bv in explicit_budgets.items():
                    bval = int(bv)
                    if str(bk) in budgets:
                        budgets[str(bk)] = min(budgets[str(bk)], bval)
                    else:
                        budgets[str(bk)] = bval

            env_assets: frozenset[str] | None = (
                frozenset(allowed_assets_set)
                if inst.has_explicit_resource_scope
                else None
            )
            envelope = ResourceEnvelope(
                allowed_assets=env_assets,
                allowed_accounts=env_accounts,
                budgets=budgets,
            )

            inst_view = cur_view.with_updates(
                institution_params=copy.deepcopy(inst.params)
            )
            plan = kernel_obj.resolve(
                view=inst_view,
                intents=inst_intents,
                resources=envelope,
                params=copy.deepcopy(inst.params),
                rng=self.rng,
            )

            monitor_violations: list[str] = []
            if not plan.certificate.valid:
                monitor_violations.append(
                    f"invalid_certificate:{inst.institution_id}:{plan.certificate.kernel_id}"
                )

            granted_assets: set[str] | None = None
            if inst.granted_resources is not None:
                granted_assets = {
                    self._resource_to_asset.get(r, r) for r in inst.granted_resources
                } | set(inst.granted_resources)

            net_delta_acct_asset: dict[tuple[str, str], int] = {}
            for entry in plan.postings:
                if not envelope.allows_asset(entry.asset):
                    monitor_violations.append(
                        f"unauthorized_posting_asset:{inst.institution_id}:{entry.entry_id}:{entry.asset}"
                    )
                if granted_assets is not None and entry.asset not in granted_assets:
                    monitor_violations.append(
                        f"unauthorized_posting_granted_resources:{inst.institution_id}:{entry.entry_id}:{entry.asset}"
                    )
                leg_sum = 0
                for leg in entry.legs:
                    leg_sum += leg.delta
                    if not envelope.allows_account(leg.account):
                        monitor_violations.append(
                            f"unauthorized_posting_account:{inst.institution_id}:{entry.entry_id}:{leg.account}"
                        )
                    aa_key = (leg.account, entry.asset)
                    net_delta_acct_asset[aa_key] = net_delta_acct_asset.get(aa_key, 0) + leg.delta
                if leg_sum != 0:
                    monitor_violations.append(
                        f"unbalanced_plan_posting:{inst.institution_id}:{entry.entry_id}:{leg_sum}"
                    )

            if envelope.budgets:
                for (acct, asset), net_delta in sorted(net_delta_acct_asset.items()):
                    net_debit = max(0, -net_delta)
                    if net_debit <= 0:
                        continue
                    acct_asset_key = f"{acct}:{asset}"
                    if acct_asset_key in envelope.budgets:
                        limit = envelope.budgets[acct_asset_key]
                        if net_debit > limit:
                            monitor_violations.append(
                                f"unauthorized_budget_exceeded:{inst.institution_id}:{acct_asset_key}:{net_debit}>{limit}"
                            )
                    elif acct in envelope.budgets:
                        limit = envelope.budgets[acct]
                        if net_debit > limit:
                            monitor_violations.append(
                                f"unauthorized_budget_exceeded:{inst.institution_id}:{acct}:{net_debit}>{limit}"
                            )

            for mut in plan.mutations:
                if mut.op == "Enact" and not self._institution_allows_enact(inst):
                    monitor_violations.append(
                        f"unauthorized_enact_mutation:{inst.institution_id}:{mut.target_id}"
                    )
                elif (
                    mut.op != "Enact"
                    and mut.target_kind in ("institution", "rule")
                    and not self._institution_allows_enact(inst)
                ):
                    monitor_violations.append(
                        f"unauthorized_institution_mutation:{inst.institution_id}:{mut.op}:{mut.target_kind}:{mut.target_id}"
                    )

            if monitor_violations:
                self._invariant_violations.extend(monitor_violations)
                raise AuthorizationViolationError(t, monitor_violations)

            plans.append((inst, plan))
            out_outcomes.extend(plan.outcomes)
            out_mutations.extend(plan.mutations)
            out_postings.extend(plan.postings)
            out_events.extend(plan.events)
            out_facts.extend(plan.facts)
            cur_view = apply_plan_to_view(cur_view, plan)

        return plans, out_outcomes, out_mutations, out_postings, out_events, out_facts

    def _execute_staged_tick_phases(
        self,
        t: int,
        stages: Sequence[Mapping[str, Any]],
        *,
        agent_visit_order: Sequence[str] | None = None,
    ) -> SemanticSnapshot:
        """Execute SocietyIR v1.2 sequential intra-tick stages inside one atomic tick transaction."""
        tick_facts: list[Fact] = []
        tick_outcomes: list[Outcome] = []
        tick_postings: list[JournalEntry] = []
        tick_mutations_count = 0
        planned_events: list[ScheduledEvent] = []
        all_plans: list[tuple[_InstitutionRuntime, ResolutionPlan]] = []

        # Phase 0: ACTIVATE (once per tick)
        now_p0 = SuperdenseTime(t, 0, 0)
        remaining_enactments: list[_PendingEnactment] = []
        for en in self._pending_enactments:
            if en.effective_time <= now_p0:
                inst = self._institutions.get(en.institution_id)
                if inst is not None:
                    inst.version = en.new_version if en.new_version is not None else inst.version + 1
                    if "params" in en.patch and isinstance(en.patch["params"], Mapping):
                        inst.params.update(copy.deepcopy(dict(en.patch["params"])))
                    if "kernel" in en.patch:
                        inst.kernel_spec = copy.deepcopy(en.patch["kernel"])
                    for k, v in en.patch.items():
                        if k not in ("params", "kernel", "version"):
                            inst.params[k] = copy.deepcopy(v)
                    tick_facts.append(
                        Fact(
                            fact_id=f"enact:{t}:{inst.institution_id}:v{inst.version}",
                            schema="rule_enacted",
                            payload={
                                "institution_id": inst.institution_id,
                                "version": inst.version,
                                "patch": copy.deepcopy(en.patch),
                            },
                            logical_time=now_p0.as_tuple(),
                        )
                    )
            else:
                remaining_enactments.append(en)
        self._pending_enactments = remaining_enactments

        due_p0 = self._event_queue.pop_tick_phase(t, 0)
        for ev in due_p0:
            self._handle_exogenous_event(ev, now_p0, tick_facts)

        due_p1 = self._event_queue.pop_tick_phase(t, 1)
        outgoing_msgs: list[FunnelMessage] = list(self._staged_messages)
        self._staged_messages.clear()
        for ev in due_p1:
            if ev.topic in ("message", "broadcast"):
                outgoing_msgs.append(self._event_to_funnel_msg(ev, t))
            else:
                self._handle_exogenous_event(ev, SuperdenseTime(t, 1, 0), tick_facts)

        due_p2 = self._event_queue.pop_tick_phase(t, 2)
        for ev in due_p2:
            self._handle_exogenous_event(ev, SuperdenseTime(t, 2, 0), tick_facts)
        due_p3 = self._event_queue.pop_tick_phase(t, 3)
        for ev in due_p3:
            self._handle_exogenous_event(ev, SuperdenseTime(t, 3, 0), tick_facts)
        due_p4 = self._event_queue.pop_tick_phase(t, 4)
        for ev in due_p4:
            self._handle_exogenous_event(ev, SuperdenseTime(t, 4, 0), tick_facts)

        active_all = [aid for aid in self._agent_ids if aid not in self._retired_agents]
        roles_all = {aid: str(self._agent_attrs[aid].get("role", "citizen")) for aid in active_all}
        funnel_layers: dict[str, Any] = {}
        for lid, lyr in self._layers.items():
            ov = self._graph_overlays.get(lid)
            if ov is not None and _has_active_graph_overlay(ov):
                funnel_layers[lid] = _OverlayLayerAdapter(lyr, ov.frozen_view(), active_all)
            else:
                funnel_layers[lid] = lyr
        funnel_res = self._funnel.step(
            tick=t,
            layers=funnel_layers,
            agent_ids=active_all,
            agent_attrs=self._agent_attrs,
            outgoing_messages=outgoing_msgs,
            rng=self.rng,
        )

        # Sequential intra-tick stages: each stage observes freshly settled state from previous stage!
        for s_idx, stage_cfg in enumerate(stages):
            stage_id = str(stage_cfg.get("stage_id", f"stage_{s_idx}"))
            active_roles_raw = stage_cfg.get("active_roles")
            has_explicit_roles = active_roles_raw is not None
            active_roles_set = set(str(r) for r in (active_roles_raw or ()))
            obs_views_override = stage_cfg.get("observation_views")
            decs_raw = stage_cfg.get("decisions")
            allowed_dec_ids = frozenset(str(d) for d in decs_raw) if decs_raw is not None else None
            insts_raw = stage_cfg.get("institutions")
            stage_inst_order = [str(i) for i in insts_raw] if insts_raw is not None else None
            stage_inst_ids = frozenset(stage_inst_order) if stage_inst_order is not None else None

            if stage_inst_order is not None:
                stage_insts = [
                    self._institutions[iid]
                    for iid in stage_inst_order
                    if iid in self._institutions
                ]
            else:
                stage_insts = self._ordered_institutions()

            # Stage snapshot (freshly reflects all settled changes from prior stages!)
            frozen_public = copy.deepcopy(self._public_state)
            active_agent_ids = [aid for aid in self._agent_ids if aid not in self._retired_agents]
            frozen_agent_attrs = {aid: copy.deepcopy(self._agent_attrs[aid]) for aid in active_agent_ids}
            frozen_balances_by_acc = self._ledger.all_balances_by_account()
            agent_roles = {aid: str(frozen_agent_attrs[aid].get("role", "citizen")) for aid in active_agent_ids}
            canonical_index = {aid: idx for idx, aid in enumerate(active_agent_ids)}

            if has_explicit_roles:
                stage_agents = [aid for aid in active_agent_ids if agent_roles[aid] in active_roles_set]
            else:
                stage_agents = list(active_agent_ids)

            if agent_visit_order is not None:
                stage_set = set(stage_agents)
                visit_order = [aid for aid in agent_visit_order if aid in stage_set]
            else:
                visit_order = stage_agents

            # Observe & Decide at (t, 2, s_idx)
            lt_decide = (t, 2, s_idx)
            lt_admit = (t, 3, s_idx)
            now_settle = SuperdenseTime(t, 5, s_idx)
            raw_intents: list[Intent] = []
            stage_intents_by_agent: dict[str, Intent] = {}
            bound_versions: dict[tuple[str, str], int] = {}

            for aid in visit_order:
                role = agent_roles[aid]
                obs = self._build_observation(
                    agent_id=aid,
                    role=role,
                    tick=t,
                    frozen_public=frozen_public,
                    frozen_agent_attrs=frozen_agent_attrs,
                    frozen_balances_by_acc=frozen_balances_by_acc,
                    inbox=funnel_res.inbox_by_agent.get(aid, []),
                    obs_views_override=obs_views_override,
                )
                action_space = self._action_space_for_role(role)
                policy = self._select_policy(aid, role, allowed_decision_ids=allowed_dec_ids)
                dec_id = make_decision_id(aid, lt_decide)

                if isinstance(policy, DeclarativeBehaviorPolicy):
                    proposal = policy.evaluate(
                        agent_id=aid,
                        observation=copy.deepcopy(obs),
                        memory=self._behavior_memory,
                        rng=self.rng,
                        logical_time=lt_decide,
                    )
                    intent_type = proposal.intent_type
                    payload = unfreeze_value(proposal.payload)
                    action_dist = dict(proposal.action_distribution)
                    if not self.oracle_tape.has(dec_id):
                        self.oracle_tape.record(
                            OracleDecisionRecord(
                                decision_id=dec_id,
                                agent_id=aid,
                                logical_time=lt_decide,
                                observation_digest=compute_observation_digest(obs),
                                policy_digest=policy.parameter_digest,
                                model_revision="behavior_algebra_v12",
                                routing_mode=proposal.attribution.routing_mode,
                                action_distribution={str(k): float(v) for k, v in sorted((action_dist or {}).items())},
                                selected_action=str(intent_type),
                                action_payload=copy.deepcopy(dict(payload or {})),
                                selected_action_id=proposal.selected_action_id,
                                decision_spec_id=policy.decision_id,
                                attribution=proposal.attribution.to_dict(),
                                proposed_memory_deltas=[d.to_dict() for d in proposal.proposed_memory_deltas],
                            )
                        )
                else:
                    intent_type, payload, action_dist = policy.decide(
                        agent_id=aid,
                        role=role,
                        observation=copy.deepcopy(obs),
                        action_space=copy.deepcopy(action_space),
                        rng=self.rng,
                        logical_time=lt_decide,
                    )
                    if not self.oracle_tape.has(dec_id):
                        rec_policy_digest = str(getattr(policy, "policy_digest", type(policy).__name__))
                        rec_model_rev = str(getattr(policy, "model_revision", "policy_v1"))
                        rec_routing_mode = str(getattr(policy, "routing_mode", self.execution_policy.oracle_mode))
                        if self._replay_source_tape is not None and isinstance(policy, ReplayTapePolicy):
                            src_rec = self._replay_source_tape.lookup(dec_id, expected_obs_digest=None)
                            rec_policy_digest = src_rec.policy_digest
                            rec_model_rev = src_rec.model_revision
                            rec_routing_mode = src_rec.routing_mode
                        self.oracle_tape.record(
                            OracleDecisionRecord(
                                decision_id=dec_id,
                                agent_id=aid,
                                logical_time=lt_decide,
                                observation_digest=compute_observation_digest(obs),
                                policy_digest=rec_policy_digest,
                                model_revision=rec_model_rev,
                                routing_mode=rec_routing_mode,
                                action_distribution={str(k): float(v) for k, v in sorted((action_dist or {}).items())},
                                selected_action=str(intent_type),
                                action_payload=copy.deepcopy(dict(payload or {})),
                            )
                        )

                payload_dict = copy.deepcopy(dict(payload or {}))
                explicit_ver = payload_dict.get("_institution_version")
                obs_inst_vers = obs.get("institution_versions", {})
                intent_id = f"int:{t}:{stage_id}:{aid}:{intent_type}"
                target_version = 1
                first_bound = False
                for inst in stage_insts:
                    if "*" in inst.input_intents or intent_type in inst.input_intents:
                        ver = (
                            int(explicit_ver)
                            if explicit_ver is not None
                            else int(obs_inst_vers.get(inst.institution_id, inst.version))
                        )
                        bound_versions[(intent_id, inst.institution_id)] = ver
                        if not first_bound:
                            target_version = ver
                            first_bound = True

                intent_obj = Intent(
                    intent_id=intent_id,
                    agent_id=aid,
                    intent_type=str(intent_type),
                    payload=payload_dict,
                    logical_time=lt_decide,
                    institution_version=max(1, target_version),
                    snapshot_tick=max(0, t - 1),
                    logical_seq=canonical_index[aid],
                )
                raw_intents.append(intent_obj)
                stage_intents_by_agent[aid] = intent_obj

            # Admit (canonical sort destroys physical visit order!)
            canonical_intents = sorted(
                raw_intents,
                key=lambda u: (u.logical_time, u.logical_seq, u.intent_id),
            )
            admitted_by_inst, rejected_outcomes = self._admit_intents(
                canonical_intents,
                tick=t,
                ordered_insts=stage_insts,
                agent_roles=agent_roles,
                frozen_agent_attrs=frozen_agent_attrs,
                frozen_public=frozen_public,
                frozen_balances_by_acc=frozen_balances_by_acc,
                bound_versions=bound_versions,
                tick_facts=tick_facts,
                logical_time=lt_admit,
                allowed_decision_ids=allowed_dec_ids,
                stage_inst_ids=stage_inst_ids,
            )
            tick_outcomes.extend(rejected_outcomes)

            # Resolve (pure kernels + Reference Monitor)
            view_extra: dict[str, Any] = copy.deepcopy(self._extra_records)
            view_extra["layers"] = {lid: lyr.digest() for lid, lyr in sorted(self._layers.items())}
            working_view = FrozenView(
                tick=t,
                public_state=frozen_public,
                agent_attrs=frozen_agent_attrs,
                ledger_balances=frozen_balances_by_acc,
                institution_params={ins.institution_id: copy.deepcopy(ins.params) for ins in stage_insts},
                extra=view_extra,
            )
            s_plans, s_outcomes, s_mutations, s_postings, s_events, s_facts = self._resolve_stage_institutions(
                t=t,
                stage_insts=stage_insts,
                admitted_by_inst=admitted_by_inst,
                working_view=working_view,
                active_agent_ids=active_agent_ids,
            )

            # Settle stage atomically so stage s+1 sees updated balances, contracts & rankings!
            committed_stage_postings = self._ledger.apply_journal_batch(s_postings, atomic=True)
            graph_edge_muts: list[Mutation] = []
            for mut in s_mutations:
                if mut.target_kind == "graph_edge":
                    graph_edge_muts.append(mut)
                else:
                    self._apply_mutation(mut, now_settle, tick_facts)
            if graph_edge_muts:
                self._apply_graph_edge_mutations(graph_edge_muts, active_agent_ids, now_settle, tick_facts)

            all_plans.extend(s_plans)
            tick_outcomes.extend(s_outcomes)
            tick_postings.extend(committed_stage_postings)
            tick_mutations_count += len(s_mutations)
            planned_events.extend(s_events)
            tick_facts.extend(s_facts)

            for aid, intent_obj in stage_intents_by_agent.items():
                self._last_intent[aid] = {
                    "tick": t,
                    "stage_id": stage_id,
                    "intent_id": intent_obj.intent_id,
                    "intent_type": intent_obj.intent_type,
                    "payload": copy.deepcopy(intent_obj.payload),
                }
            stage_outs_by_agent: dict[str, list[Outcome]] = {}
            for out in s_outcomes:
                stage_outs_by_agent.setdefault(out.agent_id, []).append(out)
            for aid, outs in stage_outs_by_agent.items():
                primary = outs[-1]
                self._last_outcome[aid] = {
                    "tick": t,
                    "stage_id": stage_id,
                    "intent_id": primary.intent_id,
                    "status": primary.status,
                    "filled_qty": primary.filled_qty,
                    "details": copy.deepcopy(primary.details),
                    "count": len(outs),
                }
            for entry in committed_stage_postings:
                for leg in entry.legs:
                    if leg.account in self._agent_attrs:
                        prev = self._last_settlement.get(leg.account)
                        if prev is None or prev.get("tick") != t:
                            rec: dict[str, Any] = {"tick": t, "entry_ids": [], "net_deltas": {}}
                        else:
                            rec = prev
                        if entry.entry_id not in rec["entry_ids"]:
                            rec["entry_ids"].append(entry.entry_id)
                        rec["net_deltas"][entry.asset] = rec["net_deltas"].get(entry.asset, 0) + leg.delta
                        self._last_settlement[leg.account] = rec

        # End-of-tick: reset ephemeral, verify invariants, publish events/metrics/Merkle snapshot!
        due_p5 = self._event_queue.pop_tick_phase(t, 5)
        for ev in due_p5:
            self._handle_exogenous_event(ev, SuperdenseTime(t, 5, len(stages)), tick_facts)

        self._ledger.reset_ephemeral()
        declared_invariants = list(self._world_spec.get("invariants", []) or [])
        violations = self._ledger.verify_invariants(declared_invariants)
        for inst, plan in all_plans:
            if not plan.certificate.valid:
                violations.append(f"invalid_certificate:{inst.institution_id}:{plan.certificate.kernel_id}")

        active_final = [aid for aid in self._agent_ids if aid not in self._retired_agents]
        assert_env = {
            "public": self._public_state,
            "balances": self._ledger.all_balances(),
            "tick": t,
            "agent_count": len(active_final),
        }
        for inv in declared_invariants:
            if isinstance(inv, Mapping) and str(inv.get("kind", "")).lower() in ("assert", "custom_assert", "expr", "predicate"):
                expr = str(inv.get("expr") or inv.get("predicate") or "")
                if expr:
                    try:
                        ok = bool(self._expr_eval.evaluate(expr, assert_env))
                    except SafeExprError as exc:
                        ok = False
                        violations.append(f"assert_eval_error({expr}): {exc}")
                    if not ok:
                        violations.append(f"assert_failed:{inv.get('name', expr)}")

        if violations:
            self._invariant_violations.extend(violations)
            if self.fail_fast_invariants:
                raise InvariantViolationError(t, violations)

        now_p6 = SuperdenseTime(t, 6, 0)
        for ev in self._event_queue.pop_due(now_p6):
            self._handle_exogenous_event(ev, now_p6, tick_facts)
        for ev in planned_events:
            target = SuperdenseTime.from_tuple(ev.target_time)
            if target <= now_p6:
                target = now_p6.next_tick(phase=0)
                ev = ScheduledEvent(
                    event_id=ev.event_id,
                    target_time=target.as_tuple(),
                    topic=ev.topic,
                    payload=ev.payload,
                    source_id=ev.source_id,
                )
            self._event_queue.schedule(ev, now_p6, cause_event_id="", cause_reason=f"plan_emit:{ev.source_id}")
        final_p6_time = self._run_endogenous_triggers(t, now_p6, tick_facts)
        for ev in self._event_queue.pop_tick_phase(t, 6):
            ev_t = SuperdenseTime.from_tuple(ev.target_time)
            if ev_t > final_p6_time:
                final_p6_time = ev_t
            self._handle_exogenous_event(ev, ev_t, tick_facts)

        self._facts.extend(tick_facts)
        tick_metrics = self._compute_tick_metrics(
            tick=t,
            active_agent_ids=active_final,
            outcomes=tick_outcomes,
            postings=tick_postings,
            funnel_metrics=funnel_res.metrics,
        )
        self._metrics_history.append(tick_metrics)
        snapshot = self._build_snapshot(final_p6_time, tick_metrics)
        tick_delta = {
            "postings_count": len(tick_postings),
            "outcomes_count": len(tick_outcomes),
            "mutations_count": tick_mutations_count,
            "facts_count": len(tick_facts),
            "metrics": tick_metrics,
        }
        self._merkle.record_tick(t, snapshot, tick_delta)
        self._checkpoints[t] = snapshot
        self._event_queue.prune_trace_before(t)
        self._next_tick = t + 1
        if self.save_fork_states:
            self._pre_tick_states[self._next_tick] = self._capture_fork_state()
        return snapshot

    # ------------------------------------------------------------------
    # Event, Mutation, Trigger & Metrics Helpers
    # ------------------------------------------------------------------

    def _event_to_funnel_msg(self, ev: ScheduledEvent, tick: int) -> FunnelMessage:
        p = ev.payload
        default_layer = next(iter(sorted(self._layers)), "default")
        sender = str(p.get("sender_id") or ev.source_id or (self._agent_ids[0] if self._agent_ids else "system"))
        return FunnelMessage(
            msg_id=ev.event_id,
            sender_id=sender,
            topic=str(p.get("msg_topic", p.get("topic", ev.topic))),
            stance_bp=int(p.get("stance_bp", 0)),
            urgency_bp=int(p.get("urgency_bp", 5_000)),
            created_tick=tick,
            layer_id=str(p.get("layer_id", default_layer)),
            payload=copy.deepcopy(dict(p)),
        )

    def _handle_exogenous_event(
        self,
        ev: ScheduledEvent,
        now: SuperdenseTime,
        tick_facts: list[Fact],
    ) -> None:
        topic = ev.topic
        payload = ev.payload

        if topic in ("enact_rule", "policy_change"):
            iid = str(payload.get("institution_id", ""))
            if iid in self._institutions:
                inst = self._institutions[iid]
                inst.version = int(payload.get("version", inst.version + 1))
                if isinstance(payload.get("params"), Mapping):
                    _deep_merge_dict(inst.params, payload["params"])
                if "kernel" in payload:
                    inst.kernel_spec = copy.deepcopy(payload["kernel"])
            if isinstance(payload.get("public_state"), Mapping):
                self._public_state.update(copy.deepcopy(dict(payload["public_state"])))
        elif topic in ("public_patch", "shock", "exogenous_emit"):
            if isinstance(payload.get("public_state"), Mapping):
                self._public_state.update(copy.deepcopy(dict(payload["public_state"])))
            elif "field" in payload:
                self._public_state[str(payload["field"])] = copy.deepcopy(payload.get("value"))
            if isinstance(payload.get("agent_patch"), Mapping):
                for aid, patch in sorted(payload["agent_patch"].items()):
                    if aid in self._agent_attrs and isinstance(patch, Mapping):
                        self._agent_attrs[aid].update(copy.deepcopy(dict(patch)))
        elif topic in ("sample_shock", "draw"):
            target_field = str(payload.get("field", "shock_value"))
            low = int(payload.get("low", 0))
            high = int(payload.get("high", 10_000))
            val = self.rng.randint("exogenous_sample", low, high + 1, ev.event_id, now.tick)
            self._public_state[target_field] = val
        elif topic in ("message", "broadcast"):
            self._staged_messages.append(self._event_to_funnel_msg(ev, now.tick))

        tick_facts.append(
            Fact(
                fact_id=f"ev:{now.tick}:{ev.event_id}",
                schema=f"event.{topic}",
                payload=copy.deepcopy(dict(payload)),
                logical_time=now.as_tuple(),
            )
        )

    def _apply_graph_edge_mutations(
        self,
        graph_muts: Sequence[Mutation],
        active_agent_ids: Sequence[str],
        now: SuperdenseTime,
        tick_facts: list[Fact],
    ) -> None:
        """Atomically apply a tick's `graph_edge` mutations per layer via single-batch `GraphDelta`."""
        muts_by_layer: dict[str, list[Mutation]] = {}
        directed_by_layer: dict[str, bool] = {}

        for mut in graph_muts:
            val_map = mut.value if isinstance(mut.value, Mapping) else {}
            lid = str(
                mut.metadata.get("layer_id")
                or val_map.get("layer_id")
                or "social"
            )
            muts_by_layer.setdefault(lid, []).append(mut)
            if "directed" in val_map:
                directed_by_layer[lid] = bool(val_map["directed"])
            elif "directed" in mut.metadata:
                directed_by_layer[lid] = bool(mut.metadata["directed"])

        for lid in sorted(muts_by_layer.keys()):
            layer_muts = muts_by_layer[lid]
            if lid not in self._graph_overlays:
                base_lyr = self._layers.get(lid)
                if base_lyr is not None:
                    self._graph_overlays[lid] = GraphOverlay(
                        layer_id=lid,
                        node_ids=active_agent_ids,
                        base_layer=base_lyr,
                    )
                else:
                    self._graph_overlays[lid] = GraphOverlay(
                        layer_id=lid,
                        node_ids=active_agent_ids,
                        directed=directed_by_layer.get(lid, False),
                    )

            ops: list[EdgeOp] = []
            idx = 0
            n_muts = len(layer_muts)
            while idx < n_muts:
                mut = layer_muts[idx]
                val_map = mut.value if isinstance(mut.value, Mapping) else {}
                swap_grp = mut.metadata.get("swap_group")
                if (
                    swap_grp
                    and mut.op == "Retire"
                    and idx + 1 < n_muts
                    and layer_muts[idx + 1].op == "Insert"
                    and layer_muts[idx + 1].metadata.get("swap_group") == swap_grp
                ):
                    nxt_val = (
                        layer_muts[idx + 1].value
                        if isinstance(layer_muts[idx + 1].value, Mapping)
                        else {}
                    )
                    u = str(val_map.get("u", nxt_val.get("u", "")))
                    old_v = str(val_map.get("v", ""))
                    new_v = str(nxt_val.get("v", ""))
                    w_bp = nxt_val.get("weight_bp")
                    ops.append(
                        EdgeOp(
                            op="SWAP",
                            u=u,
                            v=new_v,
                            old_v=old_v,
                            weight_bp=int(w_bp) if w_bp is not None else None,
                            op_id=str(swap_grp),
                        )
                    )
                    idx += 2
                    continue

                if mut.op == "Insert":
                    u = str(val_map.get("u", mut.metadata.get("u", "")))
                    v = str(val_map.get("v", mut.metadata.get("v", "")))
                    w_bp = val_map.get("weight_bp")
                    ops.append(
                        EdgeOp(
                            op="ADD",
                            u=u,
                            v=v,
                            weight_bp=int(w_bp) if w_bp is not None else None,
                            op_id=str(mut.metadata.get("intent_id", mut.target_id)),
                        )
                    )
                elif mut.op == "Retire":
                    u = str(val_map.get("u", mut.metadata.get("u", "")))
                    v = str(val_map.get("v", mut.metadata.get("v", "")))
                    ops.append(
                        EdgeOp(
                            op="REMOVE",
                            u=u,
                            v=v,
                            op_id=str(mut.metadata.get("intent_id", mut.target_id)),
                        )
                    )
                elif mut.op == "Patch":
                    u = str(mut.metadata.get("u", val_map.get("u", "")))
                    v = str(mut.metadata.get("v", val_map.get("v", "")))
                    w_val = mut.value if type(mut.value) is int else val_map.get("weight_bp")
                    ops.append(
                        EdgeOp(
                            op="PATCH_WEIGHT",
                            u=u,
                            v=v,
                            weight_bp=int(w_val) if w_val is not None else None,
                            op_id=str(mut.metadata.get("intent_id", mut.target_id)),
                        )
                    )
                else:
                    raise ValueError(
                        f"Unsupported graph_edge mutation op {mut.op!r} at target {mut.target_id!r}"
                    )
                idx += 1

            if ops:
                overlay = self._graph_overlays[lid]
                res = overlay.apply_delta(
                    GraphDelta(layer_id=lid, ops=tuple(ops)),
                    allow_self_loops=True,  # K11 already enforced allow_self_loops & max_degree
                    atomic_batch=True,
                )
                if not res.applied or res.rejected_ops:
                    reasons = [f"{op.op}({op.u},{op.v}):{r}" for op, r in res.rejected_ops]
                    raise InvariantViolationError(
                        now.tick,
                        [f"graph_edge_commit_failed:{lid}:{';'.join(reasons) or 'not_applied'}"],
                    )

            for mut in layer_muts:
                tick_facts.append(
                    Fact(
                        fact_id=f"mut:{now.tick}:{mut.op}:{mut.target_kind}:{mut.target_id}:{mut.field}",
                        schema="state_mutation",
                        payload={
                            "op": mut.op,
                            "target_kind": mut.target_kind,
                            "target_id": mut.target_id,
                            "field": mut.field,
                        },
                        logical_time=now.as_tuple(),
                    )
                )

    def _apply_mutation(
        self,
        mut: Mutation,
        now: SuperdenseTime,
        tick_facts: list[Fact],
    ) -> None:
        op = mut.op
        kind = mut.target_kind

        if op == "Cancel":
            self._event_queue.cancel(mut.target_id)
            return

        if op == "Enact":
            eff_raw = mut.metadata.get("effective_time")
            eff_time = (
                SuperdenseTime.from_tuple(eff_raw)
                if eff_raw is not None
                else now.next_tick(phase=0)
            )
            patch = (
                copy.deepcopy(dict(mut.value))
                if isinstance(mut.value, Mapping)
                else ({mut.field: copy.deepcopy(mut.value)} if mut.field else {})
            )
            self._pending_enactments.append(
                _PendingEnactment(
                    effective_time=eff_time,
                    institution_id=mut.target_id,
                    patch=patch,
                    new_version=mut.metadata.get("version"),
                    source_id=str(mut.metadata.get("source_id", "")),
                )
            )
            return

        if kind == "agent":
            if op == "Insert":
                if mut.target_id not in self._agent_attrs:
                    self._agent_ids.append(mut.target_id)
                    self._agent_ids.sort()
                    self._last_intent[mut.target_id] = None
                    self._last_outcome[mut.target_id] = None
                    self._last_settlement[mut.target_id] = None
                self._retired_agents.discard(mut.target_id)
                rec = self._agent_attrs.setdefault(mut.target_id, {"agent_id": mut.target_id})
                if mut.field:
                    rec[mut.field] = copy.deepcopy(mut.value)
                elif isinstance(mut.value, Mapping):
                    rec.update(copy.deepcopy(dict(mut.value)))
            elif op == "Patch":
                rec = self._agent_attrs.setdefault(mut.target_id, {"agent_id": mut.target_id})
                if mut.field:
                    rec[mut.field] = copy.deepcopy(mut.value)
                elif isinstance(mut.value, Mapping):
                    rec.update(copy.deepcopy(dict(mut.value)))
            elif op == "Retire":
                if mut.field and mut.target_id in self._agent_attrs:
                    self._agent_attrs[mut.target_id].pop(mut.field, None)
                else:
                    self._retired_agents.add(mut.target_id)
        elif kind == "public":
            key = mut.field if mut.field else mut.target_id
            if op in ("Patch", "Insert"):
                self._public_state[key] = copy.deepcopy(mut.value)
            elif op == "Retire":
                self._public_state.pop(key, None)
        elif kind in ("institution", "rule"):
            inst = self._institutions.get(mut.target_id)
            if inst is not None:
                if op in ("Patch", "Insert"):
                    if mut.field:
                        inst.params[mut.field] = copy.deepcopy(mut.value)
                    elif isinstance(mut.value, Mapping):
                        inst.params.update(copy.deepcopy(dict(mut.value)))
                elif op == "Retire" and mut.field:
                    inst.params.pop(mut.field, None)
        elif kind in _PERSISTENT_EXTRA_KINDS:
            bucket = self._extra_records.setdefault(kind, {})
            if op in ("Patch", "Insert"):
                if mut.field:
                    sub = bucket.setdefault(mut.target_id, {})
                    if isinstance(sub, dict):
                        sub[mut.field] = copy.deepcopy(mut.value)
                    else:
                        bucket[mut.target_id] = {mut.field: copy.deepcopy(mut.value)}
                else:
                    bucket[mut.target_id] = copy.deepcopy(mut.value)
            elif op == "Retire":
                if mut.field and isinstance(bucket.get(mut.target_id), dict):
                    bucket[mut.target_id].pop(mut.field, None)
                else:
                    bucket.pop(mut.target_id, None)
            else:
                raise ValueError(
                    f"Unsupported mutation op {op!r} for target_kind {kind!r}"
                )
        else:
            raise ValueError(
                f"Unsupported mutation target_kind {kind!r} "
                f"(op={op!r}, target_id={mut.target_id!r})"
            )

        tick_facts.append(
            Fact(
                fact_id=f"mut:{now.tick}:{op}:{kind}:{mut.target_id}:{mut.field}",
                schema="state_mutation",
                payload={
                    "op": op,
                    "target_kind": kind,
                    "target_id": mut.target_id,
                    "field": mut.field,
                },
                logical_time=now.as_tuple(),
            )
        )

    def _run_endogenous_triggers(
        self,
        tick: int,
        now_p6: SuperdenseTime,
        tick_facts: list[Fact],
    ) -> SuperdenseTime:
        """Evaluate endogenous trigger_emit rules in a bounded superdense microstep loop."""
        triggers = [
            ev
            for ev in _flatten_events_spec(self._world_spec.get("events", []) or [])
            if isinstance(ev, Mapping)
            and (ev.get("kind") == "trigger_emit" or "guard" in ev)
        ]
        if not triggers:
            return now_p6

        cur = now_p6
        last_ev_id = ""
        fired_once_keys: set[str] = set()

        while True:
            env = {
                "public": self._public_state,
                "balances": self._ledger.all_balances(),
                "tick": tick,
                "microstep": cur.microstep,
            }
            triggered_any = False
            for idx, trig in enumerate(triggers):
                trig_id = str(trig.get("event_id") or trig.get("id") or f"trig_{idx}")
                repeatable = bool(trig.get("repeatable", False))
                if not repeatable and trig_id in fired_once_keys:
                    continue
                guard = str(trig.get("guard", trig.get("condition", "False")))
                try:
                    fires = bool(self._expr_eval.evaluate(guard, env))
                except SafeExprError:
                    fires = False
                if not fires:
                    continue

                triggered_any = True
                if not repeatable:
                    fired_once_keys.add(trig_id)

                next_time = cur.next_microstep()
                ev_id = f"trig:{tick}:{trig_id}:m{next_time.microstep}"
                ev = ScheduledEvent(
                    event_id=ev_id,
                    target_time=next_time.as_tuple(),
                    topic=str(trig.get("topic", "public_patch")),
                    payload=copy.deepcopy(dict(trig.get("payload", {}))),
                    source_id=trig_id,
                )
                # Enforces max_microsteps & max_events_per_tick with causal chain!
                self._event_queue.schedule(
                    ev,
                    cur,
                    cause_event_id=last_ev_id,
                    cause_reason=f"guard:{guard}",
                )
                popped = self._event_queue.pop_due(next_time)
                for pev in popped:
                    self._handle_exogenous_event(pev, next_time, tick_facts)
                    # Optional public_state update expression on trigger
                    if "update_field" in trig and "update_expr" in trig:
                        val = self._expr_eval.evaluate(str(trig["update_expr"]), env)
                        self._public_state[str(trig["update_field"])] = val
                    last_ev_id = pev.event_id
                cur = next_time

            if not triggered_any:
                break

        return cur

    def _compute_tick_metrics(
        self,
        *,
        tick: int,
        active_agent_ids: Sequence[str],
        outcomes: Sequence[Outcome],
        postings: Sequence[JournalEntry],
        funnel_metrics: Mapping[str, int],
    ) -> dict[str, Any]:
        status_counts: dict[str, int] = {}
        total_filled = 0
        for out in outcomes:
            status_counts[out.status] = status_counts.get(out.status, 0) + 1
            total_filled += int(out.filled_qty)

        total_volume_by_asset: dict[str, int] = {}
        for entry in postings:
            pos_sum = sum(leg.delta for leg in entry.legs if leg.delta > 0)
            total_volume_by_asset[entry.asset] = (
                total_volume_by_asset.get(entry.asset, 0) + pos_sum
            )

        metrics: dict[str, Any] = {
            "tick": tick,
            "active_agents": len(active_agent_ids),
            "outcomes_total": len(outcomes),
            "filled_qty_total": total_filled,
            "rejected_count": status_counts.get("REJECTED", 0),
            "postings_count": len(postings),
            "funnel_delivered": int(
                funnel_metrics.get("delivered_count", funnel_metrics.get("delivered", 0))
            ),
            "funnel_absorbed": int(
                funnel_metrics.get("absorbed_count", funnel_metrics.get("absorbed", 0))
            ),
        }
        for asset in sorted(self._ledger._asset_kinds):
            metrics[f"ledger_total_{asset}"] = self._ledger.total_supply(asset)
            metrics[f"volume_{asset}"] = total_volume_by_asset.get(asset, 0)

        # Evaluate declared metric expressions (if any)
        eval_section = self._world_spec.get("evaluation")
        declared_metrics = self._world_spec.get("metrics") or (
            eval_section.get("metrics") if isinstance(eval_section, Mapping) else []
        ) or []
        metric_env = {
            "public": self._public_state,
            "balances": self._ledger.all_balances(),
            "tick": tick,
            "outcomes_total": len(outcomes),
            "filled_qty_total": total_filled,
            "rejected_count": status_counts.get("REJECTED", 0),
        }
        if isinstance(declared_metrics, Mapping):
            for mname, mexpr in sorted(declared_metrics.items()):
                if isinstance(mexpr, str):
                    try:
                        metrics[str(mname)] = self._expr_eval.evaluate(mexpr, metric_env)
                    except SafeExprError:
                        pass
        elif isinstance(declared_metrics, Sequence):
            for mitem in declared_metrics:
                if isinstance(mitem, Mapping) and "name" in mitem and "expr" in mitem:
                    try:
                        metrics[str(mitem["name"])] = self._expr_eval.evaluate(
                            str(mitem["expr"]), metric_env
                        )
                    except SafeExprError:
                        pass

        return metrics

    # ------------------------------------------------------------------
    # Public Run API
    # ------------------------------------------------------------------

    def run(
        self,
        ticks: int,
        *,
        visit_order_fn: Callable[[int, list[str]], Sequence[str]] | None = None,
    ) -> SimulationResult:
        """Execute `ticks` logical ticks and return a complete SimulationResult."""
        if ticks < 0:
            raise ValueError(f"ticks must be >= 0, got {ticks}")
        t0 = time.perf_counter()
        last_snap: SemanticSnapshot | None = None

        for _ in range(ticks):
            cur_tick = self._next_tick
            visit_order = (
                visit_order_fn(cur_tick, list(self._agent_ids))
                if visit_order_fn is not None
                else None
            )
            last_snap = self.step_tick(cur_tick, agent_visit_order=visit_order)

        if last_snap is None:
            last_snap = self._build_snapshot(
                SuperdenseTime(max(0, self._next_tick - 1), 6, 0),
                self._metrics_history[-1] if self._metrics_history else {},
            )

        elapsed = time.perf_counter() - t0
        return SimulationResult(
            world_id=self.world_id,
            ticks_run=len(self._merkle.tick_digests),
            final_snapshot=last_snap,
            trajectory_digests=list(self._merkle.tick_digests),
            merkle_root=self._merkle.merkle_root,
            metrics_history=copy.deepcopy(self._metrics_history),
            facts_count=len(self._facts),
            invariant_violations=list(self._invariant_violations),
            oracle_tape=self.oracle_tape,
            elapsed_sec=elapsed,
            checkpoints={k: v.clone() for k, v in self._checkpoints.items()},
            facts=list(self._facts),
        )

    # ------------------------------------------------------------------
    # Counterfactual Paired Experiment API (CRN)
    # ------------------------------------------------------------------

    def _apply_intervention_patch(self, patch: Mapping[str, Any]) -> None:
        """Apply an institutional/state intervention cleanly to a forked engine."""
        for key, val in sorted(patch.items()):
            if key == "institutions" and isinstance(val, Mapping):
                for iid, icfg in sorted(val.items()):
                    inst = self._institutions.get(str(iid))
                    if inst is None or not isinstance(icfg, Mapping):
                        continue
                    inst.version = int(icfg.get("version", inst.version + 1))
                    if "params" in icfg and isinstance(icfg["params"], Mapping):
                        _deep_merge_dict(inst.params, icfg["params"])
                    if "kernel" in icfg:
                        inst.kernel_spec = copy.deepcopy(icfg["kernel"])
                    if "admit_gates" in icfg:
                        inst.admit_gates = tuple(str(g) for g in icfg["admit_gates"])
            elif key == "public_state" and isinstance(val, Mapping):
                self._public_state.update(copy.deepcopy(dict(val)))
            elif key == "agent_attrs" and isinstance(val, Mapping):
                for aid, apatch in sorted(val.items()):
                    if aid in self._agent_attrs and isinstance(apatch, Mapping):
                        self._agent_attrs[aid].update(copy.deepcopy(dict(apatch)))
            elif "." in key:
                parts = key.split(".")
                if parts[0] in self._institutions:
                    inst = self._institutions[parts[0]]
                    inst.version += 1
                    if len(parts) >= 3 and parts[1] == "params":
                        _set_nested(inst.params, ".".join(parts[2:]), val)
                    elif len(parts) == 2 and parts[1] == "kernel":
                        inst.kernel_spec = copy.deepcopy(val)
                    else:
                        _set_nested(inst.params, ".".join(parts[1:]), val)
                elif parts[0] == "public_state" and len(parts) >= 2:
                    _set_nested(self._public_state, ".".join(parts[1:]), val)
                else:
                    _set_nested(self._public_state, key, val)
            else:
                self._public_state[key] = copy.deepcopy(val)

    def fork_and_intervene(
        self,
        fork_tick: int,
        intervention_patch: Mapping[str, Any],
        *,
        end_tick: int | None = None,
        coupling_group: str | None = None,
        post_fork_only: bool = False,
        override_policies: Mapping[str, PolicyProtocol] | None = None,
        replay_tape: OracleTape | None = None,
        replay_strict_obs_check: bool = True,
    ) -> CounterfactualResult:
        """Run a CRN paired counterfactual experiment forked at `fork_tick`.

        - Clones exact logical state right before `fork_tick` without mutating `self`.
        - Preserves exact AddressedRNG `coupling_group` across baseline & treatment (CRN).
        - Applies `intervention_patch` ONLY to treatment.
        - Continues both trajectories from `fork_tick` to `end_tick` and returns
          exact per-tick paired differences Delta(t) = Y_treat(t) - Y_ctrl(t),
          separating ``post_fork_deltas`` (``fork_tick <= tick < end_tick``) and
          ``pre_fork_delta_max`` (verified ``== 0.0`` over ``tick < fork_tick``).
        """
        if fork_tick < 0:
            raise ValueError(f"fork_tick must be >= 0, got {fork_tick}")
        target_end = (
            end_tick
            if end_tick is not None
            else max(self._next_tick, fork_tick + 1)
        )
        if target_end < fork_tick:
            raise ValueError(
                f"end_tick ({target_end}) must be >= fork_tick ({fork_tick})"
            )

        eff_coupling = (
            coupling_group
            if coupling_group is not None
            else self.execution_policy.coupling_group
        )

        # Obtain exact pre-fork state without mutating `self`
        if fork_tick in self._pre_tick_states:
            fork_state = self._pre_tick_states[fork_tick]
        else:
            genesis_state = self._pre_tick_states.get(0)
            if genesis_state is None:
                raise RuntimeError(
                    "Fork checkpoints disabled; set save_fork_states=True to fork."
                )
            runner = self._clone_from_state(genesis_state, coupling_group=eff_coupling)
            if fork_tick > 0:
                runner.run(fork_tick)
            fork_state = runner._capture_fork_state()

        baseline_engine = self._clone_from_state(fork_state, coupling_group=eff_coupling)
        treatment_engine = self._clone_from_state(fork_state, coupling_group=eff_coupling)
        if replay_tape is not None:
            treatment_engine._replay_source_tape = OracleTape(
                copy.deepcopy(replay_tape.records),
                behavior_transitions=replay_tape.behavior_transitions,
            )
            treatment_engine._replay_strict_obs_check = bool(replay_strict_obs_check)
            treatment_engine.execution_policy = ExecutionPolicy(
                execution_version=treatment_engine.execution_policy.execution_version,
                backend=treatment_engine.execution_policy.backend,
                partitioner=treatment_engine.execution_policy.partitioner,
                num_shards=treatment_engine.execution_policy.num_shards,
                hub_mirroring=treatment_engine.execution_policy.hub_mirroring,
                logical_observation_lag=treatment_engine.execution_policy.logical_observation_lag,
                oracle_mode=treatment_engine.execution_policy.oracle_mode,
                replay_profile="R1_EXACT_REPLAY",
                coupling_group=treatment_engine.execution_policy.coupling_group,
            )
        if override_policies:
            treatment_engine._override_policies = dict(override_policies)
            treatment_engine._replay_strict_obs_check = bool(replay_strict_obs_check)
        treatment_engine._apply_intervention_patch(intervention_patch)

        remaining_ticks = target_end - fork_tick
        baseline_res = baseline_engine.run(remaining_ticks)
        treatment_res = treatment_engine.run(remaining_ticks)

        all_deltas: list[dict[str, Any]] = []
        post_fork_deltas: list[dict[str, Any]] = []
        pre_fork_delta_max: float = 0.0
        n_steps = min(len(baseline_res.metrics_history), len(treatment_res.metrics_history))
        for idx in range(n_steps):
            b_m = baseline_res.metrics_history[idx]
            t_m = treatment_res.metrics_history[idx]
            tick_num = int(b_m.get("tick", idx))
            if tick_num >= target_end:
                continue
            diff = _compute_paired_delta(t_m, b_m)
            diff["tick"] = tick_num
            all_deltas.append(diff)
            if tick_num < fork_tick:
                for dk, dv in diff.items():
                    if dk != "tick" and isinstance(dv, (int, float)) and not isinstance(dv, bool):
                        pre_fork_delta_max = max(pre_fork_delta_max, abs(float(dv)))
            else:
                post_fork_deltas.append(diff)

        paired_deltas = post_fork_deltas if post_fork_only else all_deltas
        final_delta = (
            {k: v for k, v in post_fork_deltas[-1].items() if k != "tick"}
            if post_fork_deltas
            else {}
        )

        return CounterfactualResult(
            fork_tick=fork_tick,
            end_tick=target_end,
            coupling_group=eff_coupling,
            intervention_patch=copy.deepcopy(dict(intervention_patch)),
            baseline=baseline_res,
            treatment=treatment_res,
            paired_deltas=paired_deltas,
            final_delta=final_delta,
            post_fork_deltas=post_fork_deltas,
            pre_fork_delta_max=pre_fork_delta_max,
        )

    # ------------------------------------------------------------------
    # Theorem 1: Agent Visit-Order Invariance / Schedule Independence Helper
    # ------------------------------------------------------------------

    @classmethod
    def verify_agent_visit_order_invariance(
        cls,
        compiled_world: Any,
        ticks: int,
        *,
        execution_policy: ExecutionPolicy | Mapping[str, Any] | None = None,
        policies: Mapping[str, PolicyProtocol] | PolicyProtocol | None = None,
        agil_pack_dir: str | None = None,
        kernel_registry: KernelRegistry | None = None,
        shuffle_seed: int = 999,
    ) -> ScheduleIndependenceReport:
        """Verify agent visit-order invariance using isolated deep-copied policies (P2-05)."""
        seq_engine = cls(
            compiled_world=compiled_world,
            execution_policy=execution_policy,
            policies=_safe_deepcopy_policies(policies),
            agil_pack_dir=agil_pack_dir,
            kernel_registry=kernel_registry,
        )
        seq_res = seq_engine.run(ticks)

        reord_engine = cls(
            compiled_world=compiled_world,
            execution_policy=execution_policy,
            policies=_safe_deepcopy_policies(policies),
            agil_pack_dir=agil_pack_dir,
            kernel_registry=kernel_registry,
        )

        def _shuffled_shard_order(tick_idx: int, ids: list[str]) -> list[str]:
            # Alternate reverse order and multi-shard permuted order every tick
            if tick_idx % 2 == 0:
                return list(reversed(ids))
            prng = random.Random(shuffle_seed + tick_idx)
            permuted = list(ids)
            prng.shuffle(permuted)
            return permuted

        reord_res = reord_engine.run(ticks, visit_order_fn=_shuffled_shard_order)

        first_div: int | None = None
        for idx, (d1, d2) in enumerate(
            zip(seq_res.trajectory_digests, reord_res.trajectory_digests)
        ):
            if d1 != d2:
                first_div = idx
                break
        if first_div is None and len(seq_res.trajectory_digests) != len(
            reord_res.trajectory_digests
        ):
            first_div = min(
                len(seq_res.trajectory_digests), len(reord_res.trajectory_digests)
            )

        digests_match = first_div is None
        roots_match = seq_res.merkle_root == reord_res.merkle_root

        return ScheduleIndependenceReport(
            equivalent=digests_match and roots_match,
            merkle_root_sequential=seq_res.merkle_root,
            merkle_root_reordered=reord_res.merkle_root,
            tick_digests_match=digests_match,
            first_divergence_tick=first_div,
            sequential_result=seq_res,
            reordered_result=reord_res,
        )

    @classmethod
    def verify_schedule_independence(
        cls,
        compiled_world: Any,
        ticks: int,
        *,
        execution_policy: ExecutionPolicy | Mapping[str, Any] | None = None,
        policies: Mapping[str, PolicyProtocol] | PolicyProtocol | None = None,
        agil_pack_dir: str | None = None,
        kernel_registry: KernelRegistry | None = None,
        shuffle_seed: int = 999,
    ) -> ScheduleIndependenceReport:
        """Alias for verify_agent_visit_order_invariance (backward-compatible Theorem 1 helper)."""
        return cls.verify_agent_visit_order_invariance(
            compiled_world=compiled_world,
            ticks=ticks,
            execution_policy=execution_policy,
            policies=policies,
            agil_pack_dir=agil_pack_dir,
            kernel_registry=kernel_registry,
            shuffle_seed=shuffle_seed,
        )


__all__ = [
    "InvariantViolationError",
    "AuthorizationViolationError",
    "SimulationResult",
    "CounterfactualResult",
    "BoundIntent",
    "ScheduleIndependenceReport",
    "ReferenceEngine",
]
