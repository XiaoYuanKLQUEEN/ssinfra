"""Distributed Lowering Bridge from SocietyIR v1.0-beta to ssinfra Physical Execution Plans.

Translates a compiled SocietyIR world + ExecutionPolicy into a concrete, verifiable
ssinfra distributed lowering specification:
  1. Mechanism-Aware Staleness Classification (Theorem 3, Section 11):
       STRICT_LOGICAL_BATCH | EXPLICIT_ORDER | STRICT_CONSISTENT_OR_QUOTA |
       DYNAMIC_TIGHTEN | BOUNDED_STALENESS_OK
  2. Weighted Community Micro-Shard Graph Hints (for ssinfra.coordinator.partitioner)
  3. Versioned Read-Only HubMirror Descriptors (for ssinfra.coordinator.hub_router)
  4. System15Adapter Cognitive-Mode-to-Hardware Routing Contract (Kahneman 2011;
     explicitly forbids silent GPU-load cognitive downgrades!)
  5. WAL + Merkle Logical Checkpoint Alignment & Theorem 1 Precondition Verification.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Mapping, Sequence

from societyir.schema.types import (
    ExecutionPolicy,
    KERNEL_FAMILIES,
    KernelProperties,
    StalenessClass,
)


class LoweringError(ValueError):
    """Raised when distributed lowering violates staleness monotonicity or contract invariants."""


@dataclass(frozen=True)
class ConsistencyContract:
    """Multi-dimensional consistency contract lowered from an institution's mechanism class."""

    max_lag: int
    requires_total_order: bool
    requires_batch_barrier: bool
    resource_isolation: str
    quota_proof: tuple[str, ...] = ()


_K8_NONLINEAR_MODES: frozenset[str] = frozenset(
    {
        "complex_contagion",
        "contagion",
        "cpr_harvest_sanction",
        "cpr",
        "complex",
        "threshold",
        "cascade",
        "critical",
    }
)


_STALENESS_STRICTNESS: dict[StalenessClass, int] = {
    StalenessClass.EXPLICIT_ORDER: 0,
    StalenessClass.STRICT_LOGICAL_BATCH: 1,
    StalenessClass.STRICT_CONSISTENT_OR_QUOTA: 2,
    StalenessClass.DYNAMIC_TIGHTEN: 3,
    StalenessClass.BOUNDED_STALENESS_OK: 4,
}

_KERNEL_DEFAULT_STALENESS: dict[str, StalenessClass] = {
    "std.formula_budgeted@1": StalenessClass.STRICT_CONSISTENT_OR_QUOTA,
    "std.allocate.capacity@1": StalenessClass.STRICT_CONSISTENT_OR_QUOTA,
    "std.auction.uniform_call@1": StalenessClass.STRICT_LOGICAL_BATCH,
    "std.lob.continuous@1": StalenessClass.EXPLICIT_ORDER,
    "std.match.bilateral@1": StalenessClass.STRICT_LOGICAL_BATCH,
    "std.rank.feed_exposure@1": StalenessClass.DYNAMIC_TIGHTEN,
    "std.vote.collective@1": StalenessClass.STRICT_LOGICAL_BATCH,
    "std.flow.contagion@1": StalenessClass.BOUNDED_STALENESS_OK,
    "std.auction.sealed_bid@1": StalenessClass.STRICT_LOGICAL_BATCH,
    "std.protocol.bargain@1": StalenessClass.EXPLICIT_ORDER,
    "std.network.rewire@1": StalenessClass.STRICT_LOGICAL_BATCH,
    "std.match.posted_offer@1": StalenessClass.STRICT_LOGICAL_BATCH,
    "std.finance.balance_sheet@1": StalenessClass.STRICT_LOGICAL_BATCH,
    "std.aggregate.cross_section@1": StalenessClass.STRICT_LOGICAL_BATCH,
}

_STALENESS_MAX_LAG: dict[StalenessClass, int] = {
    StalenessClass.EXPLICIT_ORDER: 0,
    StalenessClass.STRICT_LOGICAL_BATCH: 0,
    StalenessClass.STRICT_CONSISTENT_OR_QUOTA: 0,
    StalenessClass.DYNAMIC_TIGHTEN: 1,
    StalenessClass.BOUNDED_STALENESS_OK: 2,
}


def _stricter(a: StalenessClass, b: StalenessClass) -> StalenessClass:
    return a if _STALENESS_STRICTNESS[a] <= _STALENESS_STRICTNESS[b] else b


def _parse_staleness(value: StalenessClass | str | None) -> StalenessClass | None:
    if value is None:
        return None
    if isinstance(value, StalenessClass):
        return value
    s = str(value).strip()
    if not s:
        return None
    return StalenessClass(s)


def _normalize_kernel_name(raw: Any) -> str:
    if not raw:
        return "custom"
    s = str(raw).strip()
    if s in KERNEL_FAMILIES:
        return KERNEL_FAMILIES[s]
    upper = s.upper()
    if upper in KERNEL_FAMILIES:
        return KERNEL_FAMILIES[upper]
    return s


def _extract_world_dict(compiled_world: Any) -> dict[str, Any]:
    """Extract normalized dictionary view from either CompiledWorld or raw spec dict."""
    if isinstance(compiled_world, Mapping):
        return dict(compiled_world)
    for attr in ("canonical_spec", "spec", "world_spec", "raw_spec"):
        val = getattr(compiled_world, attr, None)
        if isinstance(val, Mapping):
            return dict(val)
    if is_dataclass(compiled_world) and not isinstance(compiled_world, type):
        return asdict(compiled_world)
    out: dict[str, Any] = {}
    for attr in (
        "world_id",
        "institutions",
        "resources",
        "communication",
        "graphs",
        "layers",
        "population",
        "observations",
        "invariants",
        "effects",
        "conflicts",
        "conflict_groups",
        "clock",
    ):
        val = getattr(compiled_world, attr, None)
        if val is not None:
            out[attr] = val
    return out


def _get_institutions_map(compiled_world: Any, world_dict: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    insts = getattr(compiled_world, "institutions", None)
    if insts is None:
        insts = world_dict.get("institutions", {})
    result: dict[str, dict[str, Any]] = {}
    if isinstance(insts, Mapping):
        for iid, spec in insts.items():
            if isinstance(spec, Mapping):
                result[str(iid)] = dict(spec)
            elif is_dataclass(spec) and not isinstance(spec, type):
                result[str(iid)] = asdict(spec)
            else:
                result[str(iid)] = {"raw": spec}
    elif isinstance(insts, (list, tuple)):
        for idx, spec in enumerate(insts):
            if isinstance(spec, Mapping):
                iid = str(spec.get("id") or spec.get("institution_id") or f"inst_{idx}")
                result[iid] = dict(spec)
    return result


def _inspect_combinator_tree(
    node: Any,
    *,
    kernel_registry: Any | None,
    conserved_resources: frozenset[str],
) -> dict[str, Any]:
    """Recursively inspect combinator nodes so nested K4/K7/K8/fixpoint properties are never lost."""
    if isinstance(node, str):
        kid = _normalize_kernel_name(node)
        kprops = _resolve_kernel_props(kid, kernel_registry)
        k_default = _KERNEL_DEFAULT_STALENESS.get(kid, StalenessClass.STRICT_LOGICAL_BATCH)
        cls = _stricter(k_default, kprops.staleness_class) if kprops is not None else k_default
        order_sensitive = (
            cls == StalenessClass.EXPLICIT_ORDER
            or (kprops is not None and (kprops.input_semantics in ("ordered_stream", "ordered_sequence") or not kprops.permutation_invariant))
        )
        if order_sensitive:
            cls = _stricter(cls, StalenessClass.EXPLICIT_ORDER)
        return {
            "staleness": cls,
            "deterministic": kprops.deterministic if kprops is not None else True,
            "permutation_invariant": not order_sensitive and (kprops.permutation_invariant if kprops is not None else True),
            "resource_scope": set(kprops.resource_scope) if kprops is not None else set(),
            "partition_keys": list(kprops.partitionable_by) if kprops is not None else [],
            "reasons": [f"child_kernel({kid})={cls.value}"],
        }

    if not isinstance(node, Mapping):
        return {
            "staleness": StalenessClass.STRICT_LOGICAL_BATCH,
            "deterministic": True,
            "permutation_invariant": True,
            "resource_scope": set(),
            "partition_keys": [],
            "reasons": [],
        }

    if isinstance(node.get("combinator"), Mapping):
        sub_res = _inspect_combinator_tree(
            node["combinator"],
            kernel_registry=kernel_registry,
            conserved_resources=conserved_resources,
        )
        extra_scope = {str(r) for r in (node.get("resource_scope") or ())}
        sub_res["resource_scope"].update(extra_scope)
        exp_cls = _parse_staleness(node.get("staleness_class"))
        if exp_cls is not None:
            sub_res["staleness"] = _stricter(sub_res["staleness"], exp_cls)
            sub_res["reasons"].append(f"explicit_staleness={exp_cls.value}")
        return sub_res

    if isinstance(node.get("combinator_spec"), Mapping):
        return _inspect_combinator_tree(
            node["combinator_spec"],
            kernel_registry=kernel_registry,
            conserved_resources=conserved_resources,
        )

    op = str(node.get("op", node.get("combinator", ""))).lower()
    if op in ("sequential", "parallel", "groupby", "group_by", "fixpoint", "bounded_fixpoint"):
        children: list[Any] = []
        if op == "sequential":
            children = list(node.get("steps") or node.get("stages") or node.get("kernels") or [])
        elif op == "parallel":
            children = list(node.get("branches") or node.get("kernels") or [])
        else:
            inner = node.get("inner", node.get("body", node.get("kernel")))
            if inner is not None:
                children = [inner]

        child_results = [
            _inspect_combinator_tree(
                ch,
                kernel_registry=kernel_registry,
                conserved_resources=conserved_resources,
            )
            for ch in children
        ]
        if not child_results:
            combined_cls = StalenessClass.STRICT_LOGICAL_BATCH
            all_det = True
            all_perm = True
            scope: set[str] = set()
            part_keys: list[str] = []
            reasons: list[str] = [f"combinator({op})->STRICT_LOGICAL_BATCH"]
        else:
            combined_cls = child_results[0]["staleness"]
            for cr in child_results[1:]:
                combined_cls = _stricter(combined_cls, cr["staleness"])
            all_det = all(cr["deterministic"] for cr in child_results)
            all_perm = all(cr["permutation_invariant"] for cr in child_results)
            scope = set().union(*(cr["resource_scope"] for cr in child_results))
            part_keys = list(child_results[0]["partition_keys"])
            for cr in child_results[1:]:
                cr_set = set(cr["partition_keys"])
                part_keys = [k for k in part_keys if k in cr_set]
            reasons = [r for cr in child_results for r in cr["reasons"]]

        if op in ("groupby", "group_by"):
            gkey = str(node.get("key", node.get("group_key", ""))).strip()
            if gkey and gkey not in part_keys:
                part_keys = [gkey] + part_keys
        if op in ("fixpoint", "bounded_fixpoint"):
            # Tighten with STRICT_LOGICAL_BATCH while preserving child EXPLICIT_ORDER!
            combined_cls = _stricter(combined_cls, StalenessClass.STRICT_LOGICAL_BATCH)
            reasons.append("fixpoint_feedback->STRICT_LOGICAL_BATCH")

        extra_scope = {str(r) for r in (node.get("resource_scope") or ())}
        scope.update(extra_scope)
        exp_cls = _parse_staleness(node.get("staleness_class"))
        if exp_cls is not None:
            combined_cls = _stricter(combined_cls, exp_cls)
            reasons.append(f"explicit_staleness={exp_cls.value}")

        return {
            "staleness": combined_cls,
            "deterministic": all_det,
            "permutation_invariant": all_perm,
            "resource_scope": scope,
            "partition_keys": part_keys,
            "reasons": reasons,
        }

    # Leaf dict step with kernel / kernel_id
    kid = _normalize_kernel_name(node.get("kernel") or node.get("kernel_id"))
    kprops = _resolve_kernel_props(kid, kernel_registry)
    leaf = classify_institution_staleness(
        str(node.get("id", kid)),
        node,
        kernel_props=kprops,
        conserved_resources=conserved_resources,
        kernel_registry=kernel_registry,
    )
    return {
        "staleness": StalenessClass(leaf["staleness_class"]),
        "deterministic": bool(leaf["deterministic"]),
        "permutation_invariant": bool(leaf["permutation_invariant"]),
        "resource_scope": set(leaf["resource_scope"]),
        "partition_keys": list(leaf["partitionable_by"]),
        "reasons": list(leaf["reasons"]),
    }


def classify_institution_staleness(
    inst_id: str,
    inst_spec: Mapping[str, Any],
    *,
    kernel_props: KernelProperties | None = None,
    conserved_resources: frozenset[str] = frozenset(),
    compiled_staleness: StalenessClass | str | None = None,
    kernel_registry: Any | None = None,
) -> dict[str, Any]:
    """Classify an institution into its Mechanism-Aware Staleness class (Theorem 3).

    Enforces strict staleness monotonicity: lowering consumes ``compiled_staleness``,
    explicit ``inst_spec["staleness_class"]``, kernel defaults, and recursive
    combinator sub-steps, taking the STRICTEST class across all sources and raising
    ``LoweringError("STALENESS_RELAXATION")`` if relaxation is ever attempted.
    """
    has_combinator = (
        isinstance(inst_spec.get("combinator"), Mapping)
        or isinstance(inst_spec.get("combinator_spec"), Mapping)
        or "op" in inst_spec
    )
    raw_kid = (
        inst_spec.get("kernel")
        or inst_spec.get("kernel_id")
        or (kernel_props.kernel_id if kernel_props is not None else None)
    )
    kernel_id = _normalize_kernel_name(raw_kid) if raw_kid else (
        "combinator" if has_combinator else "custom"
    )
    params = dict(inst_spec.get("params", {}) or {})
    explicit_scope = tuple(str(r) for r in (inst_spec.get("resource_scope") or ()))
    props_scope = tuple(kernel_props.resource_scope) if kernel_props is not None else ()

    compiled_cls = _parse_staleness(compiled_staleness)
    explicit_cls = _parse_staleness(inst_spec.get("staleness_class"))

    if kernel_props is None and raw_kid and not has_combinator:
        kernel_props = _resolve_kernel_props(kernel_id, kernel_registry)
        props_scope = tuple(kernel_props.resource_scope) if kernel_props is not None else ()

    table_default = _KERNEL_DEFAULT_STALENESS.get(
        kernel_id, StalenessClass.STRICT_LOGICAL_BATCH
    )
    if kernel_props is not None:
        # Take the STRICTER of table default and runtime kernel_props (prevents K6 relaxation!)
        base_class = (
            _stricter(table_default, kernel_props.staleness_class)
            if kernel_id in _KERNEL_DEFAULT_STALENESS
            else kernel_props.staleness_class
        )
        input_sem = kernel_props.input_semantics
        perm_inv = kernel_props.permutation_invariant
        part_keys = tuple(kernel_props.partitionable_by)
        tie_break = kernel_props.tie_break
        deterministic = kernel_props.deterministic
    else:
        base_class = table_default
        input_sem = (
            "ordered_stream"
            if base_class == StalenessClass.EXPLICIT_ORDER
            else "multiset"
        )
        perm_inv = base_class != StalenessClass.EXPLICIT_ORDER
        part_keys = tuple(str(k) for k in (inst_spec.get("partitionable_by") or ()))
        tie_break = str(params.get("tie_break", "addressed_lottery"))
        deterministic = True

    reasons: list[str] = (
        [] if (has_combinator and not raw_kid) else [f"kernel_default={base_class.value} ({kernel_id})"]
    )
    final_class = base_class
    comb_scope: set[str] = set()

    # Recursive combinator inspection (preserves nested K4 EXPLICIT_ORDER, K7, K8, fixpoint)
    if has_combinator:
        comb_node = (
            inst_spec.get("combinator")
            if isinstance(inst_spec.get("combinator"), Mapping)
            else (
                inst_spec.get("combinator_spec")
                if isinstance(inst_spec.get("combinator_spec"), Mapping)
                else inst_spec
            )
        )
        comb_info = _inspect_combinator_tree(
            comb_node,
            kernel_registry=kernel_registry,
            conserved_resources=conserved_resources,
        )
        final_class = (
            comb_info["staleness"]
            if not raw_kid
            else _stricter(final_class, comb_info["staleness"])
        )
        deterministic = deterministic and bool(comb_info["deterministic"])
        perm_inv = perm_inv and bool(comb_info["permutation_invariant"])
        comb_scope = set(comb_info["resource_scope"])
        if comb_info["partition_keys"] and not part_keys:
            part_keys = tuple(comb_info["partition_keys"])
        reasons.extend(comb_info["reasons"])
    elif "combinator" in inst_spec:
        comb = str(inst_spec["combinator"]).lower()
        if comb in ("bounded_fixpoint", "fixpoint"):
            final_class = _stricter(final_class, StalenessClass.STRICT_LOGICAL_BATCH)
            reasons.append("fixpoint_feedback->STRICT_LOGICAL_BATCH")

    resource_scope = tuple(sorted(set(explicit_scope) | set(props_scope) | comb_scope))

    # Rule 1: Any order-sensitive / non-permutation-invariant kernel requires EXPLICIT_ORDER
    if input_sem in ("ordered_stream", "ordered_sequence") or not perm_inv:
        final_class = _stricter(final_class, StalenessClass.EXPLICIT_ORDER)
        reasons.append("order_sensitive_stream->EXPLICIT_ORDER")

    # Rule 2: Voting, governance, or rule-enactment triggers STRICT_LOGICAL_BATCH
    if kernel_id.startswith("std.vote") or inst_spec.get("enacts_rule"):
        final_class = _stricter(final_class, StalenessClass.STRICT_LOGICAL_BATCH)
        reasons.append("discontinuous_collective_threshold->STRICT_LOGICAL_BATCH")

    # Rule 3: Contagion / CPR / nonlinear diffusion -> DYNAMIC_TIGHTEN
    if kernel_id.startswith("std.flow"):
        mode = str(
            params.get("mode", params.get("contagion_mode", "complex_contagion"))
        ).lower()
        if mode in _K8_NONLINEAR_MODES:
            final_class = _stricter(final_class, StalenessClass.DYNAMIC_TIGHTEN)
            reasons.append(f"nonlinear_contagion({mode})->DYNAMIC_TIGHTEN")

    # Rule 4: Shared conserved/capacitated resources without partition key -> STRICT_CONSISTENT_OR_QUOTA
    shared_conserved = sorted(set(resource_scope) & set(conserved_resources))
    if shared_conserved and not part_keys:
        final_class = _stricter(final_class, StalenessClass.STRICT_CONSISTENT_OR_QUOTA)
        reasons.append(
            f"shared_conserved_scope({','.join(shared_conserved)})->STRICT_CONSISTENT_OR_QUOTA"
        )

    # Rule 5: Incorporate explicit spec staleness_class and compiler-tightened staleness_map
    if explicit_cls is not None:
        final_class = _stricter(final_class, explicit_cls)
        reasons.append(f"explicit_spec_staleness={explicit_cls.value}")

    if compiled_cls is not None:
        final_class = _stricter(final_class, compiled_cls)
        reasons.append(f"compiled_staleness={compiled_cls.value}")

    # Monotonicity assertion (Theorem 3): lowered class MUST NEVER relax compiled or explicit class
    if (
        compiled_cls is not None
        and _STALENESS_STRICTNESS[final_class] > _STALENESS_STRICTNESS[compiled_cls]
    ):
        raise LoweringError(
            f"STALENESS_RELAXATION: institution {inst_id!r} lowered to {final_class.value} "
            f"which relaxes compiled staleness {compiled_cls.value}"
        )
    if (
        explicit_cls is not None
        and _STALENESS_STRICTNESS[final_class] > _STALENESS_STRICTNESS[explicit_cls]
    ):
        raise LoweringError(
            f"STALENESS_RELAXATION: institution {inst_id!r} lowered to {final_class.value} "
            f"which relaxes explicit staleness {explicit_cls.value}"
        )

    max_safe_s = _STALENESS_MAX_LAG[final_class]
    requires_batch_barrier = final_class in (
        StalenessClass.EXPLICIT_ORDER,
        StalenessClass.STRICT_LOGICAL_BATCH,
        StalenessClass.STRICT_CONSISTENT_OR_QUOTA,
    )
    requires_total_order = final_class == StalenessClass.EXPLICIT_ORDER
    quota_eligible = (
        final_class == StalenessClass.STRICT_CONSISTENT_OR_QUOTA and bool(part_keys)
    )
    if quota_eligible:
        resource_isolation = "quota_partitioned"
    elif shared_conserved or requires_batch_barrier:
        resource_isolation = "strict_serialized"
    else:
        resource_isolation = "snapshot_bounded"

    contract = ConsistencyContract(
        max_lag=max_safe_s,
        requires_total_order=requires_total_order,
        requires_batch_barrier=requires_batch_barrier,
        resource_isolation=resource_isolation,
        quota_proof=tuple(part_keys) if quota_eligible else (),
    )

    return {
        "institution_id": inst_id,
        "kernel_id": kernel_id,
        "staleness_class": final_class.value,
        "max_safe_staleness_S": max_safe_s,
        "requires_logical_barrier": requires_batch_barrier,
        "requires_explicit_logical_order": requires_total_order,
        "quota_decomposition_eligible": quota_eligible,
        "consistency_contract": asdict(contract),
        "deterministic": deterministic,
        "permutation_invariant": perm_inv,
        "partitionable_by": list(part_keys),
        "resource_scope": list(resource_scope),
        "tie_break": tie_break,
        "logical_order_key": [
            "logical_time",
            "institutional_priority",
            "logical_seq",
            "intent_id",
        ],
        "reasons": reasons,
    }


def _resolve_kernel_props(
    kernel_id: str,
    kernel_registry: Any | None,
) -> KernelProperties | None:
    if kernel_registry is None:
        try:
            from societyir.kernels import DEFAULT_KERNEL_REGISTRY

            kernel_registry = DEFAULT_KERNEL_REGISTRY
        except Exception:
            kernel_registry = None
    if kernel_registry is not None and hasattr(kernel_registry, "properties"):
        try:
            return kernel_registry.properties(kernel_id)
        except Exception:
            return None
    return None


def lower_to_ssinfra_plan(
    compiled_world: Any,
    execution_policy: ExecutionPolicy | Mapping[str, Any] | None = None,
    *,
    kernel_registry: Any | None = None,
) -> dict[str, Any]:
    """Lower a compiled SocietyIR world + ExecutionPolicy into an ssinfra physical plan."""
    if execution_policy is None:
        policy = ExecutionPolicy()
    elif isinstance(execution_policy, ExecutionPolicy):
        policy = execution_policy
    elif isinstance(execution_policy, Mapping):
        policy = ExecutionPolicy(**dict(execution_policy))
    else:
        raise TypeError(
            f"execution_policy must be ExecutionPolicy or Mapping, got {type(execution_policy).__name__}"
        )

    world_dict = _extract_world_dict(compiled_world)
    world_id = str(
        getattr(compiled_world, "world_id", None)
        or world_dict.get("world_id")
        or world_dict.get("id")
        or "unnamed_world"
    )

    # Identify conserved/capacitated resources for write-skew & staleness tightening
    resources_spec = world_dict.get("resources", {}) or {}
    conserved_resources: set[str] = set()
    if isinstance(resources_spec, Mapping):
        res_entries = list(resources_spec.items())
    elif isinstance(resources_spec, Sequence) and not isinstance(resources_spec, (str, bytes)):
        res_entries = [
            (str(rcfg.get("name") or rcfg.get("resource_id") or rcfg.get("asset") or f"res_{i}"), rcfg)
            for i, rcfg in enumerate(resources_spec)
            if isinstance(rcfg, Mapping)
        ]
    else:
        res_entries = []
    for rname, rcfg in res_entries:
        kind = "CONSERVED"
        if isinstance(rcfg, Mapping):
            kind = str(rcfg.get("kind", rcfg.get("ledger_kind", "CONSERVED"))).upper()
            asset = str(rcfg.get("asset", ""))
            if asset and kind in ("CONSERVED", "CAPACITATED"):
                conserved_resources.add(asset)
        if kind in ("CONSERVED", "CAPACITATED"):
            conserved_resources.add(str(rname))

    # Consume compiler-inferred staleness_map (monotonicity source of truth)
    compiled_staleness_map: dict[str, Any] = {}
    raw_smap = getattr(compiled_world, "staleness_map", None)
    if not isinstance(raw_smap, Mapping):
        eff_rep = getattr(compiled_world, "effect_report", None)
        raw_smap = getattr(eff_rep, "staleness_map", None) if eff_rep is not None else None
    if isinstance(raw_smap, Mapping):
        compiled_staleness_map = dict(raw_smap)

    # 1. Classify every institution by Mechanism-Aware Staleness
    inst_map = _get_institutions_map(compiled_world, world_dict)
    mechanism_staleness: dict[str, dict[str, Any]] = {}
    consistency_contracts: dict[str, dict[str, Any]] = {}
    strictest_class: StalenessClass | None = None
    resource_to_institutions: dict[str, list[str]] = {}
    all_deterministic = True

    for iid in sorted(inst_map):
        ispec = inst_map[iid]
        kid = _normalize_kernel_name(ispec.get("kernel") or ispec.get("kernel_id") or "custom")
        kprops = _resolve_kernel_props(kid, kernel_registry)
        compiled_st = compiled_staleness_map.get(iid)
        entry = classify_institution_staleness(
            iid,
            ispec,
            kernel_props=kprops,
            conserved_resources=frozenset(conserved_resources),
            compiled_staleness=compiled_st,
            kernel_registry=kernel_registry,
        )
        s_cls = StalenessClass(entry["staleness_class"])
        compiled_cls = _parse_staleness(compiled_st)
        if (
            compiled_cls is not None
            and _STALENESS_STRICTNESS[s_cls] > _STALENESS_STRICTNESS[compiled_cls]
        ):
            raise LoweringError(
                f"STALENESS_RELAXATION: institution {iid!r} lowered to {s_cls.value} "
                f"which relaxes compiled staleness {compiled_cls.value}"
            )
        mechanism_staleness[iid] = entry
        consistency_contracts[iid] = entry["consistency_contract"]
        strictest_class = s_cls if strictest_class is None else _stricter(strictest_class, s_cls)
        if not entry["deterministic"]:
            all_deterministic = False
        for res in entry["resource_scope"]:
            resource_to_institutions.setdefault(res, []).append(iid)

    # Detect cross-institution resource serialization groups (anti write-skew)
    conflict_serialization_groups: list[dict[str, Any]] = []
    for res, iids in sorted(resource_to_institutions.items()):
        if len(iids) > 1:
            conflict_serialization_groups.append(
                {
                    "resource": res,
                    "institutions": sorted(iids),
                    "resolution_strategy": "joint_or_ordered_resolution_barrier",
                }
            )

    effective_max_s = (
        _STALENESS_MAX_LAG[strictest_class] if strictest_class is not None else 0
    )

    # 2. Weighted community shard graph hints (for ssinfra.coordinator.partitioner)
    comm_spec = world_dict.get("communication")
    graphs_spec = world_dict.get("graphs") or world_dict.get("layers")
    if not graphs_spec and isinstance(comm_spec, Mapping):
        graphs_spec = comm_spec.get("layers")
    if not graphs_spec and isinstance(comm_spec, Sequence) and not isinstance(comm_spec, (str, bytes)):
        graphs_spec = comm_spec
    graphs_spec = graphs_spec or {}

    layer_weights: list[dict[str, Any]] = []
    hub_mirrors: list[dict[str, Any]] = []

    raw_obs = world_dict.get("observations")
    obs_entries: list[Mapping[str, Any]] = []
    if isinstance(raw_obs, Mapping):
        obs_entries = [v for v in raw_obs.values() if isinstance(v, Mapping)]
    elif isinstance(raw_obs, Sequence) and not isinstance(raw_obs, (str, bytes)):
        obs_entries = [v for v in raw_obs if isinstance(v, Mapping)]

    obs_field_set: set[str] = set()
    for obs in obs_entries:
        for fkey in (
            "public_fields",
            "visible_public_fields",
            "self_fields",
            "visible_self_fields",
            "fields",
        ):
            fvals = obs.get(fkey)
            if isinstance(fvals, Sequence) and not isinstance(fvals, (str, bytes)):
                for f in fvals:
                    obs_field_set.add(str(f))
    obs_fields = sorted(obs_field_set)

    if isinstance(graphs_spec, Mapping):
        graph_items = sorted(graphs_spec.items())
    elif isinstance(graphs_spec, Sequence) and not isinstance(graphs_spec, (str, bytes)):
        graph_items = [
            (str(g.get("layer_id") or g.get("id") or g.get("name") or f"layer_{i}"), g)
            for i, g in enumerate(graphs_spec)
            if isinstance(g, Mapping)
        ]
    else:
        graph_items = []

    for lname, lspec in graph_items:
        if not isinstance(lspec, Mapping):
            continue
        gen = str(
            lspec.get("generator")
            or lspec.get("topology")
            or lspec.get("type")
            or "unknown"
        )
        # Strong-tie layers get higher community-partition co-location weights
        if gen in ("cliques", "sbm_community", "watts_strogatz_small_world"):
            weight = 1.0
            tie_strength = "strong_community"
        elif gen in ("power_law_hub", "broadcast"):
            weight = 0.25
            tie_strength = "hub_broadcast"
        else:
            weight = 0.5
            tie_strength = "weak_or_dynamic"

        layer_weights.append(
            {
                "layer": lname,
                "generator": gen,
                "partition_weight": weight,
                "tie_strength": tie_strength,
            }
        )

        # 3. Versioned Read-Only HubMirror descriptors for power-law / broadcast layers
        if policy.hub_mirroring and gen in ("power_law_hub", "broadcast", "dynamic_rank_exposure"):
            hub_mirrors.append(
                {
                    "mirror_id": f"hub_mirror:{lname}",
                    "source_layer": lname,
                    "generator": gen,
                    "hub_degree_threshold": int(lspec.get("hub_degree_threshold", 64)),
                    "logical_snapshot_rule": (
                        f"committed_tick - {policy.logical_observation_lag}"
                    ),
                    "projected_fields": obs_fields or ["public_state", "last_broadcast"],
                    "validity_interval_ticks": 1,
                    "read_only": True,
                    "write_authority": "hub_owner_shard_only",
                    "fanin_reducer": "worker_local_histogram_topk",
                }
            )

    # 4. System15Adapter Cognitive-Mode-to-Hardware Routing Contract (Kahneman 2011)
    system15_routing_contract = {
        "adapter": "ssinfra.worker.system15_adapter.System15Adapter",
        "decoupling_invariant": "CognitivePolicy -> RequestedDecisionMode -> PhysicalModelRouting",
        "allow_silent_load_downgrade": False,
        "on_gpu_congestion": "queue_or_backpressure_never_downgrade",
        "cognitive_modes": {
            "system1_fast": {
                "physical_backend": "calibrated_fast_lora_or_logprobs",
                "requires_n_invariant_gate": True,
            },
            "system2_deliberative": {
                "physical_backend": "deliberative_base_llm_chat",
                "fallback_to_system1_on_load": False,
            },
        },
        "oracle_mode": policy.oracle_mode,
        "replay_profile": policy.replay_profile,
        "record_full_oracle_tape": policy.oracle_mode in ("record", "llm", "hybrid")
        or policy.replay_profile == "R1_EXACT_REPLAY",
        "crn_coupling_group": policy.coupling_group,
    }

    # 5. WAL + Merkle Checkpoint Alignment
    checkpoint_wal_alignment = {
        "physical_wal_store": "ssinfra.coordinator.ledger.WalLedger",
        "logical_merkle_ledger": "societyir.semantics.snapshot.MerkleTrajectoryLedger",
        "snapshot_vs_block_separation": "Snapshot(tick, phase) != PhysicalBlockHeight",
        "checkpoint_boundary": "end_of_phase_6_publish",
        "physical_block_hash_scope": [
            "wal_offset",
            "worker_id",
            "lease_id",
            "wall_timestamp",
        ],
        "semantic_digest_scope": [
            "logical_time",
            "public_state",
            "agent_attrs",
            "ledger_balances",
            "institution_versions",
            "pending_events_count",
            "pending_events_digest",
            "metrics",
            "extra_state",
        ],
        "export_triggers_physical_block": False,  # Fixes R1 Bug 2!
        "counterfactual_fork_safe": True,
    }

    # 6. Theorem 1 (Schedule Independence) Precondition Check
    warnings: list[str] = []
    if policy.logical_observation_lag > effective_max_s:
        warnings.append(
            f"Requested logical_observation_lag={policy.logical_observation_lag} exceeds "
            f"strictest mechanism bound max_safe_staleness_S={effective_max_s} "
            f"({strictest_class.value if strictest_class else 'NONE'}); "
            f"strict schedule-independence does NOT hold without explicit error evaluation (Theorem 3)."
        )
    if policy.replay_profile == "R3_DISTRIBUTIONAL":
        warnings.append(
            "replay_profile='R3_DISTRIBUTIONAL' provides distributional replication only, "
            "not bit-exact R1/R2 trajectory identity."
        )
    if not all_deterministic:
        warnings.append("One or more institutions declare deterministic=False.")

    schedule_independence_preconditions = {
        "theorem": "Theorem 1: Schedule Independence (SemTrace(Exec_L1(W)) == SemTrace(Exec_L2(W)))",
        "fixed_logical_snapshot": policy.logical_observation_lag == 0,
        "zero_physical_tie_break": True,
        "deterministic_kernels": all_deterministic,
        "addressed_rng_crn": True,
        "exact_replay_or_seeded": policy.replay_profile
        in ("R1_EXACT_REPLAY", "R2_SEEDED_REEXEC"),
        "staleness_within_mechanism_bound": policy.logical_observation_lag <= effective_max_s,
        "preconditions_satisfied": (
            policy.logical_observation_lag == 0
            and all_deterministic
            and policy.replay_profile in ("R1_EXACT_REPLAY", "R2_SEEDED_REEXEC")
        ),
        "warnings": warnings,
    }

    raw_exec_order = getattr(compiled_world, "execution_order", None)
    execution_order = (
        [str(x) for x in raw_exec_order]
        if isinstance(raw_exec_order, Sequence) and not isinstance(raw_exec_order, (str, bytes))
        else sorted(inst_map.keys())
    )

    return {
        "plan_version": "1.0-beta",
        "world_id": world_id,
        "execution_policy": asdict(policy),
        "mechanism_staleness": mechanism_staleness,
        "consistency_contracts": consistency_contracts,
        "strictest_staleness_class": (
            strictest_class.value
            if strictest_class is not None
            else StalenessClass.STRICT_LOGICAL_BATCH.value
        ),
        "effective_max_staleness_S": effective_max_s,
        "shard_plan": {
            "partitioner": policy.partitioner,
            "num_shards": policy.num_shards,
            "execution_order": execution_order,
            "layer_weights": layer_weights,
            "conflict_serialization_groups": conflict_serialization_groups,
            "intra_shard_lag": 0,
            "cross_shard_max_lag": min(policy.logical_observation_lag, effective_max_s),
            "logical_snapshot_isolation": "previous_committed_tick",
        },
        "hub_mirrors": hub_mirrors,
        "system15_routing_contract": system15_routing_contract,
        "checkpoint_wal_alignment": checkpoint_wal_alignment,
        "schedule_independence_preconditions": schedule_independence_preconditions,
    }


__all__ = [
    "LoweringError",
    "ConsistencyContract",
    "classify_institution_staleness",
    "lower_to_ssinfra_plan",
]
