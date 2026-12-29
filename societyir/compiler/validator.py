"""8-Stage SocietyIR v1.3 Static Compiler & Validator.

Compiles a raw SocietyIR JSON specification dict into an immutable,
statically verified ``CompiledWorld`` ready for ``ReferenceEngine`` or
``lower_to_ssinfra_plan`` (supports v1.0-v1.3 including zero-asset worlds
with omitted or empty ``resources``):

  Stage 1: JSON Schema Draft 2020-12 validation (``societyir_v1.schema.json``)
  Stage 2: Reference & Name Resolution (roles, types, resources, intents,
           observations, graph layers, kernels, macros, dependencies)
  Stage 3: Hygienic L1 Macro Desugaring (``desugar_macros``) + canonical kernel normalization
  Stage 4: Static Formula DSL & Dimensional Unit Typechecking
  Stage 5: Compiler-Inferred Effect & Capability Verification + Causal Cycle Audit
  Stage 6: Resource Write-Skew Conflict & Partitionability Analysis
  Stage 7: Automatic Invariant Obligation Attachment
  Stage 8: Canonical RFC 8785 JCS SHA-256 ``ir_digest`` Generation
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from societyir.behavior import (
    BehaviorError,
    OperatorKind,
    compile_decision_spec,
    expand_presets,
    validate_action_space_spec,
    validate_operator_tree,
)
from societyir.compiler.desugar import (
    KNOWN_ADAPTERS,
    MACRO_REGISTRY,
    SYSTEM_ACCOUNTS,
    CompileError,
    desugar_macros,
    extract_system_accounts,
    normalize_kernel_id,
    validate_adapters_in_node,
)
from societyir.compiler.typecheck_effects import (
    EffectReport,
    _audit_expressions_and_units,
    _extract_constraints_list,
    _extract_decisions_list,
    _extract_institutions_list,
    _extract_observations_list,
    _extract_resources_map,
    _extract_types_map,
    _normalize_ledger_kind,
    build_type_environment,
    infer_and_check_effects,
)
from societyir.schema.types import CANONICAL_KERNEL_IDS, KERNEL_FAMILIES
from societyir.semantics.snapshot import canonical_json_bytes

DEFAULT_SCHEMA_PATH: Path = (
    Path(__file__).resolve().parent.parent / "schema" / "societyir_v1.schema.json"
)

_REF_TYPE_RE = re.compile(r"^Ref<([A-Za-z_][A-Za-z0-9_.-]*)>$")
_PRIMITIVE_TYPE_NAMES: frozenset[str] = frozenset(
    {"int", "fixed", "float", "bool", "str", "enum", "bp", "ratio", "time", "count", "array", "object"}
)


@dataclass(frozen=True)
class CompiledWorld:
    """Immutable, statically verified SocietyIR v1.0-beta compilation artifact."""

    raw_spec: dict[str, Any]
    canonical_spec: dict[str, Any]
    effect_report: EffectReport
    desugar_trace: tuple[dict[str, Any], ...]
    ir_digest: str
    partition_hints: dict[str, dict[str, Any]]
    staleness_map: dict[str, str]
    execution_order: tuple[str, ...] = ()

    @property
    def world_id(self) -> str:
        meta = self.canonical_spec.get("metadata")
        if isinstance(meta, dict) and isinstance(meta.get("world_id"), str):
            return meta["world_id"]
        return "unknown_world"

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "world_id": self.world_id,
            "ir_version": self.canonical_spec.get("ir_version"),
            "ir_digest": self.ir_digest,
            "desugar_count": len(self.desugar_trace),
            "global_effects": sorted(self.effect_report.global_effects),
            "unit_checks_passed": self.effect_report.unit_checks_passed,
            "generated_obligations": len(self.effect_report.generated_obligations),
            "causal_cycles": [list(c) for c in self.effect_report.causal_cycles],
            "partition_hints": dict(self.partition_hints),
            "staleness_map": dict(self.staleness_map),
            "execution_order": list(self.execution_order),
        }


# ---------------------------------------------------------------------------
# Stage 1: Schema Loading & JSON Schema Draft 2020-12 Validation
# ---------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _load_schema_validator(schema_path_str: str) -> Draft202012Validator:
    path = Path(schema_path_str)
    if not path.is_file():
        raise CompileError(
            "SCHEMA_FILE_MISSING",
            "$",
            f"SocietyIR JSON Schema file not found at '{path}'.",
        )
    with path.open("r", encoding="utf-8") as fh:
        schema = json.load(fh)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _reject_non_finite_floats(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise CompileError(
                "NON_FINITE_NUMBER",
                path,
                f"Non-finite floating-point literal '{obj}' is strictly forbidden in SocietyIR.",
            )
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _reject_non_finite_floats(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _reject_non_finite_floats(item, f"{path}[{idx}]")


def _format_json_path(parts: Any) -> str:
    tokens: list[str] = ["$"]
    for p in parts:
        if isinstance(p, int):
            tokens.append(f"[{p}]")
        else:
            tokens.append(f".{p}")
    return "".join(tokens)


def _stage1_validate_schema(spec: dict[str, Any], schema_path: Path) -> None:
    if not isinstance(spec, dict):
        raise CompileError(
            "SCHEMA_VALIDATION_ERROR",
            "$",
            f"World spec must be a JSON object, got {type(spec).__name__}.",
        )
    _reject_non_finite_floats(spec, "$")
    validator = _load_schema_validator(str(schema_path))
    errors = sorted(
        validator.iter_errors(spec),
        key=lambda e: (_format_json_path(e.absolute_path), e.message),
    )
    if errors:
        first = errors[0]
        jpath = _format_json_path(first.absolute_path)
        raise CompileError(
            "SCHEMA_VALIDATION_ERROR",
            jpath,
            first.message,
            details={
                "error_count": len(errors),
                "all_errors": [
                    {"path": _format_json_path(e.absolute_path), "message": e.message}
                    for e in errors[:10]
                ],
            },
        )


# ---------------------------------------------------------------------------
# Stage 2: Reference & Name Resolution
# ---------------------------------------------------------------------------


def _collect_declared_roles(spec: dict[str, Any]) -> set[str]:
    roles: set[str] = set()
    pop = spec.get("population")
    if not isinstance(pop, dict):
        return roles
    raw_roles = pop.get("roles")
    if isinstance(raw_roles, dict):
        for rk, rv in raw_roles.items():
            roles.add(str(rk))
            if isinstance(rv, dict):
                rid = rv.get("role_id") or rv.get("name")
                if isinstance(rid, str) and rid:
                    roles.add(rid)
    elif isinstance(raw_roles, list):
        for rv in raw_roles:
            if isinstance(rv, dict):
                rid = rv.get("role_id") or rv.get("name")
                if isinstance(rid, str) and rid:
                    roles.add(rid)
    for agent in pop.get("agents", []):
        if isinstance(agent, dict) and isinstance(agent.get("role"), str):
            roles.add(agent["role"])
    return roles


def _collect_declared_graph_layers(spec: dict[str, Any]) -> set[str]:
    layers: set[str] = set()
    comm = spec.get("communication")
    if isinstance(comm, list):
        for idx, lspec in enumerate(comm):
            if isinstance(lspec, dict):
                lid = lspec.get("layer_id") or lspec.get("name") or f"layer_{idx}"
                layers.add(str(lid))
    elif isinstance(comm, dict):
        raw_layers = comm.get("layers")
        if isinstance(raw_layers, dict):
            for lk, lv in raw_layers.items():
                layers.add(str(lk))
                if isinstance(lv, dict):
                    lid = lv.get("layer_id") or lv.get("name")
                    if isinstance(lid, str) and lid:
                        layers.add(lid)
        elif isinstance(raw_layers, list):
            for idx, lspec in enumerate(raw_layers):
                if isinstance(lspec, dict):
                    lid = lspec.get("layer_id") or lspec.get("name") or f"layer_{idx}"
                    layers.add(str(lid))
    return layers


def _collect_declared_intents(spec: dict[str, Any]) -> set[str]:
    intents: set[str] = set()
    raw = spec.get("intents")
    if isinstance(raw, dict):
        for k, v in raw.items():
            intents.add(str(k))
            if isinstance(v, dict):
                it = v.get("intent_type") or v.get("name")
                if isinstance(it, str) and it:
                    intents.add(it)
    elif isinstance(raw, list):
        for v in raw:
            if isinstance(v, dict):
                it = v.get("intent_type") or v.get("name")
                if isinstance(it, str) and it:
                    intents.add(it)
    return intents


def _collect_declared_observations(spec: dict[str, Any]) -> set[str]:
    obs: set[str] = set()
    for oid, odef, _ in _extract_observations_list(spec):
        obs.add(oid)
        vid = odef.get("view_id")
        if isinstance(vid, str) and vid:
            obs.add(vid)
    return obs


def _collect_user_macro_names(spec: dict[str, Any]) -> set[str]:
    names: set[str] = set(MACRO_REGISTRY.keys())
    raw = spec.get("macros")
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, dict) and ("expands_to" in v or "expand_to" in v):
                names.add(str(k))
                mid = v.get("macro_id") or v.get("name")
                if isinstance(mid, str) and mid:
                    names.add(mid)
    elif isinstance(raw, list):
        for v in raw:
            if isinstance(v, dict) and ("expands_to" in v or "expand_to" in v):
                mid = v.get("macro_id") or v.get("name")
                if isinstance(mid, str) and mid:
                    names.add(mid)
    return names


def _check_kernel_ref_tree(
    node: Any,
    path: str,
    declared_resources: set[str],
    declared_graph_layers: set[str],
    declared_macros: set[str],
    system_accounts: frozenset[str] = SYSTEM_ACCOUNTS,
) -> None:
    if isinstance(node, str):
        norm = normalize_kernel_id(node)
        if norm not in CANONICAL_KERNEL_IDS:
            raise CompileError(
                "UNRESOLVED_REFERENCE",
                path,
                f"Unknown kernel reference '{node}'. Valid kernels: {sorted(CANONICAL_KERNEL_IDS)}.",
            )
        return
    if not isinstance(node, dict):
        return

    for kkey in ("kernel", "kernel_id"):
        kval = node.get(kkey)
        if isinstance(kval, str):
            norm = normalize_kernel_id(kval)
            if norm not in CANONICAL_KERNEL_IDS:
                raise CompileError(
                    "UNRESOLVED_REFERENCE",
                    f"{path}.{kkey}",
                    f"Unknown kernel '{kval}'. Valid kernels: {sorted(CANONICAL_KERNEL_IDS)}.",
                )

    for mkey in ("macro", "macro_ref"):
        mval = node.get(mkey)
        if isinstance(mval, str) and mval not in declared_macros:
            raise CompileError(
                "UNRESOLVED_REFERENCE",
                f"{path}.{mkey}",
                f"Unknown macro '{mval}'. Built-in macros: {sorted(MACRO_REGISTRY.keys())}.",
            )

    for rkey in ("resource_scope", "granted_resources", "capability_cap"):
        rlist = node.get(rkey)
        if isinstance(rlist, list):
            for idx, rname in enumerate(rlist):
                if isinstance(rname, str) and rname not in declared_resources and rname not in system_accounts:
                    raise CompileError(
                        "UNRESOLVED_REFERENCE",
                        f"{path}.{rkey}[{idx}]",
                        f"Undeclared resource '{rname}' (declared: {sorted(declared_resources)}).",
                    )

    params = node.get("params")
    if isinstance(params, dict):
        gl = params.get("graph_layer")
        if isinstance(gl, str) and gl and gl not in declared_graph_layers:
            raise CompileError(
                "UNRESOLVED_REFERENCE",
                f"{path}.params.graph_layer",
                f"Undeclared graph layer '{gl}' (declared: {sorted(declared_graph_layers)}).",
            )

    if "adapter" in node and node["adapter"] is not None:
        raw_adapter = node["adapter"]
        if not isinstance(raw_adapter, str) or raw_adapter.strip().lower() not in KNOWN_ADAPTERS:
            raise CompileError(
                "UNKNOWN_ADAPTER",
                f"{path}.adapter",
                f"Unknown combinator adapter '{raw_adapter}'. Known adapters: {sorted(KNOWN_ADAPTERS)}.",
            )

    for ckey in ("combinator", "combinator_spec"):
        comb = node.get(ckey)
        if isinstance(comb, dict):
            _check_kernel_ref_tree(
                comb,
                f"{path}.{ckey}",
                declared_resources,
                declared_graph_layers,
                declared_macros,
                system_accounts,
            )
        elif ckey == "combinator_spec" and isinstance(comb, str):
            _check_kernel_ref_tree(
                comb,
                f"{path}.{ckey}",
                declared_resources,
                declared_graph_layers,
                declared_macros,
                system_accounts,
            )
    for list_key in ("steps", "stages", "branches"):
        children = node.get(list_key)
        if isinstance(children, list):
            for idx, child in enumerate(children):
                _check_kernel_ref_tree(
                    child,
                    f"{path}.{list_key}[{idx}]",
                    declared_resources,
                    declared_graph_layers,
                    declared_macros,
                    system_accounts,
                )
    for single_key in ("inner", "body", "left", "right"):
        if single_key in node:
            _check_kernel_ref_tree(
                node[single_key],
                f"{path}.{single_key}",
                declared_resources,
                declared_graph_layers,
                declared_macros,
                system_accounts,
            )


def _stage2_resolve_references(spec: dict[str, Any], *, post_desugar: bool = False) -> None:
    """Resolve and verify all cross-module symbol references."""
    declared_roles = _collect_declared_roles(spec)
    declared_types_map = _extract_types_map(spec)
    declared_type_names = set(declared_types_map.keys()) | _PRIMITIVE_TYPE_NAMES
    declared_unit_symbols = {
        str(td["unit"]) for td in declared_types_map.values() if isinstance(td.get("unit"), str)
    }
    resources_map = _extract_resources_map(spec)
    declared_resources = set(resources_map.keys())
    declared_assets = (
        declared_type_names
        | declared_unit_symbols
        | declared_resources
        | {
            str(rdef["asset"])
            for rdef in resources_map.values()
            if isinstance(rdef.get("asset"), str)
        }
        | {
            str(rdef["unit"])
            for rdef in resources_map.values()
            if isinstance(rdef.get("unit"), str)
        }
    )
    declared_intents = _collect_declared_intents(spec)
    declared_observations = _collect_declared_observations(spec)
    declared_graph_layers = _collect_declared_graph_layers(spec)
    declared_macros = _collect_user_macro_names(spec)
    inst_list = _extract_institutions_list(spec)
    declared_inst_ids = {iid for iid, _ in inst_list}
    sys_accounts = extract_system_accounts(spec)

    # 1. Resources -> asset type refs
    if declared_types_map:
        for rname, rdef in resources_map.items():
            asset = rdef.get("asset")
            if isinstance(asset, str) and asset not in declared_type_names and asset not in declared_unit_symbols and asset != rname:
                raise CompileError(
                    "UNRESOLVED_REFERENCE",
                    f"$.resources.{rname}.asset",
                    f"Resource '{rname}' references undeclared asset type '{asset}' "
                    f"(declared types: {sorted(declared_types_map.keys())}).",
                )

    # 2. Population role_relations -> role refs
    pop = spec.get("population")
    if isinstance(pop, dict) and declared_roles:
        for idx, rr in enumerate(pop.get("role_relations", [])):
            if not isinstance(rr, dict):
                continue
            for rkey in ("source_role", "target_role"):
                rv = rr.get(rkey)
                if isinstance(rv, str) and rv not in declared_roles:
                    raise CompileError(
                        "UNRESOLVED_REFERENCE",
                        f"$.population.role_relations[{idx}].{rkey}",
                        f"Role relation references undeclared role '{rv}' (declared: {sorted(declared_roles)}).",
                    )
            lid = rr.get("layer_id")
            if isinstance(lid, str) and lid and lid not in declared_graph_layers:
                raise CompileError(
                    "UNRESOLVED_REFERENCE",
                    f"$.population.role_relations[{idx}].layer_id",
                    f"Role relation references undeclared graph layer '{lid}'.",
                )

    # 3. Communication layers -> role refs
    comm = spec.get("communication")
    comm_layers: list[tuple[str, dict[str, Any]]] = []
    if isinstance(comm, list):
        comm_layers = [(f"$.communication[{i}]", x) for i, x in enumerate(comm) if isinstance(x, dict)]
    elif isinstance(comm, dict):
        rl = comm.get("layers")
        if isinstance(rl, list):
            comm_layers = [(f"$.communication.layers[{i}]", x) for i, x in enumerate(rl) if isinstance(x, dict)]
        elif isinstance(rl, dict):
            comm_layers = [(f"$.communication.layers.{k}", v) for k, v in rl.items() if isinstance(v, dict)]
    for lpath, lspec in comm_layers:
        if declared_roles:
            for rkey in ("source_roles", "target_roles", "roles"):
                for idx, r in enumerate(lspec.get(rkey, [])):
                    if isinstance(r, str) and r not in declared_roles:
                        raise CompileError(
                            "UNRESOLVED_REFERENCE",
                            f"{lpath}.{rkey}[{idx}]",
                            f"Graph layer references undeclared role '{r}'.",
                        )

    # 4. Observations -> role, layer, ledger refs
    for oid, odef, opath in _extract_observations_list(spec):
        if declared_roles:
            role_single = odef.get("role")
            if isinstance(role_single, str) and role_single not in declared_roles:
                raise CompileError(
                    "UNRESOLVED_REFERENCE",
                    f"{opath}.role",
                    f"Observation '{oid}' references undeclared role '{role_single}'.",
                )
            for idx, r in enumerate(odef.get("roles", [])):
                if isinstance(r, str) and r not in declared_roles:
                    raise CompileError(
                        "UNRESOLVED_REFERENCE",
                        f"{opath}.roles[{idx}]",
                        f"Observation '{oid}' references undeclared role '{r}'.",
                    )
        for idx, lid in enumerate(odef.get("layers", [])):
            if isinstance(lid, str) and lid not in declared_graph_layers:
                raise CompileError(
                    "UNRESOLVED_REFERENCE",
                    f"{opath}.layers[{idx}]",
                    f"Observation '{oid}' references undeclared graph layer '{lid}'.",
                )
        for lkey in ("ledgers", "visible_ledgers"):
            for idx, rname in enumerate(odef.get(lkey, [])):
                if isinstance(rname, str) and rname not in declared_resources and rname not in sys_accounts:
                    raise CompileError(
                        "UNRESOLVED_REFERENCE",
                        f"{opath}.{lkey}[{idx}]",
                        f"Observation '{oid}' references undeclared resource/ledger '{rname}'.",
                    )

    # 5. Intents -> role refs & Ref<Role> field types
    raw_intents = spec.get("intents")
    intent_pairs: list[tuple[str, dict[str, Any], str]] = []
    if isinstance(raw_intents, dict):
        intent_pairs = [
            (str(k), v, f"$.intents.{k}") for k, v in raw_intents.items() if isinstance(v, dict)
        ]
    elif isinstance(raw_intents, list):
        intent_pairs = [
            (str(v.get("intent_type") or v.get("name") or f"intent_{i}"), v, f"$.intents[{i}]")
            for i, v in enumerate(raw_intents)
            if isinstance(v, dict)
        ]
    for itype, idef, ipath in intent_pairs:
        if declared_roles:
            for rkey in ("allowed_roles", "roles"):
                for idx, r in enumerate(idef.get(rkey, [])):
                    if isinstance(r, str) and r not in declared_roles:
                        raise CompileError(
                            "UNRESOLVED_REFERENCE",
                            f"{ipath}.{rkey}[{idx}]",
                            f"Intent '{itype}' references undeclared role '{r}'.",
                        )
        fields = idef.get("fields")
        if isinstance(fields, dict) and declared_roles:
            for fname, fspec in fields.items():
                tstr = fspec if isinstance(fspec, str) else (fspec.get("type") if isinstance(fspec, dict) else None)
                if isinstance(tstr, str):
                    m = _REF_TYPE_RE.match(tstr)
                    if m and m.group(1) not in declared_roles:
                        raise CompileError(
                            "UNRESOLVED_REFERENCE",
                            f"{ipath}.fields.{fname}",
                            f"Intent '{itype}' field '{fname}' references undeclared role '{m.group(1)}'.",
                        )

    # 6. Decisions -> role, observation_view, allowed_intents refs
    for did, ddef, dpath in _extract_decisions_list(spec):
        if declared_roles:
            rsingle = ddef.get("role")
            if isinstance(rsingle, str) and rsingle not in declared_roles:
                raise CompileError(
                    "UNRESOLVED_REFERENCE",
                    f"{dpath}.role",
                    f"Decision '{did}' references undeclared role '{rsingle}'.",
                )
            for idx, r in enumerate(ddef.get("roles", [])):
                if isinstance(r, str) and r not in declared_roles:
                    raise CompileError(
                        "UNRESOLVED_REFERENCE",
                        f"{dpath}.roles[{idx}]",
                        f"Decision '{did}' references undeclared role '{r}'.",
                    )
        obs_ref = ddef.get("observation_view")
        if isinstance(obs_ref, str) and obs_ref and obs_ref not in declared_observations:
            raise CompileError(
                "UNRESOLVED_REFERENCE",
                f"{dpath}.observation_view",
                f"Decision '{did}' references undeclared observation view '{obs_ref}'.",
            )
        if declared_intents:
            for idx, iref in enumerate(ddef.get("allowed_intents", [])):
                if isinstance(iref, str) and iref not in declared_intents:
                    raise CompileError(
                        "UNRESOLVED_REFERENCE",
                        f"{dpath}.allowed_intents[{idx}]",
                        f"Decision '{did}' references undeclared intent '{iref}'.",
                    )

    # 7. Constraints -> roles & intent_types refs
    for cid, cdef, cpath in _extract_constraints_list(spec):
        if declared_roles:
            for idx, r in enumerate(cdef.get("roles", [])):
                if isinstance(r, str) and r not in declared_roles:
                    raise CompileError(
                        "UNRESOLVED_REFERENCE",
                        f"{cpath}.roles[{idx}]",
                        f"Constraint '{cid}' references undeclared role '{r}'.",
                    )
        if declared_intents:
            for idx, iref in enumerate(cdef.get("intent_types", [])):
                if isinstance(iref, str) and iref not in declared_intents:
                    raise CompileError(
                        "UNRESOLVED_REFERENCE",
                        f"{cpath}.intent_types[{idx}]",
                        f"Constraint '{cid}' references undeclared intent '{iref}'.",
                    )

    # 8. Institutions -> intents, kernels, macros, resources, graph layers, depends_on
    for iid, idef in inst_list:
        ipath = f"$.institutions.{iid}"
        _check_kernel_ref_tree(
            idef, ipath, declared_resources, declared_graph_layers, declared_macros, sys_accounts
        )
        if post_desugar and ("macro" in idef or "macro_ref" in idef):
            raise CompileError(
                "UNEXPANDED_MACRO",
                ipath,
                f"Institution '{iid}' still contains unexpanded macro after Stage 3 desugaring.",
            )
        if declared_intents:
            for ikey in ("intent_types", "accepts_intents"):
                ilist = idef.get(ikey)
                if isinstance(ilist, list):
                    for idx, it in enumerate(ilist):
                        if isinstance(it, str) and it not in declared_intents:
                            raise CompileError(
                                "UNRESOLVED_REFERENCE",
                                f"{ipath}.{ikey}[{idx}]",
                                f"Institution '{iid}' references undeclared intent '{it}' "
                                f"(declared: {sorted(declared_intents)}).",
                            )
            inp = idef.get("input")
            if isinstance(inp, str) and inp not in declared_intents:
                raise CompileError(
                    "UNRESOLVED_REFERENCE",
                    f"{ipath}.input",
                    f"Institution '{iid}' references undeclared intent '{inp}'.",
                )
        for dkey in ("depends_on", "after"):
            dlist = idef.get(dkey)
            if isinstance(dlist, list):
                for idx, dep_id in enumerate(dlist):
                    if isinstance(dep_id, str) and dep_id not in declared_inst_ids:
                        raise CompileError(
                            "UNRESOLVED_REFERENCE",
                            f"{ipath}.{dkey}[{idx}]",
                            f"Institution '{iid}' depends on undeclared institution '{dep_id}'.",
                        )

    # 9. Settlement clearing_order list -> institution refs
    settlement = spec.get("settlement")
    if isinstance(settlement, dict) and isinstance(settlement.get("clearing_order"), list):
        for idx, cid in enumerate(settlement["clearing_order"]):
            if isinstance(cid, str) and cid not in declared_inst_ids:
                raise CompileError(
                    "UNRESOLVED_REFERENCE",
                    f"$.settlement.clearing_order[{idx}]",
                    f"clearing_order references undeclared institution '{cid}'.",
                )

    # 10. Invariants -> resource / asset refs
    for idx, inv in enumerate(spec.get("invariants", [])):
        if not isinstance(inv, dict):
            continue
        inv_kind = inv.get("kind")
        inv_res = inv.get("resource") or inv.get("target")
        if inv_kind in ("nonnegative", "capacity_bound") and isinstance(inv_res, str):
            if inv_res not in declared_resources and inv_res not in sys_accounts:
                raise CompileError(
                    "UNRESOLVED_REFERENCE",
                    f"$.invariants[{idx}].resource",
                    f"Invariant '{inv_kind}' references undeclared resource '{inv_res}'.",
                )
        inv_asset = inv.get("asset")
        if isinstance(inv_asset, str) and inv_asset and inv_asset not in declared_assets:
            raise CompileError(
                "UNRESOLVED_REFERENCE",
                f"$.invariants[{idx}].asset",
                f"Invariant '{inv_kind}' references undeclared asset '{inv_asset}'.",
            )

    # 11. Clock intra-tick stages -> roles, observation_views, decisions, institutions
    clock_spec = spec.get("clock")
    if isinstance(clock_spec, dict) and isinstance(clock_spec.get("stages"), list):
        declared_dec_ids = {did for did, _, _ in _extract_decisions_list(spec)}
        for s_idx, stage in enumerate(clock_spec["stages"]):
            if not isinstance(stage, dict):
                continue
            spath = f"$.clock.stages[{s_idx}]"
            if declared_roles:
                for r_idx, rname in enumerate(stage.get("active_roles", [])):
                    if isinstance(rname, str) and rname not in declared_roles:
                        raise CompileError(
                            "UNRESOLVED_REFERENCE",
                            f"{spath}.active_roles[{r_idx}]",
                            f"Stage '{stage.get('stage_id')}' references undeclared role '{rname}'.",
                        )
            obs_views = stage.get("observation_views")
            if declared_observations:
                if isinstance(obs_views, dict):
                    for rk, vid in obs_views.items():
                        if declared_roles and rk not in declared_roles:
                            raise CompileError(
                                "UNRESOLVED_REFERENCE",
                                f"{spath}.observation_views.{rk}",
                                f"Stage '{stage.get('stage_id')}' observation_views references undeclared role '{rk}'.",
                            )
                        if isinstance(vid, str) and vid not in declared_observations:
                            raise CompileError(
                                "UNRESOLVED_REFERENCE",
                                f"{spath}.observation_views.{rk}",
                                f"Stage '{stage.get('stage_id')}' references undeclared observation view '{vid}'.",
                            )
                elif isinstance(obs_views, list):
                    for v_idx, vid in enumerate(obs_views):
                        if isinstance(vid, str) and vid not in declared_observations:
                            raise CompileError(
                                "UNRESOLVED_REFERENCE",
                                f"{spath}.observation_views[{v_idx}]",
                                f"Stage '{stage.get('stage_id')}' references undeclared observation view '{vid}'.",
                            )
            if declared_dec_ids:
                for d_idx, did in enumerate(stage.get("decisions", [])):
                    if isinstance(did, str) and did not in declared_dec_ids:
                        raise CompileError(
                            "UNRESOLVED_REFERENCE",
                            f"{spath}.decisions[{d_idx}]",
                            f"Stage '{stage.get('stage_id')}' references undeclared decision '{did}'.",
                        )
            for i_idx, iid in enumerate(stage.get("institutions", [])):
                if isinstance(iid, str) and iid not in declared_inst_ids:
                    raise CompileError(
                        "UNRESOLVED_REFERENCE",
                        f"{spath}.institutions[{i_idx}]",
                        f"Stage '{stage.get('stage_id')}' references undeclared institution '{iid}'.",
                    )


# ---------------------------------------------------------------------------
# Stage 3b: Canonical Normalization Helpers
# ---------------------------------------------------------------------------


def _normalize_combinator_spec_in_node(node: Any, path: str = "$") -> None:
    """Recursively normalize legacy ``combinator_spec`` alias into canonical ``combinator``."""
    if not isinstance(node, dict):
        return
    if "combinator_spec" in node:
        cspec = node.pop("combinator_spec")
        if cspec is not None:
            if "combinator" in node and node["combinator"] != cspec:
                raise CompileError(
                    "CONFLICTING_KERNEL_SELECTOR",
                    f"{path}.combinator_spec",
                    "Institution specifies conflicting 'combinator' and 'combinator_spec'.",
                )
            if "kernel" in node or "kernel_id" in node:
                raise CompileError(
                    "CONFLICTING_KERNEL_SELECTOR",
                    f"{path}.combinator_spec",
                    "Institution cannot specify both 'kernel'/'kernel_id' and 'combinator_spec'.",
                )
            if isinstance(cspec, dict):
                if isinstance(cspec.get("combinator"), dict):
                    node["combinator"] = cspec["combinator"]
                else:
                    comb_norm = dict(cspec)
                    if "op" not in comb_norm and isinstance(comb_norm.get("combinator"), str):
                        comb_norm["op"] = comb_norm.pop("combinator")
                    node["combinator"] = comb_norm
            elif isinstance(cspec, str):
                node["kernel"] = normalize_kernel_id(cspec)
            else:
                raise CompileError(
                    "INVALID_COMBINATOR_SPEC",
                    f"{path}.combinator_spec",
                    f"combinator_spec must be an object or kernel ID string, got {type(cspec).__name__}.",
                )
    if isinstance(node.get("combinator"), dict):
        _normalize_combinator_spec_in_node(node["combinator"], f"{path}.combinator")
    for list_key in ("steps", "stages", "branches"):
        children = node.get(list_key)
        if isinstance(children, list):
            for idx, child in enumerate(children):
                if isinstance(child, dict):
                    _normalize_combinator_spec_in_node(child, f"{path}.{list_key}[{idx}]")
    for single_key in ("inner", "body", "left", "right"):
        val = node.get(single_key)
        if isinstance(val, dict):
            _normalize_combinator_spec_in_node(val, f"{path}.{single_key}")


def _normalize_combinator_specs_in_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Normalize ``combinator_spec`` -> ``combinator`` across all institutions in a spec copy."""
    out = copy.deepcopy(spec)
    raw_insts = out.get("institutions")
    if isinstance(raw_insts, dict):
        for iid, idef in raw_insts.items():
            _normalize_combinator_spec_in_node(idef, f"$.institutions.{iid}")
    elif isinstance(raw_insts, list):
        for idx, idef in enumerate(raw_insts):
            _normalize_combinator_spec_in_node(idef, f"$.institutions[{idx}]")
    return out


def _canonicalize_kernels_in_node(node: Any, path: str = "$") -> None:
    """Normalize kernel aliases ('K1'..'K8') and ``combinator_spec`` -> ``combinator``."""
    if isinstance(node, dict):
        _normalize_combinator_spec_in_node(node, path)
        validate_adapters_in_node(node, path)

        for kkey in ("kernel", "kernel_id"):
            if isinstance(node.get(kkey), str):
                node[kkey] = normalize_kernel_id(node[kkey])
        if isinstance(node.get("combinator"), dict):
            _canonicalize_kernels_in_node(node["combinator"], f"{path}.combinator")
        for list_key in ("steps", "stages", "branches"):
            children = node.get(list_key)
            if isinstance(children, list):
                for idx, child in enumerate(children):
                    if isinstance(child, str) and child in KERNEL_FAMILIES:
                        children[idx] = KERNEL_FAMILIES[child]
                    elif isinstance(child, dict):
                        _canonicalize_kernels_in_node(child, f"{path}.{list_key}[{idx}]")
        for single_key in ("inner", "body", "left", "right"):
            val = node.get(single_key)
            if isinstance(val, str) and val in KERNEL_FAMILIES:
                node[single_key] = KERNEL_FAMILIES[val]
            elif isinstance(val, dict):
                _canonicalize_kernels_in_node(val, f"{path}.{single_key}")


def _canonicalize_spec_structures(spec: dict[str, Any]) -> dict[str, Any]:
    """Normalize kernels, combinator_spec, and ledger kinds into canonical L0 IR form."""
    out = copy.deepcopy(spec)
    # Normalize kernel IDs & combinator_spec across all institutions
    raw_insts = out.get("institutions")
    if isinstance(raw_insts, dict):
        for iid, idef in raw_insts.items():
            _canonicalize_kernels_in_node(idef, f"$.institutions.{iid}")
    elif isinstance(raw_insts, list):
        for idx, idef in enumerate(raw_insts):
            _canonicalize_kernels_in_node(idef, f"$.institutions[{idx}]")

    # Normalize ledger kinds to canonical uppercase enum strings
    raw_res = out.get("resources")
    if isinstance(raw_res, dict):
        for rdef in raw_res.values():
            if isinstance(rdef, dict):
                lk = _normalize_ledger_kind(rdef.get("kind") or rdef.get("ledger_kind"))
                if "kind" in rdef:
                    rdef["kind"] = lk.value
                if "ledger_kind" in rdef:
                    rdef["ledger_kind"] = lk.value
    elif isinstance(raw_res, list):
        for rdef in raw_res:
            if isinstance(rdef, dict):
                lk = _normalize_ledger_kind(rdef.get("kind") or rdef.get("ledger_kind"))
                if "kind" in rdef:
                    rdef["kind"] = lk.value
                if "ledger_kind" in rdef:
                    rdef["ledger_kind"] = lk.value

    return out


# ---------------------------------------------------------------------------
# Full 8-Stage Compilation Pipeline
# ---------------------------------------------------------------------------


def _strip_comment_annotations(node: Any) -> Any:
    """Strip non-semantic human documentation keys before schema validation & hashing.

    Permits readable module dividers and inline notes inside standard JSON files
    using keys named ``$comment`` or prefixed with ``_comment`` / ``_section``
    (only when their value is a string, preserving fail-closed schema checks).
    """
    if isinstance(node, dict):
        cleaned: dict[str, Any] = {}
        for k, v in node.items():
            if (
                isinstance(k, str)
                and isinstance(v, str)
                and (k == "$comment" or k.startswith("_comment") or k.startswith("_section"))
            ):
                continue
            cleaned[k] = _strip_comment_annotations(v)
        return cleaned
    if isinstance(node, list):
        return [_strip_comment_annotations(item) for item in node]
    return node


def _normalize_declarative_decision_spec(did: str, ddef: dict[str, Any]) -> dict[str, Any]:
    """Normalize top-level `preset` shorthand into a canonical declarative `DecisionSpec`."""
    norm = copy.deepcopy(ddef)
    norm.setdefault("decision_id", did)
    if "strategy" not in norm and "preset" in norm:
        raw_preset = norm["preset"]
        if isinstance(raw_preset, str):
            p_params = norm.get("preset_params")
            strat: dict[str, Any] = {"op": raw_preset}
            if isinstance(p_params, dict):
                strat.update(copy.deepcopy(p_params))
            norm["strategy"] = strat
        elif isinstance(raw_preset, dict):
            norm["strategy"] = copy.deepcopy(raw_preset)
    return norm


def _stage4_validate_declarative_decisions(spec: dict[str, Any]) -> None:
    """Statically validate v1.1 declarative `DecisionSpec` action spaces, operator trees, and learning specs."""
    for did, ddef, dpath in _extract_decisions_list(spec):
        if "strategy" not in ddef and "preset" not in ddef:
            continue
        norm = _normalize_declarative_decision_spec(did, ddef)
        try:
            action_space = norm.get("action_space")
            if not isinstance(action_space, dict):
                raise BehaviorError("Declarative DecisionSpec requires an 'action_space' object.")
            validate_action_space_spec(action_space)

            raw_strategy = norm.get("strategy")
            if not isinstance(raw_strategy, dict):
                raise BehaviorError("Declarative DecisionSpec requires a 'strategy' or 'preset' object.")
            expanded_tree, _ = expand_presets(raw_strategy, path="root")
            validate_operator_tree(expanded_tree, expected_kind=OperatorKind.CHOICE)

            # Full end-to-end compile_decision_spec check (features, outcomes, learning, safe exprs)
            compile_decision_spec(norm)
        except BehaviorError as exc:
            raise CompileError(
                "INVALID_BEHAVIOR_SPEC",
                dpath,
                f"Invalid declarative behavior spec in decision '{did}': {exc}",
            ) from exc


def compile_world(
    spec: dict[str, Any],
    *,
    schema_path: str | Path | None = None,
) -> CompiledWorld:
    """Compile and statically verify a SocietyIR v1.0-beta world specification.

    Executes the full 8-stage pipeline:
      1. JSON Schema Draft 2020-12 validation
      2. Reference & Name Resolution
      3. Hygienic Macro Desugaring + kernel normalization
      4. Static Formula DSL & Unit Typechecking
      5. Compiler-Inferred Effect & Capability Verification (+ Causal Cycle Audit)
      6. Resource Conflict & Partitionability Analysis
      7. Invariant Obligation Attachment
      8. Canonical SHA-256 ``ir_digest`` Generation
    """
    resolved_schema = Path(schema_path) if schema_path is not None else DEFAULT_SCHEMA_PATH

    if not isinstance(spec, dict):
        raise CompileError(
            "SCHEMA_VALIDATION_ERROR",
            "$",
            f"World spec must be a JSON object, got {type(spec).__name__}.",
        )
    raw_snapshot = copy.deepcopy(spec)
    stripped_input = _strip_comment_annotations(raw_snapshot)
    normalized_input = _normalize_combinator_specs_in_spec(stripped_input)

    # Stage 1: JSON Schema Draft 2020-12 check (on combinator_spec-normalized input)
    _stage1_validate_schema(normalized_input, resolved_schema)

    # Stage 2: Pre-desugar Reference & Name Resolution
    _stage2_resolve_references(normalized_input, post_desugar=False)

    # Stage 3: Hygienic Macro Desugaring + canonical L0 normalization
    desugared_spec, desugar_trace = desugar_macros(normalized_input)
    canonical_spec = _canonicalize_spec_structures(desugared_spec)
    _stage2_resolve_references(canonical_spec, post_desugar=True)

    # Stage 4: Static Formula DSL, Unit Typechecking & v1.1 Declarative Behavior Algebra Validation
    type_env = build_type_environment(canonical_spec)
    _audit_expressions_and_units(canonical_spec, type_env)
    _stage4_validate_declarative_decisions(canonical_spec)

    # Stage 5 & Stage 6: Compiler-Inferred Effect/Capability Verification,
    # Resource Write-Skew Conflict Detection, Causal Cycle Audit & Partitionability
    effect_report = infer_and_check_effects(canonical_spec, raise_on_error=True)

    # Stage 7: Invariant Obligation Attachment
    invariants = canonical_spec.setdefault("invariants", [])
    if isinstance(invariants, list):
        existing_sigs = {
            canonical_json_bytes(inv) for inv in invariants if isinstance(inv, dict)
        }
        for obligation in effect_report.generated_obligations:
            sig = canonical_json_bytes(obligation)
            if sig not in existing_sigs:
                invariants.append(copy.deepcopy(obligation))
                existing_sigs.add(sig)

    # Stage 8: Canonical SHA-256 ir_digest generation (RFC 8785 JCS)
    ir_digest = hashlib.sha256(canonical_json_bytes(canonical_spec)).hexdigest()

    return CompiledWorld(
        raw_spec=raw_snapshot,
        canonical_spec=canonical_spec,
        effect_report=effect_report,
        desugar_trace=tuple(desugar_trace),
        ir_digest=ir_digest,
        partition_hints=copy.deepcopy(effect_report.partition_hints),
        staleness_map=dict(effect_report.staleness_map),
        execution_order=effect_report.execution_order,
    )


__all__ = [
    "CompileError",
    "CompiledWorld",
    "DEFAULT_SCHEMA_PATH",
    "compile_world",
]
