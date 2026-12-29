"""Hygienic L1 Institutional Macro Desugarer for SocietyIR v1.0-beta.

Compiles high-level AGIL institutional macros (Parsons 1951; Ostrom 1990;
Hurwicz 1973; Maskin 1999; Granovetter 1978; Centola 2010/2018) down to pure,
effect-typed L0 Core IR targeting only the 8 versioned Resolution Kernels
(K1..K8) and 15 Core Ops + Runtime Commit.

Enforces all 6 formal hygienic desugaring guarantees:
1. Bounded expansion depth (max_depth=4), bounded expanded nodes (max=256),
   and cycle-free macro dependency graph.
2. Variable / ID hygiene via deterministic unique prefixing with collision checks.
3. Capability non-escalation: expanded ops/institutions cannot touch resources
   or accounts outside ``granted_resources`` / ``capability_cap``.
4. Effect non-escalation: inferred effects of expanded Core IR remain strictly
   within the macro's declared effect envelope (``declared_effects`` / ``effect_cap``).
5. Type & unit preservation: resource assets and units match declared ``types``
   and ``resources`` schemas.
6. Desugaring provenance trace: every macro expansion emits a deterministic,
   JSON-serializable audit entry.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from societyir.schema.types import (
    CANONICAL_KERNEL_IDS,
    KERNEL_FAMILIES,
    OP_EFFECT_MAP,
    EffectKind,
)

MAX_EXPANSION_DEPTH: int = 4
MAX_EXPANDED_NODES: int = 256

SYSTEM_ACCOUNTS: frozenset[str] = frozenset(
    {
        "@treasury",
        "@sink",
        "@escrow",
        "@tax_pool",
        "@external_source",
        "@external_sink",
    }
)


def extract_system_accounts(spec: dict[str, Any] | None) -> frozenset[str]:
    """Return default SYSTEM_ACCOUNTS plus any '@...' accounts declared in metadata.system_accounts."""
    extra: set[str] = set()
    if isinstance(spec, dict):
        meta = spec.get("metadata")
        if isinstance(meta, dict):
            declared = meta.get("system_accounts")
            if isinstance(declared, list):
                for acct in declared:
                    if isinstance(acct, str) and acct.startswith("@"):
                        extra.add(acct)
        resources = spec.get("resources")
        res_defs = resources.values() if isinstance(resources, dict) else (resources if isinstance(resources, list) else ())
        for rdef in res_defs:
            if isinstance(rdef, dict):
                rsys = rdef.get("system_accounts")
                if isinstance(rsys, dict):
                    for acct in rsys.keys():
                        if isinstance(acct, str) and acct.startswith("@"):
                            extra.add(acct)
    return SYSTEM_ACCOUNTS | extra if extra else SYSTEM_ACCOUNTS

VALID_OVERFLOW_POLICIES: frozenset[str] = frozenset(
    {"abort_with_trace", "defer_to_next_tick", "halt_with_violation", "return_last"}
)

KNOWN_ADAPTERS: frozenset[str] = frozenset(
    {
        "passthrough",
        "allocated_only",
        "admitted_only",
        "matched_only",
        "passed_only",
        "verified_only",
    }
)

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_]+")

# Canonical effect footprint of each built-in Resolution Kernel (K1..K8)
KERNEL_BASE_EFFECTS: dict[str, frozenset[str]] = {
    "std.formula_budgeted@1": frozenset(
        {
            EffectKind.READ.value,
            EffectKind.PLAN.value,
            EffectKind.LEDGER.value,
            EffectKind.WRITE.value,
            EffectKind.CREATE.value,
            EffectKind.VERIFY.value,
            EffectKind.APPEND_FACT.value,
        }
    ),
    "std.allocate.capacity@1": frozenset(
        {
            EffectKind.READ.value,
            EffectKind.PLAN.value,
            EffectKind.WRITE.value,
            EffectKind.LEDGER.value,
            EffectKind.VERIFY.value,
            EffectKind.APPEND_FACT.value,
        }
    ),
    "std.auction.uniform_call@1": frozenset(
        {
            EffectKind.READ.value,
            EffectKind.PLAN.value,
            EffectKind.LEDGER.value,
            EffectKind.WRITE.value,
            EffectKind.VERIFY.value,
            EffectKind.APPEND_FACT.value,
        }
    ),
    "std.lob.continuous@1": frozenset(
        {
            EffectKind.READ.value,
            EffectKind.PLAN.value,
            EffectKind.LEDGER.value,
            EffectKind.WRITE.value,
            EffectKind.VERIFY.value,
            EffectKind.APPEND_FACT.value,
        }
    ),
    "std.match.bilateral@1": frozenset(
        {
            EffectKind.READ.value,
            EffectKind.PLAN.value,
            EffectKind.CREATE.value,
            EffectKind.WRITE.value,
            EffectKind.VERIFY.value,
            EffectKind.APPEND_FACT.value,
        }
    ),
    "std.rank.feed_exposure@1": frozenset(
        {
            EffectKind.READ.value,
            EffectKind.PLAN.value,
            EffectKind.WRITE.value,
            EffectKind.APPEND_FACT.value,
        }
    ),
    "std.vote.collective@1": frozenset(
        {
            EffectKind.READ.value,
            EffectKind.PLAN.value,
            EffectKind.WRITE.value,
            EffectKind.RULE_CHANGE.value,
            EffectKind.VERIFY.value,
            EffectKind.APPEND_FACT.value,
        }
    ),
    "std.flow.contagion@1": frozenset(
        {
            EffectKind.READ.value,
            EffectKind.PLAN.value,
            EffectKind.WRITE.value,
            EffectKind.APPEND_FACT.value,
        }
    ),
    "std.auction.sealed_bid@1": frozenset(
        {
            EffectKind.READ.value,
            EffectKind.PLAN.value,
            EffectKind.LEDGER.value,
            EffectKind.WRITE.value,
            EffectKind.VERIFY.value,
            EffectKind.APPEND_FACT.value,
        }
    ),
    "std.protocol.bargain@1": frozenset(
        {
            EffectKind.READ.value,
            EffectKind.PLAN.value,
            EffectKind.LEDGER.value,
            EffectKind.WRITE.value,
            EffectKind.ENQUEUE.value,
            EffectKind.VERIFY.value,
            EffectKind.APPEND_FACT.value,
        }
    ),
    "std.network.rewire@1": frozenset(
        {
            EffectKind.READ.value,
            EffectKind.PLAN.value,
            EffectKind.CREATE.value,
            EffectKind.TOMBSTONE.value,
            EffectKind.WRITE.value,
            EffectKind.VERIFY.value,
            EffectKind.APPEND_FACT.value,
        }
    ),
    "std.match.posted_offer@1": frozenset(
        {
            EffectKind.READ.value,
            EffectKind.PLAN.value,
            EffectKind.LEDGER.value,
            EffectKind.WRITE.value,
            EffectKind.CREATE.value,
            EffectKind.VERIFY.value,
            EffectKind.APPEND_FACT.value,
        }
    ),
    "std.finance.balance_sheet@1": frozenset(
        {
            EffectKind.READ.value,
            EffectKind.PLAN.value,
            EffectKind.LEDGER.value,
            EffectKind.WRITE.value,
            EffectKind.CREATE.value,
            EffectKind.VERIFY.value,
            EffectKind.APPEND_FACT.value,
        }
    ),
    "std.aggregate.cross_section@1": frozenset(
        {
            EffectKind.READ.value,
            EffectKind.PLAN.value,
            EffectKind.WRITE.value,
            EffectKind.VERIFY.value,
            EffectKind.APPEND_FACT.value,
        }
    ),
}

OP_TO_EFFECT: dict[str, str] = {k: v.value for k, v in OP_EFFECT_MAP.items()}


def infer_kernel_effects(
    kernel_id: str,
    params: dict[str, Any] | None = None,
) -> frozenset[str]:
    """Infer exact runtime effects of a canonical kernel given its parameters.

    Accounts for mode- and parameter-dependent effects:
    - K1 (std.formula_budgeted@1): `circuit_breaker` emits READ/PLAN/WRITE/ENQUEUE/VERIFY/APPEND_FACT;
      `reputation_ema` emits READ/PLAN/WRITE/VERIFY/APPEND_FACT (no LEDGER/CREATE);
      `public_goods_mpcr` and `aggregate_contest` emit READ/PLAN/LEDGER/WRITE/VERIFY/APPEND_FACT.
    - K5 (std.match.bilateral@1): adds LEDGER when ``settle_contracts`` is True
      (or omitted/default) or ``default_contract_amount > 0``.
    - K8 (std.flow.contagion@1): adds LEDGER in CPR (``cpr_harvest_sanction`` /
      ``cpr``) or flow (``capacitated_flow`` / ``flow``) modes;
      `opinion_bounded_confidence` emits READ/PLAN/WRITE/APPEND_FACT (no LEDGER).
    - K9..K11: exact canonical base effects.
    """
    norm_k = normalize_kernel_id(kernel_id)
    base = set(KERNEL_BASE_EFFECTS.get(norm_k, ()))
    p = params if isinstance(params, dict) else {}
    if norm_k == "std.formula_budgeted@1":
        mode = str(p.get("mode", "medical_reimbursement")).strip().lower()
        if mode == "circuit_breaker":
            return frozenset(
                {
                    EffectKind.READ.value,
                    EffectKind.PLAN.value,
                    EffectKind.WRITE.value,
                    EffectKind.ENQUEUE.value,
                    EffectKind.VERIFY.value,
                    EffectKind.APPEND_FACT.value,
                }
            )
        if mode in ("reputation_ema", "reputation_ema_decay"):
            return frozenset(
                {
                    EffectKind.READ.value,
                    EffectKind.PLAN.value,
                    EffectKind.WRITE.value,
                    EffectKind.VERIFY.value,
                    EffectKind.APPEND_FACT.value,
                }
            )
        if mode in ("public_goods_mpcr", "public_goods", "aggregate_contest", "beauty_contest"):
            return frozenset(
                {
                    EffectKind.READ.value,
                    EffectKind.PLAN.value,
                    EffectKind.LEDGER.value,
                    EffectKind.WRITE.value,
                    EffectKind.VERIFY.value,
                    EffectKind.APPEND_FACT.value,
                }
            )
    elif norm_k == "std.allocate.capacity@1":
        has_reward = (
            isinstance(p.get("reward_uncrowded", 0), (int, float))
            and not isinstance(p.get("reward_uncrowded", 0), bool)
            and p.get("reward_uncrowded", 0) > 0
        )
        has_penalty = (
            isinstance(p.get("penalty_crowded", 0), (int, float))
            and not isinstance(p.get("penalty_crowded", 0), bool)
            and p.get("penalty_crowded", 0) > 0
        )
        if not (bool(p.get("collect_fee", False)) or bool(p.get("reserve_account")) or has_reward or has_penalty):
            base.discard(EffectKind.LEDGER.value)
    elif norm_k == "std.match.bilateral@1":
        # Match runtime default (settle_contracts=False in BilateralMatchingKernel):
        # zero-asset matching worlds emit no ledger postings unless settle_contracts is True.
        if bool(p.get("settle_contracts", False)):
            base.add(EffectKind.LEDGER.value)
    elif norm_k == "std.flow.contagion@1":
        mode = str(p.get("mode", "complex_contagion")).strip().lower()
        if mode in ("cpr_harvest_sanction", "cpr", "capacitated_flow", "flow"):
            base.add(EffectKind.LEDGER.value)
        elif mode in ("opinion_bounded_confidence", "bounded_confidence", "opinion_dynamics"):
            return frozenset(
                {
                    EffectKind.READ.value,
                    EffectKind.PLAN.value,
                    EffectKind.WRITE.value,
                    EffectKind.APPEND_FACT.value,
                }
            )
    return frozenset(base)


def intersect_defined(
    *caps: Sequence[str] | set[str] | frozenset[str] | None,
) -> frozenset[str] | None:
    """Monotone set intersection for optional capability/effect caps.

    - ``None`` denotes unrestricted (identity element).
    - An empty collection (``[]`` / ``frozenset()``) denotes deny-all
      (absorbing element) and is NEVER treated as unset.
    """
    acc: frozenset[str] | None = None
    for cap in caps:
        if cap is None:
            continue
        cur = frozenset(cap)
        acc = cur if acc is None else (acc & cur)
    return acc


def validate_adapters_in_node(node: Any, path: str) -> None:
    """Recursively reject any unknown combinator adapter name."""
    if not isinstance(node, dict):
        return
    if "adapter" in node and node["adapter"] is not None:
        raw = node["adapter"]
        if not isinstance(raw, str) or raw.strip().lower() not in KNOWN_ADAPTERS:
            raise CompileError(
                "UNKNOWN_ADAPTER",
                f"{path}.adapter",
                f"Unknown combinator adapter '{raw}'. Known adapters: {sorted(KNOWN_ADAPTERS)}.",
            )
    for key in ("combinator", "combinator_spec"):
        sub = node.get(key)
        if isinstance(sub, dict):
            validate_adapters_in_node(sub, f"{path}.{key}")
    for list_key in ("steps", "stages", "branches"):
        children = node.get(list_key)
        if isinstance(children, list):
            for idx, child in enumerate(children):
                if isinstance(child, dict):
                    validate_adapters_in_node(child, f"{path}.{list_key}[{idx}]")
    for single_key in ("inner", "body", "left", "right"):
        child = node.get(single_key)
        if isinstance(child, dict):
            validate_adapters_in_node(child, f"{path}.{single_key}")


def normalize_kernel_id(kernel_id: str) -> str:
    """Resolve short kernel family aliases ('K1'..'K8') to canonical versioned IDs."""
    if kernel_id in KERNEL_FAMILIES:
        return KERNEL_FAMILIES[kernel_id]
    return kernel_id


class CompileError(ValueError):
    """Pinpoint static compilation error for SocietyIR v1.0-beta.

    Supports both ``CompileError(code, path, message)`` and the single-string
    form ``CompileError("WRITE_SKEW_CONFLICT: ...")``.
    """

    def __init__(
        self,
        code_or_message: str,
        path: str = "$",
        message: str | None = None,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        if message is None:
            if ":" in code_or_message:
                prefix, rest = code_or_message.split(":", 1)
                self.code = prefix.strip()
                self.message = rest.strip()
            else:
                self.code = "COMPILE_ERROR"
                self.message = code_or_message
            self.path = path
        else:
            self.code = code_or_message
            self.path = path
            self.message = message
        self.details: dict[str, Any] = dict(details) if details else {}
        super().__init__(f"[{self.code}] at {self.path}: {self.message}")


@dataclass(frozen=True)
class MacroExpansionBundle:
    """Core IR fragments generated by a single hygienic macro expansion."""

    institutions: dict[str, dict[str, Any]]
    invariants: tuple[dict[str, Any], ...] = ()
    events: tuple[dict[str, Any], ...] = ()
    constraints: tuple[dict[str, Any], ...] = ()
    metrics: tuple[dict[str, Any], ...] = ()
    nested_macros: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class MacroDefinition:
    """Specification of a built-in AGIL institutional macro."""

    macro_id: str
    agil_domain: str  # "A" | "G" | "I" | "L"
    description: str
    declared_effects: frozenset[str]
    kernels_used: tuple[str, ...]
    expander: Callable[
        [str, dict[str, Any], dict[str, Any], "_HygieneAllocator", str],
        MacroExpansionBundle,
    ]
    execution_tier: str = "executable_verified"


class _HygieneAllocator:
    """Deterministic hygienic identifier generator preventing name capture."""

    def __init__(self, existing_ids: set[str]) -> None:
        self._used: set[str] = set(existing_ids)
        self._expansion_counter: int = 0

    def next_prefix(self, call_id: str) -> str:
        self._expansion_counter += 1
        safe = _SAFE_ID_RE.sub("_", call_id).strip("_") or "macro"
        return f"__m{self._expansion_counter:03d}_{safe}__"

    def fresh_id(self, prefix: str, local_name: str) -> str:
        safe_local = _SAFE_ID_RE.sub("_", local_name).strip("_") or "node"
        candidate = f"{prefix}{safe_local}"
        if candidate not in self._used:
            self._used.add(candidate)
            return candidate
        suffix = 1
        while f"{candidate}_{suffix}" in self._used:
            suffix += 1
        unique = f"{candidate}_{suffix}"
        self._used.add(unique)
        return unique


def _check_finite_numbers(obj: Any, path: str) -> None:
    """Reject NaN/Infinity floats inside macro parameters."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise CompileError(
                "MACRO_TYPE_MISMATCH",
                path,
                f"Non-finite floating-point value '{obj}' is forbidden in macro parameters.",
            )
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite_numbers(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _check_finite_numbers(item, f"{path}[{idx}]")


def _extract_known_resources(spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Collect declared resources from ``resources`` (dict or list) and ``state_ledgers``."""
    known: dict[str, dict[str, Any]] = {}
    resources = spec.get("resources")
    if isinstance(resources, dict):
        for rname, rdef in resources.items():
            if isinstance(rdef, dict):
                known[rname] = rdef
    elif isinstance(resources, list):
        for item in resources:
            if isinstance(item, dict):
                rname = item.get("name") or item.get("asset")
                if isinstance(rname, str) and rname:
                    known[rname] = item
    state_ledgers = spec.get("state_ledgers")
    if isinstance(state_ledgers, dict):
        for quadrant in ("global", "private", "relational", "institutional"):
            qmap = state_ledgers.get(quadrant)
            if isinstance(qmap, dict):
                for rname, rdef in qmap.items():
                    if isinstance(rdef, dict) and rname not in known:
                        known[rname] = rdef
    return known


def _extract_declared_types(spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Normalize ``types`` (dict or list) into a lookup map."""
    types_raw = spec.get("types")
    result: dict[str, dict[str, Any]] = {}
    if isinstance(types_raw, dict):
        for tname, tdef in types_raw.items():
            if isinstance(tdef, dict):
                result[tname] = tdef
    elif isinstance(types_raw, list):
        for item in types_raw:
            if isinstance(item, dict):
                tname = item.get("name") or item.get("unit")
                if isinstance(tname, str) and tname:
                    result[tname] = item
    return result


def _resolve_asset_name(
    resource_name: str,
    known_resources: dict[str, dict[str, Any]],
    fallback_asset: str | None = None,
) -> str:
    rdef = known_resources.get(resource_name)
    if isinstance(rdef, dict):
        asset = rdef.get("asset") or rdef.get("unit") or rdef.get("name")
        if isinstance(asset, str) and asset:
            return asset
    return fallback_asset or resource_name


def _validate_resource_type(
    resource_name: str,
    expected_asset: str | None,
    spec: dict[str, Any],
    path: str,
) -> str:
    """Verify Condition 5 (Type/Unit Preservation) for a resource reference."""
    if resource_name in extract_system_accounts(spec):
        return expected_asset or "Unit"
    known_resources = _extract_known_resources(spec)
    declared_types = _extract_declared_types(spec)

    if known_resources and resource_name not in known_resources:
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            path,
            f"Macro references undeclared resource '{resource_name}'. "
            f"Declared resources: {sorted(known_resources.keys())}.",
        )

    actual_asset = _resolve_asset_name(resource_name, known_resources, expected_asset)
    if expected_asset is not None and known_resources and resource_name in known_resources:
        rdef = known_resources[resource_name]
        candidate_matches = {actual_asset}
        if isinstance(rdef.get("unit"), str):
            candidate_matches.add(rdef["unit"])
        if actual_asset in declared_types:
            tunit = declared_types[actual_asset].get("unit")
            if isinstance(tunit, str):
                candidate_matches.add(tunit)
        if expected_asset not in candidate_matches:
            raise CompileError(
                "MACRO_TYPE_MISMATCH",
                path,
                f"Resource '{resource_name}' has asset/unit candidates "
                f"{sorted(candidate_matches)}, incompatible with expected '{expected_asset}'.",
            )
    if declared_types and known_resources and resource_name in known_resources:
        rdef = known_resources[resource_name]
        asset_ref = rdef.get("asset")
        if isinstance(asset_ref, str) and asset_ref not in declared_types:
            if asset_ref not in {"int", "fp_int", "bool", "str", resource_name}:
                # Also allow unit symbol matching a declared type's unit
                known_units = {
                    td.get("unit") for td in declared_types.values() if isinstance(td.get("unit"), str)
                }
                if asset_ref not in known_units:
                    raise CompileError(
                        "MACRO_TYPE_MISMATCH",
                        path,
                        f"Resource '{resource_name}' declares unknown asset type '{asset_ref}'.",
                    )
    return actual_asset


def _collect_institution_resources(inst_def: dict[str, Any]) -> set[str]:
    """Recursively collect all resources/accounts touched by an institution node."""
    touched: set[str] = set()
    rscope = inst_def.get("resource_scope")
    if isinstance(rscope, list):
        for r in rscope:
            if isinstance(r, str):
                touched.add(r)
    for key in ("debit_resources", "credit_resources", "write_resources"):
        vals = inst_def.get(key)
        if isinstance(vals, list):
            for r in vals:
                if isinstance(r, str):
                    touched.add(r)
    for leg in inst_def.get("settlement_legs", []):
        if isinstance(leg, dict):
            for field in ("resource", "account", "from_account", "to_account"):
                val = leg.get(field)
                if isinstance(val, str) and not val.startswith("$"):
                    touched.add(val)
    for op in inst_def.get("ops", []):
        if isinstance(op, dict):
            if op.get("op") == "Post":
                for field in ("resource", "target", "account"):
                    val = op.get(field)
                    if isinstance(val, str) and not val.startswith("$"):
                        touched.add(val)
                for entry in op.get("entries", []):
                    if isinstance(entry, dict):
                        acct = entry.get("account")
                        if isinstance(acct, str) and not acct.startswith("$"):
                            touched.add(acct)
    comb = inst_def.get("combinator")
    if isinstance(comb, dict):
        touched.update(_collect_institution_resources(comb))
    for child_key in ("steps", "stages", "branches"):
        children = inst_def.get(child_key)
        if isinstance(children, list):
            for child in children:
                if isinstance(child, dict):
                    touched.update(_collect_institution_resources(child))
    for single_key in ("left", "right", "inner", "body"):
        child = inst_def.get(single_key)
        if isinstance(child, dict):
            touched.update(_collect_institution_resources(child))
    return touched


def _collect_institution_kernels(inst_def: dict[str, Any]) -> list[str]:
    """Recursively collect all kernel IDs referenced inside an institution."""
    kernels: list[str] = []
    for key in ("kernel", "kernel_id"):
        k = inst_def.get(key)
        if isinstance(k, str):
            kernels.append(normalize_kernel_id(k))
    comb = inst_def.get("combinator")
    if isinstance(comb, dict):
        kernels.extend(_collect_institution_kernels(comb))
    for child_key in ("steps", "stages", "branches"):
        children = inst_def.get(child_key)
        if isinstance(children, list):
            for child in children:
                if isinstance(child, str):
                    kernels.append(normalize_kernel_id(child))
                elif isinstance(child, dict):
                    kernels.extend(_collect_institution_kernels(child))
    for single_key in ("left", "right", "inner", "body"):
        child = inst_def.get(single_key)
        if isinstance(child, str):
            kernels.append(normalize_kernel_id(child))
        elif isinstance(child, dict):
            kernels.extend(_collect_institution_kernels(child))
    return kernels


def _infer_bundle_effects(bundle: MacroExpansionBundle) -> set[str]:
    """Compute exact inferred Core IR effects of a macro expansion bundle."""
    effects: set[str] = set()

    def _walk_inst(inst: dict[str, Any]) -> None:
        inst_params = inst.get("params") if isinstance(inst.get("params"), dict) else None
        for kkey in ("kernel", "kernel_id"):
            kernel = inst.get(kkey)
            if isinstance(kernel, str):
                norm_k = normalize_kernel_id(kernel)
                if norm_k in KERNEL_BASE_EFFECTS:
                    effects.update(infer_kernel_effects(norm_k, inst_params))
        if inst.get("gate_expr") or inst.get("admit_expr") or inst.get("validation_rules"):
            effects.add(EffectKind.READ.value)
            effects.add(EffectKind.VERIFY.value)
        if inst.get("settlement_legs"):
            effects.add(EffectKind.LEDGER.value)
        if inst.get("enact_hook"):
            effects.add(EffectKind.RULE_CHANGE.value)
        if inst.get("schedule_events"):
            effects.add(EffectKind.ENQUEUE.value)
        if inst.get("relation_updates"):
            effects.add(EffectKind.CREATE.value)
        if inst.get("attr_patches"):
            effects.add(EffectKind.WRITE.value)
        for op in inst.get("ops", []):
            if isinstance(op, dict):
                op_name = op.get("op")
                if isinstance(op_name, str) and op_name in OP_TO_EFFECT:
                    effects.add(OP_TO_EFFECT[op_name])
        comb = inst.get("combinator")
        if isinstance(comb, dict):
            _walk_inst(comb)
        for child_key in ("steps", "stages", "branches"):
            for child in inst.get(child_key, []):
                if isinstance(child, str):
                    norm_k = normalize_kernel_id(child)
                    if norm_k in KERNEL_BASE_EFFECTS:
                        effects.update(infer_kernel_effects(norm_k, inst_params))
                elif isinstance(child, dict):
                    _walk_inst(child)
        for single_key in ("left", "right", "inner", "body"):
            child = inst.get(single_key)
            if isinstance(child, str):
                norm_k = normalize_kernel_id(child)
                if norm_k in KERNEL_BASE_EFFECTS:
                    effects.update(infer_kernel_effects(norm_k, inst_params))
            elif isinstance(child, dict):
                _walk_inst(child)

    for inst_def in bundle.institutions.values():
        _walk_inst(inst_def)
    if bundle.constraints:
        effects.add(EffectKind.READ.value)
        effects.add(EffectKind.VERIFY.value)
    if bundle.invariants:
        effects.add(EffectKind.READ.value)
        effects.add(EffectKind.VERIFY.value)
    for ev in bundle.events:
        effects.add(EffectKind.READ.value)
        effects.add(EffectKind.ENQUEUE.value)
        if ev.get("enact_rule"):
            effects.add(EffectKind.RULE_CHANGE.value)
        if ev.get("post_ledger"):
            effects.add(EffectKind.LEDGER.value)
        if ev.get("patch_fields"):
            effects.add(EffectKind.WRITE.value)
    if bundle.metrics:
        effects.add(EffectKind.APPEND_FACT.value)
    return effects


def _count_bundle_nodes(bundle: MacroExpansionBundle) -> int:
    """Count total Core IR nodes introduced by a macro expansion."""
    count = (
        len(bundle.constraints)
        + len(bundle.invariants)
        + len(bundle.events)
        + len(bundle.metrics)
    )

    def _count_inst(inst: dict[str, Any]) -> int:
        c = 1 + len(inst.get("ops", []))
        comb = inst.get("combinator")
        if isinstance(comb, dict):
            c += _count_inst(comb)
        for child_key in ("steps", "stages", "branches"):
            for child in inst.get(child_key, []):
                if isinstance(child, dict):
                    c += _count_inst(child)
                elif isinstance(child, str):
                    c += 1
        for single_key in ("left", "right", "inner", "body"):
            child = inst.get(single_key)
            if isinstance(child, dict):
                c += _count_inst(child)
            elif isinstance(child, str):
                c += 1
        return c

    for inst_def in bundle.institutions.values():
        count += _count_inst(inst_def)
    return count


def _resolve_intent_list(call_spec: dict[str, Any], default_intent: str) -> list[str]:
    for key in ("intent_types", "accepts_intents"):
        val = call_spec.get(key)
        if isinstance(val, list) and val:
            return [str(v) for v in val]
    inp = call_spec.get("input") or call_spec.get("params", {}).get("input_intent")
    if isinstance(inp, list) and inp:
        return [str(v) for v in inp]
    if isinstance(inp, str) and inp:
        return [inp]
    return [default_intent]


def _copy_ordering_metadata(call_spec: dict[str, Any], target: dict[str, Any]) -> None:
    for key in ("order", "priority", "stage", "depends_on", "after", "partition_ownership"):
        if key in call_spec:
            target[key] = copy.deepcopy(call_spec[key])


def _metric_spec(metric_id: str, description: str, kind: str = "macro_metric") -> dict[str, Any]:
    return {
        "metric_id": metric_id,
        "name": metric_id,
        "kind": kind,
        "description": description,
    }


# ---------------------------------------------------------------------------
# Built-in AGIL Macro Expanders (14 Macros across A / G / I / L)
# ---------------------------------------------------------------------------


def _expand_stock_call_auction(
    call_id: str,
    call_spec: dict[str, Any],
    spec: dict[str, Any],
    alloc: _HygieneAllocator,
    path: str,
) -> MacroExpansionBundle:
    """AGIL-A: Uniform-price call auction (Budish et al. 2015; TwinMarket)."""
    params = call_spec.get("params", {})
    prefix = alloc.next_prefix(call_id)

    cash_res = str(params.get("cash_resource", "cash"))
    shares_res = str(params.get("shares_resource", "shares"))
    cash_asset = _validate_resource_type(
        cash_res, params.get("cash_asset"), spec, f"{path}.params.cash_resource"
    )
    shares_asset = _validate_resource_type(
        shares_res, params.get("shares_asset"), spec, f"{path}.params.shares_resource"
    )
    if cash_res == shares_res:
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            f"{path}.params",
            "stock_call_auction requires distinct cash_resource and shares_resource.",
        )

    limit_bp = int(params.get("price_limit_bp", 1000))
    if limit_bp <= 0 or limit_bp > 10000:
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            f"{path}.params.price_limit_bp",
            f"price_limit_bp must be in (0, 10000], got {limit_bp}.",
        )

    intent_types = _resolve_intent_list(call_spec, "limit_order")
    tie_break = str(params.get("tie_break", "addressed_lottery"))
    gate_expr = str(params.get("session_gate_expr", "not public.market_halted"))
    price_limit_expr = str(
        params.get(
            "price_limit_expr",
            f"intent.limit_price >= mul_bp(public.ref_price, {10000 - limit_bp}) "
            f"and intent.limit_price <= mul_bp(public.ref_price, {10000 + limit_bp})",
        )
    )

    inst_id = call_id
    gate_constraint_id = alloc.fresh_id(prefix, "session_gate")
    price_constraint_id = alloc.fresh_id(prefix, "price_limit_validate")
    halt_event_id = alloc.fresh_id(prefix, "circuit_breaker_resume")

    inst_body: dict[str, Any] = {
        "institution_id": inst_id,
        "version": int(call_spec.get("version", 1)),
        "phase": call_spec.get("phase", "resolve"),
        "intent_types": intent_types,
        "kernel": "std.auction.uniform_call@1",
        "input_semantics": "multiset",
        "gate_expr": gate_expr,
        "admit_expr": price_limit_expr,
        "tie_break": tie_break,
        "partitionable_by": list(params.get("partitionable_by", ["asset_id"])),
        "resource_scope": [cash_res, shares_res],
        "params": {
            "asset_id": str(params.get("asset_id", shares_res)),
            "cash_asset": str(params.get("cash_asset", cash_res)),
            "price_limit_bp": limit_bp,
            "tick_size": int(params.get("tick_size", 1)),
            "tie_break": tie_break,
            "rounding": str(params.get("rounding", "largest_remainder")),
            "fee_bp": int(params.get("fee_bp", 0)),
            "allocation_policy": str(params.get("allocation_policy", "PRO_RATA")),
            "enforce_balances": bool(params.get("enforce_balances", True)),
        },
        "settlement_legs": [
            {"resource": cash_res, "asset": cash_asset, "balanced": True},
            {"resource": shares_res, "asset": shares_asset, "balanced": True},
        ],
        "ops": [
            {"op": "Read", "target": "public.ref_price"},
            {"op": "Resolve", "kernel": "std.auction.uniform_call@1"},
            {"op": "Post", "resource": cash_res, "asset": cash_asset},
            {"op": "Post", "resource": shares_res, "asset": shares_asset},
            {"op": "Emit", "schema": "auction_clearing_fact"},
        ],
        "provenance_macro": "macro.stock_call_auction@1",
    }
    _copy_ordering_metadata(call_spec, inst_body)

    constraints = (
        {
            "id": gate_constraint_id,
            "kind": "hard",
            "scope": "batch",
            "institution": inst_id,
            "expr": gate_expr,
            "on_violation": "reject",
            "message": "MARKET_SESSION_CLOSED_OR_HALTED",
        },
        {
            "id": price_constraint_id,
            "kind": "hard",
            "scope": "item",
            "institution": inst_id,
            "expr": price_limit_expr,
            "on_violation": "reject",
            "message": "PRICE_LIMIT_EXCEEDED",
        },
    )
    invariants = (
        {"kind": "nonnegative", "resource": cash_res, "asset": cash_asset},
        {"kind": "nonnegative", "resource": shares_res, "asset": shares_asset},
        {"kind": "balanced_journal", "asset": cash_asset},
        {"kind": "balanced_journal", "asset": shares_asset},
    )
    events: tuple[dict[str, Any], ...] = ()
    if params.get("enable_circuit_breaker", False):
        events = (
            {
                "event_id": halt_event_id,
                "kind": "trigger_emit",
                "source_institution": inst_id,
                "topic": f"{prefix}resume_trading",
                "condition": f"abs(public.last_return_bp) >= {limit_bp}",
                "delay_ticks": int(params.get("halt_ticks", 1)),
                "max_microsteps": int(params.get("max_microsteps", 4)),
                "overflow": str(params.get("overflow", "abort_with_trace")),
            },
        )
    metrics = (
        _metric_spec(f"{inst_id}.clearing_price", "Uniform call auction clearing price"),
        _metric_spec(f"{inst_id}.cleared_volume", "Total matched shares volume"),
        _metric_spec(f"{inst_id}.imbalance_ratio", "Order imbalance ratio at clearing price"),
    )
    return MacroExpansionBundle(
        institutions={inst_id: inst_body},
        invariants=invariants,
        events=events,
        constraints=constraints,
        metrics=metrics,
    )


def _expand_continuous_lob(
    call_id: str,
    call_spec: dict[str, Any],
    spec: dict[str, Any],
    alloc: _HygieneAllocator,
    path: str,
) -> MacroExpansionBundle:
    """AGIL-A: Continuous Limit Order Book ordered by logical arrival key."""
    params = call_spec.get("params", {})
    prefix = alloc.next_prefix(call_id)

    cash_res = str(params.get("cash_resource", "cash"))
    shares_res = str(params.get("shares_resource", "shares"))
    cash_asset = _validate_resource_type(
        cash_res, params.get("cash_asset"), spec, f"{path}.params.cash_resource"
    )
    shares_asset = _validate_resource_type(
        shares_res, params.get("shares_asset"), spec, f"{path}.params.shares_resource"
    )
    if cash_res == shares_res:
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            f"{path}.params",
            "continuous_lob requires distinct cash_resource and shares_resource.",
        )

    intent_types = _resolve_intent_list(call_spec, "lob_order")
    admit_expr = str(
        params.get("admit_expr", "intent.qty > 0 and intent.price > 0")
    )
    inst_id = call_id
    admit_id = alloc.fresh_id(prefix, "lob_order_validate")

    inst_body: dict[str, Any] = {
        "institution_id": inst_id,
        "version": int(call_spec.get("version", 1)),
        "phase": call_spec.get("phase", "resolve"),
        "intent_types": intent_types,
        "kernel": "std.lob.continuous@1",
        "input_semantics": "ordered_stream",
        "ordering_key": ["logical_time", "logical_seq", "intent_id"],
        "admit_expr": admit_expr,
        "tie_break": "logical_seq",
        "partitionable_by": list(params.get("partitionable_by", ["asset_id"])),
        "resource_scope": [cash_res, shares_res],
        "params": {
            "asset_id": str(params.get("asset_id", shares_res)),
            "cash_asset": str(params.get("cash_asset", cash_res)),
            "tick_size": int(params.get("tick_size", 1)),
            "maker_fee_bp": int(params.get("maker_fee_bp", 0)),
            "taker_fee_bp": int(params.get("taker_fee_bp", 0)),
            "time_in_force": str(params.get("time_in_force", "GTC")),
        },
        "settlement_legs": [
            {"resource": cash_res, "asset": cash_asset, "balanced": True},
            {"resource": shares_res, "asset": shares_asset, "balanced": True},
        ],
        "ops": [
            {"op": "Resolve", "kernel": "std.lob.continuous@1"},
            {"op": "Post", "resource": cash_res, "asset": cash_asset},
            {"op": "Post", "resource": shares_res, "asset": shares_asset},
            {"op": "Patch", "target": "public.order_book_state"},
            {"op": "Emit", "schema": "lob_trade_fact"},
        ],
        "provenance_macro": "macro.continuous_lob@1",
    }
    _copy_ordering_metadata(call_spec, inst_body)

    constraints = (
        {
            "id": admit_id,
            "kind": "hard",
            "scope": "item",
            "institution": inst_id,
            "expr": admit_expr,
            "on_violation": "reject",
            "message": "INVALID_LOB_ORDER",
        },
    )
    invariants = (
        {"kind": "nonnegative", "resource": cash_res, "asset": cash_asset},
        {"kind": "nonnegative", "resource": shares_res, "asset": shares_asset},
        {"kind": "balanced_journal", "asset": cash_asset},
        {"kind": "balanced_journal", "asset": shares_asset},
        {
            "kind": "custom_assert",
            "id": alloc.fresh_id(prefix, "no_crossed_book"),
            "expr": "public.best_bid < public.best_ask or public.best_ask == 0",
            "description": "Continuous LOB must never maintain a crossed book",
        },
    )
    metrics = (
        _metric_spec(f"{inst_id}.bid_ask_spread", "Top-of-book bid-ask spread"),
        _metric_spec(f"{inst_id}.order_flow_imbalance", "Order flow imbalance"),
        _metric_spec(f"{inst_id}.traded_volume", "Total LOB traded volume"),
    )
    return MacroExpansionBundle(
        institutions={inst_id: inst_body},
        invariants=invariants,
        constraints=constraints,
        metrics=metrics,
    )


def _expand_medical_reimbursement(
    call_id: str,
    call_spec: dict[str, Any],
    spec: dict[str, Any],
    alloc: _HygieneAllocator,
    path: str,
) -> MacroExpansionBundle:
    """AGIL-G: Sequential hospital capacity triage + budgeted tiered reimbursement."""
    params = call_spec.get("params", {})
    prefix = alloc.next_prefix(call_id)

    pool_res = str(params.get("pool_resource", "insurance_pool"))
    pool_asset = _validate_resource_type(
        pool_res, params.get("asset"), spec, f"{path}.params.pool_resource"
    )
    capacity_res = params.get("capacity_resource")
    if capacity_res is not None:
        capacity_res = str(capacity_res)
        _validate_resource_type(
            capacity_res, params.get("capacity_asset"), spec, f"{path}.params.capacity_resource"
        )

    rate_bp = int(params.get("reimbursement_rate_bp", 8000))
    if rate_bp < 0 or rate_bp > 10000:
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            f"{path}.params.reimbursement_rate_bp",
            f"reimbursement_rate_bp must be in [0, 10000], got {rate_bp}.",
        )
    deductible = int(params.get("deductible_minor_units", 0))
    cap = int(params.get("annual_cap_minor_units", 10_000_000))
    if deductible < 0 or cap < 0:
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            f"{path}.params",
            "deductible_minor_units and annual_cap_minor_units must be nonnegative.",
        )

    intent_types = _resolve_intent_list(call_spec, "claim")
    stage1_id = alloc.fresh_id(prefix, "capacity_triage")
    stage2_id = alloc.fresh_id(prefix, "tiered_reimburse")
    discharge_ev_id = alloc.fresh_id(prefix, "bed_discharge")
    elig_id = alloc.fresh_id(prefix, "eligibility_check")

    stage1_scope = [capacity_res] if capacity_res else []
    stage2_scope = [pool_res]
    combined_scope = list(dict.fromkeys(stage1_scope + stage2_scope))

    admit_expr = str(params.get("admit_expr", "intent.amount > 0"))
    formula_expr = str(
        params.get(
            "formula_expr",
            f"min({cap}, mul_bp(max(0, intent.amount - {deductible}), {rate_bp}))",
        )
    )

    inst_id = call_id
    score_field = str(params.get("score_field", params.get("priority_field", "severity")))
    inst_body: dict[str, Any] = {
        "institution_id": inst_id,
        "version": int(call_spec.get("version", 1)),
        "phase": call_spec.get("phase", "resolve"),
        "intent_types": intent_types,
        "resource_scope": combined_scope,
        "combinator": {
            "op": "sequential",
            "adapter": str(params.get("adapter", "allocated_only")),
            "steps": [
                {
                    "id": stage1_id,
                    "kernel": "std.allocate.capacity@1",
                    "admit_expr": admit_expr,
                    "resource_scope": stage1_scope,
                    "tie_break": str(params.get("tie_break", "addressed_lottery")),
                    "params": {
                        "resource_id": capacity_res or "slot",
                        "capacity": int(params.get("capacity", params.get("default_capacity", 100))),
                        "method": str(params.get("allocation_method", "priority_score")),
                        "score_field": score_field,
                        "priority_field": score_field,
                        "default_capacity": int(params.get("default_capacity", 100)),
                    },
                    "ops": [
                        {"op": "Resolve", "kernel": "std.allocate.capacity@1"},
                        {"op": "Patch", "target": "hospital.beds_used"},
                        {"op": "Emit", "schema": "care_admission_fact"},
                    ],
                },
                {
                    "id": stage2_id,
                    "kernel": "std.formula_budgeted@1",
                    "formula_expr": formula_expr,
                    "resource_scope": stage2_scope,
                    "tie_break": str(params.get("tie_break", "addressed_lottery")),
                    "params": {
                        "mode": "medical_reimbursement",
                        "asset": pool_asset,
                        "fund_account": str(params.get("fund_account", pool_res)),
                        "default_copay_bp": 10000 - rate_bp,
                        "default_deductible_cent": deductible,
                        "default_annual_cap_cent": cap,
                        "insolvency_policy": str(params.get("insolvency_policy", "PRO_RATA_HAIRCUT")),
                        "rate": {"numerator": rate_bp, "denominator": 10000},
                        "deductible_minor_units": deductible,
                        "annual_cap_minor_units": cap,
                        "oversubscription": str(params.get("oversubscription", "pro_rata")),
                        "rounding": str(params.get("rounding", "largest_remainder")),
                    },
                    "settlement_legs": [
                        {"resource": pool_res, "asset": pool_asset, "balanced": True}
                    ],
                    "ops": [
                        {"op": "Resolve", "kernel": "std.formula_budgeted@1"},
                        {"op": "Post", "resource": pool_res, "asset": pool_asset},
                        {"op": "Emit", "schema": "reimbursement_settlement_fact"},
                    ],
                },
            ],
        },
        "provenance_macro": "macro.medical_reimbursement@1",
    }
    _copy_ordering_metadata(call_spec, inst_body)

    constraints = (
        {
            "id": elig_id,
            "kind": "hard",
            "scope": "item",
            "institution": inst_id,
            "expr": admit_expr,
            "on_violation": "reject",
            "message": "INELIGIBLE_MEDICAL_CLAIM",
        },
    )
    invariants_list: list[dict[str, Any]] = [
        {"kind": "nonnegative", "resource": pool_res, "asset": pool_asset},
        {"kind": "balanced_journal", "asset": pool_asset},
    ]
    if capacity_res:
        invariants_list.append({"kind": "capacity_bound", "resource": capacity_res})
    events = (
        {
            "event_id": discharge_ev_id,
            "kind": "emit",
            "source_institution": inst_id,
            "topic": f"{prefix}release_capacity",
            "delay_ticks": int(params.get("length_of_stay_ticks", 3)),
            "max_microsteps": int(params.get("max_microsteps", 4)),
            "overflow": str(params.get("overflow", "defer_to_next_tick")),
        },
    )
    metrics = (
        _metric_spec(f"{inst_id}.total_reimbursement", "Total reimbursed minor units"),
        _metric_spec(f"{inst_id}.unmet_claim_ratio", "Share of claims unmet due to capacity/budget"),
        _metric_spec(f"{inst_id}.pool_solvency_bp", "Insurance pool solvency ratio in basis points"),
    )
    return MacroExpansionBundle(
        institutions={inst_id: inst_body},
        invariants=tuple(invariants_list),
        events=events,
        constraints=constraints,
        metrics=metrics,
    )


def _expand_social_feed_promotion(
    call_id: str,
    call_spec: dict[str, Any],
    spec: dict[str, Any],
    alloc: _HygieneAllocator,
    path: str,
) -> MacroExpansionBundle:
    """AGIL-I: Algorithmic feed ranking + traffic-pool promotion trigger."""
    params = call_spec.get("params", {})
    prefix = alloc.next_prefix(call_id)

    intent_types = _resolve_intent_list(call_spec, "publish_post")
    top_k = int(params.get("default_k", params.get("top_k", 10)))
    if top_k <= 0:
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            f"{path}.params.top_k",
            f"top_k must be positive, got {top_k}.",
        )
    promo_threshold_bp = int(params.get("promotion_ctr_bp", 1200))
    if promo_threshold_bp < 0 or promo_threshold_bp > 10000:
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            f"{path}.params.promotion_ctr_bp",
            f"promotion_ctr_bp must be in [0, 10000], got {promo_threshold_bp}.",
        )

    inst_id = call_id
    promo_ev_id = alloc.fresh_id(prefix, "traffic_pool_promote")
    mod_id = alloc.fresh_id(prefix, "content_moderation")
    admit_expr = str(params.get("admit_expr", "intent.quality_bp >= 0"))
    score_expr = str(
        params.get("score_expr", "intent.quality_bp * 7 + intent.engagement_bp * 3")
    )

    inst_body: dict[str, Any] = {
        "institution_id": inst_id,
        "version": int(call_spec.get("version", 1)),
        "phase": call_spec.get("phase", "resolve"),
        "intent_types": intent_types,
        "kernel": "std.rank.feed_exposure@1",
        "admit_expr": admit_expr,
        "score_expr": score_expr,
        "resource_scope": list(call_spec.get("resource_scope", [])),
        "params": {
            "default_k": top_k,
            "top_k": top_k,
            "pool_tiers": list(params.get("pool_tiers", [500, 5000, 50000])),
            "promotion_ctr_bp": promo_threshold_bp,
            "diversity_weight_bp": int(params.get("diversity_weight_bp", 1500)),
            "graph_layer": params.get("graph_layer"),
        },
        "ops": [
            {"op": "Resolve", "kernel": "std.rank.feed_exposure@1"},
            {"op": "Patch", "target": "content.pool_tier"},
            {"op": "Emit", "schema": "feed_exposure_fact"},
        ],
        "provenance_macro": "macro.social_feed_promotion@1",
    }
    _copy_ordering_metadata(call_spec, inst_body)

    constraints = (
        {
            "id": mod_id,
            "kind": "hard",
            "scope": "item",
            "institution": inst_id,
            "expr": admit_expr,
            "on_violation": "reject",
            "message": "CONTENT_POLICY_REJECTED",
        },
    )
    events = (
        {
            "event_id": promo_ev_id,
            "kind": "trigger_emit",
            "source_institution": inst_id,
            "topic": f"{prefix}pool_promoted",
            "condition": f"public.candidate_ctr_bp >= {promo_threshold_bp}",
            "patch_fields": ["content.pool_tier"],
            "delay_ticks": int(params.get("promotion_delay_ticks", 1)),
            "max_microsteps": int(params.get("max_microsteps", 8)),
            "overflow": str(params.get("overflow", "defer_to_next_tick")),
        },
    )
    invariants = (
        {
            "kind": "custom_assert",
            "id": alloc.fresh_id(prefix, "bounded_exposure"),
            "expr": f"public.max_delivered_items <= {top_k}",
            "description": "Delivered exposure items never exceed attention top_k budget",
        },
    )
    metrics = (
        _metric_spec(f"{inst_id}.exposure_gini", "Gini inequality of content exposure"),
        _metric_spec(f"{inst_id}.promotion_rate", "Fraction of posts promoted to higher pool tier"),
        _metric_spec(f"{inst_id}.avg_attention_utilization", "Average user attention slot utilization"),
    )
    return MacroExpansionBundle(
        institutions={inst_id: inst_body},
        invariants=invariants,
        events=events,
        constraints=constraints,
        metrics=metrics,
    )


def _expand_collective_quorum_vote(
    call_id: str,
    call_spec: dict[str, Any],
    spec: dict[str, Any],
    alloc: _HygieneAllocator,
    path: str,
) -> MacroExpansionBundle:
    """AGIL-G: Collective quorum voting with next-tick versioned Enact hook."""
    params = call_spec.get("params", {})
    prefix = alloc.next_prefix(call_id)

    quorum_bp = int(params.get("quorum_bp", 5000))
    approval_bp = int(params.get("threshold_bp", params.get("approval_threshold_bp", 5001)))
    effective_delay = int(params.get("effective_delay_ticks", 1))
    if not (0 < quorum_bp <= 10000 and 0 < approval_bp <= 10000):
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            f"{path}.params",
            "quorum_bp and approval_threshold_bp must be in (0, 10000].",
        )
    if effective_delay < 1:
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            f"{path}.params.effective_delay_ticks",
            "effective_delay_ticks must be >= 1 so rules never mutate mid-batch.",
        )

    intent_types = _resolve_intent_list(call_spec, "vote")
    rule_target = str(params.get("rule_target", "public.policy_version"))
    inst_id = call_id
    elig_id = alloc.fresh_id(prefix, "voter_eligibility")
    enact_ev_id = alloc.fresh_id(prefix, "enact_rule_upgrade")
    admit_expr = str(params.get("admit_expr", "intent.weight > 0"))

    inst_body: dict[str, Any] = {
        "institution_id": inst_id,
        "version": int(call_spec.get("version", 1)),
        "phase": call_spec.get("phase", "resolve"),
        "intent_types": intent_types,
        "kernel": "std.vote.collective@1",
        "admit_expr": admit_expr,
        "resource_scope": list(call_spec.get("resource_scope", [])),
        "params": {
            "quorum_bp": quorum_bp,
            "threshold_bp": approval_bp,
            "approval_threshold_bp": approval_bp,
            "voting_rule": str(params.get("voting_rule", "weighted_majority")),
            "deduplicate_by_agent": True,
        },
        "enact_hook": {
            "target_rule": rule_target,
            "effective_delay_ticks": effective_delay,
            "on_pass": "increment_version",
        },
        "ops": [
            {"op": "Resolve", "kernel": "std.vote.collective@1"},
            {"op": "Enact", "target": rule_target, "effective_delay_ticks": effective_delay},
            {"op": "Emit", "schema": "collective_vote_tally_fact"},
        ],
        "provenance_macro": "macro.collective_quorum_vote@1",
    }
    _copy_ordering_metadata(call_spec, inst_body)

    constraints = (
        {
            "id": elig_id,
            "kind": "hard",
            "scope": "item",
            "institution": inst_id,
            "expr": admit_expr,
            "on_violation": "reject",
            "message": "INELIGIBLE_OR_DUPLICATE_BALLOT",
        },
    )
    events = (
        {
            "event_id": enact_ev_id,
            "kind": "trigger_emit",
            "source_institution": inst_id,
            "topic": f"{prefix}enact_policy_version",
            "condition": f"public.vote_turnout_bp >= {quorum_bp} and public.vote_approval_bp >= {approval_bp}",
            "enact_rule": rule_target,
            "delay_ticks": effective_delay,
            "max_microsteps": int(params.get("max_microsteps", 4)),
            "overflow": str(params.get("overflow", "abort_with_trace")),
        },
    )
    invariants = (
        {
            "kind": "custom_assert",
            "id": alloc.fresh_id(prefix, "valid_ballot_count"),
            "expr": "public.valid_ballots <= public.eligible_voters",
            "description": "Valid ballots cannot exceed eligible voter count",
        },
    )
    metrics = (
        _metric_spec(f"{inst_id}.turnout_bp", "Voter turnout in basis points"),
        _metric_spec(f"{inst_id}.approval_bp", "Approval vote share in basis points"),
        _metric_spec(f"{inst_id}.rule_version", "Active enacted institutional version"),
    )
    return MacroExpansionBundle(
        institutions={inst_id: inst_body},
        invariants=invariants,
        events=events,
        constraints=constraints,
        metrics=metrics,
    )


def _expand_bilateral_market_match(
    call_id: str,
    call_spec: dict[str, Any],
    spec: dict[str, Any],
    alloc: _HygieneAllocator,
    path: str,
) -> MacroExpansionBundle:
    """AGIL-A: Gale-Shapley / Deferred Acceptance bilateral market matching."""
    params = call_spec.get("params", {})
    prefix = alloc.next_prefix(call_id)

    settlement_res = params.get("settlement_resource")
    settlement_asset: str | None = None
    resource_scope: list[str] = []
    if settlement_res is not None:
        settlement_res = str(settlement_res)
        settlement_asset = _validate_resource_type(
            settlement_res, params.get("asset"), spec, f"{path}.params.settlement_resource"
        )
        resource_scope.append(settlement_res)

    intent_types = _resolve_intent_list(call_spec, "match_preference")
    contract_layer = str(params.get("contract_layer", "contracts"))
    admit_expr = str(params.get("admit_expr", "len(intent.preferences) > 0"))
    inst_id = call_id
    elig_id = alloc.fresh_id(prefix, "match_eligibility")

    ops: list[dict[str, Any]] = [
        {"op": "Resolve", "kernel": "std.match.bilateral@1"},
        {"op": "Insert", "target": f"relation:{contract_layer}"},
        {"op": "Emit", "schema": "bilateral_match_fact"},
    ]
    settlement_legs: list[dict[str, Any]] = []
    invariants_list: list[dict[str, Any]] = [
        {
            "kind": "custom_assert",
            "id": alloc.fresh_id(prefix, "no_blocking_pairs"),
            "expr": "public.blocking_pair_count == 0",
            "description": "Deferred acceptance matching has zero blocking pairs",
        },
    ]
    if settlement_res and settlement_asset:
        ops.append({"op": "Post", "resource": settlement_res, "asset": settlement_asset})
        settlement_legs.append(
            {"resource": settlement_res, "asset": settlement_asset, "balanced": True}
        )
        invariants_list.append(
            {"kind": "nonnegative", "resource": settlement_res, "asset": settlement_asset}
        )
        invariants_list.append({"kind": "balanced_journal", "asset": settlement_asset})

    raw_algo = str(params.get("method") or params.get("algorithm") or "deferred_acceptance")
    _k5_method_map = {
        "gale_shapley_da": "deferred_acceptance",
        "gale_shapley": "deferred_acceptance",
        "da": "deferred_acceptance",
        "deferred_acceptance": "deferred_acceptance",
        "greedy": "greedy_surplus",
        "greedy_surplus": "greedy_surplus",
    }
    k5_method = _k5_method_map.get(raw_algo.strip().lower(), raw_algo)
    settle_contracts = bool(params.get("settle_contracts", bool(settlement_res)))

    inst_body: dict[str, Any] = {
        "institution_id": inst_id,
        "version": int(call_spec.get("version", 1)),
        "phase": call_spec.get("phase", "resolve"),
        "intent_types": intent_types,
        "kernel": "std.match.bilateral@1",
        "admit_expr": admit_expr,
        "resource_scope": resource_scope,
        "relation_updates": [contract_layer],
        "settlement_legs": settlement_legs,
        "params": {
            "method": k5_method,
            "algorithm": raw_algo,
            "settle_contracts": settle_contracts,
            "proposing_side": str(params.get("proposing_side", "left")),
            "tie_break": str(params.get("tie_break", "addressed_lottery")),
            "contract_layer": contract_layer,
        },
        "ops": ops,
        "provenance_macro": "macro.bilateral_market_match@1",
    }
    _copy_ordering_metadata(call_spec, inst_body)

    constraints = (
        {
            "id": elig_id,
            "kind": "hard",
            "scope": "item",
            "institution": inst_id,
            "expr": admit_expr,
            "on_violation": "reject",
            "message": "INVALID_MATCH_PREFERENCE",
        },
    )
    metrics = (
        _metric_spec(f"{inst_id}.match_rate_bp", "Fraction of proposing agents matched (bp)"),
        _metric_spec(f"{inst_id}.avg_rank_matched", "Average preference rank of matched partners"),
        _metric_spec(f"{inst_id}.blocking_pair_count", "Number of blocking pairs"),
    )
    return MacroExpansionBundle(
        institutions={inst_id: inst_body},
        invariants=tuple(invariants_list),
        constraints=constraints,
        metrics=metrics,
    )


def _expand_ostrom_cpr_governance(
    call_id: str,
    call_spec: dict[str, Any],
    spec: dict[str, Any],
    alloc: _HygieneAllocator,
    path: str,
) -> MacroExpansionBundle:
    """AGIL-I: Ostrom (1990) Common-Pool Resource harvest, monitoring & sanctions."""
    params = call_spec.get("params", {})
    prefix = alloc.next_prefix(call_id)

    cpr_res = str(params.get("cpr_resource", "cpr_stock"))
    sanction_res = str(params.get("sanction_resource", "sanction_pool"))
    cpr_asset = _validate_resource_type(
        cpr_res, params.get("cpr_asset"), spec, f"{path}.params.cpr_resource"
    )
    sanction_asset = _validate_resource_type(
        sanction_res, params.get("sanction_asset"), spec, f"{path}.params.sanction_resource"
    )

    harvest_quota = int(params.get("harvest_quota", 10))
    base_fine = int(params.get("base_fine_minor_units", 100))
    escalation_bp = int(params.get("escalation_multiplier_bp", 15000))
    if harvest_quota <= 0 or base_fine < 0 or escalation_bp < 10000:
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            f"{path}.params",
            "Ostrom CPR requires harvest_quota > 0, base_fine >= 0, escalation_multiplier_bp >= 10000.",
        )

    intent_types = _resolve_intent_list(call_spec, "harvest")
    harvest_stage_id = alloc.fresh_id(prefix, "cpr_harvest_alloc")
    sanction_stage_id = alloc.fresh_id(prefix, "graduated_sanction")
    regen_ev_id = alloc.fresh_id(prefix, "ecological_regen")
    quota_check_id = alloc.fresh_id(prefix, "harvest_bounds")

    admit_expr = str(params.get("admit_expr", "intent.amount >= 0"))
    fine_expr = str(
        params.get(
            "sanction_formula_expr",
            f"max(0, intent.amount - {harvest_quota}) * {base_fine}",
        )
    )

    inst_id = call_id
    inst_body: dict[str, Any] = {
        "institution_id": inst_id,
        "version": int(call_spec.get("version", 1)),
        "phase": call_spec.get("phase", "resolve"),
        "intent_types": intent_types,
        "resource_scope": [cpr_res, sanction_res],
        "combinator": {
            "op": "sequential",
            "adapter": str(params.get("adapter", "allocated_only")),
            "steps": [
                {
                    "id": harvest_stage_id,
                    "kernel": "std.allocate.capacity@1",
                    "admit_expr": admit_expr,
                    "resource_scope": [cpr_res],
                    "params": {
                        "resource_id": cpr_res,
                        "capacity": int(params.get("capacity", params.get("cpr_capacity", 100))),
                        "method": str(params.get("allocation_method", "proportional_hamilton")),
                        "quota_per_agent": harvest_quota,
                        "oversubscription": "pro_rata",
                        "rounding": "largest_remainder",
                    },
                    "settlement_legs": [
                        {"resource": cpr_res, "asset": cpr_asset, "balanced": True}
                    ],
                    "ops": [
                        {"op": "Resolve", "kernel": "std.allocate.capacity@1"},
                        {"op": "Post", "resource": cpr_res, "asset": cpr_asset},
                        {"op": "Emit", "schema": "cpr_harvest_fact"},
                    ],
                },
                {
                    "id": sanction_stage_id,
                    "kernel": "std.formula_budgeted@1",
                    "formula_expr": fine_expr,
                    "resource_scope": [sanction_res],
                    "params": {
                        "mode": "progressive_tax_subsidy",
                        "asset": sanction_asset,
                        "treasury_account": str(params.get("treasury_account", "@treasury")),
                        "brackets": [
                            list(b)
                            for b in params.get(
                                "sanction_brackets",
                                [[harvest_quota, 0], [None, int(params.get("sanction_rate_bp", 2500))]],
                            )
                        ],
                        "redistribution_bp": int(params.get("redistribution_bp", 0)),
                        "monitoring_prob_bp": int(params.get("monitoring_prob_bp", 5000)),
                        "base_fine_minor_units": base_fine,
                        "escalation_multiplier_bp": escalation_bp,
                        "harvest_quota": harvest_quota,
                    },
                    "settlement_legs": [
                        {"resource": sanction_res, "asset": sanction_asset, "balanced": True}
                    ],
                    "ops": [
                        {"op": "Resolve", "kernel": "std.formula_budgeted@1"},
                        {"op": "Post", "resource": sanction_res, "asset": sanction_asset},
                        {"op": "Patch", "target": "agent.violation_count"},
                        {"op": "Emit", "schema": "cpr_sanction_fact"},
                    ],
                },
            ],
        },
        "provenance_macro": "macro.ostrom_cpr_governance@1",
    }
    _copy_ordering_metadata(call_spec, inst_body)

    constraints = (
        {
            "id": quota_check_id,
            "kind": "hard",
            "scope": "item",
            "institution": inst_id,
            "expr": admit_expr,
            "on_violation": "reject",
            "message": "NEGATIVE_HARVEST_REQUEST",
        },
    )
    events = (
        {
            "event_id": regen_ev_id,
            "kind": "emit",
            "source_institution": inst_id,
            "topic": f"{prefix}cpr_regeneration",
            "interval": int(params.get("regen_cadence_ticks", 1)),
            "max_microsteps": int(params.get("max_microsteps", 4)),
            "overflow": str(params.get("overflow", "defer_to_next_tick")),
        },
    )
    invariants = (
        {"kind": "nonnegative", "resource": cpr_res, "asset": cpr_asset},
        {"kind": "nonnegative", "resource": sanction_res, "asset": sanction_asset},
        {"kind": "balanced_journal", "asset": cpr_asset},
        {"kind": "balanced_journal", "asset": sanction_asset},
    )
    metrics = (
        _metric_spec(f"{inst_id}.cpr_sustainability_bp", "Remaining CPR stock fraction (bp)"),
        _metric_spec(f"{inst_id}.compliance_rate_bp", "Quota compliance rate (bp)"),
        _metric_spec(f"{inst_id}.total_sanctions", "Total graduated sanction transfers"),
    )
    return MacroExpansionBundle(
        institutions={inst_id: inst_body},
        invariants=invariants,
        events=events,
        constraints=constraints,
        metrics=metrics,
    )


def _expand_complex_contagion_diffusion(
    call_id: str,
    call_spec: dict[str, Any],
    spec: dict[str, Any],
    alloc: _HygieneAllocator,
    path: str,
) -> MacroExpansionBundle:
    """AGIL-L: Granovetter (1978) / Centola (2010, 2018) complex contagion."""
    params = call_spec.get("params", {})
    prefix = alloc.next_prefix(call_id)

    threshold_bp = int(params.get("default_frac_thresh_bp", params.get("threshold_bp", 2500)))
    min_sources = int(params.get("default_abs_thresh", params.get("min_distinct_sources", 2)))
    max_microsteps = int(params.get("max_microsteps", 16))
    overflow = str(params.get("overflow", "abort_with_trace"))
    if not (0 <= threshold_bp <= 10000) or min_sources < 1 or max_microsteps < 1:
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            f"{path}.params",
            "Complex contagion requires 0 <= threshold_bp <= 10000, min_distinct_sources >= 1, max_microsteps >= 1.",
        )
    if overflow not in VALID_OVERFLOW_POLICIES:
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            f"{path}.params.overflow",
            f"Invalid overflow policy '{overflow}'; allowed: {sorted(VALID_OVERFLOW_POLICIES)}.",
        )

    intent_types = _resolve_intent_list(call_spec, "spread_signal")
    graph_layer = params.get("graph_layer")
    inst_id = call_id
    act_ev_id = alloc.fresh_id(prefix, "threshold_activation")
    guard_id = alloc.fresh_id(prefix, "contagion_threshold_guard")
    guard_expr = str(
        params.get(
            "activation_expr",
            f"public.neighbor_adopted_bp >= {threshold_bp} and public.distinct_sources >= {min_sources}",
        )
    )

    inst_body: dict[str, Any] = {
        "institution_id": inst_id,
        "version": int(call_spec.get("version", 1)),
        "phase": call_spec.get("phase", "resolve"),
        "intent_types": intent_types,
        "kernel": "std.flow.contagion@1",
        "resource_scope": list(call_spec.get("resource_scope", [])),
        "params": {
            "threshold_bp": threshold_bp,
            "default_frac_thresh_bp": threshold_bp,
            "min_distinct_sources": min_sources,
            "default_abs_thresh": min_sources,
            "graph_layer": graph_layer,
            **({k: params[k] for k in ("in_edges", "state_field", "rule", "frac_thresh_field", "abs_thresh_field") if k in params}),
            "mode": str(params.get("mode", "complex_contagion")),
            "max_microsteps": max_microsteps,
            "overflow": overflow,
        },
        "ops": [
            {"op": "Resolve", "kernel": "std.flow.contagion@1"},
            {"op": "Patch", "target": "agent.adopted"},
            {"op": "Emit", "schema": "contagion_activation_fact"},
        ],
        "provenance_macro": "macro.complex_contagion_diffusion@1",
    }
    _copy_ordering_metadata(call_spec, inst_body)

    constraints = (
        {
            "id": guard_id,
            "kind": "hard",
            "scope": "item",
            "institution": inst_id,
            "expr": guard_expr,
            "on_violation": "reject",
            "message": "THRESHOLD_NOT_MET",
        },
    )
    events = (
        {
            "event_id": act_ev_id,
            "kind": "trigger_emit",
            "source_institution": inst_id,
            "topic": f"{prefix}contagion_wave",
            "condition": guard_expr,
            "delay_ticks": int(params.get("delay_ticks", 0)),
            "max_microsteps": max_microsteps,
            "overflow": overflow,
        },
    )
    invariants = (
        {
            "kind": "custom_assert",
            "id": alloc.fresh_id(prefix, "bounded_adoption"),
            "expr": "public.adopted_fraction_bp >= 0 and public.adopted_fraction_bp <= 10000",
            "description": "Adopted fraction in basis points stays within [0, 10000]",
        },
    )
    metrics = (
        _metric_spec(f"{inst_id}.adopted_fraction_bp", "Population adoption fraction (bp)"),
        _metric_spec(f"{inst_id}.cascade_depth", "Maximum diffusion cascade wave depth"),
    )
    return MacroExpansionBundle(
        institutions={inst_id: inst_body},
        invariants=invariants,
        events=events,
        constraints=constraints,
        metrics=metrics,
    )


def _expand_tax_and_redistribute(
    call_id: str,
    call_spec: dict[str, Any],
    spec: dict[str, Any],
    alloc: _HygieneAllocator,
    path: str,
) -> MacroExpansionBundle:
    """AGIL-A: Progressive tax collection followed by budgeted UBI redistribution."""
    params = call_spec.get("params", {})
    prefix = alloc.next_prefix(call_id)

    pool_res = str(params.get("tax_pool_resource", "tax_pool"))
    pool_asset = _validate_resource_type(
        pool_res, params.get("asset"), spec, f"{path}.params.tax_pool_resource"
    )
    tax_rate_bp = int(params.get("tax_rate_bp", 2000))
    if not (0 <= tax_rate_bp <= 10000):
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            f"{path}.params.tax_rate_bp",
            f"tax_rate_bp must be in [0, 10000], got {tax_rate_bp}.",
        )

    intent_types = _resolve_intent_list(call_spec, "tax_filing")
    collect_id = alloc.fresh_id(prefix, "tax_collect")
    redist_id = alloc.fresh_id(prefix, "ubi_redistribute")
    treasury_acct = str(params.get("treasury_account", "@treasury"))
    raw_brackets = params.get("brackets")
    if isinstance(raw_brackets, list) and raw_brackets:
        brackets = [list(b) for b in raw_brackets]
    else:
        brackets = [[0, 0], [None, tax_rate_bp]]
    redistribution_bp = int(params.get("redistribution_bp", 10000))
    target_income_floor = int(params.get("target_income_floor", 0))
    universal_dividend = bool(params.get("universal_dividend", target_income_floor == 0))

    inst_id = call_id
    inst_body: dict[str, Any] = {
        "institution_id": inst_id,
        "version": int(call_spec.get("version", 1)),
        "phase": call_spec.get("phase", "resolve"),
        "intent_types": intent_types,
        "resource_scope": [pool_res],
        "combinator": {
            "op": "sequential",
            "adapter": str(params.get("adapter", "passthrough")),
            "steps": [
                {
                    "id": collect_id,
                    "kernel": "std.formula_budgeted@1",
                    "formula_expr": f"mul_bp(max(0, intent.income), {tax_rate_bp})",
                    "resource_scope": [pool_res],
                    "params": {
                        "mode": "progressive_tax_subsidy",
                        "asset": pool_asset,
                        "treasury_account": treasury_acct,
                        "brackets": brackets,
                        "redistribution_bp": redistribution_bp,
                        "target_income_floor": target_income_floor,
                        "universal_dividend": universal_dividend,
                        "direction": "collect",
                        "tax_rate_bp": tax_rate_bp,
                    },
                    "settlement_legs": [
                        {"resource": pool_res, "asset": pool_asset, "balanced": True}
                    ],
                    "ops": [
                        {"op": "Resolve", "kernel": "std.formula_budgeted@1"},
                        {"op": "Post", "resource": pool_res, "asset": pool_asset},
                    ],
                },
                {
                    "id": redist_id,
                    "kernel": "std.formula_budgeted@1",
                    "resource_scope": [pool_res],
                    "params": {
                        "mode": "progressive_tax_subsidy",
                        "asset": pool_asset,
                        "treasury_account": treasury_acct,
                        "brackets": [[None, 0]],
                        "redistribution_bp": 0,
                        "subsidy_budget": int(params.get("extra_subsidy_budget", 0)),
                        "target_income_floor": target_income_floor,
                        "universal_dividend": universal_dividend,
                        "direction": "redistribute",
                        "oversubscription": "pro_rata",
                        "rounding": "largest_remainder",
                    },
                    "settlement_legs": [
                        {"resource": pool_res, "asset": pool_asset, "balanced": True}
                    ],
                    "ops": [
                        {"op": "Resolve", "kernel": "std.formula_budgeted@1"},
                        {"op": "Post", "resource": pool_res, "asset": pool_asset},
                        {"op": "Emit", "schema": "fiscal_redistribution_fact"},
                    ],
                },
            ],
        },
        "provenance_macro": "macro.tax_and_redistribute@1",
    }
    _copy_ordering_metadata(call_spec, inst_body)

    invariants = (
        {"kind": "nonnegative", "resource": pool_res, "asset": pool_asset},
        {"kind": "balanced_journal", "asset": pool_asset},
    )
    metrics = (
        _metric_spec(f"{inst_id}.tax_collected", "Total taxes collected in minor units"),
        _metric_spec(f"{inst_id}.gini_after_transfer", "Post-transfer income Gini coefficient"),
    )
    return MacroExpansionBundle(
        institutions={inst_id: inst_body},
        invariants=invariants,
        metrics=metrics,
    )


def _expand_capacity_rationing(
    call_id: str,
    call_spec: dict[str, Any],
    spec: dict[str, Any],
    alloc: _HygieneAllocator,
    path: str,
) -> MacroExpansionBundle:
    """AGIL-G: Priority / lottery public-service capacity rationing."""
    params = call_spec.get("params", {})
    prefix = alloc.next_prefix(call_id)

    cap_res = str(params.get("capacity_resource", "service_slots"))
    _validate_resource_type(
        cap_res, params.get("asset"), spec, f"{path}.params.capacity_resource"
    )
    intent_types = _resolve_intent_list(call_spec, "request_slot")
    rel_ev_id = alloc.fresh_id(prefix, "slot_release")

    inst_id = call_id
    score_field = str(params.get("score_field", params.get("priority_field", "priority")))
    inst_body: dict[str, Any] = {
        "institution_id": inst_id,
        "version": int(call_spec.get("version", 1)),
        "phase": call_spec.get("phase", "resolve"),
        "intent_types": intent_types,
        "kernel": "std.allocate.capacity@1",
        "resource_scope": [cap_res],
        "params": {
            "resource_id": cap_res,
            "score_field": score_field,
            "priority_field": score_field,
            "tie_break": str(params.get("tie_break", "addressed_lottery")),
        },
        "ops": [
            {"op": "Resolve", "kernel": "std.allocate.capacity@1"},
            {"op": "Patch", "target": f"resource.{cap_res}"},
            {"op": "Emit", "schema": "capacity_allocation_fact"},
        ],
        "provenance_macro": "macro.capacity_rationing@1",
    }
    _copy_ordering_metadata(call_spec, inst_body)

    events = (
        {
            "event_id": rel_ev_id,
            "kind": "emit",
            "source_institution": inst_id,
            "topic": f"{prefix}release_slot",
            "interval": int(params.get("hold_ticks", 1)),
            "max_microsteps": int(params.get("max_microsteps", 4)),
            "overflow": str(params.get("overflow", "defer_to_next_tick")),
        },
    )
    invariants = ({"kind": "capacity_bound", "resource": cap_res},)
    metrics = (
        _metric_spec(f"{inst_id}.utilization_bp", "Capacity utilization rate (bp)"),
        _metric_spec(f"{inst_id}.waitlist_count", "Unfilled capacity request count"),
    )
    return MacroExpansionBundle(
        institutions={inst_id: inst_body},
        invariants=invariants,
        events=events,
        metrics=metrics,
    )


def _expand_circuit_breaker(
    call_id: str,
    call_spec: dict[str, Any],
    spec: dict[str, Any],
    alloc: _HygieneAllocator,
    path: str,
) -> MacroExpansionBundle:
    """AGIL-G: Executable ACTIVE -> HALTED -> ACTIVE circuit breaker with cooldown auto-reopen."""
    params = call_spec.get("params", {})
    prefix = alloc.next_prefix(call_id)

    threshold_bp = int(params.get("trigger_threshold_bp", 700))
    cooldown_ticks = int(params.get("cooldown_ticks", 2))
    if threshold_bp <= 0 or cooldown_ticks < 1:
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            f"{path}.params",
            "circuit_breaker requires trigger_threshold_bp > 0 and cooldown_ticks >= 1.",
        )

    raw_halt_flag = str(params.get("halt_flag", "market_halted"))
    halt_flag_key = raw_halt_flag[7:] if raw_halt_flag.startswith("public.") else raw_halt_flag
    signal_field = str(params.get("signal_field", "market_return_bp"))
    trigger_on = str(params.get("trigger_on", "abs")).lower()
    if trigger_on not in ("abs", "drop"):
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            f"{path}.params.trigger_on",
            f"circuit_breaker trigger_on must be 'abs' or 'drop', got {trigger_on!r}.",
        )

    intent_types = _resolve_intent_list(call_spec, "risk_signal")
    inst_id = call_id
    inst_body: dict[str, Any] = {
        "institution_id": inst_id,
        "version": int(call_spec.get("version", 1)),
        "phase": call_spec.get("phase", "resolve"),
        "intent_types": intent_types,
        "kernel": "std.formula_budgeted@1",
        "resource_scope": [],
        "params": {
            "mode": "circuit_breaker",
            "trigger_threshold_bp": threshold_bp,
            "cooldown_ticks": cooldown_ticks,
            "halt_flag": halt_flag_key,
            "signal_field": signal_field,
            "trigger_on": trigger_on,
        },
        "ops": [
            {"op": "Read", "target": f"public.{signal_field}"},
            {"op": "Resolve", "kernel": "std.formula_budgeted@1"},
            {"op": "Patch", "target": f"public.{halt_flag_key}"},
            {"op": "Patch", "target": "public.halt_until_tick"},
            {"op": "Schedule", "target": f"{prefix}circuit_breaker_reopen"},
            {"op": "Emit", "schema": "governance.circuit_breaker.step"},
        ],
        "provenance_macro": "macro.circuit_breaker@1",
    }
    _copy_ordering_metadata(call_spec, inst_body)

    constraints_list: list[dict[str, Any]] = []
    guarded_intents = params.get("guarded_intents")
    if isinstance(guarded_intents, list) and guarded_intents:
        gate_id = alloc.fresh_id(prefix, "circuit_halt_gate")
        constraints_list.append(
            {
                "id": gate_id,
                "kind": "hard",
                "scope": "item",
                "intent_types": [str(x) for x in guarded_intents],
                "expr": f"not public.{halt_flag_key}",
                "on_violation": "reject",
                "message": "MARKET_CIRCUIT_BREAKER_HALTED",
            }
        )

    metrics = (_metric_spec(f"{inst_id}.halt_count", "Cumulative circuit breaker triggers"),)
    return MacroExpansionBundle(
        institutions={inst_id: inst_body},
        constraints=tuple(constraints_list),
        metrics=metrics,
    )


def _expand_network_rewiring(
    call_id: str,
    call_spec: dict[str, Any],
    spec: dict[str, Any],
    alloc: _HygieneAllocator,
    path: str,
) -> MacroExpansionBundle:
    """AGIL-I: Executable K11 homophily/dynamic network rewiring over real GraphOverlay."""
    params = call_spec.get("params", {})
    prefix = alloc.next_prefix(call_id)

    max_degree = int(params.get("max_degree", 100))
    if max_degree <= 0:
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            f"{path}.params.max_degree",
            f"max_degree must be positive, got {max_degree}.",
        )
    graph_layer = str(params.get("graph_layer", params.get("layer_id", "social")))
    similarity_threshold_bp = int(
        params.get("similarity_threshold_bp", params.get("homophily_bp", 5000))
    )
    if not (0 <= similarity_threshold_bp <= 10_000):
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            f"{path}.params.similarity_threshold_bp",
            f"similarity_threshold_bp must be in [0, 10000], got {similarity_threshold_bp}.",
        )
    allow_self_loops = bool(params.get("allow_self_loops", False))
    intent_types = _resolve_intent_list(call_spec, "rewire_edge")

    inst_id = call_id
    k11_params: dict[str, Any] = {
        "layer_id": graph_layer,
        "graph_layer": graph_layer,
        "max_degree": max_degree,
        "similarity_threshold_bp": similarity_threshold_bp,
        "allow_self_loops": allow_self_loops,
        "attr_key": str(params.get("attr_key", "belief_bp")),
        "attr_range_bp": int(params.get("attr_range_bp", 20_000)),
        "drop_without_replacement": bool(params.get("drop_without_replacement", False)),
    }
    if "allow_third_party_rewire" in params:
        k11_params["allow_third_party_rewire"] = bool(params["allow_third_party_rewire"])

    inst_body: dict[str, Any] = {
        "institution_id": inst_id,
        "version": int(call_spec.get("version", 1)),
        "phase": call_spec.get("phase", "resolve"),
        "intent_types": intent_types,
        "kernel": "std.network.rewire@1",
        "resource_scope": [],
        "relation_updates": [graph_layer],
        "params": k11_params,
        "ops": [
            {"op": "Resolve", "kernel": "std.network.rewire@1"},
            {"op": "Insert", "target": f"relation:{graph_layer}"},
            {"op": "Retire", "target": f"relation:{graph_layer}"},
            {"op": "Patch", "target": f"public.graph_digest:{graph_layer}"},
            {"op": "Emit", "schema": "network.rewire.committed"},
        ],
        "provenance_macro": "macro.network_rewiring@1",
    }
    _copy_ordering_metadata(call_spec, inst_body)

    invariants = (
        {
            "kind": "custom_assert",
            "id": alloc.fresh_id(prefix, "max_degree_bound"),
            "expr": f"public.max_node_degree <= {max_degree}",
            "description": f"Graph layer '{graph_layer}' respects max_degree={max_degree}",
        },
    )
    metrics = (
        _metric_spec(f"{inst_id}.rewired_edges", "Edges inserted or retired per tick"),
        _metric_spec(f"{inst_id}.modularity", "Community modularity after rewiring"),
    )
    return MacroExpansionBundle(
        institutions={inst_id: inst_body},
        invariants=invariants,
        metrics=metrics,
    )


def _expand_reputation_ema_decay(
    call_id: str,
    call_spec: dict[str, Any],
    spec: dict[str, Any],
    alloc: _HygieneAllocator,
    path: str,
) -> MacroExpansionBundle:
    """AGIL-L: Executable exact integer basis-point EMA aggregation + optional baseline decay."""
    params = call_spec.get("params", {})
    prefix = alloc.next_prefix(call_id)
    alpha_bp = int(params.get("alpha_bp", 2000))
    decay_bp = int(params.get("decay_bp", 0))
    baseline_bp = int(params.get("baseline_bp", 5000))
    no_feedback = str(params.get("no_feedback", "retain")).lower()
    if not (0 <= alpha_bp <= 10_000):
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            f"{path}.params.alpha_bp",
            f"alpha_bp must be in [0, 10000], got {alpha_bp}.",
        )
    if not (0 <= decay_bp <= 10_000):
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            f"{path}.params.decay_bp",
            f"decay_bp must be in [0, 10000], got {decay_bp}.",
        )
    if no_feedback not in ("retain", "decay_to_baseline"):
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            f"{path}.params.no_feedback",
            f"no_feedback must be 'retain' or 'decay_to_baseline', got {no_feedback!r}.",
        )
    intent_types = _resolve_intent_list(call_spec, "endorse")
    attr_field = str(params.get("attribute_field", "agent.reputation_bp"))

    inst_id = call_id
    inst_body: dict[str, Any] = {
        "institution_id": inst_id,
        "version": int(call_spec.get("version", 1)),
        "phase": call_spec.get("phase", "resolve"),
        "intent_types": intent_types,
        "kernel": "std.formula_budgeted@1",
        "resource_scope": [],
        "attr_patches": [attr_field],
        "params": {
            "mode": "reputation_ema",
            "alpha_bp": alpha_bp,
            "decay_bp": decay_bp,
            "baseline_bp": baseline_bp,
            "no_feedback": no_feedback,
            "attribute_field": attr_field,
            "min_bp": int(params.get("min_bp", 0)),
            "max_bp": int(params.get("max_bp", 10_000)),
            "non_conserved": True,
        },
        "ops": [
            {"op": "Resolve", "kernel": "std.formula_budgeted@1"},
            {"op": "Patch", "target": attr_field},
            {"op": "Emit", "schema": "reputation.ema.updated"},
        ],
        "provenance_macro": "macro.reputation_ema_decay@1",
    }
    _copy_ordering_metadata(call_spec, inst_body)

    invariants = (
        {
            "kind": "custom_assert",
            "id": alloc.fresh_id(prefix, "reputation_bounds"),
            "expr": "public.min_reputation_bp >= 0 and public.max_reputation_bp <= 10000",
            "description": "Reputation basis points stay bounded in [0, 10000]",
        },
    )
    metrics = (_metric_spec(f"{inst_id}.mean_reputation_bp", "Mean population reputation (bp)"),)
    return MacroExpansionBundle(
        institutions={inst_id: inst_body},
        invariants=invariants,
        metrics=metrics,
    )


def _expand_endogenous_bank_run(
    call_id: str,
    call_spec: dict[str, Any],
    spec: dict[str, Any],
    alloc: _HygieneAllocator,
    path: str,
) -> MacroExpansionBundle:
    """AGIL-L: Executable Seq(K2(fifo/seeded_lottery, bank_reserve), K1(deposit_withdrawal))."""
    params = call_spec.get("params", {})
    prefix = alloc.next_prefix(call_id)

    reserve_res = str(params.get("reserve_resource", "bank_reserve"))
    reserve_asset = _validate_resource_type(
        reserve_res, params.get("asset"), spec, f"{path}.params.reserve_resource"
    )
    reserve_account = str(params.get("reserve_account", reserve_res))
    queue_method = str(params.get("queue_method", params.get("method", "fifo"))).lower()
    if queue_method not in ("fifo", "seeded_lottery", "priority_score", "proportional_hamilton"):
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            f"{path}.params.queue_method",
            f"endogenous_bank_run queue_method must be fifo/seeded_lottery/priority_score/proportional_hamilton, got {queue_method!r}.",
        )
    deposit_field = str(params.get("deposit_field", "deposit"))
    suspend_reserve_bp = int(params.get("suspend_reserve_bp", 0))
    if not (0 <= suspend_reserve_bp <= 10_000):
        raise CompileError(
            "MACRO_TYPE_MISMATCH",
            f"{path}.params.suspend_reserve_bp",
            f"suspend_reserve_bp must be in [0, 10000], got {suspend_reserve_bp}.",
        )

    intent_types = _resolve_intent_list(call_spec, "withdraw")
    queue_stage_id = alloc.fresh_id(prefix, "reserve_queue")
    settle_stage_id = alloc.fresh_id(prefix, "deposit_withdrawal")
    queue_resource_id = f"{reserve_res}_queue"

    inst_id = call_id
    inst_body: dict[str, Any] = {
        "institution_id": inst_id,
        "version": int(call_spec.get("version", 1)),
        "phase": call_spec.get("phase", "resolve"),
        "intent_types": intent_types,
        "resource_scope": [reserve_res],
        "combinator": {
            "op": "sequential",
            "adapter": str(params.get("adapter", "allocated_only")),
            "steps": [
                {
                    "id": queue_stage_id,
                    "kernel": "std.allocate.capacity@1",
                    "resource_scope": [reserve_res],
                    "tie_break": "logical_seq",
                    "params": {
                        "method": queue_method,
                        "resource_id": queue_resource_id,
                        "reserve_account": reserve_account,
                        "asset": reserve_asset,
                        "allow_partial": True,
                        "qty_field": "amount",
                        "cap_by_attr": deposit_field,
                    },
                    "ops": [
                        {"op": "Resolve", "kernel": "std.allocate.capacity@1"},
                    ],
                },
                {
                    "id": settle_stage_id,
                    "kernel": "std.formula_budgeted@1",
                    "resource_scope": [reserve_res],
                    "params": {
                        "mode": "deposit_withdrawal",
                        "asset": reserve_asset,
                        "reserve_account": reserve_account,
                        "resource_id": queue_resource_id,
                        "deposit_field": deposit_field,
                        "suspend_reserve_bp": suspend_reserve_bp,
                    },
                    "settlement_legs": [
                        {"resource": reserve_res, "asset": reserve_asset, "balanced": True}
                    ],
                    "ops": [
                        {"op": "Resolve", "kernel": "std.formula_budgeted@1"},
                        {"op": "Post", "resource": reserve_res, "asset": reserve_asset},
                        {"op": "Patch", "target": f"agent.{deposit_field}"},
                        {"op": "Emit", "schema": "banking.withdrawal.settled"},
                    ],
                },
            ],
        },
        "provenance_macro": "macro.endogenous_bank_run@1",
    }
    _copy_ordering_metadata(call_spec, inst_body)

    invariants = (
        {"kind": "nonnegative", "resource": reserve_res, "asset": reserve_asset},
        {"kind": "balanced_journal", "asset": reserve_asset},
    )
    metrics = (
        _metric_spec(f"{inst_id}.reserve_ratio_bp", "Bank liquid reserve ratio (bp)"),
        _metric_spec(f"{inst_id}.reserve_remaining", "Remaining bank liquid reserve"),
    )
    return MacroExpansionBundle(
        institutions={inst_id: inst_body},
        invariants=invariants,
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# Built-in AGIL Macro Registry (14 Macros across A / G / I / L)
# ---------------------------------------------------------------------------

MACRO_REGISTRY: dict[str, MacroDefinition] = {
    "macro.stock_call_auction@1": MacroDefinition(
        macro_id="macro.stock_call_auction@1",
        agil_domain="A",
        description="Trading-session gate + price-limit validate + uniform call auction + DvP journal.",
        declared_effects=frozenset(
            {
                EffectKind.READ.value,
                EffectKind.PLAN.value,
                EffectKind.LEDGER.value,
                EffectKind.WRITE.value,
                EffectKind.VERIFY.value,
                EffectKind.ENQUEUE.value,
                EffectKind.APPEND_FACT.value,
            }
        ),
        kernels_used=("std.auction.uniform_call@1",),
        expander=_expand_stock_call_auction,
        execution_tier="executable_verified",
    ),
    "macro.continuous_lob@1": MacroDefinition(
        macro_id="macro.continuous_lob@1",
        agil_domain="A",
        description="Logical-arrival ordered continuous limit order book with bilateral DvP settlement.",
        declared_effects=frozenset(
            {
                EffectKind.READ.value,
                EffectKind.PLAN.value,
                EffectKind.LEDGER.value,
                EffectKind.WRITE.value,
                EffectKind.VERIFY.value,
                EffectKind.APPEND_FACT.value,
            }
        ),
        kernels_used=("std.lob.continuous@1",),
        expander=_expand_continuous_lob,
        execution_tier="executable_verified",
    ),
    "macro.bilateral_market_match@1": MacroDefinition(
        macro_id="macro.bilateral_market_match@1",
        agil_domain="A",
        description="Gale-Shapley bilateral matching with contract edge creation and optional settlement.",
        declared_effects=frozenset(
            {
                EffectKind.READ.value,
                EffectKind.PLAN.value,
                EffectKind.CREATE.value,
                EffectKind.WRITE.value,
                EffectKind.LEDGER.value,
                EffectKind.VERIFY.value,
                EffectKind.APPEND_FACT.value,
            }
        ),
        kernels_used=("std.match.bilateral@1",),
        expander=_expand_bilateral_market_match,
        execution_tier="executable_verified",
    ),
    "macro.tax_and_redistribute@1": MacroDefinition(
        macro_id="macro.tax_and_redistribute@1",
        agil_domain="A",
        description="Sequential progressive tax collection and budget-balanced UBI redistribution.",
        declared_effects=frozenset(
            {
                EffectKind.READ.value,
                EffectKind.PLAN.value,
                EffectKind.LEDGER.value,
                EffectKind.WRITE.value,
                EffectKind.CREATE.value,
                EffectKind.VERIFY.value,
                EffectKind.APPEND_FACT.value,
            }
        ),
        kernels_used=("std.formula_budgeted@1",),
        expander=_expand_tax_and_redistribute,
        execution_tier="executable_verified",
    ),
    "macro.medical_reimbursement@1": MacroDefinition(
        macro_id="macro.medical_reimbursement@1",
        agil_domain="G",
        description="Sequential hospital capacity triage + budgeted tiered insurance reimbursement.",
        declared_effects=frozenset(
            {
                EffectKind.READ.value,
                EffectKind.PLAN.value,
                EffectKind.WRITE.value,
                EffectKind.CREATE.value,
                EffectKind.LEDGER.value,
                EffectKind.ENQUEUE.value,
                EffectKind.VERIFY.value,
                EffectKind.APPEND_FACT.value,
            }
        ),
        kernels_used=("std.allocate.capacity@1", "std.formula_budgeted@1"),
        expander=_expand_medical_reimbursement,
        execution_tier="executable_verified",
    ),
    "macro.collective_quorum_vote@1": MacroDefinition(
        macro_id="macro.collective_quorum_vote@1",
        agil_domain="G",
        description="Quorum collective voting with next-tick versioned Enact rule-upgrade hook.",
        declared_effects=frozenset(
            {
                EffectKind.READ.value,
                EffectKind.PLAN.value,
                EffectKind.WRITE.value,
                EffectKind.RULE_CHANGE.value,
                EffectKind.ENQUEUE.value,
                EffectKind.VERIFY.value,
                EffectKind.APPEND_FACT.value,
            }
        ),
        kernels_used=("std.vote.collective@1",),
        expander=_expand_collective_quorum_vote,
        execution_tier="executable_verified",
    ),
    "macro.capacity_rationing@1": MacroDefinition(
        macro_id="macro.capacity_rationing@1",
        agil_domain="G",
        description="Priority or lottery capacity rationing with scheduled slot release.",
        declared_effects=frozenset(
            {
                EffectKind.READ.value,
                EffectKind.PLAN.value,
                EffectKind.WRITE.value,
                EffectKind.LEDGER.value,
                EffectKind.ENQUEUE.value,
                EffectKind.VERIFY.value,
                EffectKind.APPEND_FACT.value,
            }
        ),
        kernels_used=("std.allocate.capacity@1",),
        expander=_expand_capacity_rationing,
        execution_tier="executable_verified",
    ),
    "macro.circuit_breaker@1": MacroDefinition(
        macro_id="macro.circuit_breaker@1",
        agil_domain="G",
        description="Executable ACTIVE->HALTED->ACTIVE circuit breaker with cooldown auto-reopen.",
        declared_effects=frozenset(
            {
                EffectKind.READ.value,
                EffectKind.PLAN.value,
                EffectKind.WRITE.value,
                EffectKind.RULE_CHANGE.value,
                EffectKind.ENQUEUE.value,
                EffectKind.VERIFY.value,
                EffectKind.APPEND_FACT.value,
            }
        ),
        kernels_used=("std.formula_budgeted@1",),
        expander=_expand_circuit_breaker,
        execution_tier="executable_verified",
    ),
    "macro.social_feed_promotion@1": MacroDefinition(
        macro_id="macro.social_feed_promotion@1",
        agil_domain="I",
        description="Algorithmic Top-K feed ranking + traffic-pool promotion trigger + exposure metrics.",
        declared_effects=frozenset(
            {
                EffectKind.READ.value,
                EffectKind.PLAN.value,
                EffectKind.WRITE.value,
                EffectKind.ENQUEUE.value,
                EffectKind.VERIFY.value,
                EffectKind.APPEND_FACT.value,
            }
        ),
        kernels_used=("std.rank.feed_exposure@1",),
        expander=_expand_social_feed_promotion,
        execution_tier="executable_verified",
    ),
    "macro.ostrom_cpr_governance@1": MacroDefinition(
        macro_id="macro.ostrom_cpr_governance@1",
        agil_domain="I",
        description="Ostrom (1990) CPR harvest capacity + peer monitoring + graduated sanction transfer.",
        declared_effects=frozenset(
            {
                EffectKind.READ.value,
                EffectKind.PLAN.value,
                EffectKind.WRITE.value,
                EffectKind.CREATE.value,
                EffectKind.LEDGER.value,
                EffectKind.ENQUEUE.value,
                EffectKind.VERIFY.value,
                EffectKind.APPEND_FACT.value,
            }
        ),
        kernels_used=("std.allocate.capacity@1", "std.formula_budgeted@1"),
        expander=_expand_ostrom_cpr_governance,
        execution_tier="executable_verified",
    ),
    "macro.network_rewiring@1": MacroDefinition(
        macro_id="macro.network_rewiring@1",
        agil_domain="I",
        description="Degree-capped homophily/dynamic network rewiring via K11 on real GraphOverlay.",
        declared_effects=frozenset(
            {
                EffectKind.READ.value,
                EffectKind.PLAN.value,
                EffectKind.CREATE.value,
                EffectKind.TOMBSTONE.value,
                EffectKind.WRITE.value,
                EffectKind.VERIFY.value,
                EffectKind.APPEND_FACT.value,
            }
        ),
        kernels_used=("std.network.rewire@1",),
        expander=_expand_network_rewiring,
        execution_tier="executable_verified",
    ),
    "macro.complex_contagion_diffusion@1": MacroDefinition(
        macro_id="macro.complex_contagion_diffusion@1",
        agil_domain="L",
        description="Granovetter/Centola multi-source threshold complex contagion diffusion.",
        declared_effects=frozenset(
            {
                EffectKind.READ.value,
                EffectKind.PLAN.value,
                EffectKind.WRITE.value,
                EffectKind.ENQUEUE.value,
                EffectKind.VERIFY.value,
                EffectKind.APPEND_FACT.value,
            }
        ),
        kernels_used=("std.flow.contagion@1",),
        expander=_expand_complex_contagion_diffusion,
        execution_tier="executable_verified",
    ),
    "macro.reputation_ema_decay@1": MacroDefinition(
        macro_id="macro.reputation_ema_decay@1",
        agil_domain="L",
        description="Non-conserved Bourdieu symbolic/reputation capital exact integer EMA + decay.",
        declared_effects=frozenset(
            {
                EffectKind.READ.value,
                EffectKind.PLAN.value,
                EffectKind.WRITE.value,
                EffectKind.VERIFY.value,
                EffectKind.APPEND_FACT.value,
            }
        ),
        kernels_used=("std.formula_budgeted@1",),
        expander=_expand_reputation_ema_decay,
        execution_tier="executable_verified",
    ),
    "macro.endogenous_bank_run@1": MacroDefinition(
        macro_id="macro.endogenous_bank_run@1",
        agil_domain="L",
        description="Real reserve & deposit-claim bank run via Seq(K2, K1(deposit_withdrawal)).",
        declared_effects=frozenset(
            {
                EffectKind.READ.value,
                EffectKind.PLAN.value,
                EffectKind.WRITE.value,
                EffectKind.CREATE.value,
                EffectKind.LEDGER.value,
                EffectKind.ENQUEUE.value,
                EffectKind.VERIFY.value,
                EffectKind.APPEND_FACT.value,
            }
        ),
        kernels_used=("std.allocate.capacity@1", "std.formula_budgeted@1"),
        expander=_expand_endogenous_bank_run,
        execution_tier="executable_verified",
    ),
}


def list_builtin_macros() -> dict[str, dict[str, Any]]:
    """Return metadata for all built-in AGIL macros."""
    return {
        mid: {
            "macro_id": mdef.macro_id,
            "agil_domain": mdef.agil_domain,
            "description": mdef.description,
            "declared_effects": sorted(mdef.declared_effects),
            "kernels_used": list(mdef.kernels_used),
            "execution_tier": mdef.execution_tier,
        }
        for mid, mdef in sorted(MACRO_REGISTRY.items())
    }


def _collect_existing_ids(spec: dict[str, Any]) -> set[str]:
    existing: set[str] = set()
    for section in ("institutions", "observations", "intents", "resources", "types"):
        sec = spec.get(section)
        if isinstance(sec, dict):
            existing.update(sec.keys())
        elif isinstance(sec, list):
            for item in sec:
                if isinstance(item, dict):
                    for k in ("institution_id", "id", "name", "view_id", "intent_type"):
                        if isinstance(item.get(k), str):
                            existing.add(item[k])
    constraints = spec.get("constraints")
    if isinstance(constraints, list):
        for item in constraints:
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                existing.add(item["id"])
    elif isinstance(constraints, dict):
        for sub in constraints.values():
            if isinstance(sub, list):
                for item in sub:
                    if isinstance(item, dict) and isinstance(item.get("id"), str):
                        existing.add(item["id"])
    events = spec.get("events")
    if isinstance(events, list):
        for item in events:
            if isinstance(item, dict):
                eid = item.get("event_id") or item.get("id")
                if isinstance(eid, str):
                    existing.add(eid)
    elif isinstance(events, dict):
        for sub in events.values():
            if isinstance(sub, list):
                for item in sub:
                    if isinstance(item, dict):
                        eid = item.get("event_id") or item.get("id")
                        if isinstance(eid, str):
                            existing.add(eid)
    for item in spec.get("invariants", []):
        if isinstance(item, dict):
            iid = item.get("invariant_id") or item.get("id")
            if isinstance(iid, str):
                existing.add(iid)
    return existing


def _expand_user_macro_spec(
    macro_id: str,
    user_defs: dict[str, dict[str, Any]],
    call_id: str,
    call_spec: dict[str, Any],
    alloc: _HygieneAllocator,
    path: str,
) -> MacroExpansionBundle:
    """Expand a user-defined composite MacroSpec (matching ``societyir_v1.schema.json``)."""
    mdef = user_defs[macro_id]
    prefix = alloc.next_prefix(call_id)
    call_params = call_spec.get("params", {}) if isinstance(call_spec.get("params"), dict) else {}
    raw_target = mdef.get("expands_to")
    if raw_target is None:
        raw_target = mdef.get("expand_to")
    if isinstance(raw_target, dict):
        targets = [raw_target]
    elif isinstance(raw_target, list):
        targets = [t for t in raw_target if isinstance(t, dict)]
    else:
        raise CompileError(
            "INVALID_MACRO_DEF",
            f"$.macros.{macro_id}",
            "Macro definition must declare 'expands_to' as an institution object or array.",
        )

    nested: list[dict[str, Any]] = []
    institutions: dict[str, dict[str, Any]] = {}

    for idx, child in enumerate(targets):
        child_copy = copy.deepcopy(child)
        child_local = str(child_copy.get("institution_id") or child_copy.get("id") or f"step_{idx}")
        child_id = alloc.fresh_id(prefix, child_local)
        if "macro" in child_copy or "macro_ref" in child_copy:
            if "macro_ref" in child_copy and "macro" not in child_copy:
                child_copy["macro"] = child_copy.pop("macro_ref")
            merged_params = dict(child_copy.get("params", {}))
            merged_params.update(call_params)
            child_copy["params"] = merged_params
            child_copy["id"] = child_id
            # Capability and effect caps are monotonically intersected and propagated
            # explicitly via inherited_res_cap / inherited_eff_cap in _expand_call.
            nested.append(child_copy)
        else:
            child_copy["institution_id"] = child_id
            if call_params:
                merged_params = dict(child_copy.get("params", {}))
                merged_params.update(call_params)
                child_copy["params"] = merged_params
            institutions[child_id] = child_copy

    return MacroExpansionBundle(
        institutions=institutions,
        invariants=tuple(copy.deepcopy(mdef.get("invariants", []))),
        events=tuple(copy.deepcopy(mdef.get("events", []))),
        constraints=tuple(copy.deepcopy(mdef.get("constraints", []))),
        metrics=tuple(copy.deepcopy(mdef.get("metrics", []))),
        nested_macros=tuple(nested),
    )


def _dedup_append_dicts(target: list[dict[str, Any]], items: tuple[dict[str, Any], ...]) -> None:
    seen = {repr(sorted(d.items())) for d in target if isinstance(d, dict)}
    for item in items:
        key = repr(sorted(item.items()))
        if key not in seen:
            target.append(copy.deepcopy(item))
            seen.add(key)


def _append_constraints(out: dict[str, Any], items: tuple[dict[str, Any], ...]) -> None:
    if not items:
        return
    existing = out.get("constraints")
    if existing is None:
        out["constraints"] = list(copy.deepcopy(items))
    elif isinstance(existing, list):
        _dedup_append_dicts(existing, items)
    elif isinstance(existing, dict):
        hard_list = existing.setdefault("hard", [])
        if isinstance(hard_list, list):
            _dedup_append_dicts(hard_list, items)


def _append_events(out: dict[str, Any], items: tuple[dict[str, Any], ...]) -> None:
    if not items:
        return
    existing = out.get("events")
    if existing is None:
        out["events"] = list(copy.deepcopy(items))
    elif isinstance(existing, list):
        _dedup_append_dicts(existing, items)
    elif isinstance(existing, dict):
        for ev in items:
            kind = str(ev.get("kind", "emit"))
            bucket = kind if kind in ("emit", "sample", "trigger_emit") else "emit"
            lst = existing.setdefault(bucket, [])
            if isinstance(lst, list):
                _dedup_append_dicts(lst, (ev,))


def _append_metrics(out: dict[str, Any], items: tuple[dict[str, Any], ...]) -> None:
    if not items:
        return
    evaluation = out.setdefault("evaluation", {})
    if not isinstance(evaluation, dict):
        return
    existing = evaluation.get("metrics")
    if existing is None:
        evaluation["metrics"] = list(copy.deepcopy(items))
    elif isinstance(existing, list):
        seen = {
            m.get("metric_id") or m.get("name")
            for m in existing
            if isinstance(m, dict)
        }
        for m in items:
            mid = m.get("metric_id") or m.get("name")
            if mid not in seen:
                existing.append(copy.deepcopy(m))
                seen.add(mid)
    elif isinstance(existing, dict):
        for m in items:
            mid = str(m.get("metric_id") or m.get("name"))
            if mid not in existing:
                existing[mid] = copy.deepcopy(m)


def _extract_user_macro_definitions(spec: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], list[tuple[str, dict[str, Any], str]]]:
    """Separate user-defined MacroSpecs (having expands_to) from direct macro calls."""
    user_defs: dict[str, dict[str, Any]] = {}
    direct_calls: list[tuple[str, dict[str, Any], str]] = []

    raw_macros = spec.get("macros")
    if isinstance(raw_macros, dict):
        for key in sorted(raw_macros.keys()):
            val = raw_macros[key]
            if not isinstance(val, dict):
                raise CompileError(
                    "INVALID_MACRO_CALL",
                    f"$.macros.{key}",
                    "Macro entry must be an object.",
                )
            if "expands_to" in val or "expand_to" in val:
                mid = str(val.get("macro_id") or val.get("name") or key)
                user_defs[mid] = val
                user_defs[key] = val
            elif "macro" in val or "macro_ref" in val:
                direct_calls.append((key, val, f"$.macros.{key}"))
            else:
                raise CompileError(
                    "INVALID_MACRO_CALL",
                    f"$.macros.{key}",
                    "Macro entry must specify either 'expands_to' (definition) or 'macro'/'macro_ref' (invocation).",
                )
    elif isinstance(raw_macros, list):
        for idx, val in enumerate(raw_macros):
            if not isinstance(val, dict):
                raise CompileError(
                    "INVALID_MACRO_CALL",
                    f"$.macros[{idx}]",
                    "Macro entry must be an object.",
                )
            if "expands_to" in val or "expand_to" in val:
                mid = str(val.get("macro_id") or val.get("name") or f"user_macro_{idx}")
                user_defs[mid] = val
            elif "macro" in val or "macro_ref" in val:
                call_id = str(val.get("id") or val.get("institution_id") or f"macro_inst_{idx}")
                direct_calls.append((call_id, val, f"$.macros[{idx}]"))
            else:
                raise CompileError(
                    "INVALID_MACRO_CALL",
                    f"$.macros[{idx}]",
                    "Macro entry must specify either 'expands_to' or 'macro'/'macro_ref'.",
                )
    elif raw_macros is not None:
        raise CompileError(
            "SCHEMA_VALIDATION_ERROR",
            "$.macros",
            "Top-level 'macros' must be a list or object.",
        )

    # Also support legacy/test macro_definitions key if provided directly to desugar_macros
    extra_defs = spec.get("macro_definitions")
    if isinstance(extra_defs, dict):
        for k, v in extra_defs.items():
            if isinstance(v, dict):
                user_defs[k] = v

    return user_defs, direct_calls


def _normalize_institutions_container(out: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], bool]:
    """Convert institutions (dict or list) into an ordered dict, recording original container type."""
    raw = out.get("institutions")
    if raw is None:
        out["institutions"] = {}
        return out["institutions"], False
    if isinstance(raw, dict):
        return raw, False
    if isinstance(raw, list):
        mapped: dict[str, dict[str, Any]] = {}
        for idx, item in enumerate(raw):
            if not isinstance(item, dict):
                raise CompileError(
                    "SCHEMA_VALIDATION_ERROR",
                    f"$.institutions[{idx}]",
                    "Institution entry must be an object.",
                )
            iid = str(item.get("institution_id") or item.get("id") or f"inst_{idx}")
            if iid in mapped:
                raise CompileError(
                    "DUPLICATE_ID",
                    f"$.institutions[{idx}]",
                    f"Duplicate institution ID '{iid}'.",
                )
            item_copy = copy.deepcopy(item)
            item_copy.setdefault("institution_id", iid)
            mapped[iid] = item_copy
        out["institutions"] = mapped
        return mapped, True
    raise CompileError(
        "SCHEMA_VALIDATION_ERROR",
        "$.institutions",
        "'institutions' must be an object or array.",
    )


def desugar_macros(
    spec: dict[str, Any],
    *,
    max_depth: int = MAX_EXPANSION_DEPTH,
    max_expanded_nodes: int = MAX_EXPANDED_NODES,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Hygienically desugar all L1 macros in ``spec`` to pure L0 Core IR.

    Accepts macro calls in:
    - ``spec["institutions"]`` entries having ``"macro"`` or ``"macro_ref"``
    - ``spec["macros"]`` (either user-defined ``MacroSpec`` templates or direct calls)

    Returns ``(desugared_spec, desugar_trace)``.
    """
    if not isinstance(spec, dict):
        raise CompileError("SCHEMA_VALIDATION_ERROR", "$", "Spec must be a JSON object.")

    out = copy.deepcopy(spec)
    out.setdefault("invariants", [])

    inst_map, was_list = _normalize_institutions_container(out)
    user_macro_defs, direct_calls = _extract_user_macro_definitions(out)
    out.pop("macros", None)
    out.pop("macro_definitions", None)

    alloc = _HygieneAllocator(_collect_existing_ids(out))
    trace: list[dict[str, Any]] = []
    total_expanded_nodes = 0

    def _parse_optional_cap(raw: Any, cap_path: str, label: str) -> frozenset[str] | None:
        if raw is None:
            return None
        if not isinstance(raw, (list, tuple, set, frozenset)) or not all(
            isinstance(x, str) for x in raw
        ):
            raise CompileError(
                "MACRO_TYPE_MISMATCH",
                cap_path,
                f"{label} must be a list of strings.",
            )
        return frozenset(raw)

    def _expand_call(
        call_id: str,
        call_spec: dict[str, Any],
        path: str,
        depth: int,
        active_stack: tuple[str, ...],
        inherited_res_cap: frozenset[str] | None = None,
        inherited_eff_cap: frozenset[str] | None = None,
    ) -> tuple[set[str], set[str]]:
        nonlocal total_expanded_nodes

        if depth > max_depth:
            raise CompileError(
                "MACRO_MAX_DEPTH",
                path,
                f"Macro expansion depth {depth} exceeds max_depth={max_depth} "
                f"(chain: {' -> '.join(active_stack)}).",
            )

        macro_id = call_spec.get("macro") or call_spec.get("macro_ref")
        if not isinstance(macro_id, str) or not macro_id:
            raise CompileError(
                "INVALID_MACRO_CALL",
                path,
                "Macro invocation must specify a non-empty string 'macro' or 'macro_ref' ID.",
            )

        if macro_id in active_stack:
            cycle = " -> ".join((*active_stack, macro_id))
            raise CompileError(
                "MACRO_CYCLE",
                path,
                f"Circular macro reference detected: {cycle}.",
            )

        _check_finite_numbers(call_spec.get("params", {}), f"{path}.params")

        is_builtin = macro_id in MACRO_REGISTRY
        is_user = macro_id in user_macro_defs
        if not is_builtin and not is_user:
            raise CompileError(
                "UNKNOWN_MACRO",
                path,
                f"Unknown macro '{macro_id}'. Built-in macros: {sorted(MACRO_REGISTRY.keys())}.",
            )

        # Condition 3: Monotone capability non-escalation envelope (None = unrestricted, [] = deny-all)
        call_granted = _parse_optional_cap(
            call_spec.get("granted_resources"), f"{path}.granted_resources", "granted_resources"
        )
        call_cap = _parse_optional_cap(
            call_spec.get("capability_cap"), f"{path}.capability_cap", "capability_cap"
        )
        def_cap = (
            _parse_optional_cap(
                user_macro_defs[macro_id].get("capability_cap"),
                f"$.macros.{macro_id}.capability_cap",
                "capability_cap",
            )
            if is_user
            else None
        )
        call_scope = (
            _parse_optional_cap(
                call_spec.get("resource_scope"), f"{path}.resource_scope", "resource_scope"
            )
            if call_granted is None and call_cap is None
            else None
        )
        effective_res_cap = intersect_defined(
            inherited_res_cap, def_cap, call_granted, call_cap, call_scope
        )

        # Condition 4: Monotone effect non-escalation envelope (None = unrestricted, [] = deny-all)
        if is_builtin:
            mdef = MACRO_REGISTRY[macro_id]
            agil_domain = mdef.agil_domain
            execution_tier = mdef.execution_tier
            base_eff_cap: frozenset[str] | None = mdef.declared_effects
            bundle = mdef.expander(call_id, call_spec, out, alloc, path)
        else:
            udef = user_macro_defs[macro_id]
            agil_domain = str(udef.get("agil_domain", "CUSTOM"))
            execution_tier = str(udef.get("execution_tier", "user_defined"))
            local_max = udef.get("max_depth")
            if isinstance(local_max, int) and depth > local_max:
                raise CompileError(
                    "MACRO_MAX_DEPTH",
                    path,
                    f"Macro '{macro_id}' depth {depth} exceeds macro-local max_depth={local_max}.",
                )
            def_eff_cap = _parse_optional_cap(
                udef.get("effect_cap"), f"$.macros.{macro_id}.effect_cap", "effect_cap"
            )
            def_decl_eff = _parse_optional_cap(
                udef.get("declared_effects"),
                f"$.macros.{macro_id}.declared_effects",
                "declared_effects",
            )
            base_eff_cap = intersect_defined(def_eff_cap, def_decl_eff)
            bundle = _expand_user_macro_spec(
                macro_id, user_macro_defs, call_id, call_spec, alloc, path
            )

        caller_decl_eff = _parse_optional_cap(
            call_spec.get("declared_effects"), f"{path}.declared_effects", "declared_effects"
        )
        caller_eff_cap = _parse_optional_cap(
            call_spec.get("effect_cap"), f"{path}.effect_cap", "effect_cap"
        )
        effective_eff_cap = intersect_defined(
            inherited_eff_cap, base_eff_cap, caller_decl_eff, caller_eff_cap
        )
        allowed_effects: frozenset[str] = (
            effective_eff_cap
            if effective_eff_cap is not None
            else frozenset(e.value for e in EffectKind)
        )

        # Condition 1: Bounded expanded nodes
        node_count = _count_bundle_nodes(bundle)
        total_expanded_nodes += node_count
        if total_expanded_nodes > max_expanded_nodes:
            raise CompileError(
                "MACRO_MAX_NODES",
                path,
                f"Expanded macro node count {total_expanded_nodes} exceeds "
                f"max_expanded_nodes={max_expanded_nodes}.",
            )

        # Verify all expanded kernels are registered in K1..K8 and adapters are known
        kernels_used: list[str] = []
        for gen_id, gen_inst in bundle.institutions.items():
            validate_adapters_in_node(gen_inst, f"{path} -> {gen_id}")
            for kid in _collect_institution_kernels(gen_inst):
                if kid not in CANONICAL_KERNEL_IDS:
                    raise CompileError(
                        "UNKNOWN_KERNEL",
                        f"{path} -> {gen_id}",
                        f"Macro '{macro_id}' expanded to unregistered kernel '{kid}'.",
                    )
                if kid not in kernels_used:
                    kernels_used.append(kid)

        # Direct bundle footprint
        subtree_touched: set[str] = set()
        for gen_inst in bundle.institutions.values():
            subtree_touched.update(_collect_institution_resources(gen_inst))
        subtree_effects: set[str] = _infer_bundle_effects(bundle)

        def _verify_caps(touched: set[str], inferred: set[str]) -> None:
            if effective_res_cap is not None:
                if not effective_res_cap:
                    # Explicit deny-all ([]) forbids touching ANY resource
                    unauthorized = sorted(touched)
                else:
                    unauthorized = sorted(
                        r for r in touched if r not in effective_res_cap and r not in extract_system_accounts(out)
                    )
                if unauthorized:
                    raise CompileError(
                        "MACRO_CAPABILITY_ESCALATION",
                        path,
                        f"Macro '{macro_id}' attempted to access resources {unauthorized} "
                        f"outside granted_resources={sorted(effective_res_cap)}.",
                    )
            if effective_eff_cap is not None:
                escalated = sorted(inferred - effective_eff_cap)
                if escalated:
                    raise CompileError(
                        "MACRO_EFFECT_ESCALATION",
                        path,
                        f"Macro '{macro_id}' expanded to unauthorized effects {escalated} "
                        f"outside declared envelope {sorted(effective_eff_cap)}.",
                    )

        # Verify direct bundle before committing
        _verify_caps(subtree_touched, subtree_effects)

        # Commit expanded Core IR nodes into canonical output spec
        for gen_id, gen_inst in bundle.institutions.items():
            if gen_id in inst_map and gen_id != call_id:
                raise CompileError(
                    "MACRO_HYGIENE_COLLISION",
                    path,
                    f"Macro expansion ID '{gen_id}' collided with an existing institution.",
                )
            inst_map[gen_id] = gen_inst

        _dedup_append_dicts(out["invariants"], bundle.invariants)
        _append_events(out, bundle.events)
        _append_constraints(out, bundle.constraints)
        _append_metrics(out, bundle.metrics)

        # Condition 6: Provenance trace (parent entry recorded before children; updated with full subtree)
        trace_entry: dict[str, Any] = {
            "macro_call_id": call_id,
            "macro_id": macro_id,
            "agil_domain": agil_domain,
            "execution_tier": execution_tier,
            "depth": depth,
            "source_path": path,
            "granted_resources": sorted(effective_res_cap)
            if effective_res_cap is not None
            else sorted(subtree_touched),
            "touched_resources": sorted(subtree_touched),
            "declared_effects": sorted(allowed_effects),
            "inferred_effects": sorted(subtree_effects),
            "generated_institutions": sorted(bundle.institutions.keys()),
            "generated_constraints": [c.get("id", "") for c in bundle.constraints],
            "generated_events": [e.get("event_id", "") for e in bundle.events],
            "generated_invariants": [i.get("kind", "") for i in bundle.invariants],
            "generated_metrics": [m.get("metric_id", "") for m in bundle.metrics],
            "kernels_used": kernels_used,
        }
        trace.append(trace_entry)

        # Recursively expand any nested composite macros with strictly monotone inherited caps
        for nested_call in bundle.nested_macros:
            nested_id = str(
                nested_call.get("id")
                or nested_call.get("institution_id")
                or alloc.fresh_id("__nested__", "call")
            )
            child_touched, child_effects = _expand_call(
                nested_id,
                nested_call,
                f"{path}.{nested_id}",
                depth + 1,
                (*active_stack, macro_id),
                inherited_res_cap=effective_res_cap,
                inherited_eff_cap=effective_eff_cap,
            )
            subtree_touched.update(child_touched)
            subtree_effects.update(child_effects)

        # Verify full expanded tree obeys Resources(expand(M)) <= Cap(M) and Effects(expand(M)) <= Cap(M)
        _verify_caps(subtree_touched, subtree_effects)

        # Reflect complete subtree footprint in provenance trace
        trace_entry["touched_resources"] = sorted(subtree_touched)
        if effective_res_cap is None:
            trace_entry["granted_resources"] = sorted(subtree_touched)
        trace_entry["inferred_effects"] = sorted(subtree_effects)

        return subtree_touched, subtree_effects

    # 1. Expand macros embedded inside spec["institutions"]
    insts_snapshot = list(inst_map.items())
    for inst_id, inst_def in insts_snapshot:
        if isinstance(inst_def, dict) and ("macro" in inst_def or "macro_ref" in inst_def):
            del inst_map[inst_id]
            _expand_call(
                inst_id,
                inst_def,
                f"$.institutions.{inst_id}",
                depth=1,
                active_stack=(),
            )
        elif isinstance(inst_def, dict):
            validate_adapters_in_node(inst_def, f"$.institutions.{inst_id}")

    # 2. Expand direct macro invocations declared under top-level spec["macros"]
    for call_id, call_spec, call_path in direct_calls:
        _expand_call(
            call_id,
            call_spec,
            call_path,
            depth=1,
            active_stack=(),
        )

    # Preserve original container type if institutions was supplied as a list
    if was_list:
        out["institutions"] = list(inst_map.values())

    return out, trace


__all__ = [
    "CompileError",
    "KERNEL_BASE_EFFECTS",
    "KNOWN_ADAPTERS",
    "MACRO_REGISTRY",
    "MAX_EXPANDED_NODES",
    "MAX_EXPANSION_DEPTH",
    "MacroDefinition",
    "MacroExpansionBundle",
    "OP_TO_EFFECT",
    "SYSTEM_ACCOUNTS",
    "VALID_OVERFLOW_POLICIES",
    "desugar_macros",
    "extract_system_accounts",
    "infer_kernel_effects",
    "intersect_defined",
    "list_builtin_macros",
    "normalize_kernel_id",
    "validate_adapters_in_node",
]
