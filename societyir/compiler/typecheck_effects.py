"""Compiler-Inferred Effect & Capability Checker, Write-Skew Detector, Unit Auditor,
and Causal Cycle Verifier for SocietyIR v1.0-beta.

Implements the formal static verification layer (Section 2.4, Bug 3, Bug 4):
1. Never trusts user-declared effects blindly — infers exact read, write,
   ledger, rule-change, schedule, and verify effects for every observation,
   decision, constraint, institution, event, and invariant.
2. Enforces Agency-Institution Separation (Hurwicz 1973; Maskin 1999):
   agent decisions/policies can only emit Intent effects (ORACLE / APPEND_INTENT),
   never direct LEDGER / WRITE / RULE_CHANGE mutations.
3. Detects Resource Write-Skew Conflicts across concurrent institutions
   (inside ``parallel`` combinators or unordered same-phase top-level batches)
   that write/debit the same conserved or capacitated resource without explicit
   sequential ordering or disjoint ``partitionable_by`` ownership.
4. Audits all formula/guard/invariant expressions using ``SafeExprEvaluator`` and
   ``check_unit_compatibility`` to catch unsafe/unbounded ASTs and dimensional
   unit mismatches (e.g., CNY + USD or CNY + Shares) at compile time.
5. Detects endogenous causal trigger cycles via Tarjan's SCC and enforces
   explicit ``max_microsteps`` + deterministic ``overflow`` policies.
6. Auto-generates ``balanced_journal``, ``nonnegative``, and ``capacity_bound``
   proof obligations for every conserved/capacitated resource ledger.
"""

from __future__ import annotations

import ast
import heapq
import re
from dataclasses import dataclass, field
from typing import Any

from societyir.compiler.desugar import (
    KERNEL_BASE_EFFECTS,
    OP_TO_EFFECT,
    SYSTEM_ACCOUNTS,
    VALID_OVERFLOW_POLICIES,
    CompileError,
    extract_system_accounts,
    infer_kernel_effects,
    normalize_kernel_id,
)
from societyir.schema.expr_dsl import (
    SafeExprError,
    SafeExprEvaluator,
    check_unit_compatibility,
)
from societyir.schema.types import (
    CANONICAL_KERNEL_IDS,
    EffectKind,
    LedgerKind,
    StalenessClass,
)

MAX_MICROSTEPS_UPPER_BOUND: int = 10000

KERNEL_DEFAULT_STALENESS: dict[str, StalenessClass] = {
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

KERNEL_DEFAULT_PARTITION_KEYS: dict[str, tuple[str, ...]] = {
    "std.formula_budgeted@1": ("pool_id",),
    "std.allocate.capacity@1": ("facility_id", "resource_id", "provider_id"),
    "std.auction.uniform_call@1": ("asset_id",),
    "std.lob.continuous@1": ("asset_id",),
    "std.match.bilateral@1": ("market_id",),
    "std.rank.feed_exposure@1": ("user_id",),
    "std.vote.collective@1": ("proposal_id",),
    "std.flow.contagion@1": ("community_id",),
    "std.auction.sealed_bid@1": ("auction_id",),
    "std.protocol.bargain@1": ("negotiation_id",),
    "std.network.rewire@1": ("layer_id",),
    "std.match.posted_offer@1": ("market_id",),
    "std.finance.balance_sheet@1": (),
    "std.aggregate.cross_section@1": (),
}

VALID_PARTITION_KEYS: frozenset[str] = frozenset(
    {
        "asset_id",
        "provider_id",
        "pool_id",
        "facility_id",
        "resource_id",
        "account_id",
        "region_id",
        "user_id",
        "community_id",
        "market_id",
        "proposal_id",
        "auction_id",
        "negotiation_id",
        "layer_id",
    }
)

_PHASE_RANK: dict[str, int] = {
    "activate": 0,
    "observe": 1,
    "decide": 2,
    "admit": 3,
    "resolve": 4,
    "settle": 5,
    "publish": 6,
}

_STALENESS_ORDER: dict[StalenessClass, int] = {
    StalenessClass.EXPLICIT_ORDER: 0,
    StalenessClass.STRICT_LOGICAL_BATCH: 1,
    StalenessClass.STRICT_CONSISTENT_OR_QUOTA: 2,
    StalenessClass.DYNAMIC_TIGHTEN: 3,
    StalenessClass.BOUNDED_STALENESS_OK: 4,
}

_FORBIDDEN_DECISION_EFFECTS: frozenset[str] = frozenset(
    {
        EffectKind.LEDGER.value,
        EffectKind.WRITE.value,
        EffectKind.RULE_CHANGE.value,
        EffectKind.CREATE.value,
        EffectKind.TOMBSTONE.value,
        EffectKind.ATOMIC_COMMIT.value,
    }
)

_EXPR_KEY_SUFFIXES: tuple[str, ...] = (
    "_expr",
    "_pred",
    "_formula",
    "_cond",
)
_EXPR_EXACT_KEYS: frozenset[str] = frozenset(
    {"expr", "pred", "predicate", "condition", "guard", "formula"}
)
_EXPR_LIST_KEYS: frozenset[str] = frozenset(
    {
        "admit_gates",
        "gates",
        "preconditions",
        "gate_expr",
        "admit_expr",
        "custom_assert",
    }
)
_FIELD_REF_RE = re.compile(r"\b(?:public|self|agent|intent|entity|resource|balances)\.[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class NodeEffectSummary:
    """Compiler-inferred effect and capability summary for a single IR node."""

    node_id: str
    node_kind: str
    reads: frozenset[str] = frozenset()
    writes: frozenset[str] = frozenset()
    ledger_reads: frozenset[str] = frozenset()
    ledger_writes: frozenset[str] = frozenset()
    rule_changes: frozenset[str] = frozenset()
    schedules: frozenset[str] = frozenset()
    effects: frozenset[str] = frozenset()
    required_capabilities: frozenset[str] = frozenset()
    obligations: tuple[str, ...] = ()
    declared_effects: frozenset[str] | None = None
    partitionable_by: tuple[str, ...] = ()
    staleness_class: str = StalenessClass.STRICT_LOGICAL_BATCH.value

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "node_kind": self.node_kind,
            "reads": sorted(self.reads),
            "writes": sorted(self.writes),
            "ledger_reads": sorted(self.ledger_reads),
            "ledger_writes": sorted(self.ledger_writes),
            "rule_changes": sorted(self.rule_changes),
            "schedules": sorted(self.schedules),
            "effects": sorted(self.effects),
            "required_capabilities": sorted(self.required_capabilities),
            "obligations": list(self.obligations),
            "declared_effects": sorted(self.declared_effects)
            if self.declared_effects is not None
            else None,
            "partitionable_by": list(self.partitionable_by),
            "staleness_class": self.staleness_class,
        }


@dataclass(frozen=True)
class WriteSkewConflict:
    """Detected concurrent write/debit conflict on a conserved/capacitated resource."""

    institution_a: str
    institution_b: str
    resource: str
    phase: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "institution_a": self.institution_a,
            "institution_b": self.institution_b,
            "resource": self.resource,
            "phase": self.phase,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class EffectReport:
    """Complete static effect, capability, unit, conflict, and cycle audit report."""

    node_effects: dict[str, NodeEffectSummary]
    global_effects: frozenset[str]
    ledger_writers: dict[str, tuple[str, ...]]
    write_skew_conflicts: tuple[WriteSkewConflict, ...]
    generated_obligations: tuple[dict[str, Any], ...]
    causal_cycles: tuple[tuple[str, ...], ...]
    unit_checks_passed: int
    partition_hints: dict[str, dict[str, Any]] = field(default_factory=dict)
    staleness_map: dict[str, str] = field(default_factory=dict)
    execution_order: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_effects": {k: v.to_dict() for k, v in sorted(self.node_effects.items())},
            "global_effects": sorted(self.global_effects),
            "ledger_writers": {k: list(v) for k, v in sorted(self.ledger_writers.items())},
            "write_skew_conflicts": [c.to_dict() for c in self.write_skew_conflicts],
            "generated_obligations": [dict(o) for o in self.generated_obligations],
            "causal_cycles": [list(c) for c in self.causal_cycles],
            "unit_checks_passed": self.unit_checks_passed,
            "partition_hints": dict(self.partition_hints),
            "staleness_map": dict(self.staleness_map),
            "execution_order": list(self.execution_order),
        }


# ---------------------------------------------------------------------------
# Normalization Helpers (support both dict & list SocietyIR schema variants)
# ---------------------------------------------------------------------------


def _stricter_staleness(a: StalenessClass, b: StalenessClass) -> StalenessClass:
    return a if _STALENESS_ORDER[a] <= _STALENESS_ORDER[b] else b


def _normalize_ledger_kind(raw: Any) -> LedgerKind:
    if isinstance(raw, LedgerKind):
        return raw
    if isinstance(raw, str):
        upper = raw.strip().upper()
        for lk in LedgerKind:
            if lk.value == upper:
                return lk
    return LedgerKind.CONSERVED


def _extract_resources_map(spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    res_map: dict[str, dict[str, Any]] = {}
    raw = spec.get("resources")
    if isinstance(raw, dict):
        for rname, rdef in raw.items():
            if isinstance(rdef, dict):
                res_map[rname] = rdef
    elif isinstance(raw, list):
        for idx, rdef in enumerate(raw):
            if isinstance(rdef, dict):
                rname = str(rdef.get("name") or rdef.get("asset") or f"resource_{idx}")
                res_map[rname] = rdef
    return res_map


def _extract_types_map(spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    tmap: dict[str, dict[str, Any]] = {}
    raw = spec.get("types")
    if isinstance(raw, dict):
        for tname, tdef in raw.items():
            if isinstance(tdef, dict):
                tmap[tname] = tdef
    elif isinstance(raw, list):
        for tdef in raw:
            if isinstance(tdef, dict):
                tname = tdef.get("name") or tdef.get("unit")
                if isinstance(tname, str) and tname:
                    tmap[tname] = tdef
    return tmap


def _extract_institutions_list(spec: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    raw = spec.get("institutions")
    items: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw, dict):
        for iid, idef in raw.items():
            if isinstance(idef, dict):
                items.append((str(iid), idef))
    elif isinstance(raw, list):
        for idx, idef in enumerate(raw):
            if isinstance(idef, dict):
                iid = str(idef.get("institution_id") or idef.get("id") or f"inst_{idx}")
                items.append((iid, idef))
    return items


def _extract_events_list(spec: dict[str, Any]) -> list[tuple[str, dict[str, Any], str]]:
    raw = spec.get("events")
    out: list[tuple[str, dict[str, Any], str]] = []
    if isinstance(raw, list):
        for idx, ev in enumerate(raw):
            if isinstance(ev, dict):
                eid = str(ev.get("event_id") or ev.get("id") or f"event_{idx}")
                out.append((eid, ev, f"$.events[{idx}]"))
    elif isinstance(raw, dict):
        for bucket in ("emit", "sample", "trigger_emit"):
            sub = raw.get(bucket)
            if isinstance(sub, list):
                for idx, ev in enumerate(sub):
                    if isinstance(ev, dict):
                        eid = str(ev.get("event_id") or ev.get("id") or f"{bucket}_{idx}")
                        out.append((eid, ev, f"$.events.{bucket}[{idx}]"))
    return out


def _extract_constraints_list(spec: dict[str, Any]) -> list[tuple[str, dict[str, Any], str]]:
    raw = spec.get("constraints")
    out: list[tuple[str, dict[str, Any], str]] = []
    if isinstance(raw, list):
        for idx, c in enumerate(raw):
            if isinstance(c, dict):
                cid = str(c.get("id") or c.get("rule_id") or f"constraint_{idx}")
                out.append((cid, c, f"$.constraints[{idx}]"))
    elif isinstance(raw, dict):
        for bucket in ("hard", "gates", "soft", "costs", "meta_rules"):
            sub = raw.get(bucket)
            if isinstance(sub, list):
                for idx, c in enumerate(sub):
                    if isinstance(c, dict):
                        cid = str(c.get("id") or c.get("rule_id") or f"{bucket}_{idx}")
                        out.append((cid, c, f"$.constraints.{bucket}[{idx}]"))
    return out


def _extract_observations_list(spec: dict[str, Any]) -> list[tuple[str, dict[str, Any], str]]:
    raw = spec.get("observations")
    out: list[tuple[str, dict[str, Any], str]] = []
    if isinstance(raw, dict):
        for oid, odef in raw.items():
            if isinstance(odef, dict):
                out.append((str(oid), odef, f"$.observations.{oid}"))
    elif isinstance(raw, list):
        for idx, odef in enumerate(raw):
            if isinstance(odef, dict):
                oid = str(odef.get("view_id") or odef.get("role") or f"obs_{idx}")
                out.append((oid, odef, f"$.observations[{idx}]"))
    return out


def _extract_decisions_list(spec: dict[str, Any]) -> list[tuple[str, dict[str, Any], str]]:
    raw = spec.get("decisions")
    out: list[tuple[str, dict[str, Any], str]] = []
    if isinstance(raw, dict):
        for did, ddef in raw.items():
            if isinstance(ddef, dict):
                out.append((str(did), ddef, f"$.decisions.{did}"))
    elif isinstance(raw, list):
        for idx, ddef in enumerate(raw):
            if isinstance(ddef, dict):
                did = str(ddef.get("decision_id") or ddef.get("role") or f"decision_{idx}")
                out.append((did, ddef, f"$.decisions[{idx}]"))
    return out


# ---------------------------------------------------------------------------
# Dimensional Type Environment & SafeExpr Unit Audit
# ---------------------------------------------------------------------------


def _format_unit_tag(
    type_name: str | None,
    unit_symbol: str | None,
    kind: str | None = None,
) -> str | None:
    """Format a canonical unit tag compatible with expr_dsl.check_unit_compatibility."""
    if kind == "bool":
        return "Bool"
    if kind in ("str", "enum"):
        return "Str"
    if kind == "bp" or (unit_symbol and unit_symbol.lower() in ("bp", "basis_points")):
        return "bp"
    if kind in ("ratio", "float"):
        return "scalar"
    if unit_symbol:
        if "[" in unit_symbol and "]" in unit_symbol:
            return unit_symbol
        if "/" in unit_symbol:
            return f"Price[{unit_symbol}]"
        if type_name and type_name.lower() in ("money", "currency", "cash", "cny", "usd"):
            return f"Money[{unit_symbol}]"
        if kind == "fixed":
            return f"Money[{unit_symbol}]"
        if kind in ("count", "int"):
            if unit_symbol.lower() in ("scalar", "dimensionless", "int", "number"):
                return None
            return f"Count[{unit_symbol}]"
        return f"Unit[{unit_symbol}]"
    if type_name:
        if type_name in ("bool", "Bool"):
            return "Bool"
        if type_name in ("str", "Str"):
            return "Str"
        if type_name in ("int", "float", "scalar", "number"):
            return None
        return type_name
    return None


def build_type_environment(spec: dict[str, Any]) -> dict[str, str]:
    """Construct variable -> unit mapping for static dimensional checking."""
    env: dict[str, str] = {"tick": "scalar"}
    types_map = _extract_types_map(spec)
    resources_map = _extract_resources_map(spec)

    # Resolve type_name -> formatted unit tag
    type_to_tag: dict[str, str] = {}
    for tname, tdef in types_map.items():
        tag = _format_unit_tag(tname, tdef.get("unit"), tdef.get("kind"))
        if tag is not None:
            type_to_tag[tname] = tag
            unit_sym = tdef.get("unit")
            if isinstance(unit_sym, str) and unit_sym and unit_sym not in type_to_tag:
                type_to_tag[unit_sym] = tag

    # Resources -> self.<res>, resources.<res>, public.<res>, <res>
    for rname, rdef in resources_map.items():
        asset = rdef.get("asset")
        unit = rdef.get("unit")
        tag: str | None = None
        if isinstance(asset, str) and asset in type_to_tag:
            tag = type_to_tag[asset]
        elif isinstance(unit, str) and unit in type_to_tag:
            tag = type_to_tag[unit]
        else:
            tag = _format_unit_tag(
                asset if isinstance(asset, str) else None,
                unit if isinstance(unit, str) else (asset if isinstance(asset, str) else None),
                "fixed" if _normalize_ledger_kind(rdef.get("kind") or rdef.get("ledger_kind")) == LedgerKind.CONSERVED else "count",
            )
        if tag is not None:
            for prefix in ("", "self.", "agent.", "public.", "resources.", "resource.", "balances."):
                env[f"{prefix}{rname}"] = tag

    # Intents -> intent.<field>
    raw_intents = spec.get("intents")
    intent_entries: list[dict[str, Any]] = []
    if isinstance(raw_intents, dict):
        intent_entries = [v for v in raw_intents.values() if isinstance(v, dict)]
    elif isinstance(raw_intents, list):
        intent_entries = [v for v in raw_intents if isinstance(v, dict)]

    for idef in intent_entries:
        fields = idef.get("fields")
        if isinstance(fields, dict):
            for fname, fspec in fields.items():
                tag = None
                if isinstance(fspec, str):
                    tag = type_to_tag.get(fspec) or _format_unit_tag(fspec, None)
                elif isinstance(fspec, dict):
                    funit = fspec.get("unit")
                    ftype = fspec.get("type")
                    if isinstance(funit, str) and funit in type_to_tag:
                        tag = type_to_tag[funit]
                    elif isinstance(funit, str):
                        tag = _format_unit_tag(ftype, funit, ftype)
                    elif isinstance(ftype, str) and ftype in type_to_tag:
                        tag = type_to_tag[ftype]
                    elif isinstance(ftype, str):
                        tag = _format_unit_tag(None, None, ftype)
                if tag is not None:
                    key = f"intent.{fname}"
                    # Keep first concrete tag if consistent; avoid clobbering on unrelated intents
                    if key not in env:
                        env[key] = tag
                    if fname not in env:
                        env[fname] = tag

    # Identify unique declared *_cent money tag and explicit price tag (if any)
    cent_tags = {
        tag for tag in type_to_tag.values()
        if tag.startswith("Money[") and "cent" in tag.lower()
    }
    unique_cent_tag: str | None = next(iter(cent_tags)) if len(cent_tags) == 1 else None
    price_tag: str | None = env.get("intent.price")
    if price_tag is None:
        for tname, tag in type_to_tag.items():
            if tname.lower().startswith("price"):
                price_tag = tag
                break

    # Public state descriptors with optional unit metadata
    pub = spec.get("public_state")
    if isinstance(pub, dict):
        for pname, pval in pub.items():
            if isinstance(pval, dict) and ("unit" in pval or "type" in pval):
                u = pval.get("unit")
                t = pval.get("type")
                tag = (
                    type_to_tag.get(u)
                    if isinstance(u, str) and u in type_to_tag
                    else _format_unit_tag(t if isinstance(t, str) else None, u if isinstance(u, str) else None, t if isinstance(t, str) else None)
                )
                if tag is not None:
                    env[f"public.{pname}"] = tag
            elif isinstance(pval, bool):
                env[f"public.{pname}"] = "Bool"
            elif isinstance(pval, str):
                env[f"public.{pname}"] = "Str"
            elif isinstance(pval, (int, float)):
                pkey = f"public.{pname}"
                if pkey not in env:
                    if pname.endswith("_bp"):
                        env[pkey] = "bp"
                    elif pname.endswith("_cent") and unique_cent_tag is not None:
                        env[pkey] = unique_cent_tag
                    elif price_tag is not None and (
                        pname in ("ref_price", "last_price", "prev_price", "fundamental_value", "best_bid", "best_ask")
                        or pname.startswith("clearing_price:")
                    ):
                        env[pkey] = price_tag

    # Population capitals / role & strata attrs with unit metadata
    pop = spec.get("population")
    if isinstance(pop, dict):
        caps = pop.get("capitals")
        cap_list: list[tuple[str, dict[str, Any]]] = []
        if isinstance(caps, dict):
            cap_list = [(k, v) for k, v in caps.items() if isinstance(v, dict)]
        elif isinstance(caps, list):
            cap_list = [
                (str(v.get("name", "")), v) for v in caps if isinstance(v, dict) and v.get("name")
            ]
        for cname, cdef in cap_list:
            u = cdef.get("unit")
            if isinstance(u, str) and u:
                tag = type_to_tag.get(u) or _format_unit_tag(None, u)
                if tag is not None:
                    env[f"self.{cname}"] = tag
                    env[f"agent.{cname}"] = tag

        # Bind declared numeric attributes on population strata / cohorts / agents
        def _bind_attr_map(amap: Any) -> None:
            if not isinstance(amap, dict):
                return
            for aname, aval in amap.items():
                if not isinstance(aname, str):
                    continue
                if isinstance(aval, bool):
                    env.setdefault(f"self.{aname}", "Bool")
                    env.setdefault(f"agent.{aname}", "Bool")
                elif isinstance(aval, (int, float)):
                    if aname.endswith("_bp"):
                        env.setdefault(f"self.{aname}", "bp")
                        env.setdefault(f"agent.{aname}", "bp")
                    elif aname.endswith("_cent") and unique_cent_tag is not None:
                        env.setdefault(f"self.{aname}", unique_cent_tag)
                        env.setdefault(f"agent.{aname}", unique_cent_tag)

        for stratum in pop.get("strata", []) if isinstance(pop.get("strata"), list) else []:
            if isinstance(stratum, dict):
                _bind_attr_map(stratum.get("attributes"))
        for cohort in pop.get("cohorts", []) if isinstance(pop.get("cohorts"), list) else []:
            if isinstance(cohort, dict):
                for stratum in cohort.get("strata", []) if isinstance(cohort.get("strata"), list) else []:
                    if isinstance(stratum, dict):
                        _bind_attr_map(stratum.get("attributes"))
                for ent in cohort.get("entities", []) if isinstance(cohort.get("entities"), list) else []:
                    if isinstance(ent, dict):
                        _bind_attr_map(ent.get("attrs"))
        for agent in pop.get("agents", []) if isinstance(pop.get("agents"), list) else []:
            if isinstance(agent, dict):
                _bind_attr_map(agent.get("attrs"))
        for dag_node in pop.get("attribute_dag", []) if isinstance(pop.get("attribute_dag"), list) else []:
            if isinstance(dag_node, dict) and isinstance(dag_node.get("name"), str):
                aname = dag_node["name"]
                if dag_node.get("kind") == "fixed_bp" or aname.endswith("_bp"):
                    env.setdefault(f"self.{aname}", "bp")
                    env.setdefault(f"agent.{aname}", "bp")
                elif aname.endswith("_cent") and unique_cent_tag is not None:
                    env.setdefault(f"self.{aname}", unique_cent_tag)
                    env.setdefault(f"agent.{aname}", unique_cent_tag)

    return env


def _collect_all_expressions(spec: dict[str, Any]) -> list[tuple[str, str]]:
    """Collect every (json_path, expr_string) across the spec for AST + unit checks."""
    found: list[tuple[str, str]] = []

    def _scan_dict(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                sub_path = f"{path}.{k}"
                if k in _EXPR_LIST_KEYS or (
                    k in ("hard", "soft") and path.endswith(".constraints")
                ):
                    if isinstance(v, str):
                        found.append((sub_path, v))
                    elif isinstance(v, list):
                        for idx, item in enumerate(v):
                            if isinstance(item, str):
                                found.append((f"{sub_path}[{idx}]", item))
                            elif isinstance(item, (dict, list)):
                                _scan_dict(item, f"{sub_path}[{idx}]")
                    elif isinstance(v, dict):
                        _scan_dict(v, sub_path)
                elif isinstance(v, str) and (
                    k in _EXPR_EXACT_KEYS or any(k.endswith(s) for s in _EXPR_KEY_SUFFIXES)
                ):
                    found.append((sub_path, v))
                elif k == "bound" and isinstance(v, str):
                    found.append((sub_path, v))
                elif k == "capacity" and isinstance(v, str):
                    found.append((sub_path, v))
                elif isinstance(v, (dict, list)):
                    _scan_dict(v, sub_path)
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                if isinstance(item, (dict, list)):
                    _scan_dict(item, f"{path}[{idx}]")

    for section in (
        "resources",
        "intents",
        "decisions",
        "constraints",
        "institutions",
        "events",
        "invariants",
        "evaluation",
    ):
        if section in spec:
            _scan_dict(spec[section], f"$.{section}")

    return found


def _audit_expressions_and_units(
    spec: dict[str, Any],
    type_env: dict[str, str],
) -> int:
    """Validate all SafeExpr ASTs and static dimensional compatibility."""
    evaluator = SafeExprEvaluator()
    exprs = _collect_all_expressions(spec)
    checked = 0
    for path, expr in exprs:
        try:
            evaluator.parse(expr)
        except SafeExprError as exc:
            raise CompileError(
                "UNSAFE_EXPRESSION",
                path,
                f"Unsafe or invalid SafeExpr '{expr}': {exc}",
            ) from exc
        try:
            check_unit_compatibility(expr, type_env, evaluator=evaluator)
        except SafeExprError as exc:
            msg = str(exc)
            code = "UNIT_MISMATCH" if (
                "unit" in msg.lower()
                or "incompatible" in msg.lower()
                or "basis points" in msg.lower()
            ) else "UNSAFE_EXPRESSION"
            raise CompileError(
                code,
                path,
                f"Static expression/unit error in '{expr}': {msg}",
            ) from exc
        checked += 1
    return checked


# ---------------------------------------------------------------------------
# Institution Effect Inference & Write-Skew Analysis (Bug 4)
# ---------------------------------------------------------------------------


def _extract_reads_from_expr(expr: str) -> set[str]:
    return set(_FIELD_REF_RE.findall(expr))


def _analyze_institution_subtree(
    inst_id: str,
    node: dict[str, Any],
    resources_map: dict[str, dict[str, Any]],
    path: str,
) -> dict[str, Any]:
    """Recursively infer effects, resource writes, staleness, and combinator conflicts."""
    reads: set[str] = set()
    writes: set[str] = set()
    ledger_reads: set[str] = set()
    ledger_writes: set[str] = set()
    rule_changes: set[str] = set()
    schedules: set[str] = set()
    effects: set[str] = set()
    capabilities: set[str] = set()
    obligations: list[str] = []
    partition_keys: list[str] = []
    staleness = StalenessClass.BOUNDED_STALENESS_OK
    has_kernel = False
    parallel_conflicts: list[WriteSkewConflict] = []

    # Reject unnormalized kernel-selector alias 'combinator_spec' (P0-03)
    if "combinator_spec" in node and node["combinator_spec"] is not None:
        raise CompileError(
            "UNNORMALIZED_COMBINATOR_SPEC",
            f"{path}.combinator_spec",
            f"Institution '{inst_id}' uses non-canonical 'combinator_spec'; "
            f"normalize into canonical 'combinator' before effect analysis.",
        )

    # Direct kernel
    raw_kernel = node.get("kernel") or node.get("kernel_id")
    norm_k: str | None = None
    kparams = node.get("params") if isinstance(node.get("params"), dict) else {}
    if isinstance(raw_kernel, str):
        norm_k = normalize_kernel_id(raw_kernel)
        if norm_k not in CANONICAL_KERNEL_IDS:
            raise CompileError(
                "UNKNOWN_KERNEL",
                path,
                f"Institution '{inst_id}' references unregistered kernel '{raw_kernel}'.",
            )
        has_kernel = True
        effects.update(infer_kernel_effects(norm_k, kparams))
        staleness = _stricter_staleness(staleness, KERNEL_DEFAULT_STALENESS[norm_k])
        for pk in KERNEL_DEFAULT_PARTITION_KEYS.get(norm_k, ()):
            if pk not in partition_keys:
                partition_keys.append(pk)

    # Explicit partitionable_by override
    explicit_pk = node.get("partitionable_by")
    if isinstance(explicit_pk, list):
        for pk in explicit_pk:
            if isinstance(pk, str) and pk not in partition_keys:
                partition_keys.append(pk)

    # Resource scope inference
    rscope = node.get("resource_scope")
    if isinstance(rscope, list):
        for rname in rscope:
            if not isinstance(rname, str):
                continue
            rdef = resources_map.get(rname, {})
            lkind = _normalize_ledger_kind(rdef.get("kind") or rdef.get("ledger_kind"))
            asset = str(rdef.get("asset") or rdef.get("unit") or rname)
            ledger_reads.add(rname)
            # Kernels touching conserved/capacitated resources write/debit them
            if lkind in (LedgerKind.CONSERVED, LedgerKind.CAPACITATED):
                ledger_writes.add(rname)
                effects.add(EffectKind.LEDGER.value)
                capabilities.add(f"DebitCapability<{rname}, {asset}>")
                if lkind == LedgerKind.CONSERVED:
                    obligations.append(f"Balanced<{asset}>")
                    if not rdef.get("allow_negative", False):
                        obligations.append(f"NonNegative<{rname}>")
                else:
                    obligations.append(f"CapacityBound<{rname}>")
                staleness = _stricter_staleness(
                    staleness, StalenessClass.STRICT_CONSISTENT_OR_QUOTA
                )
            else:
                writes.add(f"resource.{rname}")

    # Explicit settlement_legs & ops
    for leg in node.get("settlement_legs", []):
        if isinstance(leg, dict):
            rname = leg.get("resource") or leg.get("account")
            asset = str(leg.get("asset") or rname or "Unit")
            if isinstance(rname, str) and not rname.startswith("$"):
                ledger_writes.add(rname)
                effects.add(EffectKind.LEDGER.value)
                capabilities.add(f"DebitCapability<{rname}, {asset}>")
                obligations.append(f"Balanced<{asset}>")

    # Mode-dependent kernel ledger writes even when resource_scope is omitted (P0-03; v1.3 zero-asset safe)
    if norm_k == "std.match.bilateral@1":
        # Runtime default in BilateralMatchingKernel is settle_contracts=False;
        # only infer a ledger write when contract settlement is explicitly enabled.
        settle_k5 = bool(kparams.get("settle_contracts", False))
        if settle_k5 and not ledger_writes:
            asset_k5 = str(kparams.get("cash_asset") or kparams.get("asset") or "cash")
            ledger_writes.add(asset_k5)
            capabilities.add(f"DebitCapability<{asset_k5}, {asset_k5}>")
            obligations.append(f"Balanced<{asset_k5}>")
    elif norm_k == "std.flow.contagion@1":
        k8_mode = str(kparams.get("mode", "complex_contagion")).strip().lower()
        if k8_mode in ("cpr_harvest_sanction", "cpr") and not ledger_writes:
            asset_k8 = str(kparams.get("cash_asset") or kparams.get("asset") or "cash")
            ledger_writes.add(asset_k8)
            capabilities.add(f"DebitCapability<{asset_k8}, {asset_k8}>")
            obligations.append(f"Balanced<{asset_k8}>")
            staleness = _stricter_staleness(staleness, StalenessClass.STRICT_CONSISTENT_OR_QUOTA)
        elif k8_mode in ("capacitated_flow", "flow") and kparams.get("emit_ledger", False) and not ledger_writes:
            asset_k8 = str(kparams.get("flow_asset") or "flow_unit")
            ledger_writes.add(asset_k8)
            capabilities.add(f"DebitCapability<{asset_k8}, {asset_k8}>")
            obligations.append(f"Balanced<{asset_k8}>")
            staleness = _stricter_staleness(staleness, StalenessClass.STRICT_CONSISTENT_OR_QUOTA)
    elif norm_k in ("std.auction.sealed_bid@1", "std.protocol.bargain@1"):
        if not ledger_writes:
            asset_k910 = str(kparams.get("cash_asset") or kparams.get("asset") or "cash")
            ledger_writes.add(asset_k910)
            capabilities.add(f"DebitCapability<{asset_k910}, {asset_k910}>")
            obligations.append(f"Balanced<{asset_k910}>")
        if norm_k == "std.auction.sealed_bid@1" and kparams.get("item_asset"):
            item_asset_k9 = str(kparams["item_asset"])
            ledger_writes.add(item_asset_k9)
            capabilities.add(f"DebitCapability<{item_asset_k9}, {item_asset_k9}>")
            obligations.append(f"Balanced<{item_asset_k9}>")
    elif norm_k in ("std.match.posted_offer@1", "std.finance.balance_sheet@1"):
        if not ledger_writes:
            cash_asset_k12 = str(kparams.get("cash_asset") or kparams.get("asset") or "cash")
            ledger_writes.add(cash_asset_k12)
            capabilities.add(f"DebitCapability<{cash_asset_k12}, {cash_asset_k12}>")
            obligations.append(f"Balanced<{cash_asset_k12}>")
        if kparams.get("goods_asset"):
            ga = str(kparams["goods_asset"])
            if ga not in ledger_writes:
                ledger_writes.add(ga)
                capabilities.add(f"DebitCapability<{ga}, {ga}>")
                obligations.append(f"Balanced<{ga}>")

    for op in node.get("ops", []):
        if not isinstance(op, dict):
            continue
        op_name = op.get("op")
        if isinstance(op_name, str) and op_name in OP_TO_EFFECT:
            effects.add(OP_TO_EFFECT[op_name])
        if op_name == "Post":
            rname = op.get("resource") or op.get("account") or op.get("target")
            asset = str(op.get("asset") or rname or "Unit")
            if isinstance(rname, str) and not rname.startswith("$"):
                ledger_writes.add(rname)
                capabilities.add(f"DebitCapability<{rname}, {asset}>")
                obligations.append(f"Balanced<{asset}>")
            for entry in op.get("entries", []):
                if isinstance(entry, dict):
                    acct = entry.get("account")
                    if isinstance(acct, str) and not acct.startswith("$"):
                        ledger_writes.add(acct)
                        amt = entry.get("amount")
                        if isinstance(amt, (int, float)) and amt < 0:
                            capabilities.add(f"DebitCapability<{acct}, {asset}>")
                            obligations.append(f"NonNegative<{acct}>")
        elif op_name == "Enact":
            target = str(op.get("target", "rule"))
            rule_changes.add(target)
            capabilities.add(f"EnactCapability<{target}>")
            staleness = _stricter_staleness(staleness, StalenessClass.STRICT_LOGICAL_BATCH)
        elif op_name == "Patch":
            target = str(op.get("target", "state"))
            writes.add(target)
        elif op_name == "Schedule":
            topic = str(op.get("topic") or op.get("target") or "event")
            schedules.add(topic)
        elif op_name == "Read":
            target = op.get("target")
            if isinstance(target, str):
                reads.add(target)

    # Enact hook / relation updates / attr patches / expressions
    enact_hook = node.get("enact_hook")
    if isinstance(enact_hook, dict):
        target = str(enact_hook.get("target_rule", "policy"))
        effects.add(EffectKind.RULE_CHANGE.value)
        rule_changes.add(target)
        capabilities.add(f"EnactCapability<{target}>")
        staleness = _stricter_staleness(staleness, StalenessClass.STRICT_LOGICAL_BATCH)

    for rel in node.get("relation_updates", []):
        if isinstance(rel, str):
            effects.add(EffectKind.CREATE.value)
            writes.add(f"relation:{rel}")

    for attr in node.get("attr_patches", []):
        if isinstance(attr, str):
            effects.add(EffectKind.WRITE.value)
            writes.add(attr)

    for expr_key in ("gate_expr", "admit_expr", "formula_expr", "score_expr", "converged_expr"):
        val = node.get(expr_key)
        if isinstance(val, str):
            effects.add(EffectKind.READ.value)
            reads.update(_extract_reads_from_expr(val))
            if expr_key in ("gate_expr", "admit_expr"):
                effects.add(EffectKind.VERIFY.value)

    # Combinators: sequential / parallel / groupby / fixpoint
    comb = node.get("combinator")
    comb_op: str | None = None
    comb_obj: dict[str, Any] | None = None
    if isinstance(comb, dict):
        comb_op = str(comb.get("op", "")).lower()
        comb_obj = comb
    elif isinstance(comb, str):
        comb_op = comb.lower()
        comb_obj = node

    if comb_op and comb_obj is not None:
        if comb_op == "sequential":
            steps = comb_obj.get("steps") or comb_obj.get("stages") or []
            for idx, step in enumerate(steps):
                step_node = {"kernel": step} if isinstance(step, str) else step
                if isinstance(step_node, dict):
                    sub = _analyze_institution_subtree(
                        f"{inst_id}.step_{idx}",
                        step_node,
                        resources_map,
                        f"{path}.combinator.steps[{idx}]",
                    )
                    reads.update(sub["reads"])
                    writes.update(sub["writes"])
                    ledger_reads.update(sub["ledger_reads"])
                    ledger_writes.update(sub["ledger_writes"])
                    rule_changes.update(sub["rule_changes"])
                    schedules.update(sub["schedules"])
                    effects.update(sub["effects"])
                    capabilities.update(sub["capabilities"])
                    obligations.extend(sub["obligations"])
                    parallel_conflicts.extend(sub["parallel_conflicts"])
                    staleness = _stricter_staleness(staleness, sub["staleness"])
                    has_kernel = True

        elif comb_op == "parallel":
            branches = comb_obj.get("branches") or []
            if not branches and "left" in comb_obj and "right" in comb_obj:
                branches = [comb_obj["left"], comb_obj["right"]]
            branch_summaries: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
            for idx, br in enumerate(branches):
                br_node = {"kernel": br} if isinstance(br, str) else br
                if isinstance(br_node, dict):
                    br_id = str(br_node.get("id") or br_node.get("institution_id") or f"{inst_id}.branch_{idx}")
                    sub = _analyze_institution_subtree(
                        br_id,
                        br_node,
                        resources_map,
                        f"{path}.combinator.branches[{idx}]",
                    )
                    branch_summaries.append((br_id, br_node, sub))
                    reads.update(sub["reads"])
                    writes.update(sub["writes"])
                    ledger_reads.update(sub["ledger_reads"])
                    ledger_writes.update(sub["ledger_writes"])
                    rule_changes.update(sub["rule_changes"])
                    schedules.update(sub["schedules"])
                    effects.update(sub["effects"])
                    capabilities.update(sub["capabilities"])
                    obligations.extend(sub["obligations"])
                    parallel_conflicts.extend(sub["parallel_conflicts"])
                    staleness = _stricter_staleness(staleness, sub["staleness"])
                    has_kernel = True

            # Pairwise write-skew check across parallel branches!
            phase_str = str(node.get("phase", "resolve"))
            for i in range(len(branch_summaries)):
                id_a, node_a, sub_a = branch_summaries[i]
                for j in range(i + 1, len(branch_summaries)):
                    id_b, node_b, sub_b = branch_summaries[j]
                    shared_res = sorted(
                        r
                        for r in (sub_a["ledger_writes"] & sub_b["ledger_writes"])
                        if _is_contested_resource(r, resources_map)
                    )
                    for r in shared_res:
                        if not _has_disjoint_partition_ownership(
                            node_a,
                            node_b,
                            partition_keys_a=sub_a["partition_keys"],
                            partition_keys_b=sub_b["partition_keys"],
                            resource_def=resources_map.get(r),
                        ):
                            parallel_conflicts.append(
                                WriteSkewConflict(
                                    institution_a=id_a,
                                    institution_b=id_b,
                                    resource=r,
                                    phase=phase_str,
                                    reason=(
                                        f"Parallel branches '{id_a}' and '{id_b}' both write/debit "
                                        f"contested resource '{r}' without sequential ordering or "
                                        f"disjoint partition ownership."
                                    ),
                                )
                            )

        elif comb_op in ("groupby", "group_by"):
            key = comb_obj.get("key")
            if isinstance(key, str) and key not in partition_keys:
                partition_keys.append(key)
            inner = comb_obj.get("inner") or comb_obj.get("body")
            inner_node = {"kernel": inner} if isinstance(inner, str) else inner
            if isinstance(inner_node, dict):
                sub = _analyze_institution_subtree(
                    f"{inst_id}.inner",
                    inner_node,
                    resources_map,
                    f"{path}.combinator.inner",
                )
                reads.update(sub["reads"])
                writes.update(sub["writes"])
                ledger_reads.update(sub["ledger_reads"])
                ledger_writes.update(sub["ledger_writes"])
                rule_changes.update(sub["rule_changes"])
                schedules.update(sub["schedules"])
                effects.update(sub["effects"])
                capabilities.update(sub["capabilities"])
                obligations.extend(sub["obligations"])
                parallel_conflicts.extend(sub["parallel_conflicts"])
                staleness = _stricter_staleness(staleness, sub["staleness"])
                has_kernel = True

        elif comb_op in ("fixpoint", "bounded_fixpoint"):
            max_ms = comb_obj.get("max_microsteps")
            overflow = comb_obj.get("overflow")
            if not isinstance(max_ms, int) or isinstance(max_ms, bool) or max_ms < 1 or max_ms > MAX_MICROSTEPS_UPPER_BOUND:
                raise CompileError(
                    "UNBOUNDED_CAUSAL_CYCLE",
                    f"{path}.combinator",
                    f"Fixpoint combinator in '{inst_id}' requires integer max_microsteps in [1, {MAX_MICROSTEPS_UPPER_BOUND}].",
                )
            if overflow is not None and overflow not in VALID_OVERFLOW_POLICIES:
                raise CompileError(
                    "UNBOUNDED_CAUSAL_CYCLE",
                    f"{path}.combinator.overflow",
                    f"Invalid fixpoint overflow policy '{overflow}'.",
                )
            inner = comb_obj.get("inner") or comb_obj.get("body")
            inner_node = {"kernel": inner} if isinstance(inner, str) else inner
            if isinstance(inner_node, dict):
                sub = _analyze_institution_subtree(
                    f"{inst_id}.fixpoint",
                    inner_node,
                    resources_map,
                    f"{path}.combinator.inner",
                )
                reads.update(sub["reads"])
                writes.update(sub["writes"])
                ledger_reads.update(sub["ledger_reads"])
                ledger_writes.update(sub["ledger_writes"])
                rule_changes.update(sub["rule_changes"])
                schedules.update(sub["schedules"])
                effects.update(sub["effects"])
                capabilities.update(sub["capabilities"])
                obligations.extend(sub["obligations"])
                parallel_conflicts.extend(sub["parallel_conflicts"])
                staleness = _stricter_staleness(
                    staleness,
                    _stricter_staleness(StalenessClass.STRICT_LOGICAL_BATCH, sub["staleness"]),
                )
                has_kernel = True

    if not has_kernel and not effects:
        effects.add(EffectKind.READ.value)
        staleness = StalenessClass.STRICT_LOGICAL_BATCH

    # Explicit staleness_class override (only allow tightening, never silent relaxation!)
    explicit_stale = node.get("staleness_class")
    if isinstance(explicit_stale, str):
        try:
            req_cls = StalenessClass(explicit_stale)
            staleness = _stricter_staleness(staleness, req_cls)
        except ValueError:
            pass

    if node.get("input_semantics") == "ordered_stream":
        staleness = _stricter_staleness(staleness, StalenessClass.EXPLICIT_ORDER)

    return {
        "reads": reads,
        "writes": writes,
        "ledger_reads": ledger_reads,
        "ledger_writes": ledger_writes,
        "rule_changes": rule_changes,
        "schedules": schedules,
        "effects": effects,
        "capabilities": capabilities,
        "obligations": list(dict.fromkeys(obligations)),
        "partition_keys": partition_keys,
        "staleness": staleness,
        "parallel_conflicts": parallel_conflicts,
    }


def _is_contested_resource(
    resource_name: str,
    resources_map: dict[str, dict[str, Any]],
    system_accounts: frozenset[str] = SYSTEM_ACCOUNTS,
) -> bool:
    if resource_name in system_accounts:
        return True
    rdef = resources_map.get(resource_name)
    if rdef is None:
        return True  # Conservative: unknown resource treated as contested
    lkind = _normalize_ledger_kind(rdef.get("kind") or rdef.get("ledger_kind"))
    return lkind in (LedgerKind.CONSERVED, LedgerKind.CAPACITATED)


def _resolve_concrete_pool_account(
    inst: dict[str, Any],
    resource_def: dict[str, Any] | None = None,
) -> str | None:
    """Resolve the concrete ledger pool/fund account debited by an institution, if any."""
    params = inst.get("params") if isinstance(inst.get("params"), dict) else {}
    for key in (
        "fund_account",
        "pool_account",
        "account",
        "treasury_account",
        "commons_pool_account",
    ):
        val = params.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()

    if isinstance(resource_def, dict):
        res_acct = resource_def.get("account")
        if isinstance(res_acct, str) and res_acct.strip():
            return res_acct.strip()

    raw_k = inst.get("kernel") or inst.get("kernel_id")
    if isinstance(raw_k, str) and normalize_kernel_id(raw_k) == "std.formula_budgeted@1":
        mode = str(params.get("mode", "medical_reimbursement")).strip().lower()
        if mode in ("progressive_tax_subsidy", "tax_subsidy"):
            return "@treasury"
        return "@medicare_fund"

    return None


def _has_disjoint_partition_ownership(
    inst_a: dict[str, Any],
    inst_b: dict[str, Any],
    *,
    partition_keys_a: tuple[str, ...] | list[str] | set[str] | None = None,
    partition_keys_b: tuple[str, ...] | list[str] | set[str] | None = None,
    resource_def: dict[str, Any] | None = None,
) -> bool:
    """Return True iff two institutions own disjoint slices on a valid declared partition key.

    Strictly rejects:
    - Arbitrary dummy labels (e.g., ``{"label": ["A"]}`` vs ``{"label": ["B"]}``)
      that do not match an actual declared ``partitionable_by`` key of the kernel/resource.
    - Forged disjoint ``pool_id`` / partition proofs when both institutions debit the
      exact same concrete account (explicit ``fund_account`` / ``pool_account`` /
      ``account`` or shared default ``"insurance_pool"`` / ``"@treasury"``).
    """
    acct_a = _resolve_concrete_pool_account(inst_a, resource_def)
    acct_b = _resolve_concrete_pool_account(inst_b, resource_def)
    if acct_a is not None and acct_b is not None and acct_a == acct_b:
        return False

    own_a = inst_a.get("partition_ownership") or inst_a.get("partition_slice")
    own_b = inst_b.get("partition_ownership") or inst_b.get("partition_slice")
    if not isinstance(own_a, dict) or not isinstance(own_b, dict):
        return False

    decl_a: set[str] = set(partition_keys_a or ())
    if isinstance(inst_a.get("partitionable_by"), list):
        decl_a.update(str(k) for k in inst_a["partitionable_by"] if isinstance(k, str))
    decl_b: set[str] = set(partition_keys_b or ())
    if isinstance(inst_b.get("partitionable_by"), list):
        decl_b.update(str(k) for k in inst_b["partitionable_by"] if isinstance(k, str))

    res_pkeys: set[str] = set()
    if isinstance(resource_def, dict):
        rpb = resource_def.get("partitionable_by")
        if isinstance(rpb, list):
            res_pkeys.update(str(k) for k in rpb if isinstance(k, str))
        elif isinstance(rpb, str):
            res_pkeys.add(rpb)

    admissible_keys = ((decl_a & decl_b) | res_pkeys) & VALID_PARTITION_KEYS
    shared_keys = set(own_a.keys()) & set(own_b.keys()) & admissible_keys
    if not shared_keys:
        return False
    for key in sorted(shared_keys):
        va = own_a[key]
        vb = own_b[key]
        set_a = set(va) if isinstance(va, (list, set, tuple)) else {va}
        set_b = set(vb) if isinstance(vb, (list, set, tuple)) else {vb}
        if set_a and set_b and set_a.isdisjoint(set_b):
            return True
    return False


def _tarjan_find_cycles(nodes: list[str], adj: dict[str, set[str]]) -> list[tuple[str, ...]]:
    """Run Tarjan's SCC algorithm and return all non-trivial cycles (including self-loops)."""
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[tuple[str, ...]] = []

    def _strongconnect(v: str) -> None:
        nonlocal index_counter
        indices[v] = index_counter
        lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack.add(v)

        for w in sorted(adj.get(v, ())):
            if w not in indices:
                _strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])

        if lowlink[v] == indices[v]:
            scc: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                scc.append(w)
                if w == v:
                    break
            scc_sorted = tuple(sorted(scc))
            if len(scc_sorted) > 1 or (
                len(scc_sorted) == 1 and scc_sorted[0] in adj.get(scc_sorted[0], ())
            ):
                cycles.append(scc_sorted)

    for node in sorted(nodes):
        if node not in indices:
            _strongconnect(node)
    return cycles


def _extract_inst_stage_rank(spec: dict[str, Any]) -> dict[str, int]:
    """Map institution_id -> sequential stage index when clock.stages is declared."""
    stage_map: dict[str, int] = {}
    clock = spec.get("clock")
    if not isinstance(clock, dict):
        return stage_map
    stages = clock.get("stages")
    if not isinstance(stages, list):
        return stage_map
    for s_idx, stage in enumerate(stages):
        if not isinstance(stage, dict):
            continue
        insts = stage.get("institutions")
        if isinstance(insts, list):
            for iid in insts:
                if isinstance(iid, str) and iid not in stage_map:
                    stage_map[iid] = s_idx
    return stage_map


def _compute_institution_execution_order(
    inst_list: list[tuple[str, dict[str, Any]]],
    explicit_order_list: list[str] | None,
    stage_rank_map: dict[str, int] | None = None,
) -> tuple[tuple[str, ...], dict[str, set[str]]]:
    """Build deterministic topological execution_order across top-level institutions (P1-02).

    Respects:
    - Hard DAG edges from ``depends_on`` / ``after`` and ``settlement.clearing_order``.
    - Tarjan SCC cycle detection raising ``CompileError('INSTITUTION_CYCLE', ...)``.
    - Priority-heap tie-breaking by ``(phase, stage, order, priority, clearing_order, institution_id)``.

    Returns ``(execution_order, transitive_ancestors)`` where ``u in transitive_ancestors[v]``
    iff ``u`` must strictly precede ``v`` in the dependency DAG.
    """
    if not inst_list:
        return (), {}

    inst_by_id: dict[str, dict[str, Any]] = {iid: idef for iid, idef in inst_list}
    inst_ids = list(inst_by_id.keys())

    # 1. Explicit depends_on / after edges (dep -> iid means dep runs before iid)
    dep_adj: dict[str, set[str]] = {iid: set() for iid in inst_ids}
    for iid, idef in inst_list:
        for dkey in ("depends_on", "after"):
            raw_deps = idef.get(dkey)
            if isinstance(raw_deps, list):
                for dep in raw_deps:
                    if isinstance(dep, str) and dep in inst_by_id:
                        dep_adj[dep].add(iid)

    dep_cycles = _tarjan_find_cycles(inst_ids, dep_adj)
    if dep_cycles:
        first_cycle = list(dep_cycles[0])
        raise CompileError(
            "INSTITUTION_CYCLE",
            "$.institutions",
            f"Circular institution dependency cycle detected in depends_on/after: {first_cycle}.",
            details={"cycles": [list(c) for c in dep_cycles]},
        )

    # 2. Combine with settlement.clearing_order edges
    order_adj: dict[str, set[str]] = {iid: set(dep_adj[iid]) for iid in inst_ids}
    co_rank: dict[str, int] = {}
    if explicit_order_list:
        co_known = [x for x in dict.fromkeys(explicit_order_list) if x in inst_by_id]
        for idx, iid in enumerate(co_known):
            co_rank[iid] = idx
        for idx in range(len(co_known) - 1):
            order_adj[co_known[idx]].add(co_known[idx + 1])

    combined_cycles = _tarjan_find_cycles(inst_ids, order_adj)
    if combined_cycles:
        first_cycle = list(combined_cycles[0])
        raise CompileError(
            "INSTITUTION_CYCLE",
            "$.settlement.clearing_order",
            f"Circular institution ordering cycle between depends_on/after and clearing_order: {first_cycle}.",
            details={"cycles": [list(c) for c in combined_cycles]},
        )

    # 3. Deterministic Kahn topological sort with canonical priority-keyed min-heap
    indegree: dict[str, int] = {iid: 0 for iid in inst_ids}
    for u, nbrs in order_adj.items():
        for v in nbrs:
            indegree[v] += 1

    default_co = len(co_rank)

    def _sort_key(iid: str) -> tuple[Any, ...]:
        idef = inst_by_id[iid]
        phase_str = str(idef.get("phase", "resolve"))
        p_rank = (_PHASE_RANK[phase_str], "") if phase_str in _PHASE_RANK else (len(_PHASE_RANK), phase_str)
        stage_raw = idef.get("stage")
        if isinstance(stage_raw, int) and not isinstance(stage_raw, bool):
            stage_k = (0, stage_raw)
        elif stage_rank_map and iid in stage_rank_map:
            stage_k = (0, stage_rank_map[iid])
        else:
            stage_k = (1, 0)
        order_raw = idef.get("order")
        order_k = (0, order_raw) if isinstance(order_raw, int) and not isinstance(order_raw, bool) else (1, 0)
        prio_raw = idef.get("priority")
        prio_k = prio_raw if isinstance(prio_raw, int) and not isinstance(prio_raw, bool) else 100
        return (p_rank, stage_k, order_k, prio_k, co_rank.get(iid, default_co), iid)

    heap: list[tuple[tuple[Any, ...], str]] = []
    for iid in inst_ids:
        if indegree[iid] == 0:
            heapq.heappush(heap, (_sort_key(iid), iid))

    topo_order: list[str] = []
    while heap:
        _, u = heapq.heappop(heap)
        topo_order.append(u)
        for v in sorted(order_adj[u]):
            indegree[v] -= 1
            if indegree[v] == 0:
                heapq.heappush(heap, (_sort_key(v), v))

    # Compute transitive ancestors for sound write-skew ordering checks
    ancestors: dict[str, set[str]] = {iid: set() for iid in inst_ids}
    for u in topo_order:
        for v in order_adj[u]:
            ancestors[v].add(u)
            ancestors[v].update(ancestors[u])

    return tuple(topo_order), ancestors


def _are_explicitly_ordered(
    id_a: str,
    inst_a: dict[str, Any],
    id_b: str,
    inst_b: dict[str, Any],
    explicit_order_list: list[str] | None,
    ancestors: dict[str, set[str]] | None = None,
    stage_rank_map: dict[str, int] | None = None,
) -> bool:
    """Return True iff top-level institutions A and B have explicit execution ordering."""
    # 0. Distinct intra-tick clock.stages assignment
    if stage_rank_map and id_a in stage_rank_map and id_b in stage_rank_map:
        if stage_rank_map[id_a] != stage_rank_map[id_b]:
            return True

    # 1. Explicit phase separation
    phase_a = str(inst_a.get("phase", "resolve"))
    phase_b = str(inst_b.get("phase", "resolve"))
    if phase_a != phase_b:
        return True

    # 2. Distinct explicit order / priority / stage numbers
    for key in ("order", "priority", "stage"):
        va = inst_a.get(key)
        vb = inst_b.get(key)
        if (
            isinstance(va, int)
            and not isinstance(va, bool)
            and isinstance(vb, int)
            and not isinstance(vb, bool)
            and va != vb
        ):
            return True

    # 3. Direct or transitive depends_on / after reference
    if ancestors is not None:
        if id_b in ancestors.get(id_a, ()) or id_a in ancestors.get(id_b, ()):
            return True
    else:
        deps_a = set(inst_a.get("depends_on", [])) | set(inst_a.get("after", []))
        deps_b = set(inst_b.get("depends_on", [])) | set(inst_b.get("after", []))
        if id_b in deps_a or id_a in deps_b:
            return True

    # 4. Explicit clearing_order list in settlement section covering both institutions
    if explicit_order_list is not None and id_a in explicit_order_list and id_b in explicit_order_list:
        return True

    return False


# ---------------------------------------------------------------------------
# Causal Trigger Cycle Detection (Tarjan SCC, Bug 3)
# ---------------------------------------------------------------------------


def _audit_causal_trigger_cycles(spec: dict[str, Any]) -> tuple[tuple[str, ...], ...]:
    """Detect all endogenous trigger cycles and verify bounded microsteps + overflow."""
    events = _extract_events_list(spec)
    if not events:
        return ()

    # Build topic publishers, topic subscribers, field writers, field readers
    event_map: dict[str, tuple[dict[str, Any], str]] = {
        eid: (ev, path) for eid, ev, path in events
    }
    topic_listeners: dict[str, list[str]] = {}
    field_readers: dict[str, list[str]] = {}

    for eid, ev, _ in events:
        # Listen topics
        for listen_key in ("on_topic", "on_event", "trigger_on", "listens_to"):
            val = ev.get(listen_key)
            if isinstance(val, str):
                topic_listeners.setdefault(val, []).append(eid)
            elif isinstance(val, list):
                for t in val:
                    if isinstance(t, str):
                        topic_listeners.setdefault(t, []).append(eid)
        # Condition field reads
        cond = ev.get("condition")
        if isinstance(cond, str):
            for fref in _extract_reads_from_expr(cond):
                field_readers.setdefault(fref, []).append(eid)

    # Build directed adjacency list (sorted for deterministic traversal)
    adj: dict[str, set[str]] = {eid: set() for eid in event_map}
    for eid, ev, _ in events:
        emitted_topics: list[str] = []
        topic = ev.get("topic")
        if isinstance(topic, str) and ev.get("kind") == "trigger_emit":
            emitted_topics.append(topic)
        for emit_key in ("emits", "emits_topics", "triggers"):
            val = ev.get(emit_key)
            if isinstance(val, str):
                emitted_topics.append(val)
            elif isinstance(val, list):
                emitted_topics.extend(t for t in val if isinstance(t, str))

        for t in emitted_topics:
            if t in event_map:
                adj[eid].add(t)
            for target_eid in topic_listeners.get(t, ()):
                adj[eid].add(target_eid)

        # Field write -> condition read causal edges (within same tick, delay_ticks == 0)
        delay = ev.get("delay_ticks", 0)
        if delay == 0:
            written_fields: set[str] = set()
            for pf in ev.get("patch_fields", []):
                if isinstance(pf, str):
                    written_fields.add(pf)
            for mut in ev.get("mutations", []):
                if isinstance(mut, dict):
                    tgt = mut.get("target") or mut.get("field")
                    if isinstance(tgt, str):
                        written_fields.add(tgt)
            for wf in written_fields:
                for target_eid in field_readers.get(wf, ()):
                    adj[eid].add(target_eid)

    # Tarjan's SCC algorithm
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[tuple[str, ...]] = []

    def _strongconnect(v: str) -> None:
        nonlocal index_counter
        indices[v] = index_counter
        lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack.add(v)

        for w in sorted(adj.get(v, ())):
            if w not in indices:
                _strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])

        if lowlink[v] == indices[v]:
            scc: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                scc.append(w)
                if w == v:
                    break
            scc_sorted = tuple(sorted(scc))
            # Cycle exists if |SCC| > 1 OR self-loop v -> v
            if len(scc_sorted) > 1 or (len(scc_sorted) == 1 and scc_sorted[0] in adj.get(scc_sorted[0], ())):
                cycles.append(scc_sorted)

    for node in sorted(event_map.keys()):
        if node not in indices:
            _strongconnect(node)

    # Verify every cycle has explicit max_microsteps + valid overflow policy!
    clock_spec = spec.get("clock") if isinstance(spec.get("clock"), dict) else {}
    clock_max_ms = clock_spec.get("max_microsteps")
    clock_overflow = clock_spec.get("overflow")

    for cycle in cycles:
        # Check if every member of the cycle is properly bounded (explicitly on event or clock)
        for eid in cycle:
            ev, path = event_map[eid]
            # Events with delay_ticks >= 1 advance logical tick strictly (still check overflow if specified)
            delay = ev.get("delay_ticks", 0)
            if isinstance(delay, int) and delay >= 1:
                continue
            ev_ms = ev.get("max_microsteps")
            ev_ov = ev.get("overflow")
            effective_ms = ev_ms if ev_ms is not None else clock_max_ms
            effective_ov = ev_ov if ev_ov is not None else clock_overflow

            if (
                not isinstance(effective_ms, int)
                or isinstance(effective_ms, bool)
                or effective_ms < 1
                or effective_ms > MAX_MICROSTEPS_UPPER_BOUND
            ):
                raise CompileError(
                    "UNBOUNDED_CAUSAL_CYCLE",
                    path,
                    f"Endogenous causal trigger cycle {list(cycle)} lacks bounded "
                    f"max_microsteps (1..{MAX_MICROSTEPS_UPPER_BOUND}) on event '{eid}'.",
                )
            if not isinstance(effective_ov, str) or effective_ov not in VALID_OVERFLOW_POLICIES:
                raise CompileError(
                    "UNBOUNDED_CAUSAL_CYCLE",
                    path,
                    f"Endogenous causal trigger cycle {list(cycle)} requires explicit "
                    f"overflow policy in {sorted(VALID_OVERFLOW_POLICIES)} on event '{eid}' "
                    f"(got {effective_ov!r}; silent drops are forbidden).",
                )

    return tuple(cycles)


# ---------------------------------------------------------------------------
# Automatic Invariant Obligation Generation
# ---------------------------------------------------------------------------


def _generate_invariant_obligations(
    spec: dict[str, Any],
    resources_map: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], ...]:
    """Auto-generate conservation, non-negativity, and capacity proof obligations."""
    existing_invs = spec.get("invariants", [])
    existing_keys: set[tuple[str, str, str]] = set()
    if isinstance(existing_invs, list):
        for inv in existing_invs:
            if isinstance(inv, dict):
                k = str(inv.get("kind", ""))
                res = str(inv.get("resource") or inv.get("target") or "")
                asset = str(inv.get("asset") or "")
                existing_keys.add((k, res, asset))
                if k == "balanced_journal" and asset:
                    existing_keys.add((k, "", asset))

    obligations: list[dict[str, Any]] = []
    seen_assets_balanced: set[str] = set()

    for rname in sorted(resources_map.keys()):
        rdef = resources_map[rname]
        lkind = _normalize_ledger_kind(rdef.get("kind") or rdef.get("ledger_kind"))
        asset = str(rdef.get("asset") or rdef.get("unit") or rname)
        allow_neg = bool(rdef.get("allow_negative", False))

        if lkind == LedgerKind.CONSERVED:
            if asset not in seen_assets_balanced:
                seen_assets_balanced.add(asset)
                if ("balanced_journal", "", asset) not in existing_keys:
                    obligations.append(
                        {
                            "invariant_id": f"auto_balanced_{asset}",
                            "kind": "balanced_journal",
                            "asset": asset,
                            "severity": "fatal",
                            "auto_generated": True,
                            "description": f"Compiler-generated double-entry conservation obligation for asset '{asset}'.",
                        }
                    )
            if not allow_neg and ("nonnegative", rname, asset) not in existing_keys and ("nonnegative", rname, "") not in existing_keys:
                obligations.append(
                    {
                        "invariant_id": f"auto_nonnegative_{rname}",
                        "kind": "nonnegative",
                        "resource": rname,
                        "asset": asset,
                        "severity": "fatal",
                        "auto_generated": True,
                        "description": f"Compiler-generated non-negativity obligation for conserved resource '{rname}'.",
                    }
                )
        elif lkind == LedgerKind.CAPACITATED:
            if ("capacity_bound", rname, asset) not in existing_keys and ("capacity_bound", rname, "") not in existing_keys:
                obligations.append(
                    {
                        "invariant_id": f"auto_capacity_{rname}",
                        "kind": "capacity_bound",
                        "resource": rname,
                        "asset": asset,
                        "severity": "fatal",
                        "auto_generated": True,
                        "description": f"Compiler-generated capacity bound obligation for resource '{rname}'.",
                    }
                )

    return tuple(obligations)


# ---------------------------------------------------------------------------
# Main Entrypoint: infer_and_check_effects
# ---------------------------------------------------------------------------


def infer_and_check_effects(
    spec: dict[str, Any],
    *,
    raise_on_error: bool = True,
) -> EffectReport:
    """Run compiler-inferred effect/capability, unit, write-skew, and cycle checks.

    Never trusts user-declared effects — infers actual footprints across every
    observation, decision, constraint, institution, event, and invariant.
    """
    if not isinstance(spec, dict):
        raise CompileError("SCHEMA_VALIDATION_ERROR", "$", "Spec must be a JSON object.")

    resources_map = _extract_resources_map(spec)
    sys_accounts = extract_system_accounts(spec)
    stage_rank_map = _extract_inst_stage_rank(spec)
    type_env = build_type_environment(spec)

    # 1. Static SafeExpr & Dimensional Unit Compatibility Audit
    unit_checks_passed = _audit_expressions_and_units(spec, type_env)

    node_effects: dict[str, NodeEffectSummary] = {}
    global_effects: set[str] = set()
    ledger_writers_map: dict[str, list[str]] = {}
    all_conflicts: list[WriteSkewConflict] = []
    partition_hints: dict[str, dict[str, Any]] = {}
    staleness_map: dict[str, str] = {}

    # 2. Observations -> RESTRICTED_READ
    for oid, odef, opath in _extract_observations_list(spec):
        obs_reads: set[str] = set()
        for fkey in (
            "public_fields",
            "visible_public_fields",
            "self_fields",
            "visible_self_fields",
            "neighbor_fields",
            "visible_neighbor_fields",
            "fields",
        ):
            vals = odef.get(fkey)
            if isinstance(vals, list):
                for f in vals:
                    if isinstance(f, str):
                        # Disallow omniscience leakage of another agent's private state
                        if f.startswith("other.private.") or f.startswith("all_agents."):
                            raise CompileError(
                                "CAPABILITY_VIOLATION",
                                f"{opath}.{fkey}",
                                f"Observation '{oid}' attempts illegal omniscience read '{f}'.",
                            )
                        obs_reads.add(f)
        obs_effects = frozenset({EffectKind.RESTRICTED_READ.value})
        global_effects.update(obs_effects)
        node_effects[f"observation:{oid}"] = NodeEffectSummary(
            node_id=oid,
            node_kind="observation",
            reads=frozenset(obs_reads),
            effects=obs_effects,
            required_capabilities=frozenset({f"ObserveCapability<{oid}>"}),
        )

    # 3. Decisions -> ORACLE / APPEND_INTENT (Agency-Institution Separation!)
    for did, ddef, dpath in _extract_decisions_list(spec):
        dec_effects: set[str] = {EffectKind.ORACLE.value, EffectKind.APPEND_INTENT.value}
        if ddef.get("cognitive_mode") in ("rule_based", "prospect_theory"):
            dec_effects.add(EffectKind.RANDOM.value)
        # Check that decision does NOT attempt direct ledger/state mutations
        for forbidden_key in ("postings", "settlement_legs", "enact_hook", "mutations"):
            if ddef.get(forbidden_key):
                raise CompileError(
                    "AGENCY_VIOLATION",
                    f"{dpath}.{forbidden_key}",
                    f"Decision '{did}' violates Agency-Institution Separation by declaring "
                    f"direct state/ledger mutation '{forbidden_key}'. Agents may only submit Intents.",
                )
        for op in ddef.get("ops", []):
            if isinstance(op, dict):
                eff = OP_TO_EFFECT.get(str(op.get("op", "")))
                if eff in _FORBIDDEN_DECISION_EFFECTS:
                    raise CompileError(
                        "AGENCY_VIOLATION",
                        f"{dpath}.ops",
                        f"Decision '{did}' cannot invoke direct mutation op '{op.get('op')}' ({eff}).",
                    )
        user_decl = ddef.get("declared_effects") or ddef.get("effects")
        decl_set: frozenset[str] | None = None
        if isinstance(user_decl, list) and all(isinstance(x, str) for x in user_decl):
            decl_set = frozenset(user_decl)
            missing = sorted(dec_effects - decl_set)
            if missing:
                raise CompileError(
                    "EFFECT_MISMATCH",
                    dpath,
                    f"Decision '{did}' inferred effects {sorted(dec_effects)} exceed declared {sorted(decl_set)}.",
                )
        global_effects.update(dec_effects)
        node_effects[f"decision:{did}"] = NodeEffectSummary(
            node_id=did,
            node_kind="decision",
            effects=frozenset(dec_effects),
            declared_effects=decl_set,
        )

    # 4. Constraints -> READ + VERIFY (or RULE_CHANGE for meta_rules)
    for cid, cdef, cpath in _extract_constraints_list(spec):
        c_reads: set[str] = set()
        for ekey in ("expr", "condition"):
            if isinstance(cdef.get(ekey), str):
                c_reads.update(_extract_reads_from_expr(cdef[ekey]))
        c_effects: set[str] = {EffectKind.READ.value, EffectKind.VERIFY.value}
        rule_ch: set[str] = set()
        if cdef.get("kind") == "meta_rule" or "patch" in cdef:
            c_effects.add(EffectKind.RULE_CHANGE.value)
            rule_ch.add(cid)
        global_effects.update(c_effects)
        node_effects[f"constraint:{cid}"] = NodeEffectSummary(
            node_id=cid,
            node_kind="constraint",
            reads=frozenset(c_reads),
            rule_changes=frozenset(rule_ch),
            effects=frozenset(c_effects),
        )

    # 5. Institutions -> Full Effect Inference, Capability Verification & Partitionability
    inst_list = _extract_institutions_list(spec)
    inst_inferred_by_id: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}

    for iid, idef in inst_list:
        ipath = f"$.institutions.{iid}"
        sub = _analyze_institution_subtree(iid, idef, resources_map, ipath)
        inst_inferred_by_id[iid] = (idef, sub)
        all_conflicts.extend(sub["parallel_conflicts"])

        # Never trust user-declared effects blindly!
        raw_decl = idef.get("declared_effects")
        if raw_decl is None and isinstance(idef.get("effects"), list) and all(
            isinstance(x, str) for x in idef["effects"]
        ):
            raw_decl = idef["effects"]
        decl_set = frozenset(raw_decl) if isinstance(raw_decl, list) else None
        if decl_set is not None:
            undeclared = sorted(sub["effects"] - decl_set)
            if undeclared:
                raise CompileError(
                    "EFFECT_MISMATCH",
                    ipath,
                    f"Institution '{iid}' compiler-inferred effects {sorted(sub['effects'])} "
                    f"exceed user-declared effects {sorted(decl_set)} (missing: {undeclared}).",
                )

        # Capability grant check
        granted = idef.get("granted_resources")
        if granted is None:
            granted = idef.get("capability_cap")
        if isinstance(granted, list):
            granted_set = set(granted)
            unauth = sorted(
                r for r in sub["ledger_writes"] if r not in granted_set and r not in sys_accounts
            )
            if unauth:
                raise CompileError(
                    "CAPABILITY_VIOLATION",
                    ipath,
                    f"Institution '{iid}' writes/debits resources {unauth} outside granted_resources={sorted(granted_set)}.",
                )

        for rname in sorted(sub["ledger_writes"]):
            ledger_writers_map.setdefault(rname, []).append(iid)

        global_effects.update(sub["effects"])
        staleness_val = sub["staleness"].value
        staleness_map[iid] = staleness_val
        pkeys = tuple(sub["partition_keys"])
        partition_hints[iid] = {
            "partitionable_by": list(pkeys),
            "resource_scope": sorted(sub["ledger_writes"] | sub["ledger_reads"]),
            "staleness_class": staleness_val,
            "is_conserved_writer": any(
                _is_contested_resource(r, resources_map, sys_accounts) for r in sub["ledger_writes"]
            ),
        }

        node_effects[f"institution:{iid}"] = NodeEffectSummary(
            node_id=iid,
            node_kind="institution",
            reads=frozenset(sub["reads"]),
            writes=frozenset(sub["writes"]),
            ledger_reads=frozenset(sub["ledger_reads"]),
            ledger_writes=frozenset(sub["ledger_writes"]),
            rule_changes=frozenset(sub["rule_changes"]),
            schedules=frozenset(sub["schedules"]),
            effects=frozenset(sub["effects"]),
            required_capabilities=frozenset(sub["capabilities"]),
            obligations=tuple(sub["obligations"]),
            declared_effects=decl_set,
            partitionable_by=pkeys,
            staleness_class=staleness_val,
        )

    # 6. Deterministic Institution Execution DAG & Same-Phase Write-Skew Detection (P1-01, P1-02)
    settlement_spec = spec.get("settlement") if isinstance(spec.get("settlement"), dict) else {}
    clearing_order = settlement_spec.get("clearing_order")
    explicit_order_list: list[str] | None = (
        [str(x) for x in clearing_order] if isinstance(clearing_order, list) else None
    )

    execution_order, inst_ancestors = _compute_institution_execution_order(
        inst_list, explicit_order_list, stage_rank_map=stage_rank_map
    )

    inst_ids = [iid for iid, _ in inst_list]
    for i in range(len(inst_ids)):
        id_a = inst_ids[i]
        idef_a, sub_a = inst_inferred_by_id[id_a]
        for j in range(i + 1, len(inst_ids)):
            id_b = inst_ids[j]
            idef_b, sub_b = inst_inferred_by_id[id_b]
            shared_contested = sorted(
                r
                for r in (sub_a["ledger_writes"] & sub_b["ledger_writes"])
                if _is_contested_resource(r, resources_map, sys_accounts)
            )
            if not shared_contested:
                continue
            if _are_explicitly_ordered(
                id_a,
                idef_a,
                id_b,
                idef_b,
                explicit_order_list,
                ancestors=inst_ancestors,
                stage_rank_map=stage_rank_map,
            ):
                continue
            phase_str = str(idef_a.get("phase", "resolve"))
            for r in shared_contested:
                if _has_disjoint_partition_ownership(
                    idef_a,
                    idef_b,
                    partition_keys_a=sub_a["partition_keys"],
                    partition_keys_b=sub_b["partition_keys"],
                    resource_def=resources_map.get(r),
                ):
                    continue
                all_conflicts.append(
                    WriteSkewConflict(
                        institution_a=id_a,
                        institution_b=id_b,
                        resource=r,
                        phase=phase_str,
                        reason=(
                            f"Concurrent same-phase institutions '{id_a}' and '{id_b}' both "
                            f"write/debit contested resource '{r}' without explicit ordering "
                            f"(sequential combinator / order / depends_on / clearing_order) "
                            f"or disjoint declared partition_ownership."
                        ),
                    )
                )

    if all_conflicts and raise_on_error:
        first = all_conflicts[0]
        raise CompileError(
            "WRITE_SKEW_CONFLICT",
            "$.institutions",
            f"WRITE_SKEW_CONFLICT: {first.reason}",
            details={"conflicts": [c.to_dict() for c in all_conflicts]},
        )

    # 7. Events & Causal Trigger Cycle Audit (Bug 3)
    for eid, ev, epath in _extract_events_list(spec):
        e_reads: set[str] = set()
        if isinstance(ev.get("condition"), str):
            e_reads.update(_extract_reads_from_expr(ev["condition"]))
        e_effects: set[str] = {EffectKind.READ.value, EffectKind.ENQUEUE.value}
        if ev.get("kind") == "sample":
            e_effects.add(EffectKind.RANDOM.value)
        if ev.get("enact_rule"):
            e_effects.add(EffectKind.RULE_CHANGE.value)
        if ev.get("patch_fields") or ev.get("mutations"):
            e_effects.add(EffectKind.WRITE.value)
        if ev.get("post_ledger"):
            e_effects.add(EffectKind.LEDGER.value)
        global_effects.update(e_effects)
        node_effects[f"event:{eid}"] = NodeEffectSummary(
            node_id=eid,
            node_kind="event",
            reads=frozenset(e_reads),
            schedules=frozenset({str(ev.get("topic", eid))}),
            effects=frozenset(e_effects),
        )

    causal_cycles = _audit_causal_trigger_cycles(spec)

    # 8. Invariants -> READ + VERIFY
    for idx, inv in enumerate(spec.get("invariants", [])):
        if not isinstance(inv, dict):
            continue
        inv_id = str(inv.get("invariant_id") or inv.get("id") or f"invariant_{idx}")
        inv_reads: set[str] = set()
        if isinstance(inv.get("expr"), str):
            inv_reads.update(_extract_reads_from_expr(inv["expr"]))
        inv_effects = frozenset({EffectKind.READ.value, EffectKind.VERIFY.value})
        global_effects.update(inv_effects)
        node_effects[f"invariant:{inv_id}"] = NodeEffectSummary(
            node_id=inv_id,
            node_kind="invariant",
            reads=frozenset(inv_reads),
            effects=inv_effects,
        )

    # 9. Automatic Invariant Obligation Generation
    generated_obligations = _generate_invariant_obligations(spec, resources_map)

    return EffectReport(
        node_effects=node_effects,
        global_effects=frozenset(global_effects),
        ledger_writers={k: tuple(v) for k, v in sorted(ledger_writers_map.items())},
        write_skew_conflicts=tuple(all_conflicts),
        generated_obligations=generated_obligations,
        causal_cycles=causal_cycles,
        unit_checks_passed=unit_checks_passed,
        partition_hints=partition_hints,
        staleness_map=staleness_map,
        execution_order=execution_order,
    )


__all__ = [
    "CompileError",
    "EffectReport",
    "KERNEL_DEFAULT_PARTITION_KEYS",
    "KERNEL_DEFAULT_STALENESS",
    "NodeEffectSummary",
    "VALID_PARTITION_KEYS",
    "WriteSkewConflict",
    "build_type_environment",
    "infer_and_check_effects",
]
