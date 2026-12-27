"""Resolution kernel protocol, versioned registry, and algebraic combinators.

Implements the domain-agnostic resolution kernel contract for SocietyIR v1.0-beta:
- Immutable read-only snapshot projection (`FrozenView`)
- Static/dynamic resource access envelope (`ResourceEnvelope`)
- `ResolutionKernel` protocol and `KernelRegistry`
- Exact O(M log M) capped water-filling + Hamilton largest-remainder apportionment
  (Balinski & Young, 1982, *Fair Representation*)
- 4 Algebraic Mechanism Combinators:
    1. `SequentialCombinator` (K2 o K1)
    2. `ParallelCombinator` (K1 (x) K2) with static disjoint `resource_scope` check
    3. `GroupByCombinator` (GroupBy(k, K)) with canonical sorted partitioning
    4. `BoundedFixpointCombinator` (Fix_{B, eps}(K)) with causal overflow trace
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from functools import cmp_to_key
import inspect
from types import MappingProxyType
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from societyir.experiment.random_streams import AddressedRNG
from societyir.schema.types import (
    Certificate,
    Fact,
    Intent,
    JournalEntry,
    KernelProperties,
    Mutation,
    Outcome,
    ResolutionPlan,
    ScheduledEvent,
    StalenessClass,
)

__all__ = [
    "FrozenView",
    "ResourceEnvelope",
    "ResolutionKernel",
    "BoundKernel",
    "KernelRegistry",
    "WriteSkewConflictError",
    "FixpointOverflowError",
    "SequentialCombinator",
    "ParallelCombinator",
    "GroupByCombinator",
    "BoundedFixpointCombinator",
    "default_fixpoint_converged",
    "assert_int",
    "hamilton_allocate",
    "apply_plan_to_view",
    "merge_resolution_plans",
]


_EMPTY_MAPPING: Mapping[str, Any] = MappingProxyType({})

_STALENESS_ORDER: dict[StalenessClass, int] = {
    StalenessClass.EXPLICIT_ORDER: 0,
    StalenessClass.STRICT_LOGICAL_BATCH: 1,
    StalenessClass.STRICT_CONSISTENT_OR_QUOTA: 2,
    StalenessClass.DYNAMIC_TIGHTEN: 3,
    StalenessClass.BOUNDED_STALENESS_OK: 4,
}


def _stricter_staleness(a: StalenessClass, b: StalenessClass) -> StalenessClass:
    return a if _STALENESS_ORDER[a] <= _STALENESS_ORDER[b] else b


def _deep_freeze(value: Any) -> Any:
    """Recursively freeze mappings, lists, tuples, and sets into immutable views."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _deep_freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_deep_freeze(v) for v in value)
    if isinstance(value, set):
        return frozenset(_deep_freeze(v) for v in value)
    return value


_freeze_value = _deep_freeze


def _thaw_value(value: Any) -> Any:
    """Recursively copy read-only mappings back into mutable dicts for pure updates."""
    if isinstance(value, Mapping):
        return {k: _thaw_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_thaw_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_thaw_value(v) for v in value)
    return value


def _canonical_equal(a: Any, b: Any) -> bool:
    """Type-strict recursive equality distinguishing bool vs int and comparing mappings."""
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if len(a) != len(b):
            return False
        for k, v in a.items():
            if k not in b or not _canonical_equal(v, b[k]):
                return False
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_canonical_equal(x, y) for x, y in zip(a, b))
    return bool(a == b)


def assert_int(value: Any, name: str) -> int:
    """Strict integer guard rejecting bools and floats."""
    if type(value) is not int:
        raise TypeError(f"{name} must be an exact int (got {type(value).__name__}: {value!r})")
    return value


class WriteSkewConflictError(ValueError):
    """Raised when ParallelCombinator composes kernels with overlapping resource scopes."""

    def __init__(self, k1_id: str, k2_id: str, overlap: Sequence[str]) -> None:
        self.k1_id = k1_id
        self.k2_id = k2_id
        self.overlap = tuple(sorted(overlap))
        super().__init__(
            f"Write-skew conflict in ParallelCombinator({k1_id!r}, {k2_id!r}): "
            f"overlapping resource_scope={self.overlap}"
        )


class FixpointOverflowError(RuntimeError):
    """Raised when BoundedFixpointCombinator exceeds max_microsteps without converging."""

    def __init__(
        self,
        kernel_id: str,
        max_microsteps: int,
        trace: tuple[dict[str, Any], ...],
    ) -> None:
        self.kernel_id = kernel_id
        self.max_microsteps = max_microsteps
        self.trace = trace
        super().__init__(
            f"Fixpoint failed to converge for {kernel_id!r} within "
            f"max_microsteps={max_microsteps} (recorded {len(trace)} microsteps)"
        )


@dataclass(frozen=True)
class FrozenView:
    """Immutable read-only state projection passed into every ResolutionKernel."""

    tick: int = 0
    public_state: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING)
    agent_attrs: Mapping[str, Mapping[str, Any]] = field(default_factory=lambda: _EMPTY_MAPPING)
    ledger_balances: Mapping[str, Mapping[str, int]] = field(default_factory=lambda: _EMPTY_MAPPING)
    institution_params: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING)
    extra: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING)

    def __post_init__(self) -> None:
        assert_int(self.tick, "FrozenView.tick")
        object.__setattr__(self, "public_state", _deep_freeze(dict(self.public_state)))
        object.__setattr__(self, "agent_attrs", _deep_freeze(dict(self.agent_attrs)))
        object.__setattr__(self, "ledger_balances", _deep_freeze(dict(self.ledger_balances)))
        object.__setattr__(self, "institution_params", _deep_freeze(dict(self.institution_params)))
        object.__setattr__(self, "extra", _deep_freeze(dict(self.extra)))

    def balance_of(self, account: str, asset: str, default: int = 0) -> int:
        acct_map = self.ledger_balances.get(account)
        if acct_map is None:
            return default
        val = acct_map.get(asset, default)
        return assert_int(val, f"ledger_balances[{account!r}][{asset!r}]")

    def with_updates(
        self,
        *,
        tick: int | None = None,
        public_state: Mapping[str, Any] | None = None,
        agent_attrs: Mapping[str, Mapping[str, Any]] | None = None,
        ledger_balances: Mapping[str, Mapping[str, int]] | None = None,
        institution_params: Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> FrozenView:
        return FrozenView(
            tick=self.tick if tick is None else tick,
            public_state=self.public_state if public_state is None else public_state,
            agent_attrs=self.agent_attrs if agent_attrs is None else agent_attrs,
            ledger_balances=self.ledger_balances if ledger_balances is None else ledger_balances,
            institution_params=(
                self.institution_params if institution_params is None else institution_params
            ),
            extra=self.extra if extra is None else extra,
        )


@dataclass(frozen=True)
class ResourceEnvelope:
    """Explicit capability envelope constraining assets, accounts, and budgets.

    Authorization semantics (fail-closed on empty sets):
    - ``allowed_assets is None``: explicitly unrestricted across assets.
    - ``allowed_assets == frozenset()``: deny-all (no asset allowed).
    - ``allowed_accounts is None``: explicitly unrestricted across accounts.
    - ``allowed_accounts == frozenset()``: deny-all (no account allowed).
    """

    allowed_assets: frozenset[str] | None = None
    allowed_accounts: frozenset[str] | None = None
    budgets: Mapping[str, int] = field(default_factory=lambda: _EMPTY_MAPPING)

    def __post_init__(self) -> None:
        if self.allowed_assets is not None and not isinstance(self.allowed_assets, frozenset):
            object.__setattr__(self, "allowed_assets", frozenset(str(a) for a in self.allowed_assets))
        if self.allowed_accounts is not None and not isinstance(self.allowed_accounts, frozenset):
            object.__setattr__(
                self, "allowed_accounts", frozenset(str(a) for a in self.allowed_accounts)
            )
        clean_budgets: dict[str, int] = {}
        for k, v in self.budgets.items():
            clean_budgets[str(k)] = assert_int(v, f"ResourceEnvelope.budgets[{k!r}]")
        object.__setattr__(self, "budgets", MappingProxyType(clean_budgets))

    def allows_asset(self, asset: str) -> bool:
        if self.allowed_assets is None:
            return True
        return asset in self.allowed_assets

    def allows_account(self, account: str) -> bool:
        if self.allowed_accounts is None:
            return True
        return account in self.allowed_accounts

    def budget(self, key: str, default: int | None = None) -> int | None:
        if key in self.budgets:
            return self.budgets[key]
        return default

    def consume(self, plan: ResolutionPlan) -> ResourceEnvelope:
        """Return a new ResourceEnvelope with net debits from ``plan`` subtracted from budgets."""
        if not self.budgets:
            return self

        net_delta_acct: dict[str, int] = defaultdict(int)
        net_delta_acct_asset: dict[tuple[str, str], int] = defaultdict(int)
        for entry in plan.postings:
            for leg in entry.legs:
                net_delta_acct[leg.account] += leg.delta
                net_delta_acct_asset[(leg.account, entry.asset)] += leg.delta

        new_budgets = dict(self.budgets)
        for key, avail in self.budgets.items():
            if key in net_delta_acct:
                net_debit = max(0, -net_delta_acct[key])
                new_budgets[key] = max(0, avail - net_debit)
            elif ":" in key:
                acct, asset = key.rsplit(":", 1)
                if (acct, asset) in net_delta_acct_asset:
                    net_debit = max(0, -net_delta_acct_asset[(acct, asset)])
                    new_budgets[key] = max(0, avail - net_debit)

        for mut in plan.mutations:
            if (
                mut.op == "Patch"
                and mut.target_kind == "public"
                and isinstance(mut.field, str)
                and mut.field.startswith("remaining_capacity:")
                and type(mut.value) is int
            ):
                res_id = mut.field[len("remaining_capacity:") :]
                if res_id in new_budgets:
                    new_budgets[res_id] = max(0, min(new_budgets[res_id], mut.value))

        return ResourceEnvelope(
            allowed_assets=self.allowed_assets,
            allowed_accounts=self.allowed_accounts,
            budgets=new_budgets,
        )


@runtime_checkable
class ResolutionKernel(Protocol):
    """Pure, deterministic resolution kernel protocol."""

    def properties(self) -> KernelProperties:
        ...

    def resolve(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        ...


@dataclass(frozen=True)
class BoundKernel:
    """ResolutionKernel wrapper binding immutable step-specific parameters and optional scope.

    Merges runtime ``params`` with ``bound_params`` where step-specific ``bound_params``
    take precedence, so nested combinators (Sequential, Parallel, GroupBy, Fixpoint)
    never lose per-step parameters.
    """

    kernel: ResolutionKernel
    bound_params: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING)
    bound_resource_scope: tuple[str, ...] | None = None
    bound_name: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "bound_params", _deep_freeze(dict(self.bound_params)))
        if self.bound_resource_scope is not None:
            object.__setattr__(
                self,
                "bound_resource_scope",
                tuple(sorted({str(s) for s in self.bound_resource_scope})),
            )

    def properties(self) -> KernelProperties:
        base = self.kernel.properties()
        if self.bound_resource_scope is None and not self.bound_name:
            return base
        return KernelProperties(
            kernel_id=self.bound_name if self.bound_name else base.kernel_id,
            input_semantics=base.input_semantics,
            deterministic=base.deterministic,
            permutation_invariant=base.permutation_invariant,
            partitionable_by=base.partitionable_by,
            resource_scope=(
                self.bound_resource_scope
                if self.bound_resource_scope is not None
                else base.resource_scope
            ),
            staleness_class=base.staleness_class,
            complexity=base.complexity,
            tie_break=base.tie_break,
        )

    def resolve(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        merged: dict[str, Any] = dict(params) if params else {}
        merged.update(_thaw_value(self.bound_params))
        return self.kernel.resolve(view, intents, resources, merged, rng)


class KernelRegistry:
    """Versioned registry for canonical and composed resolution kernels."""

    def __init__(self) -> None:
        self._kernels: dict[str, ResolutionKernel] = {}

    def register(self, kernel: ResolutionKernel, *, overwrite: bool = False) -> None:
        props = kernel.properties()
        kid = props.kernel_id
        if not kid or not isinstance(kid, str):
            raise ValueError(f"Invalid kernel_id: {kid!r}")
        if kid in self._kernels and not overwrite:
            raise ValueError(f"Kernel {kid!r} is already registered")
        self._kernels[kid] = kernel

    def get(self, kernel_id: str) -> ResolutionKernel:
        if kernel_id not in self._kernels:
            available = ", ".join(sorted(self._kernels))
            raise KeyError(f"Unknown kernel_id {kernel_id!r}. Registered: [{available}]")
        return self._kernels[kernel_id]

    def properties(self, kernel_id: str) -> KernelProperties:
        return self.get(kernel_id).properties()

    def list_all(self) -> tuple[str, ...]:
        return tuple(sorted(self._kernels.keys()))

    def __contains__(self, kernel_id: str) -> bool:
        return kernel_id in self._kernels

    def __len__(self) -> int:
        return len(self._kernels)


def hamilton_allocate(
    total_cap: int,
    items: Sequence[tuple[str, int, int]],
    rng: AddressedRNG,
    draw_site: str,
    *coords: object,
) -> dict[str, int]:
    """Exact O(M log M) capped water-filling + Hamilton largest-remainder apportionment.

    Reference: Balinski & Young (1982), *Fair Representation*.

    Args:
        total_cap: Non-negative integer capacity to distribute.
        items: Sequence of ``(item_id, weight_int, demand_cap)``.
        rng: Addressed deterministic RNG for unbiased remainder tie-breaking.
        draw_site: Domain separation label for tie-break hashes.
        *coords: Additional logical coordinates (e.g., tick, resource_id).

    Invariants:
        - ``0 <= alloc[i] <= demand_cap_i`` for every item
        - ``sum(alloc.values()) == min(total_cap, sum(max(0, cap_i) for active items))``
        - Strictly integer arithmetic (zero floats, zero rounding drift)
        - Strictly permutation-invariant with respect to ``items`` order.
    """
    assert_int(total_cap, "total_cap")
    alloc: dict[str, int] = {}
    active: list[tuple[str, int, int]] = []
    for rid, weight, cap in items:
        assert_int(weight, f"weight[{rid}]")
        assert_int(cap, f"cap[{rid}]")
        if rid in alloc:
            raise ValueError(f"Duplicate item id in hamilton_allocate: {rid!r}")
        alloc[rid] = 0
        if weight > 0 and cap > 0:
            active.append((rid, weight, cap))

    if total_cap <= 0 or not active:
        return alloc

    total_demand = sum(cap for _, _, cap in active)
    rem = min(total_cap, total_demand)
    if rem == total_demand:
        for rid, _, cap in active:
            alloc[rid] = cap
        return alloc

    # Exact integer sort by ascending cap / weight ratio:
    # cap_a / w_a < cap_b / w_b  <==>  cap_a * w_b < cap_b * w_a.
    def _cmp_ratio(a: tuple[str, int, int], b: tuple[str, int, int]) -> int:
        lhs = a[2] * b[1]
        rhs = b[2] * a[1]
        if lhs != rhs:
            return -1 if lhs < rhs else 1
        return -1 if a[0] < b[0] else (1 if a[0] > b[0] else 0)

    active.sort(key=cmp_to_key(_cmp_ratio))

    w_sum = sum(w for _, w, _ in active)
    idx = 0
    n = len(active)
    while idx < n and rem > 0:
        rid, w, cap = active[idx]
        if rem * w >= cap * w_sum:
            alloc[rid] = cap
            rem -= cap
            w_sum -= w
            idx += 1
        else:
            # Because cap/w is non-decreasing, no subsequent item can reach its cap.
            break

    if rem > 0 and idx < n:
        uncapped = active[idx:]
        base_sum = 0
        rems: list[tuple[int, int, int, str]] = []
        for rid, w, _ in uncapped:
            q, r = divmod(rem * w, w_sum)
            alloc[rid] = q
            base_sum += q
            tie_u64 = rng.u64(draw_site, *coords, rid)
            rems.append((-r, -w, tie_u64, rid))
        leftover = rem - base_sum
        rems.sort()
        for k in range(leftover):
            alloc[rems[k][3]] += 1

    return alloc


def apply_plan_to_view(view: FrozenView, plan: ResolutionPlan) -> FrozenView:
    """Purely project a ResolutionPlan onto a FrozenView to produce the next FrozenView.

    Used by SequentialCombinator and BoundedFixpointCombinator without mutating `view`.
    """
    public_state = _thaw_value(view.public_state)
    agent_attrs = _thaw_value(view.agent_attrs)
    ledger_balances: dict[str, dict[str, int]] = {
        acct: dict(assets) for acct, assets in view.ledger_balances.items()
    }
    institution_params = _thaw_value(view.institution_params)
    extra = _thaw_value(view.extra)

    for entry in plan.postings:
        leg_sum = sum(leg.delta for leg in entry.legs)
        if leg_sum != 0:
            raise ValueError(
                f"Unbalanced JournalEntry {entry.entry_id!r} for asset {entry.asset!r}: "
                f"sum(deltas)={leg_sum}"
            )
        for leg in entry.legs:
            acct_map = ledger_balances.setdefault(leg.account, {})
            acct_map[entry.asset] = acct_map.get(entry.asset, 0) + leg.delta

    for mut in plan.mutations:
        op = mut.op
        kind = mut.target_kind
        if kind == "agent":
            target = agent_attrs.setdefault(mut.target_id, {})
            if op in ("Patch", "Insert", "Enact"):
                if mut.field:
                    target[mut.field] = mut.value
                elif isinstance(mut.value, Mapping):
                    target.update(mut.value)
            elif op == "Retire":
                if mut.field:
                    target.pop(mut.field, None)
                else:
                    agent_attrs.pop(mut.target_id, None)
        elif kind == "public":
            key = mut.field if mut.field else mut.target_id
            if op in ("Patch", "Insert", "Enact"):
                public_state[key] = mut.value
            elif op == "Retire":
                public_state.pop(key, None)
        elif kind in ("institution", "rule"):
            key = mut.field if mut.field else mut.target_id
            if op in ("Patch", "Insert", "Enact"):
                institution_params[key] = mut.value
            elif op == "Retire":
                institution_params.pop(key, None)
        else:
            bucket = extra.setdefault(kind, {})
            if isinstance(bucket, dict):
                if op in ("Patch", "Insert", "Enact"):
                    if mut.field:
                        sub = bucket.setdefault(mut.target_id, {})
                        if isinstance(sub, dict):
                            sub[mut.field] = mut.value
                        else:
                            bucket[mut.target_id] = {mut.field: mut.value}
                    else:
                        bucket[mut.target_id] = mut.value
                elif op == "Retire":
                    bucket.pop(mut.target_id, None)

    return FrozenView(
        tick=view.tick,
        public_state=public_state,
        agent_attrs=agent_attrs,
        ledger_balances=ledger_balances,
        institution_params=institution_params,
        extra=extra,
    )


def merge_resolution_plans(
    kernel_id: str,
    plans: Sequence[ResolutionPlan],
    *,
    extra_summary: Mapping[str, Any] | None = None,
    extra_checks: Sequence[str] = (),
    valid_override: bool | None = None,
) -> ResolutionPlan:
    """Deterministically concatenate multiple ResolutionPlans into a composite plan."""
    outcomes: list[Outcome] = []
    mutations: list[Mutation] = []
    postings: list[JournalEntry] = []
    events: list[ScheduledEvent] = []
    facts: list[Fact] = []
    checks: list[str] = []
    sub_certs: list[dict[str, Any]] = []

    all_valid = True
    for p in plans:
        outcomes.extend(p.outcomes)
        mutations.extend(p.mutations)
        postings.extend(p.postings)
        events.extend(p.events)
        facts.extend(p.facts)
        checks.extend(p.certificate.checks)
        all_valid = all_valid and p.certificate.valid
        sub_certs.append(
            {
                "kernel_id": p.certificate.kernel_id,
                "valid": p.certificate.valid,
                "summary": dict(p.certificate.summary),
            }
        )

    checks.extend(extra_checks)
    summary: dict[str, Any] = {
        "component_count": len(plans),
        "components": sub_certs,
    }
    if extra_summary:
        summary.update(extra_summary)

    # Deduplicate checks while preserving deterministic order.
    dedup_checks = tuple(dict.fromkeys(checks))
    cert = Certificate(
        kernel_id=kernel_id,
        valid=all_valid if valid_override is None else valid_override,
        summary=summary,
        checks=dedup_checks,
    )
    return ResolutionPlan(
        outcomes=tuple(outcomes),
        mutations=tuple(mutations),
        postings=tuple(postings),
        events=tuple(events),
        facts=tuple(facts),
        certificate=cert,
    )


# ---------------------------------------------------------------------------
# 4 Algebraic Mechanism Combinators
# ---------------------------------------------------------------------------


class SequentialCombinator:
    """Sequential composition K2 o K1.

    Executes K1 against `view`, projects K1's plan purely onto an intermediate
    `FrozenView`, adapts intents via `intent_adapter` (if provided), executes K2,
    and merges both plans and certificates deterministically.
    """

    def __init__(
        self,
        k1: ResolutionKernel,
        k2: ResolutionKernel,
        intent_adapter: Callable[
            [FrozenView, ResolutionPlan, tuple[Intent, ...]], tuple[Intent, ...]
        ]
        | None = None,
        *,
        kernel_id: str | None = None,
    ) -> None:
        self.k1 = k1
        self.k2 = k2
        self.intent_adapter = intent_adapter
        p1 = k1.properties()
        p2 = k2.properties()
        kid = kernel_id or f"seq({p1.kernel_id}->{p2.kernel_id})"
        p2_part = set(p2.partitionable_by)
        shared_part = tuple(k for k in p1.partitionable_by if k in p2_part)
        combined_scope = tuple(sorted(set(p1.resource_scope) | set(p2.resource_scope)))
        self._props = KernelProperties(
            kernel_id=kid,
            input_semantics=(
                "ordered_sequence"
                if "ordered_sequence" in (p1.input_semantics, p2.input_semantics)
                else p1.input_semantics
            ),
            deterministic=p1.deterministic and p2.deterministic,
            permutation_invariant=p1.permutation_invariant and p2.permutation_invariant,
            partitionable_by=shared_part,
            resource_scope=combined_scope,
            staleness_class=_stricter_staleness(p1.staleness_class, p2.staleness_class),
            complexity=f"({p1.complexity}) + ({p2.complexity})",
            tie_break=f"{p1.tie_break} -> {p2.tie_break}",
        )

    def properties(self) -> KernelProperties:
        return self._props

    def resolve(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        params1 = params["k1"] if isinstance(params.get("k1"), dict) else params
        params2 = params["k2"] if isinstance(params.get("k2"), dict) else params

        plan1 = self.k1.resolve(view, intents, resources, params1, rng)
        mid_view = apply_plan_to_view(view, plan1)
        next_resources = resources.consume(plan1)
        if self.intent_adapter is not None:
            intents2 = tuple(self.intent_adapter(mid_view, plan1, intents))
        else:
            intents2 = intents
        plan2 = self.k2.resolve(mid_view, intents2, next_resources, params2, rng)
        return merge_resolution_plans(
            self._props.kernel_id,
            (plan1, plan2),
            extra_summary={"combinator": "sequential"},
            extra_checks=("sequential_composition_complete",),
        )


class ParallelCombinator:
    """Disjoint parallel composition K1 (x) K2.

    Statically asserts that `k1.properties().resource_scope` and
    `k2.properties().resource_scope` are disjoint to eliminate write-skew hazards.
    """

    def __init__(
        self,
        k1: ResolutionKernel,
        k2: ResolutionKernel,
        intent_router: Callable[
            [tuple[Intent, ...]], tuple[tuple[Intent, ...], tuple[Intent, ...]]
        ]
        | None = None,
        *,
        kernel_id: str | None = None,
    ) -> None:
        self.k1 = k1
        self.k2 = k2
        self.intent_router = intent_router
        p1 = k1.properties()
        p2 = k2.properties()

        s1 = set(p1.resource_scope)
        s2 = set(p2.resource_scope)
        overlap = s1 & s2
        if "*" in s1 and s2:
            overlap = set(s2) | {"*"}
        elif "*" in s2 and s1:
            overlap = set(s1) | {"*"}
        if overlap:
            raise WriteSkewConflictError(p1.kernel_id, p2.kernel_id, sorted(overlap))

        kid = kernel_id or f"par({p1.kernel_id}||{p2.kernel_id})"
        p2_part = set(p2.partitionable_by)
        shared_part = tuple(k for k in p1.partitionable_by if k in p2_part)
        self._props = KernelProperties(
            kernel_id=kid,
            input_semantics=(
                "ordered_sequence"
                if "ordered_sequence" in (p1.input_semantics, p2.input_semantics)
                else p1.input_semantics
            ),
            deterministic=p1.deterministic and p2.deterministic,
            permutation_invariant=p1.permutation_invariant and p2.permutation_invariant,
            partitionable_by=shared_part,
            resource_scope=tuple(sorted(s1 | s2)),
            staleness_class=_stricter_staleness(p1.staleness_class, p2.staleness_class),
            complexity=f"max({p1.complexity}, {p2.complexity})",
            tie_break=f"{p1.tie_break} || {p2.tie_break}",
        )

    def properties(self) -> KernelProperties:
        return self._props

    def resolve(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        params1 = params["k1"] if isinstance(params.get("k1"), dict) else params
        params2 = params["k2"] if isinstance(params.get("k2"), dict) else params

        if self.intent_router is not None:
            intents1, intents2 = self.intent_router(intents)
        else:
            intents1, intents2 = intents, intents

        plan1 = self.k1.resolve(view, tuple(intents1), resources, params1, rng)
        plan2 = self.k2.resolve(view, tuple(intents2), resources, params2, rng)
        return merge_resolution_plans(
            self._props.kernel_id,
            (plan1, plan2),
            extra_summary={
                "combinator": "parallel",
                "disjoint_scopes": [
                    list(self.k1.properties().resource_scope),
                    list(self.k2.properties().resource_scope),
                ],
            },
            extra_checks=("parallel_disjoint_resource_scope_verified",),
        )


class GroupByCombinator:
    """Partitioning combinator GroupBy(k, K).

    Partitions intents by canonical sorted key `key_fn(intent)`, executes `kernel`
    independently on each partition, and merges plans in canonical key order.
    """

    def __init__(
        self,
        key_fn: Callable[[Intent], str],
        kernel: ResolutionKernel,
        *,
        key_name: str = "group",
        kernel_id: str | None = None,
    ) -> None:
        self.key_fn = key_fn
        self.kernel = kernel
        self.key_name = key_name
        pk = kernel.properties()
        kid = kernel_id or f"groupby({key_name},{pk.kernel_id})"
        part_keys = (key_name,) + tuple(k for k in pk.partitionable_by if k != key_name)
        self._props = KernelProperties(
            kernel_id=kid,
            input_semantics=pk.input_semantics,
            deterministic=pk.deterministic,
            permutation_invariant=pk.permutation_invariant,
            partitionable_by=part_keys,
            resource_scope=pk.resource_scope,
            staleness_class=pk.staleness_class,
            complexity=f"sum_g ({pk.complexity})",
            tie_break=f"canonical_group_key -> {pk.tie_break}",
        )

    def properties(self) -> KernelProperties:
        return self._props

    def resolve(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        grouped: dict[str, list[Intent]] = defaultdict(list)
        for intent in intents:
            gkey = str(self.key_fn(intent))
            grouped[gkey].append(intent)

        per_group_overrides = params.get("per_group", {})
        ordered_keys = sorted(grouped.keys())
        plans: list[ResolutionPlan] = []
        for gkey in ordered_keys:
            g_params = dict(params)
            g_params.pop("per_group", None)
            if isinstance(per_group_overrides, Mapping) and gkey in per_group_overrides:
                override = per_group_overrides[gkey]
                if isinstance(override, Mapping):
                    g_params.update(override)
            g_params.setdefault(self.key_name, gkey)
            g_params["_group_key"] = gkey
            plans.append(
                self.kernel.resolve(view, tuple(grouped[gkey]), resources, g_params, rng)
            )

        # Check for shared-budget oversubscription across groups.
        oversubscribed: dict[str, dict[str, int]] = {}
        if resources.budgets:
            net_delta_acct: dict[str, int] = defaultdict(int)
            net_delta_acct_asset: dict[tuple[str, str], int] = defaultdict(int)
            for p in plans:
                for entry in p.postings:
                    for leg in entry.legs:
                        net_delta_acct[leg.account] += leg.delta
                        net_delta_acct_asset[(leg.account, entry.asset)] += leg.delta
            for key, limit in resources.budgets.items():
                debit = 0
                if key in net_delta_acct:
                    debit = max(0, -net_delta_acct[key])
                elif ":" in key:
                    acct, asset = key.rsplit(":", 1)
                    if (acct, asset) in net_delta_acct_asset:
                        debit = max(0, -net_delta_acct_asset[(acct, asset)])
                if debit > limit:
                    oversubscribed[key] = {"budget": limit, "combined_debit": debit}

        extra_summary: dict[str, Any] = {
            "combinator": "group_by",
            "key_name": self.key_name,
            "groups": ordered_keys,
            "group_count": len(ordered_keys),
        }
        extra_checks: list[str] = ["groupby_canonical_partition_order"]
        valid_override: bool | None = None
        if oversubscribed:
            extra_summary["budget_oversubscribed"] = oversubscribed
            extra_checks.append("groupby_shared_budget_oversubscribed")
            valid_override = False
        elif resources.budgets:
            extra_checks.append("groupby_shared_budget_within_limit")

        return merge_resolution_plans(
            self._props.kernel_id,
            plans,
            extra_summary=extra_summary,
            extra_checks=tuple(extra_checks),
            valid_override=valid_override,
        )


def default_fixpoint_converged(
    prev_view: FrozenView,
    next_view: FrozenView,
    _step_plan: ResolutionPlan | None = None,
    _step: int = 0,
) -> bool:
    """Default convergence predicate comparing canonical state diffs (public, ledger, agents)."""
    return (
        _canonical_equal(prev_view.public_state, next_view.public_state)
        and _canonical_equal(prev_view.ledger_balances, next_view.ledger_balances)
        and _canonical_equal(prev_view.agent_attrs, next_view.agent_attrs)
    )


def _call_converged_fn(
    converged_fn: Callable[..., bool],
    prev_view: FrozenView,
    next_view: FrozenView,
    step_plan: ResolutionPlan,
    step: int,
) -> bool:
    """Invoke converged_fn supporting 2-, 3-, or 4-argument callables cleanly."""
    sig = inspect.signature(converged_fn)
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    if has_varargs or len(positional) >= 4:
        return bool(converged_fn(prev_view, next_view, step_plan, step))
    if len(positional) == 3:
        return bool(converged_fn(prev_view, next_view, step_plan))
    if len(positional) == 2:
        return bool(converged_fn(prev_view, next_view))
    return bool(converged_fn(step_plan))


class BoundedFixpointCombinator:
    """Bounded fixpoint iteration Fix_{B, eps}(K).

    Iterates `kernel` up to `max_microsteps`, projecting intermediate plans onto a
    pure `FrozenView` at each microstep. Stops when `converged_fn` returns True, or
    handles overflow via `"abort_with_trace"` (raises `FixpointOverflowError` with
    complete causal trace) or `"return_last"` (returns plan with invalid certificate).
    """

    def __init__(
        self,
        kernel: ResolutionKernel,
        max_microsteps: int,
        converged_fn: Callable[..., bool] | None = None,
        *,
        overflow: str = "abort_with_trace",
        return_last: bool = False,
        intent_updater: Callable[
            [FrozenView, ResolutionPlan, tuple[Intent, ...], int], tuple[Intent, ...]
        ]
        | None = None,
        kernel_id: str | None = None,
    ) -> None:
        assert_int(max_microsteps, "max_microsteps")
        if max_microsteps < 1:
            raise ValueError(f"max_microsteps must be >= 1, got {max_microsteps}")
        if overflow not in ("abort_with_trace", "return_last"):
            raise ValueError(
                f"overflow must be 'abort_with_trace' or 'return_last', got {overflow!r}"
            )
        self.kernel = kernel
        self.max_microsteps = max_microsteps
        self.converged_fn = converged_fn if converged_fn is not None else default_fixpoint_converged
        self.return_last = bool(return_last)
        self.overflow = "return_last" if self.return_last else overflow
        self.intent_updater = intent_updater
        pk = kernel.properties()
        kid = kernel_id or f"fix[{max_microsteps}]({pk.kernel_id})"
        self._props = KernelProperties(
            kernel_id=kid,
            input_semantics=pk.input_semantics,
            deterministic=pk.deterministic,
            permutation_invariant=pk.permutation_invariant,
            partitionable_by=pk.partitionable_by,
            resource_scope=pk.resource_scope,
            staleness_class=_stricter_staleness(
                pk.staleness_class, StalenessClass.STRICT_LOGICAL_BATCH
            ),
            complexity=f"O({max_microsteps} * ({pk.complexity}))",
            tie_break=pk.tie_break,
        )

    def properties(self) -> KernelProperties:
        return self._props

    def resolve(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        curr_view = view
        curr_intents = intents
        curr_resources = resources
        plans: list[ResolutionPlan] = []
        trace: list[dict[str, Any]] = []

        for step in range(self.max_microsteps):
            step_params = dict(params)
            step_params["microstep"] = step
            step_plan = self.kernel.resolve(
                curr_view, curr_intents, curr_resources, step_params, rng
            )
            next_view = apply_plan_to_view(curr_view, step_plan)
            plans.append(step_plan)

            step_trace = {
                "microstep": step,
                "kernel_id": step_plan.certificate.kernel_id,
                "outcomes_count": len(step_plan.outcomes),
                "mutations_count": len(step_plan.mutations),
                "postings_count": len(step_plan.postings),
                "facts_count": len(step_plan.facts),
                "certificate_valid": step_plan.certificate.valid,
                "certificate_summary": dict(step_plan.certificate.summary),
            }
            trace.append(step_trace)

            if _call_converged_fn(self.converged_fn, curr_view, next_view, step_plan, step):
                selected_plans = (plans[-1],) if self.return_last else tuple(plans)
                return merge_resolution_plans(
                    self._props.kernel_id,
                    selected_plans,
                    extra_summary={
                        "combinator": "bounded_fixpoint",
                        "converged": True,
                        "return_last": self.return_last,
                        "microsteps_run": step + 1,
                        "max_microsteps": self.max_microsteps,
                        "trace": trace,
                    },
                    extra_checks=("fixpoint_converged_within_bound",),
                )

            curr_view = next_view
            curr_resources = curr_resources.consume(step_plan)
            if self.intent_updater is not None:
                curr_intents = tuple(self.intent_updater(next_view, step_plan, curr_intents, step))

        if self.overflow == "abort_with_trace":
            raise FixpointOverflowError(self._props.kernel_id, self.max_microsteps, tuple(trace))

        # overflow == "return_last": return ONLY the final microstep's plan so earlier
        # microsteps' postings/mutations are never silently duplicated.
        return merge_resolution_plans(
            self._props.kernel_id,
            (plans[-1],),
            extra_summary={
                "combinator": "bounded_fixpoint",
                "converged": False,
                "overflow": True,
                "return_last": True,
                "microsteps_run": self.max_microsteps,
                "max_microsteps": self.max_microsteps,
                "trace": trace,
            },
            extra_checks=("fixpoint_overflow_return_last",),
            valid_override=False,
        )
