"""Exact Integer Fixed-Point Balanced Ledger for SocietyIR v1.0-beta.

Implements Theorem 2 (Compositional Conservation):
  - All conserved resources use exact integer minor units (e.g., CNY fen, USD cents,
    shares, beds, basis points). Passing a float or bool raises TypeError immediately.
  - Every JournalEntry MUST satisfy double/multi-entry balance:
        sum(leg.delta for leg in entry.legs) == 0
  - Minting, burning, and external inflows/outflows use explicit system reserve
    accounts (@treasury, @sink, @escrow, @tax_pool, @external_source, @external_sink)
    so total supply across the closed system boundary has exact 0 drift.
  - Atomic batch commit validates ALL entries and ALL bounds BEFORE mutating any
    balance, guaranteeing 100% rollback on any violation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    from societyir.schema.types import JournalEntry, JournalLeg, LedgerKind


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

_VALID_LEDGER_KINDS: frozenset[str] = frozenset(
    {"CONSERVED", "CAPACITATED", "MONOTONIC_COUNTER", "EPHEMERAL"}
)


class LedgerError(ValueError):
    """Base error for SocietyIR ledger violations."""


class LedgerConservationError(LedgerError):
    """Raised when a journal entry is unbalanced or conserved total drifts."""


class LedgerBoundsError(LedgerError):
    """Raised when an account balance violates non-negativity, monotonicity, or capacity."""


def _require_exact_int(value: Any, label: str) -> int:
    """Strictly require a Python int (reject float, bool, Decimal, str)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{label} requires exact integer minor units (int), "
            f"got {type(value).__name__}: {value!r}"
        )
    return value


def _normalize_kind(kind: Any) -> str:
    if hasattr(kind, "value"):
        raw = str(kind.value)
    else:
        raw = str(kind)
    upper = raw.upper()
    if upper not in _VALID_LEDGER_KINDS:
        raise ValueError(
            f"Invalid LedgerKind {kind!r}; expected one of {sorted(_VALID_LEDGER_KINDS)}"
        )
    return upper


@dataclass(frozen=True)
class AccountConfig:
    """Per-account policy constraints inside FixedPointLedger."""

    asset: str
    account: str
    allow_negative: bool = False
    capacity: int | None = None


class FixedPointLedger:
    """Exact fixed-point multi-asset ledger with atomic double-entry journal commits."""

    def __init__(self) -> None:
        self._asset_kinds: dict[str, str] = {}
        self._asset_capacities: dict[str, int | None] = {}
        self._balances: dict[str, dict[str, int]] = {}
        self._account_configs: dict[tuple[str, str], AccountConfig] = {}
        self._initial_totals: dict[str, int] = {}
        self._baseline_frozen: bool = False
        self._committed_entries: list[Any] = []
        self._committed_count: int = 0
        self._verified_journal_cursor_by_asset: dict[str, int] = {}
        self._extra_system_accounts: set[str] = set()

    def register_system_account(self, account: str) -> None:
        """Dynamically register a declared '@...' system reserve account (allow_negative=True)."""
        if not account or not isinstance(account, str) or not account.startswith("@"):
            raise ValueError(
                f"System account name must be a non-empty string starting with '@', got {account!r}"
            )
        self._extra_system_accounts.add(account)

    @property
    def system_accounts(self) -> frozenset[str]:
        """Return default + dynamically registered system accounts."""
        if not self._extra_system_accounts:
            return SYSTEM_ACCOUNTS
        return SYSTEM_ACCOUNTS | self._extra_system_accounts

    def _is_system_account(self, account: str) -> bool:
        return account in SYSTEM_ACCOUNTS or account in self._extra_system_accounts

    def register_asset(
        self,
        asset: str,
        kind: LedgerKind | str = "CONSERVED",
        *,
        capacity: int | None = None,
    ) -> None:
        if not asset or not isinstance(asset, str):
            raise ValueError(f"Asset name must be a non-empty str, got {asset!r}")
        kind_str = _normalize_kind(kind)
        if capacity is not None:
            _require_exact_int(capacity, f"capacity for asset {asset!r}")
            if capacity < 0:
                raise ValueError(f"capacity for asset {asset!r} must be >= 0")

        existing = self._asset_kinds.get(asset)
        if existing is not None and existing != kind_str:
            raise LedgerError(
                f"Asset {asset!r} already registered with kind {existing}, "
                f"cannot re-register as {kind_str}"
            )
        self._asset_kinds[asset] = kind_str
        if capacity is not None or asset not in self._asset_capacities:
            self._asset_capacities[asset] = capacity
        self._balances.setdefault(asset, {})
        if not self._baseline_frozen and kind_str == "CONSERVED":
            self._initial_totals.setdefault(asset, 0)

    def register_account(
        self,
        asset: str,
        account: str,
        initial_balance: int = 0,
        *,
        kind: LedgerKind | str | None = None,
        allow_negative: bool | None = None,
        capacity: int | None = None,
    ) -> None:
        _require_exact_int(initial_balance, f"initial_balance for ({asset}, {account})")
        if not account or not isinstance(account, str):
            raise ValueError(f"Account name must be a non-empty str, got {account!r}")
        if capacity is not None:
            _require_exact_int(capacity, f"capacity for ({asset}, {account})")
            if capacity < 0:
                raise ValueError(f"capacity for ({asset}, {account}) must be >= 0")

        if asset not in self._asset_kinds:
            self.register_asset(asset, kind if kind is not None else "CONSERVED")
        elif kind is not None:
            self.register_asset(asset, kind)

        is_system = self._is_system_account(account)
        effective_allow_neg = is_system if allow_negative is None else bool(allow_negative)
        effective_cap = (
            capacity if capacity is not None else self._asset_capacities.get(asset)
        )

        if not effective_allow_neg and initial_balance < 0:
            raise LedgerBoundsError(
                f"Initial balance {initial_balance} for ({asset}, {account}) "
                f"cannot be negative when allow_negative=False"
            )
        if effective_cap is not None and initial_balance > effective_cap:
            raise LedgerBoundsError(
                f"Initial balance {initial_balance} for ({asset}, {account}) "
                f"exceeds capacity {effective_cap}"
            )

        prev = self._balances[asset].get(account, 0)
        self._balances[asset][account] = initial_balance
        self._account_configs[(asset, account)] = AccountConfig(
            asset=asset,
            account=account,
            allow_negative=effective_allow_neg,
            capacity=effective_cap,
        )

        if not self._baseline_frozen and self._asset_kinds[asset] == "CONSERVED":
            self._initial_totals[asset] = (
                self._initial_totals.get(asset, 0) - prev + initial_balance
            )

    def freeze_baseline(self) -> dict[str, int]:
        """Freeze current conserved asset totals as the zero-drift baseline."""
        for asset, kind_str in self._asset_kinds.items():
            if kind_str == "CONSERVED":
                self._initial_totals[asset] = sum(self._balances[asset].values())
        self._baseline_frozen = True
        return dict(self._initial_totals)

    def ensure_system_accounts(self, asset: str) -> None:
        """Ensure standard and declared system reserve accounts exist for an asset with balance 0."""
        if asset not in self._asset_kinds:
            self.register_asset(asset, "CONSERVED")
        for sys_acc in sorted(self.system_accounts):
            if sys_acc not in self._balances[asset]:
                self.register_account(asset, sys_acc, 0, allow_negative=True)

    def asset_kind(self, asset: str) -> str:
        return self._asset_kinds.get(asset, "CONSERVED")

    def balance(self, asset: str, account: str) -> int:
        return self._balances.get(asset, {}).get(account, 0)

    def asset_balances(self, asset: str) -> dict[str, int]:
        raw = self._balances.get(asset, {})
        return {k: raw[k] for k in sorted(raw)}

    def all_balances(self) -> dict[str, dict[str, int]]:
        return {
            asset: {acc: self._balances[asset][acc] for acc in sorted(self._balances[asset])}
            for asset in sorted(self._balances)
        }

    def all_balances_by_account(self) -> dict[str, dict[str, int]]:
        """Return balances indexed as account -> asset -> int (matching FrozenView.balance_of)."""
        by_acc: dict[str, dict[str, int]] = {}
        for asset in sorted(self._balances):
            for acc, bal in sorted(self._balances[asset].items()):
                by_acc.setdefault(acc, {})[asset] = bal
        return {acc: by_acc[acc] for acc in sorted(by_acc)}

    def total_supply(self, asset: str) -> int:
        return sum(self._balances.get(asset, {}).values())

    def initial_total(self, asset: str) -> int:
        return self._initial_totals.get(asset, 0)

    @property
    def committed_count(self) -> int:
        return self._committed_count

    def _is_negative_allowed(self, asset: str, account: str) -> bool:
        cfg = self._account_configs.get((asset, account))
        if cfg is not None:
            return cfg.allow_negative
        return self._is_system_account(account)

    def _account_capacity(self, asset: str, account: str) -> int | None:
        cfg = self._account_configs.get((asset, account))
        if cfg is not None and cfg.capacity is not None:
            return cfg.capacity
        if self._is_system_account(account):
            return None
        return self._asset_capacities.get(asset)

    def _validate_entries_into_shadow(
        self, entries: Sequence[JournalEntry]
    ) -> dict[tuple[str, str], int]:
        """Validate every entry and compute resulting balances without mutating state."""
        shadow: dict[tuple[str, str], int] = {}

        for entry in entries:
            asset = str(entry.asset)
            if not asset:
                raise LedgerError(f"JournalEntry {entry.entry_id!r} missing asset")

            kind_str = self._asset_kinds.get(asset, "CONSERVED")
            legs = tuple(entry.legs)
            leg_sum = 0

            for leg in legs:
                delta = _require_exact_int(
                    leg.delta,
                    f"JournalLeg.delta for entry={entry.entry_id!r}, account={leg.account!r}",
                )
                account = str(leg.account)
                if not account:
                    raise LedgerError(
                        f"JournalEntry {entry.entry_id!r} contains empty account name"
                    )
                leg_sum += delta

                if (
                    kind_str == "MONOTONIC_COUNTER"
                    and not self._is_system_account(account)
                    and delta < 0
                ):
                    raise LedgerBoundsError(
                        f"MONOTONIC_COUNTER ({asset}, {account}) cannot decrease by "
                        f"{delta} in entry {entry.entry_id!r}"
                    )

                key = (asset, account)
                if key not in shadow:
                    shadow[key] = self._balances.get(asset, {}).get(account, 0)
                shadow[key] += delta

            # Double/multi-entry balance invariant: sum(leg.delta) == 0
            if leg_sum != 0:
                raise LedgerConservationError(
                    f"Unbalanced JournalEntry {entry.entry_id!r} for asset {asset!r}: "
                    f"sum(leg.delta) == {leg_sum} != 0"
                )

        # Validate post-batch bounds on every touched account
        for (asset, account), new_balance in shadow.items():
            if not self._is_negative_allowed(asset, account) and new_balance < 0:
                raise LedgerBoundsError(
                    f"Non-negative bound violated for ({asset}, {account}): "
                    f"resulting balance {new_balance} < 0"
                )
            cap = self._account_capacity(asset, account)
            if cap is not None and new_balance > cap:
                raise LedgerBoundsError(
                    f"Capacity bound violated for ({asset}, {account}): "
                    f"resulting balance {new_balance} > capacity {cap}"
                )

        return shadow

    def apply_journal_batch(
        self,
        entries: Sequence[JournalEntry],
        *,
        atomic: bool = True,
    ) -> list[JournalEntry]:
        """Validate and commit a batch of JournalEntries.

        When atomic=True (default), validates ALL entries and ALL account bounds
        before applying ANY mutation; on any error, state is 100% untouched.
        """
        entry_list = list(entries)
        if not entry_list:
            return []

        if atomic:
            shadow = self._validate_entries_into_shadow(entry_list)
            # Commit atomically (all validations passed)
            for (asset, account), new_balance in shadow.items():
                if asset not in self._asset_kinds:
                    self.register_asset(asset, "CONSERVED")
                self._balances.setdefault(asset, {})[account] = new_balance
            self._committed_entries.extend(entry_list)
            self._committed_count += len(entry_list)
            return entry_list

        applied: list[JournalEntry] = []
        for entry in entry_list:
            shadow = self._validate_entries_into_shadow([entry])
            for (asset, account), new_balance in shadow.items():
                if asset not in self._asset_kinds:
                    self.register_asset(asset, "CONSERVED")
                self._balances.setdefault(asset, {})[account] = new_balance
            self._committed_entries.append(entry)
            self._committed_count += 1
            applied.append(entry)
        return applied

    def reset_ephemeral(self) -> dict[str, int]:
        """Reset all EPHEMERAL asset balances to 0 at end of Settle phase."""
        reset_counts: dict[str, int] = {}
        for asset, kind_str in self._asset_kinds.items():
            if kind_str == "EPHEMERAL":
                accs = self._balances.get(asset, {})
                for acc in accs:
                    accs[acc] = 0
                reset_counts[asset] = len(accs)
        return reset_counts

    def verify_invariants(
        self,
        invariants: Sequence[Mapping[str, Any]] | None = None,
    ) -> list[str]:
        """Verify conservation, non-negativity, capacity, and declared invariants.

        Returns a list of violation descriptions (empty list == all invariants hold).
        """
        violations: list[str] = []

        # Built-in Theorem 2 check: exact 0 drift on every CONSERVED asset
        for asset, kind_str in sorted(self._asset_kinds.items()):
            if kind_str == "CONSERVED":
                baseline = self._initial_totals.get(asset, 0)
                current = self.total_supply(asset)
                if current != baseline:
                    violations.append(
                        f"conserved_drift:{asset}: total_supply={current} != "
                        f"initial_baseline={baseline} (drift={current - baseline})"
                    )

        # Built-in non-negative & capacity verification on all registered accounts
        for asset in sorted(self._balances):
            for account, bal in sorted(self._balances[asset].items()):
                if not self._is_negative_allowed(asset, account) and bal < 0:
                    violations.append(
                        f"nonnegative_violation:({asset},{account}): balance={bal} < 0"
                    )
                cap = self._account_capacity(asset, account)
                if cap is not None and bal > cap:
                    violations.append(
                        f"capacity_violation:({asset},{account}): balance={bal} > {cap}"
                    )

        # Declared world invariants
        for inv in invariants or ():
            kind = str(inv.get("kind", "")).lower()
            target = inv.get("target")
            asset = inv.get("asset")
            resource = inv.get("resource")

            raw_include = inv.get("accounts")
            include_accounts: list[str] | None = (
                [str(a) for a in raw_include]
                if isinstance(raw_include, (list, tuple, set, frozenset))
                else None
            )
            raw_exclude = inv.get("exclude_accounts")
            exclude_accounts: set[str] = (
                {str(a) for a in raw_exclude}
                if isinstance(raw_exclude, (list, tuple, set, frozenset))
                else set()
            )

            if kind == "balanced_journal":
                target_asset = str(asset or resource or target or "")
                if target_asset and target_asset not in self._asset_kinds and asset is None and resource:
                    # resource might be an alias/account; only filter entries if it matches a known asset
                    pass
                cursor = self._verified_journal_cursor_by_asset.get(target_asset, 0)
                if cursor > len(self._committed_entries):
                    cursor = 0
                slice_violated = False
                for entry in self._committed_entries[cursor:]:
                    if target_asset and str(entry.asset) != target_asset:
                        continue
                    s = sum(int(leg.delta) for leg in entry.legs)
                    if s != 0:
                        slice_violated = True
                        violations.append(
                            f"balanced_journal_violation: entry={entry.entry_id} "
                            f"asset={entry.asset} sum={s}"
                        )
                if not slice_violated:
                    self._verified_journal_cursor_by_asset[target_asset] = len(
                        self._committed_entries
                    )
                assets_to_check = (
                    [target_asset]
                    if target_asset and target_asset in self._asset_kinds
                    else [
                        a
                        for a, k in sorted(self._asset_kinds.items())
                        if k == "CONSERVED"
                    ]
                )
                for a in assets_to_check:
                    if self._asset_kinds.get(a) == "CONSERVED":
                        cur = self.total_supply(a)
                        base = self._initial_totals.get(a, 0)
                        if cur != base:
                            violations.append(
                                f"balanced_journal_drift:{a}: total={cur} != baseline={base}"
                            )

            elif kind == "nonnegative":
                min_raw = inv.get("min_value", inv.get("min", 0))
                min_val = _require_exact_int(min_raw, "nonnegative.min_value")
                target_str = str(target or "")
                asset_str = str(asset or "")
                resource_str = str(resource or "")
                eff_asset = asset_str or (
                    resource_str if resource_str in self._balances else ""
                )

                if include_accounts is not None:
                    assets = [eff_asset] if eff_asset else sorted(self._balances)
                    for a in assets:
                        for acc in include_accounts:
                            if acc in exclude_accounts:
                                continue
                            bal = self.balance(a, acc)
                            if bal < min_val:
                                violations.append(
                                    f"invariant_nonnegative:({a},{acc}): {bal} < {min_val}"
                                )
                elif eff_asset and target_str and target_str != "*":
                    if target_str not in exclude_accounts:
                        bal = self.balance(eff_asset, target_str)
                        if bal < min_val:
                            violations.append(
                                f"invariant_nonnegative:({eff_asset},{target_str}): {bal} < {min_val}"
                            )
                elif target_str and target_str != "*":
                    matched = False
                    for a in sorted(self._balances):
                        if target_str in self._balances[a]:
                            matched = True
                            if target_str not in exclude_accounts:
                                bal = self._balances[a][target_str]
                                if bal < min_val:
                                    violations.append(
                                        f"invariant_nonnegative:({a},{target_str}): {bal} < {min_val}"
                                    )
                    if not matched and target_str in self._balances:
                        for acc, bal in sorted(self._balances[target_str].items()):
                            if acc in exclude_accounts or self._is_system_account(acc):
                                continue
                            if bal < min_val:
                                violations.append(
                                    f"invariant_nonnegative:({target_str},{acc}): {bal} < {min_val}"
                                )
                else:
                    assets = [eff_asset] if eff_asset else sorted(self._balances)
                    # If resource_str is a named account (not an asset), check that account too
                    if not eff_asset and resource_str:
                        matched_res_acc = False
                        for a in sorted(self._balances):
                            if resource_str in self._balances[a]:
                                matched_res_acc = True
                                if resource_str not in exclude_accounts:
                                    bal = self._balances[a][resource_str]
                                    if bal < min_val:
                                        violations.append(
                                            f"invariant_nonnegative:({a},{resource_str}): {bal} < {min_val}"
                                        )
                        if matched_res_acc:
                            assets = []
                    for a in assets:
                        for acc, bal in sorted(self._balances.get(a, {}).items()):
                            if acc in exclude_accounts:
                                continue
                            if (
                                (not self._is_negative_allowed(a, acc) or min_val > 0)
                                and not self._is_system_account(acc)
                                and bal < min_val
                            ):
                                violations.append(
                                    f"invariant_nonnegative:({a},{acc}): {bal} < {min_val}"
                                )
                            elif (
                                min_val == 0
                                and not self._is_negative_allowed(a, acc)
                                and bal < 0
                            ):
                                violations.append(
                                    f"invariant_nonnegative:({a},{acc}): {bal} < 0"
                                )

            elif kind == "capacity_bound":
                max_val: Any = None
                for key_name in ("max", "max_value", "capacity", "bound"):
                    if inv.get(key_name) is not None:
                        max_val = inv[key_name]
                        break
                if max_val is not None:
                    _require_exact_int(max_val, "capacity_bound.max")
                min_raw = inv.get("min_value", inv.get("min", 0))
                min_val = _require_exact_int(min_raw, "capacity_bound.min_value")

                target_str = str(target or "")
                asset_str = str(asset or "")
                resource_str = str(resource or "")
                eff_asset = asset_str or (
                    resource_str if resource_str in self._balances else ""
                )
                assets = [eff_asset] if eff_asset else sorted(self._balances)
                for a in assets:
                    accs = self._balances.get(a, {})
                    if include_accounts is not None:
                        for acc in include_accounts:
                            if acc in exclude_accounts:
                                continue
                            bal = accs.get(acc, 0)
                            limit = (
                                max_val
                                if max_val is not None
                                else self._account_capacity(a, acc)
                            )
                            if bal < min_val or (limit is not None and bal > limit):
                                violations.append(
                                    f"invariant_capacity_bound:({a},{acc}): "
                                    f"balance={bal} outside [{min_val}, {limit}]"
                                )
                    elif target_str and target_str != "*":
                        if target_str in accs and target_str not in exclude_accounts:
                            bal = accs[target_str]
                            limit = (
                                max_val
                                if max_val is not None
                                else self._account_capacity(a, target_str)
                            )
                            if bal < min_val or (limit is not None and bal > limit):
                                violations.append(
                                    f"invariant_capacity_bound:({a},{target_str}): "
                                    f"balance={bal} outside [{min_val}, {limit}]"
                                )
                    elif not asset_str and resource_str and resource_str in accs and resource_str not in exclude_accounts:
                        bal = accs[resource_str]
                        limit = (
                            max_val
                            if max_val is not None
                            else self._account_capacity(a, resource_str)
                        )
                        if bal < min_val or (limit is not None and bal > limit):
                            violations.append(
                                f"invariant_capacity_bound:({a},{resource_str}): "
                                f"balance={bal} outside [{min_val}, {limit}]"
                            )
                    else:
                        for acc, bal in sorted(accs.items()):
                            if self._is_system_account(acc) or acc in exclude_accounts:
                                continue
                            limit = (
                                max_val
                                if max_val is not None
                                else self._account_capacity(a, acc)
                            )
                            if bal < min_val or (limit is not None and bal > limit):
                                violations.append(
                                    f"invariant_capacity_bound:({a},{acc}): "
                                    f"balance={bal} outside [{min_val}, {limit}]"
                                )

            elif kind == "conserved_total":
                target_asset = str(asset or resource or target or "")
                if target_asset:
                    expected = inv.get("expected", self._initial_totals.get(target_asset, 0))
                    _require_exact_int(expected, "conserved_total.expected")
                    if include_accounts is not None:
                        cur = sum(
                            self.balance(target_asset, acc)
                            for acc in include_accounts
                            if acc not in exclude_accounts
                        )
                    elif exclude_accounts:
                        cur = sum(
                            bal
                            for acc, bal in self._balances.get(target_asset, {}).items()
                            if acc not in exclude_accounts
                        )
                    else:
                        cur = self.total_supply(target_asset)
                    if cur != expected:
                        violations.append(
                            f"invariant_conserved_total:{target_asset}: "
                            f"total={cur} != expected={expected}"
                        )

        return violations

    def clone(self) -> FixedPointLedger:
        """Create an isolated deep copy for zero-interference counterfactual forking."""
        copy = FixedPointLedger()
        copy._asset_kinds = dict(self._asset_kinds)
        copy._asset_capacities = dict(self._asset_capacities)
        copy._balances = {
            asset: dict(accs) for asset, accs in self._balances.items()
        }
        copy._account_configs = dict(self._account_configs)
        copy._initial_totals = dict(self._initial_totals)
        copy._baseline_frozen = self._baseline_frozen
        copy._committed_entries = list(self._committed_entries)
        copy._committed_count = self._committed_count
        copy._verified_journal_cursor_by_asset = dict(
            self._verified_journal_cursor_by_asset
        )
        copy._extra_system_accounts = set(self._extra_system_accounts)
        return copy


__all__ = [
    "SYSTEM_ACCOUNTS",
    "LedgerError",
    "LedgerConservationError",
    "LedgerBoundsError",
    "AccountConfig",
    "FixedPointLedger",
]
