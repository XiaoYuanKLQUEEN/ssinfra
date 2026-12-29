"""K13: Exact Integer Balance-Sheet, Production/R&D & Fiscal Kernel (`std.finance.balance_sheet@1`).

Pure, permutation-invariant, exact integer basis-point accounting & transformation kernel
supporting 3 orthogonal modes:
1. `"contract_accrual"`:
   Settles active `deposit`, `loan`, and policy-rate-sensitive `mortgage` contracts using
   exact integer basis-point arithmetic & integer annuity math (zero floats!), handles
   borrower insolvency rollover cleanly without violating non-negativity, collects PIT/CIT
   into `@tax_pool`, optionally enforces household safety-net floors from `@treasury`,
   and records crisp `period_profit` / `debt_total` / `deposit_total` agent attributes.
2. `"production_rnd"`:
   Applies periodic exogenous productivity growth, R&D investment (cooldown + productivity
   lift + `beta`-weighted employee bonus redistribution via Hamilton apportionment),
   score-ordered layoffs (lowest `score_field` laid off first!), exact payroll transfers,
   and conserved inventory minting (`@production_mint` -> firm).
3. `"fiscal_transfer"`:
   Applies policy rate updates & central-bank liquidity injection (`@treasury` <-> banks),
   collects `@tax_pool`, scales by `redistribution_bp` (using `@treasury` backstop when
   > 10000 bp), distributes via exact Hamilton integer apportionment across weighted role
   groups (e.g., 85% HH [2:1 NLF:LF] / 15% Firm by `scale_level`), and enforces optional
   per-role `safety_net_floor` top-ups from `@treasury`.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

from societyir.experiment.random_streams import AddressedRNG
from societyir.kernels.protocol import (
    FrozenView,
    ResourceEnvelope,
    assert_int,
    hamilton_allocate,
)
from societyir.schema.types import (
    Certificate,
    Fact,
    Intent,
    JournalEntry,
    JournalLeg,
    KernelProperties,
    Mutation,
    Outcome,
    ResolutionPlan,
    StalenessClass,
)

__all__ = ["BalanceSheetKernel"]

_VALID_MODES = frozenset({"contract_accrual", "production_rnd", "fiscal_transfer"})


def _ceil_div(a: int, b: int) -> int:
    if b <= 0:
        raise ValueError(f"ceil_div requires positive divisor, got {b}")
    return -(-a // b)


def _integer_annuity_payment(
    principal: int,
    annual_rate_bp: int,
    periods_left: int,
    periods_per_year: int,
) -> int:
    """Exact integer monthly annuity payment with zero floating-point arithmetic."""
    if principal <= 0 or periods_left <= 0:
        return 0
    denom_unit = 10_000 * periods_per_year
    if periods_left == 1:
        return principal + (principal * annual_rate_bp) // denom_unit
    if annual_rate_bp <= 0:
        return _ceil_div(principal, periods_left)
    num_pow = (denom_unit + annual_rate_bp) ** periods_left
    den_pow = denom_unit ** periods_left
    denom = denom_unit * (num_pow - den_pow)
    if denom <= 0:
        return _ceil_div(principal, periods_left)
    return (principal * annual_rate_bp * num_pow) // denom


def _as_role_set(val: Any, default: Sequence[str] = ()) -> frozenset[str]:
    if isinstance(val, str) and val:
        return frozenset({val})
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        return frozenset(str(x) for x in val if x)
    return frozenset(default)


def _safe_int_attr(attrs: Mapping[str, Any], key: str, default: int = 0) -> int:
    val = attrs.get(key, default)
    if isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val
    return default


class BalanceSheetKernel:
    """K13: Exact integer balance-sheet, production/R&D & fiscal kernel (`std.finance.balance_sheet@1`)."""

    KERNEL_ID = "std.finance.balance_sheet@1"

    def properties(self) -> KernelProperties:
        return KernelProperties(
            kernel_id=self.KERNEL_ID,
            input_semantics="multiset",
            deterministic=True,
            permutation_invariant=True,
            partitionable_by=(),
            resource_scope=("ledger.cash", "ledger.goods", "matching.contracts"),
            staleness_class=StalenessClass.STRICT_LOGICAL_BATCH,
            complexity="O(C + N log N)",
            tie_break="canonical_id_then_addressed_blake2b",
        )

    def resolve(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        mode = str(params.get("mode", "contract_accrual")).lower()
        if mode not in _VALID_MODES:
            raise ValueError(
                f"Unsupported BalanceSheetKernel mode={mode!r}; expected one of {sorted(_VALID_MODES)}"
            )
        if mode == "contract_accrual":
            return self._resolve_contract_accrual(view, intents, resources, params, rng)
        if mode == "production_rnd":
            return self._resolve_production_rnd(view, intents, resources, params, rng)
        return self._resolve_fiscal_transfer(view, intents, resources, params, rng)

    # ------------------------------------------------------------------
    # Mode 1: contract_accrual (deposits, loans, mortgages, PIT/CIT, safety-net)
    # ------------------------------------------------------------------

    def _resolve_contract_accrual(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        cash_asset = str(params.get("cash_asset", "cash"))
        tax_account = str(params.get("tax_account", "@tax_pool"))
        treasury_account = str(params.get("treasury_account", "@treasury"))
        periods_per_year = max(1, assert_int(params.get("periods_per_year", 12), "periods_per_year"))
        pit_bp = assert_int(params.get("pit_bp", 1000), "pit_bp")
        cit_bp = assert_int(params.get("cit_bp", 2500), "cit_bp")
        hh_roles = _as_role_set(params.get("hh_roles"), ("hh_lf", "hh_nlf", "household"))
        firm_roles = _as_role_set(params.get("firm_roles"), ("firm_nec", "firm_lux", "firm"))
        mortgage_rate_key = str(params.get("mortgage_rate_key", "mortgage_rate_bp"))
        floating_loan_rate_key = params.get("floating_loan_rate_key")
        deposit_rate_key = params.get("deposit_rate_key")
        rollover_on_shortfall = bool(params.get("rollover_on_shortfall", True))
        reset_period_flows = bool(params.get("reset_period_flows", True))
        safety_net_floor = params.get("safety_net_floor", {}) or {}
        if isinstance(safety_net_floor, int) and not isinstance(safety_net_floor, bool):
            floor_by_role: dict[str, int] = {r: safety_net_floor for r in hh_roles}
        elif isinstance(safety_net_floor, Mapping):
            floor_by_role = {str(k): int(v) for k, v in safety_net_floor.items() if isinstance(v, int) and not isinstance(v, bool)}
        else:
            floor_by_role = {}

        denom_unit = 10_000 * periods_per_year
        avail_cash: dict[str, int] = {}

        def _get_cash(aid: str) -> int:
            if aid not in avail_cash:
                avail_cash[aid] = max(0, view.balance_of(aid, cash_asset, 0))
            return avail_cash[aid]

        def _transfer(src: str, dst: str, amt: int, deltas: dict[str, int], *, allow_neg_src: bool = False) -> int:
            if amt <= 0 or src == dst:
                return 0
            if not allow_neg_src:
                actual = min(amt, _get_cash(src))
                if actual <= 0:
                    return 0
                avail_cash[src] = _get_cash(src) - actual
            else:
                actual = amt
            if not dst.startswith("@"):
                avail_cash[dst] = _get_cash(dst) + actual
            deltas[src] -= actual
            deltas[dst] += actual
            return actual

        cash_deltas: dict[str, int] = defaultdict(int)
        mutations: list[Mutation] = []
        debt_total: dict[str, int] = defaultdict(int)
        deposit_total: dict[str, int] = defaultdict(int)
        interest_paid_by_agent: dict[str, int] = defaultdict(int)
        interest_earned_by_agent: dict[str, int] = defaultdict(int)
        mortgage_paid_by_agent: dict[str, int] = defaultdict(int)
        tax_paid_by_agent: dict[str, int] = defaultdict(int)
        firm_interest_cost: dict[str, int] = defaultdict(int)
        rollover_count = 0
        settled_contracts = 0
        total_pit = 0
        total_cit = 0
        total_safety_net = 0
        total_deposit_int = 0
        total_loan_service = 0
        total_mortgage_service = 0

        cur_mortgage_rate = view.public_state.get(mortgage_rate_key)
        raw_contracts = view.extra.get("contract", {}) if isinstance(view.extra.get("contract"), Mapping) else {}
        contracts: dict[str, Any] = dict(raw_contracts)

        # Optional deterministic genesis contract bootstrap from agent attributes (pure JSON!)
        if bool(params.get("bootstrap_from_attrs", False)) and not bool(view.public_state.get("contracts_bootstrapped", False)):
            default_bank = sorted(
                aid for aid, a in view.agent_attrs.items() if str(a.get("role", "")) in ("bank", "commercial_bank")
            )
            lender_fallback = default_bank[0] if default_bank else treasury_account
            for idx_a, aid in enumerate(sorted(view.agent_attrs.keys())):
                attrs = view.agent_attrs[aid]
                bank_pick = default_bank[idx_a % len(default_bank)] if default_bank else lender_fallback
                m_prin = _safe_int_attr(attrs, "initial_mortgage_principal", 0)
                if m_prin > 0:
                    mcid = f"mort:init:{aid}"
                    if mcid not in contracts:
                        m_obj = {
                            "contract_id": mcid,
                            "kind": "mortgage",
                            "lender_id": bank_pick,
                            "borrower_id": aid,
                            "principal": m_prin,
                            "remaining_principal": m_prin,
                            "rate_bp": _safe_int_attr(attrs, "initial_mortgage_rate_bp", int(cur_mortgage_rate or 530)),
                            "term_ticks": max(1, _safe_int_attr(attrs, "initial_mortgage_ticks", 24)),
                            "remaining_ticks": max(1, _safe_int_attr(attrs, "initial_mortgage_ticks", 24)),
                            "origin_tick": view.tick,
                            "active": True,
                        }
                        contracts[mcid] = m_obj
                        mutations.append(Mutation(op="Insert", target_kind="contract", target_id=mcid, value=m_obj))
                d_prin = _safe_int_attr(attrs, "initial_deposit_principal", 0)
                if d_prin > 0:
                    dcid = f"dep:{bank_pick}:{aid}"
                    if dcid not in contracts:
                        d_obj = {
                            "contract_id": dcid,
                            "kind": "deposit",
                            "bank_id": bank_pick,
                            "depositor_id": aid,
                            "principal": d_prin,
                            "rate_bp": _safe_int_attr(attrs, "initial_deposit_rate_bp", 235),
                            "origin_tick": view.tick,
                            "active": True,
                        }
                        contracts[dcid] = d_obj
                        mutations.append(Mutation(op="Insert", target_kind="contract", target_id=dcid, value=d_obj))
                l_prin = _safe_int_attr(attrs, "initial_loan_principal", 0)
                if l_prin > 0:
                    lcid = f"loan:init:{aid}"
                    if lcid not in contracts:
                        l_obj = {
                            "contract_id": lcid,
                            "kind": "loan",
                            "lender_id": bank_pick,
                            "borrower_id": aid,
                            "principal": l_prin,
                            "remaining_principal": l_prin,
                            "rate_bp": _safe_int_attr(attrs, "initial_loan_rate_bp", 510),
                            "term_ticks": max(1, _safe_int_attr(attrs, "initial_loan_ticks", 12)),
                            "remaining_ticks": max(1, _safe_int_attr(attrs, "initial_loan_ticks", 12)),
                            "origin_tick": view.tick,
                            "active": True,
                        }
                        contracts[lcid] = l_obj
                        mutations.append(Mutation(op="Insert", target_kind="contract", target_id=lcid, value=l_obj))
            mutations.append(Mutation(op="Patch", target_kind="public", target_id="macro", field="contracts_bootstrapped", value=True))

        for cid in sorted(contracts.keys()):
            raw_c = contracts[cid]
            if not isinstance(raw_c, Mapping) or not raw_c.get("active", True):
                continue
            ckind = str(raw_c.get("kind", "")).lower()
            if ckind == "deposit":
                bank_id = str(raw_c.get("bank_id", ""))
                dep_id = str(raw_c.get("depositor_id", ""))
                principal = max(0, _safe_int_attr(raw_c, "principal", 0))
                if not bank_id or not dep_id or principal <= 0:
                    continue
                eff_rate = (
                    int(view.public_state[deposit_rate_key])
                    if deposit_rate_key and isinstance(view.public_state.get(deposit_rate_key), int)
                    else max(0, _safe_int_attr(raw_c, "rate_bp", 0))
                )
                due_int = (principal * eff_rate) // denom_unit
                paid = _transfer(bank_id, dep_id, due_int, cash_deltas)
                total_deposit_int += paid
                interest_earned_by_agent[dep_id] += paid
                interest_paid_by_agent[bank_id] += paid
                deposit_total[dep_id] += principal
                settled_contracts += 1

            elif ckind == "loan":
                lender_id = str(raw_c.get("lender_id", ""))
                borrower_id = str(raw_c.get("borrower_id", ""))
                rem_p = max(0, _safe_int_attr(raw_c, "remaining_principal", _safe_int_attr(raw_c, "principal", 0)))
                rem_t = max(1, _safe_int_attr(raw_c, "remaining_ticks", 1))
                if not lender_id or not borrower_id or rem_p <= 0:
                    continue
                eff_rate = (
                    int(view.public_state[floating_loan_rate_key])
                    if floating_loan_rate_key and isinstance(view.public_state.get(floating_loan_rate_key), int)
                    else max(0, _safe_int_attr(raw_c, "rate_bp", 0))
                )
                due_int = (rem_p * eff_rate) // denom_unit
                due_amort = rem_p if rem_t <= 1 else _ceil_div(rem_p, rem_t)
                b_cash = _get_cash(borrower_id)
                int_paid = _transfer(borrower_id, lender_id, min(due_int, b_cash), cash_deltas)
                amort_paid = _transfer(borrower_id, lender_id, min(due_amort, _get_cash(borrower_id)), cash_deltas)
                unpaid_int = due_int - int_paid
                total_loan_service += int_paid + amort_paid
                interest_paid_by_agent[borrower_id] += int_paid
                interest_earned_by_agent[lender_id] += int_paid
                firm_interest_cost[borrower_id] += int_paid

                new_p = max(0, rem_p - amort_paid)
                new_t = rem_t - 1
                if unpaid_int > 0 and rollover_on_shortfall:
                    new_p += unpaid_int
                    new_t = max(1, new_t)
                    rollover_count += 1
                elif new_p > 0 and new_t <= 0 and rollover_on_shortfall:
                    new_t = 1
                    rollover_count += 1

                if new_p <= 0:
                    mutations.append(Mutation(op="Retire", target_kind="contract", target_id=cid))
                else:
                    updated_c = dict(raw_c)
                    updated_c["remaining_principal"] = new_p
                    updated_c["remaining_ticks"] = max(1, new_t)
                    updated_c["rate_bp"] = eff_rate
                    mutations.append(Mutation(op="Patch", target_kind="contract", target_id=cid, value=updated_c))
                    debt_total[borrower_id] += new_p
                settled_contracts += 1

            elif ckind == "mortgage":
                lender_id = str(raw_c.get("lender_id", treasury_account))
                borrower_id = str(raw_c.get("borrower_id", ""))
                rem_p = max(0, _safe_int_attr(raw_c, "remaining_principal", _safe_int_attr(raw_c, "principal", 0)))
                rem_t = max(1, _safe_int_attr(raw_c, "remaining_ticks", 1))
                if not borrower_id or rem_p <= 0:
                    continue
                eff_rate = (
                    int(cur_mortgage_rate)
                    if isinstance(cur_mortgage_rate, int) and not isinstance(cur_mortgage_rate, bool)
                    else max(0, _safe_int_attr(raw_c, "rate_bp", 0))
                )
                due_int = (rem_p * eff_rate) // denom_unit
                sched_pmt = _integer_annuity_payment(rem_p, eff_rate, rem_t, periods_per_year)
                due_amort = min(rem_p, max(0, sched_pmt - due_int)) if rem_t > 1 else rem_p
                int_paid = _transfer(borrower_id, lender_id, min(due_int, _get_cash(borrower_id)), cash_deltas)
                amort_paid = _transfer(borrower_id, lender_id, min(due_amort, _get_cash(borrower_id)), cash_deltas)
                unpaid_int = due_int - int_paid
                total_mortgage_service += int_paid + amort_paid
                interest_paid_by_agent[borrower_id] += int_paid
                mortgage_paid_by_agent[borrower_id] += int_paid + amort_paid
                if not lender_id.startswith("@"):
                    interest_earned_by_agent[lender_id] += int_paid

                new_p = max(0, rem_p - amort_paid)
                new_t = rem_t - 1
                if unpaid_int > 0 and rollover_on_shortfall:
                    new_p += unpaid_int
                    new_t = max(1, new_t)
                    rollover_count += 1
                elif new_p > 0 and new_t <= 0 and rollover_on_shortfall:
                    new_t = 1
                    rollover_count += 1

                if new_p <= 0:
                    mutations.append(Mutation(op="Retire", target_kind="contract", target_id=cid))
                else:
                    updated_c = dict(raw_c)
                    updated_c["remaining_principal"] = new_p
                    updated_c["remaining_ticks"] = max(1, new_t)
                    updated_c["rate_bp"] = eff_rate
                    mutations.append(Mutation(op="Patch", target_kind="contract", target_id=cid, value=updated_c))
                    debt_total[borrower_id] += new_p
                settled_contracts += 1

        # PIT (households) & CIT (firms) + safety-net floor.
        for aid in sorted(view.agent_attrs.keys()):
            attrs = view.agent_attrs[aid]
            role = str(attrs.get("role", ""))
            if role in hh_roles:
                income = max(0, _safe_int_attr(attrs, "period_income", 0))
                tax_due = (income * pit_bp) // 10_000 if pit_bp > 0 else 0
                paid_tax = _transfer(aid, tax_account, tax_due, cash_deltas)
                total_pit += paid_tax
                tax_paid_by_agent[aid] += paid_tax
                if role in floor_by_role:
                    floor_val = floor_by_role[role]
                    cur_c = _get_cash(aid)
                    if cur_c < floor_val:
                        topup = floor_val - cur_c
                        _transfer(treasury_account, aid, topup, cash_deltas, allow_neg_src=True)
                        total_safety_net += topup
                if reset_period_flows:
                    mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="last_period_income", value=income))
                    mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="period_income", value=0))
                    mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="last_period_spending", value=_safe_int_attr(attrs, "period_spending", 0)))
                    mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="period_spending", value=0))
                mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="debt_total", value=debt_total.get(aid, 0)))
                mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="deposit_total", value=deposit_total.get(aid, 0)))
                mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="last_interest_paid", value=interest_paid_by_agent.get(aid, 0)))
                mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="last_interest_earned", value=interest_earned_by_agent.get(aid, 0)))
                mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="mortgage_payment_last", value=mortgage_paid_by_agent.get(aid, 0)))
                mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="last_tax_paid", value=tax_paid_by_agent.get(aid, 0)))
            elif role in firm_roles:
                rev = _safe_int_attr(attrs, "period_revenue", 0)
                cost = _safe_int_attr(attrs, "period_cost", 0) + firm_interest_cost.get(aid, 0)
                profit = rev - cost
                cit_due = (profit * cit_bp) // 10_000 if (profit > 0 and cit_bp > 0) else 0
                paid_cit = _transfer(aid, tax_account, cit_due, cash_deltas)
                total_cit += paid_cit
                tax_paid_by_agent[aid] += paid_cit
                profit_rate_bp = (profit * 10_000) // max(1, cost) if cost > 0 else (profit * 10_000 if profit != 0 else 0)
                mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="period_profit", value=profit - paid_cit))
                mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="profit_rate_bp", value=profit_rate_bp))
                mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="debt_total", value=debt_total.get(aid, 0)))
                mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="last_tax_paid", value=tax_paid_by_agent.get(aid, 0)))
                if reset_period_flows:
                    mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="last_period_revenue", value=rev))
                    mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="last_period_cost", value=cost))
                    mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="period_revenue", value=0))
                    mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="period_cost", value=0))
            else:
                if aid in interest_earned_by_agent or aid in interest_paid_by_agent:
                    mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="last_interest_paid", value=interest_paid_by_agent.get(aid, 0)))
                    mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="last_interest_earned", value=interest_earned_by_agent.get(aid, 0)))

        # Store cumulative tax collected metric
        tax_pool_avail = max(0, view.balance_of(tax_account, cash_asset, 0) + cash_deltas.get(tax_account, 0))
        mutations.extend(
            (
                Mutation(op="Patch", target_kind="public", target_id="macro", field="tax_collected_last", value=total_pit + total_cit),
                Mutation(op="Patch", target_kind="public", target_id="macro", field="tax_pool_balance", value=tax_pool_avail),
                Mutation(op="Patch", target_kind="public", target_id="macro", field="pit_collected_last", value=total_pit),
                Mutation(op="Patch", target_kind="public", target_id="macro", field="cit_collected_last", value=total_cit),
                Mutation(op="Patch", target_kind="public", target_id="macro", field="deposit_interest_last", value=total_deposit_int),
                Mutation(op="Patch", target_kind="public", target_id="macro", field="loan_service_last", value=total_loan_service),
                Mutation(op="Patch", target_kind="public", target_id="macro", field="mortgage_service_last", value=total_mortgage_service),
                Mutation(op="Patch", target_kind="public", target_id="macro", field="safety_net_last", value=total_safety_net),
                Mutation(op="Patch", target_kind="public", target_id="macro", field="rollovers_last", value=rollover_count),
            )
        )

        postings: list[JournalEntry] = []
        cash_legs = tuple(JournalLeg(account=a, delta=d) for a, d in sorted(cash_deltas.items()) if d != 0)
        if cash_legs:
            postings.append(
                JournalEntry(
                    entry_id=f"k13:{view.tick}:accrual:cash",
                    asset=cash_asset,
                    legs=cash_legs,
                    memo="balance_sheet:contract_accrual",
                    institution_id=self.KERNEL_ID,
                )
            )

        outcomes = tuple(
            Outcome(
                intent_id=it.intent_id,
                agent_id=it.agent_id,
                status="SETTLED",
                filled_qty=1,
                details={"mode": "contract_accrual"},
            )
            for it in sorted(intents, key=lambda x: x.intent_id)
        )
        cash_sum = sum(cash_deltas.values())
        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=(cash_sum == 0 and len(outcomes) == len(intents)),
            summary={
                "mode": "contract_accrual",
                "settled_contracts": settled_contracts,
                "rollover_count": rollover_count,
                "total_pit": total_pit,
                "total_cit": total_cit,
                "total_safety_net": total_safety_net,
                "sum_cash_deltas": cash_sum,
            },
            checks=("sum_cash_deltas_zero", "every_intent_has_outcome") if cash_sum == 0 else (),
        )
        facts = (
            Fact(
                fact_id=f"k13:{view.tick}:accrual",
                schema="balance_sheet.contract_accrual",
                payload={
                    "settled_contracts": settled_contracts,
                    "total_pit": total_pit,
                    "total_cit": total_cit,
                    "deposit_interest": total_deposit_int,
                    "loan_service": total_loan_service,
                    "mortgage_service": total_mortgage_service,
                    "rollovers": rollover_count,
                },
                logical_time=(view.tick, 0, 0),
            ),
        )
        return ResolutionPlan(
            outcomes=outcomes,
            mutations=tuple(mutations),
            postings=tuple(postings),
            events=(),
            facts=facts,
            certificate=cert,
        )

    # ------------------------------------------------------------------
    # Mode 2: production_rnd (exog growth, R&D, layoffs, payroll, inventory mint)
    # ------------------------------------------------------------------

    def _resolve_production_rnd(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        cash_asset = str(params.get("cash_asset", "cash"))
        mint_account = str(params.get("mint_account", "@production_mint"))
        rnd_sink_account = str(params.get("rnd_sink_account", "@sink"))
        firm_roles = _as_role_set(params.get("firm_roles"), ("firm_nec", "firm_lux", "firm"))
        ppw_scale = max(1, assert_int(params.get("ppw_scale", 10_000), "ppw_scale"))
        exog_growth_interval = assert_int(params.get("exog_growth_interval", 6), "exog_growth_interval")
        exog_growth_bp = assert_int(params.get("exog_growth_bp", 100), "exog_growth_bp")
        rnd_cooldown_ticks = assert_int(params.get("rnd_cooldown_ticks", 3), "rnd_cooldown_ticks")
        rnd_growth_bp = assert_int(params.get("rnd_growth_bp", 200), "rnd_growth_bp")
        rnd_cost_default = max(0, assert_int(params.get("rnd_cost", 5_000), "rnd_cost"))
        layoff_score_field = str(params.get("layoff_score_field", "beta_bp"))
        bonus_weight_field = str(params.get("bonus_weight_field", "beta_bp"))
        default_goods_asset = str(params.get("goods_asset", "goods_necessity"))

        ordered_intents = sorted(intents, key=lambda it: it.intent_id)
        intent_by_agent: dict[str, Intent] = {it.agent_id: it for it in ordered_intents}

        avail_cash: dict[str, int] = {}

        def _get_cash(aid: str) -> int:
            if aid not in avail_cash:
                avail_cash[aid] = max(0, view.balance_of(aid, cash_asset, 0))
            return avail_cash[aid]

        cash_deltas: dict[str, int] = defaultdict(int)
        goods_deltas: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        mutations: list[Mutation] = []

        # Collect active employment contracts grouped by employer.
        contracts = view.extra.get("contract", {}) if isinstance(view.extra.get("contract"), Mapping) else {}
        emp_by_firm: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
        for cid in sorted(contracts.keys()):
            raw_c = contracts[cid]
            if isinstance(raw_c, Mapping) and raw_c.get("active", True) and str(raw_c.get("kind", "")).lower() == "employment":
                eid = str(raw_c.get("employer_id", ""))
                if eid:
                    emp_by_firm[eid].append((cid, dict(raw_c)))

        total_output_by_asset: dict[str, int] = defaultdict(int)
        total_wage_bill = 0
        total_rnd_spend = 0
        total_layoffs = 0
        rnd_firms_count = 0

        for aid in sorted(view.agent_attrs.keys()):
            attrs = view.agent_attrs[aid]
            if str(attrs.get("role", "")) not in firm_roles:
                continue
            intent = intent_by_agent.get(aid)
            payload = intent.payload if intent is not None else {}
            ga = str(payload.get("goods_asset", attrs.get("goods_asset", default_goods_asset)))
            ppw_scaled = max(0, _safe_int_attr(attrs, "ppw_scaled", ppw_scale))
            last_rnd_tick = _safe_int_attr(attrs, "last_rnd_tick", -999)

            # 1. Exogenous periodic productivity growth (+1% every 6 ticks)
            if exog_growth_interval > 0 and view.tick > 0 and (view.tick % exog_growth_interval == 0):
                ppw_scaled = (ppw_scaled * (10_000 + exog_growth_bp)) // 10_000

            # 2. Score-ordered layoffs (lowest beta_bp laid off first!)
            workers = emp_by_firm.get(aid, [])
            target_hc = payload.get("target_headcount", attrs.get("target_headcount"))
            if isinstance(target_hc, int) and not isinstance(target_hc, bool) and target_hc >= 0 and len(workers) > target_hc:
                ranked = []
                for cid, cdict in workers:
                    wid = str(cdict.get("employee_id", cdict.get("worker_id", "")))
                    w_attrs = view.agent_attrs.get(wid, {})
                    score = _safe_int_attr(w_attrs, layoff_score_field, 0)
                    tie = rng.u64("k13_layoff_tie", view.tick, aid, wid, cid)
                    ranked.append((score, tie, wid, cid, cdict))
                ranked.sort()
                to_fire = len(workers) - target_hc
                kept: list[tuple[str, dict[str, Any]]] = []
                for idx, (_, _, wid, cid, cdict) in enumerate(ranked):
                    if idx < to_fire:
                        mutations.append(Mutation(op="Retire", target_kind="contract", target_id=cid))
                        mutations.append(Mutation(op="Patch", target_kind="agent", target_id=wid, field="employed", value=False))
                        mutations.append(Mutation(op="Patch", target_kind="agent", target_id=wid, field="employer_id", value=""))
                        total_layoffs += 1
                    else:
                        kept.append((cid, cdict))
                workers = kept

            # 3. R&D investment (cooldown + productivity lift + beta-weighted employee bonus)
            do_rnd = bool(payload.get("rnd_invest", False)) or str(payload.get("action", "")).lower() == "rnd"
            rnd_cost = int(payload.get("rnd_cost", attrs.get("rnd_cost", rnd_cost_default)))
            if do_rnd and rnd_cost > 0 and (view.tick - last_rnd_tick >= rnd_cooldown_ticks) and _get_cash(aid) >= rnd_cost:
                avail_cash[aid] = _get_cash(aid) - rnd_cost
                cash_deltas[aid] -= rnd_cost
                total_rnd_spend += rnd_cost
                rnd_firms_count += 1
                ppw_scaled = (ppw_scaled * (10_000 + rnd_growth_bp)) // 10_000
                mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="last_rnd_tick", value=view.tick))
                if workers:
                    w_items = []
                    for _, cdict in workers:
                        wid = str(cdict.get("employee_id", cdict.get("worker_id", "")))
                        w_val = max(1, _safe_int_attr(view.agent_attrs.get(wid, {}), bonus_weight_field, 10_000))
                        w_items.append((wid, w_val, rnd_cost))
                    alloc = hamilton_allocate(rnd_cost, w_items, rng, "k13_rnd_bonus", view.tick, aid)
                    for wid, bonus in sorted(alloc.items()):
                        if bonus > 0:
                            avail_cash[wid] = _get_cash(wid) + bonus
                            cash_deltas[wid] += bonus
                            prev_inc = _safe_int_attr(view.agent_attrs.get(wid, {}), "period_income", 0)
                            mutations.append(Mutation(op="Patch", target_kind="agent", target_id=wid, field="period_income", value=prev_inc + bonus))
                else:
                    cash_deltas[rnd_sink_account] += rnd_cost

            # 4. Payroll transfers for active workers
            firm_wage_bill = 0
            for _, cdict in sorted(workers, key=lambda pair: pair[0]):
                wid = str(cdict.get("employee_id", cdict.get("worker_id", "")))
                wage = max(0, _safe_int_attr(cdict, "wage", 0))
                paid = min(wage, _get_cash(aid))
                if paid > 0:
                    avail_cash[aid] = _get_cash(aid) - paid
                    avail_cash[wid] = _get_cash(wid) + paid
                    cash_deltas[aid] -= paid
                    cash_deltas[wid] += paid
                    firm_wage_bill += paid
                    total_wage_bill += paid
                    prev_inc = _safe_int_attr(view.agent_attrs.get(wid, {}), "period_income", 0)
                    mutations.append(Mutation(op="Patch", target_kind="agent", target_id=wid, field="period_income", value=prev_inc + paid))

            prev_cost = _safe_int_attr(attrs, "period_cost", 0)
            actual_rnd_cost = rnd_cost if any(m.target_id == aid and m.field == "last_rnd_tick" for m in mutations) else 0
            mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="period_cost", value=prev_cost + firm_wage_bill + actual_rnd_cost))
            mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="ppw_scaled", value=ppw_scaled))
            mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="headcount", value=len(workers)))

            # 5. Linear inventory production: @production_mint -> firm
            output = (len(workers) * ppw_scaled) // ppw_scale
            if output > 0:
                goods_deltas[ga][mint_account] -= output
                goods_deltas[ga][aid] += output
                total_output_by_asset[ga] += output
            mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="last_output", value=output))

            # Optional posted goods price update if firm intent supplies one
            if "posted_price" in payload and isinstance(payload["posted_price"], int) and not isinstance(payload["posted_price"], bool) and payload["posted_price"] > 0:
                mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="posted_price", value=payload["posted_price"]))

        for ga in sorted(total_output_by_asset.keys()):
            mutations.append(Mutation(op="Patch", target_kind="public", target_id="macro", field=f"total_output:{ga}", value=total_output_by_asset[ga]))
        mutations.extend(
            (
                Mutation(op="Patch", target_kind="public", target_id="macro", field="total_wage_bill", value=total_wage_bill),
                Mutation(op="Patch", target_kind="public", target_id="macro", field="total_rnd_spend", value=total_rnd_spend),
                Mutation(op="Patch", target_kind="public", target_id="macro", field="total_layoffs", value=total_layoffs),
                Mutation(op="Patch", target_kind="public", target_id="macro", field="rnd_firms_count", value=rnd_firms_count),
            )
        )

        postings: list[JournalEntry] = []
        cash_legs = tuple(JournalLeg(account=a, delta=d) for a, d in sorted(cash_deltas.items()) if d != 0)
        if cash_legs:
            postings.append(
                JournalEntry(
                    entry_id=f"k13:{view.tick}:prod_rnd:cash",
                    asset=cash_asset,
                    legs=cash_legs,
                    memo="balance_sheet:production_rnd:payroll_rnd",
                    institution_id=self.KERNEL_ID,
                )
            )
        for ga in sorted(goods_deltas.keys()):
            g_legs = tuple(JournalLeg(account=a, delta=d) for a, d in sorted(goods_deltas[ga].items()) if d != 0)
            if g_legs:
                postings.append(
                    JournalEntry(
                        entry_id=f"k13:{view.tick}:prod_rnd:{ga}",
                        asset=ga,
                        legs=g_legs,
                        memo=f"balance_sheet:production_mint:{ga}",
                        institution_id=self.KERNEL_ID,
                    )
                )

        outcomes = tuple(
            Outcome(
                intent_id=it.intent_id,
                agent_id=it.agent_id,
                status="EXECUTED",
                filled_qty=1,
                details={"mode": "production_rnd"},
            )
            for it in ordered_intents
        )
        cash_sum = sum(cash_deltas.values())
        goods_ok = all(sum(m.values()) == 0 for m in goods_deltas.values())
        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=(cash_sum == 0 and goods_ok and len(outcomes) == len(intents)),
            summary={
                "mode": "production_rnd",
                "total_output_by_asset": dict(total_output_by_asset),
                "total_wage_bill": total_wage_bill,
                "total_rnd_spend": total_rnd_spend,
                "total_layoffs": total_layoffs,
                "rnd_firms_count": rnd_firms_count,
                "sum_cash_deltas": cash_sum,
            },
            checks=("sum_cash_deltas_zero", "sum_goods_deltas_zero", "every_intent_has_outcome")
            if (cash_sum == 0 and goods_ok)
            else (),
        )
        facts = (
            Fact(
                fact_id=f"k13:{view.tick}:prod_rnd",
                schema="balance_sheet.production_rnd",
                payload={
                    "total_output_by_asset": dict(total_output_by_asset),
                    "total_wage_bill": total_wage_bill,
                    "total_rnd_spend": total_rnd_spend,
                    "total_layoffs": total_layoffs,
                },
                logical_time=(view.tick, 0, 0),
            ),
        )
        return ResolutionPlan(
            outcomes=outcomes,
            mutations=tuple(mutations),
            postings=tuple(postings),
            events=(),
            facts=facts,
            certificate=cert,
        )

    # ------------------------------------------------------------------
    # Mode 3: fiscal_transfer (CB liquidity + rate policy + Gov Hamilton redistribution)
    # ------------------------------------------------------------------

    def _resolve_fiscal_transfer(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        cash_asset = str(params.get("cash_asset", "cash"))
        tax_account = str(params.get("tax_account", "@tax_pool"))
        treasury_account = str(params.get("treasury_account", "@treasury"))
        cb_roles = _as_role_set(params.get("cb_roles"), ("central_bank", "cb"))
        gov_roles = _as_role_set(params.get("gov_roles"), ("government", "gov"))
        bank_roles = _as_role_set(params.get("bank_roles"), ("bank", "commercial_bank"))
        hh_roles = _as_role_set(params.get("hh_roles"), ("hh_lf", "hh_nlf", "household"))
        firm_roles = _as_role_set(params.get("firm_roles"), ("firm_nec", "firm_lux", "firm"))

        redistribution_bp = assert_int(params.get("redistribution_bp", 10_500), "redistribution_bp")
        liquidity_bp = assert_int(params.get("liquidity_bp", 0), "liquidity_bp")
        hh_share_bp = assert_int(params.get("hh_share_bp", 8_500), "hh_share_bp")
        hh_role_weights_raw = params.get("hh_role_weights", {"hh_nlf": 2, "hh_lf": 1})
        hh_role_weights = {str(k): max(1, int(v)) for k, v in hh_role_weights_raw.items()}
        firm_weight_field = str(params.get("firm_weight_field", "scale_level"))
        base_transfer_pool = max(0, assert_int(params.get("base_transfer_pool", 0), "base_transfer_pool"))
        safety_net_floor = params.get("safety_net_floor", {}) or {}
        if isinstance(safety_net_floor, int) and not isinstance(safety_net_floor, bool):
            floor_by_role: dict[str, int] = {r: safety_net_floor for r in hh_roles}
        elif isinstance(safety_net_floor, Mapping):
            floor_by_role = {str(k): int(v) for k, v in safety_net_floor.items() if isinstance(v, int) and not isinstance(v, bool)}
        else:
            floor_by_role = {}

        ordered_intents = sorted(intents, key=lambda it: it.intent_id)
        mutations: list[Mutation] = []

        # Allow CB & Gov intents to supply policy parameters cleanly (clamped by Phase 3!).
        eff_policy_rate = view.public_state.get("policy_rate_bp")
        eff_mortgage_rate = view.public_state.get("mortgage_rate_bp")
        eff_loan_rate = view.public_state.get("loan_rate_bp")
        eff_deposit_rate = view.public_state.get("deposit_rate_bp")
        for it in ordered_intents:
            role = str(view.agent_attrs.get(it.agent_id, {}).get("role", ""))
            p = it.payload
            if role in cb_roles or it.intent_type == "cb_policy":
                if isinstance(p.get("liquidity_bp"), int) and not isinstance(p["liquidity_bp"], bool):
                    liquidity_bp = p["liquidity_bp"]
                if isinstance(p.get("policy_rate_bp"), int) and not isinstance(p["policy_rate_bp"], bool):
                    eff_policy_rate = p["policy_rate_bp"]
                if isinstance(p.get("mortgage_rate_bp"), int) and not isinstance(p["mortgage_rate_bp"], bool):
                    eff_mortgage_rate = p["mortgage_rate_bp"]
                if isinstance(p.get("loan_rate_bp"), int) and not isinstance(p["loan_rate_bp"], bool):
                    eff_loan_rate = p["loan_rate_bp"]
                if isinstance(p.get("deposit_rate_bp"), int) and not isinstance(p["deposit_rate_bp"], bool):
                    eff_deposit_rate = p["deposit_rate_bp"]
            if role in gov_roles or it.intent_type == "gov_fiscal":
                if isinstance(p.get("redistribution_bp"), int) and not isinstance(p["redistribution_bp"], bool):
                    redistribution_bp = p["redistribution_bp"]

        if eff_policy_rate is not None:
            mutations.append(Mutation(op="Patch", target_kind="public", target_id="policy", field="policy_rate_bp", value=eff_policy_rate))
        if eff_mortgage_rate is not None:
            mutations.append(Mutation(op="Patch", target_kind="public", target_id="policy", field="mortgage_rate_bp", value=eff_mortgage_rate))
        if eff_loan_rate is not None:
            mutations.append(Mutation(op="Patch", target_kind="public", target_id="policy", field="loan_rate_bp", value=eff_loan_rate))
        if eff_deposit_rate is not None:
            mutations.append(Mutation(op="Patch", target_kind="public", target_id="policy", field="deposit_rate_bp", value=eff_deposit_rate))

        cash_deltas: dict[str, int] = defaultdict(int)
        avail_cash: dict[str, int] = {}

        def _get_cash(aid: str) -> int:
            if aid not in avail_cash:
                avail_cash[aid] = max(0, view.balance_of(aid, cash_asset, 0))
            return avail_cash[aid]

        # 1. CB Liquidity Injection / Drain across commercial banks
        bank_ids = sorted(aid for aid, a in view.agent_attrs.items() if str(a.get("role", "")) in bank_roles)
        cb_delta_actual = 0
        if liquidity_bp != 0 and bank_ids:
            bank_total_cash = sum(_get_cash(bid) for bid in bank_ids)
            target_delta = (bank_total_cash * liquidity_bp) // 10_000
            if target_delta > 0:
                items = [(bid, max(1, _get_cash(bid)), target_delta) for bid in bank_ids]
                alloc = hamilton_allocate(target_delta, items, rng, "k13_cb_inject", view.tick)
                for bid, amt in sorted(alloc.items()):
                    if amt > 0:
                        cash_deltas[treasury_account] -= amt
                        cash_deltas[bid] += amt
                        avail_cash[bid] = _get_cash(bid) + amt
                        cb_delta_actual += amt
            elif target_delta < 0:
                drain_req = -target_delta
                items = [(bid, max(1, _get_cash(bid)), _get_cash(bid)) for bid in bank_ids]
                alloc = hamilton_allocate(drain_req, items, rng, "k13_cb_drain", view.tick)
                for bid, amt in sorted(alloc.items()):
                    if amt > 0:
                        cash_deltas[bid] -= amt
                        cash_deltas[treasury_account] += amt
                        avail_cash[bid] = _get_cash(bid) - amt
                        cb_delta_actual -= amt

        # 2. Government Fiscal Redistribution via exact Hamilton integer apportionment
        tax_pool_bal = max(0, view.balance_of(tax_account, cash_asset, 0))
        source_pool = tax_pool_bal if tax_pool_bal > 0 else base_transfer_pool
        dist_total = (source_pool * max(0, redistribution_bp)) // 10_000
        hh_ids = sorted(aid for aid, a in view.agent_attrs.items() if str(a.get("role", "")) in hh_roles)
        firm_ids = sorted(aid for aid, a in view.agent_attrs.items() if str(a.get("role", "")) in firm_roles)

        actual_dist = 0
        if dist_total > 0 and (hh_ids or firm_ids):
            if hh_ids and firm_ids:
                hh_pool = (dist_total * max(0, min(10_000, hh_share_bp))) // 10_000
                firm_pool = dist_total - hh_pool
            elif hh_ids:
                hh_pool, firm_pool = dist_total, 0
            else:
                hh_pool, firm_pool = 0, dist_total

            if hh_pool > 0 and hh_ids:
                hh_items = [
                    (aid, hh_role_weights.get(str(view.agent_attrs[aid].get("role", "")), 1), hh_pool)
                    for aid in hh_ids
                ]
                hh_alloc = hamilton_allocate(hh_pool, hh_items, rng, "k13_gov_hh", view.tick)
                for aid, amt in sorted(hh_alloc.items()):
                    if amt > 0:
                        cash_deltas[aid] += amt
                        avail_cash[aid] = _get_cash(aid) + amt
                        actual_dist += amt
                        prev_inc = _safe_int_attr(view.agent_attrs[aid], "period_income", 0)
                        mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="period_income", value=prev_inc + amt))

            if firm_pool > 0 and firm_ids:
                firm_items = [
                    (aid, max(1, _safe_int_attr(view.agent_attrs[aid], firm_weight_field, 1)), firm_pool)
                    for aid in firm_ids
                ]
                firm_alloc = hamilton_allocate(firm_pool, firm_items, rng, "k13_gov_firm", view.tick)
                for aid, amt in sorted(firm_alloc.items()):
                    if amt > 0:
                        cash_deltas[aid] += amt
                        avail_cash[aid] = _get_cash(aid) + amt
                        actual_dist += amt

            from_tax = min(actual_dist, tax_pool_bal)
            from_treasury = actual_dist - from_tax
            if from_tax > 0:
                cash_deltas[tax_account] -= from_tax
            if from_treasury > 0:
                cash_deltas[treasury_account] -= from_treasury

        # 3. Optional safety-net floor top-up from @treasury
        total_floor = 0
        if floor_by_role:
            for aid in hh_ids:
                role = str(view.agent_attrs[aid].get("role", ""))
                if role in floor_by_role:
                    floor_val = floor_by_role[role]
                    cur_c = _get_cash(aid)
                    if cur_c < floor_val:
                        topup = floor_val - cur_c
                        cash_deltas[treasury_account] -= topup
                        cash_deltas[aid] += topup
                        avail_cash[aid] = cur_c + topup
                        total_floor += topup

        mutations.extend(
            (
                Mutation(op="Patch", target_kind="public", target_id="policy", field="cb_liquidity_delta_last", value=cb_delta_actual),
                Mutation(op="Patch", target_kind="public", target_id="policy", field="cb_liquidity_bp_last", value=liquidity_bp),
                Mutation(op="Patch", target_kind="public", target_id="policy", field="gov_transfer_total_last", value=actual_dist),
                Mutation(op="Patch", target_kind="public", target_id="policy", field="gov_redistribution_bp_last", value=redistribution_bp),
                Mutation(op="Patch", target_kind="public", target_id="policy", field="safety_net_fiscal_last", value=total_floor),
            )
        )

        postings: list[JournalEntry] = []
        cash_legs = tuple(JournalLeg(account=a, delta=d) for a, d in sorted(cash_deltas.items()) if d != 0)
        if cash_legs:
            postings.append(
                JournalEntry(
                    entry_id=f"k13:{view.tick}:fiscal:cash",
                    asset=cash_asset,
                    legs=cash_legs,
                    memo="balance_sheet:fiscal_transfer",
                    institution_id=self.KERNEL_ID,
                )
            )

        outcomes = tuple(
            Outcome(
                intent_id=it.intent_id,
                agent_id=it.agent_id,
                status="EXECUTED",
                filled_qty=1,
                details={"mode": "fiscal_transfer"},
            )
            for it in ordered_intents
        )
        cash_sum = sum(cash_deltas.values())
        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=(cash_sum == 0 and len(outcomes) == len(intents)),
            summary={
                "mode": "fiscal_transfer",
                "cb_liquidity_delta": cb_delta_actual,
                "gov_transfer_total": actual_dist,
                "redistribution_bp": redistribution_bp,
                "safety_net_total": total_floor,
                "sum_cash_deltas": cash_sum,
            },
            checks=("sum_cash_deltas_zero", "every_intent_has_outcome") if cash_sum == 0 else (),
        )
        facts = (
            Fact(
                fact_id=f"k13:{view.tick}:fiscal",
                schema="balance_sheet.fiscal_transfer",
                payload={
                    "cb_liquidity_delta": cb_delta_actual,
                    "gov_transfer_total": actual_dist,
                    "redistribution_bp": redistribution_bp,
                    "liquidity_bp": liquidity_bp,
                },
                logical_time=(view.tick, 0, 0),
            ),
        )
        return ResolutionPlan(
            outcomes=outcomes,
            mutations=tuple(mutations),
            postings=tuple(postings),
            events=(),
            facts=facts,
            certificate=cert,
        )
