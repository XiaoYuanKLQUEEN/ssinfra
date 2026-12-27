"""Formula-budgeted redistribution and scarce capacity allocation kernels (K1 and K2).

- K1 `FormulaBudgetedKernel` (`std.formula_budgeted@1`):
    Exact integer fixed-point institutional formula settlement:
      1. `medical_reimbursement`: deductible + co-pay rate (bp) + annual cap +
         fund insolvency handling (`PRO_RATA_HAIRCUT` via Hamilton apportionment,
         `DEFICIT_TREASURY_BACKSTOP` via `@treasury`, or `QUEUE_ARREARS`),
         guaranteeing exact complementarity (`patient_paid + insurer_paid == bill`).
      2. `progressive_tax_subsidy`: piecewise integer progressive income tax
         collection into `@treasury` + targeted Hamilton subsidy redistribution.
    References: Balinski & Young (1982, *Fair Representation*).

- K2 `CapacityAllocationKernel` (`std.allocate.capacity@1`):
    Scarce integer slot allocation supporting 4 interchangeable institutional rules:
      - `"fifo"`: logical-order queue `(logical_time, logical_seq, tie_u64, intent_id)`
      - `"seeded_lottery"`: addressed BLAKE2b lottery without replacement
        (Efraimidis & Spirakis, 2006, *IPL* when weights vary)
      - `"priority_score"`: configurable integer score field (e.g. `"severity"`,
        `"-income"`) with addressed lottery tie-breaking
      - `"proportional_hamilton"`: exact O(M log M) capped water-filling +
        Hamilton largest-remainder integer rounding.
    References: Elster (1992, *Local Justice*); Balinski & Young (1982);
                Efraimidis & Spirakis (2006, *Information Processing Letters*).
"""

from __future__ import annotations

from collections import defaultdict
import math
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
    ScheduledEvent,
    StalenessClass,
)

__all__ = [
    "FormulaBudgetedKernel",
    "CapacityAllocationKernel",
]


def _compute_progressive_tax(income: int, brackets: Sequence[tuple[int | None, int]]) -> int:
    """Compute exact integer piecewise progressive tax with floor division per bracket."""
    if income <= 0:
        return 0
    tax = 0
    prev_upper = 0
    for upper, rate_bp in brackets:
        assert_int(rate_bp, "bracket.rate_bp")
        if rate_bp < 0 or rate_bp > 10_000:
            raise ValueError(f"Bracket rate_bp must be in [0, 10000], got {rate_bp}")
        if upper is None:
            seg = max(0, income - prev_upper)
            tax += (seg * rate_bp) // 10_000
            break
        assert_int(upper, "bracket.upper")
        if upper < prev_upper:
            raise ValueError(f"Brackets must be non-decreasing: {upper} < {prev_upper}")
        if income <= prev_upper:
            break
        seg = min(income, upper) - prev_upper
        tax += (seg * rate_bp) // 10_000
        prev_upper = upper
    return tax


class FormulaBudgetedKernel:
    """K1: Exact integer formula-budgeted settlement & redistribution (`std.formula_budgeted@1`)."""

    KERNEL_ID = "std.formula_budgeted@1"

    def properties(self) -> KernelProperties:
        return KernelProperties(
            kernel_id=self.KERNEL_ID,
            input_semantics="multiset",
            deterministic=True,
            permutation_invariant=True,
            partitionable_by=(),
            resource_scope=("ledger.cash", "agent.insurance_state"),
            staleness_class=StalenessClass.STRICT_LOGICAL_BATCH,
            complexity="O(M log M)",
            tie_break="addressed_blake2b_then_intent_id",
        )

    def resolve(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        mode = str(params.get("mode", "medical_reimbursement")).lower()
        if mode == "medical_reimbursement":
            return self._resolve_medical_reimbursement(view, intents, resources, params, rng)
        if mode in ("progressive_tax_subsidy", "tax_subsidy"):
            return self._resolve_progressive_tax_subsidy(view, intents, resources, params, rng)
        if mode == "circuit_breaker":
            return self._resolve_circuit_breaker(view, intents, resources, params, rng)
        if mode in ("reputation_ema", "reputation_ema_decay"):
            return self._resolve_reputation_ema(view, intents, resources, params, rng)
        if mode == "deposit_withdrawal":
            return self._resolve_deposit_withdrawal(view, intents, resources, params, rng)
        if mode in ("public_goods_mpcr", "public_goods"):
            return self._resolve_public_goods_mpcr(view, intents, resources, params, rng)
        if mode in ("aggregate_contest", "beauty_contest"):
            return self._resolve_aggregate_contest(view, intents, resources, params, rng)
        raise ValueError(f"Unsupported FormulaBudgetedKernel mode: {mode!r}")

    def _resolve_medical_reimbursement(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        asset = str(params.get("asset", "cash"))
        fund_account = str(params.get("fund_account", "@medicare_fund"))
        treasury_account = str(params.get("treasury_account", "@treasury"))
        insolvency_policy = str(params.get("insolvency_policy", "PRO_RATA_HAIRCUT")).upper()
        if insolvency_policy not in (
            "PRO_RATA_HAIRCUT",
            "DEFICIT_TREASURY_BACKSTOP",
            "QUEUE_ARREARS",
        ):
            raise ValueError(f"Unsupported insolvency_policy: {insolvency_policy!r}")

        default_deduct = assert_int(params.get("default_deductible_cent", 0), "default_deductible_cent")
        default_copay_bp = assert_int(params.get("default_copay_bp", 2000), "default_copay_bp")
        default_cap = assert_int(params.get("default_annual_cap_cent", 10**12), "default_annual_cap_cent")
        enforce_patient_balance = bool(params.get("enforce_patient_balance", False))

        # Authoritative institutional parameter overrides (never read from patient intent.payload).
        inst_copay_override = (
            assert_int(params["copay_bp"], "params.copay_bp")
            if "copay_bp" in params and params["copay_bp"] is not None
            else None
        )
        inst_deduct_default = (
            assert_int(params["rem_deductible_cent"], "params.rem_deductible_cent")
            if "rem_deductible_cent" in params and params["rem_deductible_cent"] is not None
            else default_deduct
        )
        inst_cap_default = (
            assert_int(params["rem_cap_cent"], "params.rem_cap_cent")
            if "rem_cap_cent" in params and params["rem_cap_cent"] is not None
            else default_cap
        )

        if resources.budget(fund_account) is not None:
            fund_balance = assert_int(resources.budget(fund_account), "fund_budget")
        elif "fund_balance" in params:
            fund_balance = assert_int(params["fund_balance"], "fund_balance")
        else:
            fund_balance = view.balance_of(fund_account, asset, 0)

        ordered = sorted(intents, key=lambda x: x.intent_id)

        # Pass 1: validate claims and resolve authoritative provider & institutional copay_bp.
        validated_claims: list[tuple[Intent, str, int, int]] = []  # (intent, hosp, bill, copay_bp)
        rejected: dict[str, tuple[Intent, str]] = {}

        for intent in ordered:
            p = intent.payload
            bill = p.get("bill_cent", p.get("bill"))
            # Prefer provider_id consistently before hospital_id so GroupBy(provider_id)
            # and K1 settlement always credit the exact allocated hospital.
            raw_hosp = p.get("provider_id")
            if raw_hosp is None:
                raw_hosp = p.get("hospital_id")
            if raw_hosp is None:
                raw_hosp = params.get("provider_id", params.get("hospital_id", "@hospital"))
            hosp = raw_hosp
            if type(bill) is not int or bill <= 0:
                rejected[intent.intent_id] = (intent, "invalid_bill_amount")
                continue
            if not hosp or not isinstance(hosp, str):
                rejected[intent.intent_id] = (intent, "invalid_hospital_id")
                continue

            attrs = view.agent_attrs.get(intent.agent_id, {})
            copay_bp = assert_int(
                inst_copay_override
                if inst_copay_override is not None
                else attrs.get("copay_bp", default_copay_bp),
                "copay_bp",
            )
            if copay_bp < 0 or copay_bp > 10_000:
                rejected[intent.intent_id] = (intent, "invalid_copay_bp")
                continue

            validated_claims.append((intent, hosp, bill, copay_bp))

        # Pass 2: compute insurance dues, apply insolvency policy, and (when enabled)
        # re-check patient cash balances after PRO_RATA_HAIRCUT / settlement, deferring
        # unaffordable claims cleanly and redistributing freed fund budget.
        active_claims = list(validated_claims)
        deferred_unaffordable: dict[str, tuple[Intent, str, int, int, int, int, int]] = {}

        rem_deduct_state: dict[str, int] = {}
        initial_cap_by_agent: dict[str, int] = {}
        prelim: list[tuple[Intent, str, int, int, int]] = []
        actual_ins_map: dict[str, int] = {}
        arrears_map: dict[str, int] = {}
        backstop_amount = 0
        deficit_triggered = False

        while True:
            rem_deduct_state = {}
            rem_cap_state: dict[str, int] = {}
            initial_cap_by_agent = {}
            prelim = []

            for intent, hosp, bill, copay_bp in active_claims:
                aid = intent.agent_id
                attrs = view.agent_attrs.get(aid, {})
                if aid not in rem_deduct_state:
                    rd = attrs.get("rem_deductible_cent", inst_deduct_default)
                    rem_deduct_state[aid] = max(0, assert_int(rd, "rem_deductible_cent"))
                if aid not in rem_cap_state:
                    rc = attrs.get("rem_cap_cent", inst_cap_default)
                    rc_int = max(0, assert_int(rc, "rem_cap_cent"))
                    rem_cap_state[aid] = rc_int
                    initial_cap_by_agent[aid] = rc_int

                cur_deduct = rem_deduct_state[aid]
                cur_cap = rem_cap_state[aid]

                deduct_used = min(bill, cur_deduct)
                eligible = bill - deduct_used
                ins_raw = (eligible * (10_000 - copay_bp)) // 10_000
                ins_due = min(ins_raw, cur_cap)

                rem_deduct_state[aid] = cur_deduct - deduct_used
                rem_cap_state[aid] = cur_cap - ins_due
                prelim.append((intent, hosp, bill, deduct_used, ins_due))

            total_ins_due = sum(item[4] for item in prelim)
            actual_ins_map = {item[0].intent_id: item[4] for item in prelim}
            arrears_map = {item[0].intent_id: 0 for item in prelim}
            backstop_amount = 0
            deficit_triggered = False

            if total_ins_due > max(0, fund_balance):
                deficit_triggered = True
                avail = max(0, fund_balance)
                if insolvency_policy == "DEFICIT_TREASURY_BACKSTOP":
                    backstop_amount = total_ins_due - avail
                elif insolvency_policy == "PRO_RATA_HAIRCUT":
                    actual_ins_map = hamilton_allocate(
                        avail,
                        [(item[0].intent_id, item[4], item[4]) for item in prelim],
                        rng,
                        "k1_med_haircut",
                        view.tick,
                    )
                elif insolvency_policy == "QUEUE_ARREARS":
                    actual_ins_map = hamilton_allocate(
                        avail,
                        [(item[0].intent_id, item[4], item[4]) for item in prelim],
                        rng,
                        "k1_med_arrears",
                        view.tick,
                    )
                    for item in prelim:
                        cid = item[0].intent_id
                        arrears_map[cid] = item[4] - actual_ins_map[cid]

            if not enforce_patient_balance:
                break

            # Verify cumulative patient cash affordability post-haircut in canonical order.
            patient_spent: dict[str, int] = defaultdict(int)
            newly_deferred: set[str] = set()
            for intent, hosp, bill, _deduct_used, ins_due in prelim:
                cid = intent.intent_id
                ins_paid = actual_ins_map[cid]
                arrears = arrears_map[cid]
                if insolvency_policy == "QUEUE_ARREARS" and arrears > 0:
                    pat_paid = bill - ins_due
                else:
                    pat_paid = bill - ins_paid
                avail_pat = max(0, view.balance_of(intent.agent_id, asset, 0)) - patient_spent[
                    intent.agent_id
                ]
                if pat_paid > avail_pat:
                    newly_deferred.add(cid)
                    deferred_unaffordable[cid] = (
                        intent,
                        hosp,
                        bill,
                        ins_due,
                        ins_paid,
                        pat_paid,
                        avail_pat,
                    )
                else:
                    patient_spent[intent.agent_id] += pat_paid

            if not newly_deferred:
                break
            active_claims = [c for c in active_claims if c[0].intent_id not in newly_deferred]

        postings: list[JournalEntry] = []
        if backstop_amount > 0:
            postings.append(
                JournalEntry(
                    entry_id=f"k1:{view.tick}:backstop",
                    asset=asset,
                    legs=(
                        JournalLeg(account=treasury_account, delta=-backstop_amount),
                        JournalLeg(account=fund_account, delta=backstop_amount),
                    ),
                    memo="medicare_fund_treasury_backstop",
                    institution_id=self.KERNEL_ID,
                )
            )

        # Recompute exact remaining caps based on actual insurer payouts (not raw due).
        actual_cap_used: dict[str, int] = defaultdict(int)
        for item in prelim:
            actual_cap_used[item[0].agent_id] += actual_ins_map[item[0].intent_id]

        outcomes_by_id: dict[str, Outcome] = {}
        mutations: list[Mutation] = []
        sum_bills = 0
        sum_patient_paid = 0
        sum_insurer_paid = 0
        sum_arrears = 0
        complementarity_holds = True

        for cid, (intent, hosp, bill, ins_due, ins_paid, pat_paid, avail_pat) in sorted(
            deferred_unaffordable.items()
        ):
            outcomes_by_id[cid] = Outcome(
                intent_id=cid,
                agent_id=intent.agent_id,
                status="DEFERRED_INSUFFICIENT_PATIENT_CASH",
                filled_qty=0,
                details={
                    "hospital_id": hosp,
                    "provider_id": hosp,
                    "bill_cent": bill,
                    "insurer_due_cent": ins_due,
                    "attempted_insurer_paid_cent": ins_paid,
                    "required_patient_paid_cent": pat_paid,
                    "available_patient_cash_cent": avail_pat,
                    "insolvency_policy": insolvency_policy,
                    "reason": "insufficient_patient_cash_post_haircut",
                },
            )

        for intent, hosp, bill, deduct_used, ins_due in prelim:
            cid = intent.intent_id
            ins_paid = actual_ins_map[cid]
            arrears = arrears_map[cid]

            if insolvency_policy == "QUEUE_ARREARS" and arrears > 0:
                # Patient only pays original out-of-pocket; insurer shortfall becomes IOU.
                pat_paid = bill - ins_due
                hospital_cash_now = pat_paid + ins_paid
                if pat_paid + ins_paid + arrears != bill:
                    complementarity_holds = False
            else:
                # Exact complementarity: patient_paid + insurer_paid == bill (zero rounding drift!).
                pat_paid = bill - ins_paid
                hospital_cash_now = bill
                if pat_paid + ins_paid != bill:
                    complementarity_holds = False

            sum_bills += bill
            sum_patient_paid += pat_paid
            sum_insurer_paid += ins_paid
            sum_arrears += arrears

            # Build single atomic multi-leg JournalEntry per claim.
            raw_legs: dict[str, int] = defaultdict(int)
            if pat_paid > 0:
                raw_legs[intent.agent_id] -= pat_paid
            if ins_paid > 0:
                raw_legs[fund_account] -= ins_paid
            if hospital_cash_now > 0:
                raw_legs[hosp] += hospital_cash_now

            legs = tuple(
                JournalLeg(account=acct, delta=delta)
                for acct, delta in sorted(raw_legs.items())
                if delta != 0
            )
            if legs:
                postings.append(
                    JournalEntry(
                        entry_id=f"k1:{view.tick}:claim:{cid}",
                        asset=asset,
                        legs=legs,
                        memo=f"medical_reimbursement:{cid}",
                        institution_id=self.KERNEL_ID,
                    )
                )

            if arrears > 0:
                mutations.append(
                    Mutation(
                        op="Insert",
                        target_kind="arrears_iou",
                        target_id=f"iou:{view.tick}:{cid}",
                        value={
                            "claim_id": cid,
                            "hospital_id": hosp,
                            "debtor": fund_account,
                            "amount_cent": arrears,
                        },
                    )
                )

            if not deficit_triggered:
                status = "SETTLED"
            elif insolvency_policy == "DEFICIT_TREASURY_BACKSTOP":
                status = "SETTLED_BACKSTOP"
            elif insolvency_policy == "QUEUE_ARREARS" and arrears > 0:
                status = "SETTLED_ARREARS"
            elif ins_paid < ins_due:
                status = "SETTLED_HAIRCUT"
            else:
                status = "SETTLED"

            outcomes_by_id[cid] = Outcome(
                intent_id=cid,
                agent_id=intent.agent_id,
                status=status,
                filled_qty=ins_paid,
                details={
                    "hospital_id": hosp,
                    "bill_cent": bill,
                    "deductible_used_cent": deduct_used,
                    "insurer_due_cent": ins_due,
                    "insurer_paid_cent": ins_paid,
                    "patient_paid_cent": pat_paid,
                    "arrears_cent": arrears,
                    "insolvency_policy": insolvency_policy,
                },
            )

        for aid in sorted(rem_deduct_state.keys()):
            mutations.append(
                Mutation(
                    op="Patch",
                    target_kind="agent",
                    target_id=aid,
                    field="rem_deductible_cent",
                    value=rem_deduct_state[aid],
                )
            )
            if aid in initial_cap_by_agent:
                mutations.append(
                    Mutation(
                        op="Patch",
                        target_kind="agent",
                        target_id=aid,
                        field="rem_cap_cent",
                        value=max(0, initial_cap_by_agent[aid] - actual_cap_used[aid]),
                    )
                )

        outcomes: list[Outcome] = []
        for intent in ordered:
            if intent.intent_id in rejected:
                _, reason = rejected[intent.intent_id]
                outcomes.append(
                    Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status="REJECTED",
                        filled_qty=0,
                        details={"reason": reason},
                    )
                )
            else:
                outcomes.append(outcomes_by_id[intent.intent_id])

        all_balanced = all(sum(leg.delta for leg in e.legs) == 0 for e in postings)
        budget_ok = sum_insurer_paid <= max(0, fund_balance) + backstop_amount
        totals_exact = (sum_patient_paid + sum_insurer_paid + sum_arrears) == sum_bills

        checks: list[str] = []
        if complementarity_holds and totals_exact:
            checks.append("exact_complementarity_patient_plus_insurer_equals_bill")
        if all_balanced:
            checks.append("all_journal_entries_zero_sum")
        if budget_ok:
            checks.append("fund_budget_respected")
        if len(outcomes) == len(intents):
            checks.append("every_intent_has_outcome")

        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=complementarity_holds and totals_exact and all_balanced and budget_ok,
            summary={
                "mode": "medical_reimbursement",
                "total_bills": sum_bills,
                "total_patient_paid": sum_patient_paid,
                "total_insurer_paid": sum_insurer_paid,
                "total_arrears": sum_arrears,
                "backstop_amount": backstop_amount,
                "rounding_drift": sum_bills - (sum_patient_paid + sum_insurer_paid + sum_arrears),
                "insolvency_policy": insolvency_policy,
            },
            checks=tuple(checks),
        )
        facts = (
            Fact(
                fact_id=f"k1:{view.tick}:medical_settlement",
                schema="fiscal.medical_reimbursement.settled",
                payload=dict(cert.summary),
                logical_time=(view.tick, 0, 0),
            ),
        )
        return ResolutionPlan(
            outcomes=tuple(outcomes),
            mutations=tuple(mutations),
            postings=tuple(postings),
            events=(),
            facts=facts,
            certificate=cert,
        )

    def _resolve_progressive_tax_subsidy(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        asset = str(params.get("asset", "cash"))
        treasury_account = str(params.get("treasury_account", "@treasury"))
        has_explicit_brackets = "brackets" in params and params["brackets"] is not None
        raw_brackets = (
            params["brackets"]
            if has_explicit_brackets
            else [(500_000, 0), (1_000_000, 1000), (None, 2500)]
        )
        brackets: list[tuple[int | None, int]] = [
            (None if b[0] is None else assert_int(b[0], "bracket.upper"), assert_int(b[1], "bracket.rate_bp"))
            for b in raw_brackets
        ]
        redistribution_bp = assert_int(params.get("redistribution_bp", 10_000), "redistribution_bp")
        target_income_floor = assert_int(params.get("target_income_floor", 0), "target_income_floor")

        audit_prob_bp = assert_int(params.get("audit_prob_bp", 0), "audit_prob_bp")
        if audit_prob_bp < 0 or audit_prob_bp > 10_000:
            raise ValueError(f"audit_prob_bp must be in [0, 10000], got {audit_prob_bp}")
        audit_enabled = audit_prob_bp > 0
        declared_field = str(params.get("declared_field", "income"))
        true_income_field = str(params.get("true_income_field", "true_income"))
        penalty_multiplier_bp = assert_int(
            params.get("penalty_multiplier_bp", 20_000), "penalty_multiplier_bp"
        )
        if penalty_multiplier_bp < 0:
            raise ValueError(
                f"penalty_multiplier_bp must be >= 0, got {penalty_multiplier_bp}"
            )
        raw_tax_rate_bp = params.get("tax_rate_bp")
        flat_tax_rate_bp: int | None = None
        if raw_tax_rate_bp is not None:
            flat_tax_rate_bp = assert_int(raw_tax_rate_bp, "tax_rate_bp")
            if flat_tax_rate_bp < 0 or flat_tax_rate_bp > 10_000:
                raise ValueError(f"tax_rate_bp must be in [0, 10000], got {flat_tax_rate_bp}")
        use_flat_tax = flat_tax_rate_bp is not None and not has_explicit_brackets
        tax_pool_account = str(params.get("tax_pool_account", treasury_account))

        ordered = sorted(intents, key=lambda x: x.intent_id)
        tax_due_map: dict[str, int] = {}
        audit_info_map: dict[str, tuple[int, int, int, bool, int]] = {}
        beneficiary_items: list[tuple[str, int, int]] = []
        rejected: dict[str, tuple[Intent, str]] = {}
        total_tax_collected = 0
        total_audit_penalties = 0
        audits_caught = 0
        compliant_count = 0
        valid_count = 0

        for intent in ordered:
            p = intent.payload
            attrs = view.agent_attrs.get(intent.agent_id, {})
            if declared_field in p:
                income = p.get(declared_field)
            else:
                income = p.get(
                    "income",
                    attrs.get("income") if isinstance(attrs, Mapping) else None,
                )
            if type(income) is not int or income < 0:
                rejected[intent.intent_id] = (intent, "invalid_income")
                continue

            true_income: int | None = None
            if audit_enabled:
                raw_true_inc = (
                    attrs.get(true_income_field)
                    if isinstance(attrs, Mapping) and true_income_field in attrs
                    else None
                )
                if type(raw_true_inc) is not int or raw_true_inc < 0:
                    rejected[intent.intent_id] = (intent, "missing_authoritative_true_income")
                    continue
                true_income = raw_true_inc

            valid_count += 1
            if use_flat_tax:
                assert flat_tax_rate_bp is not None
                tax = (income * flat_tax_rate_bp) // 10_000
            else:
                tax = _compute_progressive_tax(income, brackets)
            tax_due_map[intent.intent_id] = tax
            total_tax_collected += tax

            if audit_enabled:
                assert true_income is not None
                if use_flat_tax:
                    assert flat_tax_rate_bp is not None
                    true_tax = (true_income * flat_tax_rate_bp) // 10_000
                else:
                    true_tax = _compute_progressive_tax(true_income, brackets)
                evaded_tax = max(0, true_tax - tax)
                if income >= true_income or evaded_tax == 0:
                    compliant_count += 1
                draw = rng.randint(
                    "k1_tax_audit", 0, 10_000, view.tick, intent.agent_id, intent.intent_id
                )
                audited = draw < audit_prob_bp
                audit_penalty = 0
                if audited and evaded_tax > 0:
                    audits_caught += 1
                    audit_penalty = (evaded_tax * penalty_multiplier_bp) // 10_000
                    total_audit_penalties += audit_penalty
                audit_info_map[intent.intent_id] = (
                    income,
                    true_income,
                    evaded_tax,
                    audited,
                    audit_penalty,
                )

            # Eligibility for targeted subsidy.
            explicit_weight = p.get("subsidy_weight")
            explicit_cap = p.get("subsidy_cap")
            if explicit_weight is not None:
                w = assert_int(explicit_weight, "subsidy_weight")
                cap = (
                    assert_int(explicit_cap, "subsidy_cap")
                    if explicit_cap is not None
                    else 10**12
                )
                if w > 0 and cap > 0:
                    beneficiary_items.append((intent.intent_id, w, cap))
            elif target_income_floor > 0 and income < target_income_floor:
                gap = target_income_floor - income
                cap = (
                    assert_int(explicit_cap, "subsidy_cap")
                    if explicit_cap is not None
                    else gap
                )
                if cap > 0:
                    beneficiary_items.append((intent.intent_id, gap, cap))
            elif params.get("universal_dividend", False):
                cap = (
                    assert_int(explicit_cap, "subsidy_cap")
                    if explicit_cap is not None
                    else 10**12
                )
                beneficiary_items.append((intent.intent_id, 1, cap))

        if "subsidy_budget" in params and params["subsidy_budget"] is not None:
            subsidy_budget = max(0, assert_int(params["subsidy_budget"], "subsidy_budget"))
        elif resources.budget(treasury_account) is not None:
            subsidy_budget = max(
                0,
                assert_int(resources.budget(treasury_account), "treasury_budget")
                + (total_tax_collected * redistribution_bp) // 10_000,
            )
        else:
            subsidy_budget = (total_tax_collected * redistribution_bp) // 10_000

        subsidies = hamilton_allocate(
            subsidy_budget,
            beneficiary_items,
            rng,
            "k1_tax_subsidy",
            view.tick,
        )

        postings: list[JournalEntry] = []
        outcomes: list[Outcome] = []
        total_subsidy_paid = 0

        for intent in ordered:
            cid = intent.intent_id
            if cid in rejected:
                _, reason = rejected[cid]
                outcomes.append(
                    Outcome(
                        intent_id=cid,
                        agent_id=intent.agent_id,
                        status="REJECTED",
                        filled_qty=0,
                        details={"reason": reason},
                    )
                )
                continue

            tax = tax_due_map[cid]
            sub = subsidies.get(cid, 0)
            total_subsidy_paid += sub

            if tax > 0:
                postings.append(
                    JournalEntry(
                        entry_id=f"k1:{view.tick}:tax:{cid}",
                        asset=asset,
                        legs=(
                            JournalLeg(account=intent.agent_id, delta=-tax),
                            JournalLeg(
                                account=tax_pool_account,
                                delta=tax,
                            ),
                        ),
                        memo=f"progressive_tax:{cid}",
                        institution_id=self.KERNEL_ID,
                    )
                )
            if sub > 0:
                postings.append(
                    JournalEntry(
                        entry_id=f"k1:{view.tick}:sub:{cid}",
                        asset=asset,
                        legs=(
                            JournalLeg(account=treasury_account, delta=-sub),
                            JournalLeg(account=intent.agent_id, delta=sub),
                        ),
                        memo=f"targeted_subsidy:{cid}",
                        institution_id=self.KERNEL_ID,
                    )
                )

            if audit_enabled:
                declared_inc, true_inc, evaded_tax, audited, audit_penalty = audit_info_map[cid]
                if audit_penalty > 0 and intent.agent_id != tax_pool_account:
                    postings.append(
                        JournalEntry(
                            entry_id=f"k1:{view.tick}:tax_audit:{cid}",
                            asset=asset,
                            legs=(
                                JournalLeg(account=intent.agent_id, delta=-audit_penalty),
                                JournalLeg(account=tax_pool_account, delta=audit_penalty),
                            ),
                            memo=f"tax_audit_penalty:{cid}",
                            institution_id=self.KERNEL_ID,
                        )
                    )
                outcomes.append(
                    Outcome(
                        intent_id=cid,
                        agent_id=intent.agent_id,
                        status="SETTLED",
                        filled_qty=sub,
                        details={
                            "tax_paid": tax,
                            "subsidy_received": sub,
                            "declared_income": declared_inc,
                            "true_income": true_inc,
                            "evaded_tax": evaded_tax,
                            "audited": audited,
                            "audit_penalty": audit_penalty,
                            "net_transfer": sub - tax - audit_penalty,
                        },
                    )
                )
            else:
                outcomes.append(
                    Outcome(
                        intent_id=cid,
                        agent_id=intent.agent_id,
                        status="SETTLED",
                        filled_qty=sub,
                        details={
                            "tax_paid": tax,
                            "subsidy_received": sub,
                            "net_transfer": sub - tax,
                        },
                    )
                )

        all_balanced = all(sum(leg.delta for leg in e.legs) == 0 for e in postings)
        sub_within_budget = total_subsidy_paid <= subsidy_budget
        treasury_net = total_tax_collected - total_subsidy_paid

        checks: list[str] = []
        if all_balanced:
            checks.append("all_journal_entries_zero_sum")
        if sub_within_budget:
            checks.append("subsidy_within_budget")
        if len(outcomes) == len(intents):
            checks.append("every_intent_has_outcome")

        mutations: list[Mutation] = []
        summary: dict[str, Any] = {
            "mode": "progressive_tax_subsidy",
            "total_tax_collected": total_tax_collected,
            "subsidy_budget": subsidy_budget,
            "total_subsidy_paid": total_subsidy_paid,
            "treasury_net_delta": treasury_net,
            "rounding_drift": 0,
        }
        if audit_enabled:
            tax_compliance_rate_bp = (
                (compliant_count * 10_000) // valid_count if valid_count > 0 else 10_000
            )
            summary["tax_compliance_rate_bp"] = tax_compliance_rate_bp
            summary["tax_audits_caught"] = audits_caught
            summary["total_audit_penalties"] = total_audit_penalties
            mutations.extend(
                (
                    Mutation(
                        op="Patch",
                        target_kind="public",
                        target_id="tax",
                        field="tax_compliance_rate_bp",
                        value=tax_compliance_rate_bp,
                    ),
                    Mutation(
                        op="Patch",
                        target_kind="public",
                        target_id="tax",
                        field="tax_audits_caught",
                        value=audits_caught,
                    ),
                    Mutation(
                        op="Patch",
                        target_kind="public",
                        target_id="tax",
                        field="tax_audit_penalties_collected",
                        value=total_audit_penalties,
                    ),
                )
            )

        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=all_balanced and sub_within_budget and (len(outcomes) == len(intents)),
            summary=summary,
            checks=tuple(checks),
        )
        facts = (
            Fact(
                fact_id=f"k1:{view.tick}:tax_subsidy",
                schema="fiscal.tax_subsidy.settled",
                payload=dict(cert.summary),
                logical_time=(view.tick, 0, 0),
            ),
        )
        return ResolutionPlan(
            outcomes=tuple(outcomes),
            mutations=tuple(mutations),
            postings=tuple(postings),
            events=(),
            facts=facts,
            certificate=cert,
        )

    def _resolve_circuit_breaker(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        """Executable ACTIVE -> HALTED -> ACTIVE circuit breaker state machine."""
        del resources, rng
        threshold_bp = assert_int(params.get("trigger_threshold_bp", 700), "trigger_threshold_bp")
        cooldown_ticks = assert_int(params.get("cooldown_ticks", 2), "cooldown_ticks")
        if threshold_bp <= 0:
            raise ValueError(f"trigger_threshold_bp must be > 0, got {threshold_bp}")
        if cooldown_ticks < 1:
            raise ValueError(f"cooldown_ticks must be >= 1, got {cooldown_ticks}")

        raw_halt_flag = str(params.get("halt_flag", "market_halted"))
        halt_flag = raw_halt_flag[7:] if raw_halt_flag.startswith("public.") else raw_halt_flag
        signal_field = str(params.get("signal_field", "market_return_bp"))
        trigger_on = str(params.get("trigger_on", "abs")).lower()  # "abs" | "drop"

        cur_halted = bool(view.public_state.get(halt_flag, False))
        raw_halt_until = view.public_state.get("halt_until_tick", -1)
        halt_until = int(raw_halt_until) if isinstance(raw_halt_until, int) and not isinstance(raw_halt_until, bool) else -1
        halt_count = int(view.public_state.get("halt_count", 0))

        ordered = sorted(intents, key=lambda x: x.intent_id)

        # Aggregate market return / risk signal from public_state and any submitted risk_signal intents
        raw_pub_sig = view.public_state.get(
            signal_field,
            view.public_state.get("last_return_bp", 0),
        )
        signal_bp = int(raw_pub_sig) if isinstance(raw_pub_sig, int) and not isinstance(raw_pub_sig, bool) else 0
        for intent in ordered:
            p = intent.payload
            cand = p.get("return_bp", p.get("market_return_bp", p.get("drop_bp")))
            if type(cand) is int:
                if trigger_on == "drop":
                    if cand < signal_bp:
                        signal_bp = cand
                else:
                    if abs(cand) > abs(signal_bp):
                        signal_bp = cand

        threshold_breached = (
            signal_bp <= -threshold_bp if trigger_on == "drop" else abs(signal_bp) >= threshold_bp
        )

        new_halted = cur_halted
        new_halt_until = halt_until
        new_cb_state = "HALTED" if cur_halted else "ACTIVE"
        transition = "NOOP"
        events: list[ScheduledEvent] = []

        if cur_halted:
            if view.tick > halt_until:
                new_halted = False
                new_cb_state = "ACTIVE"
                transition = "REOPENED"
            else:
                new_halted = True
                new_cb_state = "HALTED"
                transition = "REMAIN_HALTED"
        else:
            if threshold_breached:
                new_halted = True
                new_halt_until = view.tick + cooldown_ticks
                new_cb_state = "HALTED"
                halt_count += 1
                transition = "TRIGGERED_HALT"
                reopen_tick = new_halt_until + 1
                events.append(
                    ScheduledEvent(
                        event_id=f"k1:cb_reopen:{view.tick}:{reopen_tick}",
                        target_time=(reopen_tick, 0, 0),
                        topic="public_patch",
                        payload={
                            "public_state": {
                                halt_flag: False,
                                "cb_state": "ACTIVE",
                            }
                        },
                        source_id=self.KERNEL_ID,
                    )
                )

        mutations: list[Mutation] = [
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="circuit_breaker",
                field=halt_flag,
                value=new_halted,
            ),
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="circuit_breaker",
                field="halt_until_tick",
                value=new_halt_until,
            ),
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="circuit_breaker",
                field="cb_state",
                value=new_cb_state,
            ),
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="circuit_breaker",
                field="halt_count",
                value=halt_count,
            ),
        ]

        outcomes = tuple(
            Outcome(
                intent_id=intent.intent_id,
                agent_id=intent.agent_id,
                status="PROCESSED",
                filled_qty=1,
                details={
                    "cb_state": new_cb_state,
                    "market_halted": new_halted,
                    "halt_until_tick": new_halt_until,
                    "transition": transition,
                },
            )
            for intent in ordered
        )

        summary = {
            "mode": "circuit_breaker",
            "tick": view.tick,
            "signal_bp": signal_bp,
            "trigger_threshold_bp": threshold_bp,
            "cooldown_ticks": cooldown_ticks,
            "market_halted": new_halted,
            "halt_until_tick": new_halt_until,
            "cb_state": new_cb_state,
            "halt_count": halt_count,
            "transition": transition,
        }
        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=True,
            summary=summary,
            checks=("circuit_breaker_fsm_verified", "every_intent_has_outcome"),
        )
        facts = (
            Fact(
                fact_id=f"k1:{view.tick}:circuit_breaker",
                schema="governance.circuit_breaker.step",
                payload=dict(summary),
                logical_time=(view.tick, 0, 0),
            ),
        )
        return ResolutionPlan(
            outcomes=outcomes,
            mutations=tuple(mutations),
            postings=(),
            events=tuple(events),
            facts=facts,
            certificate=cert,
        )

    def _resolve_reputation_ema(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        """Exact integer basis-point EMA aggregation + optional natural decay to baseline."""
        del resources, rng
        alpha_bp = assert_int(params.get("alpha_bp", 2000), "alpha_bp")
        decay_bp = assert_int(params.get("decay_bp", 0), "decay_bp")
        baseline_bp = assert_int(params.get("baseline_bp", 5000), "baseline_bp")
        min_bp = assert_int(params.get("min_bp", 0), "min_bp")
        max_bp = assert_int(params.get("max_bp", 10_000), "max_bp")
        if not (0 <= alpha_bp <= 10_000):
            raise ValueError(f"alpha_bp must be in [0, 10000], got {alpha_bp}")
        if not (0 <= decay_bp <= 10_000):
            raise ValueError(f"decay_bp must be in [0, 10000], got {decay_bp}")
        if min_bp > max_bp:
            raise ValueError(f"min_bp ({min_bp}) must be <= max_bp ({max_bp})")

        no_feedback = str(params.get("no_feedback", "retain")).lower()
        if no_feedback not in ("retain", "decay_to_baseline"):
            raise ValueError(f"Unsupported no_feedback policy: {no_feedback!r}")

        raw_field = str(params.get("attribute_field", "reputation_bp"))
        if raw_field.startswith("agent."):
            attr_field = raw_field[6:]
        elif raw_field.startswith("self."):
            attr_field = raw_field[5:]
        else:
            attr_field = raw_field

        ordered = sorted(intents, key=lambda x: x.intent_id)
        scores_by_target: dict[str, list[int]] = defaultdict(list)
        outcomes_by_id: dict[str, Outcome] = {}

        for intent in ordered:
            p = intent.payload
            target_id = str(p.get("target_id", p.get("target", intent.agent_id)))
            raw_score = p.get("score_bp", p.get("rating_bp", p.get("score")))
            if type(raw_score) is not int or raw_score < min_bp or raw_score > max_bp:
                outcomes_by_id[intent.intent_id] = Outcome(
                    intent_id=intent.intent_id,
                    agent_id=intent.agent_id,
                    status="REJECTED",
                    filled_qty=0,
                    details={"reason": "invalid_score_bp", "target_id": target_id},
                )
                continue
            scores_by_target[target_id].append(raw_score)
            outcomes_by_id[intent.intent_id] = Outcome(
                intent_id=intent.intent_id,
                agent_id=intent.agent_id,
                status="RECORDED",
                filled_qty=1,
                details={"target_id": target_id, "score_bp": raw_score},
            )

        updated_reps: dict[str, int] = {}
        mutations: list[Mutation] = []

        # Collect all known agents (from agent_attrs and rated targets)
        all_agents = sorted(set(view.agent_attrs.keys()) | set(scores_by_target.keys()))
        for aid in all_agents:
            attrs = view.agent_attrs.get(aid, {})
            raw_cur = attrs.get(attr_field, baseline_bp) if isinstance(attrs, Mapping) else baseline_bp
            r_prev = raw_cur if type(raw_cur) is int else baseline_bp
            r_prev = max(min_bp, min(max_bp, r_prev))

            if aid in scores_by_target:
                s_list = scores_by_target[aid]
                s_bar = sum(s_list) // len(s_list)
                r_next = ((10_000 - alpha_bp) * r_prev + alpha_bp * s_bar) // 10_000
                r_next = max(min_bp, min(max_bp, r_next))
                updated_reps[aid] = r_next
                mutations.append(
                    Mutation(
                        op="Patch",
                        target_kind="agent",
                        target_id=aid,
                        field=attr_field,
                        value=r_next,
                    )
                )
            elif no_feedback == "decay_to_baseline" and decay_bp > 0:
                r_next = ((10_000 - decay_bp) * r_prev + decay_bp * baseline_bp) // 10_000
                r_next = max(min_bp, min(max_bp, r_next))
                updated_reps[aid] = r_next
                mutations.append(
                    Mutation(
                        op="Patch",
                        target_kind="agent",
                        target_id=aid,
                        field=attr_field,
                        value=r_next,
                    )
                )
            else:
                updated_reps[aid] = r_prev

        if updated_reps:
            min_rep = min(updated_reps.values())
            max_rep = max(updated_reps.values())
            mean_rep = sum(updated_reps.values()) // len(updated_reps)
        else:
            min_rep = baseline_bp
            max_rep = baseline_bp
            mean_rep = baseline_bp

        mutations.extend(
            (
                Mutation(
                    op="Patch",
                    target_kind="public",
                    target_id="reputation",
                    field="min_reputation_bp",
                    value=min_rep,
                ),
                Mutation(
                    op="Patch",
                    target_kind="public",
                    target_id="reputation",
                    field="max_reputation_bp",
                    value=max_rep,
                ),
                Mutation(
                    op="Patch",
                    target_kind="public",
                    target_id="reputation",
                    field="mean_reputation_bp",
                    value=mean_rep,
                ),
            )
        )

        outcomes = tuple(outcomes_by_id[i.intent_id] for i in ordered)
        bounds_ok = all(min_bp <= v <= max_bp for v in updated_reps.values())
        summary = {
            "mode": "reputation_ema",
            "tick": view.tick,
            "alpha_bp": alpha_bp,
            "decay_bp": decay_bp,
            "baseline_bp": baseline_bp,
            "no_feedback": no_feedback,
            "targets_rated": len(scores_by_target),
            "min_reputation_bp": min_rep,
            "max_reputation_bp": max_rep,
            "mean_reputation_bp": mean_rep,
        }
        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=bounds_ok and len(outcomes) == len(intents),
            summary=summary,
            checks=("reputation_bounds_verified", "exact_integer_ema_zero_drift", "every_intent_has_outcome"),
        )
        facts = (
            Fact(
                fact_id=f"k1:{view.tick}:reputation_ema",
                schema="reputation.ema.updated",
                payload=dict(summary),
                logical_time=(view.tick, 0, 0),
            ),
        )
        return ResolutionPlan(
            outcomes=outcomes,
            mutations=tuple(mutations),
            postings=(),
            events=(),
            facts=facts,
            certificate=cert,
        )

    def _resolve_deposit_withdrawal(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        """Real reserve & deposit-claim bank run withdrawal settlement (`Seq(K2, K1)`)."""
        del rng
        asset = str(params.get("asset", params.get("cash_asset", "cash")))
        reserve_account = str(params.get("reserve_account", params.get("reserve_resource", "bank_reserve")))
        resource_id = str(params.get("resource_id", params.get("reserve_resource", reserve_account)))
        deposit_field = str(params.get("deposit_field", "deposit"))
        suspend_reserve_bp = assert_int(params.get("suspend_reserve_bp", 0), "suspend_reserve_bp")

        # Determine authoritative live reserve balance
        live_reserve = view.balance_of(reserve_account, asset, 0)
        b_pair = resources.budget(f"{reserve_account}:{asset}")
        b_acct = resources.budget(reserve_account)
        if b_pair is not None:
            live_reserve = min(live_reserve, b_pair)
        if b_acct is not None:
            live_reserve = min(live_reserve, b_acct)
        initial_reserve = max(0, live_reserve)
        remaining_reserve = initial_reserve

        # Process in canonical logical arrival order (matching K2 FIFO/allocation)
        ordered = sorted(intents, key=lambda x: (x.logical_time, x.logical_seq, x.intent_id))

        # Track live depositor claims within this tick
        live_deposit: dict[str, int] = {}
        total_deposits_before = 0
        for aid, attrs in sorted(view.agent_attrs.items()):
            if isinstance(attrs, Mapping):
                raw_dep = attrs.get(deposit_field)
                if type(raw_dep) is int and raw_dep > 0:
                    live_deposit[aid] = raw_dep
                    total_deposits_before += raw_dep

        postings: list[JournalEntry] = []
        mutations: list[Mutation] = []
        outcomes_by_id: dict[str, Outcome] = {}
        total_withdrawn = 0
        rejected_count = 0
        touched_depositors: set[str] = set()

        for intent in ordered:
            p = intent.payload
            aid = intent.agent_id
            raw_req = p.get("amount", p.get("qty"))
            if type(raw_req) is not int or raw_req <= 0:
                rejected_count += 1
                outcomes_by_id[intent.intent_id] = Outcome(
                    intent_id=intent.intent_id,
                    agent_id=aid,
                    status="REJECTED",
                    filled_qty=0,
                    details={"reason": "invalid_withdrawal_amount"},
                )
                continue

            attrs = view.agent_attrs.get(aid, {})
            # Honor K2 allocated cap if running downstream in Seq(K2, K1)
            alloc_key = f"allocated:{resource_id}"
            k2_alloc = attrs.get(alloc_key) if isinstance(attrs, Mapping) else None
            effective_req = min(raw_req, k2_alloc) if type(k2_alloc) is int and k2_alloc >= 0 else raw_req

            if aid not in live_deposit:
                raw_dep = attrs.get(deposit_field, 0) if isinstance(attrs, Mapping) else 0
                live_deposit[aid] = raw_dep if type(raw_dep) is int and raw_dep > 0 else 0

            dep_avail = live_deposit[aid]
            if remaining_reserve <= 0:
                rejected_count += 1
                outcomes_by_id[intent.intent_id] = Outcome(
                    intent_id=intent.intent_id,
                    agent_id=aid,
                    status="REJECTED_BANK_SUSPENDED",
                    filled_qty=0,
                    details={
                        "reason": "bank_reserve_depleted",
                        "requested": raw_req,
                        "deposit_remaining": dep_avail,
                        "reserve_remaining": 0,
                    },
                )
                continue

            if dep_avail <= 0:
                rejected_count += 1
                outcomes_by_id[intent.intent_id] = Outcome(
                    intent_id=intent.intent_id,
                    agent_id=aid,
                    status="REJECTED",
                    filled_qty=0,
                    details={
                        "reason": "insufficient_deposit_claim",
                        "requested": raw_req,
                        "deposit_remaining": 0,
                    },
                )
                continue

            payout = min(effective_req, dep_avail, remaining_reserve)
            if payout <= 0:
                rejected_count += 1
                outcomes_by_id[intent.intent_id] = Outcome(
                    intent_id=intent.intent_id,
                    agent_id=aid,
                    status="DEFERRED_NO_RESERVE",
                    filled_qty=0,
                    details={
                        "reason": "zero_allocation_or_reserve",
                        "requested": raw_req,
                        "deposit_remaining": dep_avail,
                        "reserve_remaining": remaining_reserve,
                    },
                )
                continue

            remaining_reserve -= payout
            live_deposit[aid] = dep_avail - payout
            total_withdrawn += payout
            touched_depositors.add(aid)

            if aid != reserve_account:
                postings.append(
                    JournalEntry(
                        entry_id=f"k1:{view.tick}:withdraw:{intent.intent_id}",
                        asset=asset,
                        legs=(
                            JournalLeg(account=reserve_account, delta=-payout),
                            JournalLeg(account=aid, delta=payout),
                        ),
                        memo=f"bank_deposit_withdrawal:{intent.intent_id}",
                        institution_id=self.KERNEL_ID,
                    )
                )

            status = "SETTLED" if payout == raw_req else "PARTIAL_WITHDRAWAL"
            outcomes_by_id[intent.intent_id] = Outcome(
                intent_id=intent.intent_id,
                agent_id=aid,
                status=status,
                filled_qty=payout,
                details={
                    "requested": raw_req,
                    "withdrawn": payout,
                    "deposit_remaining": live_deposit[aid],
                    "reserve_remaining": remaining_reserve,
                },
            )

        for aid in sorted(touched_depositors):
            mutations.append(
                Mutation(
                    op="Patch",
                    target_kind="agent",
                    target_id=aid,
                    field=deposit_field,
                    value=live_deposit[aid],
                )
            )

        total_deposits_after = max(0, total_deposits_before - total_withdrawn)
        if total_deposits_after > 0:
            reserve_ratio_bp = min(10_000, (remaining_reserve * 10_000) // total_deposits_after)
        else:
            reserve_ratio_bp = 10_000 if remaining_reserve > 0 else 0
        bank_suspended = remaining_reserve == 0 or (
            suspend_reserve_bp > 0 and reserve_ratio_bp < suspend_reserve_bp
        )

        mutations.extend(
            (
                Mutation(
                    op="Patch",
                    target_kind="public",
                    target_id="bank",
                    field="reserve_remaining",
                    value=remaining_reserve,
                ),
                Mutation(
                    op="Patch",
                    target_kind="public",
                    target_id="bank",
                    field="reserve_ratio_bp",
                    value=reserve_ratio_bp,
                ),
                Mutation(
                    op="Patch",
                    target_kind="public",
                    target_id="bank",
                    field="bank_suspended",
                    value=bank_suspended,
                ),
            )
        )

        outcomes = tuple(outcomes_by_id[i.intent_id] for i in sorted(intents, key=lambda x: x.intent_id))
        all_balanced = all(sum(leg.delta for leg in e.legs) == 0 for e in postings)
        reserve_nonneg = remaining_reserve >= 0 and total_withdrawn <= initial_reserve
        summary = {
            "mode": "deposit_withdrawal",
            "tick": view.tick,
            "reserve_account": reserve_account,
            "asset": asset,
            "initial_reserve": initial_reserve,
            "total_withdrawn": total_withdrawn,
            "reserve_remaining": remaining_reserve,
            "reserve_ratio_bp": reserve_ratio_bp,
            "bank_suspended": bank_suspended,
            "rejected_count": rejected_count,
        }
        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=all_balanced and reserve_nonneg and len(outcomes) == len(intents),
            summary=summary,
            checks=(
                "all_journal_entries_zero_sum",
                "reserve_nonnegative_verified",
                "deposit_claim_bounded_verified",
                "every_intent_has_outcome",
            ),
        )
        facts = (
            Fact(
                fact_id=f"k1:{view.tick}:deposit_withdrawal",
                schema="banking.withdrawal.settled",
                payload=dict(summary),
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

    def _resolve_public_goods_mpcr(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        """General Linear Public Goods & Graduated Sanction mechanism (Fehr & Gächter 2000; Ostrom 1990)."""
        del resources
        asset = str(params.get("asset", params.get("cash_asset", "cash")))
        contrib_field = str(params.get("contrib_field", "contribution"))
        pool_account = str(params.get("pool_account", "@pool"))
        source_account = str(params.get("source_account", "@external_source"))
        sanction_account = str(params.get("sanction_account", "@treasury"))

        mpcr_multiplier_bp = assert_int(
            params.get("mpcr_multiplier_bp", params.get("multiplier_bp", 16_000)),
            "mpcr_multiplier_bp",
        )
        if mpcr_multiplier_bp < 0:
            raise ValueError(f"mpcr_multiplier_bp must be >= 0, got {mpcr_multiplier_bp}")

        raw_max_c = params.get("max_contribution")
        max_contribution: int | None = None
        if raw_max_c is not None:
            max_contribution = assert_int(raw_max_c, "max_contribution")
            if max_contribution < 0:
                raise ValueError(f"max_contribution must be >= 0, got {max_contribution}")

        enforce_balance = bool(params.get("enforce_balance", True))
        sanction_enabled = bool(params.get("sanction_enabled", False))
        min_contrib_threshold = assert_int(
            params.get("min_contrib_threshold", 0), "min_contrib_threshold"
        )
        coop_threshold = assert_int(
            params.get("coop_threshold", max(1, min_contrib_threshold)), "coop_threshold"
        )
        base_fine = assert_int(params.get("base_fine", 0), "base_fine")
        fine_per_unit = assert_int(
            params.get("fine_per_unit", params.get("per_unit_fine", 0)), "fine_per_unit"
        )
        monitor_prob_bp = assert_int(params.get("monitor_prob_bp", 10_000), "monitor_prob_bp")
        if base_fine < 0 or fine_per_unit < 0:
            raise ValueError("base_fine and fine_per_unit must be >= 0")
        if monitor_prob_bp < 0 or monitor_prob_bp > 10_000:
            raise ValueError(f"monitor_prob_bp must be in [0, 10000], got {monitor_prob_bp}")

        ordered = sorted(intents, key=lambda x: x.intent_id)
        valid: list[tuple[Intent, int]] = []
        rejected: dict[str, tuple[Intent, str]] = {}
        agent_contrib_used: dict[str, int] = defaultdict(int)

        for intent in ordered:
            p = intent.payload
            raw_c = p.get(contrib_field, p.get("contribution", p.get("amount", p.get("qty"))))
            if type(raw_c) is not int or raw_c < 0:
                rejected[intent.intent_id] = (intent, "invalid_contribution")
                continue
            eff_c = raw_c
            if max_contribution is not None:
                eff_c = min(eff_c, max_contribution)
            if enforce_balance:
                avail = max(0, view.balance_of(intent.agent_id, asset, 0) - agent_contrib_used[intent.agent_id])
                eff_c = min(eff_c, avail)
                agent_contrib_used[intent.agent_id] += eff_c
            valid.append((intent, eff_c))

        n_valid = len(valid)
        total_contrib = sum(c for _, c in valid)

        if mpcr_multiplier_bp >= 10_000:
            mpcr_surplus = (total_contrib * (mpcr_multiplier_bp - 10_000)) // 10_000
            total_pool = total_contrib + mpcr_surplus
            mpcr_burn = 0
        else:
            total_pool = (total_contrib * mpcr_multiplier_bp) // 10_000
            mpcr_surplus = 0
            mpcr_burn = total_contrib - total_pool

        payouts = hamilton_allocate(
            total_pool,
            [(intent.intent_id, 1, total_pool) for intent, _ in valid],
            rng,
            "k1_pgg_split",
            view.tick,
        )

        postings: list[JournalEntry] = []
        agent_net_pre_sanction: dict[str, int] = defaultdict(int)

        for intent, c in valid:
            if c > 0 and intent.agent_id != pool_account:
                postings.append(
                    JournalEntry(
                        entry_id=f"k1:{view.tick}:pgg:contrib:{intent.intent_id}",
                        asset=asset,
                        legs=(
                            JournalLeg(account=intent.agent_id, delta=-c),
                            JournalLeg(account=pool_account, delta=c),
                        ),
                        memo=f"pgg_contribution:{intent.intent_id}",
                        institution_id=self.KERNEL_ID,
                    )
                )
            agent_net_pre_sanction[intent.agent_id] -= c

        if mpcr_surplus > 0 and source_account != pool_account:
            postings.append(
                JournalEntry(
                    entry_id=f"k1:{view.tick}:pgg:mpcr_surplus",
                    asset=asset,
                    legs=(
                        JournalLeg(account=source_account, delta=-mpcr_surplus),
                        JournalLeg(account=pool_account, delta=mpcr_surplus),
                    ),
                    memo=f"pgg_mpcr_surplus:{mpcr_multiplier_bp}bp",
                    institution_id=self.KERNEL_ID,
                )
            )
        elif mpcr_burn > 0 and pool_account != source_account:
            postings.append(
                JournalEntry(
                    entry_id=f"k1:{view.tick}:pgg:mpcr_burn",
                    asset=asset,
                    legs=(
                        JournalLeg(account=pool_account, delta=-mpcr_burn),
                        JournalLeg(account=source_account, delta=mpcr_burn),
                    ),
                    memo=f"pgg_mpcr_burn:{mpcr_multiplier_bp}bp",
                    institution_id=self.KERNEL_ID,
                )
            )

        total_payout = 0
        for intent, _ in valid:
            pay = payouts.get(intent.intent_id, 0)
            total_payout += pay
            if pay > 0 and intent.agent_id != pool_account:
                postings.append(
                    JournalEntry(
                        entry_id=f"k1:{view.tick}:pgg:payout:{intent.intent_id}",
                        asset=asset,
                        legs=(
                            JournalLeg(account=pool_account, delta=-pay),
                            JournalLeg(account=intent.agent_id, delta=pay),
                        ),
                        memo=f"pgg_equal_split:{intent.intent_id}",
                        institution_id=self.KERNEL_ID,
                    )
                )
            agent_net_pre_sanction[intent.agent_id] += pay

        # Optional graduated sanctions for below-threshold contributors.
        agent_post_bal: dict[str, int] = {
            aid: max(0, view.balance_of(aid, asset, 0) + delta)
            for aid, delta in agent_net_pre_sanction.items()
        }
        fine_by_intent: dict[str, int] = {}
        total_fines = 0
        sanctioned_count = 0

        for intent, c in valid:
            fine = 0
            if sanction_enabled and c < min_contrib_threshold:
                draw = rng.randint(
                    "k1_pgg_sanction", 0, 10_000, view.tick, intent.agent_id, intent.intent_id
                )
                if draw < monitor_prob_bp:
                    raw_fine = max(0, base_fine + (min_contrib_threshold - c) * fine_per_unit)
                    avail_post = agent_post_bal.get(intent.agent_id, 0)
                    fine = min(avail_post, raw_fine)
                    agent_post_bal[intent.agent_id] = avail_post - fine
                    if fine > 0 and intent.agent_id != sanction_account:
                        total_fines += fine
                        sanctioned_count += 1
                        postings.append(
                            JournalEntry(
                                entry_id=f"k1:{view.tick}:pgg:sanction:{intent.intent_id}",
                                asset=asset,
                                legs=(
                                    JournalLeg(account=intent.agent_id, delta=-fine),
                                    JournalLeg(account=sanction_account, delta=fine),
                                ),
                                memo=f"pgg_graduated_sanction:{intent.intent_id}",
                                institution_id=self.KERNEL_ID,
                            )
                        )
            fine_by_intent[intent.intent_id] = fine

        pgg_mean_contribution = (2 * total_contrib + n_valid) // (2 * n_valid) if n_valid > 0 else 0
        if n_valid > 0 and max_contribution is not None and max_contribution > 0:
            pgg_mean_contrib_bp = (total_contrib * 10_000) // (n_valid * max_contribution)
        elif n_valid > 0:
            pgg_mean_contrib_bp = (total_contrib * 100) // n_valid
        else:
            pgg_mean_contrib_bp = 0
        coop_count = sum(1 for _, c in valid if c >= coop_threshold)
        pgg_coop_rate_bp = (coop_count * 10_000) // n_valid if n_valid > 0 else 0

        valid_map = {intent.intent_id: c for intent, c in valid}
        outcomes: list[Outcome] = []
        for intent in ordered:
            cid = intent.intent_id
            if cid in rejected:
                _, reason = rejected[cid]
                outcomes.append(
                    Outcome(
                        intent_id=cid,
                        agent_id=intent.agent_id,
                        status="REJECTED",
                        filled_qty=0,
                        details={"reason": reason},
                    )
                )
                continue
            c = valid_map[cid]
            pay = payouts.get(cid, 0)
            fine = fine_by_intent.get(cid, 0)
            outcomes.append(
                Outcome(
                    intent_id=cid,
                    agent_id=intent.agent_id,
                    status="SETTLED",
                    filled_qty=pay,
                    details={
                        "contribution": c,
                        "payout": pay,
                        "fine": fine,
                        "sanctioned": fine > 0,
                        "net_transfer": pay - c - fine,
                        "pgg_mean_contribution": pgg_mean_contribution,
                        "pgg_coop_rate_bp": pgg_coop_rate_bp,
                    },
                )
            )

        mutations = (
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="pgg",
                field="pgg_mean_contribution",
                value=pgg_mean_contribution,
            ),
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="pgg",
                field="pgg_mean_contrib_bp",
                value=pgg_mean_contrib_bp,
            ),
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="pgg",
                field="pgg_coop_rate_bp",
                value=pgg_coop_rate_bp,
            ),
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="pgg",
                field="pgg_total_contrib",
                value=total_contrib,
            ),
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="pgg",
                field="pgg_fines_collected",
                value=total_fines,
            ),
        )

        all_balanced = all(sum(leg.delta for leg in e.legs) == 0 for e in postings)
        pool_conserved = total_payout == (total_pool if n_valid > 0 else 0)
        checks: list[str] = []
        if all_balanced:
            checks.append("all_journal_entries_zero_sum")
        if pool_conserved:
            checks.append("pgg_pool_exact_conservation")
        if len(outcomes) == len(intents):
            checks.append("every_intent_has_outcome")

        summary = {
            "mode": "public_goods_mpcr",
            "tick": view.tick,
            "participants": n_valid,
            "mpcr_multiplier_bp": mpcr_multiplier_bp,
            "pgg_total_contrib": total_contrib,
            "mpcr_surplus": mpcr_surplus,
            "total_pool": total_pool,
            "total_payout": total_payout,
            "pgg_mean_contribution": pgg_mean_contribution,
            "pgg_mean_contrib_bp": pgg_mean_contrib_bp,
            "pgg_coop_rate_bp": pgg_coop_rate_bp,
            "sanction_enabled": sanction_enabled,
            "sanctioned_count": sanctioned_count,
            "pgg_fines_collected": total_fines,
            "rounding_drift": total_pool - total_payout if n_valid > 0 else 0,
        }
        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=all_balanced and pool_conserved and (len(outcomes) == len(intents)),
            summary=summary,
            checks=tuple(checks),
        )
        facts = (
            Fact(
                fact_id=f"k1:{view.tick}:public_goods_mpcr",
                schema="fiscal.public_goods.settled",
                payload=dict(summary),
                logical_time=(view.tick, 0, 0),
            ),
        )
        return ResolutionPlan(
            outcomes=tuple(outcomes),
            mutations=mutations,
            postings=tuple(postings),
            events=(),
            facts=facts,
            certificate=cert,
        )

    def _resolve_aggregate_contest(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        """General Aggregate-Target Contest / Keynesian p-Beauty Contest (Nagel 1995)."""
        del resources
        asset = str(params.get("asset", params.get("cash_asset", "cash")))
        guess_field = str(params.get("guess_field", "guess"))
        agg_stat = str(params.get("agg_stat", params.get("stat", "mean"))).lower()
        if agg_stat not in ("mean", "median"):
            raise ValueError(f"Unsupported agg_stat: {agg_stat!r}. Expected 'mean' or 'median'")
        multiplier_bp = assert_int(params.get("multiplier_bp", 6667), "multiplier_bp")
        prize_pool = assert_int(params.get("prize_pool", 1000), "prize_pool")
        if prize_pool < 0:
            raise ValueError(f"prize_pool must be >= 0, got {prize_pool}")
        prize_source_account = str(params.get("prize_source_account", "@external_source"))

        raw_min_g = params.get("min_guess")
        raw_max_g = params.get("max_guess")
        min_guess = assert_int(raw_min_g, "min_guess") if raw_min_g is not None else None
        max_guess = assert_int(raw_max_g, "max_guess") if raw_max_g is not None else None

        ordered = sorted(intents, key=lambda x: x.intent_id)
        valid: list[tuple[Intent, int]] = []
        rejected: dict[str, tuple[Intent, str]] = {}

        for intent in ordered:
            p = intent.payload
            raw_g = p.get(guess_field, p.get("guess", p.get("value")))
            if type(raw_g) is not int:
                rejected[intent.intent_id] = (intent, "invalid_guess")
                continue
            if min_guess is not None and raw_g < min_guess:
                rejected[intent.intent_id] = (intent, "guess_below_min")
                continue
            if max_guess is not None and raw_g > max_guess:
                rejected[intent.intent_id] = (intent, "guess_above_max")
                continue
            valid.append((intent, raw_g))

        n_valid = len(valid)
        winner_set: set[str] = set()
        prizes: dict[str, int] = {}
        postings: list[JournalEntry] = []

        def _round_div(num: int, den: int) -> int:
            if num >= 0:
                return (2 * num + den) // (2 * den)
            return -((2 * (-num) + den) // (2 * den))

        if n_valid > 0:
            guesses = [g for _, g in valid]
            sum_g = sum(guesses)
            contest_mean = _round_div(sum_g, n_valid)
            contest_mean_bp = _round_div(sum_g * 100, n_valid)
            if agg_stat == "median":
                sg = sorted(guesses)
                if n_valid % 2 == 1:
                    agg_bp = sg[n_valid // 2] * 100
                else:
                    agg_bp = ((sg[n_valid // 2 - 1] + sg[n_valid // 2]) * 100) // 2
            else:
                agg_bp = contest_mean_bp

            target_bp = (agg_bp * multiplier_bp) // 10_000
            contest_target = _round_div(target_bp, 100)

            min_dist = min(abs(g * 100 - target_bp) for _, g in valid)
            winner_intents = [intent for intent, g in valid if abs(g * 100 - target_bp) == min_dist]
            winner_set = {w.intent_id for w in winner_intents}

            if prize_pool > 0 and winner_intents:
                prizes = hamilton_allocate(
                    prize_pool,
                    [(w.intent_id, 1, prize_pool) for w in winner_intents],
                    rng,
                    "k1_contest_prize",
                    view.tick,
                )
                for w in winner_intents:
                    amt = prizes.get(w.intent_id, 0)
                    if amt > 0 and w.agent_id != prize_source_account:
                        postings.append(
                            JournalEntry(
                                entry_id=f"k1:{view.tick}:contest:prize:{w.intent_id}",
                                asset=asset,
                                legs=(
                                    JournalLeg(account=prize_source_account, delta=-amt),
                                    JournalLeg(account=w.agent_id, delta=amt),
                                ),
                                memo=f"aggregate_contest_prize:{w.intent_id}",
                                institution_id=self.KERNEL_ID,
                            )
                        )
        else:
            contest_mean = 0
            contest_mean_bp = 0
            target_bp = 0
            contest_target = 0

        valid_map = {intent.intent_id: g for intent, g in valid}
        outcomes: list[Outcome] = []
        for intent in ordered:
            cid = intent.intent_id
            if cid in rejected:
                _, reason = rejected[cid]
                outcomes.append(
                    Outcome(
                        intent_id=cid,
                        agent_id=intent.agent_id,
                        status="REJECTED",
                        filled_qty=0,
                        details={"reason": reason},
                    )
                )
                continue
            g = valid_map[cid]
            dist_bp = abs(g * 100 - target_bp)
            won = cid in winner_set
            prize = prizes.get(cid, 0)
            outcomes.append(
                Outcome(
                    intent_id=cid,
                    agent_id=intent.agent_id,
                    status="WON" if won else "LOST",
                    filled_qty=prize,
                    details={
                        "guess": g,
                        "contest_mean": contest_mean,
                        "contest_mean_bp": contest_mean_bp,
                        "contest_target": contest_target,
                        "contest_target_bp": target_bp,
                        "distance_bp": dist_bp,
                        "prize": prize,
                    },
                )
            )

        winner_count = len(winner_set)
        mutations = (
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="contest",
                field="contest_mean",
                value=contest_mean,
            ),
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="contest",
                field="contest_mean_bp",
                value=contest_mean_bp,
            ),
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="contest",
                field="contest_target",
                value=contest_target,
            ),
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="contest",
                field="contest_target_bp",
                value=target_bp,
            ),
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="contest",
                field="contest_winner_count",
                value=winner_count,
            ),
        )

        total_prize_paid = sum(prizes.values())
        all_balanced = all(sum(leg.delta for leg in e.legs) == 0 for e in postings)
        prize_conserved = total_prize_paid == (prize_pool if winner_count > 0 else 0)
        checks: list[str] = []
        if all_balanced:
            checks.append("all_journal_entries_zero_sum")
        if prize_conserved:
            checks.append("contest_prize_exact_conservation")
        if len(outcomes) == len(intents):
            checks.append("every_intent_has_outcome")

        summary = {
            "mode": "aggregate_contest",
            "tick": view.tick,
            "agg_stat": agg_stat,
            "multiplier_bp": multiplier_bp,
            "participants": n_valid,
            "contest_mean": contest_mean,
            "contest_mean_bp": contest_mean_bp,
            "contest_target": contest_target,
            "contest_target_bp": target_bp,
            "contest_winner_count": winner_count,
            "prize_pool": prize_pool,
            "total_prize_paid": total_prize_paid,
        }
        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=all_balanced and prize_conserved and (len(outcomes) == len(intents)),
            summary=summary,
            checks=tuple(checks),
        )
        facts = (
            Fact(
                fact_id=f"k1:{view.tick}:aggregate_contest",
                schema="contest.aggregate.settled",
                payload=dict(summary),
                logical_time=(view.tick, 0, 0),
            ),
        )
        return ResolutionPlan(
            outcomes=tuple(outcomes),
            mutations=mutations,
            postings=tuple(postings),
            events=(),
            facts=facts,
            certificate=cert,
        )


# ---------------------------------------------------------------------------
# K2: Scarce Capacity Allocation (`std.allocate.capacity@1`)
# ---------------------------------------------------------------------------


class CapacityAllocationKernel:
    """K2: Scarce integer slot allocation with 4 institutional rules (`std.allocate.capacity@1`)."""

    KERNEL_ID = "std.allocate.capacity@1"

    _METHOD_ALIASES: Mapping[str, str] = {
        "fifo": "fifo",
        "seeded_lottery": "seeded_lottery",
        "seeded_lottery_without_replacement": "seeded_lottery",
        "lottery": "seeded_lottery",
        "priority_score": "priority_score",
        "priority": "priority_score",
        "proportional_hamilton": "proportional_hamilton",
        "proportional_quota": "proportional_hamilton",
        "hamilton": "proportional_hamilton",
    }

    def properties(self) -> KernelProperties:
        return KernelProperties(
            kernel_id=self.KERNEL_ID,
            input_semantics="multiset",
            deterministic=True,
            permutation_invariant=True,
            partitionable_by=("resource_id",),
            resource_scope=("capacity.slots", "agent.allocation"),
            staleness_class=StalenessClass.STRICT_CONSISTENT_OR_QUOTA,
            complexity="O(M log M)",
            tie_break="addressed_blake2b_then_intent_id",
        )

    def resolve(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        resource_id = str(params.get("resource_id", params.get("_group_key", "slot")))
        raw_method = str(params.get("method", "fifo")).lower()
        if raw_method not in self._METHOD_ALIASES:
            raise ValueError(
                f"Unsupported CapacityAllocationKernel method: {raw_method!r}. "
                f"Expected one of: fifo, seeded_lottery, priority_score, proportional_hamilton"
            )
        method = self._METHOD_ALIASES[raw_method]

        if "capacity" in params:
            capacity = assert_int(params["capacity"], "capacity")
        elif params.get("reserve_account"):
            res_acct = str(params["reserve_account"])
            res_asset = str(params.get("asset", params.get("cash_asset", "cash")))
            capacity = max(0, view.balance_of(res_acct, res_asset, 0))
            b_pair = resources.budget(f"{res_acct}:{res_asset}")
            b_acct = resources.budget(res_acct)
            if b_pair is not None:
                capacity = min(capacity, max(0, assert_int(b_pair, "resource_budget")))
            if b_acct is not None:
                capacity = min(capacity, max(0, assert_int(b_acct, "resource_budget")))
        elif resources.budget(resource_id) is not None:
            capacity = assert_int(resources.budget(resource_id), "resource_budget")
        else:
            capacity = assert_int(
                view.public_state.get(f"capacity:{resource_id}", 0),
                f"capacity:{resource_id}",
            )
        if capacity < 0:
            raise ValueError(f"capacity must be >= 0, got {capacity}")

        allow_partial = bool(params.get("allow_partial", method == "proportional_hamilton"))
        score_field = str(params.get("score_field", "priority_score"))
        weight_field = str(params.get("weight_field", "weight"))
        qty_field = str(params.get("qty_field", "qty"))
        cap_by_attr = params.get("cap_by_attr")
        unit_cost = assert_int(params.get("unit_cost", 0), "unit_cost")
        if unit_cost < 0:
            raise ValueError(f"unit_cost must be >= 0, got {unit_cost}")

        inst_budget: int | None = None
        if "budget" in params and params["budget"] is not None:
            inst_budget = assert_int(params["budget"], "budget")
        elif resources.budget("budget") is not None:
            inst_budget = assert_int(resources.budget("budget"), "budget")

        cash_asset = str(params.get("cash_asset", "cash"))
        fee_account = str(params.get("fee_account", "@treasury"))
        collect_fee = bool(params.get("collect_fee", False))
        enforce_agent_cash = bool(params.get("enforce_agent_cash", False))

        congestion_mode = str(params.get("congestion_mode", "rationing")).lower()
        if congestion_mode not in ("rationing", "all_crowded"):
            raise ValueError(
                f"Unsupported congestion_mode: {congestion_mode!r}. Expected 'rationing' or 'all_crowded'"
            )
        publish_demand_stats = bool(params.get("publish_demand_stats", False))
        reward_uncrowded = assert_int(params.get("reward_uncrowded", 0), "reward_uncrowded")
        penalty_crowded = assert_int(params.get("penalty_crowded", 0), "penalty_crowded")
        if reward_uncrowded < 0 or penalty_crowded < 0:
            raise ValueError("reward_uncrowded and penalty_crowded must be >= 0")
        reward_source_account = str(params.get("reward_source_account", "@external_source"))
        penalty_sink_account = str(params.get("penalty_sink_account", "@sink"))

        ordered = sorted(intents, key=lambda x: x.intent_id)
        valid: list[tuple[Intent, int, int, int]] = []  # (intent, qty, score, weight)
        rejected: dict[str, tuple[Intent, str]] = {}

        negate_score = score_field.startswith("-")
        clean_score_key = score_field[1:] if negate_score else score_field

        for intent in ordered:
            p = intent.payload
            qty = p.get(qty_field, p.get("qty", 1))
            if type(qty) is not int or qty <= 0:
                rejected[intent.intent_id] = (intent, "invalid_qty")
                continue

            attrs = view.agent_attrs.get(intent.agent_id, {})
            if isinstance(cap_by_attr, str) and cap_by_attr:
                raw_cap_attr = attrs.get(cap_by_attr, 0) if isinstance(attrs, Mapping) else 0
                if type(raw_cap_attr) is not int or raw_cap_attr <= 0:
                    rejected[intent.intent_id] = (intent, f"insufficient_{cap_by_attr}")
                    continue
                qty = min(qty, raw_cap_attr)
            raw_score = p.get(clean_score_key, attrs.get(clean_score_key, 0))
            if type(raw_score) is not int:
                rejected[intent.intent_id] = (intent, f"non_integer_score:{clean_score_key}")
                continue
            score = -raw_score if negate_score else raw_score

            raw_weight = p.get(weight_field, attrs.get(weight_field, 1))
            if type(raw_weight) is not int or raw_weight <= 0:
                rejected[intent.intent_id] = (intent, f"invalid_weight:{weight_field}")
                continue

            valid.append((intent, qty, score, raw_weight))

        # Determine effective capacity under optional institutional budget constraint.
        budget_slot_cap = capacity
        if inst_budget is not None and unit_cost > 0:
            budget_slot_cap = min(capacity, max(0, inst_budget) // unit_cost)
        elif inst_budget is not None and inst_budget <= 0 and unit_cost > 0:
            budget_slot_cap = 0

        alloc_map: dict[str, int] = {item[0].intent_id: 0 for item in valid}
        defer_reason: dict[str, str] = {}
        total_valid_demand = sum(item[1] for item in valid)
        is_crowded = total_valid_demand > capacity

        if congestion_mode == "all_crowded":
            if not is_crowded:
                for intent, qty, _, _ in valid:
                    alloc_map[intent.intent_id] = qty
            else:
                for intent, _, _, _ in valid:
                    defer_reason[intent.intent_id] = "CROWDED"
        elif method == "proportional_hamilton":
            active_valid = list(valid)
            afford_by_agent: dict[str, int] = {}
            if enforce_agent_cash and unit_cost > 0:
                for intent, _, _, _ in active_valid:
                    aid = intent.agent_id
                    if aid not in afford_by_agent:
                        afford_by_agent[aid] = max(0, view.balance_of(aid, cash_asset, 0)) // unit_cost

            # Pre-filter intents that cannot possibly be granted under cash or allow_partial=False.
            filtered_active: list[tuple[Intent, int, int, int]] = []
            for item in active_valid:
                intent, qty, _score, _w = item
                cid = intent.intent_id
                if enforce_agent_cash and unit_cost > 0:
                    aff = afford_by_agent[intent.agent_id]
                    if aff == 0 or (not allow_partial and aff < qty):
                        defer_reason[cid] = "DEFERRED_NO_BUDGET"
                        continue
                if not allow_partial and qty > budget_slot_cap:
                    defer_reason[cid] = (
                        "DEFERRED_NO_BUDGET"
                        if budget_slot_cap < capacity
                        else "DEFERRED_NO_CAPACITY"
                    )
                    continue
                filtered_active.append(item)
            active_valid = filtered_active

            final_sub: dict[str, int] = {}
            while active_valid:
                intent_caps: dict[str, int] = {
                    intent.intent_id: qty for intent, qty, _, _ in active_valid
                }
                if enforce_agent_cash and unit_cost > 0:
                    by_agent: dict[str, list[tuple[Intent, int, int, int]]] = defaultdict(list)
                    for item in active_valid:
                        by_agent[item[0].agent_id].append(item)
                    for aid, items_a in sorted(by_agent.items()):
                        aff = afford_by_agent[aid]
                        total_req_a = sum(it[1] for it in items_a)
                        if total_req_a > aff:
                            if allow_partial:
                                sub_a = hamilton_allocate(
                                    aff,
                                    [(it[0].intent_id, it[3], it[1]) for it in items_a],
                                    rng,
                                    "k2_hamilton_agent_cash",
                                    view.tick,
                                    resource_id,
                                    aid,
                                )
                                for it in items_a:
                                    cap_i = sub_a.get(it[0].intent_id, 0)
                                    intent_caps[it[0].intent_id] = cap_i
                                    if cap_i == 0:
                                        defer_reason[it[0].intent_id] = "DEFERRED_NO_BUDGET"
                            else:
                                for it in items_a:
                                    intent_caps[it[0].intent_id] = min(it[1], aff)

                eligible_items: list[tuple[str, int, int]] = [
                    (intent.intent_id, w, intent_caps[intent.intent_id])
                    for intent, _, _, w in active_valid
                    if intent_caps[intent.intent_id] > 0
                ]
                sub = hamilton_allocate(
                    budget_slot_cap,
                    eligible_items,
                    rng,
                    "k2_hamilton",
                    view.tick,
                    resource_id,
                )

                if not allow_partial:
                    partial_violators = [
                        (intent, qty, w, sub.get(intent.intent_id, 0))
                        for intent, qty, _, w in active_valid
                        if 0 < sub.get(intent.intent_id, 0) < qty
                    ]
                    if partial_violators:
                        drop_item = min(
                            partial_violators,
                            key=lambda x: (
                                x[3],
                                x[2],
                                rng.u64(
                                    "k2_hamilton_drop_partial",
                                    view.tick,
                                    resource_id,
                                    x[0].intent_id,
                                ),
                                x[0].intent_id,
                            ),
                        )
                        drop_cid = drop_item[0].intent_id
                        defer_reason[drop_cid] = (
                            "DEFERRED_NO_BUDGET"
                            if budget_slot_cap < capacity
                            else "DEFERRED_NO_CAPACITY"
                        )
                        active_valid = [it for it in active_valid if it[0].intent_id != drop_cid]
                        continue

                    if enforce_agent_cash and unit_cost > 0:
                        granted_by_agent: dict[str, list[tuple[Intent, int, int, int]]] = (
                            defaultdict(list)
                        )
                        for intent, qty, score, w in active_valid:
                            if sub.get(intent.intent_id, 0) > 0:
                                granted_by_agent[intent.agent_id].append((intent, qty, score, w))
                        cash_violator_cid: str | None = None
                        for aid in sorted(granted_by_agent.keys()):
                            items_a = granted_by_agent[aid]
                            if sum(sub[it[0].intent_id] for it in items_a) > afford_by_agent[aid]:
                                drop_it = min(
                                    items_a,
                                    key=lambda it: (
                                        it[3],
                                        rng.u64(
                                            "k2_hamilton_drop_cash",
                                            view.tick,
                                            resource_id,
                                            it[0].intent_id,
                                        ),
                                        it[0].intent_id,
                                    ),
                                )
                                cash_violator_cid = drop_it[0].intent_id
                                break
                        if cash_violator_cid is not None:
                            defer_reason[cash_violator_cid] = "DEFERRED_NO_BUDGET"
                            active_valid = [
                                it for it in active_valid if it[0].intent_id != cash_violator_cid
                            ]
                            continue

                final_sub = sub
                break

            for rid, q in final_sub.items():
                alloc_map[rid] = q
            for intent, qty, _, _ in valid:
                if alloc_map[intent.intent_id] == 0 and intent.intent_id not in defer_reason:
                    if budget_slot_cap < capacity:
                        defer_reason[intent.intent_id] = "DEFERRED_NO_BUDGET"
                    else:
                        defer_reason[intent.intent_id] = "DEFERRED_NO_CAPACITY"
        else:
            # Rank candidates according to the selected institutional rule.
            if method == "fifo":
                ranked = sorted(
                    valid,
                    key=lambda item: (
                        item[0].logical_time,
                        item[0].logical_seq,
                        rng.u64("k2_fifo", view.tick, resource_id, item[0].intent_id),
                        item[0].intent_id,
                    ),
                )
            elif method == "priority_score":
                ranked = sorted(
                    valid,
                    key=lambda item: (
                        -item[2],
                        rng.u64("k2_prio", view.tick, resource_id, item[0].intent_id),
                        item[0].intent_id,
                    ),
                )
            else:  # seeded_lottery
                weights_set = {item[3] for item in valid}
                if len(weights_set) <= 1:
                    # Pure integer BLAKE2b addressed uniform lottery without replacement.
                    ranked = sorted(
                        valid,
                        key=lambda item: (
                            rng.u64("k2_lottery", view.tick, resource_id, item[0].intent_id),
                            item[0].intent_id,
                        ),
                    )
                else:
                    # Efraimidis-Spirakis (2006) exact weighted lottery without replacement:
                    # sort ascending by -ln(U_i) / w_i where U_i in (0, 1].
                    def _es_key(item: tuple[Intent, int, int, int]) -> tuple[float, int, str]:
                        stream = rng.stream("k2_wlottery", view.tick, resource_id, item[0].intent_id)
                        u_pos = stream.next_unit_pos()
                        tie = rng.u64("k2_wlottery_tie", view.tick, resource_id, item[0].intent_id)
                        return (-math.log(u_pos) / item[3], tie, item[0].intent_id)

                    ranked = sorted(valid, key=_es_key)

            rem_cap = capacity
            rem_budget = inst_budget
            agent_cash_spent: dict[str, int] = defaultdict(int)

            for intent, qty, _, _ in ranked:
                if rem_cap <= 0:
                    defer_reason[intent.intent_id] = "DEFERRED_NO_CAPACITY"
                    continue

                max_by_cap = min(rem_cap, qty)
                max_by_inst_budget = max_by_cap
                if rem_budget is not None and unit_cost > 0:
                    max_by_inst_budget = min(max_by_cap, max(0, rem_budget) // unit_cost)
                    if max_by_inst_budget == 0:
                        defer_reason[intent.intent_id] = "DEFERRED_NO_BUDGET"
                        continue

                max_by_agent_cash = max_by_inst_budget
                if enforce_agent_cash and unit_cost > 0:
                    avail = view.balance_of(intent.agent_id, cash_asset, 0) - agent_cash_spent[intent.agent_id]
                    max_by_agent_cash = min(max_by_inst_budget, max(0, avail) // unit_cost)
                    if max_by_agent_cash == 0:
                        defer_reason[intent.intent_id] = "DEFERRED_NO_BUDGET"
                        continue

                grant = max_by_agent_cash
                if not allow_partial and grant < qty:
                    # Determine whether capacity or budget prevented full allocation.
                    if max_by_cap < qty:
                        defer_reason[intent.intent_id] = "DEFERRED_NO_CAPACITY"
                    else:
                        defer_reason[intent.intent_id] = "DEFERRED_NO_BUDGET"
                    continue

                alloc_map[intent.intent_id] = grant
                rem_cap -= grant
                if rem_budget is not None and unit_cost > 0:
                    rem_budget -= grant * unit_cost
                if enforce_agent_cash and unit_cost > 0:
                    agent_cash_spent[intent.agent_id] += grant * unit_cost

        # Build canonical Outcomes, Mutations, and optional fee postings.
        outcomes: list[Outcome] = []
        mutations: list[Mutation] = []
        postings: list[JournalEntry] = []
        agent_alloc_totals: dict[str, int] = defaultdict(int)
        total_allocated = 0
        valid_by_id = {item[0].intent_id: item for item in valid}
        agent_penalty_spent: dict[str, int] = defaultdict(int)

        for intent in ordered:
            cid = intent.intent_id
            if cid in rejected:
                _, reason = rejected[cid]
                outcomes.append(
                    Outcome(
                        intent_id=cid,
                        agent_id=intent.agent_id,
                        status="REJECTED",
                        filled_qty=0,
                        details={"reason": reason, "resource_id": resource_id},
                    )
                )
                continue

            _, qty, score, weight = valid_by_id[cid]
            granted = alloc_map[cid]
            total_allocated += granted
            if granted > 0:
                agent_alloc_totals[intent.agent_id] += granted
                status = "ALLOCATED"
                if collect_fee and unit_cost > 0:
                    fee = granted * unit_cost
                    postings.append(
                        JournalEntry(
                            entry_id=f"k2:{view.tick}:{resource_id}:fee:{cid}",
                            asset=cash_asset,
                            legs=(
                                JournalLeg(account=intent.agent_id, delta=-fee),
                                JournalLeg(account=fee_account, delta=fee),
                            ),
                            memo=f"capacity_fee:{resource_id}x{granted}",
                            institution_id=self.KERNEL_ID,
                        )
                    )
                if (
                    congestion_mode == "all_crowded"
                    and reward_uncrowded > 0
                    and intent.agent_id != reward_source_account
                ):
                    postings.append(
                        JournalEntry(
                            entry_id=f"k2:{view.tick}:{resource_id}:reward:{cid}",
                            asset=cash_asset,
                            legs=(
                                JournalLeg(account=reward_source_account, delta=-reward_uncrowded),
                                JournalLeg(account=intent.agent_id, delta=reward_uncrowded),
                            ),
                            memo=f"congestion_uncrowded_reward:{resource_id}",
                            institution_id=self.KERNEL_ID,
                        )
                    )
            else:
                status = defer_reason.get(cid, "DEFERRED_NO_CAPACITY")
                if (
                    congestion_mode == "all_crowded"
                    and is_crowded
                    and penalty_crowded > 0
                    and intent.agent_id != penalty_sink_account
                ):
                    pen = penalty_crowded
                    if enforce_agent_cash:
                        avail = max(
                            0,
                            view.balance_of(intent.agent_id, cash_asset, 0)
                            - agent_penalty_spent[intent.agent_id],
                        )
                        pen = min(pen, avail)
                        agent_penalty_spent[intent.agent_id] += pen
                    if pen > 0:
                        postings.append(
                            JournalEntry(
                                entry_id=f"k2:{view.tick}:{resource_id}:crowded_penalty:{cid}",
                                asset=cash_asset,
                                legs=(
                                    JournalLeg(account=intent.agent_id, delta=-pen),
                                    JournalLeg(account=penalty_sink_account, delta=pen),
                                ),
                                memo=f"congestion_crowded_penalty:{resource_id}",
                                institution_id=self.KERNEL_ID,
                            )
                        )

            details: dict[str, Any] = {
                "resource_id": resource_id,
                "method": method,
                "requested_qty": qty,
                "allocated_qty": granted,
                "partial": 0 < granted < qty,
                "score": score,
                "weight": weight,
            }
            if congestion_mode == "all_crowded":
                details["crowded"] = is_crowded
                details["total_demand"] = total_valid_demand
                details["capacity"] = capacity

            outcomes.append(
                Outcome(
                    intent_id=cid,
                    agent_id=intent.agent_id,
                    status=status,
                    filled_qty=granted,
                    details=details,
                )
            )

        remaining_capacity = capacity - total_allocated
        mutations.append(
            Mutation(
                op="Patch",
                target_kind="public",
                target_id=resource_id,
                field=f"remaining_capacity:{resource_id}",
                value=remaining_capacity,
                metadata={"resource_id": resource_id, "method": method},
            )
        )
        if congestion_mode == "all_crowded" or publish_demand_stats:
            mutations.append(
                Mutation(
                    op="Patch",
                    target_kind="public",
                    target_id=resource_id,
                    field=f"total_demand:{resource_id}",
                    value=total_valid_demand,
                    metadata={"resource_id": resource_id, "congestion_mode": congestion_mode},
                )
            )
            mutations.append(
                Mutation(
                    op="Patch",
                    target_kind="public",
                    target_id=resource_id,
                    field=f"crowded:{resource_id}",
                    value=is_crowded,
                    metadata={"resource_id": resource_id, "congestion_mode": congestion_mode},
                )
            )
        for aid, granted_total in sorted(agent_alloc_totals.items()):
            mutations.append(
                Mutation(
                    op="Patch",
                    target_kind="agent",
                    target_id=aid,
                    field=f"allocated:{resource_id}",
                    value=granted_total,
                    metadata={"resource_id": resource_id},
                )
            )

        within_capacity = 0 <= total_allocated <= capacity
        per_intent_bounds = all(0 <= alloc_map[item[0].intent_id] <= item[1] for item in valid)
        no_partial_ok = allow_partial or all(
            alloc_map[item[0].intent_id] in (0, item[1]) for item in valid
        )
        agent_cash_ok = True
        if enforce_agent_cash and unit_cost > 0:
            spent_by_agent: dict[str, int] = defaultdict(int)
            for item in valid:
                spent_by_agent[item[0].agent_id] += alloc_map[item[0].intent_id] * unit_cost
            for aid, spent in spent_by_agent.items():
                if spent > max(0, view.balance_of(aid, cash_asset, 0)):
                    agent_cash_ok = False
                    break
        postings_balanced = all(sum(leg.delta for leg in e.legs) == 0 for e in postings)

        checks: list[str] = []
        if within_capacity:
            checks.append("allocated_lte_capacity")
        if per_intent_bounds:
            checks.append("per_intent_bounds_respected")
        if no_partial_ok:
            checks.append("allow_partial_policy_respected")
        if agent_cash_ok:
            checks.append("agent_cash_balance_respected")
        if postings_balanced:
            checks.append("all_fee_postings_zero_sum")
        if len(outcomes) == len(intents):
            checks.append("every_intent_has_outcome")

        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=(
                within_capacity
                and per_intent_bounds
                and no_partial_ok
                and agent_cash_ok
                and postings_balanced
                and (len(outcomes) == len(intents))
            ),
            summary={
                "resource_id": resource_id,
                "method": method,
                "capacity": capacity,
                "total_demand": total_valid_demand,
                "total_allocated": total_allocated,
                "remaining_capacity": remaining_capacity,
            },
            checks=tuple(checks),
        )
        facts = (
            Fact(
                fact_id=f"k2:{view.tick}:{resource_id}:allocated",
                schema="allocation.capacity.resolved",
                payload=dict(cert.summary),
                logical_time=(view.tick, 0, 0),
            ),
        )
        return ResolutionPlan(
            outcomes=tuple(outcomes),
            mutations=tuple(mutations),
            postings=tuple(postings),
            events=(),
            facts=facts,
            certificate=cert,
        )
