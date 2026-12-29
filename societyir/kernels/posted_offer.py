"""K12: Deterministic Posted-Offer Discrete-Choice Matching Kernel (`std.match.posted_offer@1`).

Pure, permutation-invariant, exact-integer-conserved multi-round posted-offer market
clearing kernel supporting:
- `price_direction`: `"lower_is_better"` (goods, loans, hiring wages) or
  `"higher_is_better"` (deposits, job offers to workers).
- Kahneman-Tversky log-loss-aversion attraction with optional attribute/brand bonus:
      rel = ln(p_ref / p_j)  [lower_is_better]   or   ln(p_j / p_ref)  [higher_is_better]
      u_price = rel if rel >= 0 else loss_aversion * rel
              = rel - (loss_aversion - 1) * max(0, -rel)
- Exact Plackett-Luce without-replacement preference ranking via per-(seeker, provider)
  addressed Gumbel-max keys (`AddressedRNG`), strictly invariant to intent and provider order.
- Multi-round (`max_rounds`) provider clearing sorted strictly by descending
  `(provider_priority_field, tie_u64, intent_id)`.
- `fill_policy`:
  * `"unit_slot"` (labor matching + `employment` contract creation)
  * `"budget_all_or_nothing"` (goods clearing + optional VAT leg -> `@tax_pool`)
  * `"budget_partial"` (partial goods clearing + optional VAT leg -> `@tax_pool`)
  * `"pool_all_or_nothing"` (bank loans capped by pool & cash + `loan` contract creation)
  * `"uncapped_deposit"` (deposits + `deposit` contract creation/top-up)
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from societyir.experiment.random_streams import AddressedRNG
from societyir.kernels.protocol import (
    FrozenView,
    ResourceEnvelope,
    assert_int,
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

__all__ = ["PostedOfferKernel"]

_VALID_DIRECTIONS = frozenset({"lower_is_better", "higher_is_better"})
_VALID_FILL_POLICIES = frozenset(
    {
        "unit_slot",
        "budget_all_or_nothing",
        "budget_partial",
        "pool_all_or_nothing",
        "uncapped_deposit",
    }
)
_VALID_VAT_PAYERS = frozenset({"seller", "buyer"})
_DEFAULT_SEEK_SIDES = frozenset({"SEEK", "APPLY", "BUY", "BORROW", "DEPOSIT", "BID", "HIRE_SEEK"})
_DEFAULT_POST_SIDES = frozenset({"POST", "OFFER", "SELL", "LEND", "ACCEPT_DEPOSIT", "ASK", "HIRE_POST"})


def _to_float_safe(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or val is None:
        return default
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else default
    return default


def _extract_score(attrs: Mapping[str, Any], payload: Mapping[str, Any], field: str) -> float:
    if field in payload and not isinstance(payload[field], bool) and isinstance(payload[field], (int, float)):
        return float(payload[field])
    if field in attrs and not isinstance(attrs[field], bool) and isinstance(attrs[field], (int, float)):
        return float(attrs[field])
    # Sensible alias fallback between beta_bp and beta
    if field == "beta_bp" and "beta" in attrs and isinstance(attrs["beta"], (int, float)):
        return float(attrs["beta"]) * 10_000.0
    if field == "beta" and "beta_bp" in attrs and isinstance(attrs["beta_bp"], (int, float)):
        return float(attrs["beta_bp"]) / 10_000.0
    return 0.0


def _gumbel_open_unit(u64_val: int) -> float:
    """Map u64 strictly into (0, 1) and return standard Gumbel(0, 1) sample."""
    u = (((u64_val & 0xFFFFFFFFFFFFFFFF) >> 11) + 0.5) * (1.0 / (1 << 53))
    return -math.log(-math.log(u))


@dataclass
class _ProviderOffer:
    provider_id: str
    intent_id: str | None
    price: int
    capacity: int
    pool_limit: int
    rate_bp: int
    brand_score: float
    goods_asset: str
    term_ticks: int


@dataclass
class _SeekerRequest:
    intent: Intent
    agent_id: str
    qty: int
    budget: int
    amount: int
    ref_price: int
    beta: float
    wealth_score: float
    priority_score: float
    term_ticks: int
    target_sector: str


class PostedOfferKernel:
    """K12: Pure, permutation-invariant posted-offer discrete-choice kernel (`std.match.posted_offer@1`)."""

    KERNEL_ID = "std.match.posted_offer@1"

    def properties(self) -> KernelProperties:
        return KernelProperties(
            kernel_id=self.KERNEL_ID,
            input_semantics="multiset",
            deterministic=True,
            permutation_invariant=True,
            partitionable_by=("market_id",),
            resource_scope=("ledger.cash", "ledger.goods", "matching.contracts"),
            staleness_class=StalenessClass.STRICT_LOGICAL_BATCH,
            complexity="O(S * P log P + R * S)",
            tie_break="priority_desc_then_addressed_blake2b_then_intent_id",
        )

    def resolve(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        market_id = str(params.get("market_id", params.get("_group_key", "default_market")))
        cash_asset = str(params.get("cash_asset", "cash"))
        goods_asset = str(params.get("goods_asset", ""))
        price_direction = str(params.get("price_direction", "lower_is_better")).lower()
        if price_direction not in _VALID_DIRECTIONS:
            raise ValueError(
                f"Invalid price_direction={price_direction!r}; expected one of {sorted(_VALID_DIRECTIONS)}"
            )
        fill_policy = str(params.get("fill_policy", "budget_all_or_nothing")).lower()
        if fill_policy not in _VALID_FILL_POLICIES:
            raise ValueError(
                f"Invalid fill_policy={fill_policy!r}; expected one of {sorted(_VALID_FILL_POLICIES)}"
            )
        vat_bp = assert_int(params.get("vat_bp", 0), "vat_bp")
        if vat_bp < 0 or vat_bp > 10_000:
            raise ValueError(f"vat_bp must be in [0, 10000], got {vat_bp}")
        vat_account = str(params.get("vat_account", "@tax_pool"))
        vat_payer = str(params.get("vat_payer", "seller")).lower()
        if vat_payer not in _VALID_VAT_PAYERS:
            raise ValueError(f"vat_payer must be 'seller' or 'buyer', got {vat_payer!r}")

        loss_aversion = max(1.0, _to_float_safe(params.get("loss_aversion", 2.25), 2.25))
        default_beta = _to_float_safe(params.get("softmax_beta_bp", 10_000), 10_000.0) / 10_000.0
        if "softmax_beta" in params:
            default_beta = _to_float_safe(params["softmax_beta"], default_beta)
        if default_beta <= 0.0:
            default_beta = 1.0
        brand_weight = _to_float_safe(params.get("brand_weight_bp", 0), 0.0) / 10_000.0
        max_rounds = max(1, assert_int(params.get("max_rounds", 4), "max_rounds"))
        provider_priority_field = str(params.get("provider_priority_field", "beta_bp"))
        seeker_beta_field = str(params.get("seeker_beta_field", "beta_bp"))
        seeker_wealth_field = str(params.get("seeker_wealth_field", "wealth_level"))
        provider_brand_field = str(params.get("provider_brand_field", "scale_level"))
        provider_role = params.get("provider_role")
        provider_roles_list: tuple[str, ...] = ()
        if isinstance(provider_role, str) and provider_role:
            provider_roles_list = (provider_role,)
        elif isinstance(provider_role, Sequence) and not isinstance(provider_role, (str, bytes)):
            provider_roles_list = tuple(str(r) for r in provider_role if r)

        provider_price_field = str(params.get("provider_price_field", "posted_price"))
        provider_cap_field = str(params.get("provider_capacity_field", "openings"))
        provider_pool_field = str(params.get("provider_pool_field", "loan_pool_limit"))
        provider_rate_field = str(params.get("provider_rate_field", "rate_bp"))
        provider_sector_filter = params.get("provider_sector")
        reserve_ratio_bp = assert_int(params.get("reserve_ratio_bp", 0), "reserve_ratio_bp")
        pay_immediately = bool(params.get("pay_immediately", False))
        default_term_ticks = max(1, assert_int(params.get("term_ticks", 12), "term_ticks"))
        allow_rehire = bool(params.get("allow_rehire", False))
        contract_kind_default = {
            "unit_slot": "employment",
            "pool_all_or_nothing": "loan",
            "uncapped_deposit": "deposit",
        }.get(fill_policy, "")
        contract_kind = str(params.get("contract_kind", contract_kind_default))
        price_metric_key = str(params.get("price_metric_key", f"avg_price:{market_id}"))
        volume_metric_key = str(params.get("volume_metric_key", f"market_volume:{market_id}"))
        turnover_metric_key = str(params.get("turnover_metric_key", f"market_turnover:{market_id}"))
        count_metric_key = str(params.get("count_metric_key", f"market_matches:{market_id}"))
        track_flow_attrs = bool(params.get("track_flow_attrs", True))
        accumulate_turnover = bool(params.get("accumulate_turnover", False))
        allow_multi_contract = bool(params.get("allow_multi_contract", True))
        ref_price_public_key = params.get("ref_price_public_key")
        default_ref_price = _to_float_safe(
            view.public_state.get(ref_price_public_key, 0) if ref_price_public_key else 0,
            0.0,
        )

        seek_sides = {str(s).upper() for s in params.get("seek_sides", _DEFAULT_SEEK_SIDES)}
        post_sides = {str(s).upper() for s in params.get("post_sides", _DEFAULT_POST_SIDES)}

        # Canonicalize intents strictly by intent_id for exact permutation invariance.
        ordered_intents = sorted(intents, key=lambda it: it.intent_id)
        providers: dict[str, _ProviderOffer] = {}
        seekers: list[_SeekerRequest] = []
        rejected: dict[str, tuple[Intent, str]] = {}
        provider_intent_map: dict[str, Intent] = {}

        # Optional attribute-seeded providers (e.g., bank loan rates, firm posted wages/prices).
        if provider_roles_list:
            for aid in sorted(view.agent_attrs.keys()):
                attrs = view.agent_attrs[aid]
                if str(attrs.get("role", "")) not in provider_roles_list:
                    continue
                if provider_sector_filter and str(attrs.get("sector", "")) != str(provider_sector_filter):
                    continue
                raw_p = attrs.get(provider_price_field, attrs.get(provider_rate_field, 0))
                if isinstance(raw_p, bool) or not isinstance(raw_p, int) or raw_p <= 0:
                    continue
                raw_cap = attrs.get(provider_cap_field, 0)
                cap_i = int(raw_cap) if isinstance(raw_cap, int) and not isinstance(raw_cap, bool) else 0
                raw_pool = attrs.get(provider_pool_field, view.balance_of(aid, cash_asset, 0))
                pool_i = int(raw_pool) if isinstance(raw_pool, int) and not isinstance(raw_pool, bool) else 0
                raw_rate = attrs.get(provider_rate_field, raw_p)
                rate_i = int(raw_rate) if isinstance(raw_rate, int) and not isinstance(raw_rate, bool) else raw_p
                p_goods = str(attrs.get("goods_asset", goods_asset))
                providers[aid] = _ProviderOffer(
                    provider_id=aid,
                    intent_id=None,
                    price=raw_p,
                    capacity=max(0, cap_i),
                    pool_limit=max(0, pool_i),
                    rate_bp=max(0, rate_i),
                    brand_score=_extract_score(attrs, {}, provider_brand_field),
                    goods_asset=p_goods,
                    term_ticks=max(1, int(attrs.get("term_ticks", default_term_ticks))),
                )

        # Partition submitted intents into providers and seekers.
        for intent in ordered_intents:
            payload = intent.payload
            attrs = view.agent_attrs.get(intent.agent_id, {})
            if provider_sector_filter and str(payload.get("sector", attrs.get("sector", ""))) not in (
                "",
                str(provider_sector_filter),
            ):
                rejected[intent.intent_id] = (intent, "sector_mismatch")
                continue

            raw_side = str(payload.get("side", "")).upper()
            if not raw_side:
                if any(k in payload for k in ("openings", "pool_limit", "ask_price", "offer_price", "offer_rate_bp")):
                    raw_side = "POST"
                elif provider_roles_list and str(attrs.get("role", "")) in provider_roles_list:
                    raw_side = "POST"
                else:
                    raw_side = "SEEK"

            if raw_side in post_sides:
                raw_p = payload.get(
                    "price",
                    payload.get(
                        "ask_price",
                        payload.get(
                            "offer_price",
                            payload.get(
                                "wage",
                                payload.get("rate_bp", payload.get("offer_rate_bp", attrs.get(provider_price_field, 0))),
                            ),
                        ),
                    ),
                )
                if isinstance(raw_p, bool) or not isinstance(raw_p, int) or raw_p <= 0:
                    rejected[intent.intent_id] = (intent, "invalid_provider_price")
                    continue
                cap_raw = payload.get("capacity", payload.get("openings", payload.get("qty", attrs.get(provider_cap_field, 0))))
                cap_i = max(0, int(cap_raw)) if isinstance(cap_raw, int) and not isinstance(cap_raw, bool) else 0
                pool_raw = payload.get("pool_limit", payload.get("amount", attrs.get(provider_pool_field, view.balance_of(intent.agent_id, cash_asset, 0))))
                pool_i = max(0, int(pool_raw)) if isinstance(pool_raw, int) and not isinstance(pool_raw, bool) else 0
                rate_raw = payload.get("rate_bp", payload.get("offer_rate_bp", attrs.get(provider_rate_field, raw_p)))
                rate_i = max(0, int(rate_raw)) if isinstance(rate_raw, int) and not isinstance(rate_raw, bool) else raw_p
                term_raw = payload.get("term_ticks", attrs.get("term_ticks", default_term_ticks))
                term_i = max(1, int(term_raw)) if isinstance(term_raw, int) and not isinstance(term_raw, bool) else default_term_ticks
                p_goods = str(payload.get("goods_asset", attrs.get("goods_asset", goods_asset)))
                providers[intent.agent_id] = _ProviderOffer(
                    provider_id=intent.agent_id,
                    intent_id=intent.intent_id,
                    price=raw_p,
                    capacity=cap_i,
                    pool_limit=pool_i,
                    rate_bp=rate_i,
                    brand_score=_extract_score(attrs, payload, provider_brand_field),
                    goods_asset=p_goods,
                    term_ticks=term_i,
                )
                provider_intent_map[intent.agent_id] = intent
            elif raw_side in seek_sides:
                if fill_policy == "unit_slot" and not allow_rehire and bool(attrs.get("employed", False)):
                    rejected[intent.intent_id] = (intent, "already_employed")
                    continue
                qty_raw = payload.get("qty", 1)
                qty_i = int(qty_raw) if isinstance(qty_raw, int) and not isinstance(qty_raw, bool) else 0
                budget_raw = payload.get("budget", 0)
                budget_i = int(budget_raw) if isinstance(budget_raw, int) and not isinstance(budget_raw, bool) else 0
                amt_raw = payload.get("amount", budget_i if budget_i > 0 else 0)
                amt_i = int(amt_raw) if isinstance(amt_raw, int) and not isinstance(amt_raw, bool) else 0
                if fill_policy in ("budget_all_or_nothing", "budget_partial"):
                    if qty_i <= 0 and budget_i <= 0:
                        rejected[intent.intent_id] = (intent, "non_positive_qty_or_budget")
                        continue
                elif fill_policy in ("pool_all_or_nothing", "uncapped_deposit"):
                    if amt_i <= 0:
                        rejected[intent.intent_id] = (intent, "non_positive_amount")
                        continue
                elif fill_policy == "unit_slot":
                    qty_i = 1
                ref_raw = payload.get("ref_price", attrs.get("ref_price", 0))
                ref_i = int(ref_raw) if isinstance(ref_raw, int) and not isinstance(ref_raw, bool) else 0
                beta_val = _extract_score(attrs, payload, seeker_beta_field)
                if seeker_beta_field.endswith("_bp") and beta_val > 0.0:
                    beta_val = beta_val / 10_000.0
                if beta_val <= 0.0:
                    beta_val = default_beta
                wealth_val = _extract_score(attrs, payload, seeker_wealth_field)
                prio_val = _extract_score(attrs, payload, provider_priority_field)
                term_raw = payload.get("term_ticks", default_term_ticks)
                term_i = max(1, int(term_raw)) if isinstance(term_raw, int) and not isinstance(term_raw, bool) else default_term_ticks
                seekers.append(
                    _SeekerRequest(
                        intent=intent,
                        agent_id=intent.agent_id,
                        qty=qty_i,
                        budget=budget_i,
                        amount=amt_i,
                        ref_price=ref_i,
                        beta=beta_val,
                        wealth_score=wealth_val,
                        priority_score=prio_val,
                        term_ticks=term_i,
                        target_sector=str(payload.get("sector", "")),
                    )
                )
            else:
                rejected[intent.intent_id] = (intent, f"invalid_side:{raw_side}")

        # Initialize mutable local working balances (pure inside resolve()).
        avail_cash: dict[str, int] = {}
        avail_goods: dict[tuple[str, str], int] = {}
        rem_cap: dict[str, int] = {}
        rem_pool: dict[str, int] = {}

        def _get_cash(aid: str) -> int:
            if aid not in avail_cash:
                avail_cash[aid] = max(0, view.balance_of(aid, cash_asset, 0))
            return avail_cash[aid]

        def _get_goods(aid: str, g_asset: str) -> int:
            key = (aid, g_asset)
            if key not in avail_goods:
                avail_goods[key] = max(0, view.balance_of(aid, g_asset, 0))
            return avail_goods[key]

        for pid in sorted(providers.keys()):
            po = providers[pid]
            rem_cap[pid] = po.capacity
            if fill_policy == "pool_all_or_nothing":
                b_cash = _get_cash(pid)
                lendable = (b_cash * (10_000 - max(0, min(10_000, reserve_ratio_bp)))) // 10_000
                rem_pool[pid] = min(po.pool_limit, lendable)
            else:
                rem_pool[pid] = po.pool_limit

        # Filter providers that have positive supply/capacity right away where applicable.
        def _provider_open(pid: str) -> bool:
            po = providers[pid]
            if fill_policy == "unit_slot":
                return rem_cap[pid] > 0
            if fill_policy in ("budget_all_or_nothing", "budget_partial"):
                ga = po.goods_asset or goods_asset
                return bool(ga) and _get_goods(pid, ga) > 0
            if fill_policy == "pool_all_or_nothing":
                return rem_pool[pid] > 0
            return True  # uncapped_deposit

        sorted_provider_ids = sorted(providers.keys())
        mean_provider_price = (
            sum(providers[pid].price for pid in sorted_provider_ids) / len(sorted_provider_ids)
            if sorted_provider_ids
            else 0.0
        )

        # Build exact permutation-invariant Plackett-Luce preference rankings per seeker.
        rankings: dict[str, list[str]] = {}
        for sk in seekers:
            p_ref = float(sk.ref_price) if sk.ref_price > 0 else (default_ref_price if default_ref_price > 0.0 else mean_provider_price)
            if p_ref <= 0.0:
                p_ref = 1.0
            scored: list[tuple[float, int, str]] = []
            for pid in sorted_provider_ids:
                po = providers[pid]
                if not _provider_open(pid):
                    continue
                if sk.target_sector and po.goods_asset and sk.target_sector not in (po.goods_asset, str(view.agent_attrs.get(pid, {}).get("sector", ""))):
                    continue
                if price_direction == "lower_is_better":
                    rel = math.log(p_ref / float(po.price))
                else:
                    rel = math.log(float(po.price) / p_ref)
                # KT loss-aversion: rel - (lambda - 1) * max(0, -rel)
                u_price = rel if rel >= 0.0 else loss_aversion * rel
                wealth_mult = max(0.2, sk.wealth_score / 5.0) if sk.wealth_score > 0.0 else 1.0
                u_total = u_price + brand_weight * wealth_mult * po.brand_score
                logit = max(-40.0, min(40.0, sk.beta * u_total))
                g = _gumbel_open_unit(rng.u64("k12_pl_gumbel", view.tick, market_id, sk.intent.intent_id, pid))
                tie_u64 = rng.u64("k12_pl_tie", view.tick, market_id, sk.intent.intent_id, pid)
                scored.append((-(logit + g), tie_u64, pid))
            scored.sort()
            rankings[sk.intent.intent_id] = [pid for _, _, pid in scored]

        # Multi-round clearing.
        cash_deltas: dict[str, int] = defaultdict(int)
        goods_deltas: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        provider_filled_qty: dict[str, int] = defaultdict(int)
        provider_filled_count: dict[str, int] = defaultdict(int)
        provider_revenue: dict[str, int] = defaultdict(int)
        provider_wage_bill: dict[str, int] = defaultdict(int)
        seeker_filled_qty: dict[str, int] = {}
        seeker_matched_provider: dict[str, str] = {}
        seeker_fill_price: dict[str, int] = {}
        seeker_vat_paid: dict[str, int] = {}
        seeker_reject_reason: dict[str, str] = {}
        seeker_spending: dict[str, int] = defaultdict(int)
        seeker_remaining_qty: dict[str, int] = {sk.intent.intent_id: sk.qty for sk in seekers}
        seeker_remaining_budget: dict[str, int] = {sk.intent.intent_id: sk.budget for sk in seekers}
        seeker_done: set[str] = set()
        next_rank_idx: dict[str, int] = {sk.intent.intent_id: 0 for sk in seekers}

        mutations: list[Mutation] = []
        total_vat = 0
        total_turnover = 0
        total_qty_matched = 0
        weighted_price_num = 0
        weighted_price_den = 0
        matches_count = 0

        existing_contracts = view.extra.get("contract", {}) if isinstance(view.extra.get("contract"), Mapping) else {}
        seeker_by_id = {sk.intent.intent_id: sk for sk in seekers}

        for round_idx in range(max_rounds):
            proposals_by_provider: dict[str, list[_SeekerRequest]] = defaultdict(list)
            for sk in seekers:
                sid = sk.intent.intent_id
                if sid in seeker_done:
                    continue
                rk = rankings.get(sid, ())
                ptr = next_rank_idx[sid]
                chosen_pid: str | None = None
                while ptr < len(rk):
                    cand_pid = rk[ptr]
                    ptr += 1
                    if _provider_open(cand_pid):
                        chosen_pid = cand_pid
                        break
                next_rank_idx[sid] = ptr
                if chosen_pid is None:
                    seeker_done.add(sid)
                    if sid not in seeker_filled_qty:
                        seeker_reject_reason[sid] = "no_eligible_provider"
                    continue
                proposals_by_provider[chosen_pid].append(sk)

            if not proposals_by_provider:
                break

            for pid in sorted(proposals_by_provider.keys()):
                po = providers[pid]
                props = proposals_by_provider[pid]
                # Sort strictly by descending (priority_score, tie_u64, intent_id) — fixes WonderEcon order bias!
                props.sort(
                    key=lambda req: (
                        -req.priority_score,
                        rng.u64("k12_prov_tie", view.tick, market_id, round_idx, pid, req.intent.intent_id),
                        req.intent.intent_id,
                    )
                )

                for sk in props:
                    sid = sk.intent.intent_id
                    if sid in seeker_done:
                        continue

                    if fill_policy == "unit_slot":
                        if rem_cap[pid] <= 0:
                            seeker_reject_reason[sid] = "capacity_full"
                            continue
                        rem_cap[pid] -= 1
                        seeker_filled_qty[sid] = 1
                        seeker_matched_provider[sid] = pid
                        seeker_fill_price[sid] = po.price
                        seeker_done.add(sid)
                        provider_filled_qty[pid] += 1
                        provider_filled_count[pid] += 1
                        total_qty_matched += 1
                        weighted_price_num += po.price
                        weighted_price_den += 1
                        matches_count += 1
                        cid = f"emp:{pid}:{sk.agent_id}:{view.tick}" if allow_multi_contract else f"emp:{pid}:{sk.agent_id}"
                        mutations.append(
                            Mutation(
                                op="Insert",
                                target_kind="contract",
                                target_id=cid,
                                value={
                                    "contract_id": cid,
                                    "kind": contract_kind or "employment",
                                    "market_id": market_id,
                                    "employer_id": pid,
                                    "employee_id": sk.agent_id,
                                    "wage": po.price,
                                    "origin_tick": view.tick,
                                    "active": True,
                                },
                                metadata={"market_id": market_id, "round": round_idx},
                            )
                        )
                        mutations.append(
                            Mutation(
                                op="Patch",
                                target_kind="agent",
                                target_id=sk.agent_id,
                                field="employed",
                                value=True,
                            )
                        )
                        mutations.append(
                            Mutation(
                                op="Patch",
                                target_kind="agent",
                                target_id=sk.agent_id,
                                field="employer_id",
                                value=pid,
                            )
                        )
                        mutations.append(
                            Mutation(
                                op="Patch",
                                target_kind="agent",
                                target_id=sk.agent_id,
                                field="wage",
                                value=po.price,
                            )
                        )
                        if pay_immediately and _get_cash(pid) >= po.price:
                            avail_cash[pid] = _get_cash(pid) - po.price
                            avail_cash[sk.agent_id] = _get_cash(sk.agent_id) + po.price
                            cash_deltas[pid] -= po.price
                            cash_deltas[sk.agent_id] += po.price
                            provider_wage_bill[pid] += po.price
                            total_turnover += po.price

                    elif fill_policy in ("budget_all_or_nothing", "budget_partial"):
                        ga = po.goods_asset or goods_asset
                        if not ga:
                            seeker_reject_reason[sid] = "missing_goods_asset"
                            continue
                        stock_avail = _get_goods(pid, ga)
                        if stock_avail <= 0:
                            seeker_reject_reason[sid] = "out_of_stock"
                            continue
                        s_cash = _get_cash(sk.agent_id)
                        eff_budget = min(s_cash, seeker_remaining_budget[sid]) if seeker_remaining_budget[sid] > 0 else s_cash
                        if vat_payer == "buyer":
                            # Buyer pays gross + floor(gross * vat_bp / 10000); compute exact max affordable qty.
                            unit_approx = po.price + ((po.price * vat_bp) // 10_000)
                            if unit_approx <= 0:
                                continue
                            max_aff = eff_budget // unit_approx
                            while max_aff > 0 and (max_aff * po.price + (max_aff * po.price * vat_bp) // 10_000) > eff_budget:
                                max_aff -= 1
                        else:
                            max_aff = eff_budget // po.price

                        req_q = seeker_remaining_qty[sid] if seeker_remaining_qty[sid] > 0 else max_aff
                        if fill_policy == "budget_all_or_nothing":
                            if req_q <= 0 or stock_avail < req_q or max_aff < req_q:
                                seeker_reject_reason[sid] = "insufficient_budget_or_stock"
                                continue
                            fill_q = req_q
                        else:
                            fill_q = min(req_q, stock_avail, max_aff)
                            if fill_q <= 0:
                                seeker_reject_reason[sid] = "insufficient_budget_or_stock"
                                continue

                        gross = fill_q * po.price
                        vat = (gross * vat_bp) // 10_000 if vat_bp > 0 else 0
                        if vat_payer == "buyer":
                            buyer_debit = gross + vat
                            seller_credit = gross
                        else:
                            buyer_debit = gross
                            seller_credit = gross - vat

                        avail_cash[sk.agent_id] = s_cash - buyer_debit
                        avail_cash[pid] = _get_cash(pid) + seller_credit
                        avail_goods[(pid, ga)] = stock_avail - fill_q
                        avail_goods[(sk.agent_id, ga)] = _get_goods(sk.agent_id, ga) + fill_q

                        cash_deltas[sk.agent_id] -= buyer_debit
                        cash_deltas[pid] += seller_credit
                        if vat > 0:
                            cash_deltas[vat_account] += vat
                            total_vat += vat
                        goods_deltas[ga][pid] -= fill_q
                        goods_deltas[ga][sk.agent_id] += fill_q

                        seeker_filled_qty[sid] = seeker_filled_qty.get(sid, 0) + fill_q
                        seeker_matched_provider[sid] = pid
                        seeker_fill_price[sid] = po.price
                        seeker_vat_paid[sid] = seeker_vat_paid.get(sid, 0) + vat
                        seeker_spending[sk.agent_id] += buyer_debit
                        provider_filled_qty[pid] += fill_q
                        provider_filled_count[pid] += 1
                        provider_revenue[pid] += seller_credit
                        total_qty_matched += fill_q
                        total_turnover += gross
                        weighted_price_num += gross
                        weighted_price_den += fill_q
                        matches_count += 1

                        if seeker_remaining_qty[sid] > 0:
                            seeker_remaining_qty[sid] -= fill_q
                        if seeker_remaining_budget[sid] > 0:
                            seeker_remaining_budget[sid] = max(0, seeker_remaining_budget[sid] - buyer_debit)
                        if fill_policy == "budget_all_or_nothing" or seeker_remaining_qty[sid] == 0:
                            seeker_done.add(sid)

                    elif fill_policy == "pool_all_or_nothing":
                        loan_amt = sk.amount
                        if loan_amt <= 0 or rem_pool[pid] < loan_amt or _get_cash(pid) < loan_amt:
                            seeker_reject_reason[sid] = "pool_exhausted"
                            continue
                        rem_pool[pid] -= loan_amt
                        avail_cash[pid] = _get_cash(pid) - loan_amt
                        avail_cash[sk.agent_id] = _get_cash(sk.agent_id) + loan_amt
                        cash_deltas[pid] -= loan_amt
                        cash_deltas[sk.agent_id] += loan_amt

                        seeker_filled_qty[sid] = loan_amt
                        seeker_matched_provider[sid] = pid
                        seeker_fill_price[sid] = po.rate_bp
                        seeker_done.add(sid)
                        provider_filled_qty[pid] += loan_amt
                        provider_filled_count[pid] += 1
                        total_qty_matched += loan_amt
                        total_turnover += loan_amt
                        weighted_price_num += po.rate_bp * loan_amt
                        weighted_price_den += loan_amt
                        matches_count += 1

                        cid = f"loan:{pid}:{sk.agent_id}:{view.tick}"
                        mutations.append(
                            Mutation(
                                op="Insert",
                                target_kind="contract",
                                target_id=cid,
                                value={
                                    "contract_id": cid,
                                    "kind": contract_kind or "loan",
                                    "market_id": market_id,
                                    "lender_id": pid,
                                    "borrower_id": sk.agent_id,
                                    "principal": loan_amt,
                                    "remaining_principal": loan_amt,
                                    "rate_bp": po.rate_bp,
                                    "term_ticks": sk.term_ticks,
                                    "remaining_ticks": sk.term_ticks,
                                    "origin_tick": view.tick,
                                    "active": True,
                                },
                                metadata={"market_id": market_id, "round": round_idx},
                            )
                        )

                    elif fill_policy == "uncapped_deposit":
                        dep_amt = min(sk.amount, _get_cash(sk.agent_id))
                        if dep_amt <= 0:
                            seeker_reject_reason[sid] = "insufficient_cash"
                            continue
                        avail_cash[sk.agent_id] = _get_cash(sk.agent_id) - dep_amt
                        avail_cash[pid] = _get_cash(pid) + dep_amt
                        cash_deltas[sk.agent_id] -= dep_amt
                        cash_deltas[pid] += dep_amt

                        seeker_filled_qty[sid] = dep_amt
                        seeker_matched_provider[sid] = pid
                        seeker_fill_price[sid] = po.rate_bp
                        seeker_done.add(sid)
                        provider_filled_qty[pid] += dep_amt
                        provider_filled_count[pid] += 1
                        total_qty_matched += dep_amt
                        total_turnover += dep_amt
                        weighted_price_num += po.rate_bp * dep_amt
                        weighted_price_den += dep_amt
                        matches_count += 1

                        cid = f"dep:{pid}:{sk.agent_id}"
                        prev_c = existing_contracts.get(cid)
                        prev_principal = int(prev_c.get("principal", 0)) if isinstance(prev_c, Mapping) else 0
                        mutations.append(
                            Mutation(
                                op="Patch" if isinstance(prev_c, Mapping) else "Insert",
                                target_kind="contract",
                                target_id=cid,
                                value={
                                    "contract_id": cid,
                                    "kind": contract_kind or "deposit",
                                    "market_id": market_id,
                                    "bank_id": pid,
                                    "depositor_id": sk.agent_id,
                                    "principal": prev_principal + dep_amt,
                                    "rate_bp": po.rate_bp,
                                    "origin_tick": int(prev_c.get("origin_tick", view.tick)) if isinstance(prev_c, Mapping) else view.tick,
                                    "active": True,
                                },
                                metadata={"market_id": market_id, "round": round_idx},
                            )
                        )

        # Build strictly balanced JournalEntries in canonical sorted account order.
        postings: list[JournalEntry] = []
        cash_legs = tuple(
            JournalLeg(account=acct, delta=delta)
            for acct, delta in sorted(cash_deltas.items())
            if delta != 0
        )
        if cash_legs:
            postings.append(
                JournalEntry(
                    entry_id=f"k12:{view.tick}:{market_id}:cash",
                    asset=cash_asset,
                    legs=cash_legs,
                    memo=f"posted_offer:{market_id}:{fill_policy}",
                    institution_id=self.KERNEL_ID,
                )
            )
        for ga in sorted(goods_deltas.keys()):
            g_legs = tuple(
                JournalLeg(account=acct, delta=delta)
                for acct, delta in sorted(goods_deltas[ga].items())
                if delta != 0
            )
            if g_legs:
                postings.append(
                    JournalEntry(
                        entry_id=f"k12:{view.tick}:{market_id}:{ga}",
                        asset=ga,
                        legs=g_legs,
                        memo=f"posted_offer:{market_id}:{ga}",
                        institution_id=self.KERNEL_ID,
                    )
                )

        # Optional flow attribute patches for downstream accounting (K13) & ranking (K14).
        if track_flow_attrs:
            for pid in sorted(provider_revenue.keys()):
                rev = provider_revenue[pid]
                if rev > 0:
                    prev_rev = int(view.agent_attrs.get(pid, {}).get("period_revenue", 0))
                    mutations.append(
                        Mutation(
                            op="Patch",
                            target_kind="agent",
                            target_id=pid,
                            field="period_revenue",
                            value=prev_rev + rev,
                        )
                    )
            for pid in sorted(provider_wage_bill.keys()):
                wb = provider_wage_bill[pid]
                if wb > 0:
                    prev_cost = int(view.agent_attrs.get(pid, {}).get("period_cost", 0))
                    mutations.append(
                        Mutation(
                            op="Patch",
                            target_kind="agent",
                            target_id=pid,
                            field="period_cost",
                            value=prev_cost + wb,
                        )
                    )
            for aid in sorted(seeker_spending.keys()):
                sp = seeker_spending[aid]
                if sp > 0:
                    prev_sp = int(view.agent_attrs.get(aid, {}).get("period_spending", 0))
                    mutations.append(
                        Mutation(
                            op="Patch",
                            target_kind="agent",
                            target_id=aid,
                            field="period_spending",
                            value=prev_sp + sp,
                        )
                    )

        # Publish aggregate market telemetry to public_state.
        avg_price_int = (
            weighted_price_num // weighted_price_den
            if weighted_price_den > 0
            else (int(mean_provider_price) if mean_provider_price > 0.0 else 0)
        )
        pub_turnover = (
            int(view.public_state.get(turnover_metric_key, 0)) + total_turnover
            if accumulate_turnover
            else total_turnover
        )
        mutations.extend(
            (
                Mutation(op="Patch", target_kind="public", target_id="market", field=price_metric_key, value=avg_price_int),
                Mutation(op="Patch", target_kind="public", target_id="market", field=volume_metric_key, value=total_qty_matched),
                Mutation(op="Patch", target_kind="public", target_id="market", field=turnover_metric_key, value=pub_turnover),
                Mutation(op="Patch", target_kind="public", target_id="market", field=count_metric_key, value=matches_count),
            )
        )
        if total_vat > 0:
            prev_vat = int(view.public_state.get("vat_collected_total", 0))
            mutations.append(
                Mutation(op="Patch", target_kind="public", target_id="market", field="vat_collected_total", value=prev_vat + total_vat)
            )

        # Emit Outcome for EVERY submitted intent in canonical intent_id order.
        outcomes: list[Outcome] = []
        for intent in ordered_intents:
            iid = intent.intent_id
            if iid in rejected:
                _, reason = rejected[iid]
                outcomes.append(
                    Outcome(
                        intent_id=iid,
                        agent_id=intent.agent_id,
                        status="REJECTED",
                        filled_qty=0,
                        details={"market_id": market_id, "reason": reason},
                    )
                )
            elif intent.agent_id in provider_intent_map and provider_intent_map[intent.agent_id].intent_id == iid:
                fq = provider_filled_qty.get(intent.agent_id, 0)
                outcomes.append(
                    Outcome(
                        intent_id=iid,
                        agent_id=intent.agent_id,
                        status="MATCHED" if fq > 0 else "OPEN",
                        filled_qty=fq,
                        details={
                            "market_id": market_id,
                            "side": "POST",
                            "price": providers[intent.agent_id].price,
                            "matches_count": provider_filled_count.get(intent.agent_id, 0),
                        },
                    )
                )
            else:
                sk = seeker_by_id[iid]
                fq = seeker_filled_qty.get(iid, 0)
                if fq > 0:
                    target_qty = sk.amount if fill_policy in ("pool_all_or_nothing", "uncapped_deposit") else max(1, sk.qty)
                    status = "FILLED" if fq >= target_qty else "PARTIAL_FILL"
                    outcomes.append(
                        Outcome(
                            intent_id=iid,
                            agent_id=sk.agent_id,
                            status=status,
                            filled_qty=fq,
                            details={
                                "market_id": market_id,
                                "provider_id": seeker_matched_provider.get(iid, ""),
                                "price": seeker_fill_price.get(iid, 0),
                                "vat_paid": seeker_vat_paid.get(iid, 0),
                                "fill_policy": fill_policy,
                            },
                        )
                    )
                else:
                    outcomes.append(
                        Outcome(
                            intent_id=iid,
                            agent_id=sk.agent_id,
                            status="UNFILLED",
                            filled_qty=0,
                            details={
                                "market_id": market_id,
                                "reason": seeker_reject_reason.get(iid, "unmatched"),
                                "fill_policy": fill_policy,
                            },
                        )
                    )

        cash_sum = sum(cash_deltas.values())
        goods_sums = {ga: sum(m.values()) for ga, m in goods_deltas.items()}
        cash_ok = cash_sum == 0 and all(sum(leg.delta for leg in e.legs) == 0 for e in postings)
        goods_ok = all(s == 0 for s in goods_sums.values())
        outcomes_ok = len(outcomes) == len(intents)

        checks: list[str] = []
        if cash_ok:
            checks.append("sum_cash_deltas_zero")
        if goods_ok:
            checks.append("sum_goods_deltas_zero")
        if outcomes_ok:
            checks.append("every_intent_has_outcome")

        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=cash_ok and goods_ok and outcomes_ok,
            summary={
                "market_id": market_id,
                "fill_policy": fill_policy,
                "matches_count": matches_count,
                "total_qty_matched": total_qty_matched,
                "total_turnover": total_turnover,
                "total_vat": total_vat,
                "avg_price": avg_price_int,
                "sum_cash_deltas": cash_sum,
            },
            checks=tuple(checks),
        )
        facts = (
            Fact(
                fact_id=f"k12:{view.tick}:{market_id}:cleared",
                schema="posted_offer.cleared",
                payload={
                    "market_id": market_id,
                    "fill_policy": fill_policy,
                    "matches_count": matches_count,
                    "total_qty_matched": total_qty_matched,
                    "total_turnover": total_turnover,
                    "avg_price": avg_price_int,
                    "vat_collected": total_vat,
                },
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
