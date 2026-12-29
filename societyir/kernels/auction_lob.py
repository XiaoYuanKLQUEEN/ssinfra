"""Auction and Limit Order Book deterministic resolution kernels (K3 and K4).

- K3 `UniformCallAuctionKernel` (`std.auction.uniform_call@1`):
    Exact O(M log M) sweep-line uniform-price call auction with open-interval
    reference-price projection, PRICE_TIME / Hamilton PRO_RATA marginal fills,
    exact zero-drift multilateral clearing JournalEntries, and full certificate.
    References: Madhavan (1992, *Journal of Finance*);
                Budish, Cramton & Shim (2015, *QJE*).

- K4 `ContinuousLOBKernel` (`std.lob.continuous@1`):
    Deterministic price-time priority continuous limit order book ordered strictly
    by `(logical_time, logical_seq, intent_id)` (never wall-clock time), with
    LIMIT / MARKET / CANCEL, GTC / IOC / FOK time-in-force, and Self-Trade
    Prevention (STP).
    References: Kyle (1985, *Econometrica*);
                Gould et al. (2013, *Quantitative Finance*).
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import heapq
from typing import Any, Mapping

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

__all__ = [
    "UniformCallAuctionKernel",
    "ContinuousLOBKernel",
]


@dataclass
class _CallOrder:
    intent_id: str
    agent_id: str
    side: str  # "BUY" | "SELL"
    price_tick: int
    qty: int
    logical_time: tuple[int, int, int]
    logical_seq: int
    budget: int = 0
    score: int = 0


def _quantize_open_interval(lo: int, hi: int, p_ref: int, tick_size: int) -> int | None:
    """Project `p_ref` onto the nearest multiple of `tick_size` strictly inside [lo, hi]."""
    first_tick = ((lo + tick_size - 1) // tick_size) * tick_size
    last_tick = (hi // tick_size) * tick_size
    if first_tick > last_tick:
        return None
    q_down = (p_ref // tick_size) * tick_size
    q_up = q_down + tick_size
    cand = q_down if (p_ref - q_down) <= (q_up - p_ref) else q_up
    return max(first_tick, min(last_tick, cand))


class UniformCallAuctionKernel:
    """K3: Exact O(M log M) uniform-price call auction (`std.auction.uniform_call@1`)."""

    KERNEL_ID = "std.auction.uniform_call@1"

    def properties(self) -> KernelProperties:
        return KernelProperties(
            kernel_id=self.KERNEL_ID,
            input_semantics="multiset",
            deterministic=True,
            permutation_invariant=True,
            partitionable_by=("asset_id",),
            resource_scope=("ledger.cash", "ledger.asset", "market.price"),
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
        asset_id = str(params.get("asset_id", params.get("_group_key", "SHARE")))
        cash_asset = str(params.get("cash_asset", "cash"))
        p_ref = assert_int(
            params.get(
                "p_ref",
                view.public_state.get(f"clearing_price:{asset_id}", view.public_state.get("p_ref", 100)),
            ),
            "p_ref",
        )
        p_min = assert_int(params.get("p_min", 1), "p_min")
        p_max = assert_int(params.get("p_max", 10**12), "p_max")
        if p_min > p_max:
            raise ValueError(f"Invalid price bounds: p_min={p_min} > p_max={p_max}")
        tick_size = assert_int(params.get("tick_size", 1), "tick_size")
        if tick_size <= 0:
            raise ValueError(f"Invalid tick_size: must be > 0, got {tick_size}")

        policy = str(params.get("allocation_policy", params.get("policy", "PRO_RATA"))).upper()
        if policy not in ("PRO_RATA", "PRICE_TIME", "PRICE_SCORE"):
            raise ValueError(f"Unsupported allocation_policy: {policy!r}")
        score_field = str(params.get("score_field", "beta"))
        budget_denominated = bool(params.get("budget_denominated", False))
        enforce_balances = bool(params.get("enforce_balances", False))

        def _order_score(agent_id: str, payload: Mapping[str, Any]) -> int:
            raw_s = payload.get(score_field)
            if raw_s is None:
                a_attrs = view.agent_attrs.get(agent_id, {})
                raw_s = a_attrs.get(score_field)
                if raw_s is None and score_field == "beta":
                    raw_s = a_attrs.get("beta_bp", 0)
                elif raw_s is None and score_field == "beta_bp":
                    b_alt = a_attrs.get("beta", 0)
                    raw_s = int(round(b_alt * 10_000)) if isinstance(b_alt, float) else b_alt
            if isinstance(raw_s, bool) or raw_s is None:
                return 0
            if isinstance(raw_s, int):
                return raw_s
            if isinstance(raw_s, float):
                return int(round(raw_s * 10_000))
            return 0

        # Canonicalize order validation independently of input list ordering.
        ordered_intents = sorted(intents, key=lambda x: x.intent_id)
        buys: list[_CallOrder] = []
        sells: list[_CallOrder] = []
        rejected: dict[str, tuple[Intent, str]] = {}

        # Pass 1: syntax and price-bounds validation.
        buy_candidates: list[tuple[Intent, _CallOrder]] = []
        sell_candidates: list[tuple[Intent, _CallOrder]] = []

        for intent in ordered_intents:
            payload = intent.payload
            raw_side = str(payload.get("side", "")).upper()
            raw_price = payload.get("price_tick", payload.get("price"))
            raw_qty = payload.get("qty")
            raw_budget = payload.get("budget")
            is_budget_buy = (
                budget_denominated
                and raw_side == "BUY"
                and type(raw_budget) is int
                and raw_budget > 0
            )

            if raw_side not in ("BUY", "SELL"):
                rejected[intent.intent_id] = (intent, f"invalid_side:{raw_side}")
                continue
            if type(raw_price) is not int:
                rejected[intent.intent_id] = (intent, "non_integer_price_or_qty")
                continue
            if raw_price < p_min or raw_price > p_max:
                rejected[intent.intent_id] = (intent, "price_out_of_bounds")
                continue
            if is_budget_buy:
                eff_qty = raw_budget // raw_price if raw_price > 0 else 0
                if eff_qty <= 0:
                    rejected[intent.intent_id] = (intent, "insufficient_budget_for_unit")
                    continue
                order_budget = raw_budget
            else:
                if type(raw_qty) is not int:
                    rejected[intent.intent_id] = (intent, "non_integer_price_or_qty")
                    continue
                if raw_qty <= 0:
                    rejected[intent.intent_id] = (intent, "non_positive_qty")
                    continue
                eff_qty = raw_qty
                order_budget = 0

            order = _CallOrder(
                intent_id=intent.intent_id,
                agent_id=intent.agent_id,
                side=raw_side,
                price_tick=raw_price,
                qty=eff_qty,
                logical_time=intent.logical_time,
                logical_seq=intent.logical_seq,
                budget=order_budget,
                score=_order_score(intent.agent_id, payload) if policy == "PRICE_SCORE" else 0,
            )
            if raw_side == "BUY":
                buy_candidates.append((intent, order))
            else:
                sell_candidates.append((intent, order))

        # Pass 2: balance reservation (in priority order for PRICE_TIME / PRICE_SCORE policies).
        if enforce_balances:
            if policy == "PRICE_TIME":
                buy_candidates.sort(
                    key=lambda pair: (
                        -pair[1].price_tick,
                        pair[1].logical_time,
                        pair[1].logical_seq,
                        pair[1].intent_id,
                    )
                )
                sell_candidates.sort(
                    key=lambda pair: (
                        pair[1].price_tick,
                        pair[1].logical_time,
                        pair[1].logical_seq,
                        pair[1].intent_id,
                    )
                )
            elif policy == "PRICE_SCORE":
                buy_candidates.sort(
                    key=lambda pair: (
                        -pair[1].price_tick,
                        -pair[1].score,
                        pair[1].intent_id,
                    )
                )
                sell_candidates.sort(
                    key=lambda pair: (
                        pair[1].price_tick,
                        -pair[1].score,
                        pair[1].intent_id,
                    )
                )
            cash_committed: dict[str, int] = defaultdict(int)
            asset_committed: dict[str, int] = defaultdict(int)
            for intent, order in buy_candidates:
                need_cash = order.budget if order.budget > 0 else (order.price_tick * order.qty)
                avail_cash = view.balance_of(intent.agent_id, cash_asset, 0)
                if cash_committed[intent.agent_id] + need_cash > avail_cash:
                    rejected[intent.intent_id] = (intent, "insufficient_cash")
                    continue
                cash_committed[intent.agent_id] += need_cash
                buys.append(order)
            for intent, order in sell_candidates:
                avail_asset = view.balance_of(intent.agent_id, asset_id, 0)
                if asset_committed[intent.agent_id] + order.qty > avail_asset:
                    rejected[intent.intent_id] = (intent, "insufficient_asset")
                    continue
                asset_committed[intent.agent_id] += order.qty
                sells.append(order)
        else:
            buys = [order for _, order in buy_candidates]
            sells = [order for _, order in sell_candidates]

        best_price: int | None = None
        best_vol = 0
        fills: dict[str, int] = {}

        if buys and sells:
            buy_at: dict[int, int] = defaultdict(int)
            sell_at: dict[int, int] = defaultdict(int)
            for o in buys:
                buy_at[o.price_tick] += o.qty
            for o in sells:
                sell_at[o.price_tick] += o.qty

            prices = sorted(set(buy_at) | set(sell_at))
            u_len = len(prices)
            demand = [0] * u_len
            supply = [0] * u_len

            acc = 0
            for i in range(u_len - 1, -1, -1):
                acc += buy_at.get(prices[i], 0)
                demand[i] = acc
            acc = 0
            for i in range(u_len):
                acc += sell_at.get(prices[i], 0)
                supply[i] = acc

            best_key: tuple[int, int, int, int] | None = None

            def _evaluate(
                p_cand: int,
                d_val: int,
                s_val: int,
                d_strict: int,
                s_strict: int,
            ) -> None:
                nonlocal best_key, best_price, best_vol
                vol = min(d_val, s_val)
                if vol <= 0:
                    return
                # Walrasian strict-price-priority feasibility:
                # All strictly in-the-money orders (p_b > p_cand or p_a < p_cand)
                # must be 100% fillable within vol. On an open interval (p_i, p_{i+1})
                # this holds iff D(p_{i+1}) == S(p_i) (exact balance, zero rationing).
                if d_strict > vol or s_strict > vol:
                    return
                key = (-vol, abs(d_val - s_val), abs(p_cand - p_ref), p_cand)
                if best_key is None or key < best_key:
                    best_key = key
                    best_price = p_cand
                    best_vol = vol

            if budget_denominated and any(o.budget > 0 for o in buys):
                prices = sorted({o.price_tick for o in buys} | {o.price_tick for o in sells})

                def _demand_at(p_val: int, strict: bool) -> int:
                    total_d = 0
                    for o in buys:
                        if (o.price_tick > p_val) if strict else (o.price_tick >= p_val):
                            total_d += (o.budget // p_val) if o.budget > 0 else o.qty
                    return total_d

                def _supply_at(p_val: int, strict: bool) -> int:
                    total_s = 0
                    for o in sells:
                        if (o.price_tick < p_val) if strict else (o.price_tick <= p_val):
                            total_s += o.qty
                    return total_s

                u_len = len(prices)
                for i, p in enumerate(prices):
                    _evaluate(
                        p,
                        _demand_at(p, False),
                        _supply_at(p, False),
                        _demand_at(p, True),
                        _supply_at(p, True),
                    )
                    if i + 1 < u_len and prices[i] + 1 <= prices[i + 1] - 1:
                        p_proj = _quantize_open_interval(
                            prices[i] + 1, prices[i + 1] - 1, p_ref, tick_size
                        )
                        if p_proj is not None:
                            _evaluate(
                                p_proj,
                                _demand_at(p_proj, False),
                                _supply_at(p_proj, False),
                                _demand_at(p_proj, True),
                                _supply_at(p_proj, True),
                            )

                if best_price is not None and best_vol > 0:
                    for o in buys:
                        if o.budget > 0 and o.price_tick >= best_price:
                            o.qty = o.budget // best_price
            else:
                for i, p in enumerate(prices):
                    d_strict_i = demand[i + 1] if i + 1 < u_len else 0
                    s_strict_i = supply[i - 1] if i > 0 else 0
                    _evaluate(p, demand[i], supply[i], d_strict_i, s_strict_i)
                    # Open-interval projection quantized to tick_size: for every p in
                    # (prices[i], prices[i+1]), D(p) == D_strict(p) == demand[i+1]
                    # and S(p) == S_strict(p) == supply[i].
                    if i + 1 < u_len and prices[i] + 1 <= prices[i + 1] - 1:
                        p_proj = _quantize_open_interval(
                            prices[i] + 1, prices[i + 1] - 1, p_ref, tick_size
                        )
                        if p_proj is not None:
                            _evaluate(p_proj, demand[i + 1], supply[i], demand[i + 1], supply[i])

            if best_price is not None and best_vol > 0:
                for side_orders, is_buy in ((buys, True), (sells, False)):
                    strict = [
                        o
                        for o in side_orders
                        if (o.price_tick > best_price if is_buy else o.price_tick < best_price)
                    ]
                    marginal = [o for o in side_orders if o.price_tick == best_price]
                    filled = 0
                    for o in strict:
                        fills[o.intent_id] = o.qty
                        filled += o.qty
                    rem = best_vol - filled
                    if rem > 0 and marginal:
                        if policy == "PRICE_TIME":
                            marginal.sort(
                                key=lambda o: (
                                    o.logical_time,
                                    o.logical_seq,
                                    rng.u64("k3_pt_tie", view.tick, asset_id, o.intent_id),
                                    o.intent_id,
                                )
                            )
                            for o in marginal:
                                if rem == 0:
                                    break
                                take = min(rem, o.qty)
                                if take > 0:
                                    fills[o.intent_id] = take
                                    rem -= take
                        elif policy == "PRICE_SCORE":
                            marginal.sort(
                                key=lambda o: (
                                    -o.score,
                                    rng.u64("k3_ps_tie", view.tick, asset_id, o.intent_id),
                                    o.intent_id,
                                )
                            )
                            for o in marginal:
                                if rem == 0:
                                    break
                                take = min(rem, o.qty)
                                if take > 0:
                                    fills[o.intent_id] = take
                                    rem -= take
                        else:
                            sub = hamilton_allocate(
                                rem,
                                [(o.intent_id, o.qty, o.qty) for o in marginal],
                                rng,
                                "k3_prorata",
                                view.tick,
                                asset_id,
                                "BUY" if is_buy else "SELL",
                            )
                            for oid, q in sub.items():
                                if q > 0:
                                    fills[oid] = q

        # Build exact zero-drift balanced JournalEntries in canonical sorted account order.
        cash_deltas: dict[str, int] = defaultdict(int)
        asset_deltas: dict[str, int] = defaultdict(int)
        sum_bought = 0
        sum_sold = 0

        if best_price is not None and best_vol > 0:
            for o in buys:
                fq = fills.get(o.intent_id, 0)
                if fq > 0:
                    sum_bought += fq
                    cash_deltas[o.agent_id] -= fq * best_price
                    asset_deltas[o.agent_id] += fq
            for o in sells:
                fq = fills.get(o.intent_id, 0)
                if fq > 0:
                    sum_sold += fq
                    cash_deltas[o.agent_id] += fq * best_price
                    asset_deltas[o.agent_id] -= fq

        postings: list[JournalEntry] = []
        if best_price is not None and best_vol > 0:
            cash_legs = tuple(
                JournalLeg(account=acct, delta=delta)
                for acct, delta in sorted(cash_deltas.items())
                if delta != 0
            )
            asset_legs = tuple(
                JournalLeg(account=acct, delta=delta)
                for acct, delta in sorted(asset_deltas.items())
                if delta != 0
            )
            if cash_legs:
                postings.append(
                    JournalEntry(
                        entry_id=f"k3:{view.tick}:{asset_id}:cash",
                        asset=cash_asset,
                        legs=cash_legs,
                        memo=f"uniform_call:{asset_id}@{best_price}x{best_vol}",
                        institution_id=self.KERNEL_ID,
                    )
                )
            if asset_legs:
                postings.append(
                    JournalEntry(
                        entry_id=f"k3:{view.tick}:{asset_id}:asset",
                        asset=asset_id,
                        legs=asset_legs,
                        memo=f"uniform_call:{asset_id}@{best_price}x{best_vol}",
                        institution_id=self.KERNEL_ID,
                    )
                )

        # Emit Outcome for EVERY submitted intent in canonical intent_id order.
        order_by_id = {o.intent_id: o for o in buys}
        order_by_id.update({o.intent_id: o for o in sells})
        outcomes: list[Outcome] = []
        for intent in ordered_intents:
            if intent.intent_id in rejected:
                _, reason = rejected[intent.intent_id]
                outcomes.append(
                    Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status="REJECTED",
                        filled_qty=0,
                        details={"reason": reason, "asset_id": asset_id},
                    )
                )
                continue
            o = order_by_id[intent.intent_id]
            fq = fills.get(o.intent_id, 0)
            if fq == o.qty:
                status = "FILLED"
            elif fq > 0:
                status = "PARTIAL_FILL"
            else:
                status = "UNFILLED"
            outcomes.append(
                Outcome(
                    intent_id=o.intent_id,
                    agent_id=o.agent_id,
                    status=status,
                    filled_qty=fq,
                    details={
                        "side": o.side,
                        "asset_id": asset_id,
                        "limit_price": o.price_tick,
                        "requested_qty": o.qty,
                        "clearing_price": best_price,
                        "policy": policy,
                    },
                )
            )

        mutations: list[Mutation] = []
        if best_price is not None:
            mutations.append(
                Mutation(
                    op="Patch",
                    target_kind="public",
                    target_id="market",
                    field=f"clearing_price:{asset_id}",
                    value=best_price,
                    metadata={"asset_id": asset_id},
                )
            )
        # Always emit clearing_volume patch (even when best_vol == 0) so zero-volume
        # ticks reset public volume instead of leaking stale previous-tick volume.
        mutations.append(
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="market",
                field=f"clearing_volume:{asset_id}",
                value=best_vol,
                metadata={"asset_id": asset_id},
            )
        )

        if bool(params.get("publish_extended_telemetry", False)):
            raw_prev = view.public_state.get(f"clearing_price:{asset_id}")
            prev_price = raw_prev if (type(raw_prev) is int and raw_prev > 0) else p_ref
            if best_price is not None and prev_price > 0:
                last_return_bp = ((best_price - prev_price) * 10_000) // prev_price
            else:
                last_return_bp = 0
            total_buy_qty = sum(o.qty for o in buys)
            total_sell_qty = sum(o.qty for o in sells)
            order_imbalance_bp = (
                (total_buy_qty - total_sell_qty) * 10_000
            ) // max(1, total_buy_qty + total_sell_qty)
            mutations.extend(
                (
                    Mutation(
                        op="Patch",
                        target_kind="public",
                        target_id="market",
                        field=f"prev_clearing_price:{asset_id}",
                        value=prev_price,
                        metadata={"asset_id": asset_id},
                    ),
                    Mutation(
                        op="Patch",
                        target_kind="public",
                        target_id="market",
                        field=f"last_return_bp:{asset_id}",
                        value=last_return_bp,
                        metadata={"asset_id": asset_id},
                    ),
                    Mutation(
                        op="Patch",
                        target_kind="public",
                        target_id="market",
                        field=f"order_imbalance_bp:{asset_id}",
                        value=order_imbalance_bp,
                        metadata={
                            "asset_id": asset_id,
                            "buy_qty": total_buy_qty,
                            "sell_qty": total_sell_qty,
                        },
                    ),
                )
            )
            if best_price is not None and best_vol > 0:
                bought_qty_by_agent: dict[str, int] = defaultdict(int)
                for o in buys:
                    fq = fills.get(o.intent_id, 0)
                    if fq > 0:
                        bought_qty_by_agent[o.agent_id] += fq
                for aid in sorted(bought_qty_by_agent.keys()):
                    bq = bought_qty_by_agent[aid]
                    old_qty = max(0, view.balance_of(aid, asset_id, 0))
                    attrs = view.agent_attrs.get(aid, {})
                    raw_cb = (
                        attrs.get(f"avg_cost_basis:{asset_id}")
                        if isinstance(attrs, Mapping)
                        else None
                    )
                    old_cb = raw_cb if (type(raw_cb) is int and raw_cb > 0) else prev_price
                    denom = old_qty + bq
                    new_cb = (old_qty * old_cb + bq * best_price) // denom if denom > 0 else best_price
                    mutations.append(
                        Mutation(
                            op="Patch",
                            target_kind="agent",
                            target_id=aid,
                            field=f"avg_cost_basis:{asset_id}",
                            value=new_cb,
                            metadata={
                                "asset_id": asset_id,
                                "filled_buy_qty": bq,
                                "clearing_price": best_price,
                            },
                        )
                    )

        facts = (
            Fact(
                fact_id=f"k3:{view.tick}:{asset_id}:cleared",
                schema="auction.uniform_call.cleared",
                payload={
                    "asset_id": asset_id,
                    "clearing_price": best_price,
                    "clearing_volume": best_vol,
                    "valid_buys": len(buys),
                    "valid_sells": len(sells),
                    "rejected_count": len(rejected),
                    "policy": policy,
                },
                logical_time=(view.tick, 0, 0),
            ),
        )

        # Certificate invariant proofs.
        cash_delta_sum = sum(cash_deltas.values())
        asset_delta_sum = sum(asset_deltas.values())
        strict_ok = True
        if best_price is not None and best_vol > 0:
            for o in buys:
                if o.price_tick > best_price and fills.get(o.intent_id, 0) != o.qty:
                    strict_ok = False
            for o in sells:
                if o.price_tick < best_price and fills.get(o.intent_id, 0) != o.qty:
                    strict_ok = False

        checks: list[str] = []
        qty_conserved = sum_bought == sum_sold == best_vol
        cash_conserved = cash_delta_sum == 0 and all(
            sum(leg.delta for leg in e.legs) == 0 for e in postings if e.asset == cash_asset
        )
        asset_conserved = asset_delta_sum == 0 and all(
            sum(leg.delta for leg in e.legs) == 0 for e in postings if e.asset == asset_id
        )
        all_outcomes_present = len(outcomes) == len(intents)

        if qty_conserved:
            checks.append("sum_bought_equals_sum_sold")
        if cash_conserved:
            checks.append("sum_cash_deltas_zero")
        if asset_conserved:
            checks.append("sum_asset_deltas_zero")
        if strict_ok:
            checks.append("strict_price_priority_satisfied")
        if all_outcomes_present:
            checks.append("every_intent_has_outcome")

        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=qty_conserved and cash_conserved and asset_conserved and strict_ok and all_outcomes_present,
            summary={
                "asset_id": asset_id,
                "clearing_price": best_price,
                "clearing_volume": best_vol,
                "sum_bought": sum_bought,
                "sum_sold": sum_sold,
                "sum_cash_deltas": cash_delta_sum,
                "sum_asset_deltas": asset_delta_sum,
                "policy": policy,
            },
            checks=tuple(checks),
        )
        return ResolutionPlan(
            outcomes=tuple(outcomes),
            mutations=tuple(mutations),
            postings=tuple(postings),
            events=(),
            facts=facts,
            certificate=cert,
        )


# ---------------------------------------------------------------------------
# K4: Continuous Limit Order Book (`std.lob.continuous@1`)
# ---------------------------------------------------------------------------


@dataclass
class _RestingOrder:
    order_id: str
    agent_id: str
    side: str  # "BUY" | "SELL"
    price_tick: int
    qty: int
    logical_time: tuple[int, int, int]
    logical_seq: int


class _ContinuousLOB:
    """Internal price-time priority limit order book with lazy O(1) cancellation."""

    def __init__(self) -> None:
        self.bids: dict[int, deque[_RestingOrder]] = defaultdict(deque)
        self.asks: dict[int, deque[_RestingOrder]] = defaultdict(deque)
        self.bid_heap: list[int] = []  # stores -price_tick
        self.ask_heap: list[int] = []  # stores +price_tick
        self.active: dict[str, _RestingOrder] = {}

    @classmethod
    def from_snapshot(cls, snapshot: Any) -> _ContinuousLOB:
        book = cls()
        if not isinstance(snapshot, Mapping):
            return book
        for side_key in ("bids", "asks"):
            raw_orders = snapshot.get(side_key, ())
            for item in raw_orders:
                if not isinstance(item, Mapping):
                    continue
                lt_raw = item.get("logical_time", (0, 0, 0))
                lt = (int(lt_raw[0]), int(lt_raw[1]), int(lt_raw[2]))
                order = _RestingOrder(
                    order_id=str(item["order_id"]),
                    agent_id=str(item["agent_id"]),
                    side="BUY" if side_key == "bids" else "SELL",
                    price_tick=assert_int(item["price_tick"], "snapshot.price_tick"),
                    qty=assert_int(item["qty"], "snapshot.qty"),
                    logical_time=lt,
                    logical_seq=assert_int(item.get("logical_seq", 0), "snapshot.logical_seq"),
                )
                if order.qty > 0:
                    book.insert_resting(order)
        return book

    def insert_resting(self, order: _RestingOrder) -> None:
        if order.qty <= 0:
            return
        self.active[order.order_id] = order
        if order.side == "BUY":
            if not self.bids[order.price_tick]:
                heapq.heappush(self.bid_heap, -order.price_tick)
            self.bids[order.price_tick].append(order)
        else:
            if not self.asks[order.price_tick]:
                heapq.heappush(self.ask_heap, order.price_tick)
            self.asks[order.price_tick].append(order)

    def cancel(self, order_id: str) -> _RestingOrder | None:
        return self.active.pop(order_id, None)

    def best_bid(self) -> int | None:
        while self.bid_heap:
            p = -self.bid_heap[0]
            q = self.bids[p]
            while q and q[0].order_id not in self.active:
                q.popleft()
            if q:
                return p
            heapq.heappop(self.bid_heap)
            self.bids.pop(p, None)
        return None

    def best_ask(self) -> int | None:
        while self.ask_heap:
            p = self.ask_heap[0]
            q = self.asks[p]
            while q and q[0].order_id not in self.active:
                q.popleft()
            if q:
                return p
            heapq.heappop(self.ask_heap)
            self.asks.pop(p, None)
        return None

    def has_fok_liquidity(
        self,
        *,
        side: str,
        order_type: str,
        price_tick: int | None,
        qty: int,
        taker_agent: str,
        stp_mode: str,
    ) -> bool:
        """Pure non-mutating check whether an FOK order can fill 100% immediately."""
        needed = qty
        if side == "BUY":
            levels = sorted(self.asks.keys())
            book_map = self.asks
        else:
            levels = sorted(self.bids.keys(), reverse=True)
            book_map = self.bids

        for p in levels:
            if order_type == "LIMIT" and price_tick is not None:
                if side == "BUY" and p > price_tick:
                    break
                if side == "SELL" and p < price_tick:
                    break
            for maker in book_map[p]:
                if maker.order_id not in self.active:
                    continue
                if maker.agent_id == taker_agent:
                    if stp_mode in ("CANCEL_NEWEST", "CANCEL_BOTH"):
                        return False
                    if stp_mode == "CANCEL_OLDEST":
                        continue
                needed -= maker.qty
                if needed <= 0:
                    return True
        return needed <= 0

    def to_snapshot(self) -> dict[str, list[dict[str, Any]]]:
        bids_out: list[dict[str, Any]] = []
        for p in sorted(self.bids.keys(), reverse=True):
            for o in self.bids[p]:
                if o.order_id in self.active and o.qty > 0:
                    bids_out.append(
                        {
                            "order_id": o.order_id,
                            "agent_id": o.agent_id,
                            "price_tick": o.price_tick,
                            "qty": o.qty,
                            "logical_time": list(o.logical_time),
                            "logical_seq": o.logical_seq,
                        }
                    )
        asks_out: list[dict[str, Any]] = []
        for p in sorted(self.asks.keys()):
            for o in self.asks[p]:
                if o.order_id in self.active and o.qty > 0:
                    asks_out.append(
                        {
                            "order_id": o.order_id,
                            "agent_id": o.agent_id,
                            "price_tick": o.price_tick,
                            "qty": o.qty,
                            "logical_time": list(o.logical_time),
                            "logical_seq": o.logical_seq,
                        }
                    )
        return {"bids": bids_out, "asks": asks_out}


class ContinuousLOBKernel:
    """K4: Deterministic price-time priority Continuous LOB (`std.lob.continuous@1`)."""

    KERNEL_ID = "std.lob.continuous@1"

    def properties(self) -> KernelProperties:
        return KernelProperties(
            kernel_id=self.KERNEL_ID,
            input_semantics="ordered_sequence",
            deterministic=True,
            permutation_invariant=False,
            partitionable_by=("asset_id",),
            resource_scope=("ledger.cash", "ledger.asset", "market.lob"),
            staleness_class=StalenessClass.EXPLICIT_ORDER,
            complexity="O(M log M + F)",
            tie_break="logical_time_then_logical_seq_then_intent_id",
        )

    def resolve(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        asset_id = str(params.get("asset_id", params.get("_group_key", "SHARE")))
        cash_asset = str(params.get("cash_asset", "cash"))
        stp_mode = str(params.get("stp_mode", "CANCEL_NEWEST")).upper()
        if stp_mode not in ("CANCEL_NEWEST", "CANCEL_OLDEST", "CANCEL_BOTH", "NONE"):
            raise ValueError(f"Unsupported stp_mode: {stp_mode!r}")

        book_key = f"lob:{asset_id}"
        if book_key in view.public_state and view.public_state[book_key] is not None:
            existing_snapshot = view.public_state[book_key]
        elif "lob_book" in view.extra and view.extra["lob_book"] is not None:
            existing_snapshot = view.extra["lob_book"]
        else:
            existing_snapshot = params.get("initial_book")
        lob = _ContinuousLOB.from_snapshot(existing_snapshot)

        # Strictly order intents by (logical_time, logical_seq, intent_id) — NEVER physical time!
        ordered = sorted(
            intents,
            key=lambda i: (i.logical_time, i.logical_seq, i.intent_id),
        )

        postings: list[JournalEntry] = []
        trades_info: list[dict[str, Any]] = []
        filled_qty_by_intent: dict[str, int] = defaultdict(int)
        notional_by_intent: dict[str, int] = defaultdict(int)
        status_override: dict[str, tuple[str, dict[str, Any]]] = {}
        stp_triggered_count = 0
        self_trades_count = 0
        trade_seq = 0
        sum_trade_qty = 0

        for intent in ordered:
            payload = intent.payload
            action = str(
                payload.get(
                    "order_type",
                    payload.get("action", "CANCEL" if intent.intent_type.upper() == "CANCEL" else "LIMIT"),
                )
            ).upper()

            if action == "CANCEL":
                target_id = str(payload.get("target_order_id", payload.get("order_id", "")))
                maker = lob.active.get(target_id)
                if maker is None:
                    status_override[intent.intent_id] = (
                        "REJECTED",
                        {"reason": "order_not_found", "target_order_id": target_id},
                    )
                elif maker.agent_id != intent.agent_id:
                    status_override[intent.intent_id] = (
                        "REJECTED",
                        {"reason": "not_order_owner", "target_order_id": target_id},
                    )
                else:
                    removed = lob.cancel(target_id)
                    assert removed is not None
                    status_override[intent.intent_id] = (
                        "CANCELLED",
                        {"target_order_id": target_id, "cancelled_qty": removed.qty},
                    )
                    if target_id in filled_qty_by_intent and target_id not in status_override:
                        # Resting order from earlier in the same tick was explicitly cancelled.
                        status_override[target_id] = (
                            "PARTIAL_FILL" if filled_qty_by_intent[target_id] > 0 else "CANCELLED",
                            {"cancelled_by": intent.intent_id},
                        )
                continue

            if action not in ("LIMIT", "MARKET"):
                status_override[intent.intent_id] = ("REJECTED", {"reason": f"invalid_order_type:{action}"})
                continue

            side = str(payload.get("side", "")).upper()
            if side not in ("BUY", "SELL"):
                status_override[intent.intent_id] = ("REJECTED", {"reason": f"invalid_side:{side}"})
                continue

            raw_qty = payload.get("qty")
            if type(raw_qty) is not int or raw_qty <= 0:
                status_override[intent.intent_id] = ("REJECTED", {"reason": "invalid_qty"})
                continue

            tif = str(payload.get("tif", "IOC" if action == "MARKET" else "GTC")).upper()
            if tif not in ("GTC", "IOC", "FOK"):
                status_override[intent.intent_id] = ("REJECTED", {"reason": f"invalid_tif:{tif}"})
                continue
            if action == "MARKET" and tif == "GTC":
                tif = "IOC"

            raw_price = payload.get("price_tick", payload.get("price"))
            price_tick: int | None = None
            if action == "LIMIT":
                if type(raw_price) is not int or raw_price <= 0:
                    status_override[intent.intent_id] = ("REJECTED", {"reason": "invalid_limit_price"})
                    continue
                price_tick = raw_price

            if tif == "FOK":
                if not lob.has_fok_liquidity(
                    side=side,
                    order_type=action,
                    price_tick=price_tick,
                    qty=raw_qty,
                    taker_agent=intent.agent_id,
                    stp_mode=stp_mode,
                ):
                    status_override[intent.intent_id] = (
                        "UNFILLED",
                        {"reason": "fok_insufficient_liquidity", "tif": "FOK"},
                    )
                    continue

            rem = raw_qty
            stp_hit = False
            while rem > 0:
                best_p = lob.best_ask() if side == "BUY" else lob.best_bid()
                if best_p is None:
                    break
                if action == "LIMIT" and price_tick is not None:
                    if side == "BUY" and best_p > price_tick:
                        break
                    if side == "SELL" and best_p < price_tick:
                        break

                level_q = lob.asks[best_p] if side == "BUY" else lob.bids[best_p]
                maker = level_q[0]
                if maker.order_id not in lob.active:
                    level_q.popleft()
                    continue

                if maker.agent_id == intent.agent_id and stp_mode != "NONE":
                    stp_hit = True
                    stp_triggered_count += 1
                    if stp_mode == "CANCEL_NEWEST":
                        rem = 0
                        break
                    if stp_mode == "CANCEL_OLDEST":
                        level_q.popleft()
                        lob.active.pop(maker.order_id, None)
                        continue
                    if stp_mode == "CANCEL_BOTH":
                        level_q.popleft()
                        lob.active.pop(maker.order_id, None)
                        rem = 0
                        break

                fill = min(rem, maker.qty)
                notional = fill * best_p
                buyer = intent.agent_id if side == "BUY" else maker.agent_id
                seller = maker.agent_id if side == "BUY" else intent.agent_id
                if buyer == seller:
                    self_trades_count += 1

                trade_seq += 1
                sum_trade_qty += fill
                filled_qty_by_intent[intent.intent_id] += fill
                notional_by_intent[intent.intent_id] += notional
                filled_qty_by_intent[maker.order_id] += fill
                notional_by_intent[maker.order_id] += notional

                if buyer != seller:
                    postings.append(
                        JournalEntry(
                            entry_id=f"k4:{view.tick}:{asset_id}:t{trade_seq}:cash",
                            asset=cash_asset,
                            legs=(
                                JournalLeg(account=buyer, delta=-notional),
                                JournalLeg(account=seller, delta=notional),
                            ),
                            memo=f"lob_trade:{intent.intent_id}->{maker.order_id}@{best_p}x{fill}",
                            institution_id=self.KERNEL_ID,
                        )
                    )
                    postings.append(
                        JournalEntry(
                            entry_id=f"k4:{view.tick}:{asset_id}:t{trade_seq}:asset",
                            asset=asset_id,
                            legs=(
                                JournalLeg(account=seller, delta=-fill),
                                JournalLeg(account=buyer, delta=fill),
                            ),
                            memo=f"lob_trade:{intent.intent_id}->{maker.order_id}@{best_p}x{fill}",
                            institution_id=self.KERNEL_ID,
                        )
                    )

                trades_info.append(
                    {
                        "trade_seq": trade_seq,
                        "taker_id": intent.intent_id,
                        "maker_id": maker.order_id,
                        "buyer": buyer,
                        "seller": seller,
                        "price_tick": best_p,
                        "qty": fill,
                    }
                )

                rem -= fill
                maker.qty -= fill
                if maker.qty == 0:
                    level_q.popleft()
                    lob.active.pop(maker.order_id, None)

            if rem > 0 and action == "LIMIT" and tif == "GTC" and price_tick is not None:
                lob.insert_resting(
                    _RestingOrder(
                        order_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        side=side,
                        price_tick=price_tick,
                        qty=rem,
                        logical_time=intent.logical_time,
                        logical_seq=intent.logical_seq,
                    )
                )
            elif stp_hit and filled_qty_by_intent[intent.intent_id] == 0:
                status_override[intent.intent_id] = (
                    "REJECTED",
                    {"reason": f"stp_{stp_mode.lower()}", "tif": tif},
                )

        # Build deterministic Outcomes for every submitted intent in execution order.
        outcomes: list[Outcome] = []
        for intent in ordered:
            if intent.intent_id in status_override:
                st, det = status_override[intent.intent_id]
                outcomes.append(
                    Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status=st,
                        filled_qty=filled_qty_by_intent.get(intent.intent_id, 0),
                        details={**det, "asset_id": asset_id},
                    )
                )
                continue

            req_qty = int(intent.payload.get("qty", 0))
            fq = filled_qty_by_intent.get(intent.intent_id, 0)
            resting_obj = lob.active.get(intent.intent_id)
            resting_qty = resting_obj.qty if resting_obj is not None else 0

            if fq == req_qty and req_qty > 0:
                st = "FILLED"
            elif fq > 0:
                st = "PARTIAL_FILL"
            elif resting_qty > 0:
                st = "RESTING"
            else:
                st = "UNFILLED"

            outcomes.append(
                Outcome(
                    intent_id=intent.intent_id,
                    agent_id=intent.agent_id,
                    status=st,
                    filled_qty=fq,
                    details={
                        "asset_id": asset_id,
                        "side": str(intent.payload.get("side", "")).upper(),
                        "requested_qty": req_qty,
                        "resting_qty": resting_qty,
                        "notional": notional_by_intent.get(intent.intent_id, 0),
                    },
                )
            )

        best_bid_after = lob.best_bid()
        best_ask_after = lob.best_ask()
        not_crossed = (
            best_bid_after is None
            or best_ask_after is None
            or best_bid_after < best_ask_after
        )
        postings_balanced = all(sum(leg.delta for leg in e.legs) == 0 for e in postings)
        stp_clean = (stp_mode == "NONE") or (self_trades_count == 0)

        mutations = (
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="market",
                field=f"lob:{asset_id}",
                value=lob.to_snapshot(),
                metadata={"asset_id": asset_id},
            ),
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="market",
                field=f"lob_top:{asset_id}",
                value={"best_bid": best_bid_after, "best_ask": best_ask_after},
                metadata={"asset_id": asset_id},
            ),
        )

        facts = (
            Fact(
                fact_id=f"k4:{view.tick}:{asset_id}:summary",
                schema="lob.continuous.tick_summary",
                payload={
                    "asset_id": asset_id,
                    "trade_count": len(trades_info),
                    "total_volume": sum_trade_qty,
                    "best_bid": best_bid_after,
                    "best_ask": best_ask_after,
                    "stp_triggered_count": stp_triggered_count,
                    "trades": trades_info,
                },
                logical_time=(view.tick, 0, 0),
            ),
        )

        checks: list[str] = []
        if postings_balanced:
            checks.append("all_dvp_postings_zero_sum")
        if not_crossed:
            checks.append("post_tick_book_not_crossed")
        if stp_clean:
            checks.append("stp_no_self_trades")
        if len(outcomes) == len(intents):
            checks.append("every_intent_has_outcome")

        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=postings_balanced and not_crossed and stp_clean and (len(outcomes) == len(intents)),
            summary={
                "asset_id": asset_id,
                "trade_count": len(trades_info),
                "total_volume": sum_trade_qty,
                "best_bid": best_bid_after,
                "best_ask": best_ask_after,
                "stp_mode": stp_mode,
                "stp_triggered_count": stp_triggered_count,
            },
            checks=tuple(checks),
        )
        return ResolutionPlan(
            outcomes=tuple(outcomes),
            mutations=mutations,
            postings=tuple(postings),
            events=(),
            facts=facts,
            certificate=cert,
        )
