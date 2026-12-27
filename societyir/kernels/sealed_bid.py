"""K9: Deterministic Sealed-Bid Auction Kernel (`std.auction.sealed_bid@1`).

Supports single-item and multi-item sealed-bid auctions in exact integer minor units:
- Forward auctions (`direction="forward"`): highest eligible bid wins.
- Reverse procurement auctions (`direction="reverse"`): lowest eligible ask wins.
- First-price (`payment_rule="first_price"`) and Vickrey second-price
  (`payment_rule="second_price"`) payment rules:
    * Forward second-price:  p = max(r, b_(2)) when >= 2 eligible bids,
                             or `single_bidder_policy` in {"reserve", "bid"}.
    * Reverse second-price:  p = min(r, a_(2)) (or a_(2) if r is None) when >= 2
                             eligible asks, or `single_bidder_policy` in {"reserve", "bid"}.
- Strict balance enforcement (`enforce_balances=True`) preventing overspending across
  multi-item bids within the same tick.
- Optional conserved `item_asset` delivery alongside exact zero-sum cash postings.
- Deterministic, permutation-invariant tie-breaking via `AddressedRNG` or canonical `agent_id`.

References:
- Vickrey (1961), *Counterspeculation, Auctions, and Competitive Sealed Tenders*, J. Finance.
- Krishna (2009), *Auction Theory* (2nd ed.), Academic Press.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from societyir.experiment.random_streams import AddressedRNG
from societyir.kernels.protocol import FrozenView, ResourceEnvelope, assert_int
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
    "SealedBidAuctionKernel",
]


@dataclass(frozen=True)
class _ParsedBid:
    intent: Intent
    lot_id: str
    bid_amount: int
    tie_key: tuple[int, str, str]


class SealedBidAuctionKernel:
    """K9: Sealed-Bid Auction Kernel (`std.auction.sealed_bid@1`)."""

    KERNEL_ID = "std.auction.sealed_bid@1"

    def properties(self) -> KernelProperties:
        return KernelProperties(
            kernel_id=self.KERNEL_ID,
            input_semantics="multiset",
            deterministic=True,
            permutation_invariant=True,
            partitionable_by=("auction_id",),
            resource_scope=("ledger.cash", "ledger.asset", "auction.sealed_bid"),
            staleness_class=StalenessClass.STRICT_LOGICAL_BATCH,
            complexity="O(M log M)",
            tie_break="addressed_blake2b_then_agent_id_then_intent_id",
        )

    def resolve(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        auction_id = str(params.get("auction_id", params.get("_group_key", "default")))
        direction = str(params.get("direction", "forward")).lower()
        if direction not in ("forward", "reverse"):
            raise ValueError(f"Unsupported direction: {direction!r} (expected 'forward' or 'reverse')")

        payment_rule = str(params.get("payment_rule", "first_price")).lower()
        if payment_rule not in ("first_price", "second_price"):
            raise ValueError(
                f"Unsupported payment_rule: {payment_rule!r} (expected 'first_price' or 'second_price')"
            )

        single_bidder_policy = str(params.get("single_bidder_policy", "reserve")).lower()
        if single_bidder_policy not in ("reserve", "bid"):
            raise ValueError(
                f"Unsupported single_bidder_policy: {single_bidder_policy!r} (expected 'reserve' or 'bid')"
            )

        tie_break = str(params.get("tie_break", "addressed_rng")).lower()
        if tie_break not in ("addressed_rng", "agent_id", "intent_id"):
            raise ValueError(
                f"Unsupported tie_break: {tie_break!r} (expected 'addressed_rng', 'agent_id', or 'intent_id')"
            )

        budget_reservation = str(params.get("budget_reservation", "winner_debit")).lower()
        if budget_reservation not in ("winner_debit", "upfront_commit"):
            raise ValueError(
                f"Unsupported budget_reservation: {budget_reservation!r} "
                "(expected 'winner_debit' or 'upfront_commit')"
            )

        raw_reserve = params.get("reserve_price")
        reserve_price: int | None
        if raw_reserve is None:
            reserve_price = 0 if direction == "forward" else None
        else:
            reserve_price = assert_int(raw_reserve, "reserve_price")
            if reserve_price < 0:
                raise ValueError(f"reserve_price must be >= 0, got {reserve_price}")

        raw_bid_unit = params.get("bid_unit", 1)
        bid_unit = assert_int(raw_bid_unit, "bid_unit")
        if bid_unit <= 0:
            raise ValueError(f"bid_unit must be > 0, got {bid_unit}")

        seller_account = str(params.get("seller_account", "@seller"))
        buyer_account = str(params.get("buyer_account", "@buyer"))
        cash_asset = str(params.get("cash_asset", "cash"))
        raw_item_asset = params.get("item_asset")
        item_asset: str | None = str(raw_item_asset) if raw_item_asset else None
        item_qty = assert_int(params.get("item_qty", 1), "item_qty")
        if item_qty <= 0:
            raise ValueError(f"item_qty must be > 0, got {item_qty}")

        enforce_balances = bool(params.get("enforce_balances", True))
        raw_eligible = params.get("eligible_agents")
        eligible_set: frozenset[str] | None = (
            frozenset(str(a) for a in raw_eligible) if raw_eligible is not None else None
        )

        # Canonicalize intents strictly by intent_id so resolution is 100% permutation-invariant.
        ordered_intents = sorted(intents, key=lambda x: x.intent_id)

        outcomes_by_id: dict[str, Outcome] = {}
        lots: dict[str, list[_ParsedBid]] = defaultdict(list)

        def _make_tie_key(lot_id: str, intent: Intent) -> tuple[int, str, str]:
            if tie_break == "addressed_rng":
                u64 = rng.u64(
                    "k9_sealed_bid_tie",
                    view.tick,
                    auction_id,
                    lot_id,
                    intent.agent_id,
                    intent.intent_id,
                )
                return (u64, intent.agent_id, intent.intent_id)
            if tie_break == "agent_id":
                return (0, intent.agent_id, intent.intent_id)
            return (0, "", intent.intent_id)

        def _initial_cash_available(account: str) -> int:
            bal = view.balance_of(account, cash_asset, 0)
            b_acct_asset = resources.budget(f"{account}:{cash_asset}")
            b_acct = resources.budget(account)
            avail = bal
            if b_acct_asset is not None:
                avail = min(avail, b_acct_asset)
            if b_acct is not None:
                avail = min(avail, b_acct)
            return avail

        def _initial_item_available(account: str) -> int:
            if item_asset is None:
                return 0
            bal = view.balance_of(account, item_asset, 0)
            b_acct_asset = resources.budget(f"{account}:{item_asset}")
            return min(bal, b_acct_asset) if b_acct_asset is not None else bal

        cash_allowed = resources.allows_asset(cash_asset)
        item_allowed = True if item_asset is None else resources.allows_asset(item_asset)

        # Pass 1: Syntax, resource capability, eligibility, and reserve validation.
        rejected_reserve_by_lot: dict[str, int] = defaultdict(int)
        rejected_funds_by_lot: dict[str, int] = defaultdict(int)
        all_lot_ids: set[str] = set()

        for intent in ordered_intents:
            payload = intent.payload
            lot_id = str(payload.get("lot_id", payload.get("item_id", auction_id)))
            all_lot_ids.add(lot_id)

            if not cash_allowed or not item_allowed:
                outcomes_by_id[intent.intent_id] = Outcome(
                    intent_id=intent.intent_id,
                    agent_id=intent.agent_id,
                    status="REJECTED",
                    filled_qty=0,
                    details={"reason": "asset_not_allowed", "auction_id": auction_id, "lot_id": lot_id},
                )
                continue

            if not resources.allows_account(intent.agent_id):
                outcomes_by_id[intent.intent_id] = Outcome(
                    intent_id=intent.intent_id,
                    agent_id=intent.agent_id,
                    status="REJECTED",
                    filled_qty=0,
                    details={"reason": "account_not_allowed", "auction_id": auction_id, "lot_id": lot_id},
                )
                continue

            if eligible_set is not None and intent.agent_id not in eligible_set:
                outcomes_by_id[intent.intent_id] = Outcome(
                    intent_id=intent.intent_id,
                    agent_id=intent.agent_id,
                    status="REJECTED",
                    filled_qty=0,
                    details={"reason": "agent_ineligible", "auction_id": auction_id, "lot_id": lot_id},
                )
                continue

            raw_amount = payload.get(
                "bid",
                payload.get("ask", payload.get("price", payload.get("amount"))),
            )
            if type(raw_amount) is not int or raw_amount < 0:
                outcomes_by_id[intent.intent_id] = Outcome(
                    intent_id=intent.intent_id,
                    agent_id=intent.agent_id,
                    status="REJECTED",
                    filled_qty=0,
                    details={"reason": "invalid_bid_amount", "auction_id": auction_id, "lot_id": lot_id},
                )
                continue

            if raw_amount % bid_unit != 0:
                outcomes_by_id[intent.intent_id] = Outcome(
                    intent_id=intent.intent_id,
                    agent_id=intent.agent_id,
                    status="REJECTED",
                    filled_qty=0,
                    details={"reason": "bid_not_multiple_of_unit", "auction_id": auction_id, "lot_id": lot_id},
                )
                continue

            # Reserve price check.
            if direction == "forward":
                assert reserve_price is not None
                if raw_amount < reserve_price:
                    rejected_reserve_by_lot[lot_id] += 1
                    outcomes_by_id[intent.intent_id] = Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status="REJECTED_RESERVE",
                        filled_qty=0,
                        details={
                            "reason": "below_reserve_price",
                            "auction_id": auction_id,
                            "lot_id": lot_id,
                            "bid": raw_amount,
                            "reserve_price": reserve_price,
                        },
                    )
                    continue
            else:
                if reserve_price is not None and raw_amount > reserve_price:
                    rejected_reserve_by_lot[lot_id] += 1
                    outcomes_by_id[intent.intent_id] = Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status="REJECTED_RESERVE",
                        filled_qty=0,
                        details={
                            "reason": "above_reserve_price",
                            "auction_id": auction_id,
                            "lot_id": lot_id,
                            "ask": raw_amount,
                            "reserve_price": reserve_price,
                        },
                    )
                    continue

            lots[lot_id].append(
                _ParsedBid(
                    intent=intent,
                    lot_id=lot_id,
                    bid_amount=raw_amount,
                    tie_key=_make_tie_key(lot_id, intent),
                )
            )

        # Running balance trackers (strict exact integers) across all lots in this tick.
        remaining_cash: dict[str, int] = {}
        remaining_item: dict[str, int] = {}

        def _get_cash(acct: str) -> int:
            if acct not in remaining_cash:
                remaining_cash[acct] = _initial_cash_available(acct)
            return remaining_cash[acct]

        def _get_item(acct: str) -> int:
            if acct not in remaining_item:
                remaining_item[acct] = _initial_item_available(acct)
            return remaining_item[acct]

        # Optional upfront budget reservation across all lots in canonical order.
        if enforce_balances and direction == "forward" and budget_reservation == "upfront_commit":
            flat_bids: list[_ParsedBid] = []
            for lid in sorted(lots.keys()):
                flat_bids.extend(lots[lid])
            flat_bids.sort(key=lambda b: (b.lot_id, -b.bid_amount, b.tie_key))
            reserved_cash: dict[str, int] = defaultdict(int)
            filtered_lots: dict[str, list[_ParsedBid]] = defaultdict(list)
            for b in flat_bids:
                avail = _get_cash(b.intent.agent_id)
                if reserved_cash[b.intent.agent_id] + b.bid_amount > avail:
                    rejected_funds_by_lot[b.lot_id] += 1
                    outcomes_by_id[b.intent.intent_id] = Outcome(
                        intent_id=b.intent.intent_id,
                        agent_id=b.intent.agent_id,
                        status="REJECTED_FUNDS",
                        filled_qty=0,
                        details={
                            "reason": "insufficient_cash_upfront",
                            "auction_id": auction_id,
                            "lot_id": b.lot_id,
                            "bid": b.bid_amount,
                            "available_cash": avail - reserved_cash[b.intent.agent_id],
                        },
                    )
                    continue
                reserved_cash[b.intent.agent_id] += b.bid_amount
                filtered_lots[b.lot_id].append(b)
            lots = filtered_lots

        if not all_lot_ids:
            all_lot_ids.add(auction_id)

        postings: list[JournalEntry] = []
        facts: list[Fact] = []
        mutations: list[Mutation] = []

        cash_deltas_total: dict[str, int] = defaultdict(int)
        item_deltas_total: dict[str, int] = defaultdict(int)
        lot_summaries: dict[str, dict[str, Any]] = {}

        payment_rule_ok = True
        reserve_ok = True
        balances_ok = True
        winner_count_ok = True

        for lot_id in sorted(all_lot_ids):
            raw_lot_bids = lots.get(lot_id, [])

            # Sort canonically by price priority + deterministic tie_key.
            if direction == "forward":
                raw_lot_bids.sort(key=lambda b: (-b.bid_amount, b.tie_key))
            else:
                raw_lot_bids.sort(key=lambda b: (b.bid_amount, b.tie_key))

            # Per-lot balance / inventory eligibility filter against live remaining balances.
            eligible_bids: list[_ParsedBid] = []
            for b in raw_lot_bids:
                if enforce_balances:
                    if direction == "forward":
                        avail_c = _get_cash(b.intent.agent_id)
                        if b.bid_amount > avail_c:
                            rejected_funds_by_lot[lot_id] += 1
                            outcomes_by_id[b.intent.intent_id] = Outcome(
                                intent_id=b.intent.intent_id,
                                agent_id=b.intent.agent_id,
                                status="REJECTED_FUNDS",
                                filled_qty=0,
                                details={
                                    "reason": "insufficient_cash",
                                    "auction_id": auction_id,
                                    "lot_id": lot_id,
                                    "bid": b.bid_amount,
                                    "available_cash": avail_c,
                                },
                            )
                            continue
                    else:
                        # Reverse procurement: check supplier inventory (if item_asset) and buyer cash.
                        if item_asset is not None and _get_item(b.intent.agent_id) < item_qty:
                            rejected_funds_by_lot[lot_id] += 1
                            outcomes_by_id[b.intent.intent_id] = Outcome(
                                intent_id=b.intent.intent_id,
                                agent_id=b.intent.agent_id,
                                status="REJECTED_FUNDS",
                                filled_qty=0,
                                details={
                                    "reason": "insufficient_item_inventory",
                                    "auction_id": auction_id,
                                    "lot_id": lot_id,
                                    "ask": b.bid_amount,
                                },
                            )
                            continue
                        avail_buyer = _get_cash(buyer_account)
                        if b.bid_amount > avail_buyer:
                            rejected_funds_by_lot[lot_id] += 1
                            outcomes_by_id[b.intent.intent_id] = Outcome(
                                intent_id=b.intent.intent_id,
                                agent_id=b.intent.agent_id,
                                status="REJECTED_FUNDS",
                                filled_qty=0,
                                details={
                                    "reason": "buyer_insufficient_cash",
                                    "auction_id": auction_id,
                                    "lot_id": lot_id,
                                    "ask": b.bid_amount,
                                    "buyer_available_cash": avail_buyer,
                                },
                            )
                            continue
                eligible_bids.append(b)

            # Forward auction with conserved item_asset: verify seller holds item_qty.
            seller_lacks_item = (
                enforce_balances
                and direction == "forward"
                and item_asset is not None
                and _get_item(seller_account) < item_qty
            )
            if seller_lacks_item and eligible_bids:
                for b in eligible_bids:
                    rejected_funds_by_lot[lot_id] += 1
                    outcomes_by_id[b.intent.intent_id] = Outcome(
                        intent_id=b.intent.intent_id,
                        agent_id=b.intent.agent_id,
                        status="REJECTED_FUNDS",
                        filled_qty=0,
                        details={
                            "reason": "seller_insufficient_item",
                            "auction_id": auction_id,
                            "lot_id": lot_id,
                            "bid": b.bid_amount,
                        },
                    )
                eligible_bids = []

            winner: _ParsedBid | None = None
            clearing_price: int | None = None
            second_bid_amount: int | None = None

            if eligible_bids:
                winner = eligible_bids[0]
                if len(eligible_bids) >= 2:
                    second_bid_amount = eligible_bids[1].bid_amount

                # Compute exact integer clearing price according to direction & payment_rule.
                if payment_rule == "first_price":
                    clearing_price = winner.bid_amount
                else:
                    if direction == "forward":
                        assert reserve_price is not None
                        if second_bid_amount is not None:
                            clearing_price = max(reserve_price, second_bid_amount)
                        else:
                            clearing_price = (
                                reserve_price if single_bidder_policy == "reserve" else winner.bid_amount
                            )
                    else:
                        if second_bid_amount is not None:
                            clearing_price = (
                                min(reserve_price, second_bid_amount)
                                if reserve_price is not None
                                else second_bid_amount
                            )
                        else:
                            if single_bidder_policy == "reserve" and reserve_price is not None:
                                clearing_price = reserve_price
                            else:
                                clearing_price = winner.bid_amount

                # Reverse auction affordability check: if computed payment exceeds buyer balance,
                # strictly reject as REJECTED_FUNDS rather than silently truncating clearing_price!
                if enforce_balances and direction == "reverse":
                    avail_buyer = _get_cash(buyer_account)
                    if clearing_price > avail_buyer:
                        unaffordable_price = clearing_price
                        for b in eligible_bids:
                            rejected_funds_by_lot[lot_id] += 1
                            outcomes_by_id[b.intent.intent_id] = Outcome(
                                intent_id=b.intent.intent_id,
                                agent_id=b.intent.agent_id,
                                status="REJECTED_FUNDS",
                                filled_qty=0,
                                details={
                                    "reason": "buyer_insufficient_funds",
                                    "auction_id": auction_id,
                                    "lot_id": lot_id,
                                    "direction": direction,
                                    "payment_rule": payment_rule,
                                    "bid": b.bid_amount,
                                    "required_clearing_price": unaffordable_price,
                                    "available_buyer_cash": avail_buyer,
                                },
                            )
                        eligible_bids = []
                        winner = None
                        clearing_price = None

            winners_this_lot = 0
            if winner is not None and clearing_price is not None:
                winners_this_lot = 1
                # Verify certificate mathematical properties.
                if direction == "forward":
                    assert reserve_price is not None
                    if winner.bid_amount < reserve_price or clearing_price < reserve_price:
                        reserve_ok = False
                    if payment_rule == "first_price":
                        if clearing_price != winner.bid_amount:
                            payment_rule_ok = False
                    else:
                        expected_p = (
                            max(reserve_price, second_bid_amount)
                            if second_bid_amount is not None
                            else (reserve_price if single_bidder_policy == "reserve" else winner.bid_amount)
                        )
                        if clearing_price != expected_p:
                            payment_rule_ok = False
                else:
                    if reserve_price is not None and (
                        winner.bid_amount > reserve_price or clearing_price > reserve_price
                    ):
                        reserve_ok = False
                    if payment_rule == "first_price":
                        if clearing_price != winner.bid_amount:
                            payment_rule_ok = False
                    else:
                        if second_bid_amount is not None:
                            expected_p = (
                                min(reserve_price, second_bid_amount)
                                if reserve_price is not None
                                else second_bid_amount
                            )
                        else:
                            expected_p = (
                                reserve_price
                                if (single_bidder_policy == "reserve" and reserve_price is not None)
                                else winner.bid_amount
                            )
                        if clearing_price != expected_p:
                            payment_rule_ok = False

                # Emit balanced cash JournalEntry & debit running balances.
                payer = winner.intent.agent_id if direction == "forward" else buyer_account
                payee = seller_account if direction == "forward" else winner.intent.agent_id

                if enforce_balances:
                    if _get_cash(payer) < clearing_price:
                        balances_ok = False
                    remaining_cash[payer] = _get_cash(payer) - clearing_price
                    remaining_cash[payee] = _get_cash(payee) + clearing_price

                if clearing_price > 0 and payer != payee:
                    postings.append(
                        JournalEntry(
                            entry_id=f"k9:{view.tick}:{auction_id}:{lot_id}:cash",
                            asset=cash_asset,
                            legs=(
                                JournalLeg(account=payer, delta=-clearing_price),
                                JournalLeg(account=payee, delta=clearing_price),
                            ),
                            memo=f"sealed_bid:{direction}:{payment_rule}:{lot_id}@{clearing_price}",
                            institution_id=self.KERNEL_ID,
                        )
                    )
                    cash_deltas_total[payer] -= clearing_price
                    cash_deltas_total[payee] += clearing_price

                # Optional conserved item delivery posting.
                if item_asset is not None:
                    item_from = seller_account if direction == "forward" else winner.intent.agent_id
                    item_to = winner.intent.agent_id if direction == "forward" else buyer_account
                    if enforce_balances:
                        if _get_item(item_from) < item_qty:
                            balances_ok = False
                        remaining_item[item_from] = _get_item(item_from) - item_qty
                        remaining_item[item_to] = _get_item(item_to) + item_qty
                    if item_from != item_to:
                        postings.append(
                            JournalEntry(
                                entry_id=f"k9:{view.tick}:{auction_id}:{lot_id}:item",
                                asset=item_asset,
                                legs=(
                                    JournalLeg(account=item_from, delta=-item_qty),
                                    JournalLeg(account=item_to, delta=item_qty),
                                ),
                                memo=f"sealed_bid_item:{lot_id}:{item_asset}x{item_qty}",
                                institution_id=self.KERNEL_ID,
                            )
                        )
                        item_deltas_total[item_from] -= item_qty
                        item_deltas_total[item_to] += item_qty

                # Outcomes for winner and losing eligible bidders.
                outcomes_by_id[winner.intent.intent_id] = Outcome(
                    intent_id=winner.intent.intent_id,
                    agent_id=winner.intent.agent_id,
                    status="WON",
                    filled_qty=item_qty,
                    details={
                        "auction_id": auction_id,
                        "lot_id": lot_id,
                        "direction": direction,
                        "payment_rule": payment_rule,
                        "bid": winner.bid_amount,
                        "clearing_price": clearing_price,
                        "second_bid": second_bid_amount,
                        "reserve_price": reserve_price,
                    },
                )
                for loser in eligible_bids[1:]:
                    outcomes_by_id[loser.intent.intent_id] = Outcome(
                        intent_id=loser.intent.intent_id,
                        agent_id=loser.intent.agent_id,
                        status="LOST",
                        filled_qty=0,
                        details={
                            "auction_id": auction_id,
                            "lot_id": lot_id,
                            "direction": direction,
                            "payment_rule": payment_rule,
                            "bid": loser.bid_amount,
                            "clearing_price": clearing_price,
                            "winner": winner.intent.agent_id,
                        },
                    )
            else:
                for b in eligible_bids:
                    outcomes_by_id[b.intent.intent_id] = Outcome(
                        intent_id=b.intent.intent_id,
                        agent_id=b.intent.agent_id,
                        status="LOST",
                        filled_qty=0,
                        details={
                            "auction_id": auction_id,
                            "lot_id": lot_id,
                            "direction": direction,
                            "payment_rule": payment_rule,
                            "bid": b.bid_amount,
                            "clearing_price": None,
                        },
                    )

            if winners_this_lot > 1:
                winner_count_ok = False

            lot_summary = {
                "auction_id": auction_id,
                "lot_id": lot_id,
                "direction": direction,
                "payment_rule": payment_rule,
                "reserve_price": reserve_price,
                "cleared": winner is not None and clearing_price is not None,
                "winner": winner.intent.agent_id if winner is not None else None,
                "winning_intent_id": winner.intent.intent_id if winner is not None else None,
                "winning_bid": winner.bid_amount if winner is not None else None,
                "second_bid": second_bid_amount,
                "clearing_price": clearing_price,
                "eligible_count": len(eligible_bids),
                "rejected_reserve_count": rejected_reserve_by_lot[lot_id],
                "rejected_funds_count": rejected_funds_by_lot[lot_id],
                "tick": view.tick,
            }
            lot_summaries[lot_id] = lot_summary

            facts.append(
                Fact(
                    fact_id=f"k9:{view.tick}:{auction_id}:{lot_id}:cleared",
                    schema="auction.sealed_bid.cleared",
                    payload=dict(lot_summary),
                    logical_time=(view.tick, 0, 0),
                )
            )
            mutations.append(
                Mutation(
                    op="Patch",
                    target_kind="public",
                    target_id=auction_id,
                    field=f"sealed_bid:last_clearing:{lot_id}",
                    value=dict(lot_summary),
                    metadata={"auction_id": auction_id, "lot_id": lot_id},
                )
            )

        # Emit outcomes in canonical intent_id order.
        outcomes = tuple(outcomes_by_id[i.intent_id] for i in ordered_intents)

        # Certificate invariant proofs.
        sum_cash_deltas = sum(cash_deltas_total.values())
        sum_item_deltas = sum(item_deltas_total.values())
        cash_conserved = sum_cash_deltas == 0 and all(
            sum(leg.delta for leg in e.legs) == 0 for e in postings if e.asset == cash_asset
        )
        item_conserved = sum_item_deltas == 0 and all(
            sum(leg.delta for leg in e.legs) == 0 for e in postings if item_asset and e.asset == item_asset
        )
        all_outcomes_present = len(outcomes) == len(intents)

        checks: list[str] = []
        if cash_conserved:
            checks.append("sum_cash_deltas_zero")
        if item_conserved:
            checks.append("sum_item_deltas_zero")
        if payment_rule_ok:
            checks.append("payment_rule_satisfied")
        if reserve_ok:
            checks.append("reserve_price_respected")
        if balances_ok:
            checks.append("balances_non_negative_verified")
        if winner_count_ok:
            checks.append("at_most_one_winner_per_lot")
        if all_outcomes_present:
            checks.append("every_intent_has_outcome")

        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=(
                cash_conserved
                and item_conserved
                and payment_rule_ok
                and reserve_ok
                and balances_ok
                and winner_count_ok
                and all_outcomes_present
            ),
            summary={
                "auction_id": auction_id,
                "direction": direction,
                "payment_rule": payment_rule,
                "reserve_price": reserve_price,
                "lots_cleared": sum(1 for s in lot_summaries.values() if s["cleared"]),
                "total_lots": len(lot_summaries),
                "sum_cash_deltas": sum_cash_deltas,
                "sum_item_deltas": sum_item_deltas,
                "lots": lot_summaries,
            },
            checks=tuple(checks),
        )

        return ResolutionPlan(
            outcomes=outcomes,
            mutations=tuple(mutations),
            postings=tuple(postings),
            events=(),
            facts=tuple(facts),
            certificate=cert,
        )
