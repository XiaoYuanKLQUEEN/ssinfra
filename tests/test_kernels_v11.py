"""Focused unit tests for SocietyIR v1.1 Institutional Kernels (K9, K10, K11) & Dynamic Graph Engine.

Covers:
- K9 (`std.auction.sealed_bid@1`): forward first-price, Vickrey second-price,
  single-bidder policies, reverse procurement, reserve rejection, insufficient-funds
  & multi-item overspending prevention, tie-break determinism, permutation invariance,
  exact zero-sum integer conservation.
- K10 (`std.protocol.bargain@1`): Ultimatum accept/reject, multi-round Rubinstein
  alternating offers + deadline expiration + outside options, e-commerce escrow ->
  confirm / dispute -> arbitrate refund/release/split, unauthorized actor rejection,
  turn enforcement, version monotonicity, and double-settlement prevention.
- K11 (`std.network.rewire@1`) + `graph_delta.py` (`FrozenGraphView`, `GraphOverlay`):
  concurrent 50-agent race for 1 degree slot on target node, undirected symmetry,
  self-loop & duplicate rejection, atomic swap rollback on failure, homophily
  `REWIRE_REQUEST`, immutable CSR base preservation, COW clone isolation, and
  canonical snapshot/digest determinism.
"""

from __future__ import annotations

import random
import pytest

from societyir.experiment.graphs import generate_multiplex_layer
from societyir.experiment.random_streams import AddressedRNG
from societyir.kernels.network_rewire import NetworkRewireKernel
from societyir.kernels.protocol import (
    FrozenView,
    ResolutionKernel,
    ResourceEnvelope,
    apply_plan_to_view,
)
from societyir.kernels.protocol_fsm import ProtocolFSMKernel
from societyir.kernels.sealed_bid import SealedBidAuctionKernel
from societyir.schema.types import Intent, StalenessClass
from societyir.semantics.graph_delta import (
    EdgeOp,
    FrozenGraphView,
    GraphDelta,
    GraphOverlay,
    MutableGraphOverlay,
)


def _mk_intent(
    intent_id: str,
    agent_id: str,
    intent_type: str,
    payload: dict,
    *,
    tick: int = 0,
    phase: int = 2,
    microstep: int = 0,
    seq: int = 0,
) -> Intent:
    return Intent(
        intent_id=intent_id,
        agent_id=agent_id,
        intent_type=intent_type,
        payload=payload,
        logical_time=(tick, phase, microstep),
        logical_seq=seq,
    )


def _net_deltas_by_asset(plan) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for entry in plan.postings:
        assert sum(leg.delta for leg in entry.legs) == 0
        bucket = out.setdefault(entry.asset, {})
        for leg in entry.legs:
            bucket[leg.account] = bucket.get(leg.account, 0) + leg.delta
    return out


# ===========================================================================
# K9: SealedBidAuctionKernel (`std.auction.sealed_bid@1`)
# ===========================================================================


class TestK9SealedBidAuction:
    def test_protocol_and_properties(self) -> None:
        k9 = SealedBidAuctionKernel()
        assert isinstance(k9, ResolutionKernel)
        props = k9.properties()
        assert props.kernel_id == "std.auction.sealed_bid@1"
        assert props.staleness_class == StalenessClass.STRICT_LOGICAL_BATCH
        assert props.permutation_invariant is True
        assert props.deterministic is True

    def test_forward_first_price_with_item_transfer(self) -> None:
        k9 = SealedBidAuctionKernel()
        rng = AddressedRNG(42)
        view = FrozenView(
            tick=1,
            ledger_balances={
                "alice": {"cash": 500},
                "bob": {"cash": 500},
                "carol": {"cash": 500},
                "@seller": {"cash": 0, "art_nft": 1},
            },
        )
        intents = (
            _mk_intent("i1", "alice", "BID", {"bid": 120}, tick=1),
            _mk_intent("i2", "bob", "BID", {"bid": 180}, tick=1),
            _mk_intent("i3", "carol", "BID", {"bid": 150}, tick=1),
        )
        plan = k9.resolve(
            view,
            intents,
            ResourceEnvelope(),
            {
                "auction_id": "art_1",
                "direction": "forward",
                "payment_rule": "first_price",
                "reserve_price": 100,
                "seller_account": "@seller",
                "cash_asset": "cash",
                "item_asset": "art_nft",
                "enforce_balances": True,
            },
            rng,
        )
        assert plan.certificate.valid is True
        assert "sum_cash_deltas_zero" in plan.certificate.checks
        assert "sum_item_deltas_zero" in plan.certificate.checks
        assert "payment_rule_satisfied" in plan.certificate.checks

        by_agent = {o.agent_id: o for o in plan.outcomes}
        assert by_agent["bob"].status == "WON"
        assert by_agent["bob"].details["clearing_price"] == 180
        assert by_agent["alice"].status == "LOST"
        assert by_agent["carol"].status == "LOST"

        deltas = _net_deltas_by_asset(plan)
        assert deltas["cash"] == {"bob": -180, "@seller": 180}
        assert deltas["art_nft"] == {"@seller": -1, "bob": 1}

        assert len(plan.facts) == 1
        assert plan.facts[0].schema == "auction.sealed_bid.cleared"
        assert plan.facts[0].payload["winner"] == "bob"
        assert plan.facts[0].payload["clearing_price"] == 180

    def test_vickrey_second_price_and_single_bidder_policies(self) -> None:
        k9 = SealedBidAuctionKernel()
        rng = AddressedRNG(7)
        view = FrozenView(
            tick=2,
            ledger_balances={
                "alice": {"cash": 1000},
                "bob": {"cash": 1000},
                "carol": {"cash": 1000},
            },
        )
        # 2+ eligible bids: p = max(r, b_(2))
        intents = (
            _mk_intent("i1", "alice", "BID", {"bid": 300}, tick=2),
            _mk_intent("i2", "bob", "BID", {"bid": 210}, tick=2),
            _mk_intent("i3", "carol", "BID", {"bid": 90}, tick=2),  # below reserve 100
        )
        plan = k9.resolve(
            view,
            intents,
            ResourceEnvelope(),
            {
                "auction_id": "vickrey_1",
                "direction": "forward",
                "payment_rule": "second_price",
                "reserve_price": 100,
                "seller_account": "@seller",
            },
            rng,
        )
        assert plan.certificate.valid is True
        by_agent = {o.agent_id: o for o in plan.outcomes}
        assert by_agent["alice"].status == "WON"
        assert by_agent["alice"].details["clearing_price"] == 210
        assert by_agent["bob"].status == "LOST"
        assert by_agent["carol"].status == "REJECTED_RESERVE"
        assert _net_deltas_by_asset(plan)["cash"] == {"alice": -210, "@seller": 210}

        # Single eligible bidder (other bidder rejected by reserve):
        # policy="reserve" -> pays reserve_price (150)
        intents_single = (
            _mk_intent("s1", "alice", "BID", {"bid": 300}, tick=2),
            _mk_intent("s2", "carol", "BID", {"bid": 120}, tick=2),
        )
        plan_res = k9.resolve(
            view,
            intents_single,
            ResourceEnvelope(),
            {
                "auction_id": "vickrey_single",
                "direction": "forward",
                "payment_rule": "second_price",
                "reserve_price": 150,
                "single_bidder_policy": "reserve",
            },
            rng,
        )
        assert plan_res.certificate.valid is True
        by_a = {o.agent_id: o for o in plan_res.outcomes}
        assert by_a["alice"].status == "WON"
        assert by_a["alice"].details["clearing_price"] == 150
        assert by_a["carol"].status == "REJECTED_RESERVE"

        # policy="bid" -> pays own bid (300)
        plan_bid = k9.resolve(
            view,
            (_mk_intent("s1", "alice", "BID", {"bid": 300}, tick=2),),
            ResourceEnvelope(),
            {
                "auction_id": "vickrey_single",
                "direction": "forward",
                "payment_rule": "second_price",
                "reserve_price": 150,
                "single_bidder_policy": "bid",
            },
            rng,
        )
        assert plan_bid.certificate.valid is True
        assert plan_bid.outcomes[0].details["clearing_price"] == 300

    def test_reverse_procurement_first_and_second_price(self) -> None:
        k9 = SealedBidAuctionKernel()
        rng = AddressedRNG(11)
        view = FrozenView(
            tick=3,
            ledger_balances={
                "@gov": {"cash": 1000},
                "vendor_a": {"cash": 0, "widget": 5},
                "vendor_b": {"cash": 0, "widget": 5},
                "vendor_c": {"cash": 0, "widget": 5},
            },
        )
        intents = (
            _mk_intent("v1", "vendor_a", "ASK", {"ask": 420}, tick=3),
            _mk_intent("v2", "vendor_b", "ASK", {"ask": 350}, tick=3),
            _mk_intent("v3", "vendor_c", "ASK", {"ask": 600}, tick=3),  # above reserve cap 500
        )
        plan = k9.resolve(
            view,
            intents,
            ResourceEnvelope(),
            {
                "auction_id": "gov_proc_1",
                "direction": "reverse",
                "payment_rule": "second_price",
                "reserve_price": 500,
                "buyer_account": "@gov",
                "item_asset": "widget",
                "item_qty": 2,
                "enforce_balances": True,
            },
            rng,
        )
        assert plan.certificate.valid is True
        by_agent = {o.agent_id: o for o in plan.outcomes}
        assert by_agent["vendor_b"].status == "WON"
        assert by_agent["vendor_b"].details["clearing_price"] == 420  # min(500, 420)
        assert by_agent["vendor_a"].status == "LOST"
        assert by_agent["vendor_c"].status == "REJECTED_RESERVE"

        deltas = _net_deltas_by_asset(plan)
        assert deltas["cash"] == {"@gov": -420, "vendor_b": 420}
        assert deltas["widget"] == {"vendor_b": -2, "@gov": 2}

    def test_insufficient_funds_and_multi_item_overspend_prevention(self) -> None:
        k9 = SealedBidAuctionKernel()
        rng = AddressedRNG(99)
        view = FrozenView(
            tick=4,
            ledger_balances={
                "alice": {"cash": 100},
                "bob": {"cash": 50},
            },
        )
        # Alice has cash=100, bids 80 on lot_A and 80 on lot_B. Bob bids 60 on lot_A (insufficient funds).
        intents = (
            _mk_intent("b1", "alice", "BID", {"lot_id": "lot_A", "bid": 80}, tick=4),
            _mk_intent("b2", "alice", "BID", {"lot_id": "lot_B", "bid": 80}, tick=4),
            _mk_intent("b3", "bob", "BID", {"lot_id": "lot_A", "bid": 60}, tick=4),
            _mk_intent("b4", "bob", "BID", {"lot_id": "lot_B", "bid": 40}, tick=4),
        )
        plan = k9.resolve(
            view,
            intents,
            ResourceEnvelope(),
            {
                "auction_id": "multi_1",
                "direction": "forward",
                "payment_rule": "first_price",
                "reserve_price": 10,
                "enforce_balances": True,
            },
            rng,
        )
        assert plan.certificate.valid is True
        by_id = {o.intent_id: o for o in plan.outcomes}
        # On lot_A: bob's 60 > 50 -> REJECTED_FUNDS; alice wins for 80 (cash left: 20).
        assert by_id["b3"].status == "REJECTED_FUNDS"
        assert by_id["b1"].status == "WON"
        # On lot_B: alice only has 20 left, so her 80 bid -> REJECTED_FUNDS; bob wins for 40!
        assert by_id["b2"].status == "REJECTED_FUNDS"
        assert by_id["b4"].status == "WON"

        next_view = apply_plan_to_view(view, plan)
        assert next_view.balance_of("alice", "cash") == 20
        assert next_view.balance_of("bob", "cash") == 10
        assert next_view.balance_of("@seller", "cash") == 120
        # Exact total cash conservation: 100 + 50 + 0 == 20 + 10 + 120 == 150.
        assert (
            next_view.balance_of("alice", "cash")
            + next_view.balance_of("bob", "cash")
            + next_view.balance_of("@seller", "cash")
            == 150
        )

    def test_tie_break_determinism_and_permutation_invariance(self) -> None:
        k9 = SealedBidAuctionKernel()
        view = FrozenView(
            tick=5,
            ledger_balances={f"a{i}": {"cash": 500} for i in range(6)},
        )
        base_intents = [
            _mk_intent(f"i{i}", f"a{i}", "BID", {"bid": 200}, tick=5)
            for i in range(6)
        ]
        params = {
            "auction_id": "tie_auc",
            "direction": "forward",
            "payment_rule": "second_price",
            "reserve_price": 50,
            "tie_break": "addressed_rng",
        }
        ref_plan = k9.resolve(view, tuple(base_intents), ResourceEnvelope(), params, AddressedRNG(1234))
        assert ref_plan.certificate.valid is True
        winners_ref = [o.agent_id for o in ref_plan.outcomes if o.status == "WON"]
        assert len(winners_ref) == 1

        # Verify 10 random permutations produce bit-identical outcomes, postings, and facts!
        py_rng = random.Random(2026)
        for _ in range(10):
            perm = list(base_intents)
            py_rng.shuffle(perm)
            p = k9.resolve(view, tuple(perm), ResourceEnvelope(), params, AddressedRNG(1234))
            assert p.outcomes == ref_plan.outcomes
            assert p.postings == ref_plan.postings
            assert p.facts == ref_plan.facts
            assert p.certificate == ref_plan.certificate

        # Canonical agent_id tie-break picks "a0" deterministically.
        params_canon = dict(params, tie_break="agent_id")
        p_canon = k9.resolve(view, tuple(reversed(base_intents)), ResourceEnvelope(), params_canon, AddressedRNG(1234))
        winners_canon = [o.agent_id for o in p_canon.outcomes if o.status == "WON"]
        assert winners_canon == ["a0"]

        # Reject float bid cleanly.
        bad_intent = (_mk_intent("bad", "a0", "BID", {"bid": 199.5}, tick=5),)
        p_bad = k9.resolve(view, bad_intent, ResourceEnvelope(), params, AddressedRNG(1234))
        assert p_bad.outcomes[0].status == "REJECTED"
        assert p_bad.outcomes[0].details["reason"] == "invalid_bid_amount"

    def test_upfront_commit_budget_and_empty_auction(self) -> None:
        k9 = SealedBidAuctionKernel()
        view = FrozenView(tick=6, ledger_balances={"alice": {"cash": 100}, "bob": {"cash": 200}})
        # Even though alice loses lot_A to bob, upfront_commit reserves her 80 on lot_A
        # so her second bid of 80 on lot_B is REJECTED_FUNDS (160 > 100).
        intents = (
            _mk_intent("u1", "alice", "BID", {"lot_id": "lot_A", "bid": 80}, tick=6),
            _mk_intent("u2", "bob", "BID", {"lot_id": "lot_A", "bid": 120}, tick=6),
            _mk_intent("u3", "alice", "BID", {"lot_id": "lot_B", "bid": 80}, tick=6),
        )
        plan = k9.resolve(
            view,
            intents,
            ResourceEnvelope(),
            {
                "auction_id": "upfront_auc",
                "direction": "forward",
                "payment_rule": "first_price",
                "reserve_price": 10,
                "budget_reservation": "upfront_commit",
            },
            AddressedRNG(12),
        )
        assert plan.certificate.valid is True
        by_id = {o.intent_id: o for o in plan.outcomes}
        assert by_id["u2"].status == "WON"
        assert by_id["u1"].status == "LOST"
        assert by_id["u3"].status == "REJECTED_FUNDS"

        # Empty auction emits valid cleared=False fact and 0 postings.
        p_empty = k9.resolve(view, (), ResourceEnvelope(), {"auction_id": "empty"}, AddressedRNG(12))
        assert p_empty.certificate.valid is True
        assert p_empty.postings == ()
        assert p_empty.facts[0].payload["cleared"] is False


# ===========================================================================
# K10: ProtocolFSMKernel (`std.protocol.bargain@1`)
# ===========================================================================


class TestK10ProtocolFSM:
    def test_protocol_and_properties(self) -> None:
        k10 = ProtocolFSMKernel()
        assert isinstance(k10, ResolutionKernel)
        props = k10.properties()
        assert props.kernel_id == "std.protocol.bargain@1"
        assert props.staleness_class == StalenessClass.EXPLICIT_ORDER
        assert props.permutation_invariant is False
        assert props.deterministic is True

    def test_ultimatum_accept_and_reject(self) -> None:
        k10 = ProtocolFSMKernel()
        rng = AddressedRNG(1)
        params = {
            "institution_id": "ult_lab",
            "protocol_mode": "ultimatum",
            "pot_account": "@pot",
        }
        v0 = FrozenView(
            tick=0,
            ledger_balances={"@pot": {"cash": 200}, "p1": {"cash": 0}, "r1": {"cash": 0}, "p2": {"cash": 0}, "r2": {"cash": 0}},
        )
        # Tick 0: two ultimatum games opened via OFFER.
        p0 = k10.resolve(
            v0,
            (
                _mk_intent("u1", "p1", "OFFER", {"negotiation_id": "g1", "responder": "r1", "pot_size": 100, "responder_share": 40}, tick=0, seq=1),
                _mk_intent("u2", "p2", "OFFER", {"negotiation_id": "g2", "responder": "r2", "pot_size": 100, "responder_share": 10}, tick=0, seq=2),
            ),
            ResourceEnvelope(),
            params,
            rng,
        )
        assert p0.certificate.valid is True
        v1 = apply_plan_to_view(v0, p0).with_updates(tick=1)

        # Tick 1: r1 accepts 40/60; r2 rejects 10/90 -> exact 0 payout!
        p1 = k10.resolve(
            v1,
            (
                _mk_intent("u3", "r1", "ACCEPT", {"negotiation_id": "g1"}, tick=1, seq=1),
                _mk_intent("u4", "r2", "REJECT", {"negotiation_id": "g2"}, tick=1, seq=2),
            ),
            ResourceEnvelope(),
            params,
            rng,
        )
        assert p1.certificate.valid is True
        v2 = apply_plan_to_view(v1, p1).with_updates(tick=2)
        assert v2.balance_of("p1", "cash") == 60
        assert v2.balance_of("r1", "cash") == 40
        assert v2.balance_of("p2", "cash") == 0
        assert v2.balance_of("r2", "cash") == 0
        assert v2.balance_of("@pot", "cash") == 100  # 200 - 100 = 100 conserved!
        assert v2.public_state["protocol_states:ult_lab"]["g1"]["status"] == "SETTLED"
        assert v2.public_state["protocol_states:ult_lab"]["g2"]["status"] == "REJECTED"

    def test_rubinstein_alternating_offers_and_deadline_expiration(self) -> None:
        k10 = ProtocolFSMKernel()
        rng = AddressedRNG(2)
        params = {
            "institution_id": "wage_bargain",
            "protocol_mode": "bilateral_bargain",
            "pot_account": "@pot",
            "max_rounds": 4,
            "allow_payload_outside_options": True,
        }
        v0 = FrozenView(
            tick=0,
            ledger_balances={"@pot": {"cash": 1000}, "firm": {"cash": 0}, "worker": {"cash": 0}},
        )
        # Negotiation A: multi-round alternating offers ending in ACCEPT at tick 2.
        # Negotiation B: expires at deadline_tick=2 with outside options {firm: 20, worker: 30}.
        p0 = k10.resolve(
            v0,
            (
                _mk_intent("m1", "firm", "OPEN", {"negotiation_id": "neg_A", "responder": "worker", "pot_size": 100, "deadline_tick": 5}, tick=0, seq=1),
                _mk_intent("m2", "firm", "OFFER", {"negotiation_id": "neg_A", "proposer_share": 80, "responder_share": 20}, tick=0, seq=2),
                _mk_intent("m3", "firm", "OFFER", {"negotiation_id": "neg_B", "responder": "worker", "pot_size": 100, "proposer_share": 90, "responder_share": 10, "deadline_tick": 2, "outside_options": {"firm": 20, "worker": 30}}, tick=0, seq=3),
            ),
            ResourceEnvelope(),
            params,
            rng,
        )
        assert p0.certificate.valid is True
        assert len(p0.events) == 2  # Scheduled deadline checks
        v1 = apply_plan_to_view(v0, p0).with_updates(tick=1)

        # Tick 1: firm tries to counteroffer out of turn (rejected!); worker sends valid COUNTEROFFER 55/45.
        p1 = k10.resolve(
            v1,
            (
                _mk_intent("m4", "firm", "COUNTEROFFER", {"negotiation_id": "neg_A", "proposer_share": 75, "responder_share": 25}, tick=1, seq=1),
                _mk_intent("m5", "worker", "COUNTEROFFER", {"negotiation_id": "neg_A", "proposer_share": 55, "responder_share": 45}, tick=1, seq=2),
            ),
            ResourceEnvelope(),
            params,
            rng,
        )
        assert p1.certificate.valid is True
        by_id1 = {o.intent_id: o for o in p1.outcomes}
        assert by_id1["m4"].status == "REJECTED"
        assert by_id1["m4"].details["reason"] == "not_your_turn"
        assert by_id1["m5"].status == "COUNTEROFFER_PENDING"
        v2 = apply_plan_to_view(v1, p1).with_updates(tick=2)

        # Tick 2: neg_B hits deadline_tick=2 and expires automatically with outside options (20, 30);
        # firm accepts neg_A (55, 45); late worker accept on expired neg_B is rejected!
        p2 = k10.resolve(
            v2,
            (
                _mk_intent("m6", "firm", "ACCEPT", {"negotiation_id": "neg_A"}, tick=2, seq=1),
                _mk_intent("m7", "worker", "ACCEPT", {"negotiation_id": "neg_B"}, tick=2, seq=2),
            ),
            ResourceEnvelope(),
            params,
            rng,
        )
        assert p2.certificate.valid is True
        by_id2 = {o.intent_id: o for o in p2.outcomes}
        assert by_id2["m6"].status == "SETTLED"
        assert by_id2["m7"].status == "REJECTED"

        v3 = apply_plan_to_view(v2, p2).with_updates(tick=3)
        assert v3.public_state["protocol_states:wage_bargain"]["neg_A"]["status"] == "SETTLED"
        assert v3.public_state["protocol_states:wage_bargain"]["neg_B"]["status"] == "EXPIRED"
        # Firm received 55 (neg_A) + 20 (neg_B outside) = 75; worker received 45 + 30 = 75; pot: 1000 - 150 = 850.
        assert v3.balance_of("firm", "cash") == 75
        assert v3.balance_of("worker", "cash") == 75
        assert v3.balance_of("@pot", "cash") == 850

    def test_escrow_confirm_dispute_refund_auth_and_no_double_settlement(self) -> None:
        k10 = ProtocolFSMKernel()
        rng = AddressedRNG(3)
        params = {
            "institution_id": "shop_escrow",
            "protocol_mode": "escrow_contract",
            "escrow_account": "@escrow",
            "default_arbitrator": "@judge",
        }
        v0 = FrozenView(
            tick=0,
            ledger_balances={
                "buyer": {"cash": 1000},
                "seller": {"cash": 0},
                "@escrow": {"cash": 0},
                "intruder": {"cash": 100},
                "@judge": {"cash": 0},
            },
        )
        # Tick 0: create two escrow contracts: ord_1 (300) and ord_2 (400).
        p0 = k10.resolve(
            v0,
            (
                _mk_intent("e1", "buyer", "CREATE_ESCROW", {"contract_id": "ord_1", "seller": "seller", "amount": 300}, tick=0, seq=1),
                _mk_intent("e2", "buyer", "CREATE_ESCROW", {"contract_id": "ord_2", "seller": "seller", "amount": 400}, tick=0, seq=2),
                # Exceeds remaining 300 buyer balance -> rejected!
                _mk_intent("e3", "buyer", "CREATE_ESCROW", {"contract_id": "ord_3", "seller": "seller", "amount": 350}, tick=0, seq=3),
            ),
            ResourceEnvelope(),
            params,
            rng,
        )
        assert p0.certificate.valid is True
        by_id0 = {o.intent_id: o for o in p0.outcomes}
        assert by_id0["e1"].status == "ESCROWED"
        assert by_id0["e2"].status == "ESCROWED"
        assert by_id0["e3"].status == "REJECTED"
        assert by_id0["e3"].details["reason"] == "insufficient_funds"

        v1 = apply_plan_to_view(v0, p0).with_updates(tick=1)
        assert v1.balance_of("buyer", "cash") == 300
        assert v1.balance_of("@escrow", "cash") == 700

        # Tick 1:
        # - intruder tries to CONFIRM ord_1 -> rejected (unauthorized_actor)
        # - seller tries to CONFIRM ord_1 -> rejected (only_buyer_may_confirm)
        # - buyer CONFIRMs ord_1 -> releases 300 to seller
        # - buyer tries to CONFIRM ord_1 a SECOND time -> rejected (already_settled) — NO DOUBLE SETTLEMENT!
        # - buyer DISPUTEs ord_2 -> transitions to DISPUTED
        # - seller tries to ARBITRATE_RELEASE ord_2 -> rejected (unauthorized_arbitrator)
        p1 = k10.resolve(
            v1,
            (
                _mk_intent("e4", "intruder", "CONFIRM", {"contract_id": "ord_1"}, tick=1, seq=1),
                _mk_intent("e5", "seller", "CONFIRM", {"contract_id": "ord_1"}, tick=1, seq=2),
                _mk_intent("e6", "buyer", "CONFIRM", {"contract_id": "ord_1"}, tick=1, seq=3),
                _mk_intent("e7", "buyer", "CONFIRM", {"contract_id": "ord_1"}, tick=1, seq=4),
                _mk_intent("e8", "buyer", "DISPUTE", {"contract_id": "ord_2"}, tick=1, seq=5),
                _mk_intent("e9", "seller", "ARBITRATE_RELEASE", {"contract_id": "ord_2"}, tick=1, seq=6),
            ),
            ResourceEnvelope(),
            params,
            rng,
        )
        assert p1.certificate.valid is True
        by_id1 = {o.intent_id: o for o in p1.outcomes}
        assert by_id1["e4"].status == "REJECTED" and by_id1["e4"].details["reason"] == "unauthorized_actor"
        assert by_id1["e5"].status == "REJECTED" and by_id1["e5"].details["reason"] == "only_buyer_may_confirm"
        assert by_id1["e6"].status == "SETTLED"
        assert by_id1["e7"].status == "REJECTED" and by_id1["e7"].details["reason"] == "already_settled"
        assert by_id1["e8"].status == "DISPUTED"
        assert by_id1["e9"].status == "REJECTED" and by_id1["e9"].details["reason"] == "unauthorized_arbitrator"

        v2 = apply_plan_to_view(v1, p1).with_updates(tick=2)
        assert v2.balance_of("seller", "cash") == 300
        assert v2.balance_of("@escrow", "cash") == 400

        # Tick 2: @judge rules ARBITRATE_REFUND on ord_2 -> 400 returned to buyer;
        # second arbitration attempt is rejected (already_settled)!
        p2 = k10.resolve(
            v2,
            (
                _mk_intent("e10", "@judge", "ARBITRATE_REFUND", {"contract_id": "ord_2"}, tick=2, seq=1),
                _mk_intent("e11", "@judge", "ARBITRATE_RELEASE", {"contract_id": "ord_2"}, tick=2, seq=2),
            ),
            ResourceEnvelope(),
            params,
            rng,
        )
        assert p2.certificate.valid is True
        by_id2 = {o.intent_id: o for o in p2.outcomes}
        assert by_id2["e10"].status == "REFUNDED"
        assert by_id2["e11"].status == "REJECTED" and by_id2["e11"].details["reason"] == "already_settled"

        v3 = apply_plan_to_view(v2, p2).with_updates(tick=3)
        assert v3.balance_of("@escrow", "cash") == 0
        assert v3.balance_of("buyer", "cash") == 700
        assert v3.balance_of("seller", "cash") == 300
        # Exact conservation across entire lifecycle: 700 + 300 + 0 == 1000!
        assert (
            v3.balance_of("buyer", "cash")
            + v3.balance_of("seller", "cash")
            + v3.balance_of("@escrow", "cash")
            == 1000
        )

    def test_two_step_settle_version_guard_and_arbitrate_split(self) -> None:
        k10 = ProtocolFSMKernel()
        rng = AddressedRNG(9)
        params = {
            "institution_id": "two_step",
            "protocol_mode": "bilateral_bargain",
            "auto_settle": False,
        }
        v0 = FrozenView(tick=0, ledger_balances={"@pot": {"cash": 500}, "a": {"cash": 0}, "b": {"cash": 0}})
        p0 = k10.resolve(
            v0,
            (
                _mk_intent("t1", "a", "OFFER", {"negotiation_id": "n1", "responder": "b", "pot_size": 100, "responder_share": 50}, tick=0, seq=1),
                # Stale expected_version=99 must be rejected!
                _mk_intent("t2", "b", "ACCEPT", {"negotiation_id": "n1", "expected_version": 99}, tick=0, seq=2),
                # Correct expected_version=1 transitions to ACCEPTED (not yet settled)
                _mk_intent("t3", "b", "ACCEPT", {"negotiation_id": "n1", "expected_version": 1}, tick=0, seq=3),
                # Explicit SETTLE settles once; second SETTLE is rejected!
                _mk_intent("t4", "a", "SETTLE", {"negotiation_id": "n1"}, tick=0, seq=4),
                _mk_intent("t5", "b", "SETTLE", {"negotiation_id": "n1"}, tick=0, seq=5),
            ),
            ResourceEnvelope(),
            params,
            rng,
        )
        assert p0.certificate.valid is True
        by_id = {o.intent_id: o for o in p0.outcomes}
        assert by_id["t2"].status == "REJECTED" and by_id["t2"].details["reason"] == "version_mismatch"
        assert by_id["t3"].status == "ACCEPTED"
        assert by_id["t4"].status == "SETTLED"
        assert by_id["t5"].status == "REJECTED" and by_id["t5"].details["reason"] == "already_settled"
        v1 = apply_plan_to_view(v0, p0)
        assert v1.balance_of("a", "cash") == 50
        assert v1.balance_of("b", "cash") == 50
        assert v1.public_state["protocol_states:two_step"]["n1"]["version"] == 3

        # ARBITRATE_SPLIT on escrow_contract
        params_esc = {"institution_id": "split_esc", "protocol_mode": "escrow_contract", "default_arbitrator": "@arb"}
        ve0 = FrozenView(tick=0, ledger_balances={"buyer": {"cash": 200}, "seller": {"cash": 0}, "@escrow": {"cash": 0}})
        pe = k10.resolve(
            ve0,
            (
                _mk_intent("s1", "buyer", "CREATE_ESCROW", {"contract_id": "c1", "seller": "seller", "amount": 200}, tick=0, seq=1),
                _mk_intent("s2", "seller", "DISPUTE", {"contract_id": "c1"}, tick=0, seq=2),
                _mk_intent("s3", "@arb", "ARBITRATE_SPLIT", {"contract_id": "c1", "buyer_refund": 75, "seller_release": 125}, tick=0, seq=3),
            ),
            ResourceEnvelope(),
            params_esc,
            rng,
        )
        assert pe.certificate.valid is True
        ve1 = apply_plan_to_view(ve0, pe)
        assert ve1.balance_of("buyer", "cash") == 75
        assert ve1.balance_of("seller", "cash") == 125
        assert ve1.balance_of("@escrow", "cash") == 0


# ===========================================================================
# K11 (`std.network.rewire@1`) & Dynamic Graph Engine (`graph_delta.py`)
# ===========================================================================


class TestK11AndGraphDelta:
    def test_protocol_and_properties(self) -> None:
        k11 = NetworkRewireKernel()
        assert isinstance(k11, ResolutionKernel)
        props = k11.properties()
        assert props.kernel_id == "std.network.rewire@1"
        assert props.staleness_class == StalenessClass.STRICT_LOGICAL_BATCH
        assert props.permutation_invariant is True
        assert props.deterministic is True
        assert MutableGraphOverlay is GraphOverlay

    def test_concurrent_50_agent_race_for_single_degree_slot(self) -> None:
        """Audit §11.3: 50 agents concurrently attempt to connect to target with 1 free slot."""
        k11 = NetworkRewireKernel()
        nodes = ["hub", "init_nbr_0", "init_nbr_1"] + [f"racer_{i:02d}" for i in range(50)]
        overlay = GraphOverlay(
            layer_id="social",
            node_ids=nodes,
            directed=False,
            initial_edges=[("hub", "init_nbr_0"), ("hub", "init_nbr_1")],
        )
        # hub currently has degree 2, max_degree = 3 -> EXACTLY 1 remaining slot!
        assert overlay.degree("hub") == 2
        gview = overlay.frozen_view()
        view = FrozenView(tick=10, extra={"graph_views": {"social": gview}})

        intents = [
            _mk_intent(f"race_{i:02d}", f"racer_{i:02d}", "ADD_EDGE", {"v": "hub"}, tick=10)
            for i in range(50)
        ]
        params = {"layer_id": "social", "max_degree": 3, "allow_self_loops": False}
        plan = k11.resolve(view, tuple(intents), ResourceEnvelope(), params, AddressedRNG(2026))

        assert plan.certificate.valid is True
        assert "post_commit_degree_bounds_verified" in plan.certificate.checks
        assert "undirected_symmetry_verified" in plan.certificate.checks

        applied = [o for o in plan.outcomes if o.status == "APPLIED"]
        rejected = [o for o in plan.outcomes if o.status == "REJECTED"]
        assert len(applied) == 1
        assert len(rejected) == 49
        assert all(o.details["reason"] == "max_degree_exceeded" for o in rejected)

        # Verify graph_edge Insert mutation emitted for exact winner.
        edge_muts = [m for m in plan.mutations if m.target_kind == "graph_edge"]
        assert len(edge_muts) == 1
        assert edge_muts[0].op == "Insert"
        winner_agent = applied[0].agent_id
        assert edge_muts[0].value["u"] == winner_agent
        assert edge_muts[0].value["v"] == "hub"

        # Apply the committed mutation to overlay and confirm degree(hub) == 3 strictly.
        res = overlay.apply_delta(
            GraphDelta(layer_id="social", ops=(EdgeOp(op="ADD", u=winner_agent, v="hub"),)),
            directed=False,
            allow_self_loops=False,
            max_degree=3,
        )
        assert res.applied is True
        assert overlay.degree("hub") == 3
        assert overlay.has_edge("hub", winner_agent) is True
        assert overlay.has_edge(winner_agent, "hub") is True
        # Original FrozenGraphView issued before commit remains unchanged!
        assert gview.degree("hub") == 2
        assert gview.has_edge("hub", winner_agent) is False

        # Permutation invariance: shuffling all 50 intents yields the EXACT same winner & plan!
        py_rng = random.Random(77)
        for _ in range(5):
            shuffled = list(intents)
            py_rng.shuffle(shuffled)
            p_shuf = k11.resolve(view, tuple(shuffled), ResourceEnvelope(), params, AddressedRNG(2026))
            assert p_shuf.outcomes == plan.outcomes
            assert p_shuf.mutations == plan.mutations
            assert p_shuf.facts == plan.facts

    def test_undirected_symmetry_self_loop_and_atomic_swap_rollback(self) -> None:
        overlay = GraphOverlay(
            layer_id="friends",
            node_ids=["a", "b", "c", "d"],
            directed=False,
            initial_edges=[("a", "b"), ("c", "d")],
        )
        # Verify undirected symmetry on initial edges.
        assert overlay.has_edge("a", "b") and overlay.has_edge("b", "a")
        assert overlay.neighbors("a") == ("b",)
        assert overlay.neighbors("b") == ("a",)

        # Self-loop must be rejected.
        res_self = overlay.apply_delta(
            GraphDelta(layer_id="friends", ops=(EdgeOp(op="ADD", u="a", v="a"),)),
            allow_self_loops=False,
            max_degree=2,
        )
        assert res_self.applied is False
        assert res_self.rejected_ops[0][1] == "self_loop_forbidden"
        assert not overlay.has_edge("a", "a")

        # Duplicate edge must be rejected.
        res_dup = overlay.apply_delta(
            GraphDelta(layer_id="friends", ops=(EdgeOp(op="ADD", u="b", v="a"),)),
            allow_self_loops=False,
            max_degree=2,
        )
        assert res_dup.applied is False
        assert res_dup.rejected_ops[0][1] == "duplicate_edge"

        # Atomic swap failure rollback: node "c" has degree 1, cap max_degree=1.
        # "a" tries SWAP(old_v="b", new_v="c") -> "c" would reach degree 2 -> MUST rollback so ("a","b") stays!
        res_swap_fail = overlay.apply_delta(
            GraphDelta(layer_id="friends", ops=(EdgeOp(op="SWAP", u="a", old_v="b", v="c"),)),
            allow_self_loops=False,
            max_degree=1,
        )
        assert res_swap_fail.applied is False
        assert res_swap_fail.rejected_ops[0][1] == "max_degree_exceeded"
        assert overlay.has_edge("a", "b") is True
        assert overlay.has_edge("b", "a") is True
        assert overlay.has_edge("a", "c") is False
        assert overlay.degree("a") == 1
        assert overlay.degree("b") == 1
        assert overlay.degree("c") == 1

        # Also test atomic swap via K11 kernel: successful swap emits paired Retire + Insert.
        k11 = NetworkRewireKernel()
        view = FrozenView(tick=1, extra={"graph_views": {"friends": overlay.frozen_view()}})
        plan_swap_fail = k11.resolve(
            view,
            (_mk_intent("sw1", "a", "SWAP_EDGE", {"old_v": "b", "new_v": "c"}, tick=1),),
            ResourceEnvelope(),
            {"layer_id": "friends", "max_degree": 1, "allow_self_loops": False},
            AddressedRNG(5),
        )
        assert plan_swap_fail.certificate.valid is True
        assert plan_swap_fail.outcomes[0].status == "REJECTED"
        assert plan_swap_fail.outcomes[0].details["reason"] == "max_degree_exceeded"
        assert not [m for m in plan_swap_fail.mutations if m.target_kind == "graph_edge"]

        # Now allow max_degree=2 -> SWAP_EDGE succeeds atomically!
        plan_swap_ok = k11.resolve(
            view,
            (_mk_intent("sw2", "a", "SWAP_EDGE", {"old_v": "b", "new_v": "c"}, tick=1),),
            ResourceEnvelope(),
            {"layer_id": "friends", "max_degree": 2, "allow_self_loops": False},
            AddressedRNG(5),
        )
        assert plan_swap_ok.certificate.valid is True
        assert plan_swap_ok.outcomes[0].status == "APPLIED"
        edge_muts = [m for m in plan_swap_ok.mutations if m.target_kind == "graph_edge"]
        assert [(m.op, m.value["u"], m.value["v"]) for m in edge_muts] == [
            ("Retire", "a", "b"),
            ("Insert", "a", "c"),
        ]

    def test_homophily_rewire_request_and_cow_clone_csr_base_isolation(self) -> None:
        # Build real immutable CSR base layer using SocietyIR's graphs.py generator.
        agent_ids = ["a0", "a1", "a2", "a3", "a4", "a5"]
        base_layer = generate_multiplex_layer(
            {"layer_id": "peer", "generator": "watts_strogatz_small_world", "k": 2, "beta": 0.0, "directed": False},
            agent_ids=agent_ids,
            agent_roles={a: "citizen" for a in agent_ids},
            rng=AddressedRNG(42),
            tick=0,
        )
        base_digest_before = base_layer.digest()

        ov_orig = GraphOverlay(layer_id="peer", node_ids=agent_ids, base_layer=base_layer)
        ov_clone = ov_orig.clone()
        assert ov_orig.digest() == ov_clone.digest()

        # Mutate clone only; verify original and base CSR are completely isolated!
        res = ov_clone.apply_delta(
            GraphDelta(layer_id="peer", ops=(EdgeOp(op="ADD", u="a0", v="a3", weight_bp=8500),)),
            allow_self_loops=False,
            max_degree=5,
        )
        assert res.applied is True
        assert ov_clone.has_edge("a0", "a3") is True
        assert ov_orig.has_edge("a0", "a3") is False
        assert ov_orig.digest() != ov_clone.digest()
        assert base_layer.digest() == base_digest_before  # CSR base never mutated!

        # Verify FrozenGraphView strict immutability.
        fv = ov_clone.frozen_view()
        with pytest.raises(AttributeError):
            fv.version = 999  # type: ignore[misc]

        # Snapshot round-trip with immutable CSR base produces bit-exact digest!
        snap = ov_clone.to_snapshot_dict()
        restored = GraphOverlay.from_snapshot_dict(snap, base_layer=base_layer)
        assert restored.digest() == ov_clone.digest()
        assert restored.edges() == ov_clone.edges()
        assert restored.edge_weight("a0", "a3") == 8500

        # Test K11 homophily REWIRE_REQUEST: a0 (belief +9000) is connected to a1 (-9000) & a5 (-8000);
        # non-neighbor a3 has belief +8500 (high similarity) -> should swap out dissimilar neighbor for a3!
        ov_hom = GraphOverlay(
            layer_id="peer",
            node_ids=agent_ids,
            directed=False,
            initial_edges=[("a0", "a1"), ("a0", "a5")],
        )
        view = FrozenView(
            tick=2,
            agent_attrs={
                "a0": {"belief_bp": 9000},
                "a1": {"belief_bp": -9000},
                "a2": {"belief_bp": -5000},
                "a3": {"belief_bp": 8500},
                "a4": {"belief_bp": 1000},
                "a5": {"belief_bp": -8000},
            },
            extra={"graph_views": {"peer": ov_hom.frozen_view()}},
        )
        k11 = NetworkRewireKernel()
        plan = k11.resolve(
            view,
            (_mk_intent("hr1", "a0", "REWIRE_REQUEST", {}, tick=2),),
            ResourceEnvelope(),
            {
                "layer_id": "peer",
                "max_degree": 2,
                "similarity_threshold_bp": 7000,
                "allow_self_loops": False,
            },
            AddressedRNG(88),
        )
        assert plan.certificate.valid is True
        assert plan.outcomes[0].status == "APPLIED"
        assert plan.outcomes[0].details["op"] == "SWAP"
        assert plan.outcomes[0].details["old_v"] == "a1"  # lowest similarity (-9000 vs +9000)
        assert plan.outcomes[0].details["new_v"] == "a3"  # highest similarity (+8500 vs +9000)

        # Verify K11's reported digest_after matches single-batch GraphOverlay commit bit-for-bit!
        res_apply = ov_hom.apply_delta(
            GraphDelta(layer_id="peer", ops=(EdgeOp(op="SWAP", u="a0", old_v="a1", v="a3"),)),
            allow_self_loops=False,
            max_degree=2,
        )
        assert res_apply.applied is True
        assert ov_hom.digest() == plan.facts[0].payload["digest_after"]
