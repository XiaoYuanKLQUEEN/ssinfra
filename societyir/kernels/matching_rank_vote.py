"""Matching, algorithmic feed ranking, collective choice, and contagion/flow kernels (K5..K8).

- K5 `BilateralMatchingKernel` (`std.match.bilateral@1`):
    Many-to-one proposer-optimal Gale-Shapley deferred acceptance (order-independent
    unique stable matching with explicit no-blocking-pairs certificate) AND
    deterministic max-surplus greedy matching, with optional wage/rent contract
    settlement JournalEntries.
    References: Gale & Shapley (1962, *AMM*); McVitie & Wilson (1971);
                Dubins & Freedman (1981); Roth & Sotomayor (1990).

- K6 `FeedRankingExposureKernel` (`std.rank.feed_exposure@1`):
    Pure integer basis-point candidate scoring, creator diversity cap, per-user
    attention budget K_i, and deterministic viral traffic-pool tier promotion
    (`tier0 -> tier1 -> tier2 -> viral`).
    References: Bakshy, Messing & Adamic (2015, *Science*);
                Vosoughi, Roy & Aral (2018, *Science*).

- K7 `CollectiveChoiceKernel` (`std.vote.collective@1`):
    Explicit institutional voting semantics (`eligible_voters`, `abstention_mode`,
    `quorum_denominator`, `quorum_bp`, `threshold_bp`, `vote_weights`, `tie_rule`)
    with exact integer cross-multiplication and `Enact` rule-change mutation.
    References: Condorcet / Social Choice Theory; Ostrom (1990).

- K8 `ComplexContagionFlowKernel` (`std.flow.contagion@1`):
    Double-buffered synchronous Granovetter (1978) + Centola (2010/2018) complex
    contagion (fractional + absolute neighbor thresholds), Ostrom (1990) CPR
    harvest-and-sanction aggregation, and capacitated network flow aggregation.
    References: Granovetter (1978, *AJS*); Centola (2010, *Science*; 2018);
                Ostrom (1990, *Governing the Commons*).
"""

from __future__ import annotations

from collections import defaultdict, deque
import heapq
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
    StalenessClass,
)

__all__ = [
    "BilateralMatchingKernel",
    "FeedRankingExposureKernel",
    "CollectiveChoiceKernel",
    "ComplexContagionFlowKernel",
]


# ---------------------------------------------------------------------------
# K5: Bilateral Matching (`std.match.bilateral@1`)
# ---------------------------------------------------------------------------


class BilateralMatchingKernel:
    """K5: Many-to-one Deferred Acceptance & Greedy Surplus matching (`std.match.bilateral@1`)."""

    KERNEL_ID = "std.match.bilateral@1"

    def properties(self) -> KernelProperties:
        return KernelProperties(
            kernel_id=self.KERNEL_ID,
            input_semantics="multiset",
            deterministic=True,
            permutation_invariant=True,
            partitionable_by=("market_id",),
            resource_scope=("matching.contracts", "ledger.cash"),
            staleness_class=StalenessClass.STRICT_LOGICAL_BATCH,
            complexity="O(sum |L_p| log q_max + |E| log |E|)",
            tie_break="addressed_blake2b_then_agent_id",
        )

    def resolve(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        method = str(params.get("method", "deferred_acceptance")).lower()
        if method in ("deferred_acceptance", "gale_shapley", "da"):
            return self._resolve_deferred_acceptance(view, intents, resources, params, rng)
        if method in ("greedy_surplus", "greedy"):
            return self._resolve_greedy_surplus(view, intents, resources, params, rng)
        raise ValueError(
            f"Unsupported BilateralMatchingKernel method: {method!r}. "
            f"Expected 'deferred_acceptance' or 'greedy_surplus'"
        )

    def _build_strict_order(
        self,
        owner_id: str,
        payload: Mapping[str, Any],
        rng: AddressedRNG,
        tick: int,
        market_id: str,
    ) -> list[str]:
        """Convert either an explicit preferences list or integer scores dict into a strict list."""
        prefs = payload.get("preferences")
        if isinstance(prefs, Sequence) and not isinstance(prefs, (str, bytes)):
            seen: set[str] = set()
            ordered: list[str] = []
            for item in prefs:
                s = str(item)
                if s not in seen:
                    seen.add(s)
                    ordered.append(s)
            return ordered

        scores = payload.get("scores")
        if isinstance(scores, Mapping):
            clean: list[tuple[int, int, str]] = []
            for target_id, raw_score in scores.items():
                sc = assert_int(raw_score, f"scores[{owner_id}][{target_id}]")
                tid = str(target_id)
                tie = rng.u64("k5_pref", tick, market_id, owner_id, tid)
                clean.append((-sc, tie, tid))
            clean.sort()
            return [tid for _, _, tid in clean]
        return []

    def _resolve_deferred_acceptance(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        market_id = str(params.get("market_id", params.get("_group_key", "default")))
        cash_asset = str(params.get("cash_asset", "cash"))
        settle_contracts = bool(params.get("settle_contracts", False))
        payer_side = str(params.get("payer_side", "RECEIVER")).upper()
        default_contract_amount = assert_int(
            params.get("default_contract_amount", 0), "default_contract_amount"
        )

        ordered = sorted(intents, key=lambda x: x.intent_id)
        proposer_intents: dict[str, Intent] = {}
        receiver_intents: dict[str, Intent] = {}
        proposer_prefs: dict[str, list[str]] = {}
        receiver_prefs: dict[str, list[str]] = {}
        receiver_caps: dict[str, int] = {}
        contract_terms: dict[tuple[str, str], int] = {}
        rejected: dict[str, tuple[Intent, str]] = {}

        # Optional static receiver specifications in params["receivers"].
        static_receivers = params.get("receivers", {})
        if isinstance(static_receivers, Mapping):
            for hid, cfg in sorted(static_receivers.items()):
                if not isinstance(cfg, Mapping):
                    continue
                cap = assert_int(cfg.get("capacity", 1), f"receivers[{hid}].capacity")
                if cap < 0:
                    continue
                receiver_caps[str(hid)] = cap
                receiver_prefs[str(hid)] = self._build_strict_order(
                    str(hid), cfg, rng, view.tick, market_id
                )
                if "contract_amount" in cfg and type(cfg["contract_amount"]) is int:
                    for pid in receiver_prefs[str(hid)]:
                        contract_terms[(pid, str(hid))] = cfg["contract_amount"]

        for intent in ordered:
            p = intent.payload
            raw_side = str(p.get("side", "")).upper()
            if not raw_side:
                raw_side = "RECEIVER" if "capacity" in p else "PROPOSER"
            if raw_side == "PROPOSER":
                if intent.agent_id in proposer_intents:
                    rejected[intent.intent_id] = (intent, "duplicate_proposer_intent")
                    continue
                proposer_intents[intent.agent_id] = intent
                proposer_prefs[intent.agent_id] = self._build_strict_order(
                    intent.agent_id, p, rng, view.tick, market_id
                )
            elif raw_side == "RECEIVER":
                cap = p.get("capacity", 1)
                if type(cap) is not int or cap < 0:
                    rejected[intent.intent_id] = (intent, "invalid_receiver_capacity")
                    continue
                if intent.agent_id in receiver_intents:
                    rejected[intent.intent_id] = (intent, "duplicate_receiver_intent")
                    continue
                receiver_intents[intent.agent_id] = intent
                receiver_caps[intent.agent_id] = cap
                receiver_prefs[intent.agent_id] = self._build_strict_order(
                    intent.agent_id, p, rng, view.tick, market_id
                )
            else:
                rejected[intent.intent_id] = (intent, f"invalid_side:{raw_side}")

        # Precompile strict integer rank tables (0 = best).
        proposer_rank: dict[str, dict[str, int]] = {
            pid: {hid: idx for idx, hid in enumerate(plist)}
            for pid, plist in proposer_prefs.items()
        }
        receiver_rank: dict[str, dict[str, int]] = {
            hid: {pid: idx for idx, pid in enumerate(rlist)}
            for hid, rlist in receiver_prefs.items()
        }

        # Many-to-one Proposer-Optimal Deferred Acceptance (Gale & Shapley 1962).
        next_idx: dict[str, int] = {pid: 0 for pid in proposer_prefs}
        free_q: deque[str] = deque(sorted(proposer_prefs.keys()))
        held: dict[str, list[tuple[int, str]]] = {hid: [] for hid in receiver_caps}

        while free_q:
            pid = free_q.popleft()
            plist = proposer_prefs[pid]
            if next_idx[pid] >= len(plist):
                continue
            hid = plist[next_idx[pid]]
            next_idx[pid] += 1
            cap = receiver_caps.get(hid, 0)
            r_map = receiver_rank.get(hid)
            if cap <= 0 or r_map is None or pid not in r_map:
                free_q.append(pid)
                continue
            r = r_map[pid]
            heap = held[hid]
            if len(heap) < cap:
                heapq.heappush(heap, (-r, pid))
            elif r < -heap[0][0]:
                _, evicted = heapq.heapreplace(heap, (-r, pid))
                free_q.append(evicted)
            else:
                free_q.append(pid)

        matched_by_receiver: dict[str, list[str]] = {
            hid: [pid for _, pid in sorted((-nr, pid) for nr, pid in heap)]
            for hid, heap in sorted(held.items())
        }
        matched_by_proposer: dict[str, str] = {}
        for hid, pids in matched_by_receiver.items():
            for pid in pids:
                matched_by_proposer[pid] = hid

        # Verify stability: zero blocking pairs + capacity satisfaction.
        blocking_pairs = 0
        for pid, plist in proposer_prefs.items():
            cur_h = matched_by_proposer.get(pid)
            cur_p_rank = proposer_rank[pid][cur_h] if cur_h is not None else len(plist)
            for hid in plist:
                if proposer_rank[pid][hid] >= cur_p_rank:
                    break  # Remaining receivers are not strictly preferred by pid.
                cap = receiver_caps.get(hid, 0)
                r_map = receiver_rank.get(hid, {})
                if cap <= 0 or pid not in r_map:
                    continue
                cur_held = matched_by_receiver.get(hid, [])
                if len(cur_held) < cap:
                    blocking_pairs += 1
                else:
                    worst_rank = max(r_map[q] for q in cur_held)
                    if r_map[pid] < worst_rank:
                        blocking_pairs += 1

        caps_respected = all(
            len(pids) <= receiver_caps[hid] for hid, pids in matched_by_receiver.items()
        )

        # Build contracts, optional wage/rent postings, and Outcomes.
        mutations: list[Mutation] = []
        postings: list[JournalEntry] = []
        pair_list: list[tuple[str, str, int]] = []

        for pid, hid in sorted(matched_by_proposer.items()):
            amt = default_contract_amount
            if (pid, hid) in contract_terms:
                amt = contract_terms[(pid, hid)]
            p_int = proposer_intents.get(pid)
            r_int = receiver_intents.get(hid)
            if r_int is not None and type(r_int.payload.get("wage", r_int.payload.get("contract_amount"))) is int:
                amt = int(r_int.payload.get("wage", r_int.payload.get("contract_amount")))
            elif p_int is not None and type(p_int.payload.get("rent", p_int.payload.get("contract_amount"))) is int:
                amt = int(p_int.payload.get("rent", p_int.payload.get("contract_amount")))

            pair_list.append((pid, hid, amt))
            mutations.append(
                Mutation(
                    op="Insert",
                    target_kind="contract",
                    target_id=f"match:{market_id}:{pid}:{hid}",
                    value={
                        "market_id": market_id,
                        "proposer_id": pid,
                        "receiver_id": hid,
                        "contract_amount": amt,
                        "method": "deferred_acceptance",
                    },
                )
            )
            if settle_contracts and amt > 0 and pid != hid:
                payer = hid if payer_side == "RECEIVER" else pid
                payee = pid if payer_side == "RECEIVER" else hid
                postings.append(
                    JournalEntry(
                        entry_id=f"k5:{view.tick}:{market_id}:{pid}:{hid}",
                        asset=cash_asset,
                        legs=(
                            JournalLeg(account=payer, delta=-amt),
                            JournalLeg(account=payee, delta=amt),
                        ),
                        memo=f"bilateral_match:{pid}<->{hid}",
                        institution_id=self.KERNEL_ID,
                    )
                )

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
                        details={"reason": reason, "market_id": market_id},
                    )
                )
                continue

            if proposer_intents.get(intent.agent_id) is intent:
                partner = matched_by_proposer.get(intent.agent_id)
                outcomes.append(
                    Outcome(
                        intent_id=cid,
                        agent_id=intent.agent_id,
                        status="MATCHED" if partner is not None else "UNMATCHED",
                        filled_qty=1 if partner is not None else 0,
                        details={
                            "market_id": market_id,
                            "side": "PROPOSER",
                            "counterparty": partner,
                            "method": "deferred_acceptance",
                        },
                    )
                )
            else:
                partners = matched_by_receiver.get(intent.agent_id, [])
                outcomes.append(
                    Outcome(
                        intent_id=cid,
                        agent_id=intent.agent_id,
                        status="MATCHED" if partners else "UNMATCHED",
                        filled_qty=len(partners),
                        details={
                            "market_id": market_id,
                            "side": "RECEIVER",
                            "counterparties": partners,
                            "capacity": receiver_caps.get(intent.agent_id, 0),
                            "method": "deferred_acceptance",
                        },
                    )
                )

        mutations.append(
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="market",
                field="blocking_pair_count",
                value=blocking_pairs,
                metadata={"market_id": market_id, "method": "deferred_acceptance"},
            )
        )

        postings_balanced = all(sum(leg.delta for leg in e.legs) == 0 for e in postings)
        checks: list[str] = []
        if blocking_pairs == 0:
            checks.append("no_blocking_pairs_stable")
        if caps_respected:
            checks.append("receiver_capacities_respected")
        if postings_balanced:
            checks.append("all_contract_postings_zero_sum")
        if len(outcomes) == len(intents):
            checks.append("every_intent_has_outcome")

        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=(blocking_pairs == 0) and caps_respected and postings_balanced and (len(outcomes) == len(intents)),
            summary={
                "market_id": market_id,
                "method": "deferred_acceptance",
                "matched_pairs": len(pair_list),
                "blocking_pairs": blocking_pairs,
                "pairs": [[p, h] for p, h, _ in pair_list],
            },
            checks=tuple(checks),
        )
        facts = (
            Fact(
                fact_id=f"k5:{view.tick}:{market_id}:matched",
                schema="matching.bilateral.resolved",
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

    def _resolve_greedy_surplus(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        market_id = str(params.get("market_id", params.get("_group_key", "default")))
        cash_asset = str(params.get("cash_asset", "cash"))
        settle_contracts = bool(params.get("settle_contracts", False))
        payer_side = str(params.get("payer_side", "PROPOSER")).upper()
        min_surplus = assert_int(params.get("min_surplus", 0), "min_surplus")

        ordered = sorted(intents, key=lambda x: x.intent_id)
        proposers: dict[str, Intent] = {}
        receivers: dict[str, Intent] = {}
        rem_cap_p: dict[str, int] = {}
        rem_cap_r: dict[str, int] = {}
        rejected: dict[str, tuple[Intent, str]] = {}

        for intent in ordered:
            p = intent.payload
            raw_side = str(p.get("side", "")).upper()
            if raw_side not in ("PROPOSER", "RECEIVER"):
                rejected[intent.intent_id] = (intent, f"invalid_side:{raw_side}")
                continue
            cap = p.get("capacity", 1)
            if type(cap) is not int or cap < 0:
                rejected[intent.intent_id] = (intent, "invalid_capacity")
                continue
            if raw_side == "PROPOSER":
                proposers[intent.agent_id] = intent
                rem_cap_p[intent.agent_id] = cap
            else:
                receivers[intent.agent_id] = intent
                rem_cap_r[intent.agent_id] = cap

        # Candidate edges: (neg_surplus, tie_u64, p_id, r_id, surplus, contract_amt)
        edges: list[tuple[int, int, str, str, int, int]] = []
        explicit_edges = params.get("edges")
        if isinstance(explicit_edges, Sequence):
            for e in explicit_edges:
                pid = str(e["proposer_id"])
                rid = str(e["receiver_id"])
                surplus = assert_int(e["surplus"], "edge.surplus")
                amt = assert_int(e.get("contract_amount", 0), "edge.contract_amount")
                if surplus < min_surplus:
                    continue
                rem_cap_p.setdefault(pid, 1)
                rem_cap_r.setdefault(rid, 1)
                tie = rng.u64("k5_surplus", view.tick, market_id, pid, rid)
                edges.append((-surplus, tie, pid, rid, surplus, amt))
        else:
            # Derive candidate edges from bid/ask or surplus maps on proposer & receiver intents.
            for pid, p_int in sorted(proposers.items()):
                pp = p_int.payload
                surplus_map = pp.get("surplus")
                if isinstance(surplus_map, Mapping):
                    for rid, raw_s in sorted(surplus_map.items()):
                        if rid not in receivers:
                            continue
                        surplus = assert_int(raw_s, f"surplus[{pid}][{rid}]")
                        if surplus < min_surplus:
                            continue
                        amt = assert_int(
                            pp.get("contract_amount", receivers[rid].payload.get("ask", 0)),
                            "contract_amount",
                        )
                        tie = rng.u64("k5_surplus", view.tick, market_id, pid, rid)
                        edges.append((-surplus, tie, pid, rid, surplus, amt))
                elif type(pp.get("bid")) is int:
                    bid = int(pp["bid"])
                    for rid, r_int in sorted(receivers.items()):
                        ask = r_int.payload.get("ask")
                        if type(ask) is not int:
                            continue
                        surplus = bid - ask
                        if surplus < min_surplus:
                            continue
                        # Split surplus midpoint integer price (floor) for contract settlement.
                        price = (bid + ask) // 2
                        tie = rng.u64("k5_surplus", view.tick, market_id, pid, rid)
                        edges.append((-surplus, tie, pid, rid, surplus, price))

        edges.sort()
        matched_pairs: list[tuple[str, str, int, int]] = []
        matched_p: dict[str, list[str]] = defaultdict(list)
        matched_r: dict[str, list[str]] = defaultdict(list)
        total_surplus = 0

        for _, _, pid, rid, surplus, amt in edges:
            if rem_cap_p.get(pid, 0) > 0 and rem_cap_r.get(rid, 0) > 0:
                rem_cap_p[pid] -= 1
                rem_cap_r[rid] -= 1
                matched_p[pid].append(rid)
                matched_r[rid].append(pid)
                matched_pairs.append((pid, rid, surplus, amt))
                total_surplus += surplus

        mutations: list[Mutation] = []
        postings: list[JournalEntry] = []
        for pid, rid, surplus, amt in matched_pairs:
            mutations.append(
                Mutation(
                    op="Insert",
                    target_kind="contract",
                    target_id=f"match:{market_id}:{pid}:{rid}",
                    value={
                        "market_id": market_id,
                        "proposer_id": pid,
                        "receiver_id": rid,
                        "surplus": surplus,
                        "contract_amount": amt,
                        "method": "greedy_surplus",
                    },
                )
            )
            if settle_contracts and amt > 0 and pid != rid:
                payer = pid if payer_side == "PROPOSER" else rid
                payee = rid if payer_side == "PROPOSER" else pid
                postings.append(
                    JournalEntry(
                        entry_id=f"k5:{view.tick}:{market_id}:{pid}:{rid}",
                        asset=cash_asset,
                        legs=(
                            JournalLeg(account=payer, delta=-amt),
                            JournalLeg(account=payee, delta=amt),
                        ),
                        memo=f"greedy_match:{pid}<->{rid}",
                        institution_id=self.KERNEL_ID,
                    )
                )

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
                        details={"reason": reason, "market_id": market_id},
                    )
                )
                continue
            side = str(intent.payload.get("side", "")).upper()
            partners = matched_p[intent.agent_id] if side == "PROPOSER" else matched_r[intent.agent_id]
            outcomes.append(
                Outcome(
                    intent_id=cid,
                    agent_id=intent.agent_id,
                    status="MATCHED" if partners else "UNMATCHED",
                    filled_qty=len(partners),
                    details={
                        "market_id": market_id,
                        "side": side,
                        "counterparties": partners,
                        "method": "greedy_surplus",
                    },
                )
            )

        mutations.append(
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="market",
                field="blocking_pair_count",
                value=0,
                metadata={"market_id": market_id, "method": "greedy_surplus"},
            )
        )

        postings_balanced = all(sum(leg.delta for leg in e.legs) == 0 for e in postings)
        checks = []
        if postings_balanced:
            checks.append("all_contract_postings_zero_sum")
        if len(outcomes) == len(intents):
            checks.append("every_intent_has_outcome")
        checks.append("capacities_respected")

        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=postings_balanced and (len(outcomes) == len(intents)),
            summary={
                "market_id": market_id,
                "method": "greedy_surplus",
                "matched_pairs": len(matched_pairs),
                "total_surplus": total_surplus,
                "pairs": [[p, r] for p, r, _, _ in matched_pairs],
            },
            checks=tuple(checks),
        )
        facts = (
            Fact(
                fact_id=f"k5:{view.tick}:{market_id}:greedy_matched",
                schema="matching.bilateral.resolved",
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


# ---------------------------------------------------------------------------
# K6: Algorithmic Feed Ranking & Viral Pool (`std.rank.feed_exposure@1`)
# ---------------------------------------------------------------------------


def _jaccard_bp(tags_a: frozenset[str], tags_b: frozenset[str]) -> int:
    if not tags_a or not tags_b:
        return 0
    union_len = len(tags_a | tags_b)
    if union_len == 0:
        return 0
    return (len(tags_a & tags_b) * 10_000) // union_len


def _classify_traffic_tier(
    engagement_bp: int,
    tier1_bp: int,
    tier2_bp: int,
    viral_bp: int,
) -> str:
    if engagement_bp >= viral_bp:
        return "viral"
    if engagement_bp >= tier2_bp:
        return "tier2"
    if engagement_bp >= tier1_bp:
        return "tier1"
    return "tier0"


class FeedRankingExposureKernel:
    """K6: Pure integer basis-point feed ranking & viral tier promotion (`std.rank.feed_exposure@1`)."""

    KERNEL_ID = "std.rank.feed_exposure@1"

    def properties(self) -> KernelProperties:
        return KernelProperties(
            kernel_id=self.KERNEL_ID,
            input_semantics="multiset",
            deterministic=True,
            permutation_invariant=True,
            partitionable_by=("viewer_id",),
            resource_scope=("graph.exposure", "content.tier"),
            staleness_class=StalenessClass.BOUNDED_STALENESS_OK,
            complexity="O(|C| log |C| + N * B log B)",
            tie_break="addressed_blake2b_then_content_id",
        )

    def resolve(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        w_quality = assert_int(params.get("w_quality", 3000), "w_quality")
        w_engagement = assert_int(params.get("w_engagement", 3500), "w_engagement")
        w_tag = assert_int(params.get("w_tag", 2500), "w_tag")
        w_explore = assert_int(params.get("w_explore", 1000), "w_explore")

        tier1_bp = assert_int(params.get("tier1_threshold_bp", 2000), "tier1_threshold_bp")
        tier2_bp = assert_int(params.get("tier2_threshold_bp", 5000), "tier2_threshold_bp")
        viral_bp = assert_int(params.get("viral_threshold_bp", 8000), "viral_threshold_bp")
        viral_pool_limit = assert_int(params.get("viral_pool_limit", 200), "viral_pool_limit")
        creator_cap = assert_int(params.get("creator_diversity_cap", 2), "creator_diversity_cap")
        default_k = assert_int(params.get("default_k", 5), "default_k")
        allow_self_content = bool(params.get("allow_self_content", False))

        # Collect content corpus from params / view.public_state + PUBLISH intents.
        raw_contents = params.get("contents", view.public_state.get("contents", {}))
        contents: dict[str, dict[str, Any]] = {}
        if isinstance(raw_contents, Mapping):
            for cid, item in raw_contents.items():
                if isinstance(item, Mapping):
                    contents[str(cid)] = dict(item)
        elif isinstance(raw_contents, Sequence):
            for item in raw_contents:
                if isinstance(item, Mapping) and "content_id" in item:
                    contents[str(item["content_id"])] = dict(item)

        ordered = sorted(intents, key=lambda x: x.intent_id)
        viewer_intents: list[Intent] = []
        publish_intents: list[Intent] = []
        rejected: dict[str, tuple[Intent, str]] = {}

        for intent in ordered:
            itype = intent.intent_type.upper()
            action = str(intent.payload.get("action", itype)).upper()
            if action in ("PUBLISH", "POST_CONTENT"):
                cid = str(intent.payload.get("content_id", intent.intent_id))
                contents[cid] = {
                    "content_id": cid,
                    "author_id": str(intent.payload.get("author_id", intent.agent_id)),
                    "quality_bp": assert_int(intent.payload.get("quality_bp", 5000), "quality_bp"),
                    "engagement_bp": assert_int(intent.payload.get("engagement_bp", 0), "engagement_bp"),
                    "tags": list(intent.payload.get("tags", ())),
                    "created_tick": assert_int(intent.payload.get("created_tick", view.tick), "created_tick"),
                    "traffic_tier": str(intent.payload.get("traffic_tier", "tier0")),
                    "removed": bool(intent.payload.get("removed", False)),
                }
                publish_intents.append(intent)
            elif action in ("REQUEST_FEED", "BROWSE", "FEED", "VIEW"):
                viewer_intents.append(intent)
            else:
                # Default to viewer feed request for flexibility.
                viewer_intents.append(intent)

        # Stage 1: Traffic-pool tier promotion & deterministic Viral Pool selection.
        mutations: list[Mutation] = []
        tier_counts: dict[str, int] = defaultdict(int)
        viral_candidates: list[tuple[int, int, str]] = []
        tier_by_cid: dict[str, str] = {}

        for cid in sorted(contents.keys()):
            c = contents[cid]
            if c.get("removed", False):
                continue
            eng_bp = assert_int(c.get("engagement_bp", 0), f"contents[{cid}].engagement_bp")
            created_tick = assert_int(c.get("created_tick", 0), f"contents[{cid}].created_tick")
            prev_tier = str(c.get("traffic_tier", "tier0"))
            new_tier = _classify_traffic_tier(eng_bp, tier1_bp, tier2_bp, viral_bp)
            tier_by_cid[cid] = new_tier
            tier_counts[new_tier] += 1
            if new_tier != prev_tier:
                mutations.append(
                    Mutation(
                        op="Patch",
                        target_kind="content",
                        target_id=cid,
                        field="traffic_tier",
                        value=new_tier,
                        metadata={"prev_tier": prev_tier, "engagement_bp": eng_bp},
                    )
                )
            if new_tier == "viral":
                viral_candidates.append((-eng_bp, -created_tick, cid))

        viral_candidates.sort()
        viral_pool = [cid for _, _, cid in viral_candidates[: max(0, viral_pool_limit)]]

        # Optional follow graph & tag index for candidate recall.
        follow_map: Mapping[str, Sequence[str]] = params.get("follow_graph", {})
        author_posts: dict[str, list[str]] = defaultdict(list)
        tag_index: dict[str, list[str]] = defaultdict(list)
        content_tags: dict[str, frozenset[str]] = {}

        for cid in sorted(contents.keys()):
            c = contents[cid]
            if c.get("removed", False):
                continue
            author_posts[str(c.get("author_id", ""))].append(cid)
            tset = frozenset(str(t) for t in c.get("tags", ()))
            content_tags[cid] = tset
            for t in tset:
                tag_index[t].append(cid)

        all_active_cids = sorted(cid for cid, c in contents.items() if not c.get("removed", False))

        # Build unified viewer list: viewer intents + optional params["viewers"].
        viewer_specs: list[tuple[str, Intent | None, frozenset[str], frozenset[str], int]] = []
        seen_viewer_intents: set[str] = set()
        for intent in viewer_intents:
            uid = intent.agent_id
            seen_viewer_intents.add(uid)
            p = intent.payload
            attrs = view.agent_attrs.get(uid, {})
            u_tags = frozenset(str(t) for t in p.get("interest_tags", attrs.get("interest_tags", ())))
            seen_ids = frozenset(str(s) for s in p.get("seen_ids", attrs.get("seen_content_ids", ())))
            k_budget = assert_int(
                p.get("attention_budget_k", p.get("slot_limit_k", attrs.get("slot_limit_k", default_k))),
                "attention_budget_k",
            )
            viewer_specs.append((uid, intent, u_tags, seen_ids, max(0, k_budget)))

        extra_viewers = params.get("viewers", ())
        if isinstance(extra_viewers, Sequence):
            for v in extra_viewers:
                if not isinstance(v, Mapping):
                    continue
                uid = str(v["viewer_id"])
                if uid in seen_viewer_intents:
                    continue
                u_tags = frozenset(str(t) for t in v.get("interest_tags", ()))
                seen_ids = frozenset(str(s) for s in v.get("seen_ids", ()))
                k_budget = assert_int(v.get("attention_budget_k", v.get("slot_limit_k", default_k)), "k")
                viewer_specs.append((uid, None, u_tags, seen_ids, max(0, k_budget)))

        viewer_specs.sort(key=lambda item: (item[0], item[1].intent_id if item[1] else ""))

        # Stage 2: Pure integer basis-point scoring + creator diversity cap + Top-K_i.
        exposures: list[dict[str, Any]] = []
        viewer_exposures_map: dict[str, list[str]] = {}
        outcomes_by_id: dict[str, Outcome] = {}
        budget_ok = True
        diversity_ok = True
        no_dups_ok = True

        for uid, intent, u_tags, seen_ids, k_budget in viewer_specs:
            # Recall candidates via viral_pool + follow_graph + tag_index (fallback to all active).
            cand_ids: set[str] = set(viral_pool)
            if isinstance(follow_map, Mapping) and uid in follow_map:
                for author_id in follow_map[uid]:
                    cand_ids.update(author_posts.get(str(author_id), ()))
            for t in u_tags:
                cand_ids.update(tag_index.get(t, ()))
            if not cand_ids or bool(params.get("full_corpus_recall", True)):
                cand_ids.update(all_active_cids)
            cand_ids.difference_update(seen_ids)

            scored: list[tuple[int, int, int, str]] = []
            for cid in sorted(cand_ids):
                c = contents[cid]
                if c.get("removed", False):
                    continue
                author_id = str(c.get("author_id", ""))
                if not allow_self_content and author_id == uid:
                    continue
                q_bp = assert_int(c.get("quality_bp", 0), "quality_bp")
                e_bp = assert_int(c.get("engagement_bp", 0), "engagement_bp")
                created_tick = assert_int(c.get("created_tick", 0), "created_tick")
                t_bp = _jaccard_bp(u_tags, content_tags.get(cid, frozenset()))
                explore_bp = rng.randint("k6_explore", 0, 10_001, view.tick, uid, cid)
                score_bp = (
                    w_quality * q_bp
                    + w_engagement * e_bp
                    + w_tag * t_bp
                    + w_explore * explore_bp
                )
                tie = rng.u64("k6_rank_tie", view.tick, uid, cid)
                scored.append((-score_bp, -created_tick, tie, cid))

            scored.sort()
            creator_cnt: dict[str, int] = defaultdict(int)
            picked: list[str] = []
            for neg_score, _, _, cid in scored:
                if len(picked) >= k_budget:
                    break
                author_id = str(contents[cid].get("author_id", ""))
                if creator_cap > 0 and creator_cnt[author_id] >= creator_cap:
                    continue
                creator_cnt[author_id] += 1
                exposures.append(
                    {
                        "viewer_id": uid,
                        "content_id": cid,
                        "author_id": author_id,
                        "rank_pos": len(picked),
                        "score_bp": -neg_score,
                        "traffic_tier": tier_by_cid.get(cid, "tier0"),
                    }
                )
                picked.append(cid)

            if len(picked) > k_budget:
                budget_ok = False
            if creator_cap > 0 and any(cnt > creator_cap for cnt in creator_cnt.values()):
                diversity_ok = False
            if len(set(picked)) != len(picked):
                no_dups_ok = False

            viewer_exposures_map[uid] = picked
            if intent is not None:
                outcomes_by_id[intent.intent_id] = Outcome(
                    intent_id=intent.intent_id,
                    agent_id=uid,
                    status="EXPOSED" if picked else "EMPTY_FEED",
                    filled_qty=len(picked),
                    details={
                        "exposed_content_ids": picked,
                        "attention_budget_k": k_budget,
                        "creator_diversity_cap": creator_cap,
                    },
                )

        for intent in publish_intents:
            cid = str(intent.payload.get("content_id", intent.intent_id))
            outcomes_by_id[intent.intent_id] = Outcome(
                intent_id=intent.intent_id,
                agent_id=intent.agent_id,
                status="PUBLISHED",
                filled_qty=1,
                details={
                    "content_id": cid,
                    "traffic_tier": tier_by_cid.get(cid, "tier0"),
                },
            )

        outcomes = tuple(
            outcomes_by_id[i.intent_id]
            if i.intent_id in outcomes_by_id
            else Outcome(
                intent_id=i.intent_id,
                agent_id=i.agent_id,
                status="REJECTED",
                filled_qty=0,
                details={"reason": rejected.get(i.intent_id, (i, "unknown"))[1]},
            )
            for i in ordered
        )

        mutations.append(
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="feed",
                field="viral_pool",
                value=viral_pool,
            )
        )
        rep_vals = [
            int(attrs.get("reputation_bp", 5000))
            for attrs in view.agent_attrs.values()
            if isinstance(attrs, Mapping)
        ]
        min_rep_bp = min(rep_vals) if rep_vals else 0
        max_rep_bp = max(rep_vals) if rep_vals else 0
        mutations.append(
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="feed",
                field="min_reputation_bp",
                value=min_rep_bp,
            )
        )
        mutations.append(
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="feed",
                field="max_reputation_bp",
                value=max_rep_bp,
            )
        )
        mutations.append(
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="feed",
                field="exposures",
                value=exposures,
            )
        )
        max_delivered_items = max(
            (o.filled_qty for o in outcomes if o.status in ("DELIVERED", "EXPOSED", "RANKED")),
            default=0,
        )
        mutations.append(
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="feed",
                field="max_delivered_items",
                value=max_delivered_items,
            )
        )

        checks: list[str] = []
        if budget_ok:
            checks.append("per_user_attention_budget_respected")
        if diversity_ok:
            checks.append("creator_diversity_cap_respected")
        if no_dups_ok:
            checks.append("no_duplicate_exposures_per_user")
        if len(outcomes) == len(intents):
            checks.append("every_intent_has_outcome")

        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=budget_ok and diversity_ok and no_dups_ok and (len(outcomes) == len(intents)),
            summary={
                "viewer_count": len(viewer_specs),
                "content_count": len(all_active_cids),
                "exposure_count": len(exposures),
                "viral_pool_size": len(viral_pool),
                "viral_pool": viral_pool,
                "tier_counts": dict(sorted(tier_counts.items())),
            },
            checks=tuple(checks),
        )
        facts = (
            Fact(
                fact_id=f"k6:{view.tick}:feed_exposures",
                schema="feed.ranking.exposures",
                payload=dict(cert.summary),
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


# ---------------------------------------------------------------------------
# K7: Collective Choice & Institutional Voting (`std.vote.collective@1`)
# ---------------------------------------------------------------------------


class CollectiveChoiceKernel:
    """K7: Explicit institutional voting & rule enactment (`std.vote.collective@1`)."""

    KERNEL_ID = "std.vote.collective@1"

    def properties(self) -> KernelProperties:
        return KernelProperties(
            kernel_id=self.KERNEL_ID,
            input_semantics="multiset",
            deterministic=True,
            permutation_invariant=True,
            partitionable_by=("proposal_id",),
            resource_scope=("institution.rules", "governance.proposals"),
            staleness_class=StalenessClass.STRICT_LOGICAL_BATCH,
            complexity="O(M)",
            tie_break="explicit_tie_rule",
        )

    def resolve(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        proposal_id = str(params.get("proposal_id", params.get("_group_key", "proposal_0")))
        abstention_mode = str(params.get("abstention_mode", "exclude_from_denom")).lower()
        if abstention_mode not in ("exclude_from_denom", "count_as_no"):
            raise ValueError(f"Unsupported abstention_mode: {abstention_mode!r}")

        quorum_denominator = str(params.get("quorum_denominator", "eligible")).lower()
        if quorum_denominator not in ("eligible", "cast"):
            raise ValueError(f"Unsupported quorum_denominator: {quorum_denominator!r}")

        quorum_bp = assert_int(params.get("quorum_bp", 5000), "quorum_bp")
        threshold_bp = assert_int(params.get("threshold_bp", 5000), "threshold_bp")
        if not (0 <= quorum_bp <= 10_000) or not (0 <= threshold_bp <= 10_000):
            raise ValueError(
                f"quorum_bp ({quorum_bp}) and threshold_bp ({threshold_bp}) must be in [0, 10000]"
            )

        if "threshold_operator" in params and params["threshold_operator"] is not None:
            threshold_operator = str(params["threshold_operator"]).lower()
            if threshold_operator not in ("gt", "ge"):
                raise ValueError(
                    f"Unsupported threshold_operator: {threshold_operator!r}. Expected 'gt' or 'ge'"
                )
        elif "strict_majority" in params:
            threshold_operator = "gt" if bool(params["strict_majority"]) else "ge"
        else:
            threshold_operator = "gt"

        tie_rule = str(params.get("tie_rule", "reject")).lower()
        if tie_rule not in ("status_quo", "reject", "pass", "lottery", "seeded_random"):
            raise ValueError(f"Unsupported tie_rule: {tie_rule!r}")

        raw_weights = params.get("vote_weights", {})
        vote_weights: dict[str, int] = {}
        if isinstance(raw_weights, Mapping):
            for aid, w in raw_weights.items():
                wi = assert_int(w, f"vote_weights[{aid}]")
                if wi <= 0:
                    raise ValueError(f"vote_weights[{aid}] must be > 0, got {wi}")
                vote_weights[str(aid)] = wi

        raw_eligible = params.get("eligible_voters", params.get("eligibility"))
        eligible_set: set[str] | None = None
        if raw_eligible is not None:
            eligible_set = {str(a) for a in raw_eligible}
        elif vote_weights:
            eligible_set = set(vote_weights.keys())
        elif view.agent_attrs:
            eligible_set = set(view.agent_attrs.keys())

        ordered = sorted(intents, key=lambda x: x.intent_id)
        # Deduplicate ballots per voter deterministically by keeping max (logical_time, logical_seq, intent_id).
        latest_ballot_by_voter: dict[str, Intent] = {}
        rejected: dict[str, str] = {}

        for intent in ordered:
            aid = intent.agent_id
            ballot_pid = intent.payload.get("proposal_id")
            if ballot_pid is not None and str(ballot_pid) != proposal_id:
                rejected[intent.intent_id] = "proposal_id_mismatch"
                continue
            if eligible_set is not None and aid not in eligible_set:
                rejected[intent.intent_id] = "ineligible_voter"
                continue
            choice = str(intent.payload.get("choice", intent.payload.get("vote", ""))).upper()
            if choice not in ("YES", "NO", "ABSTAIN"):
                rejected[intent.intent_id] = f"invalid_choice:{choice}"
                continue
            prev = latest_ballot_by_voter.get(aid)
            if prev is None:
                latest_ballot_by_voter[aid] = intent
            else:
                prev_key = (prev.logical_time, prev.logical_seq, prev.intent_id)
                curr_key = (intent.logical_time, intent.logical_seq, intent.intent_id)
                if curr_key > prev_key:
                    rejected[prev.intent_id] = "superseded_duplicate_ballot"
                    latest_ballot_by_voter[aid] = intent
                else:
                    rejected[intent.intent_id] = "duplicate_ballot"

        def _weight_of(aid: str) -> int:
            return vote_weights.get(aid, 1)

        if eligible_set is None:
            eligible_set = set(latest_ballot_by_voter.keys())

        w_eligible = sum(_weight_of(aid) for aid in sorted(eligible_set))
        w_yes = 0
        w_no = 0
        w_abstain = 0

        for aid, intent in sorted(latest_ballot_by_voter.items()):
            w = _weight_of(aid)
            choice = str(intent.payload.get("choice", intent.payload.get("vote", ""))).upper()
            if choice == "YES":
                w_yes += w
            elif choice == "NO":
                w_no += w
            else:
                w_abstain += w

        w_cast = w_yes + w_no + w_abstain
        w_non_abstain = w_yes + w_no

        # Exact integer cross-multiplication for quorum test (zero float!).
        if quorum_denominator == "eligible":
            quorum_met = (w_eligible > 0) and (w_cast * 10_000 >= quorum_bp * w_eligible)
        else:  # "cast": checks non-abstain valid participation against total cast
            quorum_met = (w_cast > 0) and (w_non_abstain * 10_000 >= quorum_bp * w_cast)

        # Approval denominator according to explicit abstention_mode.
        w_approval_denom = w_non_abstain if abstention_mode == "exclude_from_denom" else w_cast

        decision = "QUORUM_FAILED"
        passed = False
        tie_broken_by: str | None = None

        if quorum_met:
            if w_approval_denom == 0:
                decision = "FAILED_NO_VALID_VOTES"
                passed = False
            else:
                lhs = w_yes * 10_000
                rhs = threshold_bp * w_approval_denom
                if lhs > rhs:
                    passed = True
                    decision = "PASSED"
                elif lhs < rhs:
                    passed = False
                    decision = "REJECTED"
                else:
                    # Exact threshold boundary (lhs == rhs):
                    # Separate threshold_operator ("gt" vs "ge") from equal-vote tie_rule.
                    if threshold_operator == "ge":
                        passed = True
                        decision = "PASSED"
                    elif w_yes == w_no:
                        tie_broken_by = tie_rule
                        if tie_rule == "pass":
                            passed = True
                            decision = "PASSED_TIE_BREAK"
                        elif tie_rule in ("lottery", "seeded_random"):
                            bit = rng.u64("k7_tie", view.tick, proposal_id) & 1
                            passed = bit == 1
                            decision = "PASSED_TIE_BREAK" if passed else "REJECTED_TIE_BREAK"
                        elif tie_rule == "reject":
                            passed = False
                            decision = "REJECTED_TIE_BREAK"
                        else:
                            passed = False
                            decision = "REJECTED_STATUS_QUO"
                    else:
                        # Not a YES==NO tie; strictly fails '>' threshold_operator="gt".
                        passed = False
                        decision = "REJECTED"

        mutations: list[Mutation] = [
            Mutation(
                op="Patch",
                target_kind="public",
                target_id=proposal_id,
                field=f"proposal_result:{proposal_id}",
                value={
                    "proposal_id": proposal_id,
                    "decision": decision,
                    "passed": passed,
                    "quorum_met": quorum_met,
                    "w_yes": w_yes,
                    "w_no": w_no,
                    "w_abstain": w_abstain,
                    "w_eligible": w_eligible,
                },
            ),
            Mutation(
                op="Patch",
                target_kind="public",
                target_id=proposal_id,
                field="valid_ballots",
                value=len(latest_ballot_by_voter),
            ),
            Mutation(
                op="Patch",
                target_kind="public",
                target_id=proposal_id,
                field="eligible_voters",
                value=len(eligible_set),
            ),
        ]

        enacted = False
        if passed:
            enact_patch = params.get("enact_patch")
            if isinstance(enact_patch, Mapping):
                mutations.append(
                    Mutation(
                        op="Enact",
                        target_kind=str(enact_patch.get("target_kind", "institution")),
                        target_id=str(enact_patch.get("target_id", proposal_id)),
                        field=str(enact_patch.get("field", "")),
                        value=enact_patch.get("value"),
                        metadata={
                            "proposal_id": proposal_id,
                            "decision": decision,
                            "institution_version_bump": True,
                        },
                    )
                )
            else:
                mutations.append(
                    Mutation(
                        op="Enact",
                        target_kind="institution",
                        target_id=proposal_id,
                        field=str(params.get("enact_field", proposal_id)),
                        value=params.get("enact_value", True),
                        metadata={
                            "proposal_id": proposal_id,
                            "decision": decision,
                            "institution_version_bump": True,
                        },
                    )
                )
            enacted = True

        outcomes: list[Outcome] = []
        for intent in ordered:
            cid = intent.intent_id
            if cid in rejected:
                outcomes.append(
                    Outcome(
                        intent_id=cid,
                        agent_id=intent.agent_id,
                        status="REJECTED",
                        filled_qty=0,
                        details={"proposal_id": proposal_id, "reason": rejected[cid]},
                    )
                )
            else:
                choice = str(intent.payload.get("choice", intent.payload.get("vote", ""))).upper()
                outcomes.append(
                    Outcome(
                        intent_id=cid,
                        agent_id=intent.agent_id,
                        status="COUNTED",
                        filled_qty=_weight_of(intent.agent_id),
                        details={
                            "proposal_id": proposal_id,
                            "choice": choice,
                            "weight": _weight_of(intent.agent_id),
                            "proposal_decision": decision,
                        },
                    )
                )

        tally_consistent = (w_cast == w_yes + w_no + w_abstain) and (w_cast <= w_eligible)
        enact_consistent = enacted == passed

        checks: list[str] = []
        if tally_consistent:
            checks.append("exact_integer_vote_tally_consistent")
        if enact_consistent:
            checks.append("enact_mutation_iff_passed")
        if len(outcomes) == len(intents):
            checks.append("every_intent_has_outcome")

        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=tally_consistent and enact_consistent and (len(outcomes) == len(intents)),
            summary={
                "proposal_id": proposal_id,
                "decision": decision,
                "passed": passed,
                "enacted": enacted,
                "quorum_met": quorum_met,
                "abstention_mode": abstention_mode,
                "quorum_denominator": quorum_denominator,
                "quorum_bp": quorum_bp,
                "threshold_bp": threshold_bp,
                "threshold_operator": threshold_operator,
                "tie_broken_by": tie_broken_by,
                "w_eligible": w_eligible,
                "w_cast": w_cast,
                "w_yes": w_yes,
                "w_no": w_no,
                "w_abstain": w_abstain,
                "w_approval_denom": w_approval_denom,
            },
            checks=tuple(checks),
        )
        facts = (
            Fact(
                fact_id=f"k7:{view.tick}:{proposal_id}:tallied",
                schema="governance.vote.tallied",
                payload=dict(cert.summary),
                logical_time=(view.tick, 0, 0),
            ),
        )
        return ResolutionPlan(
            outcomes=tuple(outcomes),
            mutations=tuple(mutations),
            postings=(),
            events=(),
            facts=facts,
            certificate=cert,
        )


# ---------------------------------------------------------------------------
# K8: Complex Contagion & Capacitated / CPR Flow (`std.flow.contagion@1`)
# ---------------------------------------------------------------------------


class ComplexContagionFlowKernel:
    """K8: Double-buffered complex contagion, CPR harvest/sanction & capacitated flow (`std.flow.contagion@1`)."""

    KERNEL_ID = "std.flow.contagion@1"

    def properties(self) -> KernelProperties:
        return KernelProperties(
            kernel_id=self.KERNEL_ID,
            input_semantics="multiset",
            deterministic=True,
            permutation_invariant=True,
            partitionable_by=(),
            resource_scope=("agent.activation", "cpr.stock", "ledger.cpr"),
            staleness_class=StalenessClass.BOUNDED_STALENESS_OK,
            complexity="O(N + E)",
            tie_break="canonical_node_id",
        )

    def resolve(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        mode = str(params.get("mode", "complex_contagion")).lower()
        if mode in ("complex_contagion", "contagion"):
            return self._resolve_complex_contagion(view, intents, resources, params, rng)
        if mode in ("cpr_harvest_sanction", "cpr"):
            return self._resolve_cpr_harvest_sanction(view, intents, resources, params, rng)
        if mode in ("capacitated_flow", "flow"):
            return self._resolve_capacitated_flow(view, intents, resources, params, rng)
        if mode in ("opinion_bounded_confidence", "bounded_confidence", "opinion_dynamics"):
            return self._resolve_opinion_bounded_confidence(view, intents, resources, params, rng)
        raise ValueError(
            f"Unsupported ComplexContagionFlowKernel mode: {mode!r}. "
            f"Expected 'complex_contagion', 'cpr_harvest_sanction', 'capacitated_flow', or 'opinion_bounded_confidence'"
        )

    def _resolve_complex_contagion(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        state_field = str(params.get("state_field", "activated"))
        rule = str(params.get("rule", "AND")).upper()
        if rule not in ("AND", "OR", "FRAC_ONLY", "ABS_ONLY"):
            raise ValueError(f"Unsupported contagion rule: {rule!r}")

        default_frac_bp = assert_int(params.get("default_frac_thresh_bp", 2500), "default_frac_thresh_bp")
        default_abs = assert_int(params.get("default_abs_thresh", 2), "default_abs_thresh")

        # Read-only S_t snapshot of active state (strict double-buffering!).
        raw_active = params.get("active_state")
        active_t: dict[str, bool] = {}
        if isinstance(raw_active, Mapping):
            for u, val in raw_active.items():
                active_t[str(u)] = bool(val)
        else:
            for aid, attrs in view.agent_attrs.items():
                active_t[str(aid)] = bool(attrs.get(state_field, False))

        # Extract incoming neighbor lists: in_edges[u] = [(v, weight_bp), ...]
        in_edges: dict[str, list[tuple[str, int]]] = defaultdict(list)
        raw_in = params.get("in_edges", view.extra.get("in_edges"))
        raw_adj_by_layer = params.get("adjacency_by_layer", view.extra.get("adjacency_by_layer"))
        raw_layer_name = params.get("layer_id", params.get("graph_layer"))
        layer_id = raw_layer_name if isinstance(raw_layer_name, str) else ""

        if isinstance(raw_in, Mapping):
            for u, nbrs in raw_in.items():
                uid = str(u)
                active_t.setdefault(uid, False)
                for entry in nbrs:
                    if isinstance(entry, tuple) or (isinstance(entry, list) and len(entry) == 2):
                        v_id = str(entry[0])
                        w_bp = assert_int(entry[1], f"in_edges[{uid}][{v_id}]")
                    else:
                        v_id = str(entry)
                        w_bp = 10_000
                    in_edges[uid].append((v_id, w_bp))
                    active_t.setdefault(v_id, False)
        elif isinstance(raw_adj_by_layer, Mapping) and raw_adj_by_layer:
            adj_map = (
                raw_adj_by_layer.get(layer_id)
                if layer_id and layer_id in raw_adj_by_layer
                else (
                    next(iter(raw_adj_by_layer.values()))
                    if not layer_id and len(raw_adj_by_layer) == 1
                    else None
                )
            )
            if isinstance(adj_map, Mapping):
                for u, nbrs in adj_map.items():
                    uid = str(u)
                    active_t.setdefault(uid, False)
                    for entry in nbrs:
                        if isinstance(entry, tuple) or (isinstance(entry, list) and len(entry) == 2):
                            v_id = str(entry[0])
                            w_bp = assert_int(entry[1], f"adjacency[{uid}][{v_id}]")
                        else:
                            v_id = str(entry)
                            w_bp = 10_000
                        in_edges[uid].append((v_id, w_bp))
                        active_t.setdefault(v_id, False)
        elif (
            "graph_layer" in params
            and "agent_ids" in params
            and hasattr(params["graph_layer"], "out_neighbors")
        ):
            # Adapter for SocietyIR GraphLayer (out_neighbors -> transpose to in_edges).
            layer = params["graph_layer"]
            agent_ids = [str(a) for a in params["agent_ids"]]
            for u_idx, u_id in enumerate(agent_ids):
                active_t.setdefault(u_id, False)
                for v_idx, w_bp in layer.out_neighbors(u_idx):
                    v_id = agent_ids[v_idx]
                    in_edges[v_id].append((u_id, int(w_bp)))
        else:
            # Native binding to live FrozenGraphView / GraphOverlay in view.extra["graph_views"].
            graph_views = view.extra.get("graph_views")
            if isinstance(graph_views, Mapping) and graph_views:
                gv = (
                    graph_views.get(layer_id)
                    if layer_id and layer_id in graph_views
                    else (
                        next(iter(graph_views.values()))
                        if not layer_id and len(graph_views) == 1
                        else None
                    )
                )
                if gv is not None:
                    if hasattr(gv, "frozen_view"):
                        gv = gv.frozen_view()
                    if hasattr(gv, "node_ids") and hasattr(gv, "in_neighbors"):
                        for u_id in gv.node_ids():
                            active_t.setdefault(u_id, False)
                            for v_id in gv.in_neighbors(u_id):
                                raw_w = gv.edge_weight(v_id, u_id) if hasattr(gv, "edge_weight") else None
                                w_bp = int(raw_w) if type(raw_w) is int else 10_000
                                in_edges[u_id].append((v_id, w_bp))
                                active_t.setdefault(v_id, False)
                    elif hasattr(gv, "node_ids") and hasattr(gv, "neighbors"):
                        for u_id in gv.node_ids():
                            active_t.setdefault(u_id, False)
                            for v_id in gv.neighbors(u_id):
                                raw_w = gv.edge_weight(u_id, v_id) if hasattr(gv, "edge_weight") else None
                                w_bp = int(raw_w) if type(raw_w) is int else 10_000
                                in_edges[u_id].append((v_id, w_bp))
                                active_t.setdefault(v_id, False)

        # Optional per-node threshold overrides.
        frac_map = params.get("frac_thresh_bp", {})
        abs_map = params.get("abs_thresh", {})

        # Optional exogenous seed activations submitted via intents.
        ordered = sorted(intents, key=lambda x: x.intent_id)
        exogenous_seeds: set[str] = set()
        for intent in ordered:
            action = str(intent.payload.get("action", intent.intent_type)).upper()
            if action in ("SEED_ACTIVATE", "ACTIVATE"):
                target = str(intent.payload.get("target_agent_id", intent.agent_id))
                exogenous_seeds.add(target)
                active_t.setdefault(target, False)

        # Double-buffered evaluation: ONLY reads immutable `active_t` (S_t)!
        newly_activated: list[str] = []
        activation_details: dict[str, dict[str, Any]] = {}

        for u in sorted(active_t.keys()):
            if active_t[u]:
                continue
            if u in exogenous_seeds:
                newly_activated.append(u)
                activation_details[u] = {"reason": "exogenous_seed"}
                continue

            act_w = 0
            tot_w = 0
            act_cnt = 0
            for v, w_bp in in_edges.get(u, ()):
                tot_w += w_bp
                if active_t.get(v, False):
                    act_w += w_bp
                    act_cnt += 1

            u_attrs = view.agent_attrs.get(u, {})
            f_th = assert_int(
                frac_map.get(u, u_attrs.get("frac_thresh_bp", default_frac_bp))
                if isinstance(frac_map, Mapping)
                else u_attrs.get("frac_thresh_bp", default_frac_bp),
                f"frac_thresh_bp[{u}]",
            )
            a_th = assert_int(
                abs_map.get(u, u_attrs.get("abs_thresh", default_abs))
                if isinstance(abs_map, Mapping)
                else u_attrs.get("abs_thresh", default_abs),
                f"abs_thresh[{u}]",
            )

            frac_ok = (tot_w > 0) and (act_w * 10_000 >= f_th * tot_w)
            abs_ok = act_cnt >= a_th

            triggered = (
                (rule == "AND" and frac_ok and abs_ok)
                or (rule == "OR" and (frac_ok or abs_ok))
                or (rule == "FRAC_ONLY" and frac_ok)
                or (rule == "ABS_ONLY" and abs_ok)
            )
            if triggered:
                newly_activated.append(u)
                activation_details[u] = {
                    "reason": "complex_contagion",
                    "active_neighbors": act_cnt,
                    "active_weight": act_w,
                    "total_weight": tot_w,
                    "frac_thresh_bp": f_th,
                    "abs_thresh": a_th,
                }

        mutations = tuple(
            Mutation(
                op="Patch",
                target_kind="agent",
                target_id=u,
                field=state_field,
                value=True,
                metadata=activation_details[u],
            )
            for u in newly_activated
        )

        newly_set = set(newly_activated)
        outcomes = tuple(
            Outcome(
                intent_id=intent.intent_id,
                agent_id=intent.agent_id,
                status="ACTIVATED"
                if str(intent.payload.get("target_agent_id", intent.agent_id)) in newly_set
                else "UNCHANGED",
                filled_qty=1
                if str(intent.payload.get("target_agent_id", intent.agent_id)) in newly_set
                else 0,
                details={"mode": "complex_contagion"},
            )
            for intent in ordered
        )

        active_before = sum(1 for v in active_t.values() if v)
        active_after = active_before + len(newly_activated)
        total_nodes = len(active_t)
        adopted_fraction_bp = (active_after * 10_000) // total_nodes if total_nodes > 0 else 0
        max_node_degree = max((len(nbrs) for nbrs in in_edges.values()), default=0)
        mutations = mutations + (
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="contagion",
                field="adopted_fraction_bp",
                value=adopted_fraction_bp,
                metadata={"active_after": active_after, "total_nodes": total_nodes},
            ),
            Mutation(
                op="Patch",
                target_kind="public",
                target_id="contagion",
                field="max_node_degree",
                value=max_node_degree,
            ),
        )
        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=True,
            summary={
                "mode": "complex_contagion",
                "rule": rule,
                "total_nodes": len(active_t),
                "active_before": active_before,
                "newly_activated_count": len(newly_activated),
                "newly_activated": newly_activated,
                "active_after": active_after,
            },
            checks=(
                "double_buffered_sync_no_raw_hazard",
                "exact_integer_thresholds",
                "every_intent_has_outcome",
            ),
        )
        facts = (
            Fact(
                fact_id=f"k8:{view.tick}:contagion",
                schema="flow.complex_contagion.step",
                payload=dict(cert.summary),
                logical_time=(view.tick, 0, 0),
            ),
        )
        return ResolutionPlan(
            outcomes=outcomes,
            mutations=mutations,
            postings=(),
            events=(),
            facts=facts,
            certificate=cert,
        )

    def _resolve_cpr_harvest_sanction(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        """Ostrom (1990) Common-Pool Resource harvest, regeneration, and graduated sanctions."""
        cpr_id = str(params.get("cpr_id", "commons_stock"))
        cash_asset = str(params.get("cash_asset", "cash"))
        commons_pool_acct = str(params.get("commons_pool_account", "@cpr_commons_pool"))
        source_acct = str(params.get("harvest_source_account", "@external_source"))

        stock = assert_int(
            params.get("stock", view.public_state.get(f"cpr_stock:{cpr_id}", 1000)),
            "stock",
        )
        carrying_capacity = assert_int(params.get("carrying_capacity", max(stock, 1000)), "carrying_capacity")
        regen_rate_bp = assert_int(params.get("regen_rate_bp", 1000), "regen_rate_bp")
        unit_revenue = assert_int(params.get("unit_revenue", 0), "unit_revenue")

        quota_per_agent = params.get("quota_per_agent")
        if quota_per_agent is not None:
            quota_per_agent = assert_int(quota_per_agent, "quota_per_agent")
        monitor_prob_bp = assert_int(params.get("monitor_prob_bp", 10_000), "monitor_prob_bp")
        base_fine = assert_int(params.get("base_fine", 0), "base_fine")
        per_unit_fine = assert_int(params.get("per_unit_fine", 0), "per_unit_fine")

        ordered = sorted(intents, key=lambda x: x.intent_id)
        harvest_reqs: list[tuple[Intent, int]] = []
        sanction_reqs: list[tuple[Intent, str, int]] = []
        rejected: dict[str, tuple[Intent, str]] = {}

        explicit_sanction_types = frozenset({"sanction", "issue_sanction", "fine_cpr"})

        for intent in ordered:
            p = intent.payload
            itype = intent.intent_type.strip().lower()
            if itype in explicit_sanction_types:
                target = str(p.get("target_agent_id", ""))
                fine = p.get("fine", 0)
                if not target or type(fine) is not int or fine <= 0:
                    rejected[intent.intent_id] = (intent, "invalid_sanction_payload")
                    continue
                sanction_reqs.append((intent, target, fine))
            else:
                if str(p.get("action", "")).strip().upper() == "SANCTION":
                    rejected[intent.intent_id] = (intent, "unauthorized_sanction_intent_type")
                    continue
                qty = p.get("harvest_qty", p.get("qty", 0))
                if type(qty) is not int or qty < 0:
                    rejected[intent.intent_id] = (intent, "invalid_harvest_qty")
                    continue
                harvest_reqs.append((intent, qty))

        # Allocate harvest strictly <= stock via exact Hamilton apportionment.
        alloc_map = hamilton_allocate(
            max(0, stock),
            [(i.intent_id, max(1, q), q) for i, q in harvest_reqs if q > 0],
            rng,
            "k8_cpr_harvest",
            view.tick,
            cpr_id,
        )

        postings: list[JournalEntry] = []
        outcomes_by_id: dict[str, Outcome] = {}
        total_harvested = 0
        total_fines = 0
        violators_fined = 0

        for intent, req_qty in harvest_reqs:
            actual = alloc_map.get(intent.intent_id, 0)
            total_harvested += actual

            if unit_revenue > 0 and actual > 0:
                rev = actual * unit_revenue
                postings.append(
                    JournalEntry(
                        entry_id=f"k8:{view.tick}:{cpr_id}:rev:{intent.intent_id}",
                        asset=cash_asset,
                        legs=(
                            JournalLeg(account=source_acct, delta=-rev),
                            JournalLeg(account=intent.agent_id, delta=rev),
                        ),
                        memo=f"cpr_harvest_revenue:{cpr_id}x{actual}",
                        institution_id=self.KERNEL_ID,
                    )
                )

            fine_applied = 0
            violated = False
            if quota_per_agent is not None and actual > quota_per_agent:
                violated = True
                draw = rng.randint("k8_cpr_monitor", 0, 10_000, view.tick, cpr_id, intent.agent_id)
                if draw < monitor_prob_bp:
                    excess = actual - quota_per_agent
                    fine_applied = base_fine + excess * per_unit_fine
                    if fine_applied > 0 and intent.agent_id != commons_pool_acct:
                        violators_fined += 1
                        total_fines += fine_applied
                        postings.append(
                            JournalEntry(
                                entry_id=f"k8:{view.tick}:{cpr_id}:fine:{intent.intent_id}",
                                asset=cash_asset,
                                legs=(
                                    JournalLeg(account=intent.agent_id, delta=-fine_applied),
                                    JournalLeg(account=commons_pool_acct, delta=fine_applied),
                                ),
                                memo=f"cpr_graduated_sanction:{cpr_id}:excess={excess}",
                                institution_id=self.KERNEL_ID,
                            )
                        )

            outcomes_by_id[intent.intent_id] = Outcome(
                intent_id=intent.intent_id,
                agent_id=intent.agent_id,
                status="HARVESTED" if actual > 0 or req_qty == 0 else "DEFERRED_DEPLETED",
                filled_qty=actual,
                details={
                    "cpr_id": cpr_id,
                    "requested_qty": req_qty,
                    "harvested_qty": actual,
                    "quota_violated": violated,
                    "fine_applied": fine_applied,
                },
            )

        for intent, target, fine in sanction_reqs:
            if target != commons_pool_acct:
                total_fines += fine
                postings.append(
                    JournalEntry(
                        entry_id=f"k8:{view.tick}:{cpr_id}:peer_fine:{intent.intent_id}",
                        asset=cash_asset,
                        legs=(
                            JournalLeg(account=target, delta=-fine),
                            JournalLeg(account=commons_pool_acct, delta=fine),
                        ),
                        memo=f"cpr_peer_sanction:{intent.agent_id}->{target}",
                        institution_id=self.KERNEL_ID,
                    )
                )
            outcomes_by_id[intent.intent_id] = Outcome(
                intent_id=intent.intent_id,
                agent_id=intent.agent_id,
                status="SANCTION_APPLIED",
                filled_qty=fine,
                details={"cpr_id": cpr_id, "target_agent_id": target, "fine": fine},
            )

        rem_stock = max(0, stock) - total_harvested
        regen = (rem_stock * regen_rate_bp) // 10_000
        next_stock = min(carrying_capacity, rem_stock + regen)

        mutations = (
            Mutation(
                op="Patch",
                target_kind="public",
                target_id=cpr_id,
                field=f"cpr_stock:{cpr_id}",
                value=next_stock,
                metadata={
                    "prev_stock": stock,
                    "total_harvested": total_harvested,
                    "regen": regen,
                },
            ),
        )

        outcomes = tuple(
            outcomes_by_id[i.intent_id]
            if i.intent_id in outcomes_by_id
            else Outcome(
                intent_id=i.intent_id,
                agent_id=i.agent_id,
                status="REJECTED",
                filled_qty=0,
                details={"reason": rejected[i.intent_id][1]},
            )
            for i in ordered
        )

        stock_ok = 0 <= total_harvested <= max(0, stock) and 0 <= next_stock <= carrying_capacity
        postings_ok = all(sum(leg.delta for leg in e.legs) == 0 for e in postings)

        checks: list[str] = []
        if stock_ok:
            checks.append("cpr_stock_non_negative_and_bounded")
        if postings_ok:
            checks.append("all_cpr_postings_zero_sum")
        if len(outcomes) == len(intents):
            checks.append("every_intent_has_outcome")

        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=stock_ok and postings_ok and (len(outcomes) == len(intents)),
            summary={
                "mode": "cpr_harvest_sanction",
                "cpr_id": cpr_id,
                "prev_stock": stock,
                "total_harvested": total_harvested,
                "regen": regen,
                "next_stock": next_stock,
                "violators_fined": violators_fined,
                "total_fines": total_fines,
            },
            checks=tuple(checks),
        )
        facts = (
            Fact(
                fact_id=f"k8:{view.tick}:{cpr_id}:cpr_step",
                schema="flow.cpr.harvest_sanction",
                payload=dict(cert.summary),
                logical_time=(view.tick, 0, 0),
            ),
        )
        return ResolutionPlan(
            outcomes=outcomes,
            mutations=mutations,
            postings=tuple(postings),
            events=(),
            facts=facts,
            certificate=cert,
        )

    def _resolve_capacitated_flow(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        """Capacitated network edge flow aggregation with exact Hamilton edge rationing."""
        flow_asset = str(params.get("flow_asset", "flow_unit"))
        emit_ledger = bool(params.get("emit_ledger", False))
        edge_caps_raw = params.get("edge_capacities", {})
        edge_caps: dict[str, int] = {
            str(eid): assert_int(cap, f"edge_capacities[{eid}]")
            for eid, cap in edge_caps_raw.items()
        }

        ordered = sorted(intents, key=lambda x: x.intent_id)
        by_edge: dict[str, list[tuple[Intent, int, int, str, str]]] = defaultdict(list)
        rejected: dict[str, str] = {}

        for intent in ordered:
            p = intent.payload
            src = str(p.get("src", intent.agent_id))
            dst = str(p.get("dst", ""))
            edge_id = str(p.get("edge_id", f"{src}->{dst}"))
            qty = p.get("flow_qty", p.get("qty"))
            weight = p.get("weight", 1)
            if type(qty) is not int or qty <= 0 or type(weight) is not int or weight <= 0:
                rejected[intent.intent_id] = "invalid_flow_qty_or_weight"
                continue
            by_edge[edge_id].append((intent, qty, weight, src, dst))

        alloc_by_intent: dict[str, int] = {}
        edge_usage: dict[str, int] = {}
        postings: list[JournalEntry] = []

        for edge_id in sorted(by_edge.keys()):
            reqs = by_edge[edge_id]
            cap = edge_caps.get(edge_id, resources.budget(edge_id) or 0)
            sub = hamilton_allocate(
                max(0, cap),
                [(i.intent_id, w, q) for i, q, w, _, _ in reqs],
                rng,
                "k8_cap_flow",
                view.tick,
                edge_id,
            )
            used = 0
            for i, _, _, src, dst in reqs:
                g = sub.get(i.intent_id, 0)
                alloc_by_intent[i.intent_id] = g
                used += g
                if emit_ledger and g > 0 and dst and src != dst:
                    postings.append(
                        JournalEntry(
                            entry_id=f"k8:{view.tick}:flow:{i.intent_id}",
                            asset=flow_asset,
                            legs=(
                                JournalLeg(account=src, delta=-g),
                                JournalLeg(account=dst, delta=g),
                            ),
                            memo=f"capacitated_flow:{edge_id}",
                            institution_id=self.KERNEL_ID,
                        )
                    )
            edge_usage[edge_id] = used

        outcomes: list[Outcome] = []
        for intent in ordered:
            cid = intent.intent_id
            if cid in rejected:
                outcomes.append(
                    Outcome(
                        intent_id=cid,
                        agent_id=intent.agent_id,
                        status="REJECTED",
                        filled_qty=0,
                        details={"reason": rejected[cid]},
                    )
                )
            else:
                req_qty = int(intent.payload.get("flow_qty", intent.payload.get("qty", 0)))
                g = alloc_by_intent.get(cid, 0)
                st = "ALLOCATED" if g == req_qty else ("PARTIAL_FLOW" if g > 0 else "DEFERRED_NO_CAPACITY")
                outcomes.append(
                    Outcome(
                        intent_id=cid,
                        agent_id=intent.agent_id,
                        status=st,
                        filled_qty=g,
                        details={"requested_qty": req_qty, "allocated_qty": g},
                    )
                )

        mutations = tuple(
            Mutation(
                op="Patch",
                target_kind="public",
                target_id=edge_id,
                field=f"edge_flow:{edge_id}",
                value=used,
            )
            for edge_id, used in sorted(edge_usage.items())
        )

        caps_ok = all(
            used <= max(0, edge_caps.get(eid, resources.budget(eid) or 0))
            for eid, used in edge_usage.items()
        )
        postings_ok = all(sum(leg.delta for leg in e.legs) == 0 for e in postings)

        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=caps_ok and postings_ok and (len(outcomes) == len(intents)),
            summary={
                "mode": "capacitated_flow",
                "edges_processed": len(edge_usage),
                "total_flow": sum(edge_usage.values()),
                "edge_usage": edge_usage,
            },
            checks=(
                "edge_capacities_respected",
                "all_flow_postings_zero_sum",
                "every_intent_has_outcome",
            ),
        )
        facts = (
            Fact(
                fact_id=f"k8:{view.tick}:capacitated_flow",
                schema="flow.capacitated.resolved",
                payload=dict(cert.summary),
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

    def _resolve_opinion_bounded_confidence(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        """General Deffuant-Weisbuch (2000) & Hegselmann-Krause (2002) bounded-confidence opinion dynamics."""
        del resources
        opinion_field = str(params.get("opinion_field", "opinion_bp"))
        min_opinion_bp = assert_int(params.get("min_opinion_bp", 0), "min_opinion_bp")
        max_opinion_bp = assert_int(params.get("max_opinion_bp", 10_000), "max_opinion_bp")
        if min_opinion_bp >= max_opinion_bp:
            raise ValueError(
                f"min_opinion_bp ({min_opinion_bp}) must be < max_opinion_bp ({max_opinion_bp})"
            )
        epsilon_bp = assert_int(params.get("epsilon_bp", 2000), "epsilon_bp")
        mu_bp = assert_int(params.get("mu_bp", 5000), "mu_bp")
        if epsilon_bp < 0:
            raise ValueError(f"epsilon_bp must be >= 0, got {epsilon_bp}")
        if mu_bp < 0 or mu_bp > 10_000:
            raise ValueError(f"mu_bp must be in [0, 10000], got {mu_bp}")

        interaction_mode = str(params.get("interaction_mode", "dw_pairwise")).lower()
        if interaction_mode not in ("hk_mean", "dw_pairwise"):
            raise ValueError(
                f"Unsupported interaction_mode: {interaction_mode!r}. Expected 'hk_mean' or 'dw_pairwise'"
            )
        symmetric = bool(params.get("symmetric", True))
        rounds_per_tick = assert_int(params.get("rounds_per_tick", 1), "rounds_per_tick")
        if rounds_per_tick < 1:
            raise ValueError(f"rounds_per_tick must be >= 1, got {rounds_per_tick}")

        raw_layer_name = params.get("layer_id", params.get("graph_layer"))
        layer_id = raw_layer_name if isinstance(raw_layer_name, str) else ""
        raw_layers = params.get("layers")
        explicit_layers: list[str] = []
        if layer_id and layer_id != "__all_to_all__":
            explicit_layers.append(layer_id)
        elif raw_layers is not None:
            if isinstance(raw_layers, str):
                if raw_layers and raw_layers != "__all_to_all__":
                    explicit_layers.append(raw_layers)
            elif isinstance(raw_layers, Sequence) and not isinstance(raw_layers, (str, bytes)):
                for item in raw_layers:
                    lid_s = str(item)
                    if lid_s and lid_s != "__all_to_all__" and lid_s not in explicit_layers:
                        explicit_layers.append(lid_s)
                if not explicit_layers and len(raw_layers) == 0:
                    raise ValueError(
                        "opinion_bounded_confidence received empty explicit 'layers' configuration"
                    )
            else:
                raise ValueError(
                    f"opinion_bounded_confidence 'layers' must be a list of layer ids, got {type(raw_layers).__name__}"
                )

        # Resolve FrozenGraphView(s) from view.extra["graph_views"] (fail-closed on missing explicit layers).
        resolved_gvs: list[Any] = []
        graph_views = view.extra.get("graph_views")
        if explicit_layers:
            if not isinstance(graph_views, Mapping):
                raise ValueError(
                    f"opinion_bounded_confidence requires graph layer(s) {explicit_layers!r}, "
                    f"but no graph_views were provided"
                )
            missing_layers = [lid for lid in explicit_layers if lid not in graph_views]
            if missing_layers:
                raise ValueError(
                    f"opinion_bounded_confidence graph layer(s) {missing_layers!r} not found in "
                    f"available graph_views {sorted(graph_views.keys())!r}"
                )
            for lid in explicit_layers:
                gv_item = graph_views[lid]
                if hasattr(gv_item, "frozen_view"):
                    gv_item = gv_item.frozen_view()
                if not hasattr(gv_item, "neighbors"):
                    raise ValueError(
                        f"opinion_bounded_confidence graph layer '{lid}' does not expose neighbors()"
                    )
                resolved_gvs.append(gv_item)
            if not layer_id:
                layer_id = explicit_layers[0]
        elif isinstance(graph_views, Mapping) and len(graph_views) == 1 and layer_id != "__all_to_all__":
            gv_only = next(iter(graph_views.values()))
            if hasattr(gv_only, "frozen_view"):
                gv_only = gv_only.frozen_view()
            if hasattr(gv_only, "neighbors"):
                resolved_gvs.append(gv_only)

        def _clamp(val: int) -> int:
            if val < min_opinion_bp:
                return min_opinion_bp
            if val > max_opinion_bp:
                return max_opinion_bp
            return val

        def _round_div(num: int, den: int) -> int:
            if num >= 0:
                return (2 * num + den) // (2 * den)
            return -((2 * (-num) + den) // (2 * den))

        # Collect participating agents with immutable S_t opinion snapshot.
        midpoint = (min_opinion_bp + max_opinion_bp) // 2
        x_t: dict[str, int] = {}
        has_field_agents = [
            str(aid)
            for aid, attrs in view.agent_attrs.items()
            if isinstance(attrs, Mapping) and opinion_field in attrs and type(attrs[opinion_field]) is int
        ]
        if has_field_agents:
            for aid in sorted(has_field_agents):
                x_t[aid] = _clamp(int(view.agent_attrs[aid][opinion_field]))
        else:
            candidate_nodes: set[str] = {str(aid) for aid in view.agent_attrs.keys()}
            for gv_item in resolved_gvs:
                if hasattr(gv_item, "node_ids"):
                    candidate_nodes.update(str(u) for u in gv_item.node_ids())
            for aid in sorted(candidate_nodes):
                attrs = view.agent_attrs.get(aid, {})
                raw_v = attrs.get(opinion_field, midpoint) if isinstance(attrs, Mapping) else midpoint
                x_t[aid] = _clamp(raw_v if type(raw_v) is int else midpoint)

        ordered_intents = sorted(intents, key=lambda x: x.intent_id)
        for intent in ordered_intents:
            raw_v = intent.payload.get(opinion_field)
            if type(raw_v) is int and intent.agent_id not in x_t:
                x_t[intent.agent_id] = _clamp(raw_v)

        nodes = sorted(x_t.keys())
        node_set = set(nodes)

        # Build adjacency lists if a graph view or explicit adjacency is available.
        use_graph = False
        nbrs_of: dict[str, tuple[str, ...]] = {}
        raw_in = params.get("in_edges", view.extra.get("in_edges"))
        if isinstance(raw_in, Mapping):
            use_graph = True
            for u in nodes:
                nbrs_u: list[str] = []
                for entry in raw_in.get(u, ()):
                    v = str(entry[0]) if isinstance(entry, (tuple, list)) and len(entry) >= 1 else str(entry)
                    if v in node_set and v != u:
                        nbrs_u.append(v)
                nbrs_of[u] = tuple(sorted(set(nbrs_u)))
        elif resolved_gvs:
            use_graph = True
            for u in nodes:
                if len(resolved_gvs) == 1:
                    gv0 = resolved_gvs[0]
                    if hasattr(gv0, "has_node") and not gv0.has_node(u):
                        nbrs_of[u] = ()
                    else:
                        nbrs_of[u] = tuple(v for v in gv0.neighbors(u) if v in node_set and v != u)
                else:
                    merged_nbrs: set[str] = set()
                    for gv_item in resolved_gvs:
                        if not hasattr(gv_item, "has_node") or gv_item.has_node(u):
                            for v in gv_item.neighbors(u):
                                if v in node_set and v != u:
                                    merged_nbrs.add(v)
                    nbrs_of[u] = tuple(sorted(merged_nbrs))

        def _eps_of(u: str) -> int:
            attrs = view.agent_attrs.get(u, {})
            if isinstance(attrs, Mapping):
                raw_e = attrs.get("epsilon_bp")
                if type(raw_e) is int and raw_e >= 0:
                    return raw_e
            return epsilon_bp

        x_next: dict[str, int] = dict(x_t)
        interactions_executed = 0

        if interaction_mode == "hk_mean":
            # Synchronous double-buffered Hegselmann-Krause update: reads ONLY immutable x_t!
            for u in nodes:
                xu = x_t[u]
                eps_u = _eps_of(u)
                cand_nbrs = nbrs_of[u] if use_graph else nodes
                conf_sum = xu
                conf_cnt = 1
                for v in cand_nbrs:
                    if v == u:
                        continue
                    if abs(x_t[v] - xu) <= eps_u:
                        conf_sum += x_t[v]
                        conf_cnt += 1
                if conf_cnt > 1:
                    interactions_executed += 1
                mean_conf = _round_div(conf_sum, conf_cnt)
                diff = mean_conf - xu
                step = (abs(diff) * mu_bp) // 10_000
                delta = step if diff >= 0 else -step
                x_next[u] = _clamp(xu + delta)
        else:
            # Deterministic Deffuant-Weisbuch pairwise matching via AddressedRNG.
            x_cur = dict(x_t)
            for r_idx in range(rounds_per_tick):
                x_round_next = dict(x_cur)
                shuffled = sorted(
                    nodes,
                    key=lambda u: (rng.u64("k8_dw_order", view.tick, r_idx, layer_id, u), u),
                )
                if not use_graph:
                    # O(N) disjoint random pairing across the whole population.
                    for idx in range(0, len(shuffled) - 1, 2):
                        u = shuffled[idx]
                        v = shuffled[idx + 1]
                        diff = x_cur[v] - x_cur[u]
                        eps_u = _eps_of(u)
                        eps_v = _eps_of(v)
                        if symmetric:
                            if abs(diff) <= min(eps_u, eps_v):
                                step = (abs(diff) * mu_bp) // 10_000
                                delta = step if diff >= 0 else -step
                                x_round_next[u] = _clamp(x_cur[u] + delta)
                                x_round_next[v] = _clamp(x_cur[v] - delta)
                                interactions_executed += 1
                        else:
                            if abs(diff) <= eps_u:
                                step = (abs(diff) * mu_bp) // 10_000
                                delta = step if diff >= 0 else -step
                                x_round_next[u] = _clamp(x_cur[u] + delta)
                                interactions_executed += 1
                else:
                    paired: set[str] = set()
                    for u in shuffled:
                        if u in paired:
                            continue
                        avail = [v for v in nbrs_of[u] if v not in paired]
                        if not avail:
                            continue
                        pick_idx = rng.randint(
                            "k8_dw_pick", 0, len(avail), view.tick, r_idx, layer_id, u
                        )
                        v = avail[pick_idx]
                        paired.add(u)
                        if symmetric:
                            paired.add(v)
                        diff = x_cur[v] - x_cur[u]
                        eps_u = _eps_of(u)
                        eps_v = _eps_of(v)
                        if symmetric:
                            if abs(diff) <= min(eps_u, eps_v):
                                step = (abs(diff) * mu_bp) // 10_000
                                delta = step if diff >= 0 else -step
                                x_round_next[u] = _clamp(x_cur[u] + delta)
                                x_round_next[v] = _clamp(x_cur[v] - delta)
                                interactions_executed += 1
                        else:
                            if abs(diff) <= eps_u:
                                step = (abs(diff) * mu_bp) // 10_000
                                delta = step if diff >= 0 else -step
                                x_round_next[u] = _clamp(x_cur[u] + delta)
                                interactions_executed += 1
                x_cur = x_round_next
            x_next = x_cur

        # Compute exact integer population telemetry on x_next.
        n_nodes = len(nodes)
        vals = [x_next[u] for u in nodes]
        if n_nodes > 0:
            opinion_mean_bp = _round_div(sum(vals), n_nodes)
            var_num = sum((v - opinion_mean_bp) ** 2 for v in vals)
            opinion_std_bp = math.isqrt(var_num // n_nodes)
            sorted_vals = sorted(vals)
            gap_thresh = max(500, epsilon_bp // 2)
            opinion_cluster_count = 1
            for i in range(1, n_nodes):
                if sorted_vals[i] - sorted_vals[i - 1] > gap_thresh:
                    opinion_cluster_count += 1
        else:
            opinion_mean_bp = midpoint
            opinion_std_bp = 0
            opinion_cluster_count = 0

        mutations_list: list[Mutation] = []
        updated_nodes = 0
        for u in nodes:
            if x_next[u] != x_t[u]:
                updated_nodes += 1
                mutations_list.append(
                    Mutation(
                        op="Patch",
                        target_kind="agent",
                        target_id=u,
                        field=opinion_field,
                        value=x_next[u],
                    )
                )

        mutations_list.extend(
            (
                Mutation(
                    op="Patch",
                    target_kind="public",
                    target_id="opinion",
                    field="opinion_mean_bp",
                    value=opinion_mean_bp,
                ),
                Mutation(
                    op="Patch",
                    target_kind="public",
                    target_id="opinion",
                    field="opinion_std_bp",
                    value=opinion_std_bp,
                ),
                Mutation(
                    op="Patch",
                    target_kind="public",
                    target_id="opinion",
                    field="opinion_cluster_count",
                    value=opinion_cluster_count,
                ),
            )
        )

        outcomes = tuple(
            Outcome(
                intent_id=intent.intent_id,
                agent_id=intent.agent_id,
                status="UPDATED"
                if intent.agent_id in x_t and x_next[intent.agent_id] != x_t[intent.agent_id]
                else "UNCHANGED",
                filled_qty=1
                if intent.agent_id in x_t and x_next[intent.agent_id] != x_t[intent.agent_id]
                else 0,
                details={
                    "mode": "opinion_bounded_confidence",
                    "interaction_mode": interaction_mode,
                    "opinion_before_bp": x_t.get(intent.agent_id),
                    "opinion_after_bp": x_next.get(intent.agent_id),
                },
            )
            for intent in ordered_intents
        )

        bounds_ok = all(min_opinion_bp <= x_next[u] <= max_opinion_bp for u in nodes)
        summary = {
            "mode": "opinion_bounded_confidence",
            "interaction_mode": interaction_mode,
            "layer_id": layer_id,
            "total_nodes": n_nodes,
            "updated_nodes": updated_nodes,
            "interactions_executed": interactions_executed,
            "epsilon_bp": epsilon_bp,
            "mu_bp": mu_bp,
            "opinion_mean_bp": opinion_mean_bp,
            "opinion_std_bp": opinion_std_bp,
            "opinion_cluster_count": opinion_cluster_count,
        }
        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=bounds_ok and (len(outcomes) == len(intents)),
            summary=summary,
            checks=(
                "double_buffered_sync_no_raw_hazard",
                "opinion_bounds_verified",
                "every_intent_has_outcome",
            ),
        )
        facts = (
            Fact(
                fact_id=f"k8:{view.tick}:opinion_bounded_confidence",
                schema="flow.opinion_bounded_confidence.step",
                payload=dict(summary),
                logical_time=(view.tick, 0, 0),
            ),
        )
        return ResolutionPlan(
            outcomes=outcomes,
            mutations=tuple(mutations_list),
            postings=(),
            events=(),
            facts=facts,
            certificate=cert,
        )
