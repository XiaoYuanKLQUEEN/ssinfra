"""K10: Intertemporal Protocol Finite-State Machine Kernel (`std.protocol.bargain@1`).

Explicit ordered multi-tick protocol state machine supporting 3 canonical
institutional modes on a single auditable FSM:
1. `ultimatum`: 1-round proposer offer -> responder ACCEPT / REJECT -> exact integer
   payout from pot/source (or 0 on rejection).
2. `bilateral_bargain`: multi-round alternating OFFER / COUNTEROFFER / ACCEPT /
   WALK_AWAY / REJECT / CANCEL with `deadline_tick` expiration and outside-option
   settlement (Rubinstein-style alternating offers).
3. `escrow_contract`: platform/e-commerce order lifecycle
   (`CREATE_ESCROW` locks buyer cash into `@escrow` -> `CONFIRM` releases to seller,
   or `DISPUTE` -> `ARBITRATE_REFUND` / `ARBITRATE_RELEASE` / `ARBITRATE_SPLIT`).

Design guarantees:
- `StalenessClass.EXPLICIT_ORDER`, `permutation_invariant=False` (strictly ordered
  by `(logical_time, logical_seq, intent_id)`).
- Enforces participant authorization, arbitrator authority, turn order, strict
  version monotonicity, and double-settlement prevention.
- Exact integer double-entry conservation (`sum(leg.delta) == 0`) with live
  within-tick balance tracking.
- Persists minimal canonical protocol state in `public_state[f"protocol_states:{inst_id}"]`.

References:
- Güth, Schmittberger & Schwarze (1982), *An experimental analysis of ultimatum bargaining*, JEBO.
- Rubinstein (1982), *Perfect Equilibrium in a Bargaining Model*, Econometrica.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping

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
    ScheduledEvent,
    StalenessClass,
)

__all__ = [
    "ProtocolFSMKernel",
    "ProtocolState",
    "TERMINAL_STATES",
    "VALID_MODES",
]

VALID_MODES: frozenset[str] = frozenset({"ultimatum", "bilateral_bargain", "escrow_contract"})

TERMINAL_STATES: frozenset[str] = frozenset(
    {"SETTLED", "REJECTED", "EXPIRED", "CANCELLED", "ARBITRATED", "REFUNDED"}
)


def _thaw_dict(obj: Any) -> dict[str, Any]:
    if not isinstance(obj, Mapping):
        return {}
    out: dict[str, Any] = {}
    for k, v in obj.items():
        if isinstance(v, Mapping):
            out[str(k)] = _thaw_dict(v)
        elif isinstance(v, (list, tuple)):
            out[str(k)] = list(v)
        else:
            out[str(k)] = v
    return out


@dataclass
class ProtocolState:
    """Minimal persistent state record for a single negotiation or escrow contract."""

    negotiation_id: str
    protocol_mode: str
    participants: tuple[str, ...]
    proposer: str
    responder: str
    current_turn: str | None
    round: int
    max_rounds: int
    outstanding_offer: dict[str, int] | None
    pot_size: int
    pot_account: str
    deadline_tick: int | None
    outside_options: dict[str, int]
    escrow_amount: int
    escrow_account: str
    status: str
    version: int
    settled: bool = False
    arbitrator: str | None = None
    created_tick: int = 0
    updated_tick: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "negotiation_id": self.negotiation_id,
            "protocol_mode": self.protocol_mode,
            "participants": list(self.participants),
            "proposer": self.proposer,
            "responder": self.responder,
            "arbitrator": self.arbitrator,
            "current_turn": self.current_turn,
            "round": self.round,
            "max_rounds": self.max_rounds,
            "outstanding_offer": dict(self.outstanding_offer) if self.outstanding_offer is not None else None,
            "pot_size": self.pot_size,
            "pot_account": self.pot_account,
            "deadline_tick": self.deadline_tick,
            "outside_options": {str(k): int(v) for k, v in sorted(self.outside_options.items())},
            "escrow_amount": self.escrow_amount,
            "escrow_account": self.escrow_account,
            "status": self.status,
            "settled": self.settled,
            "version": self.version,
            "created_tick": self.created_tick,
            "updated_tick": self.updated_tick,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ProtocolState:
        raw_offer = raw.get("outstanding_offer")
        offer_dict: dict[str, int] | None = None
        if isinstance(raw_offer, Mapping):
            offer_dict = {str(k): assert_int(v, f"offer[{k!r}]") for k, v in raw_offer.items()}
        raw_outside = raw.get("outside_options", {})
        outside_dict: dict[str, int] = {}
        if isinstance(raw_outside, Mapping):
            for k, v in raw_outside.items():
                outside_dict[str(k)] = assert_int(v, f"outside_options[{k!r}]")
        raw_deadline = raw.get("deadline_tick")
        deadline_tick = None if raw_deadline is None else assert_int(raw_deadline, "deadline_tick")
        raw_arb = raw.get("arbitrator")
        return cls(
            negotiation_id=str(raw["negotiation_id"]),
            protocol_mode=str(raw.get("protocol_mode", "bilateral_bargain")),
            participants=tuple(str(p) for p in raw.get("participants", ())),
            proposer=str(raw["proposer"]),
            responder=str(raw["responder"]),
            arbitrator=str(raw_arb) if raw_arb else None,
            current_turn=str(raw["current_turn"]) if raw.get("current_turn") is not None else None,
            round=assert_int(raw.get("round", 0), "round"),
            max_rounds=assert_int(raw.get("max_rounds", 10), "max_rounds"),
            outstanding_offer=offer_dict,
            pot_size=assert_int(raw.get("pot_size", 0), "pot_size"),
            pot_account=str(raw.get("pot_account", "@pot")),
            deadline_tick=deadline_tick,
            outside_options=outside_dict,
            escrow_amount=assert_int(raw.get("escrow_amount", 0), "escrow_amount"),
            escrow_account=str(raw.get("escrow_account", "@escrow")),
            status=str(raw.get("status", "OPEN")),
            settled=bool(raw.get("settled", False)),
            version=assert_int(raw.get("version", 1), "version"),
            created_tick=assert_int(raw.get("created_tick", 0), "created_tick"),
            updated_tick=assert_int(raw.get("updated_tick", 0), "updated_tick"),
        )


def _normalize_legs(deltas: Mapping[str, int]) -> tuple[JournalLeg, ...]:
    """Build canonical sorted non-zero JournalLegs enforcing exact zero-sum."""
    legs = tuple(
        JournalLeg(account=acct, delta=delta)
        for acct, delta in sorted(deltas.items())
        if delta != 0
    )
    return legs


class ProtocolFSMKernel:
    """K10: Intertemporal Protocol Finite-State Machine Kernel (`std.protocol.bargain@1`)."""

    KERNEL_ID = "std.protocol.bargain@1"

    def properties(self) -> KernelProperties:
        return KernelProperties(
            kernel_id=self.KERNEL_ID,
            input_semantics="ordered_sequence",
            deterministic=True,
            permutation_invariant=False,
            partitionable_by=("negotiation_id",),
            resource_scope=("ledger.cash", "protocol.state"),
            staleness_class=StalenessClass.EXPLICIT_ORDER,
            complexity="O(M log M + N_active)",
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
        del rng  # Deterministic ordered FSM requires no randomness.

        inst_id = str(params.get("institution_id", params.get("protocol_id", "default")))
        default_mode = str(params.get("protocol_mode", params.get("mode", "bilateral_bargain"))).lower()
        if default_mode not in VALID_MODES:
            raise ValueError(f"Unsupported protocol_mode: {default_mode!r}")

        cash_asset = str(params.get("cash_asset", "cash"))
        default_pot_account = str(params.get("pot_account", "@pot"))
        default_escrow_account = str(params.get("escrow_account", "@escrow"))
        default_arbitrator = str(
            params.get("arbitrator", params.get("default_arbitrator", "@arbitrator"))
        )
        raw_auth_pots = params.get("authorized_pot_accounts")
        authorized_pot_accounts: frozenset[str] = (
            frozenset(str(a) for a in raw_auth_pots)
            if raw_auth_pots is not None
            else frozenset({default_pot_account})
        )
        raw_auth_escrows = params.get("authorized_escrow_accounts")
        authorized_escrow_accounts: frozenset[str] = (
            frozenset(str(a) for a in raw_auth_escrows)
            if raw_auth_escrows is not None
            else frozenset({default_escrow_account})
        )
        raw_auth_arbs = params.get("authorized_arbitrators")
        authorized_arbitrators: frozenset[str] = (
            frozenset(str(a) for a in raw_auth_arbs)
            if raw_auth_arbs is not None
            else frozenset({default_arbitrator})
        )
        default_max_rounds = assert_int(
            params.get("max_rounds", 1 if default_mode == "ultimatum" else 10),
            "max_rounds",
        )
        if default_max_rounds < 1:
            raise ValueError(f"max_rounds must be >= 1, got {default_max_rounds}")
        auto_settle = bool(params.get("auto_settle", True))
        enforce_balances = bool(params.get("enforce_balances", True))
        allow_buyer_cancel = bool(params.get("allow_buyer_cancel", False))
        has_explicit_escrow_expiry = "escrow_expiry_policy" in params and params["escrow_expiry_policy"] is not None
        escrow_expiry_policy = str(params.get("escrow_expiry_policy", "refund_buyer")).lower()
        if escrow_expiry_policy not in ("refund", "refund_buyer", "release", "release_seller"):
            raise ValueError(f"Unsupported escrow_expiry_policy: {escrow_expiry_policy!r}")
        dispute_expiry_policy = str(params.get("dispute_expiry_policy", "refund_buyer")).lower()
        if dispute_expiry_policy not in ("refund_buyer", "release_seller", "extend_arbitration"):
            raise ValueError(f"Unsupported dispute_expiry_policy: {dispute_expiry_policy!r}")
        dispute_extension_ticks = assert_int(
            params.get("dispute_extension_ticks", 5), "dispute_extension_ticks"
        )
        if dispute_extension_ticks < 1:
            raise ValueError(f"dispute_extension_ticks must be >= 1, got {dispute_extension_ticks}")

        allow_payload_outside_options = bool(params.get("allow_payload_outside_options", False))
        raw_max_out = params.get("max_outside_option_total")
        max_outside_option_total: int | None = None
        if raw_max_out is not None:
            max_outside_option_total = assert_int(raw_max_out, "max_outside_option_total")
            if max_outside_option_total < 0:
                raise ValueError(f"max_outside_option_total must be >= 0, got {max_outside_option_total}")
        default_outside_options_cfg: dict[str, int] = {}
        raw_def_out = params.get("default_outside_options")
        if isinstance(raw_def_out, Mapping):
            for k, v in raw_def_out.items():
                amt = assert_int(v, f"default_outside_options[{k}]")
                if amt < 0:
                    raise ValueError(f"default_outside_options[{k}] must be >= 0, got {amt}")
                default_outside_options_cfg[str(k)] = amt

        state_key = f"protocol_states:{inst_id}"
        raw_states = view.public_state.get(state_key)
        if raw_states is None:
            raw_states = view.extra.get(state_key)
        if raw_states is None:
            raw_states = params.get("initial_states")

        states: dict[str, ProtocolState] = {}
        initial_versions: dict[str, int] = {}
        if isinstance(raw_states, Mapping):
            for neg_id, entry in sorted(raw_states.items()):
                if isinstance(entry, Mapping):
                    ps = ProtocolState.from_dict(entry)
                    states[str(neg_id)] = ps
                    initial_versions[str(neg_id)] = ps.version

        # Live cash balance tracker for within-tick conservation & non-negative enforcement.
        live_cash: dict[str, int] = {}

        def _get_cash(acct: str) -> int:
            if acct not in live_cash:
                bal = view.balance_of(acct, cash_asset, 0)
                b_pair = resources.budget(f"{acct}:{cash_asset}")
                b_acct = resources.budget(acct)
                if b_pair is not None:
                    bal = min(bal, b_pair)
                if b_acct is not None:
                    bal = min(bal, b_acct)
                live_cash[acct] = bal
            return live_cash[acct]

        postings: list[JournalEntry] = []
        facts: list[Fact] = []
        events: list[ScheduledEvent] = []
        outcomes: list[Outcome] = []

        cash_deltas_total: dict[str, int] = defaultdict(int)
        posting_seq = 0
        fact_seq = 0
        no_double_settlement_ok = True
        escrow_conservation_ok = True

        def _emit_posting(entry_tag: str, memo: str, raw_deltas: Mapping[str, int]) -> bool:
            nonlocal posting_seq
            if not resources.allows_asset(cash_asset):
                return False
            # Aggregate net deltas per account.
            net: dict[str, int] = defaultdict(int)
            for acct, delta in raw_deltas.items():
                assert_int(delta, f"posting_delta[{acct}]")
                net[acct] += delta
            if sum(net.values()) != 0:
                return False
            legs = _normalize_legs(net)
            if not legs:
                return True
            if enforce_balances:
                for leg in legs:
                    if leg.delta < 0 and _get_cash(leg.account) < -leg.delta:
                        return False
            for leg in legs:
                live_cash[leg.account] = _get_cash(leg.account) + leg.delta
                cash_deltas_total[leg.account] += leg.delta
            posting_seq += 1
            postings.append(
                JournalEntry(
                    entry_id=f"k10:{view.tick}:{inst_id}:{entry_tag}:{posting_seq}",
                    asset=cash_asset,
                    legs=legs,
                    memo=memo,
                    institution_id=self.KERNEL_ID,
                )
            )
            return True

        def _emit_fact(schema: str, neg_id: str, payload: dict[str, Any], lt: tuple[int, int, int]) -> None:
            nonlocal fact_seq
            fact_seq += 1
            facts.append(
                Fact(
                    fact_id=f"k10:{view.tick}:{inst_id}:{neg_id}:{fact_seq}",
                    schema=schema,
                    payload=payload,
                    logical_time=lt,
                )
            )

        def _parse_and_authorize_outside_options(
            raw_outside: Any,
            participants: tuple[str, ...],
            pot_size: int,
        ) -> tuple[dict[str, int] | None, str | None, str]:
            """Validate and authorize outside_options strictly against institution config & pot cap."""
            has_payload_outside = raw_outside is not None and raw_outside != {}
            if has_payload_outside:
                if not allow_payload_outside_options:
                    return None, "unauthorized_outside_options", "REJECTED_UNAUTHORIZED"
                if not isinstance(raw_outside, Mapping):
                    return None, "invalid_outside_options", "REJECTED"
                source_map: Mapping[str, Any] = raw_outside
            else:
                source_map = {
                    p: default_outside_options_cfg[p]
                    for p in participants
                    if p in default_outside_options_cfg
                }

            parsed: dict[str, int] = {}
            total_out = 0
            participant_set = set(participants)
            for k, v in source_map.items():
                acct = str(k)
                if type(v) is not int or v < 0:
                    return None, "invalid_outside_options", "REJECTED"
                if acct not in participant_set:
                    return None, "unauthorized_outside_option_beneficiary", "REJECTED_UNAUTHORIZED"
                parsed[acct] = v
                total_out += v

            cap = pot_size if max_outside_option_total is None else min(pot_size, max_outside_option_total)
            if total_out > cap:
                return None, "outside_options_exceed_authorized_cap", "REJECTED_UNAUTHORIZED"
            return parsed, None, "ACCEPTED"

        def _settle_outside_options(neg: ProtocolState, reason_tag: str, lt: tuple[int, int, int]) -> bool:
            if neg.settled:
                return False
            if not neg.outside_options:
                neg.settled = True
                return True
            if neg.pot_account not in authorized_pot_accounts:
                return False
            participant_set = set(neg.participants)
            deltas: dict[str, int] = defaultdict(int)
            total_out = 0
            for acct, amt in sorted(neg.outside_options.items()):
                if type(amt) is not int or amt < 0 or acct not in participant_set:
                    return False
                if amt > 0:
                    deltas[acct] += amt
                    total_out += amt
            cap = neg.pot_size if max_outside_option_total is None else min(neg.pot_size, max_outside_option_total)
            if total_out > cap:
                return False
            if total_out > 0:
                deltas[neg.pot_account] -= total_out
                if not _emit_posting(
                    f"{neg.negotiation_id}:{reason_tag}",
                    f"protocol:{reason_tag}:{neg.negotiation_id}",
                    deltas,
                ):
                    return False
            neg.settled = True
            return True

        def _settle_offer(neg: ProtocolState, lt: tuple[int, int, int]) -> tuple[bool, str]:
            nonlocal no_double_settlement_ok
            if neg.settled:
                no_double_settlement_ok = False
                return False, "already_settled"
            if neg.outstanding_offer is None:
                return False, "no_outstanding_offer"
            offer = neg.outstanding_offer
            deltas: dict[str, int] = defaultdict(int)
            if "proposer_share" in offer and "responder_share" in offer:
                p_share = offer["proposer_share"]
                r_share = offer["responder_share"]
                total = p_share + r_share
                if p_share < 0 or r_share < 0 or total != neg.pot_size:
                    return False, "invalid_offer_split"
                if total > 0:
                    deltas[neg.pot_account] -= total
                    if p_share > 0:
                        deltas[neg.proposer] += p_share
                    if r_share > 0:
                        deltas[neg.responder] += r_share
            elif "amount" in offer:
                amt = offer["amount"]
                if amt < 0:
                    return False, "invalid_offer_amount"
                if amt > 0:
                    deltas[neg.proposer] -= amt
                    deltas[neg.responder] += amt
            else:
                return False, "malformed_offer"

            if not _emit_posting(
                f"{neg.negotiation_id}:settle",
                f"protocol:settle:{neg.negotiation_id}",
                deltas,
            ):
                return False, "insufficient_funds"

            neg.settled = True
            return True, "ok"

        def _parse_offer(
            payload: Mapping[str, Any],
            neg: ProtocolState,
        ) -> tuple[dict[str, int] | None, str | None]:
            if "proposer_share" in payload or "responder_share" in payload:
                raw_p = payload.get("proposer_share")
                raw_r = payload.get("responder_share")
                if raw_p is None and type(raw_r) is int:
                    r_share = raw_r
                    p_share = neg.pot_size - r_share
                elif raw_r is None and type(raw_p) is int:
                    p_share = raw_p
                    r_share = neg.pot_size - p_share
                elif type(raw_p) is int and type(raw_r) is int:
                    p_share = raw_p
                    r_share = raw_r
                else:
                    return None, "non_integer_offer"
                if p_share < 0 or r_share < 0 or (p_share + r_share) != neg.pot_size:
                    return None, "offer_violates_pot_conservation"
                return {"proposer_share": p_share, "responder_share": r_share}, None

            raw_amt = payload.get("amount", payload.get("price"))
            if type(raw_amt) is int and raw_amt >= 0:
                return {"amount": raw_amt}, None

            return None, "missing_or_invalid_offer"

        # ------------------------------------------------------------------
        # Step 1: Automatic deadline expiration pass at current logical tick.
        # ------------------------------------------------------------------
        for neg_id in sorted(states.keys()):
            neg = states[neg_id]
            if neg.status in TERMINAL_STATES:
                continue
            if neg.deadline_tick is not None and view.tick >= neg.deadline_tick:
                prev_status = neg.status
                lt_exp = (view.tick, 0, 0)
                if neg.protocol_mode == "escrow_contract" and neg.status == "DISPUTED":
                    if dispute_expiry_policy == "extend_arbitration":
                        new_deadline = view.tick + dispute_extension_ticks
                        neg.deadline_tick = new_deadline
                        neg.current_turn = neg.arbitrator
                        neg.version += 1
                        neg.updated_tick = view.tick
                        events.append(
                            ScheduledEvent(
                                event_id=f"k10:{view.tick}:{inst_id}:{neg.negotiation_id}:deadline_ext:{neg.version}",
                                target_time=(new_deadline, 0, 0),
                                topic="protocol.deadline_check",
                                payload={"institution_id": inst_id, "negotiation_id": neg.negotiation_id},
                                source_id=self.KERNEL_ID,
                            )
                        )
                        _emit_fact(
                            "protocol.escrow.arbitration_extended",
                            neg.negotiation_id,
                            {
                                "institution_id": inst_id,
                                "negotiation_id": neg.negotiation_id,
                                "protocol_mode": neg.protocol_mode,
                                "previous_status": prev_status,
                                "status": neg.status,
                                "arbitrator": neg.arbitrator,
                                "new_deadline_tick": new_deadline,
                                "escrow_amount": neg.escrow_amount,
                                "version": neg.version,
                                "tick": view.tick,
                            },
                            lt_exp,
                        )
                        continue

                    is_release = dispute_expiry_policy == "release_seller"
                    target_acct = neg.responder if is_release else neg.proposer
                    next_status = "SETTLED" if is_release else "REFUNDED"
                    amt = neg.escrow_amount
                    if amt > 0:
                        ok = _emit_posting(
                            f"{neg.negotiation_id}:dispute_expire",
                            f"protocol:dispute_expire:{neg.negotiation_id}",
                            {neg.escrow_account: -amt, target_acct: amt},
                        )
                        if not ok:
                            escrow_conservation_ok = False
                            continue
                    neg.escrow_amount = 0
                    neg.settled = True
                    neg.status = next_status
                    neg.current_turn = None
                    neg.version += 1
                    neg.updated_tick = view.tick
                    _emit_fact(
                        "protocol.bargain.expired",
                        neg.negotiation_id,
                        {
                            "institution_id": inst_id,
                            "negotiation_id": neg.negotiation_id,
                            "protocol_mode": neg.protocol_mode,
                            "previous_status": prev_status,
                            "status": neg.status,
                            "expiry_policy": dispute_expiry_policy,
                            "settled_amount": amt,
                            "recipient": target_acct,
                            "version": neg.version,
                            "outside_options": dict(neg.outside_options),
                            "tick": view.tick,
                        },
                        lt_exp,
                    )
                    continue

                if (
                    (neg.protocol_mode == "escrow_contract" and neg.status == "ESCROWED")
                    or neg.escrow_amount > 0
                ):
                    if has_explicit_escrow_expiry:
                        eff_policy = escrow_expiry_policy
                    elif dispute_expiry_policy in ("refund_buyer", "release_seller"):
                        eff_policy = dispute_expiry_policy
                    else:
                        eff_policy = escrow_expiry_policy
                    is_release = eff_policy in ("release", "release_seller")
                    target_acct = neg.responder if is_release else neg.proposer
                    next_status = "SETTLED" if is_release else "REFUNDED"
                    amt = neg.escrow_amount
                    if amt > 0:
                        ok = _emit_posting(
                            f"{neg.negotiation_id}:escrow_expire",
                            f"protocol:escrow_expire:{neg.negotiation_id}",
                            {neg.escrow_account: -amt, target_acct: amt},
                        )
                        if not ok:
                            escrow_conservation_ok = False
                            continue
                    neg.escrow_amount = 0
                    neg.settled = True
                    neg.status = next_status
                    neg.current_turn = None
                    neg.version += 1
                    neg.updated_tick = view.tick
                    _emit_fact(
                        "protocol.bargain.expired",
                        neg.negotiation_id,
                        {
                            "institution_id": inst_id,
                            "negotiation_id": neg.negotiation_id,
                            "protocol_mode": neg.protocol_mode,
                            "previous_status": prev_status,
                            "status": neg.status,
                            "expiry_policy": eff_policy,
                            "settled_amount": amt,
                            "recipient": target_acct,
                            "version": neg.version,
                            "outside_options": dict(neg.outside_options),
                            "tick": view.tick,
                        },
                        lt_exp,
                    )
                    continue

                ok = _settle_outside_options(neg, "expired", lt_exp)
                if not ok:
                    continue
                neg.status = "EXPIRED"
                neg.current_turn = None
                neg.version += 1
                neg.updated_tick = view.tick

                _emit_fact(
                    "protocol.bargain.expired",
                    neg.negotiation_id,
                    {
                        "institution_id": inst_id,
                        "negotiation_id": neg.negotiation_id,
                        "protocol_mode": neg.protocol_mode,
                        "previous_status": prev_status,
                        "status": neg.status,
                        "version": neg.version,
                        "outside_options": dict(neg.outside_options),
                        "tick": view.tick,
                    },
                    lt_exp,
                )

        # ------------------------------------------------------------------
        # Step 2: Process incoming intents in strict explicit logical order.
        # ------------------------------------------------------------------
        ordered_intents = sorted(
            intents,
            key=lambda x: (x.logical_time, x.logical_seq, x.intent_id),
        )

        for intent in ordered_intents:
            payload = intent.payload
            action = str(payload.get("action", intent.intent_type)).upper()
            neg_id = str(payload.get("negotiation_id", payload.get("contract_id", ""))).strip()

            def _reject(
                reason: str,
                extra: dict[str, Any] | None = None,
                *,
                status: str = "REJECTED",
            ) -> None:
                det = {"reason": reason, "action": action, "negotiation_id": neg_id}
                if extra:
                    det.update(extra)
                outcomes.append(
                    Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status=status,
                        filled_qty=0,
                        details=det,
                    )
                )

            if not neg_id:
                _reject("missing_negotiation_id")
                continue

            if not resources.allows_account(intent.agent_id):
                _reject("account_not_allowed")
                continue

            # --------------------------------------------------------------
            # Action: CREATE_ESCROW (escrow_contract mode)
            # --------------------------------------------------------------
            if action == "CREATE_ESCROW":
                if neg_id in states:
                    _reject("negotiation_already_exists")
                    continue
                seller = str(payload.get("seller", payload.get("responder", ""))).strip()
                if not seller or seller == intent.agent_id:
                    _reject("invalid_counterparty")
                    continue
                raw_amt = payload.get("amount", payload.get("escrow_amount"))
                if type(raw_amt) is not int or raw_amt <= 0:
                    _reject("invalid_escrow_amount")
                    continue
                if "pot_account" in payload and payload.get("pot_account") is not None:
                    req_pot = str(payload["pot_account"])
                    if req_pot not in authorized_pot_accounts:
                        _reject(
                            "unauthorized_pot_account",
                            {"requested_pot_account": req_pot},
                            status="REJECTED_UNAUTHORIZED",
                        )
                        continue
                if "escrow_account" in payload and payload.get("escrow_account") is not None:
                    req_escrow = str(payload["escrow_account"])
                    if req_escrow not in authorized_escrow_accounts:
                        _reject(
                            "unauthorized_escrow_account",
                            {"requested_escrow_account": req_escrow},
                            status="REJECTED_UNAUTHORIZED",
                        )
                        continue
                    escrow_acct = req_escrow
                else:
                    if default_escrow_account not in authorized_escrow_accounts:
                        _reject(
                            "unauthorized_escrow_account",
                            {"requested_escrow_account": default_escrow_account},
                            status="REJECTED_UNAUTHORIZED",
                        )
                        continue
                    escrow_acct = default_escrow_account

                if "arbitrator" in payload and payload.get("arbitrator") is not None:
                    req_arb = str(payload["arbitrator"])
                    if req_arb not in authorized_arbitrators:
                        _reject(
                            "unauthorized_arbitrator",
                            {"requested_arbitrator": req_arb},
                            status="REJECTED_UNAUTHORIZED",
                        )
                        continue
                    arbitrator = req_arb
                else:
                    if default_arbitrator not in authorized_arbitrators:
                        _reject(
                            "unauthorized_arbitrator",
                            {"requested_arbitrator": default_arbitrator},
                            status="REJECTED_UNAUTHORIZED",
                        )
                        continue
                    arbitrator = default_arbitrator
                raw_deadline = payload.get("deadline_tick")
                deadline_tick: int | None = None
                if raw_deadline is not None:
                    if type(raw_deadline) is not int or raw_deadline <= view.tick:
                        _reject("invalid_deadline_tick")
                        continue
                    deadline_tick = raw_deadline

                if not _emit_posting(
                    f"{neg_id}:create_escrow",
                    f"escrow:lock:{neg_id}:{raw_amt}",
                    {intent.agent_id: -raw_amt, escrow_acct: raw_amt},
                ):
                    _reject("insufficient_funds", {"required": raw_amt})
                    continue

                neg = ProtocolState(
                    negotiation_id=neg_id,
                    protocol_mode="escrow_contract",
                    participants=(intent.agent_id, seller),
                    proposer=intent.agent_id,
                    responder=seller,
                    arbitrator=arbitrator,
                    current_turn=intent.agent_id,
                    round=1,
                    max_rounds=1,
                    outstanding_offer={"amount": raw_amt},
                    pot_size=raw_amt,
                    pot_account=intent.agent_id,
                    deadline_tick=deadline_tick,
                    outside_options={},
                    escrow_amount=raw_amt,
                    escrow_account=escrow_acct,
                    status="ESCROWED",
                    settled=False,
                    version=1,
                    created_tick=view.tick,
                    updated_tick=view.tick,
                )
                states[neg_id] = neg
                if deadline_tick is not None:
                    events.append(
                        ScheduledEvent(
                            event_id=f"k10:{view.tick}:{inst_id}:{neg_id}:deadline",
                            target_time=(deadline_tick, 0, 0),
                            topic="protocol.deadline_check",
                            payload={"institution_id": inst_id, "negotiation_id": neg_id},
                            source_id=self.KERNEL_ID,
                        )
                    )
                _emit_fact(
                    "protocol.escrow.created",
                    neg_id,
                    {
                        "institution_id": inst_id,
                        "negotiation_id": neg_id,
                        "buyer": intent.agent_id,
                        "seller": seller,
                        "arbitrator": arbitrator,
                        "escrow_amount": raw_amt,
                        "status": neg.status,
                        "version": neg.version,
                    },
                    intent.logical_time,
                )
                outcomes.append(
                    Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status="ESCROWED",
                        filled_qty=raw_amt,
                        details={
                            "negotiation_id": neg_id,
                            "status": neg.status,
                            "version": neg.version,
                            "escrow_amount": raw_amt,
                        },
                    )
                )
                continue

            # --------------------------------------------------------------
            # Action: OPEN (ultimatum or bilateral_bargain)
            # --------------------------------------------------------------
            if action == "OPEN":
                if neg_id in states:
                    _reject("negotiation_already_exists")
                    continue
                mode = str(payload.get("protocol_mode", default_mode)).lower()
                if mode not in ("ultimatum", "bilateral_bargain"):
                    _reject(f"invalid_mode_for_open:{mode}")
                    continue
                responder = str(payload.get("responder", payload.get("counterparty", ""))).strip()
                if not responder or responder == intent.agent_id:
                    _reject("invalid_counterparty")
                    continue
                raw_pot = payload.get("pot_size", 0)
                if type(raw_pot) is not int or raw_pot < 0:
                    _reject("invalid_pot_size")
                    continue
                raw_max_r = payload.get("max_rounds", 1 if mode == "ultimatum" else default_max_rounds)
                if type(raw_max_r) is not int or raw_max_r < 1:
                    _reject("invalid_max_rounds")
                    continue
                if mode == "ultimatum":
                    raw_max_r = 1
                raw_deadline = payload.get("deadline_tick")
                deadline_tick = None
                if raw_deadline is not None:
                    if type(raw_deadline) is not int or raw_deadline <= view.tick:
                        _reject("invalid_deadline_tick")
                        continue
                    deadline_tick = raw_deadline
                outside_opts, out_err, out_status = _parse_and_authorize_outside_options(
                    payload.get("outside_options"),
                    (intent.agent_id, responder),
                    raw_pot,
                )
                if out_err is not None or outside_opts is None:
                    _reject(out_err or "invalid_outside_options", status=out_status)
                    continue

                if "pot_account" in payload and payload.get("pot_account") is not None:
                    req_pot = str(payload["pot_account"])
                    if req_pot not in authorized_pot_accounts:
                        _reject(
                            "unauthorized_pot_account",
                            {"requested_pot_account": req_pot},
                            status="REJECTED_UNAUTHORIZED",
                        )
                        continue
                    pot_acct = req_pot
                else:
                    if default_pot_account not in authorized_pot_accounts:
                        _reject(
                            "unauthorized_pot_account",
                            {"requested_pot_account": default_pot_account},
                            status="REJECTED_UNAUTHORIZED",
                        )
                        continue
                    pot_acct = default_pot_account
                if "escrow_account" in payload and payload.get("escrow_account") is not None:
                    req_escrow = str(payload["escrow_account"])
                    if req_escrow not in authorized_escrow_accounts:
                        _reject(
                            "unauthorized_escrow_account",
                            {"requested_escrow_account": req_escrow},
                            status="REJECTED_UNAUTHORIZED",
                        )
                        continue
                if "arbitrator" in payload and payload.get("arbitrator") is not None:
                    req_arb = str(payload["arbitrator"])
                    if req_arb not in authorized_arbitrators:
                        _reject(
                            "unauthorized_arbitrator",
                            {"requested_arbitrator": req_arb},
                            status="REJECTED_UNAUTHORIZED",
                        )
                        continue
                neg = ProtocolState(
                    negotiation_id=neg_id,
                    protocol_mode=mode,
                    participants=(intent.agent_id, responder),
                    proposer=intent.agent_id,
                    responder=responder,
                    current_turn=intent.agent_id,
                    round=0,
                    max_rounds=raw_max_r,
                    outstanding_offer=None,
                    pot_size=raw_pot,
                    pot_account=pot_acct,
                    deadline_tick=deadline_tick,
                    outside_options=outside_opts,
                    escrow_amount=0,
                    escrow_account=default_escrow_account,
                    status="OPEN",
                    settled=False,
                    version=1,
                    created_tick=view.tick,
                    updated_tick=view.tick,
                )
                states[neg_id] = neg
                if deadline_tick is not None:
                    events.append(
                        ScheduledEvent(
                            event_id=f"k10:{view.tick}:{inst_id}:{neg_id}:deadline",
                            target_time=(deadline_tick, 0, 0),
                            topic="protocol.deadline_check",
                            payload={"institution_id": inst_id, "negotiation_id": neg_id},
                            source_id=self.KERNEL_ID,
                        )
                    )
                _emit_fact(
                    "protocol.bargain.opened",
                    neg_id,
                    {
                        "institution_id": inst_id,
                        "negotiation_id": neg_id,
                        "protocol_mode": mode,
                        "proposer": neg.proposer,
                        "responder": neg.responder,
                        "pot_size": neg.pot_size,
                        "max_rounds": neg.max_rounds,
                        "deadline_tick": neg.deadline_tick,
                        "version": neg.version,
                    },
                    intent.logical_time,
                )
                outcomes.append(
                    Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status="OPEN",
                        filled_qty=1,
                        details={
                            "negotiation_id": neg_id,
                            "status": neg.status,
                            "version": neg.version,
                        },
                    )
                )
                continue

            # Implicit OPEN on first OFFER for ergonomic ultimatum / bilateral_bargain specs.
            if action == "OFFER" and neg_id not in states:
                mode = str(payload.get("protocol_mode", default_mode)).lower()
                if mode not in ("ultimatum", "bilateral_bargain"):
                    _reject(f"invalid_mode_for_offer:{mode}")
                    continue
                responder = str(payload.get("responder", payload.get("counterparty", ""))).strip()
                if not responder or responder == intent.agent_id:
                    _reject("invalid_counterparty")
                    continue
                raw_pot = payload.get("pot_size", 0)
                if type(raw_pot) is not int or raw_pot < 0:
                    _reject("invalid_pot_size")
                    continue
                raw_max_r = payload.get("max_rounds", 1 if mode == "ultimatum" else default_max_rounds)
                if type(raw_max_r) is not int or raw_max_r < 1:
                    _reject("invalid_max_rounds")
                    continue
                if mode == "ultimatum":
                    raw_max_r = 1
                raw_deadline = payload.get("deadline_tick")
                deadline_tick = None
                if raw_deadline is not None:
                    if type(raw_deadline) is not int or raw_deadline <= view.tick:
                        _reject("invalid_deadline_tick")
                        continue
                    deadline_tick = raw_deadline
                outside_opts, out_err, out_status = _parse_and_authorize_outside_options(
                    payload.get("outside_options"),
                    (intent.agent_id, responder),
                    raw_pot,
                )
                if out_err is not None or outside_opts is None:
                    _reject(out_err or "invalid_outside_options", status=out_status)
                    continue

                if "pot_account" in payload and payload.get("pot_account") is not None:
                    req_pot = str(payload["pot_account"])
                    if req_pot not in authorized_pot_accounts:
                        _reject(
                            "unauthorized_pot_account",
                            {"requested_pot_account": req_pot},
                            status="REJECTED_UNAUTHORIZED",
                        )
                        continue
                    pot_acct = req_pot
                else:
                    if default_pot_account not in authorized_pot_accounts:
                        _reject(
                            "unauthorized_pot_account",
                            {"requested_pot_account": default_pot_account},
                            status="REJECTED_UNAUTHORIZED",
                        )
                        continue
                    pot_acct = default_pot_account
                if "escrow_account" in payload and payload.get("escrow_account") is not None:
                    req_escrow = str(payload["escrow_account"])
                    if req_escrow not in authorized_escrow_accounts:
                        _reject(
                            "unauthorized_escrow_account",
                            {"requested_escrow_account": req_escrow},
                            status="REJECTED_UNAUTHORIZED",
                        )
                        continue
                if "arbitrator" in payload and payload.get("arbitrator") is not None:
                    req_arb = str(payload["arbitrator"])
                    if req_arb not in authorized_arbitrators:
                        _reject(
                            "unauthorized_arbitrator",
                            {"requested_arbitrator": req_arb},
                            status="REJECTED_UNAUTHORIZED",
                        )
                        continue
                temp_neg = ProtocolState(
                    negotiation_id=neg_id,
                    protocol_mode=mode,
                    participants=(intent.agent_id, responder),
                    proposer=intent.agent_id,
                    responder=responder,
                    current_turn=intent.agent_id,
                    round=0,
                    max_rounds=raw_max_r,
                    outstanding_offer=None,
                    pot_size=raw_pot,
                    pot_account=pot_acct,
                    deadline_tick=deadline_tick,
                    outside_options=outside_opts,
                    escrow_amount=0,
                    escrow_account=default_escrow_account,
                    status="OPEN",
                    settled=False,
                    version=0,
                    created_tick=view.tick,
                    updated_tick=view.tick,
                )
                parsed_offer, err = _parse_offer(payload, temp_neg)
                if err is not None or parsed_offer is None:
                    _reject(err or "invalid_offer")
                    continue

                temp_neg.outstanding_offer = parsed_offer
                temp_neg.round = 1
                temp_neg.status = "OFFER_PENDING"
                temp_neg.current_turn = responder
                temp_neg.version = 1
                states[neg_id] = temp_neg
                if deadline_tick is not None:
                    events.append(
                        ScheduledEvent(
                            event_id=f"k10:{view.tick}:{inst_id}:{neg_id}:deadline",
                            target_time=(deadline_tick, 0, 0),
                            topic="protocol.deadline_check",
                            payload={"institution_id": inst_id, "negotiation_id": neg_id},
                            source_id=self.KERNEL_ID,
                        )
                    )
                _emit_fact(
                    "protocol.bargain.offered",
                    neg_id,
                    {
                        "institution_id": inst_id,
                        "negotiation_id": neg_id,
                        "protocol_mode": mode,
                        "actor": intent.agent_id,
                        "round": temp_neg.round,
                        "offer": dict(parsed_offer),
                        "status": temp_neg.status,
                        "version": temp_neg.version,
                    },
                    intent.logical_time,
                )
                outcomes.append(
                    Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status="OFFER_PENDING",
                        filled_qty=1,
                        details={
                            "negotiation_id": neg_id,
                            "status": temp_neg.status,
                            "round": temp_neg.round,
                            "offer": dict(parsed_offer),
                            "version": temp_neg.version,
                        },
                    )
                )
                continue

            # --------------------------------------------------------------
            # Existing protocol state transitions
            # --------------------------------------------------------------
            neg = states.get(neg_id)
            if neg is None:
                _reject("negotiation_not_found")
                continue

            # Optional optimistic version check.
            if "expected_version" in payload:
                exp_v = payload["expected_version"]
                if type(exp_v) is not int or exp_v != neg.version:
                    _reject("version_mismatch", {"current_version": neg.version})
                    continue

            # Guard against acting on terminal or already-settled negotiations.
            if neg.settled or neg.status in TERMINAL_STATES:
                _reject("already_settled" if neg.settled else "terminal_state", {"status": neg.status})
                continue

            # Participant / arbitrator authorization checks.
            is_arbitration_action = action in ("ARBITRATE_REFUND", "ARBITRATE_RELEASE", "ARBITRATE_SPLIT")
            if is_arbitration_action:
                if neg.protocol_mode != "escrow_contract":
                    _reject("arbitration_not_supported_for_mode")
                    continue
                if neg.arbitrator is None or intent.agent_id != neg.arbitrator:
                    _reject("unauthorized_arbitrator")
                    continue
            else:
                if intent.agent_id not in neg.participants:
                    _reject("unauthorized_actor")
                    continue

            other_participant = neg.responder if intent.agent_id == neg.proposer else neg.proposer

            # --- OFFER (from OPEN) ---
            if action == "OFFER":
                if neg.status != "OPEN":
                    _reject("invalid_state_transition", {"status": neg.status})
                    continue
                if neg.current_turn != intent.agent_id:
                    _reject("not_your_turn", {"current_turn": neg.current_turn})
                    continue
                parsed_offer, err = _parse_offer(payload, neg)
                if err is not None or parsed_offer is None:
                    _reject(err or "invalid_offer")
                    continue
                neg.outstanding_offer = parsed_offer
                neg.round = 1
                neg.status = "OFFER_PENDING"
                neg.current_turn = other_participant
                neg.version += 1
                neg.updated_tick = view.tick
                _emit_fact(
                    "protocol.bargain.offered",
                    neg_id,
                    {
                        "institution_id": inst_id,
                        "negotiation_id": neg_id,
                        "actor": intent.agent_id,
                        "round": neg.round,
                        "offer": dict(parsed_offer),
                        "status": neg.status,
                        "version": neg.version,
                    },
                    intent.logical_time,
                )
                outcomes.append(
                    Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status="OFFER_PENDING",
                        filled_qty=1,
                        details={
                            "negotiation_id": neg_id,
                            "status": neg.status,
                            "round": neg.round,
                            "offer": dict(parsed_offer),
                            "version": neg.version,
                        },
                    )
                )
                continue

            # --- COUNTEROFFER (bilateral_bargain) ---
            if action == "COUNTEROFFER":
                if neg.protocol_mode != "bilateral_bargain":
                    _reject("counteroffer_not_allowed_in_mode", {"protocol_mode": neg.protocol_mode})
                    continue
                if neg.status not in ("OFFER_PENDING", "COUNTEROFFER_PENDING"):
                    _reject("invalid_state_transition", {"status": neg.status})
                    continue
                if neg.current_turn != intent.agent_id:
                    _reject("not_your_turn", {"current_turn": neg.current_turn})
                    continue
                if neg.round >= neg.max_rounds:
                    _reject("max_rounds_exceeded", {"round": neg.round, "max_rounds": neg.max_rounds})
                    continue
                parsed_offer, err = _parse_offer(payload, neg)
                if err is not None or parsed_offer is None:
                    _reject(err or "invalid_offer")
                    continue
                neg.outstanding_offer = parsed_offer
                neg.round += 1
                neg.status = "COUNTEROFFER_PENDING"
                neg.current_turn = other_participant
                neg.version += 1
                neg.updated_tick = view.tick
                _emit_fact(
                    "protocol.bargain.counteroffered",
                    neg_id,
                    {
                        "institution_id": inst_id,
                        "negotiation_id": neg_id,
                        "actor": intent.agent_id,
                        "round": neg.round,
                        "offer": dict(parsed_offer),
                        "status": neg.status,
                        "version": neg.version,
                    },
                    intent.logical_time,
                )
                outcomes.append(
                    Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status="COUNTEROFFER_PENDING",
                        filled_qty=1,
                        details={
                            "negotiation_id": neg_id,
                            "status": neg.status,
                            "round": neg.round,
                            "offer": dict(parsed_offer),
                            "version": neg.version,
                        },
                    )
                )
                continue

            # --- ACCEPT (ultimatum or bilateral_bargain) ---
            if action == "ACCEPT":
                if neg.protocol_mode not in ("ultimatum", "bilateral_bargain"):
                    _reject("invalid_action_for_mode", {"protocol_mode": neg.protocol_mode})
                    continue
                if neg.status not in ("OFFER_PENDING", "COUNTEROFFER_PENDING"):
                    _reject("invalid_state_transition", {"status": neg.status})
                    continue
                if neg.current_turn != intent.agent_id:
                    _reject("not_your_turn", {"current_turn": neg.current_turn})
                    continue

                if auto_settle:
                    ok, err = _settle_offer(neg, intent.logical_time)
                    if not ok:
                        _reject(err)
                        continue
                    neg.status = "SETTLED"
                    neg.current_turn = None
                    neg.version += 1
                    neg.updated_tick = view.tick
                else:
                    neg.status = "ACCEPTED"
                    neg.current_turn = None
                    neg.version += 1
                    neg.updated_tick = view.tick

                _emit_fact(
                    "protocol.bargain.settled" if neg.status == "SETTLED" else "protocol.bargain.accepted",
                    neg_id,
                    {
                        "institution_id": inst_id,
                        "negotiation_id": neg_id,
                        "protocol_mode": neg.protocol_mode,
                        "accepted_by": intent.agent_id,
                        "offer": dict(neg.outstanding_offer or {}),
                        "status": neg.status,
                        "version": neg.version,
                    },
                    intent.logical_time,
                )
                outcomes.append(
                    Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status=neg.status,
                        filled_qty=1,
                        details={
                            "negotiation_id": neg_id,
                            "status": neg.status,
                            "offer": dict(neg.outstanding_offer or {}),
                            "version": neg.version,
                        },
                    )
                )
                continue

            # --- SETTLE (explicit 2-step settlement when auto_settle=False) ---
            if action == "SETTLE":
                if neg.status != "ACCEPTED":
                    _reject("invalid_state_transition", {"status": neg.status})
                    continue
                ok, err = _settle_offer(neg, intent.logical_time)
                if not ok:
                    _reject(err)
                    continue
                neg.status = "SETTLED"
                neg.current_turn = None
                neg.version += 1
                neg.updated_tick = view.tick
                _emit_fact(
                    "protocol.bargain.settled",
                    neg_id,
                    {
                        "institution_id": inst_id,
                        "negotiation_id": neg_id,
                        "protocol_mode": neg.protocol_mode,
                        "settled_by": intent.agent_id,
                        "offer": dict(neg.outstanding_offer or {}),
                        "status": neg.status,
                        "version": neg.version,
                    },
                    intent.logical_time,
                )
                outcomes.append(
                    Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status="SETTLED",
                        filled_qty=1,
                        details={
                            "negotiation_id": neg_id,
                            "status": neg.status,
                            "version": neg.version,
                        },
                    )
                )
                continue

            # --- REJECT / WALK_AWAY (ultimatum or bilateral_bargain) ---
            if action in ("REJECT", "WALK_AWAY"):
                if neg.protocol_mode not in ("ultimatum", "bilateral_bargain"):
                    _reject("invalid_action_for_mode", {"protocol_mode": neg.protocol_mode})
                    continue
                if action == "REJECT":
                    if neg.status not in ("OFFER_PENDING", "COUNTEROFFER_PENDING"):
                        _reject("invalid_state_transition", {"status": neg.status})
                        continue
                    if neg.current_turn != intent.agent_id:
                        _reject("not_your_turn", {"current_turn": neg.current_turn})
                        continue
                    # Pure rejection (e.g., Ultimatum Game: 0 payout to both parties).
                    neg.settled = True
                    neg.status = "REJECTED"
                    neg.current_turn = None
                    neg.version += 1
                    neg.updated_tick = view.tick
                else:
                    if neg.status not in ("OPEN", "OFFER_PENDING", "COUNTEROFFER_PENDING"):
                        _reject("invalid_state_transition", {"status": neg.status})
                        continue
                    if neg.protocol_mode == "ultimatum" and neg.current_turn != intent.agent_id:
                        _reject("not_your_turn", {"current_turn": neg.current_turn})
                        continue
                    if not _settle_outside_options(neg, "walk_away", intent.logical_time):
                        _reject("insufficient_funds_for_outside_options")
                        continue
                    neg.status = "REJECTED"
                    neg.current_turn = None
                    neg.version += 1
                    neg.updated_tick = view.tick

                _emit_fact(
                    "protocol.bargain.rejected",
                    neg_id,
                    {
                        "institution_id": inst_id,
                        "negotiation_id": neg_id,
                        "protocol_mode": neg.protocol_mode,
                        "actor": intent.agent_id,
                        "action": action,
                        "status": neg.status,
                        "outside_options_settled": action == "WALK_AWAY" and bool(neg.outside_options),
                        "version": neg.version,
                    },
                    intent.logical_time,
                )
                outcomes.append(
                    Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status="REJECTED_OFFER",
                        filled_qty=0,
                        details={
                            "negotiation_id": neg_id,
                            "status": neg.status,
                            "action": action,
                            "version": neg.version,
                        },
                    )
                )
                continue

            # --- CANCEL ---
            if action == "CANCEL":
                if neg.protocol_mode == "escrow_contract":
                    if neg.status != "ESCROWED":
                        _reject("invalid_state_transition", {"status": neg.status})
                        continue
                    if intent.agent_id != neg.responder and not (
                        allow_buyer_cancel and intent.agent_id == neg.proposer
                    ):
                        _reject("unauthorized_cancel")
                        continue
                    amt = neg.escrow_amount
                    if amt > 0:
                        if not _emit_posting(
                            f"{neg_id}:cancel_refund",
                            f"escrow:cancel_refund:{neg_id}:{amt}",
                            {neg.escrow_account: -amt, neg.proposer: amt},
                        ):
                            _reject("escrow_refund_failed")
                            continue
                    neg.escrow_amount = 0
                    neg.settled = True
                    neg.status = "CANCELLED"
                    neg.current_turn = None
                    neg.version += 1
                    neg.updated_tick = view.tick
                else:
                    if neg.status not in ("OPEN", "OFFER_PENDING", "COUNTEROFFER_PENDING"):
                        _reject("invalid_state_transition", {"status": neg.status})
                        continue
                    if intent.agent_id != neg.proposer:
                        _reject("unauthorized_cancel")
                        continue
                    neg.settled = True
                    neg.status = "CANCELLED"
                    neg.current_turn = None
                    neg.version += 1
                    neg.updated_tick = view.tick

                _emit_fact(
                    "protocol.bargain.cancelled",
                    neg_id,
                    {
                        "institution_id": inst_id,
                        "negotiation_id": neg_id,
                        "actor": intent.agent_id,
                        "status": neg.status,
                        "version": neg.version,
                    },
                    intent.logical_time,
                )
                outcomes.append(
                    Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status="CANCELLED",
                        filled_qty=0,
                        details={
                            "negotiation_id": neg_id,
                            "status": neg.status,
                            "version": neg.version,
                        },
                    )
                )
                continue

            # --- CONFIRM (escrow_contract: buyer confirms delivery -> release to seller) ---
            if action == "CONFIRM":
                if neg.protocol_mode != "escrow_contract":
                    _reject("invalid_action_for_mode", {"protocol_mode": neg.protocol_mode})
                    continue
                if neg.status != "ESCROWED":
                    _reject("invalid_state_transition", {"status": neg.status})
                    continue
                if intent.agent_id != neg.proposer:
                    _reject("only_buyer_may_confirm")
                    continue
                amt = neg.escrow_amount
                if amt <= 0:
                    _reject("empty_escrow")
                    continue
                if not _emit_posting(
                    f"{neg_id}:confirm",
                    f"escrow:release:{neg_id}:{amt}",
                    {neg.escrow_account: -amt, neg.responder: amt},
                ):
                    _reject("escrow_release_failed")
                    continue
                neg.escrow_amount = 0
                neg.settled = True
                neg.status = "SETTLED"
                neg.current_turn = None
                neg.version += 1
                neg.updated_tick = view.tick
                _emit_fact(
                    "protocol.escrow.confirmed",
                    neg_id,
                    {
                        "institution_id": inst_id,
                        "negotiation_id": neg_id,
                        "buyer": neg.proposer,
                        "seller": neg.responder,
                        "released_amount": amt,
                        "status": neg.status,
                        "version": neg.version,
                    },
                    intent.logical_time,
                )
                outcomes.append(
                    Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status="SETTLED",
                        filled_qty=amt,
                        details={
                            "negotiation_id": neg_id,
                            "released_amount": amt,
                            "status": neg.status,
                            "version": neg.version,
                        },
                    )
                )
                continue

            # --- DISPUTE (escrow_contract: buyer or seller raises dispute) ---
            if action == "DISPUTE":
                if neg.protocol_mode != "escrow_contract":
                    _reject("invalid_action_for_mode", {"protocol_mode": neg.protocol_mode})
                    continue
                if neg.status != "ESCROWED":
                    _reject("invalid_state_transition", {"status": neg.status})
                    continue
                neg.status = "DISPUTED"
                neg.current_turn = neg.arbitrator
                neg.version += 1
                neg.updated_tick = view.tick
                _emit_fact(
                    "protocol.escrow.disputed",
                    neg_id,
                    {
                        "institution_id": inst_id,
                        "negotiation_id": neg_id,
                        "raised_by": intent.agent_id,
                        "arbitrator": neg.arbitrator,
                        "escrow_amount": neg.escrow_amount,
                        "status": neg.status,
                        "version": neg.version,
                    },
                    intent.logical_time,
                )
                outcomes.append(
                    Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status="DISPUTED",
                        filled_qty=0,
                        details={
                            "negotiation_id": neg_id,
                            "status": neg.status,
                            "arbitrator": neg.arbitrator,
                            "version": neg.version,
                        },
                    )
                )
                continue

            # --- ARBITRATE_REFUND / ARBITRATE_RELEASE / ARBITRATE_SPLIT ---
            if is_arbitration_action:
                if neg.status != "DISPUTED":
                    _reject("invalid_state_transition", {"status": neg.status})
                    continue
                amt = neg.escrow_amount
                if amt <= 0:
                    _reject("empty_escrow")
                    continue

                if action == "ARBITRATE_REFUND":
                    deltas = {neg.escrow_account: -amt, neg.proposer: amt}
                    next_status = "REFUNDED"
                elif action == "ARBITRATE_RELEASE":
                    deltas = {neg.escrow_account: -amt, neg.responder: amt}
                    next_status = "ARBITRATED"
                else:
                    raw_b = payload.get("buyer_refund")
                    raw_s = payload.get("seller_release")
                    if type(raw_b) is not int or type(raw_s) is not int or raw_b < 0 or raw_s < 0 or (raw_b + raw_s) != amt:
                        _reject("invalid_arbitration_split")
                        continue
                    deltas = {neg.escrow_account: -amt}
                    if raw_b > 0:
                        deltas[neg.proposer] = raw_b
                    if raw_s > 0:
                        deltas[neg.responder] = raw_s
                    next_status = "ARBITRATED"

                if not _emit_posting(
                    f"{neg_id}:{action.lower()}",
                    f"escrow:{action.lower()}:{neg_id}:{amt}",
                    deltas,
                ):
                    _reject("escrow_arbitration_posting_failed")
                    continue

                neg.escrow_amount = 0
                neg.settled = True
                neg.status = next_status
                neg.current_turn = None
                neg.version += 1
                neg.updated_tick = view.tick
                _emit_fact(
                    "protocol.escrow.arbitrated",
                    neg_id,
                    {
                        "institution_id": inst_id,
                        "negotiation_id": neg_id,
                        "arbitrator": intent.agent_id,
                        "ruling": action,
                        "amount": amt,
                        "status": neg.status,
                        "version": neg.version,
                    },
                    intent.logical_time,
                )
                outcomes.append(
                    Outcome(
                        intent_id=intent.intent_id,
                        agent_id=intent.agent_id,
                        status=next_status,
                        filled_qty=amt,
                        details={
                            "negotiation_id": neg_id,
                            "ruling": action,
                            "amount": amt,
                            "status": neg.status,
                            "version": neg.version,
                        },
                    )
                )
                continue

            _reject(f"unknown_action:{action}")

        # ------------------------------------------------------------------
        # Step 3: Persist updated protocol state table & build Certificate.
        # ------------------------------------------------------------------
        serialized_states = {
            nid: states[nid].to_dict() for nid in sorted(states.keys())
        }
        mutations = (
            Mutation(
                op="Patch",
                target_kind="public",
                target_id=inst_id,
                field=state_key,
                value=serialized_states,
                metadata={"institution_id": inst_id, "protocol_mode": default_mode},
            ),
        )

        # Certificate checks.
        sum_cash_deltas = sum(cash_deltas_total.values())
        cash_conserved = sum_cash_deltas == 0 and all(
            sum(leg.delta for leg in e.legs) == 0 for e in postings
        )
        versions_monotonic = all(
            states[nid].version >= initial_versions.get(nid, 1) for nid in states
        )
        for nid, ps in states.items():
            if ps.settled and ps.escrow_amount != 0:
                escrow_conservation_ok = False
        all_outcomes_present = len(outcomes) == len(intents)

        checks: list[str] = []
        if cash_conserved:
            checks.append("sum_cash_deltas_zero")
        if no_double_settlement_ok:
            checks.append("no_double_settlement")
        if versions_monotonic:
            checks.append("versions_monotonic")
        if escrow_conservation_ok:
            checks.append("escrow_conservation_verified")
        if all_outcomes_present:
            checks.append("every_intent_has_outcome")

        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=(
                cash_conserved
                and no_double_settlement_ok
                and versions_monotonic
                and escrow_conservation_ok
                and all_outcomes_present
            ),
            summary={
                "institution_id": inst_id,
                "protocol_mode": default_mode,
                "active_count": sum(1 for s in states.values() if s.status not in TERMINAL_STATES),
                "total_protocols": len(states),
                "posting_count": len(postings),
                "sum_cash_deltas": sum_cash_deltas,
            },
            checks=tuple(checks),
        )

        return ResolutionPlan(
            outcomes=tuple(outcomes),
            mutations=mutations,
            postings=tuple(postings),
            events=tuple(events),
            facts=tuple(facts),
            certificate=cert,
        )
