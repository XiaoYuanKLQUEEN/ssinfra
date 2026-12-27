"""Oracle Tape (R1/R2/R3 Reproducibility) and Pluggable Agent Policy Backends.

Implements deterministic decision recording, tamper-evident R1 exact replay,
behavioral/rule policy engines, and LLM oracle wrapping for SocietyIR v1.0:
- Kahneman & Tversky (1979), *Prospect Theory: An Analysis of Decision under Risk*, Econometrica.
- Tversky & Kahneman (1992), *Advances in Prospect Theory*, J. Risk & Uncertainty.
- Kahneman (2011), *Thinking, Fast and Slow* (Dual-System cognition decoupled from compute routing).
- Noelle-Neumann (1974), *The Spiral of Silence*, J. Communication.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Protocol, Sequence

from societyir.experiment.random_streams import AddressedRNG


class OracleReplayMismatchError(RuntimeError):
    """Raised when R1 exact replay detects an observation digest mismatch or missing record."""


_SNAPSHOT_CANONICAL_JSON_BYTES: Callable[[Any], bytes] | None = None


def _fallback_jcs_key_sort(key: str) -> bytes:
    """RFC 8785 Section 3.2.3 fallback key sort (UTF-16BE code units)."""
    return key.encode("utf-16-be")


def _validate_finite(obj: Any) -> Any:
    """Recursively reject NaN/Infinity floats and normalize tuples/sets for canonical JSON."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"Non-finite float {obj!r} is forbidden in canonical JSON")
        return 0 if obj == 0.0 else obj
    if isinstance(obj, Mapping):
        items = [(str(k), _validate_finite(v)) for k, v in obj.items()]
        items.sort(key=lambda kv: _fallback_jcs_key_sort(kv[0]))
        return {k: v for k, v in items}
    if isinstance(obj, (list, tuple)):
        return [_validate_finite(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        normalized = [_validate_finite(v) for v in obj]
        return sorted(
            normalized,
            key=lambda item: json.dumps(item, sort_keys=False, separators=(",", ":"), ensure_ascii=False),
        )
    return obj


def _fallback_canonical_json_bytes(obj: Any) -> bytes:
    """Fallback canonical serializer used only during circular-import bootstrap."""
    clean = _validate_finite(obj)
    return json.dumps(
        clean,
        sort_keys=False,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize `obj` via the unified `societyir.semantics.snapshot.canonical_json_bytes`."""
    global _SNAPSHOT_CANONICAL_JSON_BYTES
    fn = _SNAPSHOT_CANONICAL_JSON_BYTES
    if fn is None:
        snap_mod = sys.modules.get("societyir.semantics.snapshot")
        if snap_mod is not None and hasattr(snap_mod, "canonical_json_bytes"):
            fn = getattr(snap_mod, "canonical_json_bytes")
            _SNAPSHOT_CANONICAL_JSON_BYTES = fn
        else:
            try:
                from societyir.semantics.snapshot import canonical_json_bytes as _snap_cjb

                fn = _snap_cjb
                _SNAPSHOT_CANONICAL_JSON_BYTES = fn
            except ImportError:
                return _fallback_canonical_json_bytes(obj)
    return fn(obj)


def canonical_sha256(obj: Any) -> str:
    """Compute SHA-256 hex digest over canonical JSON encoding of `obj`."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def make_decision_id(agent_id: str, logical_time: tuple[int, int, int]) -> str:
    """Construct canonical decision identifier `agent_id@tick:phase:microstep`."""
    t, p, m = int(logical_time[0]), int(logical_time[1]), int(logical_time[2])
    return f"{agent_id}@{t}:{p}:{m}"


def compute_observation_digest(observation: Mapping[str, Any]) -> str:
    """Compute tamper-evident SHA-256 digest of a role-scoped agent observation."""
    return canonical_sha256(dict(observation))


def _normalize_distribution(scores: Mapping[str, float]) -> dict[str, float]:
    """Convert non-negative weights or probabilities into a clean normalized distribution."""
    if not scores:
        return {}
    keys = sorted(scores.keys())
    vals = [max(0.0, float(scores[k])) for k in keys]
    total = math.fsum(vals)
    if total <= 0.0:
        uniform = 1.0 / len(keys)
        return {k: round(uniform, 6) for k in keys}
    return {k: round(v / total, 6) for k, v in zip(keys, vals)}


def _softmax_distribution(utilities: Mapping[str, float], temperature: float = 1.0) -> dict[str, float]:
    """Numerically stable softmax over deterministic sorted action keys."""
    if not utilities:
        return {}
    temp = max(1e-6, float(temperature))
    keys = sorted(utilities.keys())
    scaled = [float(utilities[k]) / temp for k in keys]
    max_val = max(scaled)
    exps = [math.exp(max(-700.0, min(700.0, v - max_val))) for v in scaled]
    total = math.fsum(exps)
    if total <= 0.0:
        uniform = 1.0 / len(keys)
        return {k: round(uniform, 6) for k in keys}
    return {k: round(e / total, 6) for k, e in zip(keys, exps)}


@dataclass(frozen=True)
class OracleDecisionRecord:
    """Immutable audit record of a single agent decision for R1/R2/R3 reproducibility."""

    decision_id: str
    agent_id: str
    logical_time: tuple[int, int, int]
    observation_digest: str
    policy_digest: str
    model_revision: str
    routing_mode: str
    action_distribution: dict[str, float]
    selected_action: str
    action_payload: dict[str, Any]
    selected_action_id: str | None = None
    decision_spec_id: str | None = None
    attribution: dict[str, Any] | None = None
    proposed_memory_deltas: list[dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary (omits None v1.1 fields for RC1 compatibility)."""
        out: dict[str, Any] = {
            "decision_id": self.decision_id,
            "agent_id": self.agent_id,
            "logical_time": [
                int(self.logical_time[0]),
                int(self.logical_time[1]),
                int(self.logical_time[2]),
            ],
            "observation_digest": self.observation_digest,
            "policy_digest": self.policy_digest,
            "model_revision": self.model_revision,
            "routing_mode": self.routing_mode,
            "action_distribution": {str(k): float(v) for k, v in sorted(self.action_distribution.items())},
            "selected_action": self.selected_action,
            "action_payload": copy.deepcopy(self.action_payload),
        }
        if self.selected_action_id is not None:
            out["selected_action_id"] = self.selected_action_id
        if self.decision_spec_id is not None:
            out["decision_spec_id"] = self.decision_spec_id
        if self.attribution is not None:
            out["attribution"] = copy.deepcopy(self.attribution)
        if self.proposed_memory_deltas is not None:
            out["proposed_memory_deltas"] = copy.deepcopy(self.proposed_memory_deltas)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OracleDecisionRecord:
        """Deserialize from a dictionary produced by `to_dict()`."""
        lt = data["logical_time"]
        if len(lt) != 3:
            raise ValueError(f"logical_time must have 3 elements, got {lt!r}")
        raw_attr = data.get("attribution")
        raw_pmd = data.get("proposed_memory_deltas")
        return cls(
            decision_id=str(data["decision_id"]),
            agent_id=str(data["agent_id"]),
            logical_time=(int(lt[0]), int(lt[1]), int(lt[2])),
            observation_digest=str(data["observation_digest"]),
            policy_digest=str(data["policy_digest"]),
            model_revision=str(data["model_revision"]),
            routing_mode=str(data["routing_mode"]),
            action_distribution={str(k): float(v) for k, v in data.get("action_distribution", {}).items()},
            selected_action=str(data["selected_action"]),
            action_payload=copy.deepcopy(dict(data.get("action_payload", {}))),
            selected_action_id=str(data["selected_action_id"]) if data.get("selected_action_id") is not None else None,
            decision_spec_id=str(data["decision_spec_id"]) if data.get("decision_spec_id") is not None else None,
            attribution=copy.deepcopy(dict(raw_attr)) if isinstance(raw_attr, Mapping) else None,
            proposed_memory_deltas=copy.deepcopy(list(raw_pmd)) if isinstance(raw_pmd, list) else None,
        )


class OracleTape:
    """Append-only cryptographic decision tape enabling R1 exact replay and audit."""

    def __init__(
        self,
        records: Sequence[OracleDecisionRecord] | None = None,
        behavior_transitions: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    ) -> None:
        self._records: list[OracleDecisionRecord] = []
        self._index: dict[str, OracleDecisionRecord] = {}
        self._behavior_transitions: dict[str, list[dict[str, Any]]] = {}
        if records:
            for rec in records:
                self.record(rec)
        if behavior_transitions:
            for did, deltas in behavior_transitions.items():
                if deltas:
                    self._behavior_transitions[str(did)] = [copy.deepcopy(dict(d)) for d in deltas]

    def record(self, rec: OracleDecisionRecord) -> None:
        """Append a decision record; rejects conflicting duplicate `decision_id`s."""
        existing = self._index.get(rec.decision_id)
        if existing is not None:
            if existing.to_dict() != rec.to_dict():
                raise ValueError(
                    f"Conflicting duplicate decision_id '{rec.decision_id}' in OracleTape"
                )
            return
        self._records.append(rec)
        self._index[rec.decision_id] = rec

    def record_memory_deltas(
        self,
        decision_id: str,
        deltas: Sequence[Mapping[str, Any]],
    ) -> None:
        """Attach Phase-5 committed `BehaviorStateDelta` records for R1 exact memory replay."""
        if not deltas:
            return
        self._behavior_transitions[str(decision_id)] = [copy.deepcopy(dict(d)) for d in deltas]

    def get_memory_deltas(self, decision_id: str) -> list[dict[str, Any]]:
        """Retrieve committed `BehaviorStateDelta` dicts for `decision_id` (empty if none)."""
        return copy.deepcopy(self._behavior_transitions.get(str(decision_id), []))

    @property
    def behavior_transitions(self) -> dict[str, list[dict[str, Any]]]:
        """Return copy of all recorded Phase-5 behavioral memory transitions."""
        return copy.deepcopy(self._behavior_transitions)

    def has(self, decision_id: str) -> bool:
        """Return whether `decision_id` exists on the tape."""
        return decision_id in self._index

    def truncate(self, length: int) -> None:
        """Roll back the tape in-place to ``length`` records and rebuild its index."""
        target = max(0, int(length))
        if target < len(self._records):
            del self._records[target:]
            self._index.clear()
            for rec in self._records:
                self._index[rec.decision_id] = rec
            for did in list(self._behavior_transitions.keys()):
                if did not in self._index:
                    self._behavior_transitions.pop(did, None)

    def snapshot_state(self) -> dict[str, Any]:
        """Capture an isolated rollback snapshot of records and behavior_transitions."""
        return {
            "records": list(self._records),
            "behavior_transitions": {
                did: list(deltas) for did, deltas in self._behavior_transitions.items()
            },
        }

    def restore_state(self, state: Mapping[str, Any]) -> None:
        """Restore records, index, and behavior_transitions IN-PLACE from `snapshot_state()`."""
        records = list(state.get("records", ()))
        self._records[:] = records
        self._index.clear()
        for rec in self._records:
            self._index[rec.decision_id] = rec
        self._behavior_transitions.clear()
        raw_transitions = state.get("behavior_transitions", {})
        if isinstance(raw_transitions, Mapping):
            for did, deltas in raw_transitions.items():
                self._behavior_transitions[str(did)] = [copy.deepcopy(dict(d)) for d in deltas]

    def lookup(
        self,
        decision_id: str,
        expected_obs_digest: str | None = None,
    ) -> OracleDecisionRecord:
        """Retrieve a recorded decision and optionally verify `observation_digest`.

        Raises `OracleReplayMismatchError` if the record is missing or if
        `expected_obs_digest` does not match the recorded observation digest.
        """
        rec = self._index.get(decision_id)
        if rec is None:
            raise OracleReplayMismatchError(
                f"Decision '{decision_id}' not found in OracleTape"
            )
        if expected_obs_digest is not None and rec.observation_digest != expected_obs_digest:
            raise OracleReplayMismatchError(
                f"Observation digest mismatch for '{decision_id}': "
                f"expected={expected_obs_digest}, recorded={rec.observation_digest}"
            )
        return rec

    @property
    def records(self) -> tuple[OracleDecisionRecord, ...]:
        """Return immutable tuple of all recorded decisions."""
        return tuple(self._records)

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterator[OracleDecisionRecord]:
        return iter(self._records)

    def to_jsonl(self, path: str | Path) -> None:
        """Persist tape to canonical UTF-8 JSONL sorted by `(logical_time, agent_id, decision_id)`."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ordered = sorted(
            self._records,
            key=lambda r: (r.logical_time, r.agent_id, r.decision_id),
        )
        with out_path.open("w", encoding="utf-8", newline="\n") as fh:
            for rec in ordered:
                d = rec.to_dict()
                if rec.decision_id in self._behavior_transitions:
                    d["memory_deltas_committed"] = self._behavior_transitions[rec.decision_id]
                fh.write(canonical_json_bytes(d).decode("utf-8"))
                fh.write("\n")

    @classmethod
    def from_jsonl(cls, path: str | Path) -> OracleTape:
        """Load an `OracleTape` from a JSONL file written by `to_jsonl()`."""
        in_path = Path(path)
        tape = cls()
        with in_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_no} of {in_path}: {exc}") from exc
                rec = OracleDecisionRecord.from_dict(data)
                tape.record(rec)
                if isinstance(data.get("memory_deltas_committed"), list):
                    tape.record_memory_deltas(rec.decision_id, data["memory_deltas_committed"])
        return tape

    def digest(self) -> str:
        """Compute shard-order-invariant SHA-256 digest of the full tape."""
        ordered = sorted(
            self._records,
            key=lambda r: (r.logical_time, r.agent_id, r.decision_id),
        )
        h = hashlib.sha256()
        for rec in ordered:
            h.update(canonical_json_bytes(rec.to_dict()))
            h.update(b"\n")
        if self._behavior_transitions:
            for did in sorted(self._behavior_transitions.keys()):
                h.update(canonical_json_bytes({"decision_id": did, "deltas": self._behavior_transitions[did]}))
                h.update(b"\n")
        return h.hexdigest()


class PolicyProtocol(Protocol):
    """Unified decision policy contract for SocietyIR agents."""

    def decide(
        self,
        agent_id: str,
        role: str,
        observation: dict[str, Any],
        action_space: dict[str, Any],
        rng: AddressedRNG,
        logical_time: tuple[int, int, int],
    ) -> tuple[str, dict[str, Any], dict[str, float]]:
        """Return `(intent_type, payload, action_distribution)`."""
        ...


def _extract_balance(
    obs: Mapping[str, Any],
    self_state: Mapping[str, Any],
    keys: Sequence[str],
    default: int,
) -> int:
    """Safely extract an integer ledger balance from `self`, `self.balances`, or `obs.balances`."""
    self_bals = self_state.get("balances") if isinstance(self_state, Mapping) else None
    obs_bals = obs.get("balances") if isinstance(obs, Mapping) else None
    for k in keys:
        if isinstance(self_state, Mapping) and k in self_state and self_state[k] is not None:
            return int(self_state[k])
        if isinstance(self_bals, Mapping) and k in self_bals and self_bals[k] is not None:
            return int(self_bals[k])
        if isinstance(obs_bals, Mapping) and k in obs_bals and obs_bals[k] is not None:
            return int(obs_bals[k])
    return int(default)


def _ostrom_cpr_decide(
    cfg: Mapping[str, Any],
    agent_id: str,
    role: str,
    obs: Mapping[str, Any],
    action_space: Mapping[str, Any],
    rng: AddressedRNG,
    logical_time: tuple[int, int, int],
) -> tuple[str, dict[str, Any], dict[str, float]]:
    """Shared deterministic Ostrom (1990) collective-choice referendum + CPR harvest policy.

    Grounded in:
    - Ostrom (1990), *Governing the Commons*, Cambridge University Press.
    - Parsons (1951), *The Social System* (Domain I integration / norm compliance).

    Uses strictly agent/tick/proposal-addressed draws from `AddressedRNG` so CRN
    counterfactual forks remain bit-for-bit isolated.
    """
    tick = int(logical_time[0])
    public = obs.get("public", obs) if isinstance(obs.get("public", obs), Mapping) else {}
    self_state = obs.get("self", obs) if isinstance(obs.get("self", obs), Mapping) else {}
    psych_raw = self_state.get("psych_baseline", {})
    psych = psych_raw if isinstance(psych_raw, Mapping) else {}

    raw_actions = action_space.get("actions")
    actions = set(str(a) for a in raw_actions) if isinstance(raw_actions, Sequence) and not isinstance(raw_actions, (str, bytes)) else set(str(k) for k in action_space.keys())
    schemas = action_space.get("schemas", {}) if isinstance(action_space.get("schemas"), Mapping) else {}

    conformity = float(psych.get("conformity", self_state.get("conformity", cfg.get("conformity", 0.55))))
    authority_trust = float(psych.get("authority_trust", self_state.get("authority_trust", cfg.get("authority_trust", 0.55))))
    risk_tolerance = float(psych.get("risk_tolerance", self_state.get("risk_tolerance", cfg.get("risk_tolerance", 0.45))))
    loss_sens = float(psych.get("loss_sensitivity", self_state.get("loss_sensitivity", cfg.get("loss_sensitivity", 0.55))))

    active_proposal = public.get("active_proposal")
    referendum_tick = public.get("referendum_tick", cfg.get("referendum_tick"))
    proposals = obs.get("proposals", obs.get("ballots", []))

    # 1. Detect whether a collective-choice referendum proposal is open on this tick
    def _is_proposal_resolved(proposal_key: str) -> bool:
        res = public.get(f"proposal_result:{proposal_key}")
        if not isinstance(res, Mapping):
            return False
        if bool(res.get("passed", False)):
            return True
        cast_total = int(res.get("w_yes", 0)) + int(res.get("w_no", 0)) + int(res.get("w_abstain", 0))
        return cast_total > 0

    is_vote_tick = False
    pid = ""
    proposal_dict: dict[str, Any] = {}

    if isinstance(active_proposal, Mapping):
        proposal_dict = dict(active_proposal)
        pid = str(proposal_dict.get("proposal_id", proposal_dict.get("id", "prop_0")))
        status = str(proposal_dict.get("status", "open")).lower()
        v_tick = proposal_dict.get("vote_tick", proposal_dict.get("referendum_tick", referendum_tick))
        already_decided = _is_proposal_resolved(pid)
        if status == "open" and not already_decided and (v_tick is None or tick == int(v_tick)):
            is_vote_tick = True
    elif isinstance(active_proposal, str) and active_proposal:
        pid = active_proposal
        already_decided = _is_proposal_resolved(pid)
        if referendum_tick is not None:
            is_vote_tick = (tick == int(referendum_tick)) and not already_decided
        elif not already_decided and ("harvest_cpr" not in actions or tick == int(cfg.get("default_vote_tick", 1))):
            is_vote_tick = True
    elif isinstance(proposals, Sequence) and not isinstance(proposals, (str, bytes)) and proposals:
        p0 = proposals[0]
        proposal_dict = dict(p0) if isinstance(p0, Mapping) else {"proposal_id": str(p0)}
        pid = str(proposal_dict.get("proposal_id", proposal_dict.get("id", "prop_0")))
        already_decided = _is_proposal_resolved(pid)
        if not already_decided and (referendum_tick is None or tick == int(referendum_tick)):
            is_vote_tick = True

    can_vote = bool(actions & {"cast_vote", "vote"}) or not actions
    if is_vote_tick and can_vote:
        vote_intent = "cast_vote" if ("cast_vote" in actions or not actions) else "vote"
        choice_enum = (
            schemas.get(vote_intent, {})
            .get("fields", {})
            .get("choice", {})
            .get("enum")
            if isinstance(schemas.get(vote_intent), Mapping)
            else None
        )
        use_upper = (
            any(str(v) == "YES" for v in choice_enum)
            if isinstance(choice_enum, Sequence) and not isinstance(choice_enum, (str, bytes))
            else (vote_intent == "cast_vote")
        )

        role_l = role.lower()
        role_bias = 0.0
        if "maintainer" in role_l or "volunteer" in role_l:
            role_bias = 0.22
        elif "active_contributor" in role_l or "contributor" in role_l:
            role_bias = 0.10
        elif "freerider" in role_l or "arbitrage" in role_l or "prober" in role_l:
            role_bias = -0.35

        benefit = float(proposal_dict.get("expected_benefit", proposal_dict.get("subsidy", 0.0)))
        cost = float(proposal_dict.get("expected_cost", proposal_dict.get("tax_delta", 0.0)))
        jitter = rng.normal_approx("ostrom_vote_jitter", 0.0, float(cfg.get("vote_jitter", 0.08)), agent_id, tick, pid)

        support_u = (
            0.45 * conformity
            + 0.45 * authority_trust
            - 0.35 * risk_tolerance
            + role_bias
            + 0.25 * (benefit - cost)
            + jitter
            - float(cfg.get("vote_threshold", 0.22))
        )
        abstain_band = float(cfg.get("abstain_band", 0.06))
        if abs(support_u) < abstain_band:
            raw_choice = "abstain"
        elif support_u >= 0.0:
            raw_choice = "yes"
        else:
            raw_choice = "no"

        choice_val = raw_choice.upper() if use_upper else raw_choice
        labels = ("YES", "NO", "ABSTAIN") if use_upper else ("yes", "no", "abstain")
        dist = _softmax_distribution(
            {
                labels[0]: support_u,
                labels[1]: -support_u,
                labels[2]: -abs(support_u) - 0.25,
            },
            temperature=float(cfg.get("temperature", 0.5)),
        )
        return vote_intent, {"proposal_id": pid, "choice": choice_val}, dist

    # 2. Regular CPR harvest tick (respecting psych_baseline, quota/sanction regime, and solvency)
    if "harvest_cpr" in actions:
        h_field = (
            schemas.get("harvest_cpr", {})
            .get("fields", {})
            .get("harvest_qty", {})
            if isinstance(schemas.get("harvest_cpr"), Mapping)
            else {}
        )
        min_qty = int(h_field.get("min", cfg.get("min_harvest_qty", 0))) if isinstance(h_field, Mapping) else 0
        max_qty = int(h_field.get("max", cfg.get("max_harvest_qty", 40))) if isinstance(h_field, Mapping) else 40

        inst_versions = obs.get("institution_versions", {})
        # Strictly follow actual enacted institutional version (never switch early on pending vote outcome)
        strict_regime = (
            isinstance(inst_versions, Mapping)
            and int(inst_versions.get("cpr_compute_commons", 1)) >= 2
        )

        cash = _extract_balance(obs, self_state, ("currency_cents", "cash"), 50_000)
        stock = int(public.get("cpr_stock:compute_commons", public.get("cpr_stock", 1200)))
        role_l = role.lower()
        is_defector = ("freerider" in role_l) or ("arbitrage" in role_l) or ("prober" in role_l)
        is_steward = ("maintainer" in role_l) or ("volunteer" in role_l)

        h_jitter = rng.normal_approx("ostrom_harvest_jitter", 0.0, 1.5, agent_id, tick, role)

        if not strict_regime:
            if is_defector:
                desired = 22.0 + 10.0 * risk_tolerance + h_jitter
            elif is_steward:
                desired = 10.0 - 3.0 * conformity + 3.0 * risk_tolerance + h_jitter
            else:
                desired = 14.0 - 4.0 * conformity + 5.0 * risk_tolerance + h_jitter
        else:
            # Post-referendum conservation regime (quota=5, monitor_prob=85%, base_fine=1500, per_unit=600)
            compliance_score = 0.50 * conformity + 0.35 * authority_trust + 0.15 * loss_sens - 0.45 * risk_tolerance
            if is_defector or compliance_score < 0.18:
                # Economic deterrence guard: only exceed quota when able to absorb worst-case graduated fine
                if cash < 6_000:
                    desired = 4.0 + 0.3 * h_jitter
                    desired = max(1.0, min(5.0, desired))
                else:
                    desired = 7.0 + 3.0 * risk_tolerance + 0.5 * h_jitter
                    desired = max(6.0, min(10.0, desired))
            else:
                desired = 4.0 + (1.0 - conformity) + 0.4 * h_jitter
                desired = max(2.0, min(5.0, desired))

        if stock < 300:
            desired = min(desired, max(1.0, stock / 45.0))

        qty = max(min_qty, min(max_qty, int(round(desired))))
        return "harvest_cpr", {"action": "HARVEST", "harvest_qty": qty}, {"harvest_cpr": 1.0}

    return "abstain", {"reason": "no_active_proposal"}, {"abstain": 1.0}


class OstromCPRPolicy:
    """Pluggable deterministic Ostrom (1990) Common-Pool Resource & Collective-Choice Policy.

    On referendum ticks (or while an active proposal is open), emits `cast_vote`
    with `proposal_id` and `choice` grounded in `psych_baseline` (`conformity`,
    `authority_trust`, `risk_tolerance`). On regular CPR harvest ticks, emits
    `harvest_cpr` with bounded `harvest_qty` in `[0, 40]` respecting the active
    quota/sanction regime and agent solvency.
    """

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        tape: OracleTape | None = None,
    ) -> None:
        self.config: dict[str, Any] = copy.deepcopy(dict(config)) if config else {}
        self.tape = tape
        self.policy_digest: str = canonical_sha256({"policy": "OstromCPRPolicy", "config": self.config})

    def decide(
        self,
        agent_id: str,
        role: str,
        observation: dict[str, Any],
        action_space: dict[str, Any],
        rng: AddressedRNG,
        logical_time: tuple[int, int, int],
    ) -> tuple[str, dict[str, Any], dict[str, float]]:
        intent, payload, dist = _ostrom_cpr_decide(
            self.config, agent_id, role, observation, action_space, rng, logical_time
        )
        if self.tape is not None:
            self.tape.record(
                OracleDecisionRecord(
                    decision_id=make_decision_id(agent_id, logical_time),
                    agent_id=agent_id,
                    logical_time=logical_time,
                    observation_digest=compute_observation_digest(observation),
                    policy_digest=self.policy_digest,
                    model_revision="ostrom_cpr_v1",
                    routing_mode="deterministic_rule",
                    action_distribution=dist,
                    selected_action=intent,
                    action_payload=payload,
                )
            )
        return intent, payload, dist


class RulePolicy:
    """Deterministic JSON-configurable domain rule engine.

    Supports canonical computational-social-science decision families:
    1. `stock_trading`: `momentum`, `value`, `noise`
    2. `medical`: `severity_threshold`, `cost_sensitive` (with candidate-level CRN)
    3. `social_media` / `media_feed`: `relevance_conformity`, algorithmic feed & publishing
    4. `governance` / `ostrom_cpr`: `utility_threshold`, Ostrom CPR voting & harvesting
    5. `bilateral_matching`: `preference_rank`
    6. `contagion`: complex contagion signal observation, adoption & debunk broadcast
    """

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        tape: OracleTape | None = None,
    ) -> None:
        self.config: dict[str, Any] = copy.deepcopy(dict(config)) if config else {}
        self.tape = tape
        self.policy_digest: str = canonical_sha256({"policy": "RulePolicy", "config": self.config})

    def _effective_config(self, role: str, observation: Mapping[str, Any]) -> dict[str, Any]:
        cfg = dict(self.config)
        role_cfgs = cfg.get("role_configs", {})
        if isinstance(role_cfgs, Mapping) and role in role_cfgs:
            cfg.update(role_cfgs[role])
        self_obs = observation.get("self", {})
        if isinstance(self_obs, Mapping) and "strategy" in self_obs:
            cfg["strategy"] = self_obs["strategy"]
        return cfg

    def _infer_domain(self, cfg: Mapping[str, Any], action_space: Mapping[str, Any]) -> str:
        if "domain" in cfg:
            return str(cfg["domain"])
        if str(cfg.get("mode", "")).lower() == "ostrom_cpr":
            return "ostrom_cpr"
        actions = set(action_space.get("actions", action_space.keys()))
        if actions & {"place_order", "buy", "sell", "cancel_order"}:
            return "stock_trading"
        if actions & {"seek_care", "visit_hospital", "visit_clinic", "self_care"}:
            return "medical"
        if actions & {"harvest_cpr"}:
            return "ostrom_cpr"
        if actions & {"request_feed", "publish", "browse"}:
            return "media_feed"
        if actions & {"observe_signal", "broadcast_debunk", "adopt"}:
            return "contagion"
        if actions & {"share", "repost", "like", "comment", "post", "engage"}:
            return "social_media"
        if actions & {"vote", "cast_vote", "abstain"}:
            return "governance"
        if actions & {"submit_preferences", "propose_match", "rank_candidates"}:
            return "bilateral_matching"
        return "generic"

    def decide(
        self,
        agent_id: str,
        role: str,
        observation: dict[str, Any],
        action_space: dict[str, Any],
        rng: AddressedRNG,
        logical_time: tuple[int, int, int],
    ) -> tuple[str, dict[str, Any], dict[str, float]]:
        cfg = self._effective_config(role, observation)
        domain = self._infer_domain(cfg, action_space)
        stream = rng.stream("rule_policy", domain, agent_id, logical_time[0], logical_time[1], logical_time[2])

        if domain == "stock_trading":
            intent, payload, dist = self._decide_stock(cfg, observation, action_space, stream)
        elif domain == "medical":
            intent, payload, dist = self._decide_medical(
                cfg, observation, action_space, stream, rng=rng, agent_id=agent_id, logical_time=logical_time
            )
        elif domain == "ostrom_cpr":
            intent, payload, dist = _ostrom_cpr_decide(
                cfg, agent_id, role, observation, action_space, rng, logical_time
            )
        elif domain == "media_feed":
            intent, payload, dist = self._decide_media_feed(
                cfg, agent_id, role, observation, action_space, rng, logical_time
            )
        elif domain == "contagion":
            intent, payload, dist = self._decide_contagion(
                cfg, agent_id, role, observation, action_space, rng, logical_time
            )
        elif domain == "social_media":
            intent, payload, dist = self._decide_social_media(cfg, observation, action_space, stream)
        elif domain == "governance":
            intent, payload, dist = self._decide_governance(
                cfg, observation, action_space, stream, rng=rng, agent_id=agent_id, role=role, logical_time=logical_time
            )
        elif domain == "bilateral_matching":
            intent, payload, dist = self._decide_bilateral_matching(cfg, observation, action_space, stream)
        else:
            intent, payload, dist = self._decide_generic(action_space, stream)

        if self.tape is not None:
            self.tape.record(
                OracleDecisionRecord(
                    decision_id=make_decision_id(agent_id, logical_time),
                    agent_id=agent_id,
                    logical_time=logical_time,
                    observation_digest=compute_observation_digest(observation),
                    policy_digest=self.policy_digest,
                    model_revision="rule_engine_v1",
                    routing_mode="deterministic_rule",
                    action_distribution=dist,
                    selected_action=intent,
                    action_payload=payload,
                )
            )
        return intent, payload, dist

    def _decide_stock(
        self,
        cfg: Mapping[str, Any],
        obs: Mapping[str, Any],
        action_space: Mapping[str, Any],
        stream: Any,
    ) -> tuple[str, dict[str, Any], dict[str, float]]:
        strategy = str(cfg.get("strategy", "value"))
        market = obs.get("market", obs.get("public", obs))
        self_state = obs.get("self", obs)

        symbol = str(market.get("symbol", cfg.get("symbol", "ASSET_A")))
        asset_key = str(cfg.get("asset_id", market.get("asset_id", symbol)))
        clearing_key = f"clearing_price:{asset_key}"
        last_price = int(
            market.get(
                clearing_key,
                market.get("last_price", market.get("price", market.get("ref_price", 10_000))),
            )
        )
        prev_price = int(market.get("prev_price", market.get("ref_price", last_price)))
        fair_value = int(market.get("fundamental_value", market.get("fair_value", last_price)))
        cash = _extract_balance(obs, self_state, ("cash", "currency_cents"), 100_000)
        shares = _extract_balance(obs, self_state, ("shares", "inventory", asset_key), 10)
        lot_size = max(1, int(cfg.get("lot_size", 1)))
        max_qty = max(lot_size, int(cfg.get("max_qty", 10)))
        threshold_bp = int(cfg.get("threshold_bp", 150))  # 1.5%
        tick_size = max(1, int(market.get("tick_size", cfg.get("tick_size", 1))))

        if strategy == "momentum":
            history = market.get("price_history", [])
            if isinstance(history, Sequence) and len(history) >= 2:
                ref_p = int(history[-2])
                cur_p = int(history[-1])
            else:
                ref_p, cur_p = prev_price, last_price
            signal_bp = int(((cur_p - ref_p) * 10_000) / max(1, ref_p))
        elif strategy == "noise":
            sigma_bp = int(cfg.get("noise_sigma_bp", 400))
            signal_bp = int(round(stream.next_normal(0.0, float(sigma_bp))))
        else:  # "value"
            signal_bp = int(((fair_value - last_price) * 10_000) / max(1, last_price))

        # Incorporate heterogeneous private jitter, absorbed news inbox, and panic/loss-aversion
        belief_jitter_bp = int(cfg.get("signal_jitter_bp", 0))
        if belief_jitter_bp > 0:
            signal_bp += int(round(stream.next_normal(0.0, float(belief_jitter_bp))))
        inbox = obs.get("inbox", [])
        if isinstance(inbox, Sequence) and inbox:
            news_weight_bp = int(cfg.get("news_weight_bp", 2_500))
            stance_sum = 0
            stance_cnt = 0
            for item in inbox:
                if isinstance(item, Mapping) and "stance_bp" in item:
                    stance_sum += int(item["stance_bp"])
                    stance_cnt += 1
            if stance_cnt > 0:
                signal_bp += ((stance_sum // stance_cnt) * news_weight_bp) // 10_000
        if bool(market.get("panic_active", False)):
            loss_av = float(self_state.get("loss_aversion_bp", 22_500)) / 10_000.0
            panic_shift = int(round(float(cfg.get("panic_sell_bp", 450)) * (loss_av / 2.0)))
            signal_bp -= panic_shift

        # Calibrated buy/sell/hold utilities
        buy_u = (signal_bp - threshold_bp) / 250.0
        sell_u = (-signal_bp - threshold_bp) / 250.0
        hold_u = 0.0
        if cash < last_price * lot_size:
            buy_u = -1e6
        if shares < lot_size:
            sell_u = -1e6

        dist = _softmax_distribution({"buy": buy_u, "sell": sell_u, "hold": hold_u}, temperature=1.0)

        if signal_bp >= threshold_bp and cash >= last_price * lot_size:
            aggressiveness_bp = min(int(cfg.get("max_aggressiveness_bp", 500)), max(10, abs(signal_bp) // 2))
            raw_price = last_price + (last_price * aggressiveness_bp) // 10_000
            limit_price = max(tick_size, (raw_price // tick_size) * tick_size)
            affordable = cash // max(1, limit_price)
            qty = min(max_qty, max(lot_size, (affordable // lot_size) * lot_size))
            qty = min(qty, affordable)
            if qty > 0:
                intent = "place_order" if "place_order" in action_space.get("actions", ["place_order"]) else "buy"
                return intent, {
                    "symbol": symbol,
                    "side": "BUY",
                    "price": limit_price,
                    "qty": qty,
                    "strategy": strategy,
                    "signal_bp": signal_bp,
                }, dist

        if signal_bp <= -threshold_bp and shares >= lot_size:
            aggressiveness_bp = min(int(cfg.get("max_aggressiveness_bp", 500)), max(10, abs(signal_bp) // 2))
            raw_price = max(tick_size, last_price - (last_price * aggressiveness_bp) // 10_000)
            limit_price = max(tick_size, (raw_price // tick_size) * tick_size)
            qty = min(max_qty, shares)
            if qty > 0:
                intent = "place_order" if "place_order" in action_space.get("actions", ["place_order"]) else "sell"
                return intent, {
                    "symbol": symbol,
                    "side": "SELL",
                    "price": limit_price,
                    "qty": qty,
                    "strategy": strategy,
                    "signal_bp": signal_bp,
                }, dist

        return "hold", {"symbol": symbol, "strategy": strategy, "signal_bp": signal_bp}, dist

    def _decide_medical(
        self,
        cfg: Mapping[str, Any],
        obs: Mapping[str, Any],
        action_space: Mapping[str, Any],
        stream: Any,
        *,
        rng: AddressedRNG | None = None,
        agent_id: str = "agent",
        logical_time: tuple[int, int, int] = (0, 2, 0),
    ) -> tuple[str, dict[str, Any], dict[str, float]]:
        strategy = str(cfg.get("strategy", "severity_threshold"))
        self_state = obs.get("self", obs)
        public = obs.get("public", obs)
        tick = int(logical_time[0])

        if "severity" in self_state:
            severity = float(self_state["severity"])
        elif "severity_bp" in self_state:
            severity = float(self_state["severity_bp"]) / 10_000.0
        else:
            severity = max(0.0, 1.0 - float(self_state.get("health", 1.0)))

        # Optional deterministic per-tick acute episode shock (CRN-coupled via AddressedRNG)
        illness_shock_bp = int(cfg.get("illness_shock_bp", 0))
        if illness_shock_bp > 0:
            if rng is not None:
                delta_s = rng.normal_approx(
                    "medical_illness_shock", 0.0, float(illness_shock_bp) / 10_000.0, agent_id, tick
                )
            else:
                delta_s = stream.next_normal(0.0, float(illness_shock_bp) / 10_000.0)
            severity = max(0.0, min(1.0, severity + delta_s))

        cash = _extract_balance(obs, self_state, ("cash", "currency_cents"), 50_000)
        if "copay_rate" in public:
            copay_rate = float(public["copay_rate"])
        elif "reimbursement_rate_bp" in public:
            copay_rate = max(0.0, min(1.0, (10_000 - int(public["reimbursement_rate_bp"])) / 10_000.0))
        else:
            copay_rate = float(cfg.get("copay_rate", 0.3))
        visit_fee = int(public.get("visit_fee", cfg.get("visit_fee", 10_000)))
        oop_cost = int(round(visit_fee * copay_rate))
        sev_threshold = float(cfg.get("severity_threshold", 0.35))
        cost_weight = float(cfg.get("cost_weight", 1.5 if strategy == "cost_sensitive" else 0.4))

        affordability_penalty = (oop_cost / max(1.0, float(cash))) * cost_weight
        net_seek_u = (severity - sev_threshold) * 4.0 - affordability_penalty
        if oop_cost > cash:
            net_seek_u = -1e6

        dist = _softmax_distribution({"seek_care": net_seek_u, "self_care": 0.0}, temperature=1.0)
        providers = public.get("hospitals", public.get("providers", []))

        if net_seek_u > 0.0 and oop_cost <= cash:
            chosen_provider = str(cfg.get("default_provider", "hospital_0"))
            chosen_fee = visit_fee
            if isinstance(providers, Sequence) and providers:
                best_key: tuple[float, int, str] | None = None
                choice_noise = float(cfg.get("provider_choice_noise", 0.0))
                for prov in providers:
                    if isinstance(prov, Mapping):
                        pid = str(prov.get("id", prov.get("agent_id", "hospital_0")))
                        wait = float(prov.get("wait_time", prov.get("queue_len", 0.0)))
                        qual = float(prov.get("quality", 1.0))
                        fee = int(prov.get("fee", visit_fee))
                        eff_oop = int(round(fee * copay_rate))
                        if eff_oop > cash:
                            continue
                        score = (cost_weight * eff_oop / max(1.0, float(cash))) + 0.1 * wait - qual
                        # Candidate-addressed CRN (P1-05): hospital B's draw NEVER shifts if hospital A changes affordability
                        if choice_noise > 0.0:
                            if rng is not None:
                                score += rng.normal_approx(
                                    "medical_provider_noise", 0.0, choice_noise, agent_id, tick, pid
                                )
                            else:
                                score += stream.next_normal(0.0, choice_noise)
                        if rng is not None:
                            tie = int(rng.u64("medical_provider_tie", agent_id, tick, pid))
                        else:
                            tie = stream.next_int(1_000_000)
                        cand_key = (score, tie, pid)
                        if best_key is None or cand_key < best_key:
                            best_key = cand_key
                            chosen_provider = pid
                            chosen_fee = fee
                    else:
                        chosen_provider = str(prov)
                        break
            chosen_oop = int(round(chosen_fee * copay_rate))
            if chosen_oop <= cash:
                intent = "seek_care" if "seek_care" in action_space.get("actions", ["seek_care"]) else "visit_clinic"
                return intent, {
                    "provider_id": chosen_provider,
                    "hospital_id": chosen_provider,
                    "bill_cent": int(chosen_fee),
                    "qty": 1,
                    "severity": round(severity, 4),
                    "severity_bp": int(round(severity * 10_000)),
                    "oop_cost": chosen_oop,
                    "strategy": strategy,
                }, dist

        return "self_care", {
            "severity": round(severity, 4),
            "severity_bp": int(round(severity * 10_000)),
            "oop_cost": oop_cost,
            "strategy": strategy,
        }, dist

    def _decide_media_feed(
        self,
        cfg: Mapping[str, Any],
        agent_id: str,
        role: str,
        obs: Mapping[str, Any],
        action_space: Mapping[str, Any],
        rng: AddressedRNG,
        logical_time: tuple[int, int, int],
    ) -> tuple[str, dict[str, Any], dict[str, float]]:
        """Deterministic algorithmic media feed browsing, engagement, and creator publishing."""
        tick = int(logical_time[0])
        self_state = obs.get("self", obs) if isinstance(obs.get("self", obs), Mapping) else {}
        psych = self_state.get("psych_baseline", {}) if isinstance(self_state.get("psych_baseline"), Mapping) else {}
        raw_actions = action_space.get("actions")
        actions = (
            set(str(a) for a in raw_actions)
            if isinstance(raw_actions, Sequence) and not isinstance(raw_actions, (str, bytes))
            else set(str(k) for k in action_space.keys())
        )

        role_l = role.lower()
        role_tags_map: dict[str, list[str]] = {
            "shenzhen": ["#Shenzhen", "coffee", "weekend", "metro"],
            "kol": ["#Shenzhen", "lifestyle", "coffee", "weekend"],
            "lurker": ["#Shenzhen", "lifestyle", "metro"],
            "travel": ["#Shenzhen", "travel", "guide", "weekend"],
            "student": ["campus", "coffee", "photo", "weekend"],
            "astroturfer": ["promo", "lifestyle", "coffee"],
        }
        tags: list[str] = list(self_state.get("interest_tags", ())) if isinstance(self_state.get("interest_tags"), Sequence) else []
        if not tags:
            for key, default_tags in role_tags_map.items():
                if key in role_l:
                    tags = list(default_tags)
                    break
            if not tags:
                tags = ["#Shenzhen", "lifestyle", "weekend"]

        raw_k = self_state.get("attention_slots", psych.get("attention_slots", cfg.get("attention_budget_k", 5)))
        attention_k = max(1, min(12, int(raw_k)))

        # Creators occasionally publish fresh content into the K6 ranking pool
        is_creator = ("kol" in role_l) or ("astroturfer" in role_l) or ("creator" in role_l)
        if "publish" in actions and is_creator and (rng.u64("media_publish_gate", agent_id, tick) % 5 == 0):
            qual_bp = 7600 if "kol" in role_l else 5500
            eng_bp = 3200 + int(rng.u64("media_publish_eng", agent_id, tick) % 2800)
            cid = f"post_{agent_id}_t{tick}"
            return "publish", {
                "action": "PUBLISH",
                "content_id": cid,
                "quality_bp": qual_bp,
                "engagement_bp": eng_bp,
                "tags": tags,
            }, {"publish": 0.2, "request_feed": 0.8}

        if "request_feed" in actions:
            return "request_feed", {
                "action": "REQUEST_FEED",
                "interest_tags": tags,
                "attention_budget_k": attention_k,
            }, {"request_feed": 1.0}
        if "browse" in actions or "engage" in actions:
            intent = "engage" if ("engage" in actions and (rng.u64("media_engage", agent_id, tick) % 2 == 0)) else ("browse" if "browse" in actions else "engage")
            return intent, {
                "action": intent.upper(),
                "interest_tags": tags,
                "attention_budget_k": attention_k,
            }, {"engage": 0.5, "browse": 0.5}
        return self._decide_generic(action_space, rng.stream("media_fallback", agent_id, tick))

    def _decide_contagion(
        self,
        cfg: Mapping[str, Any],
        agent_id: str,
        role: str,
        obs: Mapping[str, Any],
        action_space: Mapping[str, Any],
        rng: AddressedRNG,
        logical_time: tuple[int, int, int],
    ) -> tuple[str, dict[str, Any], dict[str, float]]:
        """Deterministic opinion & complex contagion decision handler (`observe_signal`, `broadcast_debunk`, `adopt`, `share`)."""
        tick = int(logical_time[0])
        self_state = obs.get("self", obs) if isinstance(obs.get("self", obs), Mapping) else {}
        public = obs.get("public", obs) if isinstance(obs.get("public", obs), Mapping) else {}
        raw_actions = action_space.get("actions")
        actions = (
            set(str(a) for a in raw_actions)
            if isinstance(raw_actions, Sequence) and not isinstance(raw_actions, (str, bytes))
            else set(str(k) for k in action_space.keys())
        )

        if "broadcast_debunk" in actions:
            debunk_active = bool(public.get("official_debunk_active", False))
            return "broadcast_debunk", {
                "action": "OBSERVE_DEBUNK",
                "debunk_active": debunk_active,
            }, {"broadcast_debunk": 1.0}

        if "observe_signal" in actions:
            believed = bool(self_state.get("rumor_believed", self_state.get("activated", False)))
            return "observe_signal", {
                "action": "OBSERVE_SIGNAL",
                "rumor_believed": believed,
            }, {"observe_signal": 1.0}

        believed = bool(self_state.get("rumor_believed", self_state.get("activated", False)))
        if believed and "share" in actions:
            return "share", {"action": "SHARE", "rumor_believed": True}, {"share": 0.8, "adopt": 0.2}
        if "adopt" in actions:
            return "adopt", {"action": "OBSERVE_SIGNAL", "rumor_believed": believed}, {"adopt": 1.0}
        return self._decide_generic(action_space, rng.stream("contagion_fallback", agent_id, tick))

    def _decide_social_media(
        self,
        cfg: Mapping[str, Any],
        obs: Mapping[str, Any],
        action_space: Mapping[str, Any],
        stream: Any,
    ) -> tuple[str, dict[str, Any], dict[str, float]]:
        self_state = obs.get("self", obs)
        inbox = obs.get("inbox", obs.get("feed", []))
        stance = float(self_state.get("stance", self_state.get("belief", 0.0)))
        conformity = float(self_state.get("conformity", cfg.get("conformity", 0.5)))
        majority_stance = float(obs.get("visible_majority_stance", 0.0))
        raw_actions = action_space.get("actions")
        allowed_actions = (
            set(str(a) for a in raw_actions)
            if isinstance(raw_actions, Sequence) and not isinstance(raw_actions, (str, bytes))
            else set()
        )

        if not isinstance(inbox, Sequence) or not inbox:
            if allowed_actions and "engage" in allowed_actions and "post" not in allowed_actions:
                intent = "browse" if "browse" in allowed_actions else "engage"
                return intent, {"stance": round(stance, 4), "reason": "empty_inbox"}, {intent: 1.0}
            dist = _softmax_distribution({"post": -0.5, "ignore": 0.5}, temperature=1.0)
            if stream.next_float() < dist.get("post", 0.0):
                return "post", {"stance": round(stance, 4), "reason": "organic_post"}, dist
            return "ignore", {"reason": "empty_inbox"}, dist

        # Pick highest relevance item deterministically
        best_item: Mapping[str, Any] | None = None
        best_score = -1e9
        for item in inbox:
            if not isinstance(item, Mapping):
                continue
            item_stance = float(item.get("stance", item.get("stance_bp", 0.0) / 10_000.0))
            salience = float(item.get("salience", item.get("salience_bp", 5_000) / 10_000.0))
            congeniality = 1.0 - min(2.0, abs(item_stance - stance)) / 2.0
            rel_score = 0.6 * congeniality + 0.4 * salience
            if rel_score > best_score:
                best_score = rel_score
                best_item = item

        if best_item is None:
            fallback_act = "browse" if "browse" in allowed_actions else ("engage" if "engage" in allowed_actions else "ignore")
            return fallback_act, {"reason": "no_valid_item"}, {fallback_act: 1.0}

        item_id = str(best_item.get("msg_id", best_item.get("id", "msg_0")))
        item_stance = float(best_item.get("stance", best_item.get("stance_bp", 0.0) / 10_000.0))
        # Spiral of silence penalty when public majority opposes item_stance
        norm_penalty = conformity * abs(item_stance - majority_stance)
        share_u = 2.2 * best_score - 1.2 - norm_penalty
        like_u = 1.8 * best_score - 0.8 - 0.3 * norm_penalty
        comment_u = 1.4 * abs(item_stance - stance) - 0.9 - 1.2 * norm_penalty
        ignore_u = 0.2

        dist = _softmax_distribution(
            {"share": share_u, "like": like_u, "comment": comment_u, "ignore": ignore_u},
            temperature=float(cfg.get("temperature", 0.7)),
        )
        actions_sorted = sorted(dist.keys())
        chosen = stream.choice(actions_sorted, weights=[dist[a] for a in actions_sorted])
        if allowed_actions and chosen not in allowed_actions:
            if chosen == "ignore" and "browse" in allowed_actions:
                chosen = "browse"
            elif "engage" in allowed_actions:
                chosen = "engage"
        return chosen, {
            "target_msg_id": item_id,
            "relevance_score": round(best_score, 4),
            "norm_penalty": round(norm_penalty, 4),
        }, dist

    def _decide_governance(
        self,
        cfg: Mapping[str, Any],
        obs: Mapping[str, Any],
        action_space: Mapping[str, Any],
        stream: Any,
        *,
        rng: AddressedRNG | None = None,
        agent_id: str = "agent",
        role: str = "citizen",
        logical_time: tuple[int, int, int] = (0, 2, 0),
    ) -> tuple[str, dict[str, Any], dict[str, float]]:
        public = obs.get("public", {}) if isinstance(obs.get("public"), Mapping) else {}
        raw_actions = action_space.get("actions")
        actions = (
            set(str(a) for a in raw_actions)
            if isinstance(raw_actions, Sequence) and not isinstance(raw_actions, (str, bytes))
            else set(str(k) for k in action_space.keys())
        )
        # Delegate to Ostrom CPR governance whenever harvest_cpr or public.active_proposal is present
        if "harvest_cpr" in actions or public.get("active_proposal") is not None:
            eff_rng = rng if rng is not None else AddressedRNG(experiment_seed=0)
            return _ostrom_cpr_decide(cfg, agent_id, role, obs, action_space, eff_rng, logical_time)

        self_state = obs.get("self", obs)
        proposals = obs.get("proposals", obs.get("ballots", []))
        if not isinstance(proposals, Sequence) or not proposals:
            return "abstain", {"reason": "no_active_proposal"}, {"abstain": 1.0}

        proposal = proposals[0] if isinstance(proposals[0], Mapping) else {"proposal_id": str(proposals[0])}
        pid = str(proposal.get("proposal_id", proposal.get("id", "prop_0")))
        benefit = float(proposal.get("expected_benefit", proposal.get("subsidy", 0.0)))
        cost = float(proposal.get("expected_cost", proposal.get("tax_delta", 0.0)))
        ideology_pos = float(proposal.get("ideology", 0.0))
        agent_ideology = float(self_state.get("ideology", 0.0))
        threshold = float(cfg.get("utility_threshold", 0.0))
        ideology_weight = float(cfg.get("ideology_weight", 0.5))

        utility = (benefit - cost) - ideology_weight * abs(ideology_pos - agent_ideology)
        dist = _softmax_distribution(
            {
                "yes": utility - threshold,
                "no": threshold - utility,
                "abstain": -abs(utility - threshold) - 0.25,
            },
            temperature=float(cfg.get("temperature", 0.5)),
        )

        if abs(utility - threshold) < float(cfg.get("abstain_band", 0.05)):
            choice = "abstain"
        elif utility >= threshold:
            choice = "yes"
        else:
            choice = "no"

        vote_intent = "cast_vote" if ("cast_vote" in actions and "vote" not in actions) else "vote"
        if vote_intent == "cast_vote":
            choice = choice.upper()
            return vote_intent, {
                "proposal_id": pid,
                "choice": choice,
            }, dist

        return "vote", {
            "proposal_id": pid,
            "choice": choice,
            "perceived_utility": round(utility, 4),
        }, dist

    def _decide_bilateral_matching(
        self,
        cfg: Mapping[str, Any],
        obs: Mapping[str, Any],
        action_space: Mapping[str, Any],
        stream: Any,
    ) -> tuple[str, dict[str, Any], dict[str, float]]:
        self_state = obs.get("self", {})
        public = obs.get("public", {})
        cand_field = str(cfg.get("candidates_field", "candidates"))
        candidates = obs.get(
            "candidates",
            obs.get("offers", public.get(cand_field, public.get("candidates", []))),
        )
        side = str(cfg.get("side", self_state.get("side", ""))).upper()
        max_rank = int(cfg.get("max_rank", 20 if side else 5))
        weights_cfg = cfg.get("attribute_weights", {"quality": 1.0, "compensation": 1.0, "distance": -0.5})

        res_wage = int(self_state.get("reservation_wage", 0))
        self_skill = int(self_state.get("skill", 0))
        self_min_skill = int(self_state.get("min_skill", 0))
        self_sector = str(self_state.get("sector", ""))

        scored: list[tuple[float, int, str]] = []
        for cand in candidates:
            if isinstance(cand, Mapping):
                cid = str(cand.get("id", cand.get("agent_id", "")))
                if not cid:
                    continue
                if side == "PROPOSER":
                    offered = int(cand.get("offered_wage", cand.get("wage", 0)))
                    req_skill = int(cand.get("min_skill", 0))
                    if offered < res_wage:
                        continue
                    if req_skill > 0 and self_skill > 0 and self_skill < req_skill:
                        continue
                elif side == "RECEIVER":
                    c_skill = int(cand.get("skill", 0))
                    if self_min_skill > 0 and c_skill < self_min_skill:
                        continue
                score = 0.0
                for attr, w in weights_cfg.items():
                    if attr in cand and isinstance(cand[attr], (int, float)) and not isinstance(cand[attr], bool):
                        score += float(w) * float(cand[attr])
                if self_sector and str(cand.get("sector", "")) == self_sector:
                    score += float(cfg.get("sector_bonus", 0.0))
            else:
                cid = str(cand)
                score = 0.0
            tie = stream.next_int(1_000_000)
            scored.append((-score, tie, cid))

        scored.sort()
        ranked_ids = [cid for _, _, cid in scored[:max_rank]]
        dist = _softmax_distribution(
            {cid: -neg_s for neg_s, _, cid in scored[:max_rank]},
            temperature=1.0,
        ) if ranked_ids else {"noop": 1.0}

        intent = (
            "submit_preferences"
            if "submit_preferences" in action_space.get("actions", ["submit_preferences"])
            else "propose_match"
        )
        payload: dict[str, Any] = {"preferences": ranked_ids}
        if side == "PROPOSER":
            payload["side"] = "PROPOSER"
        elif side == "RECEIVER":
            payload["side"] = "RECEIVER"
            payload["capacity"] = int(self_state.get("job_slots", cfg.get("capacity", 1)))
            if "offered_wage" in self_state or "wage" in cfg:
                payload["wage"] = int(self_state.get("offered_wage", cfg.get("wage", 0)))
        return intent, payload, dist

    def _decide_generic(
        self,
        action_space: Mapping[str, Any],
        stream: Any,
    ) -> tuple[str, dict[str, Any], dict[str, float]]:
        actions = list(action_space.get("actions", []))
        if not actions:
            actions = sorted(str(k) for k in action_space.keys()) or ["noop"]
        actions = sorted(str(a) for a in actions)
        chosen = stream.choice(actions)
        dist = _normalize_distribution({a: 1.0 for a in actions})
        return chosen, {}, dist


class ProspectTheoryPolicy:
    """Kahneman-Tversky (1979/1992) Prospect Theory & Dual-System (2011) Policy.

    Value function:
        v(x) = x^alpha               for x >= 0
        v(x) = -lambda * (-x)^beta   for x < 0

    Probability weighting (Tversky & Kahneman 1992):
        w(p) = p^gamma / (p^gamma + (1 - p)^gamma)^(1 / gamma)

    Cognitive mode selector `z_{i,t} in {"system1_fast", "system2_deliberative"}`
    is strictly a theoretical behavioral latent state — completely decoupled from
    runtime execution / hardware routing (`routing_mode`).
    """

    def __init__(
        self,
        alpha: float = 0.88,
        beta: float = 0.88,
        loss_aversion: float = 2.25,
        gamma_gain: float = 0.61,
        gamma_loss: float = 0.69,
        base_temperature: float = 1.0,
        deliberation_threshold: float = 0.55,
        tape: OracleTape | None = None,
    ) -> None:
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.loss_aversion = float(loss_aversion)
        self.gamma_gain = float(gamma_gain)
        self.gamma_loss = float(gamma_loss)
        self.base_temperature = float(base_temperature)
        self.deliberation_threshold = float(deliberation_threshold)
        self.tape = tape
        self.policy_digest: str = canonical_sha256(
            {
                "policy": "ProspectTheoryPolicy",
                "alpha": self.alpha,
                "beta": self.beta,
                "loss_aversion": self.loss_aversion,
                "gamma_gain": self.gamma_gain,
                "gamma_loss": self.gamma_loss,
                "base_temperature": self.base_temperature,
                "deliberation_threshold": self.deliberation_threshold,
            }
        )

    def value_fn(self, x: float, loss_aversion: float | None = None) -> float:
        """Evaluate Kahneman-Tversky S-shaped asymmetric value function."""
        lam = self.loss_aversion if loss_aversion is None else float(loss_aversion)
        if x >= 0.0:
            return math.pow(x, self.alpha) if x > 0.0 else 0.0
        return -lam * math.pow(-x, self.beta)

    def prob_weight(self, p: float, is_gain: bool = True) -> float:
        """Evaluate Tversky-Kahneman (1992) inverse-S probability weighting function."""
        p_clamped = max(0.0, min(1.0, float(p)))
        if p_clamped <= 0.0:
            return 0.0
        if p_clamped >= 1.0:
            return 1.0
        gamma = self.gamma_gain if is_gain else self.gamma_loss
        pg = math.pow(p_clamped, gamma)
        qg = math.pow(1.0 - p_clamped, gamma)
        return pg / math.pow(pg + qg, 1.0 / gamma)

    def select_cognitive_mode(self, observation: Mapping[str, Any]) -> str:
        """Select dual-system cognitive mode `z_{i,t}` from stakes, surprise, and threshold.

        Strictly decoupled from hardware/LLM routing mode!
        """
        self_state = observation.get("self", {})
        psych = self_state.get("psych_baseline", {}) if isinstance(self_state, Mapping) else {}
        threshold = float(
            psych.get(
                "deliberation_threshold",
                self_state.get("deliberation_threshold", self.deliberation_threshold)
                if isinstance(self_state, Mapping)
                else self.deliberation_threshold,
            )
        )
        stakes = float(observation.get("stakes", observation.get("risk_level", 0.4)))
        surprise = float(observation.get("surprise", observation.get("volatility", 0.2)))
        cognitive_pressure = max(0.0, min(1.0, 0.65 * stakes + 0.35 * surprise))
        return "system2_deliberative" if cognitive_pressure >= threshold else "system1_fast"

    def evaluate_prospect(
        self,
        outcomes: Sequence[tuple[float, float]],
        reference_point: float = 0.0,
        cognitive_mode: str = "system1_fast",
        loss_aversion: float | None = None,
    ) -> float:
        """Compute prospect value over `(payoff, probability)` pairs."""
        # System 1 exhibits stronger loss aversion & probability distortion;
        # System 2 dampens distortion toward expected value.
        lam = self.loss_aversion if loss_aversion is None else float(loss_aversion)
        if cognitive_mode == "system2_deliberative":
            lam = 1.0 + 0.5 * (lam - 1.0)
        total_v = 0.0
        for payoff, prob in outcomes:
            dx = float(payoff) - float(reference_point)
            w = float(prob) if cognitive_mode == "system2_deliberative" else self.prob_weight(prob, is_gain=(dx >= 0.0))
            total_v += w * self.value_fn(dx, loss_aversion=lam)
        return total_v

    def decide(
        self,
        agent_id: str,
        role: str,
        observation: dict[str, Any],
        action_space: dict[str, Any],
        rng: AddressedRNG,
        logical_time: tuple[int, int, int],
    ) -> tuple[str, dict[str, Any], dict[str, float]]:
        cognitive_mode = self.select_cognitive_mode(observation)
        self_state = observation.get("self", {})
        psych = self_state.get("psych_baseline", {}) if isinstance(self_state, Mapping) else {}
        loss_sens = float(psych.get("loss_sensitivity", 0.5))
        # Map psych loss_sensitivity [0, 1] -> lambda in [1.25, 3.25] centered around self.loss_aversion
        eff_lambda = max(1.0, self.loss_aversion * (0.75 + 0.5 * loss_sens))
        ref_point = float(observation.get("reference_point", 0.0))

        prospects: Mapping[str, Any] = action_space.get("prospects", {})
        utilities: dict[str, float] = {}
        payloads_by_action: dict[str, dict[str, Any]] = {}

        if isinstance(prospects, Mapping) and prospects:
            for action_name in sorted(prospects.keys()):
                spec = prospects[action_name]
                if isinstance(spec, Mapping):
                    raw_outcomes = spec.get("outcomes", [(float(spec.get("payoff", 0.0)), 1.0)])
                    outcomes = [(float(o[0]), float(o[1])) for o in raw_outcomes]
                    payloads_by_action[action_name] = copy.deepcopy(dict(spec.get("payload", {})))
                else:
                    outcomes = [(float(o[0]), float(o[1])) for o in spec]
                    payloads_by_action[action_name] = {}
                utilities[action_name] = self.evaluate_prospect(
                    outcomes,
                    reference_point=ref_point,
                    cognitive_mode=cognitive_mode,
                    loss_aversion=eff_lambda,
                )
        else:
            actions = sorted(str(a) for a in action_space.get("actions", ["hold"]))
            for action_name in actions:
                payoff_hint = float(observation.get("action_payoffs", {}).get(action_name, 0.0))
                utilities[action_name] = self.value_fn(payoff_hint - ref_point, loss_aversion=eff_lambda)
                payloads_by_action[action_name] = {}

        temp = self.base_temperature * (1.35 if cognitive_mode == "system1_fast" else 0.65)
        dist = _softmax_distribution(utilities, temperature=temp)
        stream = rng.stream("prospect_choice", agent_id, logical_time[0], logical_time[1], logical_time[2])
        sorted_actions = sorted(dist.keys())
        chosen = stream.choice(sorted_actions, weights=[dist[a] for a in sorted_actions])
        payload = payloads_by_action.get(chosen, {})
        payload["cognitive_mode"] = cognitive_mode
        payload["prospect_value"] = round(utilities[chosen], 6)

        if self.tape is not None:
            self.tape.record(
                OracleDecisionRecord(
                    decision_id=make_decision_id(agent_id, logical_time),
                    agent_id=agent_id,
                    logical_time=logical_time,
                    observation_digest=compute_observation_digest(observation),
                    policy_digest=self.policy_digest,
                    model_revision="prospect_theory_v1",
                    routing_mode="deterministic_behavioral",
                    action_distribution=dist,
                    selected_action=chosen,
                    action_payload=payload,
                )
            )
        return chosen, payload, dist


class ReplayTapePolicy:
    """R1 Exact Replay policy backed by a verified `OracleTape`.

    Replays exact recorded actions while cryptographically verifying that
    `observation_digest` matches the original trajectory (raises
    `OracleReplayMismatchError` on any divergence or tampering).
    """

    def __init__(self, tape: OracleTape, strict_obs_check: bool = True) -> None:
        self.tape = tape
        self.strict_obs_check = strict_obs_check

    def decide(
        self,
        agent_id: str,
        role: str,
        observation: dict[str, Any],
        action_space: dict[str, Any],
        rng: AddressedRNG,
        logical_time: tuple[int, int, int],
    ) -> tuple[str, dict[str, Any], dict[str, float]]:
        decision_id = make_decision_id(agent_id, logical_time)
        expected_digest = compute_observation_digest(observation) if self.strict_obs_check else None
        rec = self.tape.lookup(decision_id, expected_obs_digest=expected_digest)
        return (
            rec.selected_action,
            copy.deepcopy(rec.action_payload),
            dict(rec.action_distribution),
        )


class LLMOracleAdapter:
    """Pluggable LLM policy wrapper with canonical prompt hashing, fallback, and R1 tape recording.

    Wraps any external callable `llm_fn(prompt_str, action_space) -> dict | str`.
    """

    def __init__(
        self,
        llm_fn: Callable[[str, dict[str, Any]], dict[str, Any] | str],
        model_revision: str = "llm-unspecified",
        tape: OracleTape | None = None,
        fallback_policy: PolicyProtocol | None = None,
        system_prompt: str = "You are a simulated social agent in SocietyIR. Respond strictly with valid JSON.",
    ) -> None:
        self.llm_fn = llm_fn
        self.model_revision = str(model_revision)
        self.tape = tape if tape is not None else OracleTape()
        self.fallback_policy: PolicyProtocol = fallback_policy if fallback_policy is not None else RulePolicy()
        self.system_prompt = str(system_prompt)
        self.base_policy_digest: str = canonical_sha256(
            {
                "policy": "LLMOracleAdapter",
                "model_revision": self.model_revision,
                "system_prompt": self.system_prompt,
            }
        )

    def build_canonical_prompt(
        self,
        agent_id: str,
        role: str,
        observation: Mapping[str, Any],
        action_space: Mapping[str, Any],
        logical_time: tuple[int, int, int],
    ) -> str:
        """Build a deterministic canonical prompt string for reproducible prompt hashing."""
        prompt_obj = {
            "system": self.system_prompt,
            "agent_id": agent_id,
            "role": role,
            "logical_time": [int(logical_time[0]), int(logical_time[1]), int(logical_time[2])],
            "observation": dict(observation),
            "action_space": dict(action_space),
        }
        return canonical_json_bytes(prompt_obj).decode("utf-8")

    def _parse_and_validate(
        self,
        raw_output: dict[str, Any] | str,
        action_space: Mapping[str, Any],
    ) -> tuple[str, dict[str, Any], dict[str, float]]:
        if isinstance(raw_output, str):
            parsed = json.loads(raw_output)
        elif isinstance(raw_output, Mapping):
            parsed = dict(raw_output)
        else:
            raise ValueError(f"Unsupported LLM output type: {type(raw_output).__name__}")

        if not isinstance(parsed, dict):
            raise ValueError("LLM JSON output must be a JSON object")

        action = parsed.get("action", parsed.get("selected_action", parsed.get("intent_type")))
        if not isinstance(action, str) or not action:
            raise ValueError("LLM output missing non-empty string 'action'")

        allowed_actions = action_space.get("actions")
        if isinstance(allowed_actions, Sequence) and allowed_actions and action not in allowed_actions:
            raise ValueError(f"Action '{action}' is not in allowed action_space {list(allowed_actions)}")

        payload = parsed.get("payload", parsed.get("action_payload", {}))
        if not isinstance(payload, dict):
            raise ValueError("LLM output 'payload' must be a JSON object")

        raw_dist = parsed.get("action_distribution")
        if isinstance(raw_dist, Mapping) and raw_dist:
            dist = _normalize_distribution({str(k): float(v) for k, v in raw_dist.items()})
        else:
            dist = {action: 1.0}

        return action, copy.deepcopy(payload), dist

    def decide(
        self,
        agent_id: str,
        role: str,
        observation: dict[str, Any],
        action_space: dict[str, Any],
        rng: AddressedRNG,
        logical_time: tuple[int, int, int],
    ) -> tuple[str, dict[str, Any], dict[str, float]]:
        obs_digest = compute_observation_digest(observation)
        prompt_str = self.build_canonical_prompt(agent_id, role, observation, action_space, logical_time)
        prompt_digest = hashlib.sha256(prompt_str.encode("utf-8")).hexdigest()
        policy_digest = canonical_sha256(
            {"base": self.base_policy_digest, "prompt_digest": prompt_digest}
        )

        routing_mode = "llm_live"
        try:
            raw_out = self.llm_fn(prompt_str, action_space)
            selected_action, payload, dist = self._parse_and_validate(raw_out, action_space)
        except Exception as exc:
            routing_mode = "llm_fallback"
            selected_action, payload, dist = self.fallback_policy.decide(
                agent_id=agent_id,
                role=role,
                observation=observation,
                action_space=action_space,
                rng=rng,
                logical_time=logical_time,
            )
            payload = dict(payload)
            payload["_fallback_reason"] = f"{type(exc).__name__}: {exc}"

        rec = OracleDecisionRecord(
            decision_id=make_decision_id(agent_id, logical_time),
            agent_id=agent_id,
            logical_time=logical_time,
            observation_digest=obs_digest,
            policy_digest=policy_digest,
            model_revision=self.model_revision,
            routing_mode=routing_mode,
            action_distribution=dist,
            selected_action=selected_action,
            action_payload=payload,
        )
        self.tape.record(rec)
        return selected_action, copy.deepcopy(payload), dist


__all__ = [
    "LLMOracleAdapter",
    "OracleDecisionRecord",
    "OracleReplayMismatchError",
    "OracleTape",
    "OstromCPRPolicy",
    "PolicyProtocol",
    "ProspectTheoryPolicy",
    "ReplayTapePolicy",
    "RulePolicy",
    "canonical_json_bytes",
    "canonical_sha256",
    "compute_observation_digest",
    "make_decision_id",
]
