"""Pure functional Phase-5 Feedback & Learning Transition Operators for SocietyIR v1.1.

Learning operators NEVER mutate policy instances and NEVER peek unauthorized global state.
They accept `(agent_id, decision_id, pre_memory, proposal, feedback, spec, node_id)`
and return `list[BehaviorStateDelta]` to be committed atomically by the runtime engine.

Implemented operators:
- `std.learn.ewa@1` (Camerer & Ho 1999 Experience-Weighted Attraction with `N_max` clamp
  and strict `chosen_only` vs authorized `counterfactual_source` boundary)
- `std.learn.aspiration@1` (Simon adaptive aspiration `h_{t+1} = (1 - eta) h_t + eta r_t`)
- `std.learn.bayesian_update@1` (Discrete Bayes posterior update from authorized signal)
- `std.learn.belief_update@1` (Deffuant–Weisbuch / bounded-confidence update from peer messages)
- `std.learn.habit_update@1` (Strict separation of `last_selected`, `last_admitted`, `last_successful`)
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from societyir.behavior.memory import BehaviorMemoryStore
from societyir.behavior.operators import (
    compute_bayesian_posterior,
    compute_bounded_confidence_update,
)
from societyir.behavior.protocol import (
    BehaviorConfigError,
    BehaviorEvaluationError,
    BehaviorStateDelta,
    DecisionProposal,
    FeedbackBundle,
    ensure_finite_float,
)
from societyir.schema.expr_dsl import SafeExprError, SafeExprEvaluator

LEARNING_OPS: frozenset[str] = frozenset(
    {
        "std.learn.ewa@1",
        "std.learn.aspiration@1",
        "std.learn.bayesian_update@1",
        "std.learn.belief_update@1",
        "std.learn.habit_update@1",
    }
)

ALLOWED_COUNTERFACTUAL_SOURCES: frozenset[str] = frozenset(
    {
        "none",
        "observed_payoff_matrix",
        "declared_subjective_model",
        "institution_published_feedback",
    }
)

DEFAULT_EWA_N_MAX: float = 10_000.0


def _feedback_expr_env(
    feedback: FeedbackBundle,
    proposal: DecisionProposal | None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    sel_action = feedback.selected_action_id or (proposal.selected_action_id if proposal else "")
    outcome_status = feedback.outcome_status
    outcome_details = feedback.outcome_details
    if not outcome_status and feedback.outcomes:
        last_o = feedback.outcomes[-1]
        if isinstance(last_o, Mapping):
            outcome_status = str(last_o.get("status", ""))
            if not outcome_details:
                outcome_details = last_o
    fb_dict = {
        "intent_id": feedback.intent_id,
        "institution_id": feedback.institution_id,
        "admitted": feedback.admitted,
        "outcomes": feedback.outcomes,
        "settlement_deltas": feedback.settlement_deltas,
        "realized_reward": feedback.realized_reward,
        "selected_action_id": sel_action,
        "signals": feedback.signals,
        "peer_messages": feedback.peer_messages,
        "successful": feedback.successful,
        "public": feedback.public,
        "outcome_status": outcome_status,
        "outcome_details": outcome_details,
    }
    env: dict[str, Any] = {
        "feedback": fb_dict,
        "outcomes": feedback.outcomes,
        "settlement": feedback.settlement_deltas,
        "signals": feedback.signals,
        "public": feedback.public,
        "self": feedback.self_attrs,
        "successful": bool(feedback.successful) if feedback.successful is not None else False,
        "selected_action_id": sel_action,
        "outcome_status": outcome_status,
        "outcome_details": outcome_details,
        "tick": int(feedback.feedback_time[0]),
        "true": True,
        "false": False,
        "null": None,
    }
    if extra:
        for k, v in extra.items():
            if not k.startswith("_"):
                env[k] = v
    return env


def _extract_reward(
    spec: Mapping[str, Any],
    feedback: FeedbackBundle,
    proposal: DecisionProposal | None,
    evaluator: SafeExprEvaluator,
) -> float | None:
    if "reward_expr" in spec and spec["reward_expr"] is not None:
        env = _feedback_expr_env(feedback, proposal)
        try:
            raw = evaluator.evaluate(str(spec["reward_expr"]), env)
        except SafeExprError as exc:
            if str(spec.get("missing_feedback", "skip_update")) == "skip_update":
                return None
            raise BehaviorEvaluationError(f"Learning reward_expr failed: {exc}") from exc
        if raw is None:
            return None
        return ensure_finite_float(raw, "reward_expr")
    if "reward_asset" in spec and spec["reward_asset"] is not None:
        r_asset = str(spec["reward_asset"])
        if r_asset in feedback.settlement_deltas:
            return ensure_finite_float(feedback.settlement_deltas[r_asset], f"settlement[{r_asset}]")
        return feedback.realized_reward
    return feedback.realized_reward


def validate_learning_spec(
    spec: Mapping[str, Any],
    *,
    evaluator: SafeExprEvaluator | None = None,
) -> None:
    """Statically validate a Phase-5 learning operator specification."""
    ev = evaluator or SafeExprEvaluator()
    if not isinstance(spec, Mapping) or "op" not in spec:
        raise BehaviorConfigError(f"Learning spec must be a mapping with 'op', got {spec!r}")
    op = str(spec["op"])
    if op not in LEARNING_OPS:
        raise BehaviorConfigError(f"Unknown learning operator '{op}'")

    for ek in (
        "reward_expr",
        "signal_expr",
        "signals_expr",
        "peer_belief_expr",
        "subjective_payoff_expr",
        "initial_belief_expr",
    ):
        if ek in spec and spec[ek] is not None:
            try:
                ev.validate(str(spec[ek]))
            except SafeExprError as exc:
                raise BehaviorConfigError(f"Invalid SafeExpr in {op}.{ek}: {exc}") from exc

    if op == "std.learn.ewa@1":
        rho = ensure_finite_float(spec.get("rho", 0.9), "rho")
        phi = ensure_finite_float(spec.get("phi", 0.9), "phi")
        if not (0.0 <= rho <= 1.0) or not (0.0 <= phi <= 1.0):
            raise BehaviorConfigError(f"EWA rho and phi must lie in [0, 1], got rho={rho}, phi={phi}")
        delta = (
            ensure_finite_float(spec["delta_bp"], "delta_bp") / 10_000.0
            if "delta_bp" in spec and spec["delta_bp"] is not None
            else ensure_finite_float(spec.get("delta", 0.0), "delta")
        )
        if not (0.0 <= delta <= 1.0):
            raise BehaviorConfigError(f"EWA delta must lie in [0, 1], got {delta}")
        n_max = ensure_finite_float(spec.get("N_max", spec.get("n_max", DEFAULT_EWA_N_MAX)), "N_max")
        if n_max < 1.0:
            raise BehaviorConfigError(f"EWA N_max must be >= 1.0, got {n_max}")
        max_actions = int(spec.get("max_actions", 128))
        if max_actions < 1:
            raise BehaviorConfigError(f"EWA max_actions must be >= 1, got {max_actions}")
        fb_mode = str(spec.get("feedback_mode", "chosen_only"))
        if fb_mode not in ("chosen_only", "counterfactual"):
            raise BehaviorConfigError(f"EWA feedback_mode must be 'chosen_only' or 'counterfactual', got {fb_mode!r}")
        cf_src = str(spec.get("counterfactual_source", "none"))
        if cf_src not in ALLOWED_COUNTERFACTUAL_SOURCES:
            raise BehaviorConfigError(
                f"EWA counterfactual_source={cf_src!r} not in {sorted(ALLOWED_COUNTERFACTUAL_SOURCES)}"
            )
        if fb_mode == "counterfactual" and cf_src == "none":
            raise BehaviorConfigError(
                "EWA feedback_mode='counterfactual' requires an explicit authorized counterfactual_source != 'none'"
            )
        if fb_mode == "chosen_only" and delta > 0.0 and bool(spec.get("strict_delta_mode", False)):
            raise BehaviorConfigError(
                "EWA feedback_mode='chosen_only' cannot use delta > 0 without an authorized counterfactual_source"
            )
        credit_mode = str(spec.get("credit_mode", "immediate"))
        if credit_mode not in ("immediate", "pending_credit"):
            raise BehaviorConfigError(
                f"EWA credit_mode must be 'immediate' or 'pending_credit', got {credit_mode!r}"
            )
        ignore_actions = spec.get("ignore_actions")
        if ignore_actions is not None:
            if not isinstance(ignore_actions, Sequence) or isinstance(ignore_actions, (str, bytes)):
                raise BehaviorConfigError("EWA ignore_actions must be a sequence of action_id strings")

    elif op == "std.learn.belief_update@1":
        if "belief_scale" in spec and spec["belief_scale"] is not None:
            bs = ensure_finite_float(spec["belief_scale"], "belief_scale")
            if bs <= 0.0:
                raise BehaviorConfigError(f"belief_update belief_scale must be > 0, got {bs}")

    elif op == "std.learn.aspiration@1":
        eta = (
            ensure_finite_float(spec["adaptation_rate_bp"], "adaptation_rate_bp") / 10_000.0
            if "adaptation_rate_bp" in spec and spec["adaptation_rate_bp"] is not None
            else ensure_finite_float(spec.get("adaptation_rate", 0.15), "adaptation_rate")
        )
        if not (0.0 <= eta <= 1.0):
            raise BehaviorConfigError(f"aspiration adaptation_rate must lie in [0, 1], got {eta}")

    elif op == "std.learn.habit_update@1":
        mode = str(spec.get("memory_mode", "all"))
        if mode not in ("all", "last_selected", "last_admitted", "last_successful"):
            raise BehaviorConfigError(f"Invalid habit_update memory_mode: {mode!r}")


def apply_learning_operator(
    *,
    agent_id: str,
    decision_id: str,
    pre_memory: BehaviorMemoryStore,
    proposal: DecisionProposal | None,
    feedback: FeedbackBundle,
    spec: Mapping[str, Any],
    node_id: str | None = None,
    evaluator: SafeExprEvaluator | None = None,
) -> list[BehaviorStateDelta]:
    """Purely compute Phase-5 `BehaviorStateDelta` updates from authorized `FeedbackBundle`."""
    ev = evaluator or SafeExprEvaluator()
    op = str(spec["op"])
    target_node = str(spec.get("target_node_id", spec.get("node_id", node_id or op)))
    tick = int(feedback.feedback_time[0])
    existing = pre_memory.get(agent_id, decision_id, target_node)
    expected_v = existing.state_version if existing is not None else 0
    prev_slots = existing.slots if existing is not None else {}

    # -----------------------------------------------------------------------
    # B6: Camerer & Ho (1999) EWA Learning with N_max clamp & strict counterfactual boundary
    # -----------------------------------------------------------------------
    if op == "std.learn.ewa@1":
        validate_learning_spec(spec, evaluator=ev)
        if bool(spec.get("require_admitted", False)) and not feedback.admitted:
            return []

        selected_id = feedback.selected_action_id or (proposal.selected_action_id if proposal else "")
        if not selected_id:
            return []

        credit_mode = str(spec.get("credit_mode", "immediate"))
        ignore_set = {str(x) for x in (spec.get("ignore_actions") or ())}
        pending_slot = str(spec.get("pending_action_slot", "pending_action_id"))
        has_settlement = bool(feedback.settlement_deltas)
        missing_policy = str(spec.get("missing_feedback", "skip_update"))

        credit_action_id = selected_id
        clear_pending = False

        if credit_mode == "pending_credit":
            if selected_id not in ignore_set:
                # Record non-ignored strategic action as pending for delayed settlement credit
                return [
                    BehaviorStateDelta(
                        agent_id=agent_id,
                        decision_id=decision_id,
                        node_id=target_node,
                        slot_updates={pending_slot: selected_id},
                        expected_version=expected_v,
                        updated_tick=tick,
                    )
                ]
            # Executed an ignored action (e.g., wait/noop): apply delayed feedback to pending_action_id
            pending_action = prev_slots.get(pending_slot)
            if not isinstance(pending_action, str) or not pending_action:
                return []
            reward = _extract_reward(spec, feedback, proposal, ev)
            if reward is None:
                if missing_policy == "skip_update":
                    return []
                if missing_policy == "zero":
                    reward = 0.0
                else:
                    raise BehaviorEvaluationError(f"Missing realized_reward for EWA on '{pending_action}'")
            credit_zero = bool(spec.get("credit_zero_feedback", False))
            if reward == 0.0 and not has_settlement and not credit_zero:
                return []
            credit_action_id = pending_action
            clear_pending = True
        else:
            if selected_id in ignore_set:
                return []
            reward = _extract_reward(spec, feedback, proposal, ev)
            if reward is None:
                if missing_policy == "skip_update":
                    return []
                if missing_policy == "zero":
                    reward = 0.0
                else:
                    raise BehaviorEvaluationError(f"Missing realized_reward for EWA on '{selected_id}'")

        rho = ensure_finite_float(spec.get("rho", 0.9), "rho")
        phi = ensure_finite_float(spec.get("phi", 0.9), "phi")
        n_max = ensure_finite_float(spec.get("N_max", spec.get("n_max", DEFAULT_EWA_N_MAX)), "N_max")
        default_attr = ensure_finite_float(spec.get("default_attraction", 0.0), "default_attraction")
        max_actions = int(spec.get("max_actions", 128))
        fb_mode = str(spec.get("feedback_mode", "chosen_only"))
        cf_src = str(spec.get("counterfactual_source", "none"))
        attr_slot = str(spec.get("attractions_slot", "attractions"))
        n_slot = str(spec.get("experience_slot", "experience_n"))

        raw_delta = (
            ensure_finite_float(spec["delta_bp"], "delta_bp") / 10_000.0
            if "delta_bp" in spec and spec["delta_bp"] is not None
            else ensure_finite_float(spec.get("delta", 0.0), "delta")
        )
        # Strictly enforce chosen-only vs authorized counterfactual boundary
        if fb_mode == "chosen_only":
            delta_eff = 0.0
            cf_map: dict[str, float] = {}
        else:
            delta_eff = raw_delta
            if cf_src in ("observed_payoff_matrix", "institution_published_feedback"):
                if feedback.counterfactual_rewards is None:
                    cf_map = {}
                else:
                    cf_map = {
                        str(k): ensure_finite_float(v, f"counterfactual[{k}]")
                        for k, v in feedback.counterfactual_rewards.items()
                    }
            elif cf_src == "declared_subjective_model":
                subj_expr = spec.get("subjective_payoff_expr")
                if not subj_expr:
                    raise BehaviorConfigError(
                        "EWA counterfactual_source='declared_subjective_model' requires 'subjective_payoff_expr'"
                    )
                known_actions = set(prev_slots.get(attr_slot, {}).keys())
                if proposal is not None:
                    known_actions.update(proposal.action_distribution.keys())
                known_actions.add(credit_action_id)
                cf_map = {}
                for aid in sorted(known_actions):
                    if aid == credit_action_id:
                        cf_map[aid] = reward
                    else:
                        env = _feedback_expr_env(feedback, proposal, extra={"action_id": aid})
                        cf_map[aid] = ensure_finite_float(ev.evaluate(str(subj_expr), env), f"subjective[{aid}]")
            else:
                raise BehaviorConfigError(f"Unauthorized counterfactual_source: {cf_src!r}")

        n_prev = ensure_finite_float(prev_slots.get(n_slot, spec.get("initial_n", 1.0)), n_slot)
        n_curr = min(n_max, rho * n_prev + 1.0)
        if n_curr <= 0.0:
            raise BehaviorEvaluationError(f"Invalid EWA experience counter N_t={n_curr}")

        old_attrs_raw = prev_slots.get(attr_slot, {})
        old_attrs: dict[str, float] = (
            {str(k): ensure_finite_float(v, f"attr[{k}]") for k, v in old_attrs_raw.items()}
            if isinstance(old_attrs_raw, Mapping)
            else {}
        )

        # Track union of previously known actions, credited action, and authorized counterfactual actions
        tracked = set(old_attrs.keys()) | {credit_action_id} | set(cf_map.keys())
        new_attrs: dict[str, float] = {}
        for aid in sorted(tracked):
            a_prev = old_attrs.get(aid, default_attr)
            if aid == credit_action_id:
                payoff_j = reward
                weight_j = 1.0  # delta + (1 - delta) * 1 == 1.0
                new_attrs[aid] = (phi * n_prev * a_prev + weight_j * payoff_j) / n_curr
            else:
                if delta_eff > 0.0 and aid in cf_map:
                    payoff_j = cf_map[aid]
                    new_attrs[aid] = (phi * n_prev * a_prev + delta_eff * payoff_j) / n_curr
                else:
                    # Pure decay without unauthorized counterfactual peeking
                    new_attrs[aid] = (phi * n_prev * a_prev) / n_curr

        # Bounded memory capacity eviction (deterministic by |attraction| descending, then action_id).
        # Reserve 1 slot for credit_action_id so len(new_attrs) NEVER exceeds max_actions!
        if len(new_attrs) > max_actions:
            others = [(k, v) for k, v in new_attrs.items() if k != credit_action_id]
            others.sort(key=lambda kv: (-abs(kv[1]), kv[0]))
            kept: dict[str, float] = {credit_action_id: new_attrs[credit_action_id]}
            for k, v in others[: max_actions - 1]:
                kept[k] = v
            new_attrs = {k: kept[k] for k in sorted(kept.keys())}

        slot_updates: dict[str, Any] = {
            attr_slot: new_attrs,
            n_slot: n_curr,
        }
        if clear_pending:
            slot_updates[pending_slot] = None

        return [
            BehaviorStateDelta(
                agent_id=agent_id,
                decision_id=decision_id,
                node_id=target_node,
                slot_updates=slot_updates,
                expected_version=expected_v,
                updated_tick=tick,
            )
        ]

    # -----------------------------------------------------------------------
    # B3: Simon Adaptive Aspiration Learning h_{t+1} = (1 - eta) h_t + eta r_t
    # -----------------------------------------------------------------------
    if op == "std.learn.aspiration@1":
        validate_learning_spec(spec, evaluator=ev)
        if bool(spec.get("require_admitted", False)) and not feedback.admitted:
            return []
        reward = _extract_reward(spec, feedback, proposal, ev)
        if reward is None:
            if str(spec.get("missing_feedback", "skip_update")) == "skip_update":
                return []
            reward = 0.0

        slot_name = str(spec.get("aspiration_state", "aspiration"))
        eta = (
            ensure_finite_float(spec["adaptation_rate_bp"], "adaptation_rate_bp") / 10_000.0
            if "adaptation_rate_bp" in spec and spec["adaptation_rate_bp"] is not None
            else ensure_finite_float(spec.get("adaptation_rate", 0.15), "adaptation_rate")
        )
        h_prev = ensure_finite_float(
            prev_slots.get(slot_name, spec.get("initial_aspiration", 0.0)), slot_name
        )
        h_next = (1.0 - eta) * h_prev + eta * reward
        if "min_aspiration" in spec and spec["min_aspiration"] is not None:
            h_next = max(ensure_finite_float(spec["min_aspiration"], "min_aspiration"), h_next)
        if "max_aspiration" in spec and spec["max_aspiration"] is not None:
            h_next = min(ensure_finite_float(spec["max_aspiration"], "max_aspiration"), h_next)

        return [
            BehaviorStateDelta(
                agent_id=agent_id,
                decision_id=decision_id,
                node_id=target_node,
                slot_updates={slot_name: h_next},
                expected_version=expected_v,
                updated_tick=tick,
            )
        ]

    # -----------------------------------------------------------------------
    # B11: Bayesian Belief Posterior Learning Transition
    # -----------------------------------------------------------------------
    if op == "std.learn.bayesian_update@1":
        validate_learning_spec(spec, evaluator=ev)
        slot_name = str(spec.get("state_slot", "belief_dist"))
        prior = (
            dict(prev_slots[slot_name])
            if (slot_name in prev_slots and isinstance(prev_slots[slot_name], Mapping))
            else dict(spec.get("prior", {}))
        )
        likelihoods = spec.get("likelihoods", {})
        signals: list[Any] = []
        env = _feedback_expr_env(feedback, proposal)
        if "signals_expr" in spec and spec["signals_expr"] is not None:
            raw_sigs = ev.evaluate(str(spec["signals_expr"]), env)
            if isinstance(raw_sigs, Sequence) and not isinstance(raw_sigs, (str, bytes)):
                signals.extend(raw_sigs)
            elif raw_sigs is not None:
                signals.append(raw_sigs)
        elif "signal_expr" in spec and spec["signal_expr"] is not None:
            raw_sig = ev.evaluate(str(spec["signal_expr"]), env)
            if raw_sig is not None:
                signals.append(raw_sig)
        else:
            sig_key = str(spec.get("signal_key", "signal"))
            if sig_key in feedback.signals and feedback.signals[sig_key] is not None:
                val = feedback.signals[sig_key]
                if isinstance(val, (list, tuple)):
                    signals.extend(val)
                else:
                    signals.append(val)

        if not signals:
            return []

        posterior = compute_bayesian_posterior(
            prior,
            likelihoods,
            signals,
            on_zero_evidence=str(spec.get("on_zero_evidence", "error")),
        )
        return [
            BehaviorStateDelta(
                agent_id=agent_id,
                decision_id=decision_id,
                node_id=target_node,
                slot_updates={slot_name: posterior},
                expected_version=expected_v,
                updated_tick=tick,
            )
        ]

    # -----------------------------------------------------------------------
    # B7: Deffuant–Weisbuch Bounded Confidence Belief Transition
    # -----------------------------------------------------------------------
    if op == "std.learn.belief_update@1":
        validate_learning_spec(spec, evaluator=ev)
        slot_name = str(spec.get("state_slot", "belief"))
        belief_scale = ensure_finite_float(spec.get("belief_scale", 1.0), "belief_scale")
        if slot_name in prev_slots and prev_slots[slot_name] is not None:
            cur_b = ensure_finite_float(prev_slots[slot_name], slot_name)
        elif "initial_belief_expr" in spec and spec["initial_belief_expr"] is not None:
            init_env = _feedback_expr_env(feedback, proposal)
            try:
                raw_init = ev.evaluate(str(spec["initial_belief_expr"]), init_env)
                cur_b = ensure_finite_float(raw_init, "initial_belief_expr") / belief_scale
            except SafeExprError:
                cur_b = ensure_finite_float(spec.get("initial_belief", 0.5), "initial_belief")
        else:
            cur_b = ensure_finite_float(spec.get("initial_belief", 0.5), "initial_belief")
        msg_field = str(spec.get("message_field", "belief"))

        peer_vals: list[float] = []
        if "peer_belief_expr" in spec and spec["peer_belief_expr"] is not None:
            env = _feedback_expr_env(feedback, proposal)
            raw_p = ev.evaluate(str(spec["peer_belief_expr"]), env)
            if isinstance(raw_p, Sequence) and not isinstance(raw_p, (str, bytes)):
                peer_vals = [ensure_finite_float(x, "peer_belief") for x in raw_p]
            elif raw_p is not None:
                peer_vals = [ensure_finite_float(raw_p, "peer_belief")]
        else:
            for msg in feedback.peer_messages:
                if msg_field in msg and msg[msg_field] is not None:
                    peer_vals.append(ensure_finite_float(msg[msg_field], f"peer_message.{msg_field}"))

        if not peer_vals:
            return []

        new_b = compute_bounded_confidence_update(
            cur_b,
            peer_vals,
            epsilon=float(spec.get("epsilon", 0.25)),
            mu=float(spec.get("mu", 0.5)),
            assimilation_bias=float(spec.get("assimilation_bias", 0.0)),
            neutral_point=float(spec.get("neutral_point", 0.5)),
            aggregation=str(spec.get("aggregation", "sequential")),
            min_belief=float(spec.get("min_belief", 0.0)),
            max_belief=float(spec.get("max_belief", 1.0)),
        )
        return [
            BehaviorStateDelta(
                agent_id=agent_id,
                decision_id=decision_id,
                node_id=target_node,
                slot_updates={slot_name: new_b},
                expected_version=expected_v,
                updated_tick=tick,
            )
        ]

    # -----------------------------------------------------------------------
    # Habit Inertia Memory Transition (strict separation of selected / admitted / successful)
    # -----------------------------------------------------------------------
    if op == "std.learn.habit_update@1":
        validate_learning_spec(spec, evaluator=ev)
        selected_id = feedback.selected_action_id or (proposal.selected_action_id if proposal else "")
        if not selected_id:
            return []
        mode = str(spec.get("memory_mode", "all"))
        success_thresh = ensure_finite_float(spec.get("success_threshold", 0.0), "success_threshold")

        is_admitted = bool(feedback.admitted)
        if feedback.successful is not None:
            is_successful = is_admitted and bool(feedback.successful)
        else:
            is_successful = (
                is_admitted
                and feedback.realized_reward is not None
                and feedback.realized_reward >= success_thresh
            )

        updates: dict[str, Any] = {}
        if mode in ("all", "last_selected"):
            updates["last_selected"] = selected_id
        if mode in ("all", "last_admitted") and is_admitted:
            updates["last_admitted"] = selected_id
        if mode in ("all", "last_successful") and is_successful:
            updates["last_successful"] = selected_id

        if not updates:
            return []

        return [
            BehaviorStateDelta(
                agent_id=agent_id,
                decision_id=decision_id,
                node_id=target_node,
                slot_updates=updates,
                expected_version=expected_v,
                updated_tick=tick,
            )
        ]

    raise BehaviorConfigError(f"Unsupported learning operator: '{op}'")


__all__ = [
    "ALLOWED_COUNTERFACTUAL_SOURCES",
    "DEFAULT_EWA_N_MAX",
    "LEARNING_OPS",
    "apply_learning_operator",
    "validate_learning_spec",
]
