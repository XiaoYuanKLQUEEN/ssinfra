"""13 Out-of-the-Box Psychology & Behavioral Theory Presets (B1-B13) for SocietyIR v1.1.

Every preset is pure syntactic sugar that expands cleanly and deterministically into
canonical typed `std.*` operators + Phase-5 learning transitions. Zero preset-specific
branches exist in the runtime evaluator.

Preset catalog:
- B1:  `preset.expected_utility_logit@1`
- B2:  `preset.prospect_theory@1`
- B3:  `preset.satisficing@1`
- B4:  `preset.social_conformity@1`
- B5:  `preset.fairness_reciprocity@1`
- B6:  `preset.ewa_learning@1`
- B7:  `preset.attitude_dissonance@1`
- B8:  `preset.planned_behavior@1`
- B9:  `preset.hyperbolic_discount@1`
- B10: `preset.level_k@1`
- B11: `preset.bayesian_updater@1`
- B12: `preset.social_identity@1`
- B13: `preset.consideration_set@1`
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Mapping

from societyir.behavior.protocol import BehaviorConfigError


def _wrap_choice(
    valuation_node: dict[str, Any],
    params: Mapping[str, Any],
    *,
    default_choice: str = "logit",
) -> dict[str, Any]:
    choice_mode = str(params.get("choice", default_choice))
    if choice_mode == "valuation_only":
        return valuation_node
    if choice_mode == "argmax":
        node: dict[str, Any] = {
            "op": "std.choice.argmax@1",
            "input": valuation_node,
        }
        if "tie_break" in params:
            node["tie_break"] = params["tie_break"]
        return node
    if choice_mode in ("logit", "quantal_response"):
        node = {
            "op": "std.choice.logit@1",
            "temperature": params.get("temperature", 1.0),
            "input": valuation_node,
        }
        if "lambda" in params and params["lambda"] is not None:
            node["lambda"] = params["lambda"]
        return node
    raise BehaviorConfigError(f"Unsupported preset choice mode: {choice_mode!r}")


# ---------------------------------------------------------------------------
# Individual B1-B13 Preset Expanders
# ---------------------------------------------------------------------------


def _expand_b1_eu_logit(params: Mapping[str, Any], base_node_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    val: dict[str, Any] = {
        "op": "std.value.expected_utility@1",
        "node_id": f"{base_node_id}.eu",
        "utility_fn": params.get("utility_fn", "linear"),
        "scale": params.get("scale", 1.0),
    }
    for k in ("risk_aversion", "wealth_offset", "alpha", "payoff_feature", "payoff_by_state_feature"):
        if k in params:
            val[k] = params[k]
    return _wrap_choice(val, params), []


def _expand_b2_prospect_theory(params: Mapping[str, Any], base_node_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    val: dict[str, Any] = {
        "op": "std.value.cpt@1",
        "node_id": f"{base_node_id}.cpt",
        "alpha": params.get("alpha", 0.88),
        "beta": params.get("beta", 0.88),
        "loss_aversion": params.get("loss_aversion", 2.25),
        "gamma_gain": params.get("gamma_gain", 0.61),
        "gamma_loss": params.get("gamma_loss", 0.69),
        "reference_point": params.get("reference_point", 0.0),
        "scale": params.get("scale", 1.0),
    }
    if "reference_point_expr" in params:
        val["reference_point_expr"] = params["reference_point_expr"]
    if "payoff_feature" in params:
        val["payoff_feature"] = params["payoff_feature"]
    return _wrap_choice(val, params), []


def _expand_b3_satisficing(params: Mapping[str, Any], base_node_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    sat_node_id = str(params.get("node_id", f"{base_node_id}.satisficing"))
    if "valuation" in params and isinstance(params["valuation"], Mapping):
        val_node = copy.deepcopy(dict(params["valuation"]))
    else:
        terms = params.get("terms")
        if terms is None:
            terms = [{"feature": params.get("utility_feature", "utility"), "weight": 1.0}]
        val_node = {
            "op": "std.value.additive@1",
            "node_id": f"{sat_node_id}.val",
            "terms": terms,
            "feature_scale": params.get("feature_scale", 1.0),
        }

    choice_node: dict[str, Any] = {
        "op": "std.choice.satisficing@1",
        "node_id": sat_node_id,
        "search_order": params.get("search_order", "addressed_random"),
        "max_search": params.get("max_search", 12),
        "aspiration_state": params.get("aspiration_state", "aspiration"),
        "initial_aspiration": params.get("initial_aspiration", 0.0),
        "on_exhaustion": params.get("on_exhaustion", "best_seen"),
        "input": val_node,
    }
    if "aspiration_expr" in params:
        choice_node["aspiration_expr"] = params["aspiration_expr"]
    if "include_outside_in_search" in params:
        choice_node["include_outside_in_search"] = params["include_outside_in_search"]

    learning: list[dict[str, Any]] = []
    if bool(params.get("adaptive", True)):
        learn_spec: dict[str, Any] = {
            "op": "std.learn.aspiration@1",
            "target_node_id": sat_node_id,
            "aspiration_state": params.get("aspiration_state", "aspiration"),
            "initial_aspiration": params.get("initial_aspiration", 0.0),
        }
        if "adaptation_rate_bp" in params:
            learn_spec["adaptation_rate_bp"] = params["adaptation_rate_bp"]
        else:
            learn_spec["adaptation_rate"] = params.get("adaptation_rate", 0.15)
        for k in ("min_aspiration", "max_aspiration", "reward_expr", "missing_feedback"):
            if k in params:
                learn_spec[k] = params[k]
        learning.append(learn_spec)
    return choice_node, learning


def _expand_b4_social_conformity(params: Mapping[str, Any], base_node_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    val: dict[str, Any] = {
        "op": "std.value.social_conformity@1",
        "node_id": f"{base_node_id}.social_conformity",
        "mechanism": params.get("mechanism", "normative_conformity"),
        "conformity_weight": params.get("conformity_weight", 1.0),
        "authenticity_weight": params.get("authenticity_weight", 0.5),
        "fear_of_isolation": params.get("fear_of_isolation", 1.0),
        "silence_utility": params.get("silence_utility", 0.0),
    }
    for k in (
        "private_belief",
        "private_belief_expr",
        "observed_majority",
        "observed_majority_expr",
        "expression_feature",
        "expression_expr",
        "adoption_rate",
        "adoption_rate_expr",
        "threshold",
        "threshold_expr",
        "adopt_bonus",
        "adopt_feature",
        "base_utility_feature",
        "base",
    ):
        if k in params:
            val[k] = copy.deepcopy(params[k])
    return _wrap_choice(val, params), []


def _expand_b5_fairness_reciprocity(params: Mapping[str, Any], base_node_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    w_ineq = float(params.get("inequity_weight", 1.0))
    w_recip = float(params.get("reciprocity_blend_weight", 1.0))
    ineq_node: dict[str, Any] = {
        "op": "std.value.inequity_aversion@1",
        "node_id": f"{base_node_id}.inequity",
        "alpha": params.get("alpha", 0.85),
        "beta": params.get("beta", 0.315),
    }
    for k in ("own_payoff_feature", "own_payoff_expr", "peer_payoff_feature", "peer_payoff_expr", "peer_payoffs_feature", "peer_payoffs_expr"):
        if k in params:
            ineq_node[k] = params[k]

    recip_node: dict[str, Any] = {
        "op": "std.value.reciprocity@1",
        "node_id": f"{base_node_id}.reciprocity",
        "reciprocity_weight": params.get("reciprocity_weight", 1.0),
        "reference_kindness": params.get("reference_kindness", 0.5),
    }
    for k in (
        "own_payoff_feature",
        "own_payoff_expr",
        "peer_kindness",
        "peer_kindness_expr",
        "peer_coop_rate_expr",
        "intent_weight",
        "intent_weight_expr",
        "action_kindness_feature",
        "action_kindness_expr",
    ):
        if k in params:
            recip_node[k] = params[k]

    components: list[dict[str, Any]] = []
    if w_ineq != 0.0:
        components.append({"name": "inequity_aversion", "weight": w_ineq, "strategy": ineq_node})
    if w_recip != 0.0:
        components.append({"name": "reciprocity", "weight": w_recip, "strategy": recip_node})
    if not components:
        components.append({"name": "inequity_aversion", "weight": 1.0, "strategy": ineq_node})

    val: dict[str, Any] = {
        "op": "std.combine.utility_blend@1",
        "node_id": f"{base_node_id}.fairness_blend",
        "normalization": params.get("normalization", "none"),
        "components": components,
    }
    return _wrap_choice(val, params), []


def _expand_b6_ewa_learning(params: Mapping[str, Any], base_node_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ewa_node_id = str(params.get("node_id", f"{base_node_id}.ewa"))
    val: dict[str, Any] = {
        "op": "std.value.ewa_attraction@1",
        "node_id": ewa_node_id,
        "memory_node_id": ewa_node_id,
        "attractions_slot": params.get("attractions_slot", "attractions"),
        "default_attraction": params.get("default_attraction", 0.0),
        "scale": params.get("scale", 1.0),
    }
    learn: dict[str, Any] = {
        "op": "std.learn.ewa@1",
        "target_node_id": ewa_node_id,
        "rho": params.get("rho", 0.9),
        "phi": params.get("phi", 0.9),
        "N_max": params.get("N_max", params.get("n_max", 10_000.0)),
        "default_attraction": params.get("default_attraction", 0.0),
        "feedback_mode": params.get("feedback_mode", "chosen_only"),
        "counterfactual_source": params.get("counterfactual_source", "none"),
        "missing_feedback": params.get("missing_feedback", "skip_update"),
        "attractions_slot": params.get("attractions_slot", "attractions"),
        "experience_slot": params.get("experience_slot", "experience_n"),
    }
    if "delta_bp" in params:
        learn["delta_bp"] = params["delta_bp"]
    else:
        learn["delta"] = params.get("delta", 0.0)
    for k in (
        "initial_n",
        "max_actions",
        "reward_expr",
        "subjective_payoff_expr",
        "require_admitted",
        "ignore_actions",
        "credit_mode",
        "pending_action_slot",
        "credit_zero_feedback",
    ):
        if k in params:
            learn[k] = copy.deepcopy(params[k])

    return _wrap_choice(val, params), [learn]


def _expand_b7_attitude_dissonance(params: Mapping[str, Any], base_node_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    att_node_id = str(params.get("node_id", f"{base_node_id}.attitude"))
    diss_node: dict[str, Any] = {
        "op": "std.value.cognitive_dissonance@1",
        "node_id": att_node_id,
        "dissonance_weight": params.get("dissonance_weight", params.get("lambda", 1.0)),
        "power": params.get("power", 1.0),
        "stance_feature": params.get("stance_feature", "stance"),
        "belief_slot": params.get("state_slot", "belief"),
        "initial_belief": params.get("initial_belief", 0.5),
    }
    for k in (
        "belief_expr",
        "stance_expr",
        "base_utility_feature",
        "base_utility_expr",
        "base",
        "initial_belief_expr",
        "belief_scale",
    ):
        if k in params:
            diss_node[k] = copy.deepcopy(params[k])

    choice_node = _wrap_choice(diss_node, params)
    # Optionally prepend inline Deffuant-Weisbuch bounded confidence update if peer_belief_expr given
    if "peer_belief_expr" in params and params["peer_belief_expr"] is not None:
        strategy: dict[str, Any] = {
            "op": "std.belief.bounded_confidence@1",
            "node_id": att_node_id,
            "state_slot": params.get("state_slot", "belief"),
            "initial_belief": params.get("initial_belief", 0.5),
            "peer_belief_expr": params["peer_belief_expr"],
            "epsilon": params.get("epsilon", 0.25),
            "mu": params.get("mu", 0.5),
            "assimilation_bias": params.get("assimilation_bias", 0.0),
            "neutral_point": params.get("neutral_point", 0.5),
            "aggregation": params.get("aggregation", "sequential"),
            "persist": bool(params.get("persist_inline_belief", False)),
            "downstream": choice_node,
        }
        for k in ("initial_belief_expr", "belief_scale"):
            if k in params:
                strategy[k] = copy.deepcopy(params[k])
    else:
        strategy = choice_node

    learn: dict[str, Any] = {
        "op": "std.learn.belief_update@1",
        "target_node_id": att_node_id,
        "state_slot": params.get("state_slot", "belief"),
        "initial_belief": params.get("initial_belief", 0.5),
        "epsilon": params.get("epsilon", 0.25),
        "mu": params.get("mu", 0.5),
        "assimilation_bias": params.get("assimilation_bias", 0.0),
        "neutral_point": params.get("neutral_point", 0.5),
        "aggregation": params.get("aggregation", "sequential"),
        "message_field": params.get("message_field", "belief"),
    }
    for k in ("initial_belief_expr", "belief_scale", "min_belief", "max_belief", "peer_belief_expr"):
        if k in params:
            learn[k] = copy.deepcopy(params[k])
    return strategy, [learn]


def _expand_b8_planned_behavior(params: Mapping[str, Any], base_node_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    # Ajzen (1991) Theory of Planned Behavior: I(a) = beta_A * A + beta_N * SN + beta_C * PBC
    val: dict[str, Any] = {
        "op": "std.value.additive@1",
        "node_id": f"{base_node_id}.tpb",
        "feature_scale": params.get("feature_scale", 1.0),
        "intercept": params.get("intercept", 0.0),
        "terms": [
            {
                "name": "attitude",
                "feature": params.get("attitude_feature", "attitude"),
                "weight": params.get("beta_A", params.get("attitude_weight", 0.4)),
                "default": 0.0,
            },
            {
                "name": "subjective_norm",
                "feature": params.get("subjective_norm_feature", "subjective_norm"),
                "weight": params.get("beta_N", params.get("norm_weight", 0.3)),
                "default": 0.0,
            },
            {
                "name": "perceived_behavioral_control",
                "feature": params.get("pbc_feature", "perceived_behavioral_control"),
                "weight": params.get("beta_C", params.get("pbc_weight", 0.3)),
                "default": 0.0,
            },
        ],
    }
    return _wrap_choice(val, params), []


def _expand_b9_hyperbolic_discount(params: Mapping[str, Any], base_node_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    val: dict[str, Any] = {
        "op": "std.value.hyperbolic_discount@1",
        "node_id": f"{base_node_id}.hyperbolic",
        "beta": params.get("beta", 0.7),
        "delta": params.get("delta", 0.95),
        "sophistication": params.get("sophistication", "naive"),
        "scale": params.get("scale", 1.0),
    }
    for k in ("beta_hat", "future_temptation_feature", "commitment_benefit_feature"):
        if k in params:
            val[k] = params[k]
    return _wrap_choice(val, params), []


def _expand_b10_level_k(params: Mapping[str, Any], base_node_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if str(params.get("mode", "level_k")) == "qre":
        qre_node: dict[str, Any] = {
            "op": "std.equilibrium.qre@1",
            "node_id": f"{base_node_id}.qre",
            "lambda": params.get("lambda", params.get("lambda_", 1.0)),
            "tolerance": params.get("tolerance", 1e-8),
            "max_iterations": params.get("max_iterations", 500),
            "damping": params.get("damping", 0.5),
            "on_non_convergence": params.get("on_non_convergence", "error"),
        }
        for k in ("payoff_matrix", "row_payoffs", "col_payoffs", "player_role"):
            if k in params:
                qre_node[k] = copy.deepcopy(params[k])
        return qre_node, []

    lk_node: dict[str, Any] = {
        "op": "std.reasoning.level_k@1",
        "node_id": f"{base_node_id}.level_k",
        "level": params.get("level", 1),
        "response_rule": params.get("response_rule", "argmax"),
        "response_temperature": params.get("response_temperature", 0.25),
    }
    for k in (
        "payoff_matrix",
        "payoff_expr",
        "level_0_dist",
        "level_0_mean",
        "level_0_mean_expr",
        "level_0_scale",
        "value_feature",
    ):
        if k in params:
            lk_node[k] = copy.deepcopy(params[k])
    default_ch = str(params.get("choice", "argmax"))
    return _wrap_choice(lk_node, {**params, "choice": default_ch}), []


def _expand_b11_bayesian_updater(params: Mapping[str, Any], base_node_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    bayes_node_id = str(params.get("node_id", f"{base_node_id}.bayesian"))
    if "valuation" in params and isinstance(params["valuation"], Mapping):
        val_node = copy.deepcopy(dict(params["valuation"]))
    else:
        val_node = {
            "op": "std.value.expected_utility@1",
            "node_id": f"{bayes_node_id}.eu",
            "utility_fn": params.get("utility_fn", "linear"),
            "scale": params.get("scale", 1.0),
            "payoff_by_state_feature": params.get("payoff_by_state_feature", "payoff_by_state"),
        }
    choice_node = _wrap_choice(val_node, params)

    belief_wrapper: dict[str, Any] = {
        "op": "std.belief.bayesian@1",
        "node_id": bayes_node_id,
        "state_slot": params.get("state_slot", "belief_dist"),
        "prior": copy.deepcopy(params.get("prior", {})),
        "likelihoods": copy.deepcopy(params.get("likelihoods", {})),
        "on_zero_evidence": params.get("on_zero_evidence", "error"),
        "payoff_by_state_feature": params.get("payoff_by_state_feature", "payoff_by_state"),
        "persist": bool(params.get("persist_inline_belief", False)),
        "downstream": choice_node,
    }
    for k in ("signal_expr", "signals_expr"):
        if k in params:
            belief_wrapper[k] = params[k]

    learn: dict[str, Any] = {
        "op": "std.learn.bayesian_update@1",
        "target_node_id": bayes_node_id,
        "state_slot": params.get("state_slot", "belief_dist"),
        "prior": copy.deepcopy(params.get("prior", {})),
        "likelihoods": copy.deepcopy(params.get("likelihoods", {})),
        "on_zero_evidence": params.get("on_zero_evidence", "error"),
    }
    for k in ("signal_key", "feedback_signal_expr"):
        if k in params:
            if k == "feedback_signal_expr":
                learn["signal_expr"] = params[k]
            else:
                learn[k] = params[k]
    return belief_wrapper, [learn]


def _expand_b12_social_identity(params: Mapping[str, Any], base_node_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    val: dict[str, Any] = {
        "op": "std.value.social_identity@1",
        "node_id": f"{base_node_id}.social_identity",
        "identity_weight": params.get("identity_weight", params.get("lambda", 1.0)),
        "identity_values_feature": params.get("identity_values_feature", "identity_values"),
    }
    for k in ("salience_expr", "saliences", "groups", "base_utility_feature", "base"):
        if k in params:
            val[k] = copy.deepcopy(params[k])
    return _wrap_choice(val, params), []


def _expand_b13_consideration_set(params: Mapping[str, Any], base_node_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cf_node: dict[str, Any] = {
        "op": "std.value.consideration_filter@1",
        "node_id": f"{base_node_id}.consideration",
        "max_considered": params.get("max_considered", 5),
        "mode": params.get("mode", "top_k"),
        "salience_feature": params.get("salience_feature", "salience"),
        "preserve_outside_option": params.get("preserve_outside_option", True),
    }
    if "salience_expr" in params:
        cf_node["salience_expr"] = params["salience_expr"]
    if "valuation" in params and isinstance(params["valuation"], Mapping):
        cf_node["input"] = copy.deepcopy(dict(params["valuation"]))
    elif "input" in params and isinstance(params["input"], Mapping):
        cf_node["input"] = copy.deepcopy(dict(params["input"]))
    return _wrap_choice(cf_node, params), []


PRESET_EXPANDERS: dict[str, Callable[[Mapping[str, Any], str], tuple[dict[str, Any], list[dict[str, Any]]]]] = {
    "preset.expected_utility_logit@1": _expand_b1_eu_logit,
    "preset.prospect_theory@1": _expand_b2_prospect_theory,
    "preset.satisficing@1": _expand_b3_satisficing,
    "preset.social_conformity@1": _expand_b4_social_conformity,
    "preset.fairness_reciprocity@1": _expand_b5_fairness_reciprocity,
    "preset.ewa_learning@1": _expand_b6_ewa_learning,
    "preset.attitude_dissonance@1": _expand_b7_attitude_dissonance,
    "preset.planned_behavior@1": _expand_b8_planned_behavior,
    "preset.hyperbolic_discount@1": _expand_b9_hyperbolic_discount,
    "preset.level_k@1": _expand_b10_level_k,
    "preset.bayesian_updater@1": _expand_b11_bayesian_updater,
    "preset.social_identity@1": _expand_b12_social_identity,
    "preset.consideration_set@1": _expand_b13_consideration_set,
}

PRESET_IDS: frozenset[str] = frozenset(PRESET_EXPANDERS.keys())


def expand_presets(
    strategy_spec: Mapping[str, Any],
    *,
    path: str = "root",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Recursively expand any `preset.*@1` nodes into canonical `std.*` operator trees.

    Returns `(expanded_strategy_tree, collected_learning_specs)`.
    """
    if not isinstance(strategy_spec, Mapping):
        raise BehaviorConfigError(f"Strategy node at '{path}' must be a mapping")

    preset_name = strategy_spec.get("preset")
    if preset_name is None and isinstance(strategy_spec.get("op"), str) and strategy_spec["op"].startswith("preset."):
        preset_name = strategy_spec["op"]

    collected_learning: list[dict[str, Any]] = []

    if preset_name is not None:
        pname = str(preset_name)
        if pname not in PRESET_EXPANDERS:
            raise BehaviorConfigError(
                f"Unknown behavioral preset '{pname}'; available: {sorted(PRESET_IDS)}"
            )
        raw_params = {k: v for k, v in strategy_spec.items() if k not in ("preset", "op")}
        if isinstance(strategy_spec.get("params"), Mapping):
            merged = dict(strategy_spec["params"])
            merged.update({k: v for k, v in raw_params.items() if k != "params"})
            raw_params = merged
        expanded_node, preset_learning = PRESET_EXPANDERS[pname](raw_params, path)
        collected_learning.extend(preset_learning)
        # Recursively expand any nested presets inside the expanded node
        final_node, nested_learning = expand_presets(expanded_node, path=path)
        collected_learning.extend(nested_learning)
        return final_node, collected_learning

    node = copy.deepcopy(dict(strategy_spec))

    # Recursively expand child slots
    for child_key in ("input", "downstream", "base", "system_1", "system_2"):
        if child_key in node and isinstance(node[child_key], Mapping):
            exp_child, child_learn = expand_presets(node[child_key], path=f"{path}.{child_key}")
            node[child_key] = exp_child
            collected_learning.extend(child_learn)

    if "components" in node and isinstance(node["components"], list):
        new_comps = []
        for idx, comp in enumerate(node["components"]):
            if isinstance(comp, Mapping) and isinstance(comp.get("strategy"), Mapping):
                c_copy = dict(comp)
                exp_s, c_learn = expand_presets(comp["strategy"], path=f"{path}.components[{idx}]")
                c_copy["strategy"] = exp_s
                new_comps.append(c_copy)
                collected_learning.extend(c_learn)
            else:
                new_comps.append(comp)
        node["components"] = new_comps

    if "branches" in node and isinstance(node["branches"], list):
        new_branches = []
        for idx, br in enumerate(node["branches"]):
            if isinstance(br, Mapping) and isinstance(br.get("strategy"), Mapping):
                b_copy = dict(br)
                exp_s, b_learn = expand_presets(br["strategy"], path=f"{path}.branches[{idx}]")
                b_copy["strategy"] = exp_s
                new_branches.append(b_copy)
                collected_learning.extend(b_learn)
            else:
                new_branches.append(br)
        node["branches"] = new_branches

    if "default" in node and isinstance(node["default"], Mapping):
        d_copy = dict(node["default"])
        if isinstance(d_copy.get("strategy"), Mapping):
            exp_s, d_learn = expand_presets(d_copy["strategy"], path=f"{path}.default")
            d_copy["strategy"] = exp_s
            collected_learning.extend(d_learn)
        elif "op" in d_copy or "preset" in d_copy:
            exp_s, d_learn = expand_presets(d_copy, path=f"{path}.default")
            d_copy = {"name": "default", "strategy": exp_s}
            collected_learning.extend(d_learn)
        node["default"] = d_copy

    return node, collected_learning


__all__ = [
    "PRESET_EXPANDERS",
    "PRESET_IDS",
    "expand_presets",
]
