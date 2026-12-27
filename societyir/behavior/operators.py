"""Orthogonal 6-Stage Typed Behavioral Strategy Algebra Operators for SocietyIR v1.1.

Implements strictly typed, pure functional, zero-eval, domain-agnostic operators across:
- Belief Operators: `std.belief.bayesian@1`, `std.belief.bounded_confidence@1`
- Valuation Operators: `std.value.expected_utility@1`, `std.value.cpt@1`,
  `std.value.additive@1`, `std.value.social_conformity@1`,
  `std.value.inequity_aversion@1`, `std.value.reciprocity@1`,
  `std.value.cognitive_dissonance@1`, `std.value.hyperbolic_discount@1`,
  `std.value.social_identity@1`, `std.value.ewa_attraction@1`,
  `std.value.consideration_filter@1`
- Reasoning & Equilibrium Operators: `std.reasoning.level_k@1`, `std.equilibrium.qre@1`
- Choice Operators: `std.choice.logit@1` (+ alias `std.choice.quantal_response@1`),
  `std.choice.argmax@1`, `std.choice.satisficing@1`, `std.choice.habit_inertia@1`
- Combinators: `std.combine.utility_blend@1`, `std.combine.policy_mixture@1`,
  `std.combine.dual_system_switch@1`, `std.combine.regime_switch@1`

All stochasticity uses semantically addressed `AddressedRNG` with per-candidate
CRN-stable Gumbel-max sampling in strict open-interval `(0.0, 1.0)`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

from societyir.behavior.protocol import (
    BehaviorConfigError,
    BehaviorEvaluationError,
    BehaviorStateDelta,
    CandidateAction,
    EvalContext,
    OperatorKind,
    OutcomeBranch,
    ensure_finite_float,
)
from societyir.schema.expr_dsl import SafeExprError, SafeExprEvaluator

# ---------------------------------------------------------------------------
# Operator Registry & Static Typing Metadata
# ---------------------------------------------------------------------------

BELIEF_OPS: frozenset[str] = frozenset(
    {
        "std.belief.bayesian@1",
        "std.belief.bounded_confidence@1",
    }
)

VALUATION_OPS: frozenset[str] = frozenset(
    {
        "std.value.expected_utility@1",
        "std.value.cpt@1",
        "std.value.additive@1",
        "std.value.social_conformity@1",
        "std.value.inequity_aversion@1",
        "std.value.reciprocity@1",
        "std.value.cognitive_dissonance@1",
        "std.value.hyperbolic_discount@1",
        "std.value.social_identity@1",
        "std.value.ewa_attraction@1",
        "std.value.consideration_filter@1",
        "std.combine.utility_blend@1",
    }
)

REASONING_OPS: frozenset[str] = frozenset(
    {
        "std.reasoning.level_k@1",
        "std.equilibrium.qre@1",
    }
)

CHOICE_OPS: frozenset[str] = frozenset(
    {
        "std.choice.logit@1",
        "std.choice.quantal_response@1",
        "std.choice.argmax@1",
        "std.choice.satisficing@1",
        "std.choice.habit_inertia@1",
        "std.combine.policy_mixture@1",
        "std.equilibrium.qre@1",
    }
)

POLYMORPHIC_COMBINATORS: frozenset[str] = frozenset(
    {
        "std.combine.dual_system_switch@1",
        "std.combine.regime_switch@1",
    }
)

ALL_EVAL_OPS: frozenset[str] = (
    BELIEF_OPS | VALUATION_OPS | REASONING_OPS | CHOICE_OPS | POLYMORPHIC_COMBINATORS
)

# Ingersoll (2008) monotonicity threshold for Tversky-Kahneman w(p) is ~0.279; enforce >= 0.30.
CPT_MIN_GAMMA: float = 0.30
PROB_SUM_TOL: float = 1e-6


# ---------------------------------------------------------------------------
# Typed Intermediate Results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BeliefResult:
    belief_updates: dict[str, Any]
    proposed_deltas: tuple[BehaviorStateDelta, ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ValuationResult:
    utilities: dict[str, float]
    considered_ids: frozenset[str]
    contributions: dict[str, dict[str, float]] = field(default_factory=dict)
    proposed_deltas: tuple[BehaviorStateDelta, ...] = ()
    cognitive_mode: str | None = None
    active_regime: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChoiceResult:
    selected_action_id: str
    probabilities: dict[str, float]
    utilities: dict[str, float]
    contributions: dict[str, dict[str, float]] = field(default_factory=dict)
    proposed_deltas: tuple[BehaviorStateDelta, ...] = ()
    cognitive_mode: str = "system_1"
    active_regime: str | None = None
    reason: str = ""
    diagnostics: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Pure Mathematical Building Blocks
# ---------------------------------------------------------------------------


def _eval_expr(
    ctx: EvalContext,
    expr: str,
    *,
    candidate: CandidateAction | Mapping[str, Any] | None = None,
    node_id: str = "root",
    extra: Mapping[str, Any] | None = None,
    label: str = "expr",
) -> Any:
    cand_view: Any
    if isinstance(candidate, CandidateAction):
        cand_view = {
            "action_id": candidate.action_id,
            "intent_type": candidate.intent_type,
            "payload": candidate.payload,
            "features": candidate.features,
            "is_outside_option": candidate.is_outside_option,
            "meta": candidate.meta,
        }
        # Surface features directly on candidate for ergonomic SafeExpr access
        for fk, fv in candidate.features.items():
            if fk not in cand_view:
                cand_view[fk] = fv
    else:
        cand_view = candidate
    env = ctx.build_expr_env(candidate=cand_view, node_id=node_id, extra=extra)
    try:
        return ctx.expr_eval.evaluate(expr, env)
    except SafeExprError as exc:
        raise BehaviorEvaluationError(f"SafeExpr error in {label} ({expr!r}): {exc}") from exc


def _resolve_numeric_param(
    spec: Mapping[str, Any],
    key: str,
    expr_key: str,
    ctx: EvalContext,
    *,
    default: float | None = None,
    candidate: CandidateAction | None = None,
    node_id: str = "root",
) -> float:
    if expr_key in spec and spec[expr_key] is not None:
        raw = _eval_expr(ctx, str(spec[expr_key]), candidate=candidate, node_id=node_id, label=expr_key)
        return ensure_finite_float(raw, expr_key)
    if key in spec and spec[key] is not None:
        return ensure_finite_float(spec[key], key)
    if default is not None:
        return float(default)
    raise BehaviorConfigError(f"Missing required numeric parameter '{key}' or '{expr_key}'")


def _validate_probability_branches(outcomes: Sequence[OutcomeBranch], label: str) -> None:
    if not outcomes:
        raise BehaviorEvaluationError(f"{label} requires at least one outcome branch")
    probs: list[float] = []
    for idx, b in enumerate(outcomes):
        if not math.isfinite(b.prob) or not math.isfinite(b.payoff):
            raise BehaviorEvaluationError(f"{label} branch[{idx}] has non-finite values")
        if b.prob < 0.0:
            raise BehaviorEvaluationError(f"{label} branch[{idx}] has negative probability {b.prob}")
        probs.append(b.prob)
    total = math.fsum(probs)
    if abs(total - 1.0) > PROB_SUM_TOL:
        raise BehaviorEvaluationError(
            f"{label} probabilities must sum to 1.0 within {PROB_SUM_TOL}, got {total}"
        )


def tk_probability_weight(p: float, gamma: float) -> float:
    """Tversky & Kahneman (1992) probability weighting function `w(p; gamma)`.

    Enforces Ingersoll (2008) monotonicity guard `gamma >= 0.30`.
    """
    if not math.isfinite(gamma) or gamma < CPT_MIN_GAMMA:
        raise BehaviorConfigError(
            f"CPT probability weighting gamma={gamma} violates Ingersoll (2008) "
            f"monotonicity guard (must be finite and >= {CPT_MIN_GAMMA})"
        )
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    pg = p**gamma
    qg = (1.0 - p) ** gamma
    return pg / ((pg + qg) ** (1.0 / gamma))


def compute_cpt_value(
    outcomes: Sequence[OutcomeBranch | Mapping[str, Any]],
    *,
    alpha: float = 0.88,
    beta: float = 0.88,
    loss_aversion: float = 2.25,
    gamma_gain: float = 0.61,
    gamma_loss: float = 0.69,
    reference_point: float = 0.0,
    scale: float = 1.0,
) -> float:
    """Exact Tversky & Kahneman (1992) Cumulative Prospect Theory valuation.

    Guarantees:
    - Exact rank-dependent cumulative decision weights separately over gains and losses
      (never cross-reference-point normalized).
    - Exact split-branch invariance (coalescing equal relative outcomes).
    - Exact permutation invariance (canonical ascending sort of relative outcomes).
    - Exact degeneration to Expected Utility when `alpha=beta=loss_aversion=gamma_gain=gamma_loss=1.0`.
    - Strict Ingersoll (2008) monotonicity guard `gamma_gain >= 0.30, gamma_loss >= 0.30`.
    - Strict rejection of negative probabilities, non-finite values, or invalid probability sums.
    """
    alpha_f = ensure_finite_float(alpha, "alpha")
    beta_f = ensure_finite_float(beta, "beta")
    lam_f = ensure_finite_float(loss_aversion, "loss_aversion")
    gg_f = ensure_finite_float(gamma_gain, "gamma_gain")
    gl_f = ensure_finite_float(gamma_loss, "gamma_loss")
    ref_f = ensure_finite_float(reference_point, "reference_point")
    scale_f = ensure_finite_float(scale, "scale")

    if alpha_f <= 0.0 or beta_f <= 0.0 or lam_f <= 0.0 or scale_f <= 0.0:
        raise BehaviorConfigError("CPT parameters alpha, beta, loss_aversion, and scale must be > 0")
    if gg_f < CPT_MIN_GAMMA or gl_f < CPT_MIN_GAMMA:
        raise BehaviorConfigError(
            f"CPT gamma_gain={gg_f}, gamma_loss={gl_f} must both satisfy >= {CPT_MIN_GAMMA} (Ingersoll 2008)"
        )

    branches: list[OutcomeBranch] = []
    for item in outcomes:
        if isinstance(item, OutcomeBranch):
            branches.append(item)
        elif isinstance(item, Mapping):
            branches.append(OutcomeBranch(prob=item["prob"], payoff=item["payoff"]))
        else:
            raise BehaviorEvaluationError(f"Invalid CPT outcome: {item!r}")

    _validate_probability_branches(branches, "std.value.cpt@1")

    # Coalesce identical relative outcomes for exact split-branch & permutation invariance
    coalesced: dict[float, list[float]] = {}
    for b in branches:
        z = (b.payoff - ref_f) / scale_f
        if z == 0.0:
            z = 0.0
        coalesced.setdefault(z, []).append(b.prob)

    sorted_pairs = sorted((z, math.fsum(ps)) for z, ps in coalesced.items())
    losses = [(z, p) for z, p in sorted_pairs if z < 0.0]
    gains = [(z, p) for z, p in sorted_pairs if z >= 0.0]

    # Cumulative decision weights on losses (ascending from worst loss)
    loss_terms: list[float] = []
    cum_loss = 0.0
    for z, p in losses:
        prev_w = tk_probability_weight(min(1.0, cum_loss), gl_f)
        cum_loss += p
        curr_w = tk_probability_weight(min(1.0, cum_loss), gl_f)
        pi_minus = curr_w - prev_w
        v_z = -lam_f * ((-z) ** beta_f)
        loss_terms.append(pi_minus * v_z)

    # Cumulative decision weights on gains (tail-cumulative from best gain downward)
    gain_terms: list[float] = []
    # Precompute suffix sums sum_{k=j}^n p_k for j = 0..len(gains)-1
    n_g = len(gains)
    suffix_probs = [0.0] * (n_g + 1)
    for idx in range(n_g - 1, -1, -1):
        suffix_probs[idx] = suffix_probs[idx + 1] + gains[idx][1]
    for idx, (z, _p) in enumerate(gains):
        tail_incl = min(1.0, suffix_probs[idx])
        tail_excl = min(1.0, suffix_probs[idx + 1])
        pi_plus = tk_probability_weight(tail_incl, gg_f) - tk_probability_weight(tail_excl, gg_f)
        v_z = 0.0 if z == 0.0 else (z**alpha_f)
        gain_terms.append(pi_plus * v_z)

    total_val = math.fsum(loss_terms) + math.fsum(gain_terms)
    return ensure_finite_float(total_val, "cpt_value")


def compute_bayesian_posterior(
    prior: Mapping[str, float],
    likelihoods: Mapping[str, Mapping[str, float]],
    signals: Sequence[Any],
    *,
    on_zero_evidence: str = "error",
) -> dict[str, float]:
    """Exact discrete Bayes update `P(theta | s_1, ..., s_m) proportional to P(theta) prod P(s_k | theta)`."""
    if not prior:
        raise BehaviorConfigError("Bayesian prior must be a non-empty state->prob mapping")
    states = sorted(str(s) for s in prior.keys())
    post: dict[str, float] = {}
    for s in states:
        p = ensure_finite_float(prior[s], f"prior[{s}]")
        if p < 0.0:
            raise BehaviorConfigError(f"Negative prior probability for state '{s}': {p}")
        post[s] = p
    prior_sum = math.fsum(post.values())
    if abs(prior_sum - 1.0) > 1e-5:
        if prior_sum <= 0.0:
            raise BehaviorConfigError("Bayesian prior must have positive total probability")
        post = {s: post[s] / prior_sum for s in states}

    for sig in signals:
        if sig is None:
            continue
        sig_key = str(sig)
        unnorm: dict[str, float] = {}
        for s in states:
            state_lik = likelihoods.get(s)
            if not isinstance(state_lik, Mapping) or sig_key not in state_lik:
                raise BehaviorEvaluationError(
                    f"Missing likelihood P(signal={sig_key!r} | state={s!r})"
                )
            lik = ensure_finite_float(state_lik[sig_key], f"likelihood[{s}][{sig_key}]")
            if lik < 0.0:
                raise BehaviorConfigError(f"Negative likelihood P({sig_key}|{s})={lik}")
            unnorm[s] = post[s] * lik
        evidence = math.fsum(unnorm.values())
        if evidence <= 0.0:
            if on_zero_evidence == "keep_prior":
                continue
            raise BehaviorEvaluationError(
                f"Zero Bayesian evidence P(signal={sig_key!r})=0 under current prior"
            )
        post = {s: unnorm[s] / evidence for s in states}

    return post


def compute_bounded_confidence_update(
    current_belief: float,
    peer_beliefs: Sequence[float],
    *,
    epsilon: float = 0.25,
    mu: float = 0.5,
    assimilation_bias: float = 0.0,
    neutral_point: float = 0.5,
    aggregation: str = "sequential",
    min_belief: float = 0.0,
    max_belief: float = 1.0,
) -> float:
    """Deffuant–Weisbuch unilateral bounded-confidence update with optional Lord–Ross–Lepper bias."""
    b = ensure_finite_float(current_belief, "current_belief")
    eps = ensure_finite_float(epsilon, "epsilon")
    mu_f = ensure_finite_float(mu, "mu")
    bias = ensure_finite_float(assimilation_bias, "assimilation_bias")
    neutral = ensure_finite_float(neutral_point, "neutral_point")
    lo = ensure_finite_float(min_belief, "min_belief")
    hi = ensure_finite_float(max_belief, "max_belief")

    if eps < 0.0:
        raise BehaviorConfigError(f"bounded_confidence epsilon must be >= 0, got {eps}")
    if not (0.0 <= mu_f <= 1.0):
        raise BehaviorConfigError(f"bounded_confidence mu must be in [0, 1], got {mu_f}")
    if not (0.0 <= bias <= 1.0):
        raise BehaviorConfigError(f"assimilation_bias must be in [0, 1], got {bias}")
    if lo > hi:
        raise BehaviorConfigError("min_belief must be <= max_belief")

    def _effective_mu(cur: float, peer: float) -> float:
        if bias == 0.0:
            return mu_f
        # Lord-Ross-Lepper: reinforcing evidence (same side of neutral & stronger or confirming)
        # is weighted higher; disconfirming evidence is discounted by (1 - bias).
        same_side = (cur - neutral) * (peer - neutral) >= 0.0
        if same_side:
            return min(1.0, mu_f * (1.0 + bias))
        return mu_f * (1.0 - bias)

    clean_peers = [ensure_finite_float(pb, "peer_belief") for pb in peer_beliefs]
    if not clean_peers:
        return max(lo, min(hi, b))

    if aggregation == "mean":
        within = [pb for pb in clean_peers if abs(pb - b) <= eps]
        if within:
            mean_peer = math.fsum(within) / len(within)
            eff_mu = _effective_mu(b, mean_peer)
            b = b + eff_mu * (mean_peer - b)
    elif aggregation == "sequential":
        for pb in clean_peers:
            if abs(pb - b) <= eps:
                eff_mu = _effective_mu(b, pb)
                b = b + eff_mu * (pb - b)
    else:
        raise BehaviorConfigError(f"Unsupported bounded_confidence aggregation: {aggregation!r}")

    return max(lo, min(hi, b))


def _softmax_over_considered(
    utilities: Mapping[str, float],
    all_ids: Sequence[str],
    considered_ids: frozenset[str],
    temperature: float,
) -> dict[str, float]:
    """Numerically stable softmax over considered candidates (0.0 for excluded candidates)."""
    temp = ensure_finite_float(temperature, "temperature")
    if temp <= 0.0:
        raise BehaviorConfigError(f"Logit temperature must be strictly positive, got {temp}")
    active = sorted(aid for aid in all_ids if aid in considered_ids)
    if not active:
        raise BehaviorEvaluationError("No considered candidates available for softmax choice")

    scaled = {aid: ensure_finite_float(utilities[aid], f"utility[{aid}]") / temp for aid in active}
    max_s = max(scaled.values())
    exps = {aid: math.exp(max(-700.0, min(700.0, scaled[aid] - max_s))) for aid in active}
    total = math.fsum(exps.values())
    if total <= 0.0 or not math.isfinite(total):
        u = 1.0 / len(active)
        probs = {aid: (u if aid in considered_ids else 0.0) for aid in all_ids}
        return probs
    return {aid: (exps[aid] / total if aid in considered_ids else 0.0) for aid in all_ids}


def _sample_gumbel_from_scores(
    ctx: EvalContext,
    node_id: str,
    scores: Mapping[str, float],
    considered_ids: frozenset[str],
    draw_purpose: str = "gumbel",
) -> str:
    """Per-candidate CRN-stable Gumbel-max sampling: `argmax_a (score[a] + G_a)`."""
    active = sorted(considered_ids)
    if not active:
        raise BehaviorEvaluationError("Cannot sample from empty considered candidate set")
    best_id: str | None = None
    best_perturbed = -math.inf
    for aid in active:
        s = ensure_finite_float(scores[aid], f"score[{aid}]")
        g = ctx.gumbel(node_id, aid, draw_purpose=draw_purpose, draw_index=0)
        perturbed = s + g
        if best_id is None or perturbed > best_perturbed or (perturbed == best_perturbed and aid < best_id):
            best_id = aid
            best_perturbed = perturbed
    assert best_id is not None
    return best_id


def _sample_gumbel_from_probs(
    ctx: EvalContext,
    node_id: str,
    probs: Mapping[str, float],
    draw_purpose: str = "gumbel",
) -> str:
    """Per-candidate CRN-stable Gumbel-max sampling directly from a categorical distribution `probs`."""
    positive_ids = sorted(aid for aid, p in probs.items() if p > 0.0)
    if not positive_ids:
        raise BehaviorEvaluationError("Cannot sample from distribution with zero total probability mass")
    log_scores = {aid: math.log(probs[aid]) for aid in positive_ids}
    return _sample_gumbel_from_scores(
        ctx, node_id, log_scores, frozenset(positive_ids), draw_purpose=draw_purpose
    )


# ---------------------------------------------------------------------------
# Static Type Inference & Validation
# ---------------------------------------------------------------------------


def infer_operator_kind(spec: Mapping[str, Any]) -> OperatorKind:
    """Statically infer the output `OperatorKind` of an operator node (validating composition)."""
    if not isinstance(spec, Mapping) or "op" not in spec:
        raise BehaviorConfigError(f"Operator spec must be a mapping with 'op', got {spec!r}")
    op = str(spec["op"])
    if op not in ALL_EVAL_OPS:
        raise BehaviorConfigError(f"Unknown behavioral operator '{op}'")

    if op in BELIEF_OPS:
        if "input" in spec or "downstream" in spec:
            child = spec.get("downstream", spec.get("input"))
            return infer_operator_kind(child)
        return OperatorKind.BELIEF

    if op in VALUATION_OPS:
        return OperatorKind.VALUATION

    if op == "std.reasoning.level_k@1":
        # Level-k can serve as a valuation operator (returning expected utilities U^(k))
        # or directly as a choice operator when configured with output_mode="choice".
        if spec.get("output_mode") == "choice":
            return OperatorKind.CHOICE
        return OperatorKind.VALUATION

    if op in CHOICE_OPS:
        return OperatorKind.CHOICE

    if op == "std.combine.dual_system_switch@1":
        k1 = infer_operator_kind(spec["system_1"])
        k2 = infer_operator_kind(spec["system_2"])
        if k1 != k2:
            raise BehaviorConfigError(
                f"dual_system_switch branches must share output kind, got {k1.value} vs {k2.value}"
            )
        return k1

    if op == "std.combine.regime_switch@1":
        if "default" not in spec or not isinstance(spec["default"], Mapping):
            raise BehaviorConfigError("regime_switch requires a mandatory 'default' branch")
        default_strat = spec["default"].get("strategy", spec["default"])
        base_kind = infer_operator_kind(default_strat)
        for idx, br in enumerate(spec.get("branches", [])):
            if not isinstance(br, Mapping) or "strategy" not in br:
                raise BehaviorConfigError(f"regime_switch branch[{idx}] must contain 'strategy'")
            bk = infer_operator_kind(br["strategy"])
            if bk != base_kind:
                raise BehaviorConfigError(
                    f"regime_switch branch[{idx}] kind {bk.value} != default kind {base_kind.value}"
                )
        return base_kind

    raise BehaviorConfigError(f"Unable to infer operator kind for '{op}'")


def validate_operator_tree(
    spec: Mapping[str, Any],
    *,
    expected_kind: OperatorKind | None = None,
    evaluator: SafeExprEvaluator | None = None,
) -> OperatorKind:
    """Recursively validate operator names, static types, parameter guards, and SafeExpr strings."""
    ev = evaluator or SafeExprEvaluator()
    if not isinstance(spec, Mapping) or "op" not in spec:
        raise BehaviorConfigError(f"Operator node must be a mapping with 'op', got {spec!r}")
    op = str(spec["op"])
    if op not in ALL_EVAL_OPS:
        raise BehaviorConfigError(f"Unknown behavioral operator '{op}'")

    def _check_expr_field(key: str) -> None:
        if key in spec and spec[key] is not None:
            if not isinstance(spec[key], str) or not spec[key].strip():
                raise BehaviorConfigError(f"{op}.{key} must be a non-empty SafeExpr string")
            try:
                ev.validate(spec[key])
            except SafeExprError as exc:
                raise BehaviorConfigError(f"Invalid SafeExpr in {op}.{key}: {exc}") from exc

    # Operator-specific static validation
    if op == "std.value.cpt@1":
        gg = ensure_finite_float(spec.get("gamma_gain", 0.61), "gamma_gain")
        gl = ensure_finite_float(spec.get("gamma_loss", 0.69), "gamma_loss")
        if gg < CPT_MIN_GAMMA or gl < CPT_MIN_GAMMA:
            raise BehaviorConfigError(
                f"std.value.cpt@1 requires gamma_gain >= {CPT_MIN_GAMMA} and "
                f"gamma_loss >= {CPT_MIN_GAMMA} (Ingersoll 2008), got ({gg}, {gl})"
            )
        for k in ("alpha", "beta", "loss_aversion", "scale"):
            default_v = {"alpha": 0.88, "beta": 0.88, "loss_aversion": 2.25, "scale": 1.0}[k]
            if ensure_finite_float(spec.get(k, default_v), k) <= 0.0:
                raise BehaviorConfigError(f"std.value.cpt@1.{k} must be strictly positive")
        _check_expr_field("reference_point_expr")

    elif op == "std.value.inequity_aversion@1":
        alpha = ensure_finite_float(spec.get("alpha", 0.85), "alpha")
        beta = ensure_finite_float(spec.get("beta", 0.315), "beta")
        if not (0.0 <= beta < 1.0) or alpha < beta:
            raise BehaviorConfigError(
                f"Fehr-Schmidt inequity_aversion requires alpha >= beta and 0 <= beta < 1, "
                f"got alpha={alpha}, beta={beta}"
            )
        for k in ("own_payoff_expr", "peer_payoff_expr", "peer_payoffs_expr"):
            _check_expr_field(k)

    elif op == "std.value.hyperbolic_discount@1":
        beta = ensure_finite_float(spec.get("beta", 0.7), "beta")
        delta = ensure_finite_float(spec.get("delta", 0.95), "delta")
        if not (0.0 < beta <= 1.0) or not (0.0 < delta <= 1.0):
            raise BehaviorConfigError("hyperbolic_discount requires 0 < beta <= 1 and 0 < delta <= 1")
        soph = str(spec.get("sophistication", "naive"))
        if soph not in ("naive", "sophisticated", "partial"):
            raise BehaviorConfigError(f"hyperbolic_discount sophistication must be naive|sophisticated|partial, got {soph!r}")
        if "beta_hat" in spec and spec["beta_hat"] is not None:
            bh = ensure_finite_float(spec["beta_hat"], "beta_hat")
            if not (beta - 1e-12 <= bh <= 1.0 + 1e-12):
                raise BehaviorConfigError(f"O'Donoghue-Rabin beta_hat={bh} must lie in [beta={beta}, 1.0]")

    elif op == "std.value.additive@1":
        terms = spec.get("terms", [])
        if not isinstance(terms, Sequence) or isinstance(terms, (str, bytes)):
            raise BehaviorConfigError("std.value.additive@1 requires a sequence 'terms'")
        for idx, t in enumerate(terms):
            if not isinstance(t, Mapping):
                raise BehaviorConfigError(f"additive term[{idx}] must be a mapping")
            if "expr" in t and t["expr"] is not None:
                try:
                    ev.validate(str(t["expr"]))
                except SafeExprError as exc:
                    raise BehaviorConfigError(f"Invalid SafeExpr in additive term[{idx}]: {exc}") from exc

    elif op == "std.value.social_conformity@1":
        mech = str(spec.get("mechanism", "normative_conformity"))
        if mech not in ("normative_conformity", "threshold_adoption", "spiral_of_silence"):
            raise BehaviorConfigError(f"Unknown social_conformity mechanism: {mech!r}")
        for k in ("private_belief_expr", "observed_majority_expr", "adoption_rate_expr", "threshold_expr", "expression_expr"):
            _check_expr_field(k)
        if "base" in spec and spec["base"] is not None:
            validate_operator_tree(spec["base"], expected_kind=OperatorKind.VALUATION, evaluator=ev)

    elif op == "std.value.reciprocity@1":
        for k in ("own_payoff_expr", "peer_kindness_expr", "peer_coop_rate_expr", "intent_weight_expr", "action_kindness_expr"):
            _check_expr_field(k)

    elif op == "std.value.cognitive_dissonance@1":
        for k in ("belief_expr", "stance_expr", "base_utility_expr", "initial_belief_expr"):
            _check_expr_field(k)
        if "base" in spec and spec["base"] is not None:
            validate_operator_tree(spec["base"], expected_kind=OperatorKind.VALUATION, evaluator=ev)

    elif op == "std.value.social_identity@1":
        _check_expr_field("salience_expr")
        if "base" in spec and spec["base"] is not None:
            validate_operator_tree(spec["base"], expected_kind=OperatorKind.VALUATION, evaluator=ev)
        for grp in spec.get("groups", []):
            if isinstance(grp, Mapping) and "salience_expr" in grp and grp["salience_expr"] is not None:
                try:
                    ev.validate(str(grp["salience_expr"]))
                except SafeExprError as exc:
                    raise BehaviorConfigError(f"Invalid SafeExpr in social_identity.groups: {exc}") from exc

    elif op == "std.value.consideration_filter@1":
        k_val = spec.get("max_considered", 5)
        if isinstance(k_val, bool) or not isinstance(k_val, int) or k_val < 1:
            raise BehaviorConfigError("consideration_filter.max_considered must be a positive integer")
        mode = str(spec.get("mode", "top_k"))
        if mode not in ("top_k", "random_sample", "salience_weighted_sample"):
            raise BehaviorConfigError(f"Unknown consideration_filter mode: {mode!r}")
        _check_expr_field("salience_expr")
        if "input" in spec and spec["input"] is not None:
            validate_operator_tree(spec["input"], expected_kind=OperatorKind.VALUATION, evaluator=ev)

    elif op == "std.belief.bayesian@1":
        for k in ("signal_expr", "signals_expr"):
            _check_expr_field(k)
        downstream = spec.get("downstream", spec.get("input"))
        if downstream is not None:
            validate_operator_tree(downstream, expected_kind=expected_kind, evaluator=ev)

    elif op == "std.belief.bounded_confidence@1":
        _check_expr_field("peer_belief_expr")
        _check_expr_field("initial_belief_expr")
        downstream = spec.get("downstream", spec.get("input"))
        if downstream is not None:
            validate_operator_tree(downstream, expected_kind=expected_kind, evaluator=ev)

    elif op == "std.reasoning.level_k@1":
        lvl = spec.get("level", 1)
        if isinstance(lvl, bool) or not isinstance(lvl, int) or lvl < 0 or lvl > 10:
            raise BehaviorConfigError(f"level_k.level must be an integer in [0, 10], got {lvl!r}")
        _check_expr_field("payoff_expr")
        _check_expr_field("level_0_mean_expr")
        if "level_0_scale" in spec and spec["level_0_scale"] is not None:
            if ensure_finite_float(spec["level_0_scale"], "level_0_scale") <= 0.0:
                raise BehaviorConfigError("level_k.level_0_scale must be strictly positive")

    elif op == "std.equilibrium.qre@1":
        lam = ensure_finite_float(spec.get("lambda", spec.get("lambda_", 1.0)), "lambda")
        if lam < 0.0:
            raise BehaviorConfigError(f"QRE lambda must be >= 0, got {lam}")
        tol = ensure_finite_float(spec.get("tolerance", 1e-8), "tolerance")
        if tol <= 0.0:
            raise BehaviorConfigError("QRE tolerance must be > 0")
        max_it = spec.get("max_iterations", 500)
        if isinstance(max_it, bool) or not isinstance(max_it, int) or max_it < 1:
            raise BehaviorConfigError("QRE max_iterations must be a positive integer")
        damp = ensure_finite_float(spec.get("damping", 0.5), "damping")
        if not (0.0 < damp <= 1.0):
            raise BehaviorConfigError("QRE damping must be in (0, 1]")

    elif op in ("std.choice.logit@1", "std.choice.quantal_response@1"):
        if "temperature" in spec and ensure_finite_float(spec["temperature"], "temperature") <= 0.0:
            raise BehaviorConfigError("Logit temperature must be strictly positive")
        if "lambda" in spec and ensure_finite_float(spec["lambda"], "lambda") <= 0.0:
            raise BehaviorConfigError("Logit precision lambda must be strictly positive")
        if "input" not in spec:
            raise BehaviorConfigError(f"{op} requires a valuation 'input'")
        validate_operator_tree(spec["input"], expected_kind=OperatorKind.VALUATION, evaluator=ev)

    elif op == "std.choice.argmax@1":
        if "input" not in spec:
            raise BehaviorConfigError("std.choice.argmax@1 requires a valuation 'input'")
        validate_operator_tree(spec["input"], expected_kind=OperatorKind.VALUATION, evaluator=ev)

    elif op == "std.choice.satisficing@1":
        if "input" not in spec:
            raise BehaviorConfigError("std.choice.satisficing@1 requires a valuation 'input'")
        validate_operator_tree(spec["input"], expected_kind=OperatorKind.VALUATION, evaluator=ev)
        order = str(spec.get("search_order", "addressed_random"))
        if order not in ("addressed_random", "declared"):
            raise BehaviorConfigError(f"Invalid satisficing search_order: {order!r}")
        on_exh = str(spec.get("on_exhaustion", "best_seen"))
        if on_exh not in ("best_seen", "outside_option"):
            raise BehaviorConfigError(f"Invalid satisficing on_exhaustion: {on_exh!r}")
        ms = spec.get("max_search", 12)
        if isinstance(ms, bool) or not isinstance(ms, int) or ms < 1:
            raise BehaviorConfigError("satisficing.max_search must be a positive integer")
        _check_expr_field("aspiration_expr")

    elif op == "std.choice.habit_inertia@1":
        h = ensure_finite_float(spec.get("inertia", 0.25), "inertia")
        if not (0.0 <= h <= 1.0):
            raise BehaviorConfigError(f"habit_inertia inertia must be in [0, 1], got {h}")
        mode = str(spec.get("memory_mode", "last_selected"))
        if mode not in ("last_selected", "last_admitted", "last_successful"):
            raise BehaviorConfigError(f"Invalid habit_inertia memory_mode: {mode!r}")
        if "input" not in spec:
            raise BehaviorConfigError("std.choice.habit_inertia@1 requires a choice 'input'")
        validate_operator_tree(spec["input"], expected_kind=OperatorKind.CHOICE, evaluator=ev)

    elif op == "std.combine.utility_blend@1":
        comps = spec.get("components", [])
        if not isinstance(comps, Sequence) or isinstance(comps, (str, bytes)) or not comps:
            raise BehaviorConfigError("std.combine.utility_blend@1 requires a non-empty 'components' sequence")
        norm = str(spec.get("normalization", "none"))
        if norm not in ("none", "zscore", "minmax"):
            raise BehaviorConfigError(f"Invalid utility_blend normalization: {norm!r}")
        for idx, comp in enumerate(comps):
            if not isinstance(comp, Mapping) or "strategy" not in comp:
                raise BehaviorConfigError(f"utility_blend component[{idx}] requires 'strategy'")
            ensure_finite_float(comp.get("weight", 1.0), f"component[{idx}].weight")
            validate_operator_tree(comp["strategy"], expected_kind=OperatorKind.VALUATION, evaluator=ev)

    elif op == "std.combine.policy_mixture@1":
        comps = spec.get("components", [])
        if not isinstance(comps, Sequence) or isinstance(comps, (str, bytes)) or not comps:
            raise BehaviorConfigError("std.combine.policy_mixture@1 requires a non-empty 'components' sequence")
        weights: list[float] = []
        for idx, comp in enumerate(comps):
            if not isinstance(comp, Mapping) or "strategy" not in comp:
                raise BehaviorConfigError(f"policy_mixture component[{idx}] requires 'strategy'")
            w = ensure_finite_float(comp.get("weight", 0.0), f"policy_mixture component[{idx}].weight")
            if w < 0.0:
                raise BehaviorConfigError(f"policy_mixture weights must be >= 0, got {w}")
            weights.append(w)
            validate_operator_tree(comp["strategy"], expected_kind=OperatorKind.CHOICE, evaluator=ev)
        if abs(math.fsum(weights) - 1.0) > 1e-6:
            raise BehaviorConfigError(
                f"policy_mixture weights must sum to 1.0, got {math.fsum(weights)}"
            )

    elif op == "std.combine.dual_system_switch@1":
        if "trigger_expr" not in spec:
            raise BehaviorConfigError("dual_system_switch requires 'trigger_expr'")
        _check_expr_field("trigger_expr")
        if "system_1" not in spec or "system_2" not in spec:
            raise BehaviorConfigError("dual_system_switch requires 'system_1' and 'system_2'")
        k1 = validate_operator_tree(spec["system_1"], expected_kind=expected_kind, evaluator=ev)
        k2 = validate_operator_tree(spec["system_2"], expected_kind=expected_kind, evaluator=ev)
        if k1 != k2:
            raise BehaviorConfigError(f"dual_system_switch branch type mismatch: {k1.value} vs {k2.value}")

    elif op == "std.combine.regime_switch@1":
        if "default" not in spec or not isinstance(spec["default"], Mapping):
            raise BehaviorConfigError("regime_switch requires mandatory 'default' branch")
        hyst = spec.get("hysteresis_ticks", 0)
        if isinstance(hyst, bool) or not isinstance(hyst, int) or hyst < 0:
            raise BehaviorConfigError("regime_switch.hysteresis_ticks must be a non-negative integer")
        default_strat = spec["default"].get("strategy", spec["default"])
        base_kind = validate_operator_tree(default_strat, expected_kind=expected_kind, evaluator=ev)
        for idx, br in enumerate(spec.get("branches", [])):
            if not isinstance(br, Mapping) or "guard" not in br or "strategy" not in br:
                raise BehaviorConfigError(f"regime_switch branch[{idx}] requires 'guard' and 'strategy'")
            try:
                ev.validate(str(br["guard"]))
            except SafeExprError as exc:
                raise BehaviorConfigError(f"Invalid SafeExpr in regime_switch.branches[{idx}].guard: {exc}") from exc
            bk = validate_operator_tree(br["strategy"], expected_kind=base_kind, evaluator=ev)
            if bk != base_kind:
                raise BehaviorConfigError(f"regime_switch branch[{idx}] type mismatch: {bk.value} vs {base_kind.value}")

    actual_kind = infer_operator_kind(spec)
    if expected_kind is not None and actual_kind != expected_kind:
        raise BehaviorConfigError(
            f"Operator '{op}' produces kind '{actual_kind.value}', expected '{expected_kind.value}'"
        )
    return actual_kind


# ---------------------------------------------------------------------------
# Belief Operator Evaluators
# ---------------------------------------------------------------------------


def evaluate_belief(
    spec: Mapping[str, Any],
    candidates: Sequence[CandidateAction],
    ctx: EvalContext,
    node_id: str,
) -> BeliefResult:
    op = str(spec["op"])
    if op == "std.belief.bayesian@1":
        slot_name = str(spec.get("state_slot", "belief_dist"))
        mem_st = ctx.memory.get(ctx.agent_id, ctx.decision_id, node_id) if ctx.memory is not None else None
        prior = (
            dict(mem_st.slots[slot_name])
            if (mem_st is not None and slot_name in mem_st.slots and isinstance(mem_st.slots[slot_name], Mapping))
            else dict(spec.get("prior", {}))
        )
        likelihoods = spec.get("likelihoods", {})
        signals: list[Any] = []
        if "signals_expr" in spec and spec["signals_expr"] is not None:
            raw_sigs = _eval_expr(ctx, str(spec["signals_expr"]), node_id=node_id, label="bayesian.signals_expr")
            if isinstance(raw_sigs, Sequence) and not isinstance(raw_sigs, (str, bytes)):
                signals.extend(raw_sigs)
            elif raw_sigs is not None:
                signals.append(raw_sigs)
        elif "signal_expr" in spec and spec["signal_expr"] is not None:
            raw_sig = _eval_expr(ctx, str(spec["signal_expr"]), node_id=node_id, label="bayesian.signal_expr")
            if raw_sig is not None:
                signals.append(raw_sig)

        posterior = compute_bayesian_posterior(
            prior,
            likelihoods,
            signals,
            on_zero_evidence=str(spec.get("on_zero_evidence", "error")),
        )
        deltas: list[BehaviorStateDelta] = []
        if bool(spec.get("persist", False)):
            expected_v = mem_st.state_version if mem_st is not None else 0
            deltas.append(
                BehaviorStateDelta(
                    agent_id=ctx.agent_id,
                    decision_id=ctx.decision_id,
                    node_id=node_id,
                    slot_updates={slot_name: posterior},
                    expected_version=expected_v,
                    updated_tick=ctx.tick,
                )
            )
        return BeliefResult(
            belief_updates={slot_name: posterior, "belief_dist": posterior},
            proposed_deltas=tuple(deltas),
            diagnostics={"prior": prior, "posterior": posterior, "signals": signals},
        )

    if op == "std.belief.bounded_confidence@1":
        slot_name = str(spec.get("state_slot", "belief"))
        belief_scale = ensure_finite_float(spec.get("belief_scale", 1.0), "belief_scale")
        if belief_scale <= 0.0:
            raise BehaviorConfigError(f"bounded_confidence belief_scale must be > 0, got {belief_scale}")
        mem_st = ctx.memory.get(ctx.agent_id, ctx.decision_id, node_id) if ctx.memory is not None else None
        if mem_st is not None and slot_name in mem_st.slots:
            cur_b = ensure_finite_float(mem_st.slots[slot_name], slot_name)
        elif "initial_belief_expr" in spec and spec["initial_belief_expr"] is not None:
            raw_ib = _eval_expr(
                ctx,
                str(spec["initial_belief_expr"]),
                node_id=node_id,
                label="bounded_confidence.initial_belief_expr",
            )
            cur_b = ensure_finite_float(raw_ib, "initial_belief_expr") / belief_scale
        else:
            cur_b = ensure_finite_float(spec.get("initial_belief", 0.5), "initial_belief")
        peers_raw: Any = None
        if "peer_belief_expr" in spec and spec["peer_belief_expr"] is not None:
            peers_raw = _eval_expr(ctx, str(spec["peer_belief_expr"]), node_id=node_id, label="bounded_confidence.peer_belief_expr")
        peer_list: list[float] = []
        if isinstance(peers_raw, Sequence) and not isinstance(peers_raw, (str, bytes)):
            peer_list = [ensure_finite_float(x, "peer_belief") for x in peers_raw]
        elif peers_raw is not None:
            peer_list = [ensure_finite_float(peers_raw, "peer_belief")]

        new_b = compute_bounded_confidence_update(
            cur_b,
            peer_list,
            epsilon=float(spec.get("epsilon", 0.25)),
            mu=float(spec.get("mu", 0.5)),
            assimilation_bias=float(spec.get("assimilation_bias", 0.0)),
            neutral_point=float(spec.get("neutral_point", 0.5)),
            aggregation=str(spec.get("aggregation", "sequential")),
            min_belief=float(spec.get("min_belief", 0.0)),
            max_belief=float(spec.get("max_belief", 1.0)),
        )
        deltas_bc: list[BehaviorStateDelta] = []
        if bool(spec.get("persist", False)):
            expected_v = mem_st.state_version if mem_st is not None else 0
            deltas_bc.append(
                BehaviorStateDelta(
                    agent_id=ctx.agent_id,
                    decision_id=ctx.decision_id,
                    node_id=node_id,
                    slot_updates={slot_name: new_b},
                    expected_version=expected_v,
                    updated_tick=ctx.tick,
                )
            )
        return BeliefResult(
            belief_updates={slot_name: new_b, "belief": new_b},
            proposed_deltas=tuple(deltas_bc),
            diagnostics={"belief_before": cur_b, "belief_after": new_b, "peer_count": len(peer_list)},
        )

    raise BehaviorConfigError(f"Unsupported belief operator: '{op}'")


def _bind_belief_outcomes(
    candidates: Sequence[CandidateAction],
    posterior: Mapping[str, float],
    payoff_by_state_key: str,
) -> tuple[CandidateAction, ...]:
    """Derive candidate `OutcomeBranch` tuples from posterior `P(theta)` and candidate state-payoffs."""
    updated: list[CandidateAction] = []
    states = sorted(posterior.keys())
    for c in candidates:
        state_payoffs = c.features.get(payoff_by_state_key)
        if isinstance(state_payoffs, Mapping):
            branches = tuple(
                OutcomeBranch(
                    prob=ensure_finite_float(posterior[s], f"posterior[{s}]"),
                    payoff=ensure_finite_float(state_payoffs[s], f"{payoff_by_state_key}[{s}]"),
                    label=s,
                )
                for s in states
                if s in state_payoffs
            )
            updated.append(
                CandidateAction(
                    action_id=c.action_id,
                    intent_type=c.intent_type,
                    payload=c.payload,
                    features=c.features,
                    outcomes=branches,
                    outcome_stream=c.outcome_stream,
                    is_outside_option=c.is_outside_option,
                    meta=c.meta,
                )
            )
        else:
            updated.append(c)
    return tuple(updated)


# ---------------------------------------------------------------------------
# Valuation Operator Evaluators
# ---------------------------------------------------------------------------


def _outcomes_for_candidate(
    c: CandidateAction,
    spec: Mapping[str, Any],
    ctx: EvalContext,
    node_id: str,
) -> tuple[OutcomeBranch, ...]:
    if c.outcomes:
        return c.outcomes
    # Support dynamic state-contingent payoff feature + belief_dist
    pbs_key = str(spec.get("payoff_by_state_feature", "payoff_by_state"))
    if pbs_key in c.features and isinstance(c.features[pbs_key], Mapping):
        belief_dist = ctx.belief_overrides.get("belief_dist")
        if belief_dist is None and ctx.memory is not None:
            for st in ctx.memory.states_for(ctx.agent_id, ctx.decision_id):
                if "belief_dist" in st.slots and isinstance(st.slots["belief_dist"], Mapping):
                    belief_dist = st.slots["belief_dist"]
                    break
        if isinstance(belief_dist, Mapping):
            pbs = c.features[pbs_key]
            return tuple(
                OutcomeBranch(prob=belief_dist[s], payoff=pbs[s], label=str(s))
                for s in sorted(belief_dist.keys())
                if s in pbs
            )
    if "payoff_feature" in spec and spec["payoff_feature"] in c.features:
        val = ensure_finite_float(c.features[spec["payoff_feature"]], str(spec["payoff_feature"]))
        return (OutcomeBranch(prob=1.0, payoff=val, label="certain"),)
    if c.is_outside_option and "outside_utility" in c.meta:
        return (OutcomeBranch(prob=1.0, payoff=float(c.meta["outside_utility"]), label="outside"),)
    return ()


def _apply_utility_curvature(x: float, spec: Mapping[str, Any]) -> float:
    fn = str(spec.get("utility_fn", "linear"))
    scale = ensure_finite_float(spec.get("scale", 1.0), "scale")
    if scale <= 0.0:
        raise BehaviorConfigError("Valuation scale must be > 0")
    z = x / scale
    if fn == "linear":
        return z
    if fn == "crra":
        eta = ensure_finite_float(spec.get("risk_aversion", 0.5), "risk_aversion")
        w0 = ensure_finite_float(spec.get("wealth_offset", 0.0), "wealth_offset")
        base = z + w0
        if base <= 0.0:
            raise BehaviorEvaluationError(f"CRRA utility requires x/scale + wealth_offset > 0, got {base}")
        if abs(eta - 1.0) < 1e-12:
            return math.log(base)
        return (base ** (1.0 - eta)) / (1.0 - eta)
    if fn == "cara":
        alpha = ensure_finite_float(spec.get("risk_aversion", 0.5), "risk_aversion")
        if abs(alpha) < 1e-12:
            return z
        return (1.0 - math.exp(max(-700.0, min(700.0, -alpha * z)))) / alpha
    if fn == "power":
        alpha = ensure_finite_float(spec.get("alpha", 0.88), "alpha")
        return math.copysign(abs(z) ** alpha, z)
    raise BehaviorConfigError(f"Unknown utility_fn: {fn!r}")


def _eval_level_k(
    spec: Mapping[str, Any],
    candidates: Sequence[CandidateAction],
    ctx: EvalContext,
    node_id: str,
) -> tuple[dict[str, float], dict[str, float], dict[str, Any]]:
    """Nagel (1995) / Camerer-Ho-Chong (2004) finite recursive Level-k reasoning."""
    level = int(spec.get("level", 1))
    ids = [c.action_id for c in candidates]
    cand_map = {c.action_id: c for c in candidates}
    n = len(ids)
    if n == 0:
        raise BehaviorEvaluationError("level_k requires non-empty candidates")

    payoff_matrix = spec.get("payoff_matrix")
    payoff_expr = spec.get("payoff_expr")
    value_feature = str(spec.get("value_feature", "value"))
    response_rule = str(spec.get("response_rule", "argmax"))
    response_temp = ensure_finite_float(spec.get("response_temperature", 0.25), "response_temperature")

    def _candidate_values() -> dict[str, float]:
        vals: dict[str, float] = {}
        for b in ids:
            cb = cand_map[b]
            if value_feature in cb.features:
                vals[b] = ensure_finite_float(cb.features[value_feature], value_feature)
            elif "grid_value" in cb.meta:
                vals[b] = ensure_finite_float(cb.meta["grid_value"], "grid_value")
            else:
                vals[b] = 0.0
        return vals

    # Optional dynamic Level-0 mean anchor (e.g., public.contest_mean with fallback to level_0_mean)
    resolved_l0_mean: float | None = None
    if (
        ("level_0_mean_expr" in spec and spec["level_0_mean_expr"] is not None)
        or ("level_0_mean" in spec and spec["level_0_mean"] is not None)
    ):
        l0_scale = ensure_finite_float(spec.get("level_0_scale", 1.0), "level_0_scale")
        if l0_scale <= 0.0:
            raise BehaviorConfigError(f"level_k.level_0_scale must be > 0, got {l0_scale}")
        if "level_0_mean_expr" in spec and spec["level_0_mean_expr"] is not None:
            try:
                raw_m = _eval_expr(
                    ctx,
                    str(spec["level_0_mean_expr"]),
                    node_id=node_id,
                    label="level_k.level_0_mean_expr",
                )
            except BehaviorEvaluationError:
                raw_m = None
            if raw_m is not None:
                resolved_l0_mean = ensure_finite_float(raw_m, "level_0_mean_expr") / l0_scale
        if resolved_l0_mean is None and "level_0_mean" in spec and spec["level_0_mean"] is not None:
            resolved_l0_mean = ensure_finite_float(spec["level_0_mean"], "level_0_mean") / l0_scale

    # Initialize Level-0 opponent belief distribution pi^(0)
    if resolved_l0_mean is not None:
        c_vals = _candidate_values()
        unique_sorted = sorted(set(c_vals.values()))
        pi = {aid: 0.0 for aid in ids}
        if resolved_l0_mean <= unique_sorted[0]:
            lo_ids = [aid for aid in ids if c_vals[aid] == unique_sorted[0]]
            for aid in lo_ids:
                pi[aid] = 1.0 / len(lo_ids)
        elif resolved_l0_mean >= unique_sorted[-1]:
            hi_ids = [aid for aid in ids if c_vals[aid] == unique_sorted[-1]]
            for aid in hi_ids:
                pi[aid] = 1.0 / len(hi_ids)
        else:
            v_lo = unique_sorted[0]
            v_hi = unique_sorted[-1]
            for v in unique_sorted:
                if v <= resolved_l0_mean:
                    v_lo = v
                if v >= resolved_l0_mean:
                    v_hi = v
                    break
            if v_hi == v_lo:
                eq_ids = [aid for aid in ids if c_vals[aid] == v_lo]
                for aid in eq_ids:
                    pi[aid] = 1.0 / len(eq_ids)
            else:
                alpha = (resolved_l0_mean - v_lo) / (v_hi - v_lo)
                lo_ids = [aid for aid in ids if c_vals[aid] == v_lo]
                hi_ids = [aid for aid in ids if c_vals[aid] == v_hi]
                for aid in lo_ids:
                    pi[aid] = (1.0 - alpha) / len(lo_ids)
                for aid in hi_ids:
                    pi[aid] = alpha / len(hi_ids)
    elif "level_0_dist" in spec and isinstance(spec["level_0_dist"], Mapping):
        raw_l0 = {aid: ensure_finite_float(spec["level_0_dist"].get(aid, 0.0), f"level_0_dist[{aid}]") for aid in ids}
        s0 = math.fsum(raw_l0.values())
        if s0 <= 0.0:
            raise BehaviorConfigError("level_0_dist must have positive total weight over candidates")
        pi = {aid: raw_l0[aid] / s0 for aid in ids}
    else:
        pi = {aid: 1.0 / n for aid in ids}

    def _expected_payoffs(opp_dist: Mapping[str, float]) -> dict[str, float]:
        if isinstance(payoff_matrix, Mapping):
            out: dict[str, float] = {}
            for a in ids:
                row = payoff_matrix.get(a)
                if not isinstance(row, Mapping):
                    raise BehaviorEvaluationError(f"level_k payoff_matrix missing row for '{a}'")
                out[a] = math.fsum(
                    opp_dist[b] * ensure_finite_float(row[b], f"payoff_matrix[{a}][{b}]")
                    for b in ids
                    if b in row
                )
            return out

        if payoff_expr is not None:
            # Compute aggregate summary of opponent distribution (mean value)
            opp_vals = _candidate_values()
            opp_mean = math.fsum(opp_dist[b] * opp_vals[b] for b in ids)
            out_expr: dict[str, float] = {}
            for a in ids:
                val = _eval_expr(
                    ctx,
                    str(payoff_expr),
                    candidate=cand_map[a],
                    node_id=node_id,
                    extra={"opp_mean": opp_mean, "opp_dist": opp_dist, "opp_values": opp_vals},
                    label="level_k.payoff_expr",
                )
                out_expr[a] = ensure_finite_float(val, f"level_k.payoff[{a}]")
            return out_expr

        raise BehaviorConfigError("std.reasoning.level_k@1 requires 'payoff_matrix' or 'payoff_expr'")

    trace: list[dict[str, float]] = [dict(pi)]
    utilities: dict[str, float] = {aid: 0.0 for aid in ids}
    base_diag: dict[str, Any] = {"level": level, "level_trace": trace}
    if resolved_l0_mean is not None:
        base_diag["level_0_mean"] = resolved_l0_mean

    if level == 0:
        # Level-0 anchor: utilities proportional to log(pi^(0)) or pi^(0)
        utilities = {aid: pi[aid] for aid in ids}
        return utilities, pi, base_diag

    for _l in range(1, level + 1):
        utilities = _expected_payoffs(pi)
        if response_rule == "argmax":
            max_u = max(utilities.values())
            best = [aid for aid in ids if abs(utilities[aid] - max_u) <= 1e-12]
            pi = {aid: (1.0 / len(best) if aid in best else 0.0) for aid in ids}
        elif response_rule == "logit":
            pi = _softmax_over_considered(utilities, ids, frozenset(ids), response_temp)
        else:
            raise BehaviorConfigError(f"Unsupported level_k response_rule: {response_rule!r}")
        trace.append(dict(pi))

    return utilities, pi, base_diag


def solve_qre(
    action_ids: Sequence[str],
    *,
    payoff_matrix: Mapping[str, Mapping[str, float]] | None = None,
    row_payoffs: Mapping[str, Mapping[str, float]] | None = None,
    col_payoffs: Mapping[str, Mapping[str, float]] | None = None,
    player_role: str = "row",
    lambda_: float = 1.0,
    tolerance: float = 1e-8,
    max_iterations: int = 500,
    damping: float = 0.5,
    on_non_convergence: str = "error",
) -> tuple[dict[str, float], dict[str, float], dict[str, Any]]:
    """McKelvey & Palfrey (1995) Quantal Response Equilibrium damped fixed-point solver.

    Solves `pi_i(a) = exp(lambda * E_{pi_{-i}}[u_i(a, a_{-i})]) / Z` explicitly to
    fixed-point tolerance `tolerance` (strictly distinct from one-step Logit!).
    """
    ids = list(action_ids)
    n = len(ids)
    if n == 0:
        raise BehaviorEvaluationError("QRE requires non-empty actions")
    lam = ensure_finite_float(lambda_, "lambda")
    if lam < 0.0:
        raise BehaviorConfigError(f"QRE lambda must be >= 0, got {lam}")

    def _logit_vec(u_map: Mapping[str, float], keys: Sequence[str]) -> dict[str, float]:
        scaled = {k: lam * u_map[k] for k in keys}
        m = max(scaled.values())
        exps = {k: math.exp(max(-700.0, min(700.0, scaled[k] - m))) for k in keys}
        z = math.fsum(exps.values())
        return {k: exps[k] / z for k in keys}

    if payoff_matrix is not None:
        # Symmetric game: single joint equilibrium distribution pi* = Logit_lambda(U(pi*))
        pi: dict[str, float] = {a: 1.0 / n for a in ids}
        converged = False
        residual = math.inf
        iters = 0
        eu: dict[str, float] = {a: 0.0 for a in ids}
        for it in range(1, max_iterations + 1):
            iters = it
            eu = {
                a: math.fsum(
                    pi[b] * ensure_finite_float(payoff_matrix[a][b], f"payoff[{a}][{b}]")
                    for b in ids
                )
                for a in ids
            }
            br = _logit_vec(eu, ids)
            residual = max(abs(br[a] - pi[a]) for a in ids)
            if residual <= tolerance:
                eu_br = {
                    a: math.fsum(
                        br[b] * ensure_finite_float(payoff_matrix[a][b], f"payoff[{a}][{b}]")
                        for b in ids
                    )
                    for a in ids
                }
                br_next = _logit_vec(eu_br, ids)
                res_br = max(abs(br_next[a] - br[a]) for a in ids)
                if res_br <= residual:
                    pi = br
                converged = True
                break
            pi = {a: (1.0 - damping) * pi[a] + damping * br[a] for a in ids}
            # Renormalize strictly
            s = math.fsum(pi.values())
            pi = {a: pi[a] / s for a in ids}

        if not converged:
            if on_non_convergence == "error":
                raise BehaviorEvaluationError(
                    f"QRE fixed-point failed to converge within {max_iterations} iterations "
                    f"(residual_linf={residual:.3e}, tol={tolerance:.3e})"
                )
            if on_non_convergence == "fallback_uniform":
                pi = {a: 1.0 / n for a in ids}
            elif on_non_convergence != "fallback_last":
                raise BehaviorConfigError(f"Invalid on_non_convergence policy: {on_non_convergence!r}")

        # Recompute exact expected utilities and fixed-point residual strictly at final returned pi
        eu = {
            a: math.fsum(
                pi[b] * ensure_finite_float(payoff_matrix[a][b], f"payoff[{a}][{b}]")
                for b in ids
            )
            for a in ids
        }
        br_final = _logit_vec(eu, ids)
        residual = max(abs(br_final[a] - pi[a]) for a in ids)
        diag = {
            "converged": converged,
            "iterations": iters,
            "residual_linf": residual,
            "lambda": lam,
            "game_type": "symmetric",
        }
        return pi, eu, diag

    if row_payoffs is not None and col_payoffs is not None:
        row_ids = sorted(row_payoffs.keys())
        col_ids = sorted(col_payoffs.keys())
        pi_r: dict[str, float] = {r: 1.0 / len(row_ids) for r in row_ids}
        pi_c: dict[str, float] = {c: 1.0 / len(col_ids) for c in col_ids}
        converged = False
        residual = math.inf
        iters = 0
        eu_r: dict[str, float] = {r: 0.0 for r in row_ids}
        eu_c: dict[str, float] = {c: 0.0 for c in col_ids}
        for it in range(1, max_iterations + 1):
            iters = it
            eu_r = {
                r: math.fsum(pi_c[c] * ensure_finite_float(row_payoffs[r][c], f"row_payoffs[{r}][{c}]") for c in col_ids)
                for r in row_ids
            }
            eu_c = {
                c: math.fsum(pi_r[r] * ensure_finite_float(col_payoffs[c][r], f"col_payoffs[{c}][{r}]") for r in row_ids)
                for c in col_ids
            }
            br_r = _logit_vec(eu_r, row_ids)
            br_c = _logit_vec(eu_c, col_ids)
            residual = max(
                max(abs(br_r[r] - pi_r[r]) for r in row_ids),
                max(abs(br_c[c] - pi_c[c]) for c in col_ids),
            )
            if residual <= tolerance:
                eu_r_br = {
                    r: math.fsum(br_c[c] * ensure_finite_float(row_payoffs[r][c], f"row_payoffs[{r}][{c}]") for c in col_ids)
                    for r in row_ids
                }
                eu_c_br = {
                    c: math.fsum(br_r[r] * ensure_finite_float(col_payoffs[c][r], f"col_payoffs[{c}][{r}]") for r in row_ids)
                    for c in col_ids
                }
                br_r_next = _logit_vec(eu_r_br, row_ids)
                br_c_next = _logit_vec(eu_c_br, col_ids)
                res_br = max(
                    max(abs(br_r_next[r] - br_r[r]) for r in row_ids),
                    max(abs(br_c_next[c] - br_c[c]) for c in col_ids),
                )
                if res_br <= residual:
                    pi_r, pi_c = br_r, br_c
                converged = True
                break
            pi_r = {r: (1.0 - damping) * pi_r[r] + damping * br_r[r] for r in row_ids}
            pi_c = {c: (1.0 - damping) * pi_c[c] + damping * br_c[c] for c in col_ids}
            sr = math.fsum(pi_r.values())
            sc = math.fsum(pi_c.values())
            pi_r = {r: pi_r[r] / sr for r in row_ids}
            pi_c = {c: pi_c[c] / sc for c in col_ids}

        if not converged:
            if on_non_convergence == "error":
                raise BehaviorEvaluationError(
                    f"Asymmetric QRE failed to converge in {max_iterations} iterations (residual={residual:.3e})"
                )
            if on_non_convergence == "fallback_uniform":
                pi_r = {r: 1.0 / len(row_ids) for r in row_ids}
                pi_c = {c: 1.0 / len(col_ids) for c in col_ids}
            elif on_non_convergence != "fallback_last":
                raise BehaviorConfigError(f"Invalid on_non_convergence policy: {on_non_convergence!r}")

        # Recompute exact expected utilities and fixed-point residual strictly on final returned (pi_r, pi_c)
        eu_r = {
            r: math.fsum(pi_c[c] * ensure_finite_float(row_payoffs[r][c], f"row_payoffs[{r}][{c}]") for c in col_ids)
            for r in row_ids
        }
        eu_c = {
            c: math.fsum(pi_r[r] * ensure_finite_float(col_payoffs[c][r], f"col_payoffs[{c}][{r}]") for r in row_ids)
            for c in col_ids
        }
        br_r_final = _logit_vec(eu_r, row_ids)
        br_c_final = _logit_vec(eu_c, col_ids)
        residual = max(
            max(abs(br_r_final[r] - pi_r[r]) for r in row_ids),
            max(abs(br_c_final[c] - pi_c[c]) for c in col_ids),
        )
        active_pi = pi_r if player_role == "row" else pi_c
        active_eu = eu_r if player_role == "row" else eu_c
        diag_asym = {
            "converged": converged,
            "iterations": iters,
            "residual_linf": residual,
            "lambda": lam,
            "game_type": "asymmetric",
            "player_role": player_role,
            "row_equilibrium": pi_r,
            "col_equilibrium": pi_c,
        }
        return (
            {a: active_pi.get(a, 0.0) for a in ids},
            {a: active_eu.get(a, 0.0) for a in ids},
            diag_asym,
        )

    raise BehaviorConfigError("std.equilibrium.qre@1 requires 'payoff_matrix' or ('row_payoffs' and 'col_payoffs')")


def evaluate_valuation(
    spec: Mapping[str, Any],
    candidates: Sequence[CandidateAction],
    ctx: EvalContext,
    node_id: str,
) -> ValuationResult:
    """Evaluate a typed Valuation operator node over `candidates`."""
    op = str(spec["op"])
    all_ids = [c.action_id for c in candidates]
    all_id_set = frozenset(all_ids)

    # Belief wrapper feeding a valuation downstream
    if op in BELIEF_OPS:
        b_res = evaluate_belief(spec, candidates, ctx, node_id)
        next_ctx = ctx.with_belief_overrides(b_res.belief_updates)
        next_cands = tuple(candidates)
        if "payoff_by_state_feature" in spec and "belief_dist" in b_res.belief_updates:
            next_cands = _bind_belief_outcomes(
                next_cands, b_res.belief_updates["belief_dist"], str(spec["payoff_by_state_feature"])
            )
        downstream = spec.get("downstream", spec.get("input"))
        if downstream is None:
            raise BehaviorConfigError(f"Belief op '{op}' used in valuation position requires 'downstream' or 'input'")
        sub_id = str(downstream.get("node_id", f"{node_id}.downstream"))
        val_res = evaluate_valuation(downstream, next_cands, next_ctx, sub_id)
        return ValuationResult(
            utilities=val_res.utilities,
            considered_ids=val_res.considered_ids,
            contributions=val_res.contributions,
            proposed_deltas=b_res.proposed_deltas + val_res.proposed_deltas,
            cognitive_mode=val_res.cognitive_mode,
            active_regime=val_res.active_regime,
            diagnostics={**val_res.diagnostics, "belief": b_res.diagnostics},
        )

    # B1: Expected Utility
    if op == "std.value.expected_utility@1":
        utilities: dict[str, float] = {}
        for c in candidates:
            branches = _outcomes_for_candidate(c, spec, ctx, node_id)
            _validate_probability_branches(branches, f"expected_utility[{c.action_id}]")
            eu = math.fsum(b.prob * _apply_utility_curvature(b.payoff, spec) for b in branches)
            utilities[c.action_id] = ensure_finite_float(eu, f"eu[{c.action_id}]")
        return ValuationResult(
            utilities=utilities,
            considered_ids=all_id_set,
            contributions={node_id: dict(utilities)},
        )

    # B2: Exact Tversky & Kahneman (1992) Cumulative Prospect Theory
    if op == "std.value.cpt@1":
        alpha = ensure_finite_float(spec.get("alpha", 0.88), "alpha")
        beta = ensure_finite_float(spec.get("beta", 0.88), "beta")
        lam = ensure_finite_float(spec.get("loss_aversion", 2.25), "loss_aversion")
        gg = ensure_finite_float(spec.get("gamma_gain", 0.61), "gamma_gain")
        gl = ensure_finite_float(spec.get("gamma_loss", 0.69), "gamma_loss")
        scale = ensure_finite_float(spec.get("scale", 1.0), "scale")

        utilities_cpt: dict[str, float] = {}
        for c in candidates:
            ref = _resolve_numeric_param(
                spec, "reference_point", "reference_point_expr", ctx, default=0.0, candidate=c, node_id=node_id
            )
            branches = _outcomes_for_candidate(c, spec, ctx, node_id)
            utilities_cpt[c.action_id] = compute_cpt_value(
                branches,
                alpha=alpha,
                beta=beta,
                loss_aversion=lam,
                gamma_gain=gg,
                gamma_loss=gl,
                reference_point=ref,
                scale=scale,
            )
        return ValuationResult(
            utilities=utilities_cpt,
            considered_ids=all_id_set,
            contributions={node_id: dict(utilities_cpt)},
            diagnostics={
                "alpha": alpha,
                "beta": beta,
                "loss_aversion": lam,
                "gamma_gain": gg,
                "gamma_loss": gl,
            },
        )

    # Additive multi-attribute utility (also powers B8 Ajzen TPB)
    if op == "std.value.additive@1":
        global_scale = ensure_finite_float(spec.get("feature_scale", 1.0), "feature_scale")
        if global_scale == 0.0:
            raise BehaviorConfigError("additive.feature_scale cannot be 0")
        intercept = ensure_finite_float(spec.get("intercept", 0.0), "intercept")
        terms = spec.get("terms", [])
        utilities_add: dict[str, float] = {}
        contribs: dict[str, dict[str, float]] = {}

        for c in candidates:
            if c.is_outside_option and "outside_utility" in c.meta and bool(spec.get("respect_outside_utility", True)):
                u_out = float(c.meta["outside_utility"])
                utilities_add[c.action_id] = u_out
                contribs.setdefault("outside_option", {})[c.action_id] = u_out
                continue
            acc = intercept
            for idx, term in enumerate(terms):
                w = ensure_finite_float(term.get("weight", 1.0), f"terms[{idx}].weight")
                t_scale = ensure_finite_float(term.get("scale", global_scale), f"terms[{idx}].scale")
                if t_scale == 0.0:
                    raise BehaviorConfigError(f"additive term[{idx}].scale cannot be 0")
                if "expr" in term and term["expr"] is not None:
                    raw_v = _eval_expr(ctx, str(term["expr"]), candidate=c, node_id=node_id, label=f"additive.terms[{idx}]")
                    t_name = str(term.get("name", f"term_{idx}"))
                else:
                    fname = str(term["feature"])
                    t_name = str(term.get("name", fname))
                    if fname in c.features:
                        raw_v = c.features[fname]
                    elif "default" in term:
                        raw_v = term["default"]
                    else:
                        raise BehaviorEvaluationError(
                            f"Candidate '{c.action_id}' missing required feature '{fname}'"
                        )
                contrib = w * (ensure_finite_float(raw_v, t_name) / t_scale)
                contribs.setdefault(t_name, {})[c.action_id] = contrib
                acc += contrib
            utilities_add[c.action_id] = ensure_finite_float(acc, f"additive[{c.action_id}]")

        return ValuationResult(
            utilities=utilities_add,
            considered_ids=all_id_set,
            contributions=contribs,
        )

    # B4: Social Conformity (explicitly separating private_belief != public_expression != observed_majority)
    if op == "std.value.social_conformity@1":
        mech = str(spec.get("mechanism", "normative_conformity"))
        base_res: ValuationResult | None = None
        if "base" in spec and spec["base"] is not None:
            sub_id = str(spec["base"].get("node_id", f"{node_id}.base"))
            base_res = evaluate_valuation(spec["base"], candidates, ctx, sub_id)

        priv_belief = _resolve_numeric_param(
            spec,
            "private_belief",
            "private_belief_expr",
            ctx,
            default=float(ctx.belief_overrides.get("belief", ctx.memory.get_slot(ctx.agent_id, ctx.decision_id, node_id, "private_belief", 0.5) if ctx.memory else 0.5)),
            node_id=node_id,
        )
        obs_majority = _resolve_numeric_param(
            spec, "observed_majority", "observed_majority_expr", ctx, default=0.5, node_id=node_id
        )
        expr_feat = str(spec.get("expression_feature", "public_expression"))
        base_feat = spec.get("base_utility_feature")
        norm_w = ensure_finite_float(spec.get("conformity_weight", 1.0), "conformity_weight")
        auth_w = ensure_finite_float(spec.get("authenticity_weight", 0.5), "authenticity_weight")
        fear = ensure_finite_float(spec.get("fear_of_isolation", 1.0), "fear_of_isolation")
        silence_u = ensure_finite_float(spec.get("silence_utility", 0.0), "silence_utility")

        utilities_conf: dict[str, float] = {}
        contribs_conf: dict[str, dict[str, float]] = dict(base_res.contributions) if base_res else {}
        norm_contrib: dict[str, float] = {}
        auth_contrib: dict[str, float] = {}

        if mech == "threshold_adoption":
            adopt_rate = _resolve_numeric_param(
                spec, "adoption_rate", "adoption_rate_expr", ctx, default=obs_majority, node_id=node_id
            )
            threshold = _resolve_numeric_param(
                spec, "threshold", "threshold_expr", ctx, default=0.5, node_id=node_id
            )
            adopt_bonus = ensure_finite_float(spec.get("adopt_bonus", 1.0), "adopt_bonus")
            adopt_flag_feat = str(spec.get("adopt_feature", "is_adopt"))
            above = adopt_rate >= threshold
            for c in candidates:
                base_u = (
                    base_res.utilities[c.action_id]
                    if base_res is not None
                    else (ensure_finite_float(c.features[base_feat], str(base_feat)) if base_feat and base_feat in c.features else 0.0)
                )
                is_adopt = bool(c.features.get(adopt_flag_feat, False))
                delta_u = (adopt_bonus if above else -adopt_bonus) if is_adopt else 0.0
                utilities_conf[c.action_id] = base_u + delta_u
                norm_contrib[c.action_id] = delta_u
            contribs_conf["threshold_adoption"] = norm_contrib
            return ValuationResult(
                utilities=utilities_conf,
                considered_ids=base_res.considered_ids if base_res else all_id_set,
                contributions=contribs_conf,
                proposed_deltas=base_res.proposed_deltas if base_res else (),
                diagnostics={
                    "mechanism": mech,
                    "private_belief": priv_belief,
                    "observed_majority": obs_majority,
                    "adoption_rate": adopt_rate,
                    "threshold": threshold,
                },
            )

        for c in candidates:
            base_u = (
                base_res.utilities[c.action_id]
                if base_res is not None
                else (ensure_finite_float(c.features[base_feat], str(base_feat)) if base_feat and base_feat in c.features else 0.0)
            )
            # Determine candidate's public_expression (None for silent/outside option)
            pub_expr: float | None
            if "expression_expr" in spec and spec["expression_expr"] is not None:
                raw_e = _eval_expr(ctx, str(spec["expression_expr"]), candidate=c, node_id=node_id, label="expression_expr")
                pub_expr = None if raw_e is None else ensure_finite_float(raw_e, "public_expression")
            elif expr_feat in c.features and c.features[expr_feat] is not None:
                pub_expr = ensure_finite_float(c.features[expr_feat], expr_feat)
            elif c.is_outside_option:
                pub_expr = None
            else:
                pub_expr = None

            if mech == "spiral_of_silence":
                if pub_expr is None or c.is_outside_option:
                    # Silence avoids public isolation penalty
                    u_val = base_u + silence_u
                    norm_contrib[c.action_id] = 0.0
                    auth_contrib[c.action_id] = silence_u
                else:
                    iso_cost = -norm_w * fear * abs(pub_expr - obs_majority)
                    expr_gain = auth_w * (1.0 - abs(pub_expr - priv_belief))
                    u_val = base_u + iso_cost + expr_gain
                    norm_contrib[c.action_id] = iso_cost
                    auth_contrib[c.action_id] = expr_gain
            else:
                # normative_conformity
                if pub_expr is None:
                    u_val = base_u
                    norm_contrib[c.action_id] = 0.0
                    auth_contrib[c.action_id] = 0.0
                else:
                    c_norm = -norm_w * abs(pub_expr - obs_majority)
                    c_auth = -auth_w * abs(pub_expr - priv_belief)
                    u_val = base_u + c_norm + c_auth
                    norm_contrib[c.action_id] = c_norm
                    auth_contrib[c.action_id] = c_auth
            utilities_conf[c.action_id] = u_val

        contribs_conf["normative_pressure"] = norm_contrib
        contribs_conf["authenticity"] = auth_contrib
        return ValuationResult(
            utilities=utilities_conf,
            considered_ids=base_res.considered_ids if base_res else all_id_set,
            contributions=contribs_conf,
            proposed_deltas=base_res.proposed_deltas if base_res else (),
            diagnostics={
                "mechanism": mech,
                "private_belief": priv_belief,
                "observed_majority": obs_majority,
            },
        )

    # B5a: Fehr–Schmidt (1999) Inequity Aversion
    if op == "std.value.inequity_aversion@1":
        alpha = ensure_finite_float(spec.get("alpha", 0.85), "alpha")
        beta = ensure_finite_float(spec.get("beta", 0.315), "beta")
        if not (0.0 <= beta < 1.0) or alpha < beta:
            raise BehaviorConfigError(f"Fehr-Schmidt requires alpha >= beta and 0 <= beta < 1, got ({alpha}, {beta})")
        own_feat = str(spec.get("own_payoff_feature", "own_payoff"))
        peer_feat = str(spec.get("peer_payoff_feature", "peer_payoff"))
        peers_feat = str(spec.get("peer_payoffs_feature", "peer_payoffs"))

        utilities_fs: dict[str, float] = {}
        envy_c: dict[str, float] = {}
        guilt_c: dict[str, float] = {}
        for c in candidates:
            if "own_payoff_expr" in spec and spec["own_payoff_expr"] is not None:
                x_i = ensure_finite_float(_eval_expr(ctx, str(spec["own_payoff_expr"]), candidate=c, node_id=node_id), "own_payoff")
            else:
                x_i = ensure_finite_float(c.features.get(own_feat, 0.0), own_feat)

            peer_vals: list[float]
            if "peer_payoffs_expr" in spec and spec["peer_payoffs_expr"] is not None:
                raw_ps = _eval_expr(ctx, str(spec["peer_payoffs_expr"]), candidate=c, node_id=node_id)
                peer_vals = [ensure_finite_float(p, "peer_payoff") for p in raw_ps]
            elif peers_feat in c.features and isinstance(c.features[peers_feat], Sequence) and not isinstance(c.features[peers_feat], (str, bytes)):
                peer_vals = [ensure_finite_float(p, peers_feat) for p in c.features[peers_feat]]
            elif "peer_payoff_expr" in spec and spec["peer_payoff_expr"] is not None:
                peer_vals = [ensure_finite_float(_eval_expr(ctx, str(spec["peer_payoff_expr"]), candidate=c, node_id=node_id), "peer_payoff")]
            else:
                peer_vals = [ensure_finite_float(c.features.get(peer_feat, x_i), peer_feat)]

            if peer_vals:
                m = len(peer_vals)
                disadv = math.fsum(max(xj - x_i, 0.0) for xj in peer_vals) / m
                adv = math.fsum(max(x_i - xj, 0.0) for xj in peer_vals) / m
            else:
                disadv = 0.0
                adv = 0.0
            envy = -alpha * disadv
            guilt = -beta * adv
            utilities_fs[c.action_id] = x_i + envy + guilt
            envy_c[c.action_id] = envy
            guilt_c[c.action_id] = guilt
        return ValuationResult(
            utilities=utilities_fs,
            considered_ids=all_id_set,
            contributions={"disadvantageous_inequity": envy_c, "advantageous_inequity": guilt_c},
            diagnostics={"alpha": alpha, "beta": beta},
        )

    # B5b: Rabin (1993) / Falk–Fischbacher (2006) Intent-Sensitive Conditional Reciprocity
    if op == "std.value.reciprocity@1":
        rho = ensure_finite_float(spec.get("reciprocity_weight", 1.0), "reciprocity_weight")
        ref_coop = ensure_finite_float(spec.get("reference_kindness", 0.5), "reference_kindness")
        own_feat = str(spec.get("own_payoff_feature", "own_payoff"))
        kind_feat = str(spec.get("action_kindness_feature", "action_kindness"))

        if "peer_kindness_expr" in spec and spec["peer_kindness_expr"] is not None:
            peer_kindness = ensure_finite_float(
                _eval_expr(ctx, str(spec["peer_kindness_expr"]), node_id=node_id, label="peer_kindness_expr"),
                "peer_kindness",
            )
        elif "peer_coop_rate_expr" in spec and spec["peer_coop_rate_expr"] is not None:
            coop = ensure_finite_float(
                _eval_expr(ctx, str(spec["peer_coop_rate_expr"]), node_id=node_id, label="peer_coop_rate_expr"),
                "peer_coop_rate",
            )
            peer_kindness = coop - ref_coop
        else:
            peer_kindness = ensure_finite_float(spec.get("peer_kindness", 0.0), "peer_kindness")

        intent_weight = _resolve_numeric_param(
            spec, "intent_weight", "intent_weight_expr", ctx, default=1.0, node_id=node_id
        )
        if not (0.0 <= intent_weight <= 1.0):
            raise BehaviorEvaluationError(f"reciprocity intent_weight must be in [0, 1], got {intent_weight}")

        utilities_rec: dict[str, float] = {}
        recip_c: dict[str, float] = {}
        for c in candidates:
            if "own_payoff_expr" in spec and spec["own_payoff_expr"] is not None:
                x_i = ensure_finite_float(_eval_expr(ctx, str(spec["own_payoff_expr"]), candidate=c, node_id=node_id), "own_payoff")
            else:
                x_i = ensure_finite_float(c.features.get(own_feat, 0.0), own_feat)
            if "action_kindness_expr" in spec and spec["action_kindness_expr"] is not None:
                k_i = ensure_finite_float(_eval_expr(ctx, str(spec["action_kindness_expr"]), candidate=c, node_id=node_id), "action_kindness")
            else:
                k_i = ensure_finite_float(c.features.get(kind_feat, 0.0), kind_feat)
            rec_term = rho * peer_kindness * intent_weight * k_i
            utilities_rec[c.action_id] = x_i + rec_term
            recip_c[c.action_id] = rec_term
        return ValuationResult(
            utilities=utilities_rec,
            considered_ids=all_id_set,
            contributions={"reciprocity": recip_c},
            diagnostics={"peer_kindness": peer_kindness, "intent_weight": intent_weight, "reciprocity_weight": rho},
        )

    # B7b: Festinger Cognitive Dissonance penalty
    if op == "std.value.cognitive_dissonance@1":
        lam_d = ensure_finite_float(spec.get("dissonance_weight", spec.get("lambda", 1.0)), "dissonance_weight")
        power = ensure_finite_float(spec.get("power", 1.0), "power")
        stance_feat = str(spec.get("stance_feature", "stance"))
        base_feat = spec.get("base_utility_feature")
        slot_name = str(spec.get("belief_slot", "belief"))

        base_res_d: ValuationResult | None = None
        if "base" in spec and spec["base"] is not None:
            sub_id = str(spec["base"].get("node_id", f"{node_id}.base"))
            base_res_d = evaluate_valuation(spec["base"], candidates, ctx, sub_id)

        if "belief_expr" in spec and spec["belief_expr"] is not None:
            belief = ensure_finite_float(_eval_expr(ctx, str(spec["belief_expr"]), node_id=node_id), "belief")
        elif slot_name in ctx.belief_overrides:
            belief = ensure_finite_float(ctx.belief_overrides[slot_name], slot_name)
        elif "belief" in ctx.belief_overrides:
            belief = ensure_finite_float(ctx.belief_overrides["belief"], "belief")
        else:
            mem_b = None
            if ctx.memory is not None:
                st_self = ctx.memory.get(ctx.agent_id, ctx.decision_id, node_id)
                if st_self is not None and slot_name in st_self.slots:
                    mem_b = st_self.slots[slot_name]
                else:
                    for st in ctx.memory.states_for(ctx.agent_id, ctx.decision_id):
                        if slot_name in st.slots:
                            mem_b = st.slots[slot_name]
                            break
            if mem_b is not None:
                belief = ensure_finite_float(mem_b, "belief")
            elif "initial_belief_expr" in spec and spec["initial_belief_expr"] is not None:
                b_scale = ensure_finite_float(spec.get("belief_scale", 1.0), "belief_scale")
                if b_scale <= 0.0:
                    raise BehaviorConfigError(f"cognitive_dissonance belief_scale must be > 0, got {b_scale}")
                raw_ib = _eval_expr(
                    ctx,
                    str(spec["initial_belief_expr"]),
                    node_id=node_id,
                    label="cognitive_dissonance.initial_belief_expr",
                )
                belief = ensure_finite_float(raw_ib, "initial_belief_expr") / b_scale
            else:
                belief = ensure_finite_float(spec.get("initial_belief", 0.5), "belief")

        utilities_cd: dict[str, float] = {}
        pen_c: dict[str, float] = {}
        for c in candidates:
            if base_res_d is not None:
                u0 = base_res_d.utilities[c.action_id]
            elif "base_utility_expr" in spec and spec["base_utility_expr"] is not None:
                u0 = ensure_finite_float(_eval_expr(ctx, str(spec["base_utility_expr"]), candidate=c, node_id=node_id), "base_utility")
            elif base_feat and base_feat in c.features:
                u0 = ensure_finite_float(c.features[base_feat], str(base_feat))
            else:
                u0 = 0.0

            if "stance_expr" in spec and spec["stance_expr"] is not None:
                stance = ensure_finite_float(_eval_expr(ctx, str(spec["stance_expr"]), candidate=c, node_id=node_id), "stance")
            elif stance_feat in c.features and c.features[stance_feat] is not None:
                stance = ensure_finite_float(c.features[stance_feat], stance_feat)
            else:
                stance = belief  # Neutral action incurs zero dissonance

            penalty = -lam_d * (abs(stance - belief) ** power)
            utilities_cd[c.action_id] = u0 + penalty
            pen_c[c.action_id] = penalty

        contribs_cd = dict(base_res_d.contributions) if base_res_d else {}
        contribs_cd["cognitive_dissonance"] = pen_c
        return ValuationResult(
            utilities=utilities_cd,
            considered_ids=base_res_d.considered_ids if base_res_d else all_id_set,
            contributions=contribs_cd,
            proposed_deltas=base_res_d.proposed_deltas if base_res_d else (),
            diagnostics={"belief": belief, "dissonance_weight": lam_d},
        )

    # B9: Laibson (1997) Quasi-Hyperbolic Discounting + O'Donoghue-Rabin (1999) beta_hat
    if op == "std.value.hyperbolic_discount@1":
        beta = ensure_finite_float(spec.get("beta", 0.7), "beta")
        delta = ensure_finite_float(spec.get("delta", 0.95), "delta")
        soph = str(spec.get("sophistication", "naive"))
        if "beta_hat" in spec and spec["beta_hat"] is not None:
            beta_hat = ensure_finite_float(spec["beta_hat"], "beta_hat")
        elif soph == "sophisticated":
            beta_hat = beta
        else:
            beta_hat = 1.0
        if not (beta - 1e-12 <= beta_hat <= 1.0 + 1e-12):
            raise BehaviorConfigError(f"O'Donoghue-Rabin beta_hat={beta_hat} must lie in [beta={beta}, 1.0]")

        scale = ensure_finite_float(spec.get("scale", 1.0), "scale")
        tempt_feat = str(spec.get("future_temptation_feature", "future_temptation_cost"))
        commit_feat = str(spec.get("commitment_benefit_feature", "commitment_benefit"))

        utilities_hd: dict[str, float] = {}
        present_c: dict[str, float] = {}
        future_c: dict[str, float] = {}
        for c in candidates:
            stream = c.outcome_stream
            if not stream:
                if c.is_outside_option and "outside_utility" in c.meta:
                    stream = (float(c.meta["outside_utility"]),)
                else:
                    raise BehaviorEvaluationError(
                        f"hyperbolic_discount candidate '{c.action_id}' has empty outcome_stream"
                    )
            u0 = stream[0] / scale
            disc_future = math.fsum(
                (delta**k) * (stream[k] / scale) for k in range(1, len(stream))
            )
            val = u0 + beta * disc_future

            # O'Donoghue-Rabin perceived future self-control sophistication effect:
            # Perceived future present-bias gap is (1.0 - beta_hat) in [0, 1 - beta].
            # Naive (beta_hat=1.0) perceives 0 gap; sophisticated (beta_hat=beta) perceives full gap (1 - beta).
            perceived_bias_gap = 1.0 - beta_hat
            if tempt_feat in c.features and c.features[tempt_feat] is not None:
                val -= perceived_bias_gap * beta * delta * ensure_finite_float(c.features[tempt_feat], tempt_feat) / scale
            if commit_feat in c.features and c.features[commit_feat] is not None:
                val += perceived_bias_gap * beta * delta * ensure_finite_float(c.features[commit_feat], commit_feat) / scale

            utilities_hd[c.action_id] = ensure_finite_float(val, f"hyperbolic[{c.action_id}]")
            present_c[c.action_id] = u0
            future_c[c.action_id] = val - u0

        return ValuationResult(
            utilities=utilities_hd,
            considered_ids=all_id_set,
            contributions={"present_utility": present_c, "discounted_future": future_c},
            diagnostics={
                "beta": beta,
                "delta": delta,
                "sophistication": soph,
                "beta_hat": beta_hat,
            },
        )

    # B12: Social Identity & Group-Based Preference (Tajfel-Turner / Akerlof-Kranton)
    if op == "std.value.social_identity@1":
        lam_id = ensure_finite_float(spec.get("identity_weight", spec.get("lambda", 1.0)), "identity_weight")
        base_feat = spec.get("base_utility_feature")
        id_values_feat = str(spec.get("identity_values_feature", "identity_values"))

        base_res_id: ValuationResult | None = None
        if "base" in spec and spec["base"] is not None:
            sub_id = str(spec["base"].get("node_id", f"{node_id}.base"))
            base_res_id = evaluate_valuation(spec["base"], candidates, ctx, sub_id)

        saliences: dict[str, float] = {}
        if "salience_expr" in spec and spec["salience_expr"] is not None:
            raw_sal = _eval_expr(ctx, str(spec["salience_expr"]), node_id=node_id, label="social_identity.salience_expr")
            if not isinstance(raw_sal, Mapping):
                raise BehaviorEvaluationError("social_identity.salience_expr must evaluate to a group->salience mapping")
            saliences = {str(g): ensure_finite_float(v, f"salience[{g}]") for g, v in raw_sal.items()}
        elif "saliences" in spec and isinstance(spec["saliences"], Mapping):
            saliences = {str(g): ensure_finite_float(v, f"salience[{g}]") for g, v in spec["saliences"].items()}

        group_defs = spec.get("groups", [])
        utilities_id: dict[str, float] = {}
        id_contrib: dict[str, float] = {}
        for c in candidates:
            base_u = (
                base_res_id.utilities[c.action_id]
                if base_res_id is not None
                else (ensure_finite_float(c.features[base_feat], str(base_feat)) if base_feat and base_feat in c.features else 0.0)
            )
            group_sum = 0.0
            if group_defs:
                for gdef in group_defs:
                    gname = str(gdef["group"])
                    if "salience_expr" in gdef and gdef["salience_expr"] is not None:
                        s_ig = ensure_finite_float(_eval_expr(ctx, str(gdef["salience_expr"]), candidate=c, node_id=node_id), f"salience[{gname}]")
                    else:
                        s_ig = ensure_finite_float(gdef.get("salience", saliences.get(gname, 0.0)), f"salience[{gname}]")
                    pfeat = str(gdef.get("prescription_feature", gname))
                    if pfeat in c.features:
                        i_ga = ensure_finite_float(c.features[pfeat], pfeat)
                    elif id_values_feat in c.features and isinstance(c.features[id_values_feat], Mapping):
                        i_ga = ensure_finite_float(c.features[id_values_feat].get(gname, 0.0), f"{id_values_feat}[{gname}]")
                    else:
                        i_ga = 0.0
                    group_sum += s_ig * i_ga
            elif saliences and id_values_feat in c.features and isinstance(c.features[id_values_feat], Mapping):
                iv_map = c.features[id_values_feat]
                group_sum = math.fsum(
                    saliences[g] * ensure_finite_float(iv_map.get(g, 0.0), f"{id_values_feat}[{g}]")
                    for g in sorted(saliences.keys())
                )
            term = lam_id * group_sum
            utilities_id[c.action_id] = base_u + term
            id_contrib[c.action_id] = term

        contribs_id = dict(base_res_id.contributions) if base_res_id else {}
        contribs_id["social_identity"] = id_contrib
        return ValuationResult(
            utilities=utilities_id,
            considered_ids=base_res_id.considered_ids if base_res_id else all_id_set,
            contributions=contribs_id,
            proposed_deltas=base_res_id.proposed_deltas if base_res_id else (),
            diagnostics={"identity_weight": lam_id, "saliences": saliences},
        )

    # B6: EWA Attraction reader (pure functional read strictly bound to target memory node)
    if op == "std.value.ewa_attraction@1":
        mem_node = str(
            spec.get("memory_node_id")
            or spec.get("learning_node_id")
            or node_id
        )
        attr_slot = str(spec.get("attractions_slot", "attractions"))
        default_attr = ensure_finite_float(spec.get("default_attraction", 0.0), "default_attraction")
        scale = ensure_finite_float(spec.get("scale", 1.0), "scale")

        attractions: Mapping[str, Any] = {}
        if ctx.memory is not None:
            st = ctx.memory.get(ctx.agent_id, ctx.decision_id, mem_node)
            if st is not None and attr_slot in st.slots and isinstance(st.slots[attr_slot], Mapping):
                attractions = st.slots[attr_slot]

        utilities_ewa = {
            c.action_id: ensure_finite_float(attractions.get(c.action_id, default_attr), f"attraction[{c.action_id}]") / scale
            for c in candidates
        }
        return ValuationResult(
            utilities=utilities_ewa,
            considered_ids=all_id_set,
            contributions={"ewa_attraction": dict(utilities_ewa)},
            diagnostics={"known_attractions": len(attractions)},
        )

    # B13: Attention & Bounded Consideration Set Filter
    if op == "std.value.consideration_filter@1":
        k_max = int(spec.get("max_considered", 5))
        mode = str(spec.get("mode", "top_k"))
        preserve_outside = bool(spec.get("preserve_outside_option", True))
        sal_feat = str(spec.get("salience_feature", "salience"))

        inner_res: ValuationResult | None = None
        if "input" in spec and spec["input"] is not None:
            sub_id = str(spec["input"].get("node_id", f"{node_id}.input"))
            inner_res = evaluate_valuation(spec["input"], candidates, ctx, sub_id)

        non_outside = [c for c in candidates if not (preserve_outside and c.is_outside_option)]
        outside = [c for c in candidates if preserve_outside and c.is_outside_option]

        def _salience_of(c: CandidateAction) -> float:
            if "salience_expr" in spec and spec["salience_expr"] is not None:
                return ensure_finite_float(_eval_expr(ctx, str(spec["salience_expr"]), candidate=c, node_id=node_id), "salience")
            if sal_feat in c.features:
                return ensure_finite_float(c.features[sal_feat], sal_feat)
            if inner_res is not None:
                return inner_res.utilities[c.action_id]
            return 0.0

        if len(non_outside) <= k_max:
            kept_non_outside = list(non_outside)
        elif mode == "top_k":
            scored = [(_salience_of(c), c.action_id, c) for c in non_outside]
            scored.sort(key=lambda t: (-t[0], t[1]))
            kept_non_outside = [t[2] for t in scored[:k_max]]
        elif mode == "random_sample":
            keyed = [
                (ctx.rng_u64(node_id, "consideration_sample", c.action_id, 0), c.action_id, c)
                for c in non_outside
            ]
            keyed.sort(key=lambda t: (t[0], t[1]))
            kept_non_outside = [t[2] for t in keyed[:k_max]]
        elif mode == "salience_weighted_sample":
            # Gumbel-top-K sampling with per-candidate CRN-stable Gumbel noise
            g_scored: list[tuple[float, str, CandidateAction]] = []
            for c in non_outside:
                sal = _salience_of(c)
                if sal <= 0.0:
                    raise BehaviorEvaluationError(
                        f"salience_weighted_sample requires strictly positive salience, got {sal} for '{c.action_id}'"
                    )
                g_score = math.log(sal) + ctx.gumbel(node_id, c.action_id, draw_purpose="consideration_gumbel")
                g_scored.append((g_score, c.action_id, c))
            g_scored.sort(key=lambda t: (-t[0], t[1]))
            kept_non_outside = [t[2] for t in g_scored[:k_max]]
        else:
            raise BehaviorConfigError(f"Unsupported consideration_filter mode: {mode!r}")

        considered = frozenset([c.action_id for c in kept_non_outside] + [c.action_id for c in outside])
        if inner_res is not None:
            considered = considered & inner_res.considered_ids
            utilities_cf = dict(inner_res.utilities)
            contribs_cf = dict(inner_res.contributions)
            deltas_cf = inner_res.proposed_deltas
        else:
            utilities_cf = {c.action_id: _salience_of(c) for c in candidates}
            contribs_cf = {"salience": dict(utilities_cf)}
            deltas_cf = ()

        return ValuationResult(
            utilities=utilities_cf,
            considered_ids=considered,
            contributions=contribs_cf,
            proposed_deltas=deltas_cf,
            diagnostics={
                "mode": mode,
                "max_considered": k_max,
                "considered_ids": sorted(considered),
                "pruned_count": len(candidates) - len(considered),
            },
        )

    # B10a: Level-k Reasoning (valuation output)
    if op == "std.reasoning.level_k@1":
        u_lk, pi_lk, diag_lk = _eval_level_k(spec, candidates, ctx, node_id)
        return ValuationResult(
            utilities=u_lk,
            considered_ids=all_id_set,
            contributions={"level_k": dict(u_lk)},
            diagnostics={**diag_lk, "level_k_dist": pi_lk},
        )

    # Combinator: Utility Blend (strictly Valuation -> Valuation)
    if op == "std.combine.utility_blend@1":
        norm_mode = str(spec.get("normalization", "none"))
        blended: dict[str, float] = {aid: 0.0 for aid in all_ids}
        considered_inter = all_id_set
        contribs_ub: dict[str, dict[str, float]] = {}
        deltas_ub: list[BehaviorStateDelta] = []
        comp_diags: dict[str, Any] = {}

        for idx, comp in enumerate(spec["components"]):
            w = ensure_finite_float(comp.get("weight", 1.0), f"utility_blend.components[{idx}].weight")
            c_name = str(comp.get("name", f"comp_{idx}"))
            strat = comp["strategy"]
            sub_id = str(strat.get("node_id", f"{node_id}.comp_{idx}"))
            sub_res = evaluate_valuation(strat, candidates, ctx, sub_id)
            considered_inter = considered_inter & sub_res.considered_ids
            deltas_ub.extend(sub_res.proposed_deltas)
            comp_diags[c_name] = sub_res.diagnostics

            raw_vals = sub_res.utilities
            norm_vals = _normalize_utilities(raw_vals, all_ids, norm_mode)
            weighted_map: dict[str, float] = {}
            for aid in all_ids:
                term = w * norm_vals[aid]
                blended[aid] += term
                weighted_map[aid] = term
            contribs_ub[c_name] = weighted_map

        return ValuationResult(
            utilities=blended,
            considered_ids=considered_inter,
            contributions=contribs_ub,
            proposed_deltas=tuple(deltas_ub),
            diagnostics={"normalization": norm_mode, "components": comp_diags},
        )

    # Polymorphic combinators evaluated in Valuation position
    if op == "std.combine.dual_system_switch@1":
        triggered = bool(_eval_expr(ctx, str(spec["trigger_expr"]), node_id=node_id, label="dual_system.trigger_expr"))
        branch_key = "system_2" if triggered else "system_1"
        child = spec[branch_key]
        sub_id = str(child.get("node_id", f"{node_id}.{branch_key}"))
        res = evaluate_valuation(child, candidates, ctx, sub_id)
        return ValuationResult(
            utilities=res.utilities,
            considered_ids=res.considered_ids,
            contributions=res.contributions,
            proposed_deltas=res.proposed_deltas,
            cognitive_mode=branch_key,
            active_regime=res.active_regime,
            diagnostics={**res.diagnostics, "dual_system_triggered": triggered},
        )

    if op == "std.combine.regime_switch@1":
        regime_name, chosen_strat, regime_deltas, regime_diag = _select_regime_branch(spec, ctx, node_id)
        sub_id = str(chosen_strat.get("node_id", f"{node_id}.regime.{regime_name}"))
        res = evaluate_valuation(chosen_strat, candidates, ctx, sub_id)
        return ValuationResult(
            utilities=res.utilities,
            considered_ids=res.considered_ids,
            contributions=res.contributions,
            proposed_deltas=regime_deltas + res.proposed_deltas,
            cognitive_mode=res.cognitive_mode,
            active_regime=regime_name,
            diagnostics={**res.diagnostics, "regime_switch": regime_diag},
        )

    raise BehaviorConfigError(f"Operator '{op}' cannot be evaluated as a Valuation operator")


def _normalize_utilities(
    utilities: Mapping[str, float],
    ids: Sequence[str],
    mode: str,
) -> dict[str, float]:
    if mode == "none":
        return {aid: utilities[aid] for aid in ids}
    vals = [utilities[aid] for aid in ids]
    if not vals:
        return {}
    if mode == "zscore":
        mean = math.fsum(vals) / len(vals)
        var = math.fsum((v - mean) ** 2 for v in vals) / len(vals)
        std = math.sqrt(var)
        if std <= 1e-12:
            return {aid: 0.0 for aid in ids}
        return {aid: (utilities[aid] - mean) / std for aid in ids}
    if mode == "minmax":
        lo = min(vals)
        hi = max(vals)
        span = hi - lo
        if span <= 1e-12:
            return {aid: 0.0 for aid in ids}
        return {aid: (utilities[aid] - lo) / span for aid in ids}
    raise BehaviorConfigError(f"Unknown utility normalization mode: {mode!r}")


def _select_regime_branch(
    spec: Mapping[str, Any],
    ctx: EvalContext,
    node_id: str,
) -> tuple[str, Mapping[str, Any], tuple[BehaviorStateDelta, ...], dict[str, Any]]:
    """Evaluate priority-ordered regime guards with optional hysteresis_ticks."""
    branches = spec.get("branches", [])
    default_branch = spec["default"]
    default_name = str(default_branch.get("name", "default"))
    default_strat = default_branch.get("strategy", default_branch)

    branch_map: dict[str, Mapping[str, Any]] = {default_name: default_strat}
    for idx, br in enumerate(branches):
        bname = str(br.get("name", f"regime_{idx}"))
        branch_map[bname] = br["strategy"]

    # Determine candidate regime from priority-ordered guards
    matched_name = default_name
    for idx, br in enumerate(branches):
        bname = str(br.get("name", f"regime_{idx}"))
        if bool(_eval_expr(ctx, str(br["guard"]), node_id=node_id, label=f"regime_switch.{bname}.guard")):
            matched_name = bname
            break

    hysteresis_ticks = int(spec.get("hysteresis_ticks", 0))
    mem_st = ctx.memory.get(ctx.agent_id, ctx.decision_id, node_id) if ctx.memory is not None else None
    prev_regime = str(mem_st.slots["active_regime"]) if (mem_st is not None and "active_regime" in mem_st.slots) else None
    entered_tick = int(mem_st.slots["regime_entered_tick"]) if (mem_st is not None and "regime_entered_tick" in mem_st.slots) else None

    held_by_hysteresis = False
    chosen_name = matched_name
    if (
        hysteresis_ticks > 0
        and prev_regime is not None
        and entered_tick is not None
        and prev_regime in branch_map
        and matched_name != prev_regime
        and (ctx.tick - entered_tick) < hysteresis_ticks
    ):
        chosen_name = prev_regime
        held_by_hysteresis = True

    deltas: list[BehaviorStateDelta] = []
    if prev_regime != chosen_name:
        expected_v = mem_st.state_version if mem_st is not None else 0
        deltas.append(
            BehaviorStateDelta(
                agent_id=ctx.agent_id,
                decision_id=ctx.decision_id,
                node_id=node_id,
                slot_updates={
                    "active_regime": chosen_name,
                    "regime_entered_tick": ctx.tick,
                },
                expected_version=expected_v,
                updated_tick=ctx.tick,
            )
        )

    diag = {
        "matched_regime": matched_name,
        "active_regime": chosen_name,
        "prev_regime": prev_regime,
        "held_by_hysteresis": held_by_hysteresis,
        "hysteresis_ticks": hysteresis_ticks,
    }
    return chosen_name, branch_map[chosen_name], tuple(deltas), diag


# ---------------------------------------------------------------------------
# Choice Operator Evaluators
# ---------------------------------------------------------------------------


def evaluate_choice(
    spec: Mapping[str, Any],
    candidates: Sequence[CandidateAction],
    ctx: EvalContext,
    node_id: str,
) -> ChoiceResult:
    """Evaluate a typed Choice / Equilibrium / Combinator operator node over `candidates`."""
    op = str(spec["op"])
    all_ids = [c.action_id for c in candidates]
    if not all_ids:
        raise BehaviorEvaluationError("Choice operator received 0 candidates")

    # Belief wrapper feeding a choice downstream
    if op in BELIEF_OPS:
        b_res = evaluate_belief(spec, candidates, ctx, node_id)
        next_ctx = ctx.with_belief_overrides(b_res.belief_updates)
        next_cands = tuple(candidates)
        if "payoff_by_state_feature" in spec and "belief_dist" in b_res.belief_updates:
            next_cands = _bind_belief_outcomes(
                next_cands, b_res.belief_updates["belief_dist"], str(spec["payoff_by_state_feature"])
            )
        downstream = spec.get("downstream", spec.get("input"))
        if downstream is None:
            raise BehaviorConfigError(f"Belief op '{op}' used in choice position requires 'downstream' or 'input'")
        sub_id = str(downstream.get("node_id", f"{node_id}.downstream"))
        ch_res = evaluate_choice(downstream, next_cands, next_ctx, sub_id)
        return ChoiceResult(
            selected_action_id=ch_res.selected_action_id,
            probabilities=ch_res.probabilities,
            utilities=ch_res.utilities,
            contributions=ch_res.contributions,
            proposed_deltas=b_res.proposed_deltas + ch_res.proposed_deltas,
            cognitive_mode=ch_res.cognitive_mode,
            active_regime=ch_res.active_regime,
            reason=ch_res.reason,
            diagnostics={**ch_res.diagnostics, "belief": b_res.diagnostics},
        )

    # Multinomial Logit / Quantal Response with per-candidate CRN-stable Gumbel-max
    if op in ("std.choice.logit@1", "std.choice.quantal_response@1"):
        if "lambda" in spec and spec["lambda"] is not None:
            lam = ensure_finite_float(spec["lambda"], "lambda")
            if lam <= 0.0:
                raise BehaviorConfigError("Logit precision lambda must be > 0")
            temp = 1.0 / lam
        else:
            temp = ensure_finite_float(spec.get("temperature", 1.0), "temperature")
            if temp <= 0.0:
                raise BehaviorConfigError("Logit temperature must be > 0")

        val_spec = spec["input"]
        sub_id = str(val_spec.get("node_id", f"{node_id}.input"))
        val_res = evaluate_valuation(val_spec, candidates, ctx, sub_id)
        probs = _softmax_over_considered(val_res.utilities, all_ids, val_res.considered_ids, temp)
        scaled_scores = {aid: val_res.utilities[aid] / temp for aid in val_res.considered_ids}
        selected = _sample_gumbel_from_scores(ctx, node_id, scaled_scores, val_res.considered_ids, draw_purpose="gumbel")

        return ChoiceResult(
            selected_action_id=selected,
            probabilities=probs,
            utilities=val_res.utilities,
            contributions=val_res.contributions,
            proposed_deltas=val_res.proposed_deltas,
            cognitive_mode=val_res.cognitive_mode or "system_1",
            active_regime=val_res.active_regime,
            reason=f"{op}(temperature={temp:g})",
            diagnostics={**val_res.diagnostics, "temperature": temp},
        )

    # Deterministic Argmax with canonical tie-break
    if op == "std.choice.argmax@1":
        val_spec = spec["input"]
        sub_id = str(val_spec.get("node_id", f"{node_id}.input"))
        val_res = evaluate_valuation(val_spec, candidates, ctx, sub_id)
        active = sorted(val_res.considered_ids)
        if not active:
            raise BehaviorEvaluationError("argmax has no considered candidates")
        tie_break = str(spec.get("tie_break", "action_id"))
        max_u = max(val_res.utilities[aid] for aid in active)
        tied = [aid for aid in active if val_res.utilities[aid] == max_u]
        if len(tied) == 1 or tie_break == "action_id":
            selected = min(tied)
        elif tie_break == "addressed_random":
            selected = min(tied, key=lambda aid: (ctx.rng_u64(node_id, "argmax_tie", aid, 0), aid))
        else:
            raise BehaviorConfigError(f"Unsupported argmax tie_break: {tie_break!r}")
        probs = {aid: (1.0 if aid == selected else 0.0) for aid in all_ids}
        return ChoiceResult(
            selected_action_id=selected,
            probabilities=probs,
            utilities=val_res.utilities,
            contributions=val_res.contributions,
            proposed_deltas=val_res.proposed_deltas,
            cognitive_mode=val_res.cognitive_mode or "system_1",
            active_regime=val_res.active_regime,
            reason=f"std.choice.argmax@1(tie_break={tie_break})",
            diagnostics=val_res.diagnostics,
        )

    # B3: Simon (1955) Bounded-Rationality Satisficing Search
    if op == "std.choice.satisficing@1":
        val_spec = spec["input"]
        sub_id = str(val_spec.get("node_id", f"{node_id}.input"))
        val_res = evaluate_valuation(val_spec, candidates, ctx, sub_id)

        search_order = str(spec.get("search_order", "addressed_random"))
        max_search = int(spec.get("max_search", 12))
        asp_slot = str(spec.get("aspiration_state", "aspiration"))
        on_exhaustion = str(spec.get("on_exhaustion", "best_seen"))
        include_outside = bool(spec.get("include_outside_in_search", False))

        # Read aspiration level from BehaviorState -> expr -> initial_aspiration
        mem_asp = None
        if ctx.memory is not None:
            st_self = ctx.memory.get(ctx.agent_id, ctx.decision_id, node_id)
            if st_self is not None and asp_slot in st_self.slots:
                mem_asp = st_self.slots[asp_slot]
            else:
                for st_any in ctx.memory.states_for(ctx.agent_id, ctx.decision_id):
                    if asp_slot in st_any.slots:
                        mem_asp = st_any.slots[asp_slot]
                        break
        if mem_asp is not None:
            aspiration = ensure_finite_float(mem_asp, asp_slot)
        else:
            aspiration = _resolve_numeric_param(
                spec, "initial_aspiration", "aspiration_expr", ctx, default=0.0, node_id=node_id
            )

        considered_cands = [c for c in candidates if c.action_id in val_res.considered_ids]
        outside_cands = [c for c in considered_cands if c.is_outside_option]
        search_pool = (
            list(considered_cands)
            if include_outside
            else [c for c in considered_cands if not c.is_outside_option]
        )
        if not search_pool:
            search_pool = list(considered_cands)

        if search_order == "addressed_random":
            ordered_pool = sorted(
                search_pool,
                key=lambda c: (ctx.rng_u64(node_id, "satisficing_order", c.action_id, 0), c.action_id),
            )
        elif search_order == "declared":
            ordered_pool = list(search_pool)
        else:
            raise BehaviorConfigError(f"Invalid satisficing search_order: {search_order!r}")

        inspected: list[str] = []
        selected_sat: str | None = None
        satisfied = False
        best_seen_id: str | None = None
        best_seen_u = -math.inf

        for cand in ordered_pool[:max_search]:
            aid = cand.action_id
            u_val = val_res.utilities[aid]
            inspected.append(aid)
            if best_seen_id is None or u_val > best_seen_u or (u_val == best_seen_u and aid < best_seen_id):
                best_seen_id = aid
                best_seen_u = u_val
            if u_val >= aspiration:
                selected_sat = aid
                satisfied = True
                break

        if selected_sat is None:
            if on_exhaustion == "outside_option" and outside_cands:
                selected_sat = outside_cands[0].action_id
            else:
                assert best_seen_id is not None
                selected_sat = best_seen_id

        probs = {aid: (1.0 if aid == selected_sat else 0.0) for aid in all_ids}
        return ChoiceResult(
            selected_action_id=selected_sat,
            probabilities=probs,
            utilities=val_res.utilities,
            contributions=val_res.contributions,
            proposed_deltas=val_res.proposed_deltas,
            cognitive_mode=val_res.cognitive_mode or "system_1",
            active_regime=val_res.active_regime,
            reason=(
                f"satisficing_met(h={aspiration:g},inspected={len(inspected)})"
                if satisfied
                else f"satisficing_exhausted({on_exhaustion},h={aspiration:g},inspected={len(inspected)})"
            ),
            diagnostics={
                **val_res.diagnostics,
                "aspiration": aspiration,
                "satisfied": satisfied,
                "inspected_count": len(inspected),
                "inspected_ids": inspected,
                "search_order": search_order,
                "on_exhaustion": on_exhaustion,
            },
        )

    # Habit Inertia choice kernel: pi'(a) = (1 - h) * pi(a) + h * 1(a == a_{t-1})
    if op == "std.choice.habit_inertia@1":
        h = ensure_finite_float(spec.get("inertia", 0.25), "inertia")
        mode = str(spec.get("memory_mode", "last_selected"))
        mem_node = str(spec.get("memory_node_id", node_id))

        base_spec = spec["input"]
        sub_id = str(base_spec.get("node_id", f"{node_id}.input"))
        base_res = evaluate_choice(base_spec, candidates, ctx, sub_id)

        prev_action: str | None = None
        if ctx.memory is not None:
            st = ctx.memory.get(ctx.agent_id, ctx.decision_id, mem_node)
            if st is not None and mode in st.slots and st.slots[mode] is not None:
                prev_action = str(st.slots[mode])
            else:
                for st_any in ctx.memory.states_for(ctx.agent_id, ctx.decision_id):
                    if mode in st_any.slots and st_any.slots[mode] is not None:
                        prev_action = str(st_any.slots[mode])
                        break

        feasible_ids = set(all_ids)
        applied = prev_action is not None and prev_action in feasible_ids
        if applied:
            mixed_probs = {
                aid: (1.0 - h) * base_res.probabilities.get(aid, 0.0) + (h if aid == prev_action else 0.0)
                for aid in all_ids
            }
            selected_h = _sample_gumbel_from_probs(ctx, node_id, mixed_probs, draw_purpose="habit_gumbel")
        else:
            mixed_probs = dict(base_res.probabilities)
            selected_h = base_res.selected_action_id

        return ChoiceResult(
            selected_action_id=selected_h,
            probabilities=mixed_probs,
            utilities=base_res.utilities,
            contributions=base_res.contributions,
            proposed_deltas=base_res.proposed_deltas,
            cognitive_mode=base_res.cognitive_mode,
            active_regime=base_res.active_regime,
            reason=f"habit_inertia(h={h:g},mode={mode},applied={applied})",
            diagnostics={
                **base_res.diagnostics,
                "habit_applied": applied,
                "habit_action": prev_action,
                "habit_memory_mode": mode,
                "inertia": h,
            },
        )

    # B10a: Level-k Reasoning in direct Choice output mode
    if op == "std.reasoning.level_k@1":
        u_lk, pi_lk, diag_lk = _eval_level_k(spec, candidates, ctx, node_id)
        selected_lk = _sample_gumbel_from_probs(ctx, node_id, pi_lk, draw_purpose="level_k_gumbel")
        return ChoiceResult(
            selected_action_id=selected_lk,
            probabilities=pi_lk,
            utilities=u_lk,
            contributions={"level_k": dict(u_lk)},
            reason=f"level_k(level={diag_lk['level']})",
            diagnostics=diag_lk,
        )

    # B10b: Explicit Quantal Response Equilibrium (McKelvey-Palfrey 1995)
    if op == "std.equilibrium.qre@1":
        lam = ensure_finite_float(spec.get("lambda", spec.get("lambda_", 1.0)), "lambda")
        tol = ensure_finite_float(spec.get("tolerance", 1e-8), "tolerance")
        max_iter = int(spec.get("max_iterations", 500))
        damping = ensure_finite_float(spec.get("damping", 0.5), "damping")
        on_nc = str(spec.get("on_non_convergence", "error"))

        pi_eq, eu_eq, diag_eq = solve_qre(
            all_ids,
            payoff_matrix=spec.get("payoff_matrix"),
            row_payoffs=spec.get("row_payoffs"),
            col_payoffs=spec.get("col_payoffs"),
            player_role=str(spec.get("player_role", "row")),
            lambda_=lam,
            tolerance=tol,
            max_iterations=max_iter,
            damping=damping,
            on_non_convergence=on_nc,
        )
        selected_qre = _sample_gumbel_from_probs(ctx, node_id, pi_eq, draw_purpose="qre_gumbel")
        return ChoiceResult(
            selected_action_id=selected_qre,
            probabilities=pi_eq,
            utilities=eu_eq,
            contributions={"qre_expected_utility": dict(eu_eq)},
            cognitive_mode="system_2",
            reason=f"qre(lambda={lam:g},converged={diag_eq['converged']},iters={diag_eq['iterations']})",
            diagnostics=diag_eq,
        )

    # Combinator: Policy Mixture (strictly Choice -> Choice: pi(a) = sum w_k pi_k(a))
    if op == "std.combine.policy_mixture@1":
        mixed_p: dict[str, float] = {aid: 0.0 for aid in all_ids}
        blended_u: dict[str, float] = {aid: 0.0 for aid in all_ids}
        contribs_pm: dict[str, dict[str, float]] = {}
        deltas_pm: list[BehaviorStateDelta] = []
        comp_diags_pm: dict[str, Any] = {}

        weights_check: list[float] = []
        for idx, comp in enumerate(spec["components"]):
            w = ensure_finite_float(comp.get("weight", 0.0), f"policy_mixture[{idx}].weight")
            if w < 0.0:
                raise BehaviorConfigError(f"policy_mixture weight must be >= 0, got {w}")
            weights_check.append(w)
            c_name = str(comp.get("name", f"policy_{idx}"))
            strat = comp["strategy"]
            sub_id = str(strat.get("node_id", f"{node_id}.policy_{idx}"))
            sub_res = evaluate_choice(strat, candidates, ctx, sub_id)
            deltas_pm.extend(sub_res.proposed_deltas)
            comp_diags_pm[c_name] = {
                "weight": w,
                "probabilities": sub_res.probabilities,
                "reason": sub_res.reason,
            }
            contribs_pm[c_name] = {aid: w * sub_res.probabilities.get(aid, 0.0) for aid in all_ids}
            for aid in all_ids:
                mixed_p[aid] += w * sub_res.probabilities.get(aid, 0.0)
                blended_u[aid] += w * sub_res.utilities.get(aid, 0.0)

        w_sum = math.fsum(weights_check)
        if abs(w_sum - 1.0) > 1e-6:
            raise BehaviorConfigError(f"policy_mixture weights must sum to 1.0, got {w_sum}")

        # Normalize strictly for floating rounding
        p_sum = math.fsum(mixed_p.values())
        if p_sum > 0.0:
            mixed_p = {aid: mixed_p[aid] / p_sum for aid in all_ids}

        selected_pm = _sample_gumbel_from_probs(ctx, node_id, mixed_p, draw_purpose="policy_mixture_gumbel")
        return ChoiceResult(
            selected_action_id=selected_pm,
            probabilities=mixed_p,
            utilities=blended_u,
            contributions=contribs_pm,
            proposed_deltas=tuple(deltas_pm),
            reason="std.combine.policy_mixture@1",
            diagnostics={"components": comp_diags_pm},
        )

    # Combinator: Dual-System Switch (Kahneman S1 vs S2, decoupled from execution backend)
    if op == "std.combine.dual_system_switch@1":
        triggered = bool(_eval_expr(ctx, str(spec["trigger_expr"]), node_id=node_id, label="dual_system.trigger_expr"))
        mode_key = "system_2" if triggered else "system_1"
        child = spec[mode_key]
        sub_id = str(child.get("node_id", f"{node_id}.{mode_key}"))
        ch_res = evaluate_choice(child, candidates, ctx, sub_id)
        return ChoiceResult(
            selected_action_id=ch_res.selected_action_id,
            probabilities=ch_res.probabilities,
            utilities=ch_res.utilities,
            contributions=ch_res.contributions,
            proposed_deltas=ch_res.proposed_deltas,
            cognitive_mode=mode_key,
            active_regime=ch_res.active_regime,
            reason=f"dual_system_switch({mode_key}) -> {ch_res.reason}",
            diagnostics={**ch_res.diagnostics, "dual_system_triggered": triggered, "cognitive_mode": mode_key},
        )

    # Combinator: Regime Switch with priority-ordered guards + default + optional hysteresis
    if op == "std.combine.regime_switch@1":
        regime_name, chosen_strat, regime_deltas, regime_diag = _select_regime_branch(spec, ctx, node_id)
        sub_id = str(chosen_strat.get("node_id", f"{node_id}.regime.{regime_name}"))
        ch_res = evaluate_choice(chosen_strat, candidates, ctx, sub_id)
        return ChoiceResult(
            selected_action_id=ch_res.selected_action_id,
            probabilities=ch_res.probabilities,
            utilities=ch_res.utilities,
            contributions=ch_res.contributions,
            proposed_deltas=regime_deltas + ch_res.proposed_deltas,
            cognitive_mode=ch_res.cognitive_mode,
            active_regime=regime_name,
            reason=f"regime_switch({regime_name}) -> {ch_res.reason}",
            diagnostics={**ch_res.diagnostics, "regime_switch": regime_diag},
        )

    raise BehaviorConfigError(f"Operator '{op}' cannot be evaluated as a Choice operator")


__all__ = [
    "ALL_EVAL_OPS",
    "BELIEF_OPS",
    "CHOICE_OPS",
    "CPT_MIN_GAMMA",
    "POLYMORPHIC_COMBINATORS",
    "REASONING_OPS",
    "VALUATION_OPS",
    "BeliefResult",
    "ChoiceResult",
    "ValuationResult",
    "compute_bayesian_posterior",
    "compute_bounded_confidence_update",
    "compute_cpt_value",
    "evaluate_belief",
    "evaluate_choice",
    "evaluate_valuation",
    "infer_operator_kind",
    "solve_qre",
    "tk_probability_weight",
    "validate_operator_tree",
]
