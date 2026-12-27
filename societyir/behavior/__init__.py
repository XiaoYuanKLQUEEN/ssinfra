"""SocietyIR v1.1 Behavioral Strategy Algebra (`societyir.behavior`).

Provides a strictly domain-agnostic, pure-functional, zero-eval, 6-stage typed
behavioral algebra and 13 out-of-the-box behavioral/psychology theory presets (B1-B13):
- Action Space Generation (`static_list`, `enumerate`, `discrete_grid`, `bounded_product`,
  `filter`, `rank`, `top_k`, `sample_without_replacement`, `outside_option`)
- Belief Operators (`std.belief.bayesian@1`, `std.belief.bounded_confidence@1`)
- Valuation Operators (`expected_utility`, exact TK92 `cpt`, `additive`, `social_conformity`,
  `inequity_aversion`, `reciprocity`, `cognitive_dissonance`, `hyperbolic_discount`,
  `social_identity`, `ewa_attraction`, `consideration_filter`)
- Reasoning & Equilibrium (`std.reasoning.level_k@1`, `std.equilibrium.qre@1`)
- Choice Operators (`logit`, `quantal_response`, `argmax`, `satisficing`, `habit_inertia`)
- Combinators (`utility_blend`, `policy_mixture`, `dual_system_switch`, `regime_switch`)
- Phase-5 Learning Transitions (`ewa`, `aspiration`, `bayesian_update`, `belief_update`, `habit_update`)
- Engine-Owned COW Immutable Memory (`BehaviorState`, `BehaviorStateDelta`, `BehaviorMemoryStore`)
"""

from societyir.behavior.action_space import (
    ActionSpaceGenerator,
    MAX_CANDIDATES_HARD_CAP,
    generate_candidates,
    validate_action_space_spec,
)
from societyir.behavior.learning import (
    ALLOWED_COUNTERFACTUAL_SOURCES,
    DEFAULT_EWA_N_MAX,
    LEARNING_OPS,
    apply_learning_operator,
    validate_learning_spec,
)
from societyir.behavior.memory import BehaviorMemoryStore
from societyir.behavior.operators import (
    ALL_EVAL_OPS,
    BELIEF_OPS,
    CHOICE_OPS,
    CPT_MIN_GAMMA,
    POLYMORPHIC_COMBINATORS,
    REASONING_OPS,
    VALUATION_OPS,
    BeliefResult,
    ChoiceResult,
    ValuationResult,
    compute_bayesian_posterior,
    compute_bounded_confidence_update,
    compute_cpt_value,
    evaluate_belief,
    evaluate_choice,
    evaluate_valuation,
    infer_operator_kind,
    solve_qre,
    tk_probability_weight,
    validate_operator_tree,
)
from societyir.behavior.presets import (
    PRESET_EXPANDERS,
    PRESET_IDS,
    expand_presets,
)
from societyir.behavior.protocol import (
    BehaviorConfigError,
    BehaviorError,
    BehaviorEvaluationError,
    BehaviorState,
    BehaviorStateDelta,
    CandidateAction,
    DecisionAttribution,
    DecisionProposal,
    EvalContext,
    FeedbackBundle,
    OperatorKind,
    OutcomeBranch,
    canonical_digest,
    canonical_json_bytes,
    canonical_json_str,
    ensure_finite_float,
    freeze_value,
    gumbel_noise_from_u64,
    open_unit_uniform_from_u64,
    unfreeze_value,
)
from societyir.behavior.runtime import (
    CompiledDecision,
    DeclarativeBehaviorPolicy,
    compile_decision_spec,
)

__all__ = [
    "ALL_EVAL_OPS",
    "ALLOWED_COUNTERFACTUAL_SOURCES",
    "ActionSpaceGenerator",
    "BELIEF_OPS",
    "BehaviorConfigError",
    "BehaviorError",
    "BehaviorEvaluationError",
    "BehaviorMemoryStore",
    "BehaviorState",
    "BehaviorStateDelta",
    "BeliefResult",
    "CHOICE_OPS",
    "CPT_MIN_GAMMA",
    "CandidateAction",
    "ChoiceResult",
    "CompiledDecision",
    "DEFAULT_EWA_N_MAX",
    "DecisionAttribution",
    "DecisionProposal",
    "DeclarativeBehaviorPolicy",
    "EvalContext",
    "FeedbackBundle",
    "LEARNING_OPS",
    "MAX_CANDIDATES_HARD_CAP",
    "OperatorKind",
    "OutcomeBranch",
    "POLYMORPHIC_COMBINATORS",
    "PRESET_EXPANDERS",
    "PRESET_IDS",
    "REASONING_OPS",
    "VALUATION_OPS",
    "ValuationResult",
    "apply_learning_operator",
    "canonical_digest",
    "canonical_json_bytes",
    "canonical_json_str",
    "compile_decision_spec",
    "compute_bayesian_posterior",
    "compute_bounded_confidence_update",
    "compute_cpt_value",
    "ensure_finite_float",
    "evaluate_belief",
    "evaluate_choice",
    "evaluate_valuation",
    "expand_presets",
    "freeze_value",
    "generate_candidates",
    "gumbel_noise_from_u64",
    "infer_operator_kind",
    "open_unit_uniform_from_u64",
    "solve_qre",
    "tk_probability_weight",
    "unfreeze_value",
    "validate_action_space_spec",
    "validate_learning_spec",
    "validate_operator_tree",
]
