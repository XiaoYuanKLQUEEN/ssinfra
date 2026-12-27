"""Runtime Compiler & Pure Functional DeclarativeBehaviorPolicy for SocietyIR v1.1.

Compiles pure JSON `decision_spec` objects into validated, preset-expanded,
stably node-addressed `CompiledDecision` artifacts and evaluates them cleanly via:
- `evaluate(agent_id, observation, memory, rng, logical_time) -> DecisionProposal`
- `transition(agent_id, pre_memory, proposal, feedback) -> list[BehaviorStateDelta]`
- `decide(...) -> (intent_type, payload, action_distribution)` (`PolicyProtocol` adapter)

Strictly pure functional: `DeclarativeBehaviorPolicy` holds ZERO mutable per-agent
state and ZERO domain/intent/role/world hardcoding.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from societyir.behavior.action_space import ActionSpaceGenerator
from societyir.behavior.learning import apply_learning_operator, validate_learning_spec
from societyir.behavior.memory import BehaviorMemoryStore
from societyir.behavior.operators import (
    evaluate_choice,
    validate_operator_tree,
)
from societyir.behavior.presets import expand_presets
from societyir.behavior.protocol import (
    BehaviorConfigError,
    BehaviorEvaluationError,
    BehaviorStateDelta,
    CandidateAction,
    DecisionAttribution,
    DecisionProposal,
    EvalContext,
    FeedbackBundle,
    OperatorKind,
    canonical_digest,
    unfreeze_value,
)
from societyir.experiment.random_streams import AddressedRNG
from societyir.schema.expr_dsl import SafeExprEvaluator


def _assign_stable_node_ids(node: dict[str, Any], path: str = "root") -> dict[str, Any]:
    """Deterministically assign path-based `node_id` to every node lacking an explicit one."""
    out = dict(node)
    if not out.get("node_id"):
        out["node_id"] = path

    for child_key in ("input", "downstream", "base", "system_1", "system_2"):
        if child_key in out and isinstance(out[child_key], Mapping):
            out[child_key] = _assign_stable_node_ids(dict(out[child_key]), f"{path}.{child_key}")

    if "components" in out and isinstance(out["components"], list):
        new_comps = []
        for idx, comp in enumerate(out["components"]):
            if isinstance(comp, Mapping) and isinstance(comp.get("strategy"), Mapping):
                c_copy = dict(comp)
                c_copy["strategy"] = _assign_stable_node_ids(
                    dict(comp["strategy"]), f"{path}.components[{idx}]"
                )
                new_comps.append(c_copy)
            else:
                new_comps.append(comp)
        out["components"] = new_comps

    if "branches" in out and isinstance(out["branches"], list):
        new_brs = []
        for idx, br in enumerate(out["branches"]):
            if isinstance(br, Mapping) and isinstance(br.get("strategy"), Mapping):
                b_copy = dict(br)
                b_copy["strategy"] = _assign_stable_node_ids(
                    dict(br["strategy"]), f"{path}.branches[{idx}]"
                )
                new_brs.append(b_copy)
            else:
                new_brs.append(br)
        out["branches"] = new_brs

    if "default" in out and isinstance(out["default"], Mapping):
        d_copy = dict(out["default"])
        if isinstance(d_copy.get("strategy"), Mapping):
            d_copy["strategy"] = _assign_stable_node_ids(dict(d_copy["strategy"]), f"{path}.default")
        out["default"] = d_copy

    return out


def _extract_graph_skeleton(node: Mapping[str, Any]) -> dict[str, Any]:
    """Extract structural operator topology (ops + node_ids + child edges) without leaf parameter values."""
    skel: dict[str, Any] = {
        "op": node.get("op"),
        "node_id": node.get("node_id"),
    }
    for k in ("input", "downstream", "base", "system_1", "system_2"):
        if k in node and isinstance(node[k], Mapping):
            skel[k] = _extract_graph_skeleton(node[k])
    if "components" in node and isinstance(node["components"], list):
        skel["components"] = [
            _extract_graph_skeleton(c["strategy"])
            for c in node["components"]
            if isinstance(c, Mapping) and isinstance(c.get("strategy"), Mapping)
        ]
    if "branches" in node and isinstance(node["branches"], list):
        skel["branches"] = [
            {"name": b.get("name"), "strategy": _extract_graph_skeleton(b["strategy"])}
            for b in node["branches"]
            if isinstance(b, Mapping) and isinstance(b.get("strategy"), Mapping)
        ]
    if "default" in node and isinstance(node["default"], Mapping) and isinstance(node["default"].get("strategy"), Mapping):
        skel["default"] = _extract_graph_skeleton(node["default"]["strategy"])
    return skel


@dataclass(frozen=True)
class CompiledDecision:
    """Validated, preset-expanded, immutable decision specification ready for pure evaluation."""

    decision_id: str
    action_space_generator: ActionSpaceGenerator
    strategy_tree: Mapping[str, Any]
    learning_specs: tuple[Mapping[str, Any], ...]
    strategy_graph_digest: str
    parameter_digest: str
    root_kind: OperatorKind
    feedback_config: Mapping[str, Any] = field(default_factory=dict)


def compile_decision_spec(
    decision_spec: Mapping[str, Any],
    *,
    evaluator: SafeExprEvaluator | None = None,
) -> CompiledDecision:
    """Compile and statically validate a declarative JSON `decision_spec`.

    Performs:
    1. Action space + feature + outcome + outcome_stream SafeExpr validation.
    2. Recursive expansion of all `preset.*@1` theory presets into canonical `std.*` trees.
    3. Deterministic path-based `node_id` assignment.
    4. Strict static type-checking & parameter validation across the full operator tree.
    5. Validation of all Phase-5 learning transition specs.
    """
    if not isinstance(decision_spec, Mapping):
        raise BehaviorConfigError("decision_spec must be a mapping")

    ev = evaluator or SafeExprEvaluator()
    decision_id = str(decision_spec.get("decision_id", "default_decision"))
    if not decision_id:
        raise BehaviorConfigError("decision_spec.decision_id must be a non-empty string")

    action_space_spec = decision_spec.get("action_space")
    if not isinstance(action_space_spec, Mapping):
        raise BehaviorConfigError("decision_spec requires an 'action_space' mapping")

    as_gen = ActionSpaceGenerator(
        action_space_spec,
        features_spec=decision_spec.get("features"),
        outcomes_spec=decision_spec.get("outcomes"),
        outcome_stream_spec=decision_spec.get("outcome_stream"),
        node_id=f"{decision_id}.action_space",
        evaluator=ev,
    )

    raw_strategy = decision_spec.get("strategy")
    if not isinstance(raw_strategy, Mapping):
        raise BehaviorConfigError("decision_spec requires a 'strategy' mapping")

    expanded_tree, preset_learning = expand_presets(raw_strategy, path="root")
    numbered_tree = _assign_stable_node_ids(expanded_tree, path="root")
    root_kind = validate_operator_tree(numbered_tree, expected_kind=OperatorKind.CHOICE, evaluator=ev)

    # Merge preset-generated learning specs with explicit `learning` specs
    raw_learning = list(preset_learning)
    explicit_learning = decision_spec.get("learning", [])
    if isinstance(explicit_learning, Mapping):
        raw_learning.append(copy.deepcopy(dict(explicit_learning)))
    elif isinstance(explicit_learning, Sequence) and not isinstance(explicit_learning, (str, bytes)):
        for item in explicit_learning:
            raw_learning.append(copy.deepcopy(dict(item)))
    elif explicit_learning:
        raise BehaviorConfigError("decision_spec.learning must be a mapping or sequence of mappings")

    # Apply top-level feedback.reward_expr / feedback.reward_asset if learning op doesn't specify one
    top_fb = decision_spec.get("feedback")
    feedback_cfg: dict[str, Any] = copy.deepcopy(dict(top_fb)) if isinstance(top_fb, Mapping) else {}
    top_reward_expr = feedback_cfg.get("reward_expr")
    top_reward_asset = feedback_cfg.get("reward_asset")
    top_missing = feedback_cfg.get("missing")
    if top_reward_expr is not None:
        ev.validate(str(top_reward_expr))

    validated_learning: list[dict[str, Any]] = []
    for idx, lspec in enumerate(raw_learning):
        entry = dict(lspec)
        if top_reward_expr is not None and "reward_expr" not in entry:
            entry["reward_expr"] = top_reward_expr
        if top_reward_asset is not None and "reward_asset" not in entry and "reward_expr" not in entry:
            entry["reward_asset"] = top_reward_asset
        if top_missing is not None and "missing_feedback" not in entry:
            entry["missing_feedback"] = top_missing
        if not entry.get("target_node_id") and not entry.get("node_id"):
            entry["target_node_id"] = f"learn_{idx}"
        validate_learning_spec(entry, evaluator=ev)
        validated_learning.append(entry)

    graph_digest = canonical_digest(
        {
            "strategy": _extract_graph_skeleton(numbered_tree),
            "learning_ops": [ls.get("op") for ls in validated_learning],
        }
    )
    param_digest = canonical_digest(
        {
            "decision_id": decision_id,
            "action_space": dict(action_space_spec),
            "features": dict(decision_spec.get("features") or {}),
            "outcomes": decision_spec.get("outcomes"),
            "outcome_stream": decision_spec.get("outcome_stream"),
            "feedback": feedback_cfg if feedback_cfg else None,
            "strategy": numbered_tree,
            "learning": validated_learning,
        }
    )

    return CompiledDecision(
        decision_id=decision_id,
        action_space_generator=as_gen,
        strategy_tree=numbered_tree,
        learning_specs=tuple(validated_learning),
        strategy_graph_digest=graph_digest,
        parameter_digest=param_digest,
        root_kind=root_kind,
        feedback_config=feedback_cfg,
    )


class DeclarativeBehaviorPolicy:
    """Pure functional SocietyIR v1.1 declarative behavioral policy.

    Exposes:
    - `evaluate(...) -> DecisionProposal` (Phase 2 Decide, strictly pure)
    - `transition(...) -> list[BehaviorStateDelta]` (Phase 5 Settle, strictly pure)
    - `decide(...) -> (intent_type, payload, action_distribution)` (`ReferenceEngine` `PolicyProtocol` adapter)
    """

    def __init__(
        self,
        decision_spec: Mapping[str, Any] | CompiledDecision,
        *,
        evaluator: SafeExprEvaluator | None = None,
    ) -> None:
        self._evaluator = evaluator or SafeExprEvaluator()
        if isinstance(decision_spec, CompiledDecision):
            self.compiled = decision_spec
        else:
            self.compiled = compile_decision_spec(decision_spec, evaluator=self._evaluator)

    @property
    def decision_id(self) -> str:
        return self.compiled.decision_id

    @property
    def strategy_graph_digest(self) -> str:
        return self.compiled.strategy_graph_digest

    @property
    def parameter_digest(self) -> str:
        return self.compiled.parameter_digest

    def evaluate(
        self,
        agent_id: str,
        observation: Mapping[str, Any],
        memory: BehaviorMemoryStore | None,
        rng: AddressedRNG,
        logical_time: tuple[int, int, int],
        *,
        routing_mode: str = "deterministic_algebra",
        candidates_override: Sequence[CandidateAction] | None = None,
    ) -> DecisionProposal:
        """Purely evaluate the 6-stage behavioral strategy tree and return a `DecisionProposal`."""
        mem_store = memory if memory is not None else BehaviorMemoryStore()
        ctx = EvalContext(
            agent_id=str(agent_id),
            decision_id=self.compiled.decision_id,
            logical_time=(int(logical_time[0]), int(logical_time[1]), int(logical_time[2])),
            observation=observation if isinstance(observation, Mapping) else {},
            memory=mem_store,
            rng=rng,
            expr_eval=self._evaluator,
            routing_mode=str(routing_mode),
        )

        candidates = (
            tuple(candidates_override)
            if candidates_override is not None
            else self.compiled.action_space_generator.generate(ctx)
        )
        if not candidates:
            raise BehaviorEvaluationError(
                f"No feasible candidates available for agent '{agent_id}' in decision '{self.compiled.decision_id}'"
            )

        cand_by_id = {c.action_id: c for c in candidates}
        root_node_id = str(self.compiled.strategy_tree.get("node_id", "root"))
        choice_res = evaluate_choice(self.compiled.strategy_tree, candidates, ctx, root_node_id)

        if choice_res.selected_action_id not in cand_by_id:
            raise BehaviorEvaluationError(
                f"Choice operator selected unknown action_id '{choice_res.selected_action_id}'"
            )
        selected_cand = cand_by_id[choice_res.selected_action_id]

        attribution = DecisionAttribution(
            selected_action_id=selected_cand.action_id,
            intent_type=selected_cand.intent_type,
            cognitive_mode=choice_res.cognitive_mode,
            routing_mode=ctx.routing_mode,
            probabilities=choice_res.probabilities,
            utilities=choice_res.utilities,
            component_contributions=choice_res.contributions,
            active_regime=choice_res.active_regime,
            reason=choice_res.reason,
            diagnostics=choice_res.diagnostics,
        )

        return DecisionProposal(
            selected_action_id=selected_cand.action_id,
            intent_type=selected_cand.intent_type,
            payload=selected_cand.payload,
            action_distribution=choice_res.probabilities,
            attribution=attribution,
            proposed_memory_deltas=choice_res.proposed_deltas,
            cognitive_mode=choice_res.cognitive_mode,
        )

    def transition(
        self,
        agent_id: str,
        pre_memory: BehaviorMemoryStore,
        proposal: DecisionProposal | None,
        feedback: FeedbackBundle,
    ) -> list[BehaviorStateDelta]:
        """Purely compute Phase-5 learning `BehaviorStateDelta` updates from authorized feedback."""
        deltas: list[BehaviorStateDelta] = []
        working_mem = pre_memory
        for idx, lspec in enumerate(self.compiled.learning_specs):
            node_id = str(lspec.get("target_node_id", lspec.get("node_id", f"learn_{idx}")))
            step_deltas = apply_learning_operator(
                agent_id=str(agent_id),
                decision_id=self.compiled.decision_id,
                pre_memory=working_mem,
                proposal=proposal,
                feedback=feedback,
                spec=lspec,
                node_id=node_id,
                evaluator=self._evaluator,
            )
            if step_deltas:
                deltas.extend(step_deltas)
                # Keep expected_version coherent if multiple learning operators target the same node
                working_mem = working_mem.apply_deltas(step_deltas)
        return deltas

    def decide(
        self,
        agent_id: str,
        role: str,
        observation: dict[str, Any],
        action_space: dict[str, Any],
        rng: AddressedRNG,
        logical_time: tuple[int, int, int],
    ) -> tuple[str, dict[str, Any], dict[str, float]]:
        """`PolicyProtocol` compatibility adapter for `ReferenceEngine`.

        Strictly pure functional: never mutates internal policy state.
        Reads an optional engine-supplied read-only `BehaviorMemoryStore` if present
        at `action_space.get("behavior_memory")` or `observation.get("behavior_memory")`.
        """
        mem: BehaviorMemoryStore | None = None
        if isinstance(action_space, Mapping) and isinstance(action_space.get("behavior_memory"), BehaviorMemoryStore):
            mem = action_space["behavior_memory"]
        elif isinstance(observation, Mapping) and isinstance(observation.get("behavior_memory"), BehaviorMemoryStore):
            mem = observation["behavior_memory"]

        proposal = self.evaluate(
            agent_id=agent_id,
            observation=observation,
            memory=mem,
            rng=rng,
            logical_time=logical_time,
        )
        return (
            proposal.intent_type,
            unfreeze_value(proposal.payload),
            dict(proposal.action_distribution),
        )


__all__ = [
    "CompiledDecision",
    "DeclarativeBehaviorPolicy",
    "compile_decision_spec",
]
