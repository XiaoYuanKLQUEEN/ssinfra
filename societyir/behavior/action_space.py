"""Bounded, deterministic, zero-eval Action Space Generator for SocietyIR v1.1.

Separates candidate identity (`action_id`), institutional verb (`intent_type`),
parameterized `payload`, evaluated `features`, risk `outcomes`, and intertemporal
`outcome_stream` using strictly bounded `SafeExprEvaluator` expressions.

Supported generators (all statically bounded <= MAX_CANDIDATES_HARD_CAP = 128):
- `static_list`
- `enumerate`
- `discrete_grid`
- `bounded_product`

Supported bounded post-generation transforms:
- `filter`
- `rank`
- `top_k`
- `sample_without_replacement` (CRN-stable via per-candidate `AddressedRNG`)
- `outside_option`

Strictly domain-agnostic: zero domain/intent/role/world hardcoding.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from societyir.behavior.protocol import (
    BehaviorConfigError,
    BehaviorEvaluationError,
    CandidateAction,
    EvalContext,
    OutcomeBranch,
    ensure_finite_float,
)
from societyir.schema.expr_dsl import SafeExprError, SafeExprEvaluator

MAX_CANDIDATES_HARD_CAP: int = 128
_SUPPORTED_GENERATORS: frozenset[str] = frozenset(
    {"static_list", "enumerate", "discrete_grid", "bounded_product"}
)
_SUPPORTED_PIPELINE_OPS: frozenset[str] = frozenset(
    {"filter", "rank", "top_k", "sample_without_replacement"}
)


def _eval_expr(
    evaluator: SafeExprEvaluator,
    expr: str,
    env: Mapping[str, Any],
    *,
    context_label: str,
) -> Any:
    try:
        return evaluator.evaluate(expr, env)
    except SafeExprError as exc:
        raise BehaviorEvaluationError(f"SafeExpr failed in {context_label} ({expr!r}): {exc}") from exc


def _eval_value_spec(
    evaluator: SafeExprEvaluator,
    spec: Any,
    env: Mapping[str, Any],
    *,
    context_label: str,
    treat_str_as_expr: bool = False,
) -> Any:
    """Recursively evaluate a template value (`literal`, `{'expr': ...}`, nested mapping/list)."""
    if isinstance(spec, Mapping):
        if "expr" in spec and set(spec.keys()).issubset({"expr", "default"}):
            try:
                return _eval_expr(evaluator, str(spec["expr"]), env, context_label=context_label)
            except BehaviorEvaluationError:
                if "default" in spec:
                    return spec["default"]
                raise
        return {
            str(k): _eval_value_spec(
                evaluator,
                v,
                env,
                context_label=f"{context_label}.{k}",
                treat_str_as_expr=False,
            )
            for k, v in spec.items()
        }
    if isinstance(spec, (list, tuple)):
        return [
            _eval_value_spec(
                evaluator,
                item,
                env,
                context_label=f"{context_label}[{idx}]",
                treat_str_as_expr=False,
            )
            for idx, item in enumerate(spec)
        ]
    if treat_str_as_expr and isinstance(spec, str):
        return _eval_expr(evaluator, spec, env, context_label=context_label)
    return spec


def _validate_value_spec(evaluator: SafeExprEvaluator, spec: Any, *, treat_str_as_expr: bool = False) -> None:
    """Statically validate all SafeExpr strings nested inside a template/value spec."""
    if isinstance(spec, Mapping):
        if "expr" in spec and set(spec.keys()).issubset({"expr", "default"}):
            if not isinstance(spec["expr"], str) or not spec["expr"].strip():
                raise BehaviorConfigError("Expression dict 'expr' must be a non-empty string")
            try:
                evaluator.validate(spec["expr"])
            except SafeExprError as exc:
                raise BehaviorConfigError(f"Invalid SafeExpr {spec['expr']!r}: {exc}") from exc
            return
        for v in spec.values():
            _validate_value_spec(evaluator, v, treat_str_as_expr=False)
        return
    if isinstance(spec, (list, tuple)):
        for item in spec:
            _validate_value_spec(evaluator, item, treat_str_as_expr=False)
        return
    if treat_str_as_expr and isinstance(spec, str):
        try:
            evaluator.validate(spec)
        except SafeExprError as exc:
            raise BehaviorConfigError(f"Invalid SafeExpr {spec!r}: {exc}") from exc


def _resolve_cap(raw_cap: Any, label: str = "max_candidates") -> int:
    if raw_cap is None:
        return MAX_CANDIDATES_HARD_CAP
    if isinstance(raw_cap, bool) or not isinstance(raw_cap, int) or raw_cap < 1:
        raise BehaviorConfigError(f"{label} must be a positive integer, got {raw_cap!r}")
    if raw_cap > MAX_CANDIDATES_HARD_CAP:
        raise BehaviorConfigError(
            f"{label}={raw_cap} exceeds hard cap MAX_CANDIDATES_HARD_CAP={MAX_CANDIDATES_HARD_CAP}"
        )
    return raw_cap


def _build_grid_values(
    dim_spec: Mapping[str, Any],
    ctx: EvalContext,
    base_env: Mapping[str, Any],
    max_items: int,
    label: str,
) -> list[int | float]:
    """Deterministically materialize a bounded 1-D discrete grid without floating drift."""
    min_val_raw = (
        _eval_expr(ctx.expr_eval, str(dim_spec["min_expr"]), base_env, context_label=f"{label}.min_expr")
        if "min_expr" in dim_spec
        else dim_spec.get("min")
    )
    max_val_raw = (
        _eval_expr(ctx.expr_eval, str(dim_spec["max_expr"]), base_env, context_label=f"{label}.max_expr")
        if "max_expr" in dim_spec
        else dim_spec.get("max")
    )
    step_raw = dim_spec.get("step", 1)
    if min_val_raw is None or max_val_raw is None:
        raise BehaviorConfigError(f"{label} requires 'min'/'min_expr' and 'max'/'max_expr'")

    all_int = (
        isinstance(min_val_raw, int)
        and not isinstance(min_val_raw, bool)
        and isinstance(max_val_raw, int)
        and not isinstance(max_val_raw, bool)
        and isinstance(step_raw, int)
        and not isinstance(step_raw, bool)
    )
    if all_int:
        lo, hi, step = int(min_val_raw), int(max_val_raw), int(step_raw)
        if step <= 0:
            raise BehaviorConfigError(f"{label}.step must be positive, got {step}")
        if lo > hi:
            return []
        values: list[int | float] = []
        idx = 0
        while True:
            v = lo + idx * step
            if v > hi or len(values) >= max_items:
                break
            values.append(v)
            idx += 1
        return values

    lo_f = ensure_finite_float(min_val_raw, f"{label}.min")
    hi_f = ensure_finite_float(max_val_raw, f"{label}.max")
    step_f = ensure_finite_float(step_raw, f"{label}.step")
    if step_f <= 0.0:
        raise BehaviorConfigError(f"{label}.step must be strictly positive, got {step_f}")
    if lo_f > hi_f:
        return []
    eps = step_f * 1e-9
    values_f: list[int | float] = []
    idx = 0
    while len(values_f) < max_items:
        v_f = lo_f + idx * step_f
        if v_f > hi_f + eps:
            break
        values_f.append(min(v_f, hi_f))
        idx += 1
    return values_f


def _resolve_dimension_values(
    dim_spec: Mapping[str, Any],
    ctx: EvalContext,
    base_env: Mapping[str, Any],
    max_items: int,
    label: str,
) -> list[Any]:
    if "values" in dim_spec:
        vals = list(dim_spec["values"])
        return vals[:max_items]
    if "source" in dim_spec:
        src = _eval_expr(ctx.expr_eval, str(dim_spec["source"]), base_env, context_label=f"{label}.source")
        if not isinstance(src, Sequence) or isinstance(src, (str, bytes)):
            raise BehaviorEvaluationError(f"{label}.source must evaluate to a sequence")
        return list(src)[:max_items]
    if "min" in dim_spec or "min_expr" in dim_spec:
        return _build_grid_values(dim_spec, ctx, base_env, max_items, label)
    raise BehaviorConfigError(f"{label} must specify 'values', 'source', or 'min'/'max'/'step'")


def validate_action_space_spec(
    action_space_spec: Mapping[str, Any],
    *,
    features_spec: Mapping[str, Any] | None = None,
    outcomes_spec: Sequence[Mapping[str, Any]] | Mapping[str, Any] | None = None,
    outcome_stream_spec: Sequence[Any] | str | None = None,
    evaluator: SafeExprEvaluator | None = None,
) -> None:
    """Statically validate an action_space + feature/outcome/stream specification."""
    ev = evaluator or SafeExprEvaluator()
    if not isinstance(action_space_spec, Mapping):
        raise BehaviorConfigError("action_space must be a mapping")

    gen = str(action_space_spec.get("generator", "static_list"))
    if gen not in _SUPPORTED_GENERATORS:
        raise BehaviorConfigError(
            f"Unsupported action_space generator '{gen}'; expected one of {sorted(_SUPPORTED_GENERATORS)}"
        )

    _resolve_cap(action_space_spec.get("max_candidates"), "action_space.max_candidates")

    if gen == "static_list":
        cands = action_space_spec.get("candidates")
        if not isinstance(cands, Sequence) or isinstance(cands, (str, bytes)):
            raise BehaviorConfigError("static_list generator requires a 'candidates' sequence")
        if len(cands) > MAX_CANDIDATES_HARD_CAP:
            raise BehaviorConfigError(
                f"static_list has {len(cands)} candidates exceeding cap {MAX_CANDIDATES_HARD_CAP}"
            )
        for idx, c in enumerate(cands):
            if not isinstance(c, Mapping):
                raise BehaviorConfigError(f"static_list candidate[{idx}] must be a mapping")
            if not c.get("action_id") or not c.get("intent_type"):
                raise BehaviorConfigError(f"static_list candidate[{idx}] requires action_id and intent_type")
            if "payload" in c:
                _validate_value_spec(ev, c["payload"])
            if "features" in c and isinstance(c["features"], Mapping):
                for fv in c["features"].values():
                    _validate_value_spec(ev, fv)
    elif gen == "enumerate":
        if not isinstance(action_space_spec.get("source"), str):
            raise BehaviorConfigError("enumerate generator requires a SafeExpr string 'source'")
        _validate_value_spec(ev, action_space_spec["source"], treat_str_as_expr=True)
        if "identity" in action_space_spec:
            _validate_value_spec(ev, action_space_spec["identity"], treat_str_as_expr=True)
        if "filter" in action_space_spec and action_space_spec["filter"] is not None:
            _validate_value_spec(ev, action_space_spec["filter"], treat_str_as_expr=True)
        if "template" in action_space_spec:
            _validate_value_spec(ev, action_space_spec["template"])
    elif gen == "discrete_grid":
        if "min" not in action_space_spec and "min_expr" not in action_space_spec:
            raise BehaviorConfigError("discrete_grid requires 'min' or 'min_expr'")
        if "max" not in action_space_spec and "max_expr" not in action_space_spec:
            raise BehaviorConfigError("discrete_grid requires 'max' or 'max_expr'")
        for k in ("min_expr", "max_expr", "filter", "identity"):
            if k in action_space_spec and action_space_spec[k] is not None:
                _validate_value_spec(ev, action_space_spec[k], treat_str_as_expr=True)
        if "template" in action_space_spec:
            _validate_value_spec(ev, action_space_spec["template"])
    elif gen == "bounded_product":
        if not isinstance(action_space_spec.get("dim_a"), Mapping) or not isinstance(
            action_space_spec.get("dim_b"), Mapping
        ):
            raise BehaviorConfigError("bounded_product requires mappings 'dim_a' and 'dim_b'")
        for dk in ("dim_a", "dim_b"):
            d = action_space_spec[dk]
            for ek in ("source", "min_expr", "max_expr"):
                if ek in d and d[ek] is not None:
                    _validate_value_spec(ev, d[ek], treat_str_as_expr=True)
        for k in ("filter", "identity"):
            if k in action_space_spec and action_space_spec[k] is not None:
                _validate_value_spec(ev, action_space_spec[k], treat_str_as_expr=True)
        if "template" in action_space_spec:
            _validate_value_spec(ev, action_space_spec["template"])

    # Validate pipeline / inline transforms
    if "pipeline" in action_space_spec:
        pipe = action_space_spec["pipeline"]
        if not isinstance(pipe, Sequence) or isinstance(pipe, (str, bytes)):
            raise BehaviorConfigError("action_space.pipeline must be a sequence")
        for step in pipe:
            if not isinstance(step, Mapping) or step.get("op") not in _SUPPORTED_PIPELINE_OPS:
                raise BehaviorConfigError(f"Invalid action_space pipeline step: {step!r}")
            for ek in ("expr", "by"):
                if ek in step and step[ek] is not None:
                    _validate_value_spec(ev, step[ek], treat_str_as_expr=True)
    for inline_k in ("rank", "top_k"):
        if inline_k in action_space_spec and isinstance(action_space_spec[inline_k], Mapping):
            by_expr = action_space_spec[inline_k].get("by")
            if by_expr is not None:
                _validate_value_spec(ev, by_expr, treat_str_as_expr=True)

    # Validate outside_option
    if "outside_option" in action_space_spec and action_space_spec["outside_option"] is not None:
        oo = action_space_spec["outside_option"]
        if not isinstance(oo, Mapping) or not oo.get("action_id") or not oo.get("intent_type"):
            raise BehaviorConfigError("outside_option requires 'action_id' and 'intent_type'")
        if "payload" in oo:
            _validate_value_spec(ev, oo["payload"])

    # Validate features
    if features_spec:
        for fname, fexpr in features_spec.items():
            if not isinstance(fname, str) or not fname:
                raise BehaviorConfigError("Feature names must be non-empty strings")
            _validate_value_spec(ev, fexpr, treat_str_as_expr=True)

    # Validate outcomes
    if isinstance(outcomes_spec, Mapping):
        if "expr" in outcomes_spec:
            _validate_value_spec(ev, outcomes_spec["expr"], treat_str_as_expr=True)
    elif isinstance(outcomes_spec, Sequence) and not isinstance(outcomes_spec, (str, bytes)):
        for idx, branch in enumerate(outcomes_spec):
            if not isinstance(branch, Mapping):
                raise BehaviorConfigError(f"outcomes[{idx}] must be a mapping")
            if "prob_expr" in branch:
                _validate_value_spec(ev, branch["prob_expr"], treat_str_as_expr=True)
            if "payoff_expr" in branch:
                _validate_value_spec(ev, branch["payoff_expr"], treat_str_as_expr=True)

    # Validate outcome_stream
    if isinstance(outcome_stream_spec, str):
        _validate_value_spec(ev, outcome_stream_spec, treat_str_as_expr=True)
    elif isinstance(outcome_stream_spec, Sequence) and not isinstance(outcome_stream_spec, (str, bytes)):
        for item in outcome_stream_spec:
            _validate_value_spec(ev, item, treat_str_as_expr=True)


class ActionSpaceGenerator:
    """Deterministic, bounded candidate generator implementing Action Algebra."""

    def __init__(
        self,
        action_space_spec: Mapping[str, Any],
        *,
        features_spec: Mapping[str, Any] | None = None,
        outcomes_spec: Sequence[Mapping[str, Any]] | Mapping[str, Any] | None = None,
        outcome_stream_spec: Sequence[Any] | str | None = None,
        node_id: str = "action_space",
        evaluator: SafeExprEvaluator | None = None,
    ) -> None:
        self.spec = dict(action_space_spec)
        self.features_spec = dict(features_spec) if features_spec else {}
        self.outcomes_spec = outcomes_spec
        self.outcome_stream_spec = outcome_stream_spec
        self.node_id = node_id
        self.evaluator = evaluator or SafeExprEvaluator()
        validate_action_space_spec(
            self.spec,
            features_spec=self.features_spec,
            outcomes_spec=self.outcomes_spec,
            outcome_stream_spec=self.outcome_stream_spec,
            evaluator=self.evaluator,
        )

    def generate(self, ctx: EvalContext) -> tuple[CandidateAction, ...]:
        """Generate bounded, uniquely identified `CandidateAction` objects for `ctx`."""
        gen = str(self.spec.get("generator", "static_list"))
        max_candidates = _resolve_cap(self.spec.get("max_candidates"), "action_space.max_candidates")
        base_env = ctx.build_expr_env(candidate={}, node_id=self.node_id)

        raw_records: list[dict[str, Any]]
        if gen == "static_list":
            raw_records = self._gen_static_list(ctx, base_env, max_candidates)
        elif gen == "enumerate":
            raw_records = self._gen_enumerate(ctx, base_env, max_candidates)
        elif gen == "discrete_grid":
            raw_records = self._gen_discrete_grid(ctx, base_env, max_candidates)
        elif gen == "bounded_product":
            raw_records = self._gen_bounded_product(ctx, base_env, max_candidates)
        else:
            raise BehaviorConfigError(f"Unsupported generator: {gen}")

        # Apply bounded pipeline stages (inline or explicit pipeline)
        pipeline = list(self.spec.get("pipeline", []))
        if "rank" in self.spec and isinstance(self.spec["rank"], Mapping):
            pipeline.append({"op": "rank", **self.spec["rank"]})
        if "top_k" in self.spec:
            tk = self.spec["top_k"]
            if isinstance(tk, int):
                pipeline.append({"op": "top_k", "k": tk})
            elif isinstance(tk, Mapping):
                pipeline.append({"op": "top_k", **tk})
        if "sample_without_replacement" in self.spec:
            swr = self.spec["sample_without_replacement"]
            if isinstance(swr, int):
                pipeline.append({"op": "sample_without_replacement", "k": swr})
            elif isinstance(swr, Mapping):
                pipeline.append({"op": "sample_without_replacement", **swr})

        for step_idx, step in enumerate(pipeline):
            raw_records = self._apply_pipeline_step(raw_records, step, step_idx, ctx)

        # Materialize CandidateAction objects with evaluated features, outcomes, and outcome_stream
        candidates: list[CandidateAction] = []
        seen_ids: set[str] = set()
        for rec in raw_records[:max_candidates]:
            cand = self._materialize_candidate(rec, ctx)
            if cand.action_id in seen_ids:
                raise BehaviorConfigError(f"Duplicate candidate action_id '{cand.action_id}' generated")
            seen_ids.add(cand.action_id)
            candidates.append(cand)

        # Optional outside_option (always appended safely after filtering/sampling)
        oo_spec = self.spec.get("outside_option")
        if isinstance(oo_spec, Mapping):
            oo_cand = self._materialize_outside_option(oo_spec, ctx)
            if oo_cand.action_id not in seen_ids:
                seen_ids.add(oo_cand.action_id)
                candidates.append(oo_cand)

        if not candidates:
            raise BehaviorEvaluationError(
                f"ActionSpaceGenerator produced 0 feasible candidates for decision '{ctx.decision_id}'"
            )
        return tuple(candidates)

    def _gen_static_list(
        self,
        ctx: EvalContext,
        base_env: Mapping[str, Any],
        max_candidates: int,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx, item in enumerate(self.spec.get("candidates", [])):
            if len(out) >= max_candidates:
                break
            cand_ctx_obj = {
                "action_id": str(item["action_id"]),
                "intent_type": str(item["intent_type"]),
                "payload": item.get("payload", {}),
                "features": item.get("features", {}),
                "meta": item.get("meta", {}),
            }
            if isinstance(item.get("raw"), Mapping):
                cand_ctx_obj.update(item["raw"])
            env = ctx.build_expr_env(candidate=cand_ctx_obj, node_id=self.node_id)
            if "filter" in self.spec and self.spec["filter"] is not None:
                if not bool(_eval_expr(ctx.expr_eval, str(self.spec["filter"]), env, context_label="static_list.filter")):
                    continue
            payload = _eval_value_spec(
                ctx.expr_eval,
                item.get("payload", {}),
                env,
                context_label=f"static_list[{idx}].payload",
            )
            out.append(
                {
                    "action_id": str(item["action_id"]),
                    "intent_type": str(item["intent_type"]),
                    "payload": payload if isinstance(payload, Mapping) else {},
                    "static_features": item.get("features", {}),
                    "static_outcomes": item.get("outcomes"),
                    "static_outcome_stream": item.get("outcome_stream"),
                    "raw_candidate": {**cand_ctx_obj, "payload": payload},
                    "meta": item.get("meta", {}),
                }
            )
        return out

    def _gen_enumerate(
        self,
        ctx: EvalContext,
        base_env: Mapping[str, Any],
        max_candidates: int,
    ) -> list[dict[str, Any]]:
        source_val = _eval_expr(
            ctx.expr_eval, str(self.spec["source"]), base_env, context_label="enumerate.source"
        )
        if not isinstance(source_val, Sequence) or isinstance(source_val, (str, bytes)):
            raise BehaviorEvaluationError(
                f"enumerate.source must evaluate to a sequence, got {type(source_val).__name__}"
            )
        template = self.spec.get("template", {})
        id_expr = self.spec.get("identity")
        filter_expr = self.spec.get("filter")
        prefix = str(self.spec.get("action_id_prefix", ""))

        out: list[dict[str, Any]] = []
        for idx, raw_item in enumerate(source_val):
            cand_obj: Any = dict(raw_item) if isinstance(raw_item, Mapping) else {"value": raw_item, "id": str(raw_item)}
            env = ctx.build_expr_env(candidate=cand_obj, node_id=self.node_id)
            if filter_expr is not None:
                if not bool(_eval_expr(ctx.expr_eval, str(filter_expr), env, context_label="enumerate.filter")):
                    continue
            if id_expr is not None:
                raw_id = _eval_expr(ctx.expr_eval, str(id_expr), env, context_label="enumerate.identity")
                action_id = f"{prefix}{raw_id}"
            elif isinstance(cand_obj, Mapping) and "action_id" in cand_obj:
                action_id = f"{prefix}{cand_obj['action_id']}"
            elif isinstance(cand_obj, Mapping) and "id" in cand_obj:
                action_id = f"{prefix}{cand_obj['id']}"
            else:
                action_id = f"{prefix}item_{idx}"

            intent_type = self._resolve_intent_type(template, cand_obj, env, ctx)
            payload = _eval_value_spec(
                ctx.expr_eval,
                template.get("payload", {}),
                env,
                context_label=f"enumerate[{action_id}].payload",
            )
            merged_raw = dict(cand_obj) if isinstance(cand_obj, Mapping) else {"value": cand_obj}
            merged_raw["action_id"] = action_id
            merged_raw["intent_type"] = intent_type
            merged_raw["payload"] = payload
            out.append(
                {
                    "action_id": str(action_id),
                    "intent_type": intent_type,
                    "payload": payload if isinstance(payload, Mapping) else {},
                    "static_features": cand_obj.get("features", {}) if isinstance(cand_obj, Mapping) else {},
                    "static_outcomes": cand_obj.get("outcomes") if isinstance(cand_obj, Mapping) else None,
                    "static_outcome_stream": cand_obj.get("outcome_stream") if isinstance(cand_obj, Mapping) else None,
                    "raw_candidate": merged_raw,
                    "meta": {"source_index": idx},
                }
            )
            if len(out) >= max_candidates:
                break
        return out

    def _gen_discrete_grid(
        self,
        ctx: EvalContext,
        base_env: Mapping[str, Any],
        max_candidates: int,
    ) -> list[dict[str, Any]]:
        values = _build_grid_values(self.spec, ctx, base_env, max_candidates, "discrete_grid")
        param_name = str(self.spec.get("param_name", "value"))
        template = self.spec.get("template", {})
        id_expr = self.spec.get("identity")
        filter_expr = self.spec.get("filter")
        prefix = str(self.spec.get("action_id_prefix", f"{param_name}:"))

        out: list[dict[str, Any]] = []
        for val in values:
            cand_obj = {"value": val, param_name: val}
            env = ctx.build_expr_env(candidate=cand_obj, node_id=self.node_id)
            if filter_expr is not None:
                if not bool(_eval_expr(ctx.expr_eval, str(filter_expr), env, context_label="discrete_grid.filter")):
                    continue
            if id_expr is not None:
                action_id = str(_eval_expr(ctx.expr_eval, str(id_expr), env, context_label="discrete_grid.identity"))
            else:
                action_id = f"{prefix}{val}"
            intent_type = self._resolve_intent_type(template, cand_obj, env, ctx)
            if "payload" in template:
                payload = _eval_value_spec(
                    ctx.expr_eval,
                    template["payload"],
                    env,
                    context_label=f"discrete_grid[{action_id}].payload",
                )
            else:
                payload = {param_name: val}
            cand_obj["action_id"] = action_id
            cand_obj["intent_type"] = intent_type
            cand_obj["payload"] = payload
            out.append(
                {
                    "action_id": action_id,
                    "intent_type": intent_type,
                    "payload": payload if isinstance(payload, Mapping) else {},
                    "static_features": {},
                    "static_outcomes": None,
                    "static_outcome_stream": None,
                    "raw_candidate": cand_obj,
                    "meta": {"grid_value": val},
                }
            )
            if len(out) >= max_candidates:
                break
        return out

    def _gen_bounded_product(
        self,
        ctx: EvalContext,
        base_env: Mapping[str, Any],
        max_candidates: int,
    ) -> list[dict[str, Any]]:
        dim_a = self.spec["dim_a"]
        dim_b = self.spec["dim_b"]
        name_a = str(dim_a.get("name", "a"))
        name_b = str(dim_b.get("name", "b"))
        vals_a = _resolve_dimension_values(dim_a, ctx, base_env, max_candidates, "bounded_product.dim_a")
        vals_b = _resolve_dimension_values(dim_b, ctx, base_env, max_candidates, "bounded_product.dim_b")

        template = self.spec.get("template", {})
        id_expr = self.spec.get("identity")
        filter_expr = self.spec.get("filter")
        prefix = str(self.spec.get("action_id_prefix", ""))

        out: list[dict[str, Any]] = []
        for va in vals_a:
            for vb in vals_b:
                if len(out) >= max_candidates:
                    return out
                cand_obj: dict[str, Any] = {name_a: va, name_b: vb, "a": va, "b": vb}
                env = ctx.build_expr_env(candidate=cand_obj, node_id=self.node_id)
                if filter_expr is not None:
                    if not bool(
                        _eval_expr(ctx.expr_eval, str(filter_expr), env, context_label="bounded_product.filter")
                    ):
                        continue
                if id_expr is not None:
                    action_id = str(
                        _eval_expr(ctx.expr_eval, str(id_expr), env, context_label="bounded_product.identity")
                    )
                else:
                    id_a = va["id"] if isinstance(va, Mapping) and "id" in va else va
                    id_b = vb["id"] if isinstance(vb, Mapping) and "id" in vb else vb
                    action_id = f"{prefix}{name_a}={id_a}:{name_b}={id_b}"
                intent_type = self._resolve_intent_type(template, cand_obj, env, ctx)
                if "payload" in template:
                    payload = _eval_value_spec(
                        ctx.expr_eval,
                        template["payload"],
                        env,
                        context_label=f"bounded_product[{action_id}].payload",
                    )
                else:
                    payload = {name_a: va, name_b: vb}
                cand_obj["action_id"] = action_id
                cand_obj["intent_type"] = intent_type
                cand_obj["payload"] = payload
                out.append(
                    {
                        "action_id": action_id,
                        "intent_type": intent_type,
                        "payload": payload if isinstance(payload, Mapping) else {},
                        "static_features": {},
                        "static_outcomes": None,
                        "static_outcome_stream": None,
                        "raw_candidate": cand_obj,
                        "meta": {name_a: va, name_b: vb},
                    }
                )
        return out

    def _resolve_intent_type(
        self,
        template: Mapping[str, Any],
        cand_obj: Any,
        env: Mapping[str, Any],
        ctx: EvalContext,
    ) -> str:
        raw_it = template.get("intent_type")
        if isinstance(raw_it, Mapping) and "expr" in raw_it:
            return str(_eval_expr(ctx.expr_eval, str(raw_it["expr"]), env, context_label="template.intent_type"))
        if isinstance(raw_it, str) and raw_it:
            return raw_it
        if isinstance(cand_obj, Mapping) and cand_obj.get("intent_type"):
            return str(cand_obj["intent_type"])
        default_it = self.spec.get("intent_type")
        if isinstance(default_it, str) and default_it:
            return default_it
        raise BehaviorConfigError("Candidate template or generator must define 'intent_type'")

    def _apply_pipeline_step(
        self,
        records: list[dict[str, Any]],
        step: Mapping[str, Any],
        step_idx: int,
        ctx: EvalContext,
    ) -> list[dict[str, Any]]:
        op = str(step["op"])
        if op == "filter":
            expr = str(step["expr"])
            kept: list[dict[str, Any]] = []
            for rec in records:
                env = ctx.build_expr_env(candidate=rec["raw_candidate"], node_id=self.node_id)
                if bool(_eval_expr(ctx.expr_eval, expr, env, context_label=f"pipeline[{step_idx}].filter")):
                    kept.append(rec)
            return kept

        if op in ("rank", "top_k"):
            by_expr = step.get("by")
            descending = bool(step.get("descending", True))
            if by_expr is not None:
                scored: list[tuple[float, str, dict[str, Any]]] = []
                for rec in records:
                    env = ctx.build_expr_env(candidate=rec["raw_candidate"], node_id=self.node_id)
                    score = ensure_finite_float(
                        _eval_expr(ctx.expr_eval, str(by_expr), env, context_label=f"pipeline[{step_idx}].by"),
                        f"pipeline[{step_idx}].by",
                    )
                    scored.append((score, rec["action_id"], rec))
                scored.sort(key=lambda t: (-t[0] if descending else t[0], t[1]))
                ordered = [t[2] for t in scored]
            else:
                ordered = list(records)
            if op == "top_k":
                k = _resolve_cap(step.get("k"), f"pipeline[{step_idx}].k")
                return ordered[:k]
            return ordered

        if op == "sample_without_replacement":
            k = _resolve_cap(step.get("k"), f"pipeline[{step_idx}].k")
            if k >= len(records):
                return list(records)
            # CRN-stable order-independent uniform sampling without replacement:
            # rank by per-candidate keyed u64 hash, tie-breaking canonically on action_id.
            keyed = [
                (
                    ctx.rng_u64(
                        self.node_id,
                        f"sample_without_replacement_{step_idx}",
                        rec["action_id"],
                        0,
                    ),
                    rec["action_id"],
                    rec,
                )
                for rec in records
            ]
            keyed.sort(key=lambda t: (t[0], t[1]))
            return [t[2] for t in keyed[:k]]

        raise BehaviorConfigError(f"Unknown pipeline op: {op}")

    def _materialize_candidate(self, rec: Mapping[str, Any], ctx: EvalContext) -> CandidateAction:
        raw_cand = rec["raw_candidate"]
        env = ctx.build_expr_env(candidate=raw_cand, node_id=self.node_id)

        # 1. Merge static features and declared SafeExpr features
        features: dict[str, Any] = {}
        static_feats = rec.get("static_features")
        if isinstance(static_feats, Mapping):
            for fk, fv in static_feats.items():
                features[str(fk)] = _eval_value_spec(
                    ctx.expr_eval, fv, env, context_label=f"candidate.features.{fk}"
                )
        for fk, fexpr in self.features_spec.items():
            features[str(fk)] = _eval_value_spec(
                ctx.expr_eval,
                fexpr,
                env,
                context_label=f"features.{fk}",
                treat_str_as_expr=True,
            )

        # Make evaluated features visible to outcome/stream expressions
        enriched_cand = dict(raw_cand) if isinstance(raw_cand, Mapping) else {"value": raw_cand}
        enriched_cand["features"] = features
        env_with_feats = ctx.build_expr_env(candidate=enriched_cand, node_id=self.node_id)

        # 2. Evaluate risk outcomes
        outcomes = self._eval_outcomes(rec.get("static_outcomes"), env_with_feats, ctx)

        # 3. Evaluate intertemporal outcome stream
        outcome_stream = self._eval_outcome_stream(rec.get("static_outcome_stream"), env_with_feats, ctx)

        return CandidateAction(
            action_id=str(rec["action_id"]),
            intent_type=str(rec["intent_type"]),
            payload=rec.get("payload", {}),
            features=features,
            outcomes=outcomes,
            outcome_stream=outcome_stream,
            is_outside_option=False,
            meta=rec.get("meta", {}),
        )

    def _materialize_outside_option(self, oo_spec: Mapping[str, Any], ctx: EvalContext) -> CandidateAction:
        base_env = ctx.build_expr_env(
            candidate={"action_id": str(oo_spec["action_id"]), "intent_type": str(oo_spec["intent_type"]), "is_outside_option": True},
            node_id=self.node_id,
        )
        payload = _eval_value_spec(
            ctx.expr_eval, oo_spec.get("payload", {}), base_env, context_label="outside_option.payload"
        )
        features: dict[str, Any] = {}
        if isinstance(oo_spec.get("features"), Mapping):
            for fk, fv in oo_spec["features"].items():
                features[str(fk)] = _eval_value_spec(
                    ctx.expr_eval, fv, base_env, context_label=f"outside_option.features.{fk}"
                )
        if "utility" in oo_spec and "utility" not in features:
            features["utility"] = ensure_finite_float(oo_spec["utility"], "outside_option.utility")

        outcomes: list[OutcomeBranch] = []
        if isinstance(oo_spec.get("outcomes"), Sequence) and not isinstance(oo_spec["outcomes"], (str, bytes)):
            for b in oo_spec["outcomes"]:
                outcomes.append(
                    OutcomeBranch(
                        prob=b["prob"],
                        payoff=b["payoff"],
                        label=str(b.get("label", "")),
                    )
                )
        elif "utility" in oo_spec:
            outcomes.append(OutcomeBranch(prob=1.0, payoff=ensure_finite_float(oo_spec["utility"], "outside_option.utility"), label="outside"))

        stream: tuple[float, ...] = ()
        if isinstance(oo_spec.get("outcome_stream"), Sequence) and not isinstance(oo_spec["outcome_stream"], (str, bytes)):
            stream = tuple(ensure_finite_float(v, "outside_option.outcome_stream") for v in oo_spec["outcome_stream"])
        elif "utility" in oo_spec:
            stream = (ensure_finite_float(oo_spec["utility"], "outside_option.utility"),)

        meta = dict(oo_spec.get("meta", {})) if isinstance(oo_spec.get("meta"), Mapping) else {}
        if "utility" in oo_spec:
            meta["outside_utility"] = ensure_finite_float(oo_spec["utility"], "outside_option.utility")

        return CandidateAction(
            action_id=str(oo_spec["action_id"]),
            intent_type=str(oo_spec["intent_type"]),
            payload=payload if isinstance(payload, Mapping) else {},
            features=features,
            outcomes=tuple(outcomes),
            outcome_stream=stream,
            is_outside_option=True,
            meta=meta,
        )

    def _eval_outcomes(
        self,
        static_outcomes: Any,
        env: Mapping[str, Any],
        ctx: EvalContext,
    ) -> tuple[OutcomeBranch, ...]:
        if static_outcomes is not None:
            branches: list[OutcomeBranch] = []
            for idx, item in enumerate(static_outcomes):
                if isinstance(item, OutcomeBranch):
                    branches.append(item)
                elif isinstance(item, Mapping):
                    p = (
                        _eval_expr(ctx.expr_eval, str(item["prob_expr"]), env, context_label=f"outcomes[{idx}].prob_expr")
                        if "prob_expr" in item
                        else item["prob"]
                    )
                    x = (
                        _eval_expr(ctx.expr_eval, str(item["payoff_expr"]), env, context_label=f"outcomes[{idx}].payoff_expr")
                        if "payoff_expr" in item
                        else item["payoff"]
                    )
                    branches.append(OutcomeBranch(prob=p, payoff=x, label=str(item.get("label", ""))))
            return tuple(branches)

        if self.outcomes_spec is None:
            return ()

        if isinstance(self.outcomes_spec, Mapping) and "expr" in self.outcomes_spec:
            raw = _eval_expr(ctx.expr_eval, str(self.outcomes_spec["expr"]), env, context_label="outcomes.expr")
            if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
                raise BehaviorEvaluationError("outcomes.expr must evaluate to a sequence of {prob, payoff}")
            return tuple(
                OutcomeBranch(prob=b["prob"], payoff=b["payoff"], label=str(b.get("label", "")))
                for b in raw
            )

        branches_decl: list[OutcomeBranch] = []
        if isinstance(self.outcomes_spec, Sequence) and not isinstance(self.outcomes_spec, (str, bytes)):
            for idx, b in enumerate(self.outcomes_spec):
                p = (
                    _eval_expr(ctx.expr_eval, str(b["prob_expr"]), env, context_label=f"outcomes[{idx}].prob_expr")
                    if "prob_expr" in b
                    else b["prob"]
                )
                x = (
                    _eval_expr(ctx.expr_eval, str(b["payoff_expr"]), env, context_label=f"outcomes[{idx}].payoff_expr")
                    if "payoff_expr" in b
                    else b["payoff"]
                )
                branches_decl.append(OutcomeBranch(prob=p, payoff=x, label=str(b.get("label", ""))))
        return tuple(branches_decl)

    def _eval_outcome_stream(
        self,
        static_stream: Any,
        env: Mapping[str, Any],
        ctx: EvalContext,
    ) -> tuple[float, ...]:
        if static_stream is not None:
            return tuple(
                ensure_finite_float(
                    _eval_value_spec(
                        ctx.expr_eval,
                        v,
                        env,
                        context_label=f"candidate.outcome_stream[{idx}]",
                        treat_str_as_expr=True,
                    ),
                    f"outcome_stream[{idx}]",
                )
                for idx, v in enumerate(static_stream)
            )
        if self.outcome_stream_spec is None:
            return ()
        if isinstance(self.outcome_stream_spec, str):
            raw = _eval_expr(ctx.expr_eval, self.outcome_stream_spec, env, context_label="outcome_stream")
            if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
                raise BehaviorEvaluationError("outcome_stream expr must evaluate to a numeric sequence")
            return tuple(ensure_finite_float(v, "outcome_stream element") for v in raw)
        return tuple(
            ensure_finite_float(
                _eval_value_spec(
                    ctx.expr_eval,
                    item,
                    env,
                    context_label=f"outcome_stream[{idx}]",
                    treat_str_as_expr=True,
                ),
                f"outcome_stream[{idx}]",
            )
            for idx, item in enumerate(self.outcome_stream_spec)
        )


def generate_candidates(
    action_space_spec: Mapping[str, Any],
    ctx: EvalContext,
    *,
    features_spec: Mapping[str, Any] | None = None,
    outcomes_spec: Sequence[Mapping[str, Any]] | Mapping[str, Any] | None = None,
    outcome_stream_spec: Sequence[Any] | str | None = None,
    node_id: str = "action_space",
) -> tuple[CandidateAction, ...]:
    """Convenience function to validate and generate candidates for a single evaluation."""
    return ActionSpaceGenerator(
        action_space_spec,
        features_spec=features_spec,
        outcomes_spec=outcomes_spec,
        outcome_stream_spec=outcome_stream_spec,
        node_id=node_id,
        evaluator=ctx.expr_eval,
    ).generate(ctx)


__all__ = [
    "ActionSpaceGenerator",
    "MAX_CANDIDATES_HARD_CAP",
    "generate_candidates",
    "validate_action_space_spec",
]
