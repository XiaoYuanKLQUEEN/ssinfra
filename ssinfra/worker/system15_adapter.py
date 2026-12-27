"""System 1.5 (Fast-Slow Dual-Process) Decision Adapter for ssinfra.

Combines:
  - System 1 (Fast): Single-forward-pass calibrated Med-Jev model (Med-Jev-Llama3-8B /
    Med-Jev-Qwen3.5-9B-v2.2) via OpenAI-compatible `/v1/completions` top-K logprobs.
  - Novelty-and-Stakes Computational Routing Gate (strictly N-invariant, adapted from
    WonderMed v5 `routing.py`):
      Triggers System 2 ONLY on local citizen observations:
        (a) Active novel natural-language policy intervention / shock,
        (b) Recent adverse experience or neighbor warning in private context, OR
        (c) Local uncertainty * financial stakes ratio:
              H(p^S1) * (expected_oop / max(500, monthly_income)) > kappa.
  - System 2 (Slow Deliberative): Conditioned on the calibrated S1 prior + policy/peer text,
    runs deliberative reasoning via `/v1/chat/completions` (on the same GPU endpoint or a
    dedicated System-2 LLM endpoint), parses structured JSON choice, and performs a Bayesian
    logit update atop the calibrated System-1 prior so probabilities stay well-calibrated.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from ssinfra.protocol.prompt_canonical import build_canonical_prompt, build_med_jev_s2_messages
from ssinfra.protocol.schemas import jensen_shannon_divergence, normalize_probs
from ssinfra.worker.adapters import DecisionAdapter, OpenAICompatAdapter


def normalized_entropy(probs: Dict[str, float]) -> float:
    vals = [float(v) for v in probs.values() if v > 1e-12]
    k = len(probs)
    if k <= 1 or not vals:
        return 0.0
    h = -sum(p * math.log(p) for p in vals)
    return max(0.0, min(1.0, h / math.log(k)))


def evaluate_novelty_stakes_gate(
    routing_mode: str,
    s1_probs: Dict[str, float],
    profile: Dict[str, Any],
    global_context: Any,
    private_context: Dict[str, Any],
    intervention: Optional[Dict[str, Any]],
    kappa: float = 0.22,
) -> Tuple[bool, str]:
    """Purely local, strictly N-invariant System 1.5 escalation gate."""
    if routing_mode == "fast_only":
        return False, "fast_only"
    if routing_mode == "always_slow":
        return True, "always_slow"

    # (a) Novel natural-language policy intervention or shock
    if intervention and isinstance(intervention, dict) and (
        intervention.get("message") or float(intervention.get("strength", 0.0)) >= 0.45
    ):
        iv_type = intervention.get("type", "policy_shock")
        return True, f"novel_intervention:{iv_type}"

    # (b) Local adverse clinical/stockout experience or neighbor warning
    if private_context.get("recent_adverse_fact") or private_context.get("peer_warning"):
        return True, "local_adverse_or_peer_warning"
    habit = str(private_context.get("habit", "")).lower()
    if any(kw in habit for kw in ("shortage", "stockout", "overcrowd", "denied", "adverse", "warning")):
        return True, "habit_adverse_signal"

    # (c) Uncertainty * domain stakes ratio (strictly N-invariant local signal)
    ent = normalized_entropy(s1_probs)
    g = global_context if isinstance(global_context, dict) else {}
    dom = str(profile.get("domain") or g.get("domain") or "med_jev_care")

    if dom == "info_cascade":
        nei_rumor = float(private_context.get("neighbor_rumor_ratio", 0.0))
        if nei_rumor >= 0.45:
            return True, f"peer_rumor_surge:{nei_rumor:.2f}"
        panic_idx = float(g.get("public_panic_index", 0.40))
        score = ent * (0.45 + 0.75 * panic_idx)
        if score > max(kappa, 0.36):
            return True, f"uncertainty_panic:{score:.3f}"
        return False, f"routine_s1:info_score={score:.3f}"

    if dom == "fin_market_run":
        nei_run = float(private_context.get("neighbor_run_ratio", 0.0))
        if nei_run >= 0.35:
            return True, f"peer_run_contagion:{nei_run:.2f}"
        stress = float(g.get("liquidity_stress_index", 0.30))
        lev = float(profile.get("leverage_ratio", 0.25))
        score = ent * (stress + 0.45 * lev)
        if score > max(kappa, 0.32):
            return True, f"uncertainty_liquidity:{score:.3f}"
        return False, f"routine_s1:fin_score={score:.3f}"

    cov = str(profile.get("cov_str", "URRBMI-Resident"))
    is_unins = ("UNINSURED" in cov) or ("WAITING" in cov)
    p_cop = 165.0 if is_unins else float(g.get("primary_copay_rmb", 46.0))
    t_cop = 520.0 if is_unins else float(g.get("tertiary_copay_rmb", 277.0))
    expected_oop = (
        35.0 * s1_probs.get("self_care", 0.0)
        + p_cop * s1_probs.get("primary_clinic", 0.0)
        + t_cop * s1_probs.get("tertiary_hospital", 0.0)
    )
    monthly_inc = float(profile.get("monthly_inc", 2400.0))
    stakes_ratio = expected_oop / max(500.0, monthly_inc)
    score = ent * stakes_ratio
    if score > kappa:
        return True, f"uncertainty_stakes:{score:.3f}>{kappa:.2f}"

    return False, f"routine_s1:score={score:.3f}"


def _parse_s2_choice(text: str, action_anchors: Dict[str, str]) -> Tuple[Optional[str], str]:
    """Extract chosen action letter and concise reasoning from System-2 output."""
    raw = (text or "").strip()
    if not raw:
        return None, ""

    # 1. Try JSON object parsing
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            ch = str(obj.get("choice", "")).strip().upper()
            reason = str(obj.get("reasoning", "")).strip()[:240]
            if ch and ch[0] in action_anchors:
                return ch[0], reason
        except Exception:
            pass

    # 2. Fallback regex for explicit letter choice
    m2 = re.search(r'"choice"\s*:\s*"?([A-Z])"?', raw, flags=re.IGNORECASE)
    if m2 and m2.group(1).upper() in action_anchors:
        return m2.group(1).upper(), raw[:200]

    # 3. Scan for action name mention
    low = raw.lower()
    for letter, act in sorted(action_anchors.items()):
        if act.lower() in low:
            return letter, raw[:200]

    # 4. First standalone uppercase letter matching anchors
    for letter in sorted(action_anchors.keys()):
        if re.search(rf"\b{re.escape(letter)}\b", raw):
            return letter, raw[:200]

    return None, raw[:200]


def bayesian_s2_update(
    s1_probs: Dict[str, float],
    chosen_action: str,
    action_space: List[str],
    boost_logit: float = 0.85,
) -> Dict[str, float]:
    """Perform a calibrated Bayesian logit update shifting S1 prior toward S2's deliberative choice.

    Preserves non-degenerate simplex calibration (no 0/1 collapse) while faithfully reflecting
    System-2's novel-context reasoning.
    """
    logits = {}
    for act in action_space:
        p = max(float(s1_probs.get(act, 1e-4)), 1e-4)
        logits[act] = math.log(p) + (boost_logit if act == chosen_action else 0.0)
    m = max(logits.values())
    exps = {act: math.exp(v - m) for act, v in logits.items()}
    return normalize_probs(exps, action_space)


def apply_habit_bias(
    s1_probs: Dict[str, float],
    habit_bias: Dict[str, float],
    action_space: List[str],
) -> Dict[str, float]:
    """Apply an agent's consolidated cognitive habit prior (in log-odds space) atop System-1 prior."""
    if not habit_bias or all(abs(float(habit_bias.get(a, 0.0))) < 1e-4 for a in action_space):
        return s1_probs
    logits = {}
    for act in action_space:
        p = max(float(s1_probs.get(act, 1e-4)), 1e-4)
        logits[act] = math.log(p) + float(habit_bias.get(act, 0.0))
    m = max(logits.values())
    exps = {act: math.exp(v - m) for act, v in logits.items()}
    return normalize_probs(exps, action_space)


def _policy_key(intervention: Optional[Dict[str, Any]]) -> Optional[str]:
    if not intervention or not isinstance(intervention, dict):
        return None
    if not intervention.get("message") and float(intervention.get("strength", 0.0)) < 0.35:
        return None
    return f"{intervention.get('type', 'policy')}:{intervention.get('step', 0)}"


class System15Adapter(DecisionAdapter):
    """Dual-Process System 1.5 Adapter (Fast S1 + Novelty-Stakes Slow S2 + Cognitive Habituation)."""

    def __init__(
        self,
        s1_adapter: OpenAICompatAdapter,
        s2_adapter: Optional[OpenAICompatAdapter] = None,
        routing_mode: str = "novelty_stakes",  # fast_only | novelty_stakes | adaptive_habituation | always_slow
        kappa: float = 0.22,
        s2_boost_logit: float = 0.85,
        s2_max_tokens: int = 96,
        habituation_window: int = 2,
        habit_decay_active: float = 0.97,
        habit_decay_idle: float = 0.84,
    ) -> None:
        self.s1_adapter = s1_adapter
        self.s2_adapter = s2_adapter or s1_adapter
        self.routing_mode = routing_mode
        self.kappa = kappa
        self.s2_boost_logit = s2_boost_logit
        self.s2_max_tokens = s2_max_tokens
        self.habituation_window = max(1, int(habituation_window))
        self.habit_decay_active = float(habit_decay_active)
        self.habit_decay_idle = float(habit_decay_idle)

        self._lock = threading.Lock()
        self.telemetry: Dict[str, Any] = {
            "s1_calls": 0,
            "s2_calls": 0,
            "habituated_s1_calls": 0,
            "s2_parse_fallbacks": 0,
            "s1_fallbacks": 0,
            "s1_s2_jsd_sum": 0.0,
            "s1_s2_jsd_count": 0,
            "s1_latency_ms_sum": 0.0,
            "s2_latency_ms_sum": 0.0,
        }

    def snapshot_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            s1_n = self.telemetry["s1_calls"]
            s2_n = self.telemetry["s2_calls"]
            jsd_n = self.telemetry["s1_s2_jsd_count"]
            return {
                "routing_mode": self.routing_mode,
                "s1_calls": s1_n,
                "s2_calls": s2_n,
                "s2_escalation_rate": round(s2_n / max(1, s1_n), 4),
                "s1_fallbacks": self.telemetry["s1_fallbacks"],
                "s2_parse_fallbacks": self.telemetry["s2_parse_fallbacks"],
                "s1_s2_mean_jsd": round(self.telemetry["s1_s2_jsd_sum"] / max(1, jsd_n), 5),
                "s1_avg_latency_ms": round(self.telemetry["s1_latency_ms_sum"] / max(1, s1_n), 2),
                "s2_avg_latency_ms": round(self.telemetry["s2_latency_ms_sum"] / max(1, s2_n), 2),
            }

    def predict_distribution(
        self,
        profile: Dict[str, Any],
        global_context: Any,
        private_context: Dict[str, Any],
        intervention: Optional[Dict[str, Any]],
        action_anchors: Dict[str, str],
    ) -> Tuple[Dict[str, float], str, bool, Dict[str, str]]:
        probs, mode_used, fb, matched, _meta = self.predict_with_trace(
            profile=profile,
            global_context=global_context,
            private_context=private_context,
            intervention=intervention,
            action_anchors=action_anchors,
        )
        return probs, mode_used, fb, matched

    def predict_with_trace(
        self,
        profile: Dict[str, Any],
        global_context: Any,
        private_context: Dict[str, Any],
        intervention: Optional[Dict[str, Any]],
        action_anchors: Dict[str, str],
        allow_s2: bool = True,
    ) -> Tuple[Dict[str, float], str, bool, Dict[str, str], Dict[str, Any]]:
        """Run System 1 and conditionally escalate to System 2, returning full trace metadata."""
        t0 = time.time()
        s1_probs, s1_mode, s1_fb, matched = self.s1_adapter.predict_distribution(
            profile=profile,
            global_context=global_context,
            private_context=private_context,
            intervention=intervention,
            action_anchors=action_anchors,
        )
        s1_ms = (time.time() - t0) * 1000.0

        with self._lock:
            self.telemetry["s1_calls"] += 1
            self.telemetry["s1_latency_ms_sum"] += s1_ms
            if s1_fb:
                self.telemetry["s1_fallbacks"] += 1

        action_space = [action_anchors[k] for k in sorted(action_anchors.keys())]
        step_now = int(private_context.get("step", 0))
        prev_cog = private_context.get("cognitive_state") or {}
        seen_policies: Dict[str, int] = dict(prev_cog.get("seen_policies", {}))
        habit_bias: Dict[str, float] = {a: float(prev_cog.get("habit_bias", {}).get(a, 0.0)) for a in action_space}
        last_s2_step = int(prev_cog.get("last_s2_step", -999))
        pkey = _policy_key(intervention)
        habituated_used = False

        if self.routing_mode == "adaptive_habituation" and allow_s2:
            # Decay habit gently when policy expires; preserve strongly while policy remains active
            decay = self.habit_decay_active if pkey is not None else self.habit_decay_idle
            habit_bias = {a: round(v * decay, 4) for a, v in habit_bias.items()}
            # Apply consolidated habit prior atop raw System-1 logprobs
            s1_effective = apply_habit_bias(s1_probs, habit_bias, action_space)

            if pkey is not None:
                if pkey not in seen_policies:
                    seen_policies[pkey] = step_now
                policy_age = step_now - int(seen_policies[pkey])
                if policy_age < self.habituation_window:
                    escalate, reason = True, f"novel_policy_window:{pkey}:age={policy_age}"
                else:
                    # Habituated! Already deliberated & internalized into habit_bias -> return to fast S1
                    escalate, reason = False, f"habituated_back_to_s1:{pkey}:age={policy_age}"
                    habituated_used = True
            else:
                # Routine period: only escalate on sudden fresh local crisis if not recently deliberated
                if private_context.get("peer_warning") and (step_now - last_s2_step) >= 6:
                    escalate, reason = True, "fresh_local_peer_alarm"
                else:
                    escalate, reason = False, "routine_s1_equilibrium"
            s1_probs = s1_effective
        else:
            escalate, reason = (
                evaluate_novelty_stakes_gate(
                    routing_mode=self.routing_mode,
                    s1_probs=s1_probs,
                    profile=profile,
                    global_context=global_context,
                    private_context=private_context,
                    intervention=intervention,
                    kappa=self.kappa,
                )
                if allow_s2
                else (False, "canary_s1_only")
            )

        if not escalate:
            if habituated_used:
                with self._lock:
                    self.telemetry["habituated_s1_calls"] += 1
            next_cog = (
                {
                    "seen_policies": seen_policies,
                    "habit_bias": habit_bias,
                    "last_s2_step": last_s2_step,
                }
                if self.routing_mode == "adaptive_habituation"
                else None
            )
            return (
                s1_probs,
                f"s1_hab:{s1_mode}" if habituated_used else f"s1:{s1_mode}",
                s1_fb,
                matched,
                {
                    "escalated_s2": False,
                    "habituated_s1": habituated_used,
                    "routing_reason": reason,
                    "s1_latency_ms": round(s1_ms, 2),
                    "s2_latency_ms": 0.0,
                    "s1_s2_jsd": 0.0,
                    "utterance": None,
                    "cognitive_state": next_cog,
                },
            )

        # System 2 deliberative reasoning via /chat/completions
        s1_prompt, _ = build_canonical_prompt(
            profile=profile,
            global_context=global_context,
            private_context=private_context,
            intervention=intervention,
            action_anchors=action_anchors,
        )
        messages = build_med_jev_s2_messages(s1_prompt, s1_probs, action_anchors, reason)

        t1 = time.time()
        chosen_letter: Optional[str] = None
        reasoning = ""
        s2_fallback = False
        try:
            res = self.s2_adapter._post_json(
                "/chat/completions",
                {
                    "model": self.s2_adapter.model_name,
                    "messages": messages,
                    "max_tokens": self.s2_max_tokens,
                    "temperature": 0.2,
                },
            )
            content = res["choices"][0]["message"].get("content", "")
            chosen_letter, reasoning = _parse_s2_choice(content, action_anchors)
            if chosen_letter is None:
                s2_fallback = True
        except Exception as exc:
            s2_fallback = True
            reasoning = f"s2_error:{str(exc)[:100]}"
        s2_ms = (time.time() - t1) * 1000.0

        if chosen_letter is not None:
            chosen_action = action_anchors[chosen_letter]
            final_probs = bayesian_s2_update(
                s1_probs=s1_probs,
                chosen_action=chosen_action,
                action_space=action_space,
                boost_logit=self.s2_boost_logit,
            )
            if self.routing_mode == "adaptive_habituation":
                # Consolidate S2 deliberation into persistent habit_bias for subsequent fast S1 steps
                for act in action_space:
                    target_b = self.s2_boost_logit * 1.15 if act == chosen_action else -0.18 * self.s2_boost_logit
                    habit_bias[act] = round(0.35 * habit_bias.get(act, 0.0) + 0.65 * target_b, 4)
        else:
            final_probs = s1_probs

        jsd_shift = jensen_shannon_divergence(s1_probs, final_probs)
        with self._lock:
            self.telemetry["s2_calls"] += 1
            self.telemetry["s2_latency_ms_sum"] += s2_ms
            if s2_fallback:
                self.telemetry["s2_parse_fallbacks"] += 1
            else:
                self.telemetry["s1_s2_jsd_sum"] += jsd_shift
                self.telemetry["s1_s2_jsd_count"] += 1

        next_cog = (
            {
                "seen_policies": seen_policies,
                "habit_bias": habit_bias,
                "last_s2_step": step_now,
            }
            if self.routing_mode == "adaptive_habituation"
            else None
        )
        return (
            final_probs,
            f"s15:{s1_mode}+s2_bayes",
            s1_fb or s2_fallback,
            matched,
            {
                "escalated_s2": True,
                "habituated_s1": False,
                "routing_reason": reason,
                "s1_latency_ms": round(s1_ms, 2),
                "s2_latency_ms": round(s2_ms, 2),
                "s1_s2_jsd": round(jsd_shift, 5),
                "s2_choice": action_anchors.get(chosen_letter, None) if chosen_letter else None,
                "s2_fallback": s2_fallback,
                "utterance": reasoning or None,
                "cognitive_state": next_cog,
            },
        )
