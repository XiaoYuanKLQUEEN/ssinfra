"""Canonical prompt construction with Prefix-Cache-friendly layout and Single-Token Action Anchoring.

Supports:
  1. `med_jev_care`: Exact fine-tuned Med-Jev (Med-Jev-Llama3-8B / Med-Jev-Qwen3.5-9B-v2.2)
     care-choice prompt format, plus System-2 deliberative reasoning prompt for System 1.5 routing.
  2. `generic`: Domain-agnostic social-simulation JEFF prompt template.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional, Tuple

from ssinfra.protocol.schemas import sha256_bytes

DEFAULT_ACTION_ANCHORS: Dict[str, str] = {
    "A": "adopt",
    "B": "wait",
    "C": "oppose",
}

MED_JEV_ACTION_ANCHORS: Dict[str, str] = {
    "A": "self_care",
    "B": "primary_clinic",
    "C": "tertiary_hospital",
}

CANONICAL_TEMPLATE_VERSION = "ssinfra-jeff-prompt-v0.3-medjev-s15"

_GENERIC_TEMPLATE = """[SYSTEM]
You are a calibrated social-simulation decision model (JEFF).
Given the shared global context, the agent's profile, private context, and optional intervention,
select the single best action letter from the allowed options. Output ONLY one uppercase letter.

[GLOBAL CONTEXT]
{global_context}

[AGENT PROFILE]
{profile_json}

[PRIVATE CONTEXT]
{private_context_json}

[INTERVENTION]
{intervention_json}

[OPTIONS]
{options_block}

Decision (single letter):"""

_MED_JEV_CARE_TEMPLATE = """Healthcare Care-Choice Simulation (Month {month}, Day {day}).
Public News: {news}
Coverage: {cov}
Primary Clinic est. copay={p_cop} RMB (personal reliability belief {p_rel:.0%}); Tertiary Hospital est. copay={t_cop} RMB (live app occupancy {occ:.0%}).
Choose care option: {opt_str}.
Resident {agent_id}: Age {age}, Q{inc_q}, Profile={hpti_label}, Income={inc_m} RMB/mo, Cash={cash} RMB, Health={health:.2f}, Severity={sev}/3, Trust(Primary/BestTertiary)={tp:.0%}/{tt:.0%}. Habit: {habit}
Best single letter ({letters_str}):"""

_MED_JEV_S2_SYSTEM = (
    "You are the System-2 deliberative reasoning module inside a dual-process social "
    "simulator (System 1.5). You receive an agent's facts, a calibrated System-1 "
    "routine prior distribution, and a novel policy notice, peer signal, or high-stakes "
    "situation. Reason concisely in 1-2 sentences, then output ONLY a single valid JSON object "
    'with keys "reasoning" (short string) and "choice" (one uppercase letter: A, B, or C).'
)

_INFO_CASCADE_TEMPLATE = """Social Information Cascade Simulation (Step {step}).
Public Bulletin: {news}
Network Panic Index: {panic_idx:.0%} (Neighbor Rumor Share={nei_rumor:.0%}, Neighbor Debunk Share={nei_debunk:.0%}).
Choose response option: {opt_str}.
Citizen {agent_id}: Circle={circle} ({role}), MediaLiteracy={lit:.0%}, TrustOfficial={trust_off:.0%}, PanicSusceptibility={panic_s:.0%}, SocialActivity={act:.0%}. Habit: {habit}
Best single letter ({letters_str}):"""

_FIN_MARKET_TEMPLATE = """Macro-Financial Collective Behavior Simulation (Step {step}).
Market Bulletin: {news}
Banking System: ReserveRatio={res_ratio:.0%}, LiquidityStress={stress:.0%}, PolicyRate={rate:.2f}% (Peer Withdrawal Share={nei_run:.0%}, Peer Invest Share={nei_inv:.0%}).
Choose financial action: {opt_str}.
Agent {agent_id}: Cohort={cohort} ({role}), Deposit={dep} RMB, RiskAppetite={risk:.0%}, BankTrust={btrust:.0%}, Leverage={lev:.0%}. Habit: {habit}
Best single letter ({letters_str}):"""


def is_med_jev_domain(
    profile: Dict[str, Any],
    global_context: Any,
    action_anchors: Dict[str, str],
) -> bool:
    if profile.get("domain") == "med_jev_care":
        return True
    if isinstance(global_context, dict) and global_context.get("domain") == "med_jev_care":
        return True
    vals = set(action_anchors.values())
    return vals == {"self_care", "primary_clinic", "tertiary_hospital"}


def is_info_cascade_domain(
    profile: Dict[str, Any],
    global_context: Any,
    action_anchors: Dict[str, str],
) -> bool:
    if profile.get("domain") == "info_cascade":
        return True
    if isinstance(global_context, dict) and global_context.get("domain") == "info_cascade":
        return True
    return set(action_anchors.values()) == {"verify_debunk", "forward_rumor", "ignore_silent"}


def is_fin_market_domain(
    profile: Dict[str, Any],
    global_context: Any,
    action_anchors: Dict[str, str],
) -> bool:
    if profile.get("domain") == "fin_market_run":
        return True
    if isinstance(global_context, dict) and global_context.get("domain") == "fin_market_run":
        return True
    return set(action_anchors.values()) == {"hold_deposit", "withdraw_run", "invest_consume"}


def get_prompt_template_hash(domain: str = "generic") -> str:
    if domain == "med_jev_care":
        body = _MED_JEV_CARE_TEMPLATE
    elif domain == "info_cascade":
        body = _INFO_CASCADE_TEMPLATE
    elif domain == "fin_market_run":
        body = _FIN_MARKET_TEMPLATE
    else:
        body = _GENERIC_TEMPLATE
    return sha256_bytes(f"{CANONICAL_TEMPLATE_VERSION}:{domain}\n{body}".encode("utf-8"))


def build_info_cascade_prompt(
    profile: Dict[str, Any],
    global_context: Any,
    private_context: Dict[str, Any],
    intervention: Optional[Dict[str, Any]],
    action_anchors: Dict[str, str],
) -> Tuple[str, str]:
    g = global_context if isinstance(global_context, dict) else {}
    step = int(g.get("step", private_context.get("step", 1)))
    news = str(g.get("public_news", "Unverified rumors are circulating in online community chats."))
    if intervention and isinstance(intervention, dict) and intervention.get("message"):
        iv_msg = str(intervention["message"]).strip()
        if iv_msg and iv_msg not in news:
            news = iv_msg
    panic_idx = float(g.get("public_panic_index", 0.40))
    nei_rumor = float(private_context.get("neighbor_rumor_ratio", 0.25))
    nei_debunk = float(private_context.get("neighbor_debunk_ratio", 0.25))
    sorted_items = sorted(action_anchors.items())
    opt_str = ", ".join(f"{letter}={act}" for letter, act in sorted_items)
    letters = [letter for letter, _ in sorted_items]
    letters_str = ", ".join(letters[:-1]) + f", or {letters[-1]}" if len(letters) > 1 else letters[0]
    habit = str(private_context.get("habit", "")).strip() or f"Last action: {private_context.get('last_action', 'ignore_silent')}."
    prompt = _INFO_CASCADE_TEMPLATE.format(
        step=step,
        news=news,
        panic_idx=panic_idx,
        nei_rumor=nei_rumor,
        nei_debunk=nei_debunk,
        opt_str=opt_str,
        agent_id=str(profile.get("agent_id", private_context.get("agent_id", "U00001"))),
        circle=str(profile.get("circle", "urban_whitecollar")),
        role=str(profile.get("role", "Citizen")),
        lit=float(profile.get("media_literacy", 0.55)),
        trust_off=float(profile.get("trust_official", 0.55)),
        panic_s=float(profile.get("panic_susceptibility", 0.45)),
        act=float(profile.get("social_activity", 0.60)),
        habit=habit,
        letters_str=letters_str,
    )
    return prompt, get_prompt_template_hash("info_cascade")


def build_fin_market_prompt(
    profile: Dict[str, Any],
    global_context: Any,
    private_context: Dict[str, Any],
    intervention: Optional[Dict[str, Any]],
    action_anchors: Dict[str, str],
) -> Tuple[str, str]:
    g = global_context if isinstance(global_context, dict) else {}
    step = int(g.get("step", private_context.get("step", 1)))
    news = str(g.get("public_news", "Regional banks and household credit markets are operating normally."))
    if intervention and isinstance(intervention, dict) and intervention.get("message"):
        iv_msg = str(intervention["message"]).strip()
        if iv_msg and iv_msg not in news:
            news = iv_msg
    res_ratio = float(g.get("bank_reserve_ratio", 0.25))
    stress = float(g.get("liquidity_stress_index", 0.30))
    rate = float(g.get("policy_rate_pct", 2.65))
    nei_run = float(private_context.get("neighbor_run_ratio", 0.15))
    nei_inv = float(private_context.get("neighbor_invest_ratio", 0.25))
    sorted_items = sorted(action_anchors.items())
    opt_str = ", ".join(f"{letter}={act}" for letter, act in sorted_items)
    letters = [letter for letter, _ in sorted_items]
    letters_str = ", ".join(letters[:-1]) + f", or {letters[-1]}" if len(letters) > 1 else letters[0]
    habit = str(private_context.get("habit", "")).strip() or f"Last action: {private_context.get('last_action', 'hold_deposit')}."
    prompt = _FIN_MARKET_TEMPLATE.format(
        step=step,
        news=news,
        res_ratio=res_ratio,
        stress=stress,
        rate=rate,
        nei_run=nei_run,
        nei_inv=nei_inv,
        opt_str=opt_str,
        agent_id=str(profile.get("agent_id", private_context.get("agent_id", "F00001"))),
        cohort=str(profile.get("cohort", "middle_household")),
        role=str(profile.get("role", "Depositor")),
        dep=int(round(float(profile.get("deposit_rmb", 120000)))),
        risk=float(profile.get("risk_appetite", 0.45)),
        btrust=float(profile.get("bank_trust", 0.60)),
        lev=float(profile.get("leverage_ratio", 0.25)),
        habit=habit,
        letters_str=letters_str,
    )
    return prompt, get_prompt_template_hash("fin_market_run")


def build_med_jev_care_prompt(
    profile: Dict[str, Any],
    global_context: Any,
    private_context: Dict[str, Any],
    intervention: Optional[Dict[str, Any]],
    action_anchors: Dict[str, str],
) -> Tuple[str, str]:
    """Render the exact Med-Jev-Llama3-8B / Med-Jev-Qwen3.5-9B-v2.2 care-choice prompt."""
    g = global_context if isinstance(global_context, dict) else {}
    month = int(g.get("month", 6))
    day = int(g.get("day", 12))
    news = str(g.get("public_news", "Routine medical supply and public insurance reimbursement remain steady with no major disruptions."))
    if intervention and isinstance(intervention, dict) and intervention.get("message"):
        iv_msg = str(intervention["message"]).strip()
        if iv_msg and iv_msg not in news:
            news = iv_msg

    cov = str(profile.get("cov_str", "URRBMI-Resident"))
    is_unins = ("UNINSURED" in cov) or ("WAITING" in cov)
    p_cop = int(round(165.0 if is_unins else float(g.get("primary_copay_rmb", 46.0))))
    t_cop = int(round(520.0 if is_unins else float(g.get("tertiary_copay_rmb", 277.0))))
    p_rel = float(private_context.get("primary_reliability", g.get("primary_reliability", 0.92)))
    occ = float(g.get("tertiary_occupancy", 0.80))

    sorted_items = sorted(action_anchors.items())
    opt_str = ", ".join(f"{letter}={act}" for letter, act in sorted_items)
    letters = [letter for letter, _ in sorted_items]
    letters_str = ", ".join(letters[:-1]) + f", or {letters[-1]}" if len(letters) > 1 else letters[0]

    agent_id = str(profile.get("agent_id", private_context.get("agent_id", "R00001")))
    age = int(round(float(profile.get("age", 48))))
    inc_q = int(profile.get("inc_q", 2))
    hpti_label = str(
        profile.get(
            "hpti_label",
            "HPTI-CTRI (Calm-Stoic, Local-Trusting, Reactive-Care, Independent)",
        )
    )
    inc_m = int(round(float(profile.get("monthly_inc", 2600))))
    cash = int(round(float(profile.get("cash", 4500))))
    health = float(profile.get("health", 0.76))
    sev = int(private_context.get("severity", profile.get("base_severity", 1)))
    tp = float(private_context.get("trust_p", profile.get("trust_p", 0.74)))
    tt = float(private_context.get("trust_t", profile.get("trust_t", 0.80)))

    habit = str(private_context.get("habit", "")).strip()
    if not habit:
        last_act = private_context.get("last_action")
        nei_note = private_context.get("peer_report", "")
        parts = []
        if last_act:
            parts.append(f"Last visit choice: {last_act}.")
        if nei_note:
            parts.append(str(nei_note))
        habit = " ".join(parts) if parts else "Routine history."

    prompt = _MED_JEV_CARE_TEMPLATE.format(
        month=month,
        day=day,
        news=news,
        cov=cov,
        p_cop=p_cop,
        p_rel=p_rel,
        t_cop=t_cop,
        occ=occ,
        opt_str=opt_str,
        agent_id=agent_id,
        age=age,
        inc_q=inc_q,
        hpti_label=hpti_label,
        inc_m=inc_m,
        cash=cash,
        health=health,
        sev=sev,
        tp=tp,
        tt=tt,
        habit=habit,
        letters_str=letters_str,
    )
    return prompt, get_prompt_template_hash("med_jev_care")


def build_med_jev_s2_messages(
    s1_prompt: str,
    s1_probs: Dict[str, float],
    action_anchors: Dict[str, str],
    routing_reason: str,
) -> list[Dict[str, str]]:
    """Build System-2 deliberative chat messages conditioned on the calibrated System-1 prior."""
    prior_str = ", ".join(
        f"{letter}={act}: {s1_probs.get(act, 0.0) * 100:.1f}%"
        for letter, act in sorted(action_anchors.items())
    )
    user_content = (
        f"{s1_prompt}\n\n"
        f"[System-1 Calibrated Routine Prior]: {prior_str}\n"
        f"[System-2 Escalation Trigger]: {routing_reason}\n"
        "Considering both the calibrated routine prior and the specific policy/financial/peer context above, "
        'respond with JSON: {"reasoning": "<1-2 concise sentences>", "choice": "<A|B|C>"}.'
    )
    return [
        {"role": "system", "content": _MED_JEV_S2_SYSTEM},
        {"role": "user", "content": user_content},
    ]


def build_canonical_prompt(
    profile: Dict[str, Any],
    global_context: Any,
    private_context: Dict[str, Any],
    intervention: Optional[Dict[str, Any]],
    action_anchors: Dict[str, str],
) -> Tuple[str, str]:
    """Render deterministic prompt text and return (prompt, template_hash)."""
    if is_med_jev_domain(profile, global_context, action_anchors):
        return build_med_jev_care_prompt(
            profile=profile,
            global_context=global_context,
            private_context=private_context,
            intervention=intervention,
            action_anchors=action_anchors,
        )
    if is_info_cascade_domain(profile, global_context, action_anchors):
        return build_info_cascade_prompt(
            profile=profile,
            global_context=global_context,
            private_context=private_context,
            intervention=intervention,
            action_anchors=action_anchors,
        )
    if is_fin_market_domain(profile, global_context, action_anchors):
        return build_fin_market_prompt(
            profile=profile,
            global_context=global_context,
            private_context=private_context,
            intervention=intervention,
            action_anchors=action_anchors,
        )

    if isinstance(global_context, str):
        global_str = global_context.strip()
    else:
        global_str = json.dumps(global_context, sort_keys=True, ensure_ascii=False)

    profile_str = json.dumps(profile, sort_keys=True, ensure_ascii=False)
    private_str = json.dumps(private_context, sort_keys=True, ensure_ascii=False)
    intervention_str = (
        "None"
        if intervention is None
        else json.dumps(intervention, sort_keys=True, ensure_ascii=False)
    )
    options_lines = [f"{letter}: {action}" for letter, action in sorted(action_anchors.items())]
    options_block = "\n".join(options_lines)

    prompt = _GENERIC_TEMPLATE.format(
        global_context=global_str,
        profile_json=profile_str,
        private_context_json=private_str,
        intervention_json=intervention_str,
        options_block=options_block,
    )
    return prompt, get_prompt_template_hash("generic")
