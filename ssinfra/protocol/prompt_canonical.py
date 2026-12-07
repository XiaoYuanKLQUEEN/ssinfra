"""Canonical prompt construction with Prefix-Cache-friendly layout and Single-Token Action Anchoring.

Putting global_context at the front maximizes Automatic Prefix Caching (APC) on
vLLM, vLLM-Ascend, MindIE, and vLLM-ROCm when a worker processes a micro-shard.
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

CANONICAL_TEMPLATE_VERSION = "ssinfra-jeff-prompt-v0.2"

_TEMPLATE_BODY = """[SYSTEM]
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


def get_prompt_template_hash() -> str:
    return sha256_bytes(f"{CANONICAL_TEMPLATE_VERSION}\n{_TEMPLATE_BODY}".encode("utf-8"))


def build_canonical_prompt(
    profile: Dict[str, Any],
    global_context: Any,
    private_context: Dict[str, Any],
    intervention: Optional[Dict[str, Any]],
    action_anchors: Dict[str, str],
) -> Tuple[str, str]:
    """Render deterministic prompt text and return (prompt, template_hash)."""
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

    prompt = _TEMPLATE_BODY.format(
        global_context=global_str,
        profile_json=profile_str,
        private_context_json=private_str,
        intervention_json=intervention_str,
        options_block=options_block,
    )
    return prompt, get_prompt_template_hash()
