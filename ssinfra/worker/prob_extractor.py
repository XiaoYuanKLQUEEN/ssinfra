"""3-Tier Probability Distribution Extraction for Open-Source Fine-Tuned LLMs & APIs.

Tier 1 (guided_logprobs): Exact candidate anchor logprobs from vLLM / vLLM-Ascend / MindIE / vLLM-ROCm.
Tier 2 (topk_logprobs)  : Top-K logprobs from OpenAI-compatible APIs with smooth floor for unseen anchors.
Tier 3 (mc_sampling)    : K-sample Monte Carlo empirical frequency with Laplace smoothing (black-box APIs).
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from ssinfra.protocol.schemas import normalize_probs


def extract_probs_from_top_logprobs(
    top_logprobs: Dict[str, float],
    action_anchors: Dict[str, str],
) -> Tuple[Dict[str, float], bool, Dict[str, str]]:
    """Extract normalized action distribution from a token->logprob map.

    Returns:
        (action_probs, fallback_flag, matched_anchor_tokens)
    """
    action_space = [action_anchors[k] for k in sorted(action_anchors.keys())]
    if not top_logprobs:
        uniform = 1.0 / max(len(action_space), 1)
        return {act: uniform for act in action_space}, True, {}

    min_lp = min(top_logprobs.values())
    smooth_floor = min_lp - 1.0

    matched_lp: Dict[str, float] = {}
    matched_tokens: Dict[str, str] = {}
    hits = 0

    for letter, action in sorted(action_anchors.items()):
        # Prefer exact token match; fall back to stripped match while recording exact string for diagnosis
        if letter in top_logprobs:
            matched_lp[action] = float(top_logprobs[letter])
            matched_tokens[letter] = letter
            hits += 1
        else:
            best_tok = None
            best_val = None
            for tok, lp in top_logprobs.items():
                if tok.strip().upper() == letter.upper():
                    if best_val is None or float(lp) > best_val:
                        best_val = float(lp)
                        best_tok = tok
            if best_tok is not None and best_val is not None:
                matched_lp[action] = best_val
                matched_tokens[letter] = best_tok
                hits += 1
            else:
                matched_lp[action] = smooth_floor

    max_lp = max(matched_lp.values())
    raw_weights = {act: math.exp(lp - max_lp) for act, lp in matched_lp.items()}
    probs = normalize_probs(raw_weights, action_space)
    fallback_flag = hits < min(2, len(action_space))
    return probs, fallback_flag, matched_tokens


def extract_probs_from_samples(
    sampled_outputs: Sequence[str],
    action_anchors: Dict[str, str],
    alpha: float = 0.25,
) -> Tuple[Dict[str, float], bool]:
    """Tier 3 Monte Carlo empirical probability estimation with Laplace smoothing."""
    action_space = [action_anchors[k] for k in sorted(action_anchors.keys())]
    counts: Dict[str, float] = {act: alpha for act in action_space}
    valid_hits = 0

    for text in sampled_outputs:
        cleaned = (text or "").strip().upper()
        if not cleaned:
            continue
        first_char = cleaned[0]
        if first_char in action_anchors:
            counts[action_anchors[first_char]] += 1.0
            valid_hits += 1
        else:
            for act in action_space:
                if act.upper() in cleaned:
                    counts[act] += 1.0
                    valid_hits += 1
                    break

    probs = normalize_probs(counts, action_space)
    return probs, (valid_hits == 0)
