"""Inference adapters unifying Ascend NPU, AMD ROCm, NVIDIA CUDA, API Tokens, and local Mock testing."""

from __future__ import annotations

import json
import math
import random
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib import error as urlerror
from urllib import request as urlrequest

from ssinfra.coordinator.scheduler import reference_baseline_probs
from ssinfra.protocol.prompt_canonical import (
    build_canonical_prompt,
    is_fin_market_domain,
    is_info_cascade_domain,
    is_med_jev_domain,
)
from ssinfra.protocol.schemas import normalize_probs
from ssinfra.worker.prob_extractor import (
    extract_probs_from_samples,
    extract_probs_from_top_logprobs,
)


class BudgetExhaustedError(RuntimeError):
    """Raised when a volunteer API contributor's max_requests quota is reached."""


class DecisionAdapter:
    """Base contract mapping (profile, global_ctx, priv_ctx, intervention) -> ActionDistribution."""

    def predict_distribution(
        self,
        profile: Dict[str, Any],
        global_context: Any,
        private_context: Dict[str, Any],
        intervention: Optional[Dict[str, Any]],
        action_anchors: Dict[str, str],
    ) -> Tuple[Dict[str, float], str, bool, Dict[str, str]]:
        """Return (action_probs, prob_mode_used, fallback_flag, anchor_tokens_diag)."""
        raise NotImplementedError


class OpenAICompatAdapter(DecisionAdapter):
    """Universal adapter for vLLM, vLLM-Ascend, MindIE, vLLM-ROCm, llama.cpp, Ollama & commercial APIs."""

    def __init__(
        self,
        endpoint: str,
        model_name: str,
        api_key: str = "EMPTY",
        use_chat_api: bool = False,
        top_logprobs: int = 20,
        mc_samples: int = 5,
        rpm_limit: Optional[int] = None,
        max_requests: Optional[int] = None,
        timeout_sec: float = 30.0,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.use_chat_api = use_chat_api
        self.top_logprobs = top_logprobs
        self.mc_samples = mc_samples
        self.rpm_limit = rpm_limit
        self.max_requests = max_requests
        self.timeout_sec = timeout_sec

        self._lock = threading.Lock()
        self._req_count = 0
        self._last_req_ts = 0.0

    def _acquire_rate_limit(self) -> None:
        with self._lock:
            if self.max_requests is not None and self._req_count >= self.max_requests:
                raise BudgetExhaustedError(
                    f"Reached volunteer contribution cap: max_requests={self.max_requests}"
                )
            if self.rpm_limit and self.rpm_limit > 0:
                min_interval = 60.0 / float(self.rpm_limit)
                elapsed = time.time() - self._last_req_ts
                if elapsed < min_interval:
                    time.sleep(min_interval - elapsed)
            self._last_req_ts = time.time()
            self._req_count += 1

    def _post_json(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        self._acquire_rate_limit()
        url = f"{self.endpoint}{path}"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            req = urlrequest.Request(url, data=data, headers=headers, method="POST")
            try:
                with urlrequest.urlopen(req, timeout=self.timeout_sec) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urlerror.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                if exc.code >= 500 and attempt < 2:
                    last_exc = RuntimeError(f"Inference endpoint HTTP {exc.code}: {detail}")
                    time.sleep(0.3 * (attempt + 1))
                    continue
                raise RuntimeError(f"Inference endpoint HTTP {exc.code}: {detail}") from exc
            except Exception as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.3 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"Inference request failed after retries: {last_exc}")

    def predict_distribution(
        self,
        profile: Dict[str, Any],
        global_context: Any,
        private_context: Dict[str, Any],
        intervention: Optional[Dict[str, Any]],
        action_anchors: Dict[str, str],
    ) -> Tuple[Dict[str, float], str, bool, Dict[str, str]]:
        prompt, _ = build_canonical_prompt(
            profile=profile,
            global_context=global_context,
            private_context=private_context,
            intervention=intervention,
            action_anchors=action_anchors,
        )

        # Try Tier 1/2 (logprobs) first
        if self.top_logprobs > 0:
            try:
                if self.use_chat_api:
                    res = self._post_json(
                        "/chat/completions",
                        {
                            "model": self.model_name,
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": 1,
                            "temperature": 0.0,
                            "logprobs": True,
                            "top_logprobs": self.top_logprobs,
                        },
                    )
                    choice = res["choices"][0]
                    lp_content = (choice.get("logprobs") or {}).get("content") or []
                    if lp_content and lp_content[0].get("top_logprobs"):
                        lp_map = {
                            item["token"]: float(item["logprob"])
                            for item in lp_content[0]["top_logprobs"]
                        }
                        probs, fb, matched = extract_probs_from_top_logprobs(lp_map, action_anchors)
                        return probs, "topk_logprobs", fb, matched
                else:
                    res = self._post_json(
                        "/completions",
                        {
                            "model": self.model_name,
                            "prompt": prompt,
                            "max_tokens": 1,
                            "temperature": 0.0,
                            "logprobs": self.top_logprobs,
                        },
                    )
                    choice = res["choices"][0]
                    top_list = (choice.get("logprobs") or {}).get("top_logprobs") or []
                    if top_list and isinstance(top_list[0], dict):
                        probs, fb, matched = extract_probs_from_top_logprobs(top_list[0], action_anchors)
                        return probs, "topk_logprobs", fb, matched
            except Exception:
                # Fall through gracefully to Tier 3 Monte Carlo sampling
                pass

        # Tier 3: K-sample empirical distribution for black-box APIs
        samples: List[str] = []
        for _ in range(self.mc_samples):
            if self.use_chat_api:
                res = self._post_json(
                    "/chat/completions",
                    {
                        "model": self.model_name,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 2,
                        "temperature": 1.0,
                    },
                )
                samples.append(res["choices"][0]["message"]["content"])
            else:
                res = self._post_json(
                    "/completions",
                    {
                        "model": self.model_name,
                        "prompt": prompt,
                        "max_tokens": 2,
                        "temperature": 1.0,
                    },
                )
                samples.append(res["choices"][0]["text"])
        probs, fb = extract_probs_from_samples(samples, action_anchors)
        return probs, f"mc_sampling_k{self.mc_samples}", fb, {}


class SystemOneAdapter(DecisionAdapter):
    """Native POST /v1/systemone adapter (compatible with Laya-Serve & TypeSafe Jev cloud).

    Supports comma-separated multi-replica base URLs with random replica selection and
    503/connect failover within a single monotonic deadline, mirroring MAS_Engine_Microservice's
    `SystemOneClient`.
    """

    def __init__(
        self,
        base_urls: str,
        model_name: str = "multilingual",
        api_key: Optional[str] = None,
        timeout_sec: float = 30.0,
        controls: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.urls = [u.strip().rstrip("/") + "/v1/systemone" for u in base_urls.split(",") if u.strip()]
        if not self.urls:
            raise ValueError("SystemOneAdapter requires at least one base URL")
        self.model_name = model_name
        self.api_key = api_key
        self.timeout_sec = timeout_sec
        self.controls = dict(controls or {})

    def predict_distribution(
        self,
        profile: Dict[str, Any],
        global_context: Any,
        private_context: Dict[str, Any],
        intervention: Optional[Dict[str, Any]],
        action_anchors: Dict[str, str],
    ) -> Tuple[Dict[str, float], str, bool, Dict[str, str]]:
        prompt, _ = build_canonical_prompt(
            profile=profile,
            global_context=global_context,
            private_context=private_context,
            intervention=intervention,
            action_anchors=action_anchors,
        )
        action_space = [action_anchors[k] for k in sorted(action_anchors.keys())]
        criteria = {act: f"Choose {act}" for act in action_space}
        body: Dict[str, Any] = {
            "model": self.model_name,
            "state": prompt,
            "questions": {
                "answer": {
                    "type": "choice",
                    "instructions": "Return the calibrated probability distribution over options.",
                    "criteria": criteria,
                }
            },
        }
        body.update(self.controls)
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key and self.api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {self.api_key}"

        candidates = list(self.urls)
        random.shuffle(candidates)
        deadline = time.monotonic() + self.timeout_sec
        last_exc: Optional[Exception] = None
        for url in candidates[:2]:
            rem = deadline - time.monotonic()
            if rem <= 0.1:
                break
            req = urlrequest.Request(url, data=data, headers=headers, method="POST")
            try:
                with urlrequest.urlopen(req, timeout=rem) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                ans = (res.get("answers") or {}).get("answer") or {}
                raw_probs = ans.get("probabilities") or {}
                probs = normalize_probs({act: float(raw_probs.get(act, 0.0)) for act in action_space}, action_space)
                matched = {letter: letter for letter in action_anchors.keys()}
                return probs, "systemone_native", False, matched
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(f"SystemOneAdapter failed across replicas: {last_exc}")


_S2MAS_OPTION_DESCRIPTIONS: Dict[str, str] = {
    # Healthcare tiered care
    "self_care": "Stay home and manage symptoms with self-care or over-the-counter medicine (lowest cost).",
    "primary_clinic": "Visit a local community primary healthcare clinic (moderate copay, accessible care).",
    "tertiary_hospital": "Visit a major tertiary hospital (highest clinical capability, highest copay and wait).",
    # Information cascade
    "verify_debunk": "Verify the claim against official sources and share a fact-check or debunk.",
    "forward_rumor": "Forward and amplify the alarming unverified rumor to social contacts.",
    "ignore_silent": "Stay silent, ignore the rumor, and take no social sharing action.",
    # Macro-financial bank run
    "hold_deposit": "Keep deposits safely inside the bank and wait calmly without withdrawing.",
    "withdraw_run": "Immediately withdraw bank deposits into cash to avoid bank-run or insolvency loss.",
    "invest_consume": "Deploy funds into investment assets or discretionary household consumption.",
}


def build_s2mas_row(
    profile: Dict[str, Any],
    global_context: Any,
    private_context: Dict[str, Any],
    intervention: Optional[Dict[str, Any]],
    action_anchors: Dict[str, str],
    qid: str = "decision",
) -> Dict[str, Any]:
    """Translate ssinfra agent context into S²-MAS YN-9b's native (state, question, candidate_ids) row."""
    g = global_context if isinstance(global_context, dict) else {"context": str(global_context)}
    candidate_ids = sorted(action_anchors.keys())

    if is_med_jev_domain(profile, global_context, action_anchors):
        news = str(g.get("public_news", "Routine medical supply and public insurance reimbursement remain steady."))
        if intervention and isinstance(intervention, dict) and intervention.get("message"):
            iv_msg = str(intervention["message"]).strip()
            if iv_msg and iv_msg not in news:
                news = iv_msg
        cov = str(profile.get("cov_str", "URRBMI-Resident"))
        is_unins = ("UNINSURED" in cov) or ("WAITING" in cov)
        p_cop = int(round(165.0 if is_unins else float(g.get("primary_copay_rmb", 46.0))))
        t_cop = int(round(520.0 if is_unins else float(g.get("tertiary_copay_rmb", 277.0))))
        habit = str(private_context.get("habit", "")).strip() or f"Last visit choice: {private_context.get('last_action', 'Routine history')}."
        state: Dict[str, Any] = {
            "month": int(g.get("month", 6)),
            "day": int(g.get("day", 12)),
            "public_news": news,
            "coverage": cov,
            "primary_copay_rmb": p_cop,
            "primary_reliability": round(float(private_context.get("primary_reliability", g.get("primary_reliability", 0.92))), 2),
            "tertiary_copay_rmb": t_cop,
            "tertiary_occupancy": round(float(g.get("tertiary_occupancy", 0.80)), 2),
            "resident_id": str(profile.get("agent_id", private_context.get("agent_id", "R00001"))),
            "age": int(round(float(profile.get("age", 48)))),
            "income_quintile": int(profile.get("inc_q", 2)),
            "profile_type": str(profile.get("hpti_label", "HPTI-CTRI")),
            "monthly_income_rmb": int(round(float(profile.get("monthly_inc", 2600)))),
            "cash_rmb": int(round(float(profile.get("cash", 4500)))),
            "health_score": round(float(profile.get("health", 0.76)), 2),
            "symptom_severity_1_to_3": int(private_context.get("severity", profile.get("base_severity", 1))),
            "trust_primary_clinic": round(float(private_context.get("trust_p", profile.get("trust_p", 0.74))), 2),
            "trust_tertiary_hospital": round(float(private_context.get("trust_t", profile.get("trust_t", 0.80))), 2),
            "habit": habit,
        }
        instructions = "Choose the healthcare care option this resident will take for their current illness episode."
    elif is_info_cascade_domain(profile, global_context, action_anchors):
        news = str(g.get("public_news", "Unverified rumors are circulating in online community chats."))
        if intervention and isinstance(intervention, dict) and intervention.get("message"):
            iv_msg = str(intervention["message"]).strip()
            if iv_msg and iv_msg not in news:
                news = iv_msg
        habit = str(private_context.get("habit", "")).strip() or f"Last action: {private_context.get('last_action', 'ignore_silent')}."
        state = {
            "step": int(g.get("step", private_context.get("step", 1))),
            "public_bulletin": news,
            "network_panic_index": round(float(g.get("public_panic_index", 0.40)), 2),
            "neighbor_rumor_share": round(float(private_context.get("neighbor_rumor_ratio", 0.25)), 2),
            "neighbor_debunk_share": round(float(private_context.get("neighbor_debunk_ratio", 0.25)), 2),
            "citizen_id": str(profile.get("agent_id", private_context.get("agent_id", "U00001"))),
            "social_circle": str(profile.get("circle", "urban_whitecollar")),
            "role": str(profile.get("role", "Citizen")),
            "media_literacy": round(float(profile.get("media_literacy", 0.55)), 2),
            "trust_official_sources": round(float(profile.get("trust_official", 0.55)), 2),
            "panic_susceptibility": round(float(profile.get("panic_susceptibility", 0.45)), 2),
            "social_activity": round(float(profile.get("social_activity", 0.60)), 2),
            "habit": habit,
        }
        instructions = "Choose how this citizen will respond to the circulating public bulletin and social network messages."
    elif is_fin_market_domain(profile, global_context, action_anchors):
        news = str(g.get("public_news", "Regional banks and household credit markets are operating normally."))
        if intervention and isinstance(intervention, dict) and intervention.get("message"):
            iv_msg = str(intervention["message"]).strip()
            if iv_msg and iv_msg not in news:
                news = iv_msg
        habit = str(private_context.get("habit", "")).strip() or f"Last action: {private_context.get('last_action', 'hold_deposit')}."
        state = {
            "step": int(g.get("step", private_context.get("step", 1))),
            "market_bulletin": news,
            "bank_reserve_ratio": round(float(g.get("bank_reserve_ratio", 0.25)), 2),
            "liquidity_stress_index": round(float(g.get("liquidity_stress_index", 0.30)), 2),
            "policy_rate_pct": round(float(g.get("policy_rate_pct", 2.65)), 2),
            "peer_withdrawal_share": round(float(private_context.get("neighbor_run_ratio", 0.15)), 2),
            "peer_invest_share": round(float(private_context.get("neighbor_invest_ratio", 0.25)), 2),
            "depositor_id": str(profile.get("agent_id", private_context.get("agent_id", "F00001"))),
            "household_cohort": str(profile.get("cohort", "middle_household")),
            "role": str(profile.get("role", "Depositor")),
            "bank_deposit_rmb": int(round(float(profile.get("deposit_rmb", 120000)))),
            "risk_appetite": round(float(profile.get("risk_appetite", 0.45)), 2),
            "bank_trust": round(float(profile.get("bank_trust", 0.60)), 2),
            "leverage_ratio": round(float(profile.get("leverage_ratio", 0.25)), 2),
            "habit": habit,
        }
        instructions = "Choose the financial action this depositor household will take with their bank deposit today."
    else:
        state = {
            "global_context": g,
            "profile": profile,
            "private_context": private_context,
            "intervention": intervention,
        }
        instructions = "Choose the single best action option for this respondent."

    criteria = {}
    for letter in candidate_ids:
        act = action_anchors[letter]
        desc = _S2MAS_OPTION_DESCRIPTIONS.get(act, f"Select action {act}.")
        criteria[letter] = f"{act}: {desc}"

    return {
        "qid": qid,
        "state": state,
        "question": {
            "instructions": instructions,
            "criteria": criteria,
        },
        "candidate_ids": candidate_ids,
    }


class S2MASDecisionAdapter(DecisionAdapter):
    """Adapter for S²-MAS YN-9b serving pods (supports Fast-Only & Dual-Process System 1.5 Fast+Slow)."""

    def __init__(
        self,
        endpoint: str,
        model_name: str = "s2mas-yn-9b",
        row_batch_size: int = 16,
        candidate_batch_size: int = 48,
        timeout_sec: float = 180.0,
        enable_sys15: bool = False,
    ) -> None:
        ep = endpoint.rstrip("/")
        if ep.endswith("/v1"):
            ep = ep[:-3]
        self.endpoint = ep
        self.model_name = model_name
        self.row_batch_size = row_batch_size
        self.candidate_batch_size = candidate_batch_size
        self.timeout_sec = timeout_sec
        self.enable_sys15 = enable_sys15
        self._habituation: Dict[Tuple[str, str], int] = {}
        self.sys15_stats: Dict[str, int] = {"total_calls": 0, "slow_calls": 0, "novel_shock_slow": 0, "entropy_slow": 0}

    def _build_sys15_meta(
        self,
        profile: Dict[str, Any],
        global_context: Any,
        intervention: Optional[Dict[str, Any]],
        track_habituation: bool = True,
    ) -> Dict[str, Any]:
        circle = str(profile.get("circle") or profile.get("segment") or "").strip()
        is_novel = False
        habit_cnt = 0
        if intervention:
            iv_key = str(intervention.get("type") or intervention.get("message") or "shock")[:64]
            aid = str(profile.get("agent_id") or "anon")
            hk = (aid, iv_key)
            habit_cnt = self._habituation.get(hk, 0)
            is_novel = True
            if track_habituation:
                self._habituation[hk] = habit_cnt + 1
        elif isinstance(global_context, dict):
            # Also detect breaking alerts in global context when no explicit intervention dict is passed
            news = str(global_context.get("public_news") or "").lower()
            if any(w in news for w in ("urgent", "crisis", "stockout", "fact-check", "debunk", "backstop", "bank run")):
                is_novel = True
        return {
            "enable_slow": True,
            "circle": circle,
            "is_novel_shock": is_novel,
            "habituation_count": habit_cnt,
        }

    def _record_sys15(self, pred: Dict[str, Any]) -> None:
        self.sys15_stats["total_calls"] += 1
        if pred.get("used_slow"):
            self.sys15_stats["slow_calls"] += 1
            r = pred.get("slow_reason", "")
            if r == "novel_shock":
                self.sys15_stats["novel_shock_slow"] += 1
            elif r == "high_entropy":
                self.sys15_stats["entropy_slow"] += 1

    def _post_json(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.endpoint}{path}"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            req = urlrequest.Request(url, data=data, headers=headers, method="POST")
            try:
                with urlrequest.urlopen(req, timeout=self.timeout_sec) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except Exception as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.3 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"S2MASDecisionAdapter request failed: {last_exc}")

    @staticmethod
    def _pred_to_probs(
        pred: Dict[str, Any],
        action_anchors: Dict[str, str],
    ) -> Tuple[Dict[str, float], str, bool, Dict[str, str]]:
        cids = pred.get("candidate_ids") or sorted(action_anchors.keys())
        raw_p = pred.get("probabilities") or []
        action_space = [action_anchors[k] for k in sorted(action_anchors.keys())]
        raw_map = {action_anchors[cid]: float(p) for cid, p in zip(cids, raw_p) if cid in action_anchors}
        probs = normalize_probs(raw_map, action_space)
        matched = {k: k for k in action_anchors.keys()}
        return probs, "s2mas_decision_head", False, matched

    def predict_distribution(
        self,
        profile: Dict[str, Any],
        global_context: Any,
        private_context: Dict[str, Any],
        intervention: Optional[Dict[str, Any]],
        action_anchors: Dict[str, str],
    ) -> Tuple[Dict[str, float], str, bool, Dict[str, str]]:
        row = build_s2mas_row(
            profile=profile,
            global_context=global_context,
            private_context=private_context,
            intervention=intervention,
            action_anchors=action_anchors,
            qid=str(profile.get("agent_id", "single")),
        )
        if self.enable_sys15:
            # Single-item calls are typically canary/axiom probes -> do not mutate habituation state
            meta = self._build_sys15_meta(profile, global_context, intervention, track_habituation=False)
            pred = self._post_json(
                "/v1/s2mas/predict_sys15",
                {"row": row, "sys15_meta": meta, "candidate_batch_size": self.candidate_batch_size},
            )
            self._record_sys15(pred)
            probs, _, fb, matched = self._pred_to_probs(pred, action_anchors)
            mode = "s2mas_sys15_slow" if pred.get("used_slow") else "s2mas_sys15_fast"
            return probs, mode, fb, matched
        pred = self._post_json(
            "/v1/s2mas/predict",
            {"row": row, "candidate_batch_size": self.candidate_batch_size},
        )
        return self._pred_to_probs(pred, action_anchors)

    def predict_distribution_batch(
        self,
        items: List[Tuple[Dict[str, Any], Any, Dict[str, Any], Optional[Dict[str, Any]], Dict[str, str]]],
    ) -> List[Tuple[Dict[str, float], str, bool, Dict[str, str]]]:
        if not items:
            return []
        rows = [
            build_s2mas_row(
                profile=prof,
                global_context=gctx,
                private_context=priv,
                intervention=iv,
                action_anchors=anchors,
                qid=str(prof.get("agent_id", f"row_{idx}")),
            )
            for idx, (prof, gctx, priv, iv, anchors) in enumerate(items)
        ]
        if self.enable_sys15:
            metas = [
                self._build_sys15_meta(prof, gctx, iv, track_habituation=True)
                for (prof, gctx, priv, iv, anchors) in items
            ]
            res = self._post_json(
                "/v1/s2mas/predict_batch_sys15",
                {
                    "rows": rows,
                    "sys15_metas": metas,
                    "row_batch_size": self.row_batch_size,
                    "candidate_batch_size": self.candidate_batch_size,
                },
            )
            preds = res.get("predictions") or []
            if len(preds) != len(items):
                raise RuntimeError(f"S2MAS sys15 batch size mismatch: expected {len(items)}, got {len(preds)}")
            out = []
            for i, pred in enumerate(preds):
                self._record_sys15(pred)
                probs, _, fb, matched = self._pred_to_probs(pred, items[i][4])
                mode = "s2mas_sys15_slow" if pred.get("used_slow") else "s2mas_sys15_fast"
                out.append((probs, mode, fb, matched))
            return out
        res = self._post_json(
            "/v1/s2mas/predict_batch",
            {
                "rows": rows,
                "row_batch_size": self.row_batch_size,
                "candidate_batch_size": self.candidate_batch_size,
            },
        )
        preds = res.get("predictions") or []
        if len(preds) != len(items):
            raise RuntimeError(f"S2MAS batch size mismatch: expected {len(items)}, got {len(preds)}")
        return [self._pred_to_probs(pred, items[i][4]) for i, pred in enumerate(preds)]


class MockHeteroAdapter(DecisionAdapter):
    """Simulated heterogeneous accelerator adapter for local PoC, CheckList & fault-injection testing.

    Allows simulating:
    - Fast Ascend 910B / NVIDIA 4090 (low latency, tiny FP16/BF16 numerical noise)
    - Quantized AMD card (medium latency, minor quantization drift -> Grade B)
    - Slow commercial API (high latency, Tier-3 MC sampling noise)
    - Misconfigured card (forgot JEFF LoRA -> large drift -> auto-REJECTED by canary!)
    """

    def __init__(
        self,
        latency_per_agent_ms: float = 5.0,
        drift_bias: float = 0.0,
        noise_std: float = 0.0,
        prob_mode: str = "guided_logprobs",
        max_requests: Optional[int] = None,
        seed: int = 123,
        simulate_dual_system: bool = False,
    ) -> None:
        self.latency_per_agent_ms = latency_per_agent_ms
        self.drift_bias = drift_bias
        self.noise_std = noise_std
        self.prob_mode = prob_mode
        self.max_requests = max_requests
        self.simulate_dual_system = bool(simulate_dual_system)
        self.supports_trace = bool(simulate_dual_system)
        self._rng = random.Random(seed)
        self._req_count = 0

    def predict_with_trace(
        self,
        profile: Dict[str, Any],
        global_context: Any,
        private_context: Dict[str, Any],
        intervention: Optional[Dict[str, Any]],
        action_anchors: Dict[str, str],
        allow_s2: bool = True,
    ) -> Tuple[Dict[str, float], str, bool, Dict[str, str], Dict[str, Any]]:
        probs, mode_used, fb, matched = self.predict_distribution(
            profile=profile,
            global_context=global_context,
            private_context=private_context,
            intervention=intervention,
            action_anchors=action_anchors,
        )
        # Calibrated top-2 probability margin gating for realistic System 1.5 -> System 2 escalation (~15-22%)
        vals = sorted(probs.values(), reverse=True)
        margin = (vals[0] - vals[1]) if len(vals) >= 2 else 1.0
        k = max(2, len(probs))
        ent = -sum(p * math.log(max(p, 1e-12)) for p in probs.values()) / math.log(k)
        tier = str((profile or {}).get("tier") or "")
        has_shock = bool(intervention)
        escalated = bool(allow_s2 and (tier == "tier2_slow" or margin < 0.028 or (has_shock and margin < 0.095)))
        meta = {
            "escalated_s2": escalated,
            "habituated_s1": not escalated,
            "s1_s2_jsd": round(0.018 + 0.03 * max(0.0, ent - 0.5), 5) if escalated else 0.0,
            "norm_entropy": round(ent, 4),
            "telemetry_source": "sandbox_dual_system",
        }
        return probs, mode_used, fb, matched, meta

    def predict_distribution(
        self,
        profile: Dict[str, Any],
        global_context: Any,
        private_context: Dict[str, Any],
        intervention: Optional[Dict[str, Any]],
        action_anchors: Dict[str, str],
    ) -> Tuple[Dict[str, float], str, bool, Dict[str, str]]:
        if self.max_requests is not None and self._req_count >= self.max_requests:
            raise BudgetExhaustedError(f"Mock adapter hit max_requests={self.max_requests}")
        self._req_count += 1

        if self.latency_per_agent_ms > 0:
            time.sleep(self.latency_per_agent_ms / 1000.0)

        action_space = [action_anchors[k] for k in sorted(action_anchors.keys())]
        base = reference_baseline_probs(
            {
                "profile": profile,
                "global_context": global_context,
                "private_context": private_context,
                "intervention": intervention,
            },
            action_space,
        )

        # Apply simulated hardware quantization drift or misconfiguration bias in logit space
        if self.drift_bias != 0.0 or self.noise_std > 0.0:
            logits = {}
            for idx, act in enumerate(action_space):
                lp = math.log(max(base[act], 1e-9))
                if idx == 0:
                    lp -= self.drift_bias
                elif idx == len(action_space) - 1:
                    lp += self.drift_bias
                if self.noise_std > 0.0:
                    lp += self._rng.gauss(0.0, self.noise_std)
                logits[act] = lp
            m = max(logits.values())
            probs = normalize_probs({a: math.exp(v - m) for a, v in logits.items()}, action_space)
        else:
            probs = base

        matched = {letter: letter for letter in action_anchors.keys()}
        return probs, self.prob_mode, False, matched
