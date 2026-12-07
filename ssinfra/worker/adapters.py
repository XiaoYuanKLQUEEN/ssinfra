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
from ssinfra.protocol.prompt_canonical import build_canonical_prompt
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
        req = urlrequest.Request(url, data=data, headers=headers, method="POST")
        try:
            with urlrequest.urlopen(req, timeout=self.timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urlerror.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Inference endpoint HTTP {exc.code}: {detail}") from exc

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
                            "temperature": 1.0,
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
                            "temperature": 1.0,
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
    ) -> None:
        self.latency_per_agent_ms = latency_per_agent_ms
        self.drift_bias = drift_bias
        self.noise_std = noise_std
        self.prob_mode = prob_mode
        self.max_requests = max_requests
        self._rng = random.Random(seed)
        self._req_count = 0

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
