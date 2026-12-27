"""DDD Microservice Gateway aligning ssinfra with MAS_Engine_Microservice (Genese Engine).

Implements the exact bounded-context wire contracts from ADR-005, brain_batch.proto, and
feat/jev-decision-policy:
  1. POST /v1/systemone
     Drop-in Jev / Laya-Serve gateway compatible with MAS_Engine_Microservice's
     `SystemOneClient` & `DecisionModelPolicy`. Routes one-shot choice questions across
     registered heterogeneous GPU/NPU replicas (SGLang / vLLM / vLLM-Ascend / MindIE / Laya)
     with Grade-A health filtering, replica failover, monotonic deadlines, and zero silent
     fallbacks.
  2. POST /v2/brain/sync_definitions & POST /v2/brain/sync_profiles
     Digest-addressed reference registry mirroring `SyncDecisionDefinitions` and
     `SyncAgentProfiles` in `brain_batch.proto`.
  3. POST /v2/brain/decide_batch
     DTO-only partitioned decision endpoint mirroring `DecideBatch` in `brain_batch.proto`:
     accepts `shared_environment` once per partition + per-agent private `PerceptionDTO`,
     executes concurrently across heterogeneous replicas, and emits `ActionIntent` records
     with explicit `status="ok"|"error"` (never silently substituting `wait`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
import random
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple
from urllib import error as urlerror
from urllib import request as urlrequest

from ssinfra.protocol.schemas import normalize_probs, sha256_json
from ssinfra.worker.prob_extractor import extract_probs_from_top_logprobs

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
RAW_RESPONSE_MAX_BYTES = 4 * 1024
_MAX_ERROR_CHARS = 300


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _build_systemone_completion_prompt(
    state: str,
    instructions: str,
    criteria: Mapping[str, Any],
) -> Tuple[str, Dict[str, str]]:
    """Render a Jev / SystemOne choice question into a single-token logprob prompt."""
    option_ids = list(criteria.keys())
    if not option_ids or len(option_ids) > len(LETTERS):
        raise ValueError(f"criteria must have 1..{len(LETTERS)} options")

    anchors: Dict[str, str] = {}
    opt_lines: List[str] = []
    for idx, opt_id in enumerate(option_ids):
        letter = LETTERS[idx]
        anchors[letter] = str(opt_id)
        desc = str(criteria[opt_id]).strip()
        opt_lines.append(f"{letter}={opt_id}: {desc}" if desc else f"{letter}={opt_id}")

    letters_list = list(anchors.keys())
    letters_str = (
        ", ".join(letters_list[:-1]) + f", or {letters_list[-1]}"
        if len(letters_list) > 1
        else letters_list[0]
    )
    prompt = (
        f"{state.strip()}\n\n"
        f"Instruction: {instructions.strip()}\n"
        f"Options:\n" + "\n".join(opt_lines) + "\n"
        f"Best single letter ({letters_str}):"
    )
    return prompt, anchors


class ReplicaPoolRouter:
    """Manages registered heterogeneous inference replicas (OpenAI-compat or native SystemOne)
    for serving /v1/systemone and /v2/brain/decide_batch requests with failover & deadlines.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        # replica_id -> {replica_id, endpoint, model, protocol, device, precision, trust_grade, active, calls, errors}
        self._replicas: Dict[str, Dict[str, Any]] = {}
        # Reference registries mirroring brain_reference_registry.py
        self.definitions_registry: Dict[str, Dict[str, Any]] = {}
        self.profiles_registry: Dict[str, Dict[str, Any]] = {}

    def register_replica(
        self,
        replica_id: str,
        endpoint: str,
        model: str,
        protocol: str = "openai_compat",  # openai_compat | systemone | mock
        device: str = "unknown",
        precision: str = "bf16",
        trust_grade: str = "A",
        api_key: str = "EMPTY",
    ) -> Dict[str, Any]:
        with self._lock:
            rec = {
                "replica_id": replica_id,
                "endpoint": endpoint.rstrip("/"),
                "model": model,
                "protocol": protocol,
                "device": device,
                "precision": precision,
                "trust_grade": trust_grade,
                "api_key": api_key,
                "active": trust_grade in ("A", "B"),
                "calls": 0,
                "errors": 0,
                "last_latency_ms": 0.0,
            }
            self._replicas[replica_id] = rec
            return {k: v for k, v in rec.items() if k != "api_key"}

    def list_replicas(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [{k: v for k, v in r.items() if k != "api_key"} for r in self._replicas.values()]

    def sync_definitions(self, definitions: List[Dict[str, Any]]) -> Dict[str, Any]:
        with self._lock:
            count = 0
            for item in definitions:
                key = str(item.get("digest") or item.get("action_name") or sha256_json(item))
                self.definitions_registry[key] = dict(item)
                count += 1
            return {
                "accepted": True,
                "detail": f"Synchronized {count} action definitions into ssinfra DDD registry.",
                "synchronized_count": count,
            }

    def sync_profiles(self, profiles: List[Dict[str, Any]]) -> Dict[str, Any]:
        with self._lock:
            count = 0
            for item in profiles:
                aid = str(item.get("agent_id", ""))
                prof = item.get("profile", item)
                digest = str(item.get("digest") or sha256_json(prof))
                if aid:
                    self.profiles_registry[aid] = {"agent_id": aid, "digest": digest, "profile": prof}
                self.profiles_registry[digest] = {"agent_id": aid, "digest": digest, "profile": prof}
                count += 1
            return {
                "accepted": True,
                "detail": f"Synchronized {count} agent profiles into ssinfra DDD registry.",
                "synchronized_count": count,
            }

    def _pick_candidates(self, requested_model: Optional[str]) -> List[Dict[str, Any]]:
        with self._lock:
            active = [r for r in self._replicas.values() if r["active"]]
            if requested_model:
                exact = [r for r in active if r["model"] == requested_model]
                if exact:
                    active = exact
            random.shuffle(active)
            # Prefer Grade A ahead of Grade B
            active.sort(key=lambda r: 0 if r["trust_grade"] == "A" else 1)
            return active

    def _call_replica_systemone(
        self,
        replica: Dict[str, Any],
        state: str,
        questions: Mapping[str, Mapping[str, Any]],
        requested_model: Optional[str],
        timeout_sec: float,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        proto = replica["protocol"]
        model_name = requested_model or replica["model"]

        if proto == "mock":
            # Deterministic math mock for local unit tests only
            answers: Dict[str, Any] = {}
            for qid, q in questions.items():
                criteria = q.get("criteria") or {}
                opts = list(criteria.keys())
                digest_int = int(sha256_json([state, qid, opts])[:8], 16)
                raw = {opt: 1.0 + (((digest_int >> (i * 4)) & 0xF) / 4.0) for i, opt in enumerate(opts)}
                probs = normalize_probs(raw, opts)
                best = max(probs.items(), key=lambda kv: kv[1])[0]
                answers[qid] = {
                    "type": "choice",
                    "choice": best,
                    "probabilities": {k: round(v, 6) for k, v in probs.items()},
                    "confidence": round(probs[best], 6),
                }
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "model": model_name,
                "answers": answers,
                "usage": {
                    "replica_id": replica["replica_id"],
                    "device": replica["device"],
                    "precision": replica["precision"],
                    "latency_ms": lat_ms,
                },
            }

        if proto == "systemone":
            url = f"{replica['endpoint']}/v1/systemone"
            body = {"model": model_name, "state": state, "questions": dict(questions)}
            headers = {"Content-Type": "application/json"}
            if replica.get("api_key") and replica["api_key"] != "EMPTY":
                headers["Authorization"] = f"Bearer {replica['api_key']}"
            req = urlrequest.Request(
                url,
                data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urlrequest.urlopen(req, timeout=max(0.5, timeout_sec)) as resp:
                return json.loads(resp.read().decode("utf-8"))

        # Default: OpenAI-compatible SGLang / vLLM / vLLM-Ascend / MindIE serving endpoint
        answers = {}
        total_prompt_tokens = 0
        for qid, q in questions.items():
            qtype = str(q.get("type", "choice"))
            if qtype != "choice":
                raise ValueError(f"Unsupported question type '{qtype}' for '{qid}'")
            criteria = q.get("criteria")
            if not isinstance(criteria, Mapping) or not criteria:
                raise ValueError(f"Question '{qid}' requires non-empty criteria mapping")
            instructions = str(q.get("instructions", "Select the most probable option."))
            prompt, anchors = _build_systemone_completion_prompt(state, instructions, criteria)
            url = f"{replica['endpoint']}/completions"
            body = {
                "model": replica["model"],
                "prompt": prompt,
                "max_tokens": 1,
                "temperature": 0.0,
                "logprobs": 20,
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {replica.get('api_key', 'EMPTY')}",
            }
            req = urlrequest.Request(
                url,
                data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urlrequest.urlopen(req, timeout=max(0.5, timeout_sec)) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            choice_obj = data["choices"][0]
            top_list = (choice_obj.get("logprobs") or {}).get("top_logprobs") or []
            if not top_list or not isinstance(top_list[0], dict):
                raise RuntimeError("Upstream OpenAI endpoint did not return top_logprobs")
            probs, fb, _matched = extract_probs_from_top_logprobs(top_list[0], anchors)
            if fb:
                raise RuntimeError(f"Anchor logprob extraction fallback triggered on replica {replica['replica_id']}")
            best = max(probs.items(), key=lambda kv: kv[1])[0]
            usage_obj = data.get("usage") or {}
            total_prompt_tokens += int(usage_obj.get("prompt_tokens", 0))
            answers[qid] = {
                "type": "choice",
                "choice": best,
                "probabilities": {k: round(v, 6) for k, v in probs.items()},
                "confidence": round(probs[best], 6),
            }

        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "model": replica["model"],
            "answers": answers,
            "usage": {
                "prompt_tokens": total_prompt_tokens,
                "replica_id": replica["replica_id"],
                "device": replica["device"],
                "precision": replica["precision"],
                "latency_ms": lat_ms,
            },
        }

    def handle_systemone(
        self,
        payload: Dict[str, Any],
        timeout_sec: float = 30.0,
    ) -> Tuple[int, Dict[str, Any]]:
        """Execute POST /v1/systemone across heterogeneous replicas with deadline & failover."""
        state = payload.get("state")
        questions = payload.get("questions")
        requested_model = payload.get("model")
        if not isinstance(state, str) or not state.strip():
            return 400, {"error": "invalid_request", "detail": "state must be a non-empty string"}
        if not isinstance(questions, Mapping) or not questions:
            return 400, {"error": "invalid_request", "detail": "questions must be a non-empty mapping"}

        candidates = self._pick_candidates(requested_model)
        if not candidates:
            return 503, {"error": "no_active_replicas", "detail": "No active Grade-A/B inference replicas registered"}

        deadline = time.monotonic() + max(0.5, float(timeout_sec))
        last_err = "unknown error"
        for rep in candidates[:2]:  # Try up to 2 replicas within the same monotonic deadline
            rem = deadline - time.monotonic()
            if rem <= 0.1:
                return 504, {"error": "deadline_exceeded", "detail": "Request deadline expired before replica response"}
            t0 = time.perf_counter()
            try:
                res = self._call_replica_systemone(rep, state, questions, requested_model, timeout_sec=rem)
                with self._lock:
                    rep["calls"] += 1
                    rep["last_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                return 200, res
            except urlerror.HTTPError as exc:
                with self._lock:
                    rep["errors"] += 1
                last_err = f"replica {rep['replica_id']} HTTP {exc.code}"
                if exc.code != 503:
                    break
            except Exception as exc:
                with self._lock:
                    rep["errors"] += 1
                last_err = f"replica {rep['replica_id']}: {type(exc).__name__}: {exc}"

        return 502, {"error": "replica_failed", "detail": last_err[:_MAX_ERROR_CHARS]}

    def handle_decide_batch(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        """Execute POST /v2/brain/decide_batch (Genese Engine BrainDecisionService contract).

        Every per-agent model failure becomes an explicit `status="error"` intent rather than
        silently substituting `wait`, matching MAS_Engine_Microservice's DecisionModelPolicy.
        """
        request_id = str(payload.get("request_id") or f"req_{int(time.time()*1000)}")
        world_id = str(payload.get("world_id", "default_world"))
        session_id = str(payload.get("session_id", "default_session"))
        logical_tick = int(payload.get("logical_tick", 0))
        world_version = int(payload.get("world_version", logical_tick))
        shared_env = payload.get("shared_environment") or {}
        agents = payload.get("agents") or []
        control = payload.get("control") or {}
        deadline_ms = float(control.get("deadline_ms", 30000.0))
        batch_deadline = time.monotonic() + max(1.0, deadline_ms / 1000.0)
        requested_model = payload.get("model")

        if not isinstance(agents, list) or not agents:
            return 400, {
                "request_id": request_id,
                "status": "DECISION_BATCH_STATUS_REJECTED",
                "error_code": "DECISION_BATCH_ERROR_INVALID_REQUEST",
                "detail": "agents must be a non-empty list",
                "intents": [],
                "rejections": [],
            }

        def _decide_one(ag: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
            aid = str(ag.get("agent_id", "unknown"))
            started = time.perf_counter()
            prof = ag.get("profile")
            if prof is None and ag.get("profile_digest"):
                rec = self.profiles_registry.get(str(ag["profile_digest"])) or self.profiles_registry.get(aid)
                prof = rec["profile"] if rec else {}
            task = ag.get("decision_task") or (ag.get("perception") or {}).get("decision_task") or {}
            criteria = task.get("criteria") or ag.get("criteria") or {"A": "option_a", "B": "option_b"}
            instructions = str(task.get("instructions", "Choose the best option based on state."))
            state_text = str(
                task.get("state")
                or json.dumps(
                    {
                        "shared_environment": shared_env,
                        "profile": prof or {},
                        "private_perception": ag.get("private_overlay") or ag.get("perception") or {},
                    },
                    sort_keys=True,
                    ensure_ascii=False,
                )
            )
            rem = batch_deadline - time.monotonic() - 0.5
            if rem <= 0.1:
                return (
                    {
                        "agent_id": aid,
                        "action_name": "choose_option",
                        "timestamp": logical_tick,
                        "parameters": {
                            "status": "error",
                            "option_id": None,
                            "probabilities": {},
                            "confidence": None,
                            "model": None,
                            "latency_ms": round((time.perf_counter() - started) * 1000.0, 1),
                            "error": "TimeoutError: batch deadline exceeded",
                        },
                    },
                    {"agent_id": aid, "action_name": "choose_option", "reason": "deadline_exceeded"},
                )

            code, res = self.handle_systemone(
                {
                    "model": task.get("model") or requested_model,
                    "state": state_text,
                    "questions": {
                        "answer": {
                            "type": "choice",
                            "instructions": instructions,
                            "criteria": criteria,
                        }
                    },
                },
                timeout_sec=rem,
            )
            lat_ms = round((time.perf_counter() - started) * 1000.0, 1)
            if code != 200:
                err_msg = f"HTTP {code}: {res.get('detail', res.get('error', 'unknown'))}"[:_MAX_ERROR_CHARS]
                return (
                    {
                        "agent_id": aid,
                        "action_name": "choose_option",
                        "timestamp": logical_tick,
                        "parameters": {
                            "status": "error",
                            "option_id": None,
                            "probabilities": {},
                            "confidence": None,
                            "model": None,
                            "latency_ms": lat_ms,
                            "error": err_msg,
                        },
                    },
                    {"agent_id": aid, "action_name": "choose_option", "reason": err_msg},
                )

            ans = (res.get("answers") or {}).get("answer") or {}
            probs = ans.get("probabilities") or {}
            choice = ans.get("choice")
            conf = ans.get("confidence")
            if choice not in criteria or not all(_is_finite_number(v) for v in probs.values()):
                err_msg = "DecisionModelError: invalid choice or non-finite probabilities"
                return (
                    {
                        "agent_id": aid,
                        "action_name": "choose_option",
                        "timestamp": logical_tick,
                        "parameters": {
                            "status": "error",
                            "option_id": None,
                            "probabilities": {},
                            "confidence": None,
                            "model": res.get("model"),
                            "latency_ms": lat_ms,
                            "error": err_msg,
                        },
                    },
                    {"agent_id": aid, "action_name": "choose_option", "reason": err_msg},
                )

            return (
                {
                    "agent_id": aid,
                    "action_name": "choose_option",
                    "timestamp": logical_tick,
                    "parameters": {
                        "status": "ok",
                        "option_id": choice,
                        "probabilities": {str(k): float(v) for k, v in probs.items()},
                        "confidence": None if conf is None else float(conf),
                        "model": res.get("model"),
                        "latency_ms": lat_ms,
                        "usage": res.get("usage"),
                        "error": None,
                    },
                },
                None,
            )

        intents: List[Dict[str, Any]] = []
        rejections: List[Dict[str, Any]] = []
        max_workers = min(16, len(agents))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for intent, rej in pool.map(_decide_one, agents):
                intents.append(intent)
                if rej is not None:
                    rejections.append(rej)

        return 200, {
            "request_id": request_id,
            "world_id": world_id,
            "session_id": session_id,
            "logical_tick": logical_tick,
            "world_version": world_version,
            "status": "DECISION_BATCH_STATUS_READY",
            "error_code": "DECISION_BATCH_ERROR_UNSPECIFIED",
            "detail": f"Decided {len(intents)} agents ({len(rejections)} explicit errors, zero silent fallbacks).",
            "intents": intents,
            "rejections": rejections,
        }
