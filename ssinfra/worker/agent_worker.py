"""Universal Asynchronous Crowdsourced Worker Loop (Protocol v0.3).

Single pure-Python runtime working identically across Ascend NPU, AMD ROCm, NVIDIA CUDA,
Mac/CPU, and remote API tokens via OpenAI-compatible serving.
Supports concurrent micro-shard execution (saturating SGLang/vLLM Continuous Batching & APC)
and System 1.5 (Fast-Slow Dual-Process) telemetry reporting.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import signal
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib import error as urlerror
from urllib import request as urlrequest

from ssinfra import PROTOCOL_VERSION
from ssinfra.protocol.schemas import (
    DecisionRecord,
    DecisionTx,
    ShardLease,
    WorkerManifest,
    sample_action_deterministic,
)
from ssinfra.worker.adapters import BudgetExhaustedError, DecisionAdapter
from ssinfra.worker.system15_adapter import System15Adapter
from ssinfra.worker.yield_monitor import check_local_accelerator_busy, is_within_active_hours


class CrowdsourcedWorker:
    """Pull-based async worker with local blob cache, canary calibration, concurrency & graceful drain."""

    def __init__(
        self,
        server_url: str,
        join_key: str,
        manifest: WorkerManifest,
        adapter: DecisionAdapter,
        desired_shards: int = 1,
        concurrency: int = 16,
        stop_on_sim_finished: bool = False,
        verbose: bool = True,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.join_key = join_key
        self.manifest = manifest
        self.adapter = adapter
        self.desired_shards = desired_shards
        self.concurrency = max(1, int(concurrency))
        self.stop_on_sim_finished = stop_on_sim_finished
        self.verbose = verbose

        self.worker_id: Optional[str] = None
        self.worker_token: Optional[str] = None
        self.blob_cache: Dict[str, Any] = {}
        self._blob_lock = threading.Lock()
        self.recent_shard_ids: List[str] = []
        self._stop_event = threading.Event()
        self.stats: Dict[str, Any] = {
            "shards_submitted": 0,
            "agents_computed": 0,
            "s1_calls": 0,
            "s2_calls": 0,
            "stale_conflicts": 0,
            "calibration_status": "PENDING",
        }

    def _log(self, msg: str) -> None:
        if self.verbose:
            tag = self.manifest.node_name
            print(f"[worker:{tag}] {msg}", flush=True)

    def stop(self) -> None:
        self._stop_event.set()

    def _http_json(
        self,
        method: str,
        path: str,
        body: Optional[Dict[str, Any]] = None,
        use_join_key: bool = False,
        timeout: float = 30.0,
    ) -> Tuple[int, Dict[str, Any]]:
        url = f"{self.server_url}{path}"
        headers = {
            "X-Protocol-Version": PROTOCOL_VERSION,
            "Content-Type": "application/json",
        }
        if use_join_key:
            headers["Authorization"] = f"Bearer {self.join_key}"
        elif self.worker_token:
            headers["Authorization"] = f"Bearer {self.worker_token}"

        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        req = urlrequest.Request(url, data=data, headers=headers, method=method)
        try:
            with urlrequest.urlopen(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urlerror.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = {"error": raw}
            return exc.code, parsed

    def _get_blob_cached(self, digest: str) -> Any:
        with self._blob_lock:
            if digest in self.blob_cache:
                return self.blob_cache[digest]
        code, res = self._http_json("GET", f"/v1/blobs/{digest}")
        if code != 200:
            raise RuntimeError(f"Failed to fetch blob {digest}: {res}")
        with self._blob_lock:
            self.blob_cache[digest] = res["data"]
            return self.blob_cache[digest]

    def register_and_calibrate(self) -> bool:
        code, reg = self._http_json(
            "POST",
            "/v1/workers/register",
            body=self.manifest.to_dict(),
            use_join_key=True,
        )
        if code != 200:
            self._log(f"Registration failed (HTTP {code}): {reg}")
            return False

        self.worker_id = reg["worker_id"]
        self.worker_token = reg["worker_token"]
        canary = reg["canary_suite"]
        anchors = canary["action_anchors"]

        t0 = time.time()
        results: List[Dict[str, Any]] = []
        anchor_report: Dict[str, str] = {}
        for case in canary["cases"]:
            c0 = time.time()
            # Calibration tests System-1 exact probability alignment across hardware!
            if isinstance(self.adapter, System15Adapter):
                probs, mode_used, _fb, matched, _meta = self.adapter.predict_with_trace(
                    profile=case["profile"],
                    global_context=case["global_context"],
                    private_context=case["private_context"],
                    intervention=case.get("intervention"),
                    action_anchors=anchors,
                    allow_s2=False,
                )
            else:
                probs, mode_used, _fb, matched = self.adapter.predict_distribution(
                    profile=case["profile"],
                    global_context=case["global_context"],
                    private_context=case["private_context"],
                    intervention=case.get("intervention"),
                    action_anchors=anchors,
                )
            anchor_report.update(matched)
            results.append(
                {
                    "case_id": case["case_id"],
                    "prob_mode_used": mode_used,
                    "action_probs": probs,
                    "latency_ms": round((time.time() - c0) * 1000.0, 2),
                }
            )
        elapsed_ms = (time.time() - t0) * 1000.0

        code, cal = self._http_json(
            "POST",
            "/v1/workers/calibrate",
            body={
                "suite_id": canary["suite_id"],
                "elapsed_ms_total": elapsed_ms,
                "anchor_tokens_report": anchor_report,
                "results": results,
            },
        )
        status = cal.get("status", "UNKNOWN")
        self.stats["calibration_status"] = status
        report = cal.get("calibration_report", {})
        self._log(
            f"Calibrated -> status={status} grade={report.get('trust_grade')} "
            f"mean_jsd={report.get('mean_jsd_vs_ref')} speed={report.get('measured_agents_per_sec')} ag/s "
            f"({report.get('diagnostic', cal.get('diagnostic', ''))})"
        )
        return code == 200 and status == "ACTIVE"

    def _infer_one_agent(
        self,
        ag: Dict[str, Any],
        global_ctx: Any,
        lease: ShardLease,
    ) -> Tuple[DecisionRecord, str, Dict[str, Any]]:
        profile = ag.get("profile") or self._get_blob_cached(ag["profile_hash"])
        meta: Dict[str, Any] = {"escalated_s2": False, "s1_s2_jsd": 0.0}
        if isinstance(self.adapter, System15Adapter) or getattr(self.adapter, "supports_trace", False):
            probs, mode_used, fb, _, meta = self.adapter.predict_with_trace(
                profile=profile,
                global_context=global_ctx,
                private_context=ag["private_context"],
                intervention=ag.get("intervention"),
                action_anchors=lease.action_anchors,
                allow_s2=True,
            )
        else:
            probs, mode_used, fb, _ = self.adapter.predict_distribution(
                profile=profile,
                global_context=global_ctx,
                private_context=ag["private_context"],
                intervention=ag.get("intervention"),
                action_anchors=lease.action_anchors,
            )
        rng_seed = int(ag["rng_seed"])
        sampled = sample_action_deterministic(probs, lease.action_space, rng_seed)
        rec = DecisionRecord(
            agent_id=ag["agent_id"],
            action_probs=probs,
            sampled_action=sampled,
            rng_seed=rng_seed,
            utterance=meta.get("utterance"),
            fallback_flag=fb,
            cognitive_state=meta.get("cognitive_state"),
        )
        return rec, mode_used, meta

    def _process_lease(self, lease_dict: Dict[str, Any]) -> None:
        lease = ShardLease.from_dict(lease_dict)
        t0 = time.time()
        global_ctx = self._get_blob_cached(lease.global_context_hash)

        # Background lease heartbeat so slow heterogeneous GPUs/S2 storms never suffer TTL expiry livelock
        hb_interval = max(1.5, min(8.0, float(lease.ttl_sec) / 3.0))
        hb_stop = threading.Event()

        def _heartbeat_loop() -> None:
            while not hb_stop.wait(hb_interval):
                if self._stop_event.is_set():
                    break
                try:
                    self._http_json(
                        "POST",
                        "/v1/leases/heartbeat",
                        body={"lease_id": lease.lease_id},
                        timeout=5.0,
                    )
                except Exception:
                    pass

        hb_thread = threading.Thread(target=_heartbeat_loop, daemon=True)
        hb_thread.start()

        try:
            self._process_lease_body(lease, global_ctx, t0)
        finally:
            hb_stop.set()
            hb_thread.join(timeout=1.0)

    def _process_lease_body(self, lease: ShardLease, global_ctx: Any, t0: float) -> None:

        # Pre-warm profile blobs only when not inlined in the shard lease
        for ag in lease.agents:
            if "profile" in ag:
                self.blob_cache[ag["profile_hash"]] = ag["profile"]
            else:
                self._get_blob_cached(ag["profile_hash"])

        decisions: List[DecisionRecord] = []
        mode_used = self.manifest.capabilities.prob_mode
        s2_count = 0
        hab_s1_count = 0
        s1_s2_jsds: List[float] = []

        if (
            not (isinstance(self.adapter, System15Adapter) or getattr(self.adapter, "supports_trace", False))
            and hasattr(self.adapter, "predict_distribution_batch")
            and len(lease.agents) > 1
        ):
            batch_items = [
                (
                    ag.get("profile") or self._get_blob_cached(ag["profile_hash"]),
                    global_ctx,
                    ag["private_context"],
                    ag.get("intervention"),
                    lease.action_anchors,
                )
                for ag in lease.agents
            ]
            batch_out = self.adapter.predict_distribution_batch(batch_items)
            for ag, (probs, m_used, fb, _) in zip(lease.agents, batch_out):
                rng_seed = int(ag["rng_seed"])
                sampled = sample_action_deterministic(probs, lease.action_space, rng_seed)
                decisions.append(
                    DecisionRecord(
                        agent_id=ag["agent_id"],
                        action_probs=probs,
                        sampled_action=sampled,
                        rng_seed=rng_seed,
                        utterance=None,
                        fallback_flag=fb,
                        cognitive_state=None,
                    )
                )
                mode_used = m_used
        elif self.concurrency > 1 and len(lease.agents) > 1:
            workers = min(self.concurrency, len(lease.agents))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(self._infer_one_agent, ag, global_ctx, lease) for ag in lease.agents]
                for fut in futs:
                    rec, m_used, meta = fut.result()
                    decisions.append(rec)
                    mode_used = m_used
                    if meta.get("escalated_s2"):
                        s2_count += 1
                        s1_s2_jsds.append(float(meta.get("s1_s2_jsd", 0.0)))
                    elif meta.get("habituated_s1"):
                        hab_s1_count += 1
        else:
            for ag in lease.agents:
                rec, m_used, meta = self._infer_one_agent(ag, global_ctx, lease)
                decisions.append(rec)
                mode_used = m_used
                if meta.get("escalated_s2"):
                    s2_count += 1
                    s1_s2_jsds.append(float(meta.get("s1_s2_jsd", 0.0)))
                elif meta.get("habituated_s1"):
                    hab_s1_count += 1

        elapsed_ms = round((time.time() - t0) * 1000.0, 2)
        n_ag = max(1, len(decisions))
        tx = DecisionTx(
            sim_id=lease.sim_id,
            worker_id=self.worker_id or "",
            lease_id=lease.lease_id,
            fencing_token=lease.fencing_token,
            base_block_height=lease.base_block_height,
            base_block_hash=lease.base_block_hash,
            shard_id=lease.shard_id,
            target_step=lease.target_step,
            prob_mode_used=mode_used,
            decisions=decisions,
            telemetry={
                "elapsed_ms": elapsed_ms,
                "agents_per_sec": round((n_ag * 1000.0) / max(elapsed_ms, 1.0), 2),
                "provider_type": self.manifest.hardware.provider_type,
                "device_model": self.manifest.hardware.device_model,
                "node_name": self.manifest.node_name,
                "concurrency": self.concurrency,
                "s1_calls": n_ag,
                "s2_calls": s2_count,
                "habituated_s1_calls": hab_s1_count,
                "s2_escalation_rate": round(s2_count / n_ag, 4),
                "s1_s2_mean_jsd": round(sum(s1_s2_jsds) / max(1, len(s1_s2_jsds)), 5),
            },
        )
        tx.tx_id = tx.compute_tx_id()

        code, res = self._http_json("POST", "/v1/tx/submit", body=tx.to_dict())
        if code == 200:
            self.stats["shards_submitted"] += 1
            self.stats["agents_computed"] += len(decisions)
            self.stats["s1_calls"] += n_ag
            self.stats["s2_calls"] += s2_count
            if lease.shard_id not in self.recent_shard_ids:
                self.recent_shard_ids.append(lease.shard_id)
                self.recent_shard_ids = self.recent_shard_ids[-8:]
        elif code == 409:
            self.stats["stale_conflicts"] += 1
        elif code == 422 and res.get("error") == "WORKER_QUARANTINED":
            self._log(f"Quarantined by coordinator: {res.get('detail')}")
            self.stop()
        else:
            self._log(f"Submit error (HTTP {code}): {res}")

    def run_forever(self, install_signal_handlers: bool = False) -> Dict[str, Any]:
        if install_signal_handlers:
            def _handle_sig(_signum: int, _frame: Any) -> None:
                self._log("Received shutdown signal; draining gracefully...")
                if self.worker_token:
                    try:
                        self._http_json("POST", "/v1/workers/drain", body={})
                    except Exception:
                        pass
                self.stop()

            signal.signal(signal.SIGINT, _handle_sig)
            signal.signal(signal.SIGTERM, _handle_sig)

        if not self.register_and_calibrate():
            return self.stats

        backoff = 0.5
        while not self._stop_event.is_set():
            if not is_within_active_hours(self.manifest.policy.active_hours):
                self._stop_event.wait(5.0)
                continue

            if self.manifest.policy.yield_on_local_busy:
                busy, reason = check_local_accelerator_busy(self.manifest.hardware.provider_type)
                if busy:
                    self._log(f"Auto-yielding to local job: {reason}")
                    self._stop_event.wait(5.0)
                    continue

            try:
                code, resp = self._http_json(
                    "POST",
                    "/v1/tasks/pull",
                    body={
                        "desired_shards": self.desired_shards,
                        "preferred_shard_ids": self.recent_shard_ids,
                    },
                )
                if code == 401:
                    self._log("Coordinator restarted or session expired; re-registering...")
                    if not self.register_and_calibrate():
                        self._stop_event.wait(2.0)
                    continue
                if code != 200:
                    self._stop_event.wait(backoff)
                    backoff = min(backoff * 2.0, 5.0)
                    continue

                backoff = 0.5
                action = resp.get("action", "WAIT")
                if action == "STOP":
                    self._log(f"Coordinator requested STOP: {resp.get('reason')}")
                    break
                if action == "SIM_FINISHED":
                    if self.stop_on_sim_finished:
                        break
                    self._stop_event.wait(1.0)
                    continue
                if action in ("WAIT", "WAIT_WINDOW"):
                    retry_ms = int(resp.get("retry_after_ms", 400))
                    self._stop_event.wait(max(retry_ms / 1000.0, 0.1))
                    continue

                for lease_dict in resp.get("leases", []):
                    if self._stop_event.is_set():
                        break
                    self._process_lease(lease_dict)

            except BudgetExhaustedError as exc:
                self._log(str(exc))
                try:
                    self._http_json("POST", "/v1/workers/drain", body={})
                except Exception:
                    pass
                break
            except Exception as exc:
                self._log(f"Transient error: {exc}; retrying in {backoff:.1f}s")
                self._stop_event.wait(backoff)
                backoff = min(backoff * 2.0, 5.0)

        if isinstance(self.adapter, System15Adapter):
            self.stats["system15_telemetry"] = self.adapter.snapshot_telemetry()
        return self.stats
