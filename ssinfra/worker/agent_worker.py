"""Universal Asynchronous Crowdsourced Worker Loop (Protocol v0.2).

Single pure-Python runtime working identically across Ascend NPU, AMD ROCm, NVIDIA CUDA,
Mac/CPU, and remote API tokens via OpenAI-compatible serving.
"""

from __future__ import annotations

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
from ssinfra.worker.yield_monitor import check_local_accelerator_busy, is_within_active_hours


class CrowdsourcedWorker:
    """Pull-based async worker with local blob cache, canary calibration & graceful drain."""

    def __init__(
        self,
        server_url: str,
        join_key: str,
        manifest: WorkerManifest,
        adapter: DecisionAdapter,
        desired_shards: int = 1,
        stop_on_sim_finished: bool = False,
        verbose: bool = True,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.join_key = join_key
        self.manifest = manifest
        self.adapter = adapter
        self.desired_shards = desired_shards
        self.stop_on_sim_finished = stop_on_sim_finished
        self.verbose = verbose

        self.worker_id: Optional[str] = None
        self.worker_token: Optional[str] = None
        self.blob_cache: Dict[str, Any] = {}
        self.recent_shard_ids: List[str] = []
        self._stop_event = threading.Event()
        self.stats: Dict[str, Any] = {
            "shards_submitted": 0,
            "agents_computed": 0,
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
        timeout: float = 20.0,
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
        if digest in self.blob_cache:
            return self.blob_cache[digest]
        code, res = self._http_json("GET", f"/v1/blobs/{digest}")
        if code != 200:
            raise RuntimeError(f"Failed to fetch blob {digest}: {res}")
        self.blob_cache[digest] = res["data"]
        return res["data"]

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

    def _process_lease(self, lease_dict: Dict[str, Any]) -> None:
        lease = ShardLease.from_dict(lease_dict)
        t0 = time.time()
        global_ctx = self._get_blob_cached(lease.global_context_hash)

        decisions: List[DecisionRecord] = []
        mode_used = self.manifest.capabilities.prob_mode
        for ag in lease.agents:
            profile = self._get_blob_cached(ag["profile_hash"])
            probs, mode_used, fb, _ = self.adapter.predict_distribution(
                profile=profile,
                global_context=global_ctx,
                private_context=ag["private_context"],
                intervention=ag.get("intervention"),
                action_anchors=lease.action_anchors,
            )
            rng_seed = int(ag["rng_seed"])
            sampled = sample_action_deterministic(probs, lease.action_space, rng_seed)
            decisions.append(
                DecisionRecord(
                    agent_id=ag["agent_id"],
                    action_probs=probs,
                    sampled_action=sampled,
                    rng_seed=rng_seed,
                    fallback_flag=fb,
                )
            )

        elapsed_ms = round((time.time() - t0) * 1000.0, 2)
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
                "provider_type": self.manifest.hardware.provider_type,
                "device_model": self.manifest.hardware.device_model,
            },
        )
        tx.tx_id = tx.compute_tx_id()

        code, res = self._http_json("POST", "/v1/tx/submit", body=tx.to_dict())
        if code == 200:
            self.stats["shards_submitted"] += 1
            self.stats["agents_computed"] += len(decisions)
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
            # Respect volunteer active hours and local GPU/NPU yield policy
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
                    # Coordinator may have restarted -> re-register seamlessly!
                    self._log("Coordinator restarted or token invalidated; re-registering...")
                    if not self.register_and_calibrate():
                        self._stop_event.wait(2.0)
                    continue

                if code != 200:
                    self._stop_event.wait(backoff)
                    backoff = min(backoff * 1.5, 5.0)
                    continue

                backoff = 0.5
                action = resp.get("action", "WAIT")
                if action == "STOP":
                    self._log(f"Stopped by coordinator: {resp.get('reason')}")
                    break
                if action == "SIM_FINISHED" and self.stop_on_sim_finished:
                    self._log("All simulations completed; exiting cleanly.")
                    break
                if action != "RUN":
                    wait_sec = max(0.1, float(resp.get("retry_after_ms", 300)) / 1000.0)
                    self._stop_event.wait(wait_sec)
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
                self._log(f"Connection/runtime hiccup ({exc}); retrying in {backoff:.1f}s...")
                self._stop_event.wait(backoff)
                backoff = min(backoff * 1.5, 5.0)

        return self.stats
