"""Lightweight Multi-Threaded HTTP REST Server for Protocol v0.2 (stdlib only)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import random
import socket
import threading
import time
import uuid
from typing import Any, Dict, Optional, Set, Tuple
from urllib.parse import parse_qs, urlparse

from ssinfra import PROTOCOL_VERSION
from ssinfra.coordinator.console_ui import CONSOLE_HTML
from ssinfra.coordinator.multiplex import (
    GraphLayerSpec,
    InterGraphBridgeSpec,
    MultiplexGraphSpec,
    build_multiplex_graph,
    partition_multiplex_graph,
)
from ssinfra.coordinator.scheduler import CoordinatorEngine
from ssinfra.eval.sim_metrics import estimate_agent_step_flops
from ssinfra.protocol.schemas import (
    HardwareProfile,
    ModelBinding,
    NodePolicy,
    RuntimeProfile,
    WorkerCapabilities,
    WorkerManifest,
)
from ssinfra.worker.adapters import MockHeteroAdapter
from ssinfra.worker.agent_worker import CrowdsourcedWorker


def _detect_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return str(ip)
    except Exception:
        return "127.0.0.1"


_DEMO_PRESETS: Dict[str, Dict[str, Any]] = {
    "h100_ref": {
        "prefix": "h100-ref",
        "provider": "local_cuda",
        "device": "NVIDIA H100 80GB HBM3 (SM90)",
        "vram": 80.0,
        "precision": "bf16+fp32head",
        "engine": "s2mas-pytorch-sdpa",
        "ip_base": "10.120.4.8",
        "port_base": 30091,
        "latency_ms": 4.0,
        "drift_bias": 0.0,
        "noise_std": 0.0,
        "is_ref": True,
    },
    "rtx5090_spot": {
        "prefix": "rtx5090-spot",
        "provider": "local_cuda",
        "device": "NVIDIA GeForce RTX 5090 (SM120)",
        "vram": 32.0,
        "precision": "bf16+fp32head",
        "engine": "s2mas-pytorch-sdpa",
        "ip_base": "10.120.4.14",
        "port_base": 30093,
        "latency_ms": 8.0,
        "drift_bias": 0.0,
        "noise_std": 0.01,
        "is_ref": False,
    },
    "ascend910c": {
        "prefix": "ascend-910c",
        "provider": "local_npu",
        "device": "Huawei Ascend 910C 64GB (CANN)",
        "vram": 64.0,
        "precision": "bf16",
        "engine": "vllm-ascend",
        "ip_base": "10.188.2.1",
        "port_base": 8000,
        "latency_ms": 10.0,
        "drift_bias": 0.02,
        "noise_std": 0.015,
        "is_ref": False,
    },
    "h100": {
        "prefix": "h100-node",
        "provider": "local_cuda",
        "device": "NVIDIA H100 80GB HBM3 (SM90)",
        "vram": 80.0,
        "precision": "bf16+fp32head",
        "engine": "s2mas-pytorch-sdpa",
        "ip_base": "10.120.4.9",
        "port_base": 30092,
        "latency_ms": 4.5,
        "drift_bias": 0.0,
        "noise_std": 0.005,
        "is_ref": False,
    },
    "a800": {
        "prefix": "a800-cluster",
        "provider": "local_cuda",
        "device": "NVIDIA A800 80GB PCIe (SM80)",
        "vram": 80.0,
        "precision": "bf16",
        "engine": "vllm",
        "ip_base": "10.120.8.2",
        "port_base": 30101,
        "latency_ms": 7.5,
        "drift_bias": 0.008,
        "noise_std": 0.01,
        "is_ref": False,
    },
    "volunteer_gradeb": {
        "prefix": "volunteer-4060",
        "provider": "local_cuda",
        "device": "Volunteer RTX 4060 16GB (INT8)",
        "vram": 16.0,
        "precision": "int8",
        "engine": "llama.cpp",
        "ip_base": "203.119.48.7",
        "port_base": 11434,
        "latency_ms": 16.0,
        "drift_bias": 0.68,
        "noise_std": 0.025,
        "is_ref": False,
    },
    "rogue_drift": {
        "prefix": "rogue-no-lora",
        "provider": "remote_api",
        "device": "Untrusted Drift Node (Missing LoRA)",
        "vram": 24.0,
        "precision": "int4-corrupt",
        "engine": "unverified-api",
        "ip_base": "192.168.99.6",
        "port_base": 9999,
        "latency_ms": 6.0,
        "drift_bias": 2.2,
        "noise_std": 0.15,
        "is_ref": False,
    },
}


def parse_simulation_spec(body: Dict[str, Any], *, for_preview: bool = False) -> Dict[str, Any]:
    """Unified validator & canonicalizer shared by /v3/multiplex/preview and /v1/sims/create."""
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object.")
    raw_n = int(body.get("num_agents", 600))
    if raw_n < 30:
        raise ValueError(f"num_agents={raw_n} is too small (minimum 30).")
    if not for_preview and raw_n > 5000:
        raise ValueError(
            f"num_agents={raw_n} exceeds interactive single-node HTTP coordinator limit (5,000). "
            "Use preview for topology estimation or launch via distributed CLI for 100K-100M runs."
        )
    total_steps = int(body.get("total_steps", 12))
    if total_steps < 1 or total_steps > 200:
        raise ValueError(f"total_steps={total_steps} out of allowed range [1, 200].")
    staleness_s = int(body.get("staleness_window_s", 2))
    if staleness_s < 0 or staleness_s > 16:
        raise ValueError(f"staleness_window_s={staleness_s} out of allowed range [0, 16].")

    memory_mode = str(body.get("memory_mode") or "shard_local_3tier")
    if memory_mode == "central_rag_baseline":
        memory_mode = "central_naive_rag"
    if memory_mode not in ("shard_local_3tier", "central_naive_rag"):
        raise ValueError(f"Unsupported memory_mode='{memory_mode}'. Allowed: shard_local_3tier, central_naive_rag.")

    # Validate circles
    circles = list(body.get("circles") or [])
    if circles:
        seen_c: set[str] = set()
        ratio_sum = 0.0
        for idx, c in enumerate(circles):
            cid = str(c.get("circle_id") or "").strip()
            if not cid:
                raise ValueError(f"circles[{idx}].circle_id cannot be empty.")
            if cid in seen_c:
                raise ValueError(f"Duplicate circle_id '{cid}'.")
            seen_c.add(cid)
            r = float(c.get("ratio", 0.0))
            if r <= 0.0 or r > 1.0:
                raise ValueError(f"Circle '{cid}' ratio={r} must be in (0, 1].")
            ratio_sum += r
            tier = str(c.get("tier", "tier1_sys15"))
            if tier not in ("tier0_rule", "tier1_sys15", "tier2_slow"):
                raise ValueError(f"Circle '{cid}' has unsupported tier='{tier}'.")
        if abs(ratio_sum - 1.0) > 0.025:
            raise ValueError(f"Social circle ratios must sum to 1.00 (±0.02), got {ratio_sum:.4f}.")

    # Validate layers & bridges
    layers = list(body.get("layers") or [])
    seen_l: set[str] = set()
    for idx, l in enumerate(layers):
        lname = str(l.get("name") or "").strip()
        if not lname:
            raise ValueError(f"layers[{idx}].name cannot be empty.")
        if lname in seen_l:
            raise ValueError(f"Duplicate layer name '{lname}'.")
        seen_l.add(lname)
        topo = str(l.get("topology", "community_small_world"))
        if topo not in ("community_small_world", "scale_free_hub", "spatial_grid", "custom"):
            raise ValueError(f"Layer '{lname}' has unsupported topology='{topo}'.")
        bound_cids = l.get("circle_ids")
        if bound_cids is not None and seen_c:
            for bc in bound_cids:
                if str(bc) not in seen_c:
                    raise ValueError(f"Layer '{lname}' binds unknown circle_id '{bc}'.")

    bridges = list(body.get("bridges") or [])
    seen_b: set[str] = set()
    for idx, b in enumerate(bridges):
        bname = str(b.get("name") or f"bridge_{idx}").strip()
        if bname in seen_b:
            raise ValueError(f"Duplicate bridge name '{bname}'.")
        seen_b.add(bname)
        src_l = str(b.get("src_layer") or "")
        dst_l = str(b.get("dst_layer") or "")
        if seen_l and (src_l not in seen_l or dst_l not in seen_l):
            raise ValueError(
                f"Bridge '{bname}' references unknown layer(s): '{src_l}' -> '{dst_l}' (available: {sorted(seen_l)})."
            )
        if src_l and src_l == dst_l:
            raise ValueError(f"Bridge '{bname}' cannot connect layer '{src_l}' to itself.")

    vis = str(body.get("visibility") or "public").strip().lower()
    if vis not in ("public", "anonymous"):
        raise ValueError(f"Unsupported visibility='{vis}'. Allowed: public, anonymous.")

    out = dict(body)
    out["num_agents"] = raw_n
    out["total_steps"] = total_steps
    out["staleness_window_s"] = staleness_s
    out["memory_mode"] = memory_mode
    out["visibility"] = vis
    out["circles"] = circles
    out["layers"] = layers
    out["bridges"] = bridges
    return out


class CoordinatorHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    request_queue_size = 256  # Avoid Python stdlib default listen(5) 1s Linux TCP SYN-RTO P99 spikes under 48+ concurrent pollers

    def __init__(
        self,
        server_address: Tuple[str, int],
        engine: CoordinatorEngine,
        results_dir: Optional[Path] = None,
    ) -> None:
        self.engine = engine
        self.results_dir = Path(results_dir).resolve() if results_dir else Path("results").resolve()
        self.lan_ip = _detect_lan_ip()
        self.hostname = socket.gethostname()
        self._demo_lock = threading.Lock()
        self._demo_seq = 0
        self._demo_workers: Dict[str, Tuple[CrowdsourcedWorker, threading.Thread]] = {}
        super().__init__(server_address, CoordinatorRequestHandler)

    def spawn_demo_worker(self, req: Dict[str, Any]) -> Dict[str, Any]:
        preset_key = str(req.get("preset") or "rtx5090_spot")
        cfg = dict(_DEMO_PRESETS.get(preset_key, _DEMO_PRESETS["rtx5090_spot"]))
        with self._demo_lock:
            self._demo_seq += 1
            seq = self._demo_seq
        node_name = str(req.get("node_name") or f"{cfg['prefix']}-{seq}")
        ip_str = str(req.get("ip") or f"{cfg['ip_base']}{seq % 9}")
        port_num = int(req.get("port") or (cfg["port_base"] + seq - 1))
        endpoint_addr = f"{ip_str}:{port_num}"
        model_id = str(req.get("model_id") or "*")

        max_conc = max(1, min(16, int(req.get("max_concurrency", cfg.get("max_slots", 8)))))
        manifest = WorkerManifest(
            node_name=node_name,
            hardware=HardwareProfile(
                provider_type=cfg["provider"],
                device_model=str(req.get("device") or cfg["device"]),
                vram_gb=float(req.get("vram_gb") or cfg["vram"]),
                precision=cfg["precision"],
            ),
            runtime=RuntimeProfile(engine=cfg["engine"], openai_compat=True),
            model=ModelBinding(model_id=model_id, base_model="s2mas-yn-9b"),
            capabilities=WorkerCapabilities(prob_mode="s2mas_decision_head", max_concurrency=max_conc),
            policy=NodePolicy(is_trusted_reference=bool(cfg["is_ref"])),
        )
        adapter = MockHeteroAdapter(
            latency_per_agent_ms=float(cfg["latency_ms"]),
            drift_bias=float(req.get("drift_bias", cfg["drift_bias"])),
            noise_std=float(cfg["noise_std"]),
            prob_mode="s2mas_decision_head",
            seed=100 + seq,
            simulate_dual_system=True,
        )
        base_url = f"http://127.0.0.1:{self.server_address[1]}"
        w = CrowdsourcedWorker(
            server_url=base_url,
            join_key=self.engine.join_key,
            manifest=manifest,
            adapter=adapter,
            desired_shards=1,
            concurrency=max_conc,
            stop_on_sim_finished=False,
            verbose=False,
        )

        # Attach announced IP & demo marker via custom registration payload wrapper
        orig_to_dict = manifest.to_dict

        def _annotated_manifest() -> Dict[str, Any]:
            d = orig_to_dict()
            d["announced_ip"] = ip_str
            d["endpoint_addr"] = endpoint_addr
            d["is_demo_managed"] = True
            return d

        manifest.to_dict = _annotated_manifest  # type: ignore[method-assign]

        ok = w.register_and_calibrate()
        wid = w.worker_id or ""
        if ok and wid:
            # Spawn concurrent slot threads so multiple experiments truly share the same GPU/NPU simultaneously!
            n_slot_threads = min(max_conc, 3 if max_conc >= 6 else max_conc)
            pace_s = 0.42 if cfg["latency_ms"] <= 5.0 else (0.58 if cfg["latency_ms"] <= 10.0 else 0.78)

            def _slot_loop(slot_t_idx: int) -> None:
                # Slight stagger across slot threads so Round-Robin interleaves A/B/C across nodes naturally
                w._stop_event.wait(0.08 * slot_t_idx + random.uniform(0.0, 0.06))
                idle_backoff = 0.35
                while not w._stop_event.is_set():
                    try:
                        code, resp = w._http_json(
                            "POST",
                            "/v1/tasks/pull",
                            body={"desired_shards": 1, "preferred_shard_ids": list(w.recent_shard_ids)},
                        )
                        if code == 200:
                            leases = resp.get("leases", [])
                            if leases:
                                idle_backoff = 0.35
                                for ls in leases:
                                    if w._stop_event.is_set():
                                        break
                                    # Gentle realistic demo pacing with jitter to avoid synchronized lock bursts
                                    w._stop_event.wait(pace_s + random.uniform(0.0, 0.14))
                                    if not w._stop_event.is_set():
                                        w._process_lease(ls)
                            else:
                                w._stop_event.wait(idle_backoff + random.uniform(0.0, 0.2))
                                idle_backoff = min(1.8, idle_backoff * 1.35)
                        else:
                            w._stop_event.wait(0.8)
                    except Exception:
                        w._stop_event.wait(0.8)

            threads = []
            for s_idx in range(n_slot_threads):
                th = threading.Thread(target=_slot_loop, args=(s_idx,), name=f"demo-{node_name}-s{s_idx}", daemon=True)
                th.start()
                threads.append(th)
            with self._demo_lock:
                self._demo_workers[wid] = (w, threads[0])

        ws = self.engine.workers.get(wid)
        return {
            "ok": ok,
            "worker_id": wid,
            "node_name": node_name,
            "endpoint_addr": endpoint_addr,
            "status": ws.status if ws else "UNKNOWN",
            "trust_grade": ws.trust_grade if ws else "UNKNOWN",
            "mean_jsd": round(ws.mean_jsd_vs_ref, 5) if ws else 0.0,
            "diagnostic": ws.diagnostic if ws else "",
        }

    def launch_concurrent_demo_suite(self, total_steps: int = 24, force: bool = False) -> Dict[str, Any]:
        """Launch 3 distinct color-coded social simulations concurrently across the heterogeneous pool (idempotent)."""
        with self._demo_lock:
            if not force:
                existing_group: Optional[str] = None
                existing_sims = []
                for sid, sim in self.engine.sims.items():
                    if getattr(sim, "demo_group_id", "") and sim.status in ("RUNNING", "PAUSED"):
                        existing_group = sim.demo_group_id
                        existing_sims.append({
                            "sim_id": sid,
                            "display_name": getattr(sim, "display_name", "") or sim.domain,
                            "color_key": getattr(sim, "color_key", "A") or "A",
                            "domain": sim.domain,
                            "status": sim.status,
                        })
                if existing_group and existing_sims:
                    return {
                        "ok": True,
                        "reused": True,
                        "demo_group_id": existing_group,
                        "simulations": existing_sims,
                    }

            tag = uuid.uuid4().hex[:6]
            group_id = f"demo_{tag}"
            specs = [
                {
                    "sim_id": f"{group_id}_A",
                    "display_name": "舆论扩散与辟谣",
                    "color_key": "A",
                    "demo_group_id": group_id,
                    "domain": "info_cascade",
                    "num_agents": 420,
                    "total_steps": total_steps,
                    "staleness_window_s": 2,
                    "seed": 101,
                    "model_source": "builtin:dual-system-base",
                },
                {
                    "sim_id": f"{group_id}_B",
                    "display_name": "金融挤兑与流动性冲击",
                    "color_key": "B",
                    "demo_group_id": group_id,
                    "domain": "fin_market_run",
                    "num_agents": 360,
                    "total_steps": total_steps,
                    "staleness_window_s": 2,
                    "seed": 202,
                    "model_source": "builtin:dual-system-base",
                },
                {
                    "sim_id": f"{group_id}_C",
                    "display_name": "分级诊疗与公共卫生",
                    "color_key": "C",
                    "demo_group_id": group_id,
                    "domain": "med_jev_care",
                    "num_agents": 320,
                    "total_steps": total_steps,
                    "staleness_window_s": 2,
                    "seed": 303,
                    "model_source": "builtin:dual-system-base",
                },
            ]
            created = []
            for sp in specs:
                validated = parse_simulation_spec(sp, for_preview=False)
                res = self.engine.create_simulation(validated)
                created.append({"sim_id": res["sim_id"], "display_name": sp["display_name"], "color_key": sp["color_key"], "domain": sp["domain"]})
            self.engine.record_protocol_event(
                "127.0.0.1", "POST", "/v2/demo/launch_concurrent", 200,
                f"启动 3 并发彩色社会实验 ({group_id}_A/B/C, {total_steps} steps)"
            )
            return {"ok": True, "reused": False, "demo_group_id": group_id, "simulations": created}

    def demo_worker_action(self, worker_id: str, action: str) -> Dict[str, Any]:
        with self._demo_lock:
            pair = self._demo_workers.get(worker_id)
        if action in ("pause", "yield"):
            res = self.engine.pause_worker(worker_id)
            ws = self.engine.workers.get(worker_id)
            if ws:
                self.engine.record_protocol_event(
                    ws.endpoint_addr or ws.remote_ip,
                    "POST",
                    f"/v1/workers/{worker_id}/control",
                    200,
                    f"{ws.manifest.node_name} 暂停接单 (PAUSED / Yield)",
                )
            return {"ok": True, "worker_id": worker_id, "action": "pause", "status": res["status"]}
        elif action == "resume":
            res = self.engine.resume_worker(worker_id)
            ws = self.engine.workers.get(worker_id)
            if ws:
                self.engine.record_protocol_event(
                    ws.endpoint_addr or ws.remote_ip,
                    "POST",
                    f"/v1/workers/{worker_id}/control",
                    200,
                    f"{ws.manifest.node_name} 恢复接单 (ACTIVE)",
                )
            return {"ok": True, "worker_id": worker_id, "action": "resume", "status": res["status"]}
        elif action == "rejoin":
            res = self.engine.rejoin_worker(worker_id)
            ws = self.engine.workers.get(worker_id)
            if ws:
                # If demo-managed and background loop was stopped, respawn loop with fresh token!
                if ws.is_demo_managed and not pair:
                    base_url = f"http://127.0.0.1:{self.server_address[1]}"
                    adapter = MockHeteroAdapter(
                        latency_per_agent_ms=8.0,
                        drift_bias=0.0,
                        noise_std=0.01,
                        prob_mode="s2mas_decision_head",
                        seed=int(time.time()) % 10000,
                        simulate_dual_system=True,
                    )
                    w = CrowdsourcedWorker(
                        server_url=base_url,
                        join_key=self.engine.join_key,
                        manifest=ws.manifest,
                        adapter=adapter,
                        desired_shards=1,
                        concurrency=4,
                        stop_on_sim_finished=False,
                        verbose=False,
                    )
                    w.worker_id = worker_id
                    w.worker_token = res["worker_token"]
                    def _rejoined_loop() -> None:
                        while not w._stop_event.is_set():
                            try:
                                code, resp = w._http_json(
                                    "POST",
                                    "/v1/tasks/pull",
                                    body={"desired_shards": 1, "preferred_shard_ids": list(w.recent_shard_ids)},
                                )
                                if code == 200:
                                    leases = resp.get("leases", [])
                                    if leases:
                                        for ls in leases:
                                            if w._stop_event.is_set():
                                                break
                                            w._process_lease(ls)
                                    else:
                                        w._stop_event.wait(0.25)
                                else:
                                    w._stop_event.wait(0.5)
                            except Exception:
                                w._stop_event.wait(0.5)
                    th = threading.Thread(target=_rejoined_loop, name=f"demo-rejoin-{ws.manifest.node_name}", daemon=True)
                    th.start()
                    with self._demo_lock:
                        self._demo_workers[worker_id] = (w, th)
                self.engine.record_protocol_event(
                    ws.endpoint_addr or ws.remote_ip,
                    "POST",
                    f"/v1/workers/{worker_id}/control",
                    200,
                    f"{ws.manifest.node_name} 重新入池并签发新凭证 -> {res['status']}",
                )
            return {"ok": True, "worker_id": worker_id, "action": "rejoin", "status": res["status"]}
        elif action in ("graceful_leave", "stop"):
            if pair:
                w, th = pair
                w.stop()
                try:
                    w._http_json("POST", "/v1/workers/drain", body={})
                except Exception:
                    pass
                th.join(timeout=3.0)
                try:
                    w._http_json("POST", "/v1/workers/leave", body={})
                except Exception:
                    pass
                with self._demo_lock:
                    self._demo_workers.pop(worker_id, None)
            else:
                self.engine.leave_worker(worker_id)
            return {"ok": True, "worker_id": worker_id, "action": "stop", "status": "OFFLINE"}
        elif action == "hard_kill":
            if pair:
                w, _ = pair
                w.stop()  # Abrupt kill WITHOUT calling drain or leave!
                with self._demo_lock:
                    self._demo_workers.pop(worker_id, None)
            ws = self.engine.workers.get(worker_id)
            if ws:
                ws.status = "CRASHED_TIMEOUT"
                ws.diagnostic = "Simulated sudden power-off / spot preemption (no drain; leases auto-reclaimed on TTL)."
                self.engine.record_protocol_event(
                    ws.remote_ip,
                    "KILL",
                    f"/v1/workers/{worker_id}",
                    503,
                    f"{ws.manifest.node_name} 突发性断电强杀！租约将在 TTL 后自动转派其他在线卡",
                )
            return {"ok": True, "worker_id": worker_id, "action": "hard_kill", "status": "CRASHED_TIMEOUT"}
        raise ValueError(f"Unsupported worker control action: {action}")


class CoordinatorRequestHandler(BaseHTTPRequestHandler):
    server: CoordinatorHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        # Quiet default stderr logging; structured CLI output handles visibility
        return

    def _send_json(self, status_code: int, body: Dict[str, Any]) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("X-Protocol-Version", PROTOCOL_VERSION)
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _auth_join_key(self) -> bool:
        expected = self.server.engine.join_key
        if not expected:
            return True
        auth = self.headers.get("Authorization", "")
        key_hdr = self.headers.get("X-Join-Key", "")
        return auth == f"Bearer {expected}" or key_hdr == expected

    def _auth_worker(self) -> Optional[str]:
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return None
        tok = auth[len("Bearer ") :].strip()
        return self.server.engine.token_to_worker.get(tok)

    def _extract_owner_tokens(self) -> Set[str]:
        tokens: Set[str] = set()
        single = (self.headers.get("X-Owner-Token") or "").strip()
        if single:
            tokens.add(single)
        multi = (self.headers.get("X-Owner-Tokens") or "").strip()
        if multi:
            for part in multi.split(","):
                p = part.strip()
                if p:
                    tokens.add(p)
        return tokens

    def _send_bytes(
        self,
        status_code: int,
        body: bytes,
        content_type: str,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.send_response(status_code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Protocol-Version", PROTOCOL_VERSION)
        if extra_headers:
            for hk, hv in extra_headers.items():
                self.send_header(hk, hv)
        self.end_headers()
        self.wfile.write(body)

    def _list_benchmarks(self) -> Dict[str, Any]:
        root = self.server.results_dir
        archives = []
        if root.exists() and root.is_dir():
            for child in sorted(root.iterdir(), reverse=True):
                if not child.is_dir():
                    continue
                figs = sorted(p.name for p in child.glob("*.png"))
                htmls = sorted(p.name for p in child.glob("*.html"))
                jsons = sorted(p.name for p in child.glob("*.json"))
                title = child.name
                hw = ""
                summary = ""
                for jf in jsons:
                    try:
                        d = json.loads((child / jf).read_text(encoding="utf-8"))
                        if "meta" in d:
                            meta = d["meta"]
                            hw = meta.get("hardware_label") or f"{meta.get('gpu0_device','')} + {meta.get('gpu1_device','')}"
                            title = meta.get("title") or child.name
                        if "summary_text" in d:
                            summary = str(d["summary_text"])
                        elif "exp1_axioms" in d:
                            ax = d["exp1_axioms"]
                            hw_m = ax.get("cross_hardware", {})
                            ex4 = d.get("exp4_scaling_law", {})
                            pts = ex4.get("points", [])
                            peak = max((p.get("throughput_ag_per_sec", 0) for p in pts), default=0)
                            summary = (
                                f"DIR={ax.get('directional',{}).get('pass_rate','-')}, "
                                f"INV={ax.get('invariance',{}).get('pass_rate','-')}, "
                                f"Cross-HW JSD={hw_m.get('mean_jsd','-')}, "
                                f"Peak Throughput={peak} ag/s"
                            )
                        break
                    except Exception:
                        continue
                archives.append(
                    {
                        "name": child.name,
                        "title": title,
                        "hardware": hw,
                        "summary": summary,
                        "html_report": htmls[0] if htmls else None,
                        "figures": figs,
                    }
                )
        return {"results_dir": str(root), "archives": archives}

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/console", "/console/"):
            self._send_bytes(200, CONSOLE_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return

        if path == "/health":
            self._send_json(200, {"ok": True, "protocol_version": PROTOCOL_VERSION})
            return

        if path == "/v1/scenarios":
            self._send_json(200, {"scenarios": self.server.engine.get_scenarios()})
            return

        if path == "/v1/benchmarks":
            self._send_json(200, self._list_benchmarks())
            return

        if path == "/v3/benchmarks":
            v3_dir = self.server.results_dir / "v3_infra_benchmark"
            payload: Dict[str, Any] = {"available": v3_dir.exists(), "files": {}}
            for fname in (
                "v2_existing_gpu_metrics.json",
                "v3_ablation_and_scale_results.json",
                "v3_cloud_gpu_results.json",
                "v3_sys_supplemental_results.json",
                "v4_osdi_real_tcp_adaptive_results.json",
                "v5_robustness_hotswap_results.json",
            ):
                fp = v3_dir / fname
                if fp.exists():
                    try:
                        payload["files"][fname] = json.loads(fp.read_text(encoding="utf-8"))
                    except Exception:
                        pass
            v9_fp = self.server.results_dir / "v9_unified_yn9b_shootout_final.json"
            if v9_fp.exists():
                try:
                    payload["files"]["v9_unified_yn9b_shootout_final.json"] = json.loads(v9_fp.read_text(encoding="utf-8"))
                except Exception:
                    pass
            self._send_json(200, payload)
            return

        if path == "/v3/docs/circle-guide":
            guide_path = self.server.results_dir.parent / "docs" / "social_circle_and_multiplex_spec_guide.md"
            if not guide_path.exists():
                self._send_json(404, {"error": "circle_guide_not_found", "path": str(guide_path)})
                return
            content = guide_path.read_text(encoding="utf-8")
            qs = parse_qs(parsed.query)
            if (qs.get("download") or ["0"])[0] == "1":
                raw = content.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/markdown; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="ssinfra_social_circle_guide_v3.md"')
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self._send_json(200, {"filename": "ssinfra_social_circle_guide_v3.md", "markdown": content})
            return

        if path == "/v3/presets":
            presets = [
                {
                    "id": "preset_info_superhub",
                    "title": "公域高阶枢纽舆情传播（3层多图 + 8枢纽）",
                    "title_en": "Public High-Degree Hub Cascade (3-Layer + 8 Hubs)",
                    "domain": "info_cascade",
                    "description": "私域社交圈 + 行业职场网 + 8个公域高阶枢纽（25%覆盖），适合测试突发谣言与官方辟谣反事实干预。",
                    "description_en": "Private circles + workplace network + 8 public opinion hubs (25% reach) for rumor cascades & counterfactual fact-checking.",
                    "num_agents": 1200,
                    "total_steps": 12,
                    "model_source": "builtin:YN-9b-Generalist-Final + Qwen3.5-9B",
                    "circles": [
                        {"circle_id": "community_kol", "label": "高阶枢纽 / 权威媒体", "label_en": "Opinion Hubs / Media", "ratio": 0.01, "tier": "tier2_slow", "tau_ent": 0.85},
                        {"circle_id": "doctor_circle", "label": "专业医生/辟谣桥梁", "label_en": "Domain Experts / Bridges", "ratio": 0.12, "tier": "tier1_sys15", "tau_ent": 0.84},
                        {"circle_id": "urban_whitecollar", "label": "城市白领", "label_en": "Urban Professionals", "ratio": 0.37, "tier": "tier1_sys15", "tau_ent": 0.88},
                        {"circle_id": "elderly_wechat", "label": "银发私域群", "label_en": "Senior Private Groups", "ratio": 0.30, "tier": "tier1_sys15", "tau_ent": 0.94},
                        {"circle_id": "rural_village", "label": "基层乡镇群", "label_en": "Township Communities", "ratio": 0.20, "tier": "tier0_rule", "tau_ent": 0.93},
                    ],
                    "layers": [
                        {"name": "private_circle", "topology": "community_small_world", "num_communities": 24, "intra_degree": 8, "inter_degree": 1, "interaction_freq": 1.0, "msg_bytes": 160, "circle_ids": ["urban_whitecollar", "elderly_wechat", "rural_village"]},
                        {"name": "workplace_network", "topology": "community_small_world", "num_communities": 12, "intra_degree": 5, "inter_degree": 1, "interaction_freq": 0.6, "msg_bytes": 140, "circle_ids": ["doctor_circle", "urban_whitecollar"]},
                        {"name": "public_superhub_media", "topology": "scale_free_hub", "hub_count": 8, "hub_follower_ratio": 0.25, "intra_degree": 2, "interaction_freq": 0.85, "msg_bytes": 220, "circle_ids": ["community_kol", "doctor_circle", "urban_whitecollar"]},
                    ],
                    "bridges": [
                        {"name": "work_to_family", "src_layer": "workplace_network", "dst_layer": "private_circle", "bridge_type": "role_bridge", "bridge_ratio": 0.12, "edges_per_bridge": 3, "interaction_freq": 0.5, "msg_bytes": 150},
                        {"name": "kol_to_private", "src_layer": "public_superhub_media", "dst_layer": "private_circle", "bridge_type": "broadcast_channel", "bridge_ratio": 0.06, "edges_per_bridge": 4, "interaction_freq": 0.75, "msg_bytes": 192},
                    ],
                },
                {
                    "id": "preset_fin_bankrun",
                    "title": "区域银行流动性挤兑（央行锚点 + 储户分层）",
                    "title_en": "Regional Bank Liquidity Run (Central Bank Anchor)",
                    "domain": "fin_market_run",
                    "description": "机构投资者锚点 + 企业小微圈 + 杠杆散户与退休储户，支持在第 t=6 步零拷贝分叉央行托底政策。",
                    "description_en": "Institutional anchors + SME owners + retail/retiree depositors with zero-copy counterfactual central-bank backstop at t=6.",
                    "num_agents": 1000,
                    "total_steps": 12,
                    "model_source": "builtin:YN-9b-Generalist-Final + Qwen3.5-9B",
                    "circles": [
                        {"circle_id": "institutional_anchor", "label": "机构/大额存款锚点", "label_en": "Institutional Anchors", "ratio": 0.05, "tier": "tier2_slow", "tau_ent": 0.84},
                        {"circle_id": "small_business", "label": "小微企业主", "label_en": "SME Owners", "ratio": 0.20, "tier": "tier1_sys15", "tau_ent": 0.86},
                        {"circle_id": "middle_household", "label": "普通城镇家庭", "label_en": "Urban Households", "ratio": 0.40, "tier": "tier1_sys15", "tau_ent": 0.89},
                        {"circle_id": "retiree_saver", "label": "保守退休储户", "label_en": "Conservative Retirees", "ratio": 0.20, "tier": "tier1_sys15", "tau_ent": 0.90},
                        {"circle_id": "leveraged_retail", "label": "高杠杆敏感散户", "label_en": "Leveraged Retail", "ratio": 0.15, "tier": "tier1_sys15", "tau_ent": 0.92},
                    ],
                    "layers": [
                        {"name": "depositor_community", "topology": "community_small_world", "num_communities": 20, "intra_degree": 7, "inter_degree": 1, "interaction_freq": 1.0, "msg_bytes": 150, "circle_ids": ["small_business", "middle_household", "retiree_saver", "leveraged_retail"]},
                        {"name": "financial_news_hubs", "topology": "scale_free_hub", "hub_count": 5, "hub_follower_ratio": 0.30, "intra_degree": 2, "interaction_freq": 0.9, "msg_bytes": 210, "circle_ids": ["institutional_anchor", "small_business", "leveraged_retail"]},
                    ],
                    "bridges": [
                        {"name": "institution_signal_bridge", "src_layer": "financial_news_hubs", "dst_layer": "depositor_community", "bridge_type": "broadcast_channel", "bridge_ratio": 0.08, "edges_per_bridge": 3, "interaction_freq": 0.6, "msg_bytes": 180},
                    ],
                },
                {
                    "id": "preset_med_tiered",
                    "title": "医保分级诊疗与基层缺药冲击（社区 + 医疗网）",
                    "title_en": "Tiered Healthcare & Drug Shortage Shock",
                    "domain": "med_jev_care",
                    "description": "模拟基层报销改革与缺药冲击下的就医分流（居家自诊 / 基层卫生院 / 三甲医院），含医保与自费分层。",
                    "description_en": "Models tiered care triage (self-care / primary clinic / tertiary hospital) under reimbursement reform & drug shortage shocks.",
                    "num_agents": 800,
                    "total_steps": 12,
                    "model_source": "builtin:YN-9b-Generalist-Final + Qwen3.5-9B",
                    "circles": [
                        {"circle_id": "doctor_circle", "label": "家庭医生/卫健人员", "label_en": "Family Physicians", "ratio": 0.08, "tier": "tier2_slow", "tau_ent": 0.84},
                        {"circle_id": "young_parent", "label": "育儿家庭", "label_en": "Young Parents", "ratio": 0.22, "tier": "tier1_sys15", "tau_ent": 0.89},
                        {"circle_id": "middle_household", "label": "城镇参保居民", "label_en": "Insured Urban Residents", "ratio": 0.35, "tier": "tier1_sys15", "tau_ent": 0.89},
                        {"circle_id": "elderly_wechat", "label": "慢病老年群体", "label_en": "Chronic-Care Seniors", "ratio": 0.20, "tier": "tier1_sys15", "tau_ent": 0.94},
                        {"circle_id": "rural_village", "label": "县域乡村居民", "label_en": "Rural Residents", "ratio": 0.15, "tier": "tier1_sys15", "tau_ent": 0.93},
                    ],
                    "layers": [
                        {"name": "neighborhood_care", "topology": "community_small_world", "num_communities": 16, "intra_degree": 6, "inter_degree": 1, "interaction_freq": 1.0, "msg_bytes": 160, "circle_ids": ["young_parent", "middle_household", "elderly_wechat", "rural_village"]},
                        {"name": "health_policy_channel", "topology": "scale_free_hub", "hub_count": 4, "hub_follower_ratio": 0.20, "intra_degree": 1, "interaction_freq": 0.5, "msg_bytes": 180, "circle_ids": ["doctor_circle", "young_parent", "elderly_wechat"]},
                    ],
                    "bridges": [
                        {"name": "clinic_referral_bridge", "src_layer": "health_policy_channel", "dst_layer": "neighborhood_care", "bridge_type": "role_bridge", "bridge_ratio": 0.10, "edges_per_bridge": 2, "interaction_freq": 0.4, "msg_bytes": 140},
                    ],
                },
                {
                    "id": "preset_hybrid_100k",
                    "title": "10万级 3-Tier 异构混合社会（云GPU + CPU协同）",
                    "title_en": "100K 3-Tier Hybrid Society (Cloud GPU + CPU)",
                    "domain": "info_cascade",
                    "description": "4个慢思考高阶枢纽 + 320个双系统核心居民 + 100,000向量化大众背景群体，验证高阶枢纽 LocalHubMirror 跨层联动。",
                    "description_en": "4 slow-thinking hubs + 320 dual-system core residents + 100K vectorized background agents validating LocalHubMirror broadcast.",
                    "num_agents": 100324,
                    "total_steps": 12,
                    "model_source": "hybrid:YN-9b-Generalist-Final + Tier0-CSR",
                    "circles": [
                        {"circle_id": "community_kol", "label": "全网高阶枢纽", "label_en": "Global Opinion Hubs", "ratio": 0.0001, "tier": "tier2_slow", "tau_ent": 0.85},
                        {"circle_id": "doctor_circle", "label": "核心专业样本群体", "label_en": "Core Specialist Sample", "ratio": 0.0031, "tier": "tier1_sys15", "tau_ent": 0.84},
                        {"circle_id": "middle_household", "label": "10万级大众背景群体", "label_en": "100K Background Population", "ratio": 0.9968, "tier": "tier0_rule", "tau_ent": 0.92},
                    ],
                    "layers": [
                        {"name": "mass_private_circles", "topology": "community_small_world", "num_communities": 200, "intra_degree": 8, "inter_degree": 2, "interaction_freq": 1.0, "msg_bytes": 40, "circle_ids": ["doctor_circle", "middle_household"]},
                        {"name": "mega_hub_broadcast", "topology": "scale_free_hub", "hub_count": 4, "hub_follower_ratio": 0.25, "intra_degree": 0, "interaction_freq": 1.0, "msg_bytes": 220, "circle_ids": ["community_kol", "doctor_circle"]},
                    ],
                    "bridges": [
                        {"name": "core_to_mass_mirror", "src_layer": "mega_hub_broadcast", "dst_layer": "mass_private_circles", "bridge_type": "broadcast_channel", "bridge_ratio": 0.05, "edges_per_bridge": 2, "interaction_freq": 1.0, "msg_bytes": 64},
                    ],
                },
            ]
            self._send_json(200, {"presets": presets})
            return

        if path.startswith("/results/"):
            rel = path[len("/results/") :].lstrip("/")
            try:
                target = (self.server.results_dir / rel).resolve()
                target.relative_to(self.server.results_dir)
            except Exception:
                self._send_json(403, {"error": "forbidden_path"})
                return
            if not target.exists() or not target.is_file():
                self._send_json(404, {"error": "file_not_found"})
                return
            ext = target.suffix.lower()
            ctype = {
                ".html": "text/html; charset=utf-8",
                ".png": "image/png",
                ".json": "application/json; charset=utf-8",
                ".md": "text/markdown; charset=utf-8",
            }.get(ext, "application/octet-stream")
            self._send_bytes(200, target.read_bytes(), ctype)
            return

        if path == "/v3/feedback":
            fb_file = self.server.results_dir / "community_feedback.json"
            items = []
            if fb_file.exists():
                try:
                    items = json.loads(fb_file.read_text(encoding="utf-8"))
                except Exception:
                    items = []
            public_recent = [
                {
                    "id": it.get("id", ""),
                    "ts": it.get("ts", 0),
                    "category": it.get("category", "feature"),
                    "message": it.get("message", ""),
                }
                for it in items[-6:]
            ]
            self._send_json(200, {
                "contact": {
                    "email": "ssinfra-team@research.org",
                    "github": "https://github.com/ssinfra/ssinfra",
                    "lab": "Social Simulation Infrastructure Group",
                },
                "count": len(items),
                "recent": public_recent,
            })
            return

        if path == "/v1/status":
            owner_tokens = self._extract_owner_tokens()
            st = self.server.engine.get_status(owner_tokens=owner_tokens)
            st["brain_info"] = {
                "hostname": self.server.hostname,
                "lan_ip": self.server.lan_ip,
                "listen_host": self.server.server_address[0],
                "listen_port": self.server.server_address[1],
                "protocol_version": PROTOCOL_VERSION,
                "lease_ttl_sec": self.server.engine.lease_ttl_sec,
            }
            self._send_json(200, st)
            return

        if path.startswith("/v1/chain/head"):
            status = self.server.engine.get_status(owner_tokens=self._extract_owner_tokens())
            self._send_json(200, {"simulations": status["simulations"]})
            return

        if path == "/v2/brain/replicas":
            self._send_json(200, {"replicas": self.server.engine.replica_router.list_replicas()})
            return

        if path.startswith("/v1/sims/") and path.endswith("/outbox"):
            sim_id = path[len("/v1/sims/") : -len("/outbox")].strip("/")
            qs = parse_qs(parsed.query)
            after_h = int((qs.get("after_height") or ["-1"])[0])
            res = self.server.engine.get_outbox_events(
                sim_id, after_height=after_h, owner_tokens=self._extract_owner_tokens()
            )
            if res is None:
                self._send_json(404, {"error": "sim_not_found", "sim_id": sim_id})
                return
            self._send_json(200, res)
            return

        if path.startswith("/v1/sims/") and path.endswith("/export"):
            sim_id = path[len("/v1/sims/") : -len("/export")].strip("/")
            qs = parse_qs(parsed.query)
            fmt = (qs.get("format") or ["csv"])[0]
            try:
                limit = int((qs.get("limit") or ["0"])[0])
            except Exception:
                limit = 0
            code, raw_bytes, ctype, filename, extra_hdrs = self.server.engine.export_simulation_data(
                sim_id=sim_id,
                fmt=fmt,
                owner_tokens=self._extract_owner_tokens(),
                limit=limit,
            )
            hdrs = dict(extra_hdrs)
            if code == 200 and filename:
                hdrs["Content-Disposition"] = f'attachment; filename="{filename}"'
                hdrs["Cache-Control"] = "no-store"
            self._send_bytes(code, raw_bytes, ctype, extra_headers=hdrs)
            return

        if path.startswith("/v1/sims/") and path.endswith("/metrics"):
            sim_id = path[len("/v1/sims/") : -len("/metrics")].strip("/")
            qs = parse_qs(parsed.query)
            deep_verify = (qs.get("verify") or ["0"])[0] == "1"
            metrics = self.server.engine.get_simulation_metrics(
                sim_id, verify_chain=deep_verify, owner_tokens=self._extract_owner_tokens()
            )
            if metrics is None:
                self._send_json(404, {"error": "sim_not_found", "sim_id": sim_id})
                return
            self._send_json(200, metrics)
            return

        if path.startswith("/v1/blobs/"):
            digest = path.split("/v1/blobs/", 1)[1].strip()
            obj = self.server.engine.get_blob(digest)
            if obj is None:
                self._send_json(404, {"error": "blob_not_found"})
                return
            self._send_json(200, {"sha256": digest, "data": obj})
            return

        self._send_json(404, {"error": "not_found", "path": path})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json()
        except Exception as exc:
            self._send_json(400, {"error": "invalid_json", "detail": str(exc)})
            return

        engine = self.server.engine

        # ------------------------------------------------------------------
        # DDD Microservice Gateway (Genese Engine / MAS_Engine_Microservice)
        # ------------------------------------------------------------------
        if path == "/v1/systemone":
            code, res = engine.replica_router.handle_systemone(body)
            self._send_json(code, res)
            return

        if path == "/v2/brain/replicas/register":
            if not self._auth_join_key():
                self._send_json(401, {"error": "invalid_join_key"})
                return
            rec = engine.replica_router.register_replica(
                replica_id=str(body.get("replica_id") or f"rep_{int(time.time()*1000)}"),
                endpoint=str(body["endpoint"]),
                model=str(body.get("model", "med-jev-llama3-8b")),
                protocol=str(body.get("protocol", "openai_compat")),
                device=str(body.get("device", "unknown")),
                precision=str(body.get("precision", "bf16")),
                trust_grade=str(body.get("trust_grade", "A")),
                api_key=str(body.get("api_key", "EMPTY")),
            )
            self._send_json(200, rec)
            return

        if path == "/v2/brain/sync_definitions":
            if not self._auth_join_key():
                self._send_json(401, {"error": "invalid_join_key"})
                return
            res = engine.replica_router.sync_definitions(body.get("definitions", []))
            self._send_json(200, res)
            return

        if path == "/v2/brain/sync_profiles":
            if not self._auth_join_key():
                self._send_json(401, {"error": "invalid_join_key"})
                return
            res = engine.replica_router.sync_profiles(body.get("profiles", []))
            self._send_json(200, res)
            return

        if path == "/v2/brain/decide_batch":
            code, res = engine.replica_router.handle_decide_batch(body)
            self._send_json(code, res)
            return

        if path.startswith("/v1/sims/") and path.endswith("/control"):
            if not self._auth_join_key():
                self._send_json(401, {"error": "invalid_join_key"})
                return
            sim_id = path[len("/v1/sims/") : -len("/control")].strip("/")
            code, res = engine.control_simulation(
                sim_id=sim_id,
                command=str(body.get("command", "")),
                idempotency_key=body.get("idempotency_key"),
                owner_tokens=self._extract_owner_tokens(),
            )
            self._send_json(code, res)
            return

        if path == "/v3/multiplex/preview":
            try:
                parsed_spec = parse_simulation_spec(body, for_preview=True)
                n_display = int(parsed_spec["num_agents"])
                n_req = min(2500, n_display)
                steps = int(parsed_spec["total_steps"])
                import math as _m
                n_workers = max(2, int(body.get("num_workers") or min(64, _m.ceil(n_req / 24))))
                raw_layers = parsed_spec["layers"]
                raw_bridges = parsed_spec["bridges"]
                layers = [
                    GraphLayerSpec(
                        name=str(l.get("name", f"layer_{idx}")),
                        topology=str(l.get("topology", "community_small_world")),
                        num_communities=max(2, min(n_req // 10, int(l.get("num_communities", 16)))),
                        intra_degree=max(0, min(24, int(l.get("intra_degree", 6)))),
                        inter_degree=max(0, min(8, int(l.get("inter_degree", 1)))),
                        hub_count=max(0, min(20, int(l.get("hub_count", 0)))),
                        hub_follower_ratio=max(0.0, min(0.8, float(l.get("hub_follower_ratio", 0.0)))),
                        interaction_freq=max(0.05, min(1.0, float(l.get("interaction_freq", 1.0)))),
                        msg_bytes=max(16, int(l.get("msg_bytes", 160))),
                    )
                    for idx, l in enumerate(raw_layers)
                ]
                bridges = [
                    InterGraphBridgeSpec(
                        name=str(b.get("name", f"bridge_{idx}")),
                        src_layer=str(b.get("src_layer", "")),
                        dst_layer=str(b.get("dst_layer", "")),
                        bridge_type=str(b.get("bridge_type", "role_bridge")),
                        bridge_ratio=max(0.01, min(0.5, float(b.get("bridge_ratio", 0.08)))),
                        edges_per_bridge=max(1, min(12, int(b.get("edges_per_bridge", 2)))),
                        interaction_freq=max(0.05, min(1.0, float(b.get("interaction_freq", 0.5)))),
                        msg_bytes=max(16, int(b.get("msg_bytes", 150))),
                    )
                    for idx, b in enumerate(raw_bridges)
                ]
                spec = (
                    MultiplexGraphSpec(name="preview", num_agents=n_req, layers=layers, bridges=bridges, seed=42)
                    if layers
                    else MultiplexGraphSpec.default_3layer_society(n_req)
                )
                g = build_multiplex_graph(spec)
                p_v2 = partition_multiplex_graph(g, num_workers=n_workers, mode="v2_single_layer", seed=42)
                p_v3 = partition_multiplex_graph(g, num_workers=n_workers, mode="v3_multiplex_hub_strip", seed=42)
                # Compute Stratified Omega* estimate (zero cross-tier inflation!)
                import math as _m
                d_act = g.degree_stats["mean_degree"] * 0.75
                phi = g.degree_stats["phi_hub"]
                h_fac = 1.0 + _m.log2(1.0 + d_act * phi)
                v_fac = 1.0 + _m.log2(1.0 + steps)
                circles = parsed_spec["circles"]
                omega_strat = 0.0
                c_bar = 0.0
                if circles:
                    for c in circles:
                        r = float(c.get("ratio", 0.2))
                        tier = str(c.get("tier", "tier1_sys15"))
                        n_k = max(1, int(round(n_display * r)))
                        if tier == "tier2_slow":
                            ck = estimate_agent_step_flops(9.0e9, 440, 166, 24)
                            hk = h_fac
                        elif tier == "tier1_sys15":
                            ck = estimate_agent_step_flops(9.0e9, 360, 166, 6)
                            hk = h_fac
                        else:
                            ck = 22.0
                            hk = 1.0 + _m.log2(1.0 + min(d_act, 10.0))
                        c_bar += r * ck
                        omega_strat += ck * n_k * steps * hk * v_fac
                else:
                    c_bar = estimate_agent_step_flops(9.0e9, 360, 166, 6)
                    omega_strat = c_bar * n_display * steps * h_fac * v_fac
                self._send_json(
                    200,
                    {
                        "sampled_preview_n": n_req,
                        "is_sampled": n_display > n_req,
                        "target_n": n_display,
                        "total_static_edges": g.total_logical_edges(),
                        "degree_stats": g.degree_stats,
                        "v2_cut_ratio": round(p_v2.weighted_cut_ratio, 4),
                        "v3_cut_ratio": round(p_v3.weighted_cut_ratio, 4),
                        "stripped_hubs": len(p_v3.stripped_hubs),
                        "horizontal_coupling_factor": round(h_fac, 3),
                        "vertical_memory_factor": round(v_fac, 3),
                        "estimated_omega_simflops": omega_strat,
                        "frontier_x": c_bar * v_fac,
                        "frontier_y": n_display * h_fac,
                    },
                )
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        # Worker lifecycle control endpoint (Pause / Resume / Stop / Hard Kill / Rejoin)
        if path.startswith("/v1/workers/") and path.endswith("/control"):
            if not self._auth_join_key():
                self._send_json(401, {"error": "invalid_join_key"})
                return
            wid = path[len("/v1/workers/") : -len("/control")].strip("/")
            try:
                res = self.server.demo_worker_action(
                    worker_id=wid,
                    action=str(body.get("action", "")),
                )
                self._send_json(200, res)
            except KeyError as exc:
                self._send_json(404, {"error": str(exc)})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        # Interactive Demo Sandbox & Community Feedback endpoints
        if path == "/v3/feedback":
            fb_type = str(body.get("category") or "feature").strip()[:40]
            message = str(body.get("message") or "").strip()
            contact = str(body.get("contact") or "").strip()[:160]
            if not message or len(message) < 3:
                self._send_json(400, {"error": "Feedback message is required (at least 3 characters)."})
                return
            if len(message) > 2000:
                message = message[:2000]
            ticket_id = f"FB-{str(int(time.time()))[-6:]}"
            entry = {
                "ticket_id": ticket_id,
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "category": fb_type,
                "message": message,
                "contact": contact,
            }
            fb_file = self.server.results_dir / "community_feedback.json"
            fb_file.parent.mkdir(parents=True, exist_ok=True)
            items = []
            if fb_file.exists():
                try:
                    items = json.loads(fb_file.read_text(encoding="utf-8"))
                except Exception:
                    items = []
            items.append(entry)
            fb_file.write_text(json.dumps(items[-200:], ensure_ascii=False, indent=2), encoding="utf-8")
            self._send_json(200, {"ok": True, "ticket_id": ticket_id, "entry": entry})
            return

        if path in ("/v2/demo/launch_concurrent", "/v1/demo/launch_concurrent"):
            if not self._auth_join_key():
                self._send_json(401, {"error": "invalid_join_key"})
                return
            try:
                steps = max(4, min(120, int(body.get("total_steps", 24))))
                res = self.server.launch_concurrent_demo_suite(total_steps=steps)
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if path in ("/v1/demo/spawn_worker", "/v2/demo/spawn_worker"):
            if not self._auth_join_key():
                self._send_json(401, {"error": "invalid_join_key"})
                return
            try:
                res = self.server.spawn_demo_worker(body)
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if path == "/v1/demo/worker_action":
            if not self._auth_join_key():
                self._send_json(401, {"error": "invalid_join_key"})
                return
            try:
                res = self.server.demo_worker_action(
                    worker_id=str(body.get("worker_id", "")),
                    action=str(body.get("action", "")),
                )
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        # Admin / Simulation submission endpoints
        if path == "/v1/sims/create":
            if not self._auth_join_key():
                self._send_json(401, {"error": "invalid_join_key"})
                return
            try:
                validated = parse_simulation_spec(body, for_preview=False)
                res = engine.create_simulation(validated)
                alias = res.get("public_alias") or "ANON"
                is_anon = res.get("visibility") == "anonymous"
                full_summary = f"发布任务 {res.get('sim_id')} (N={validated['num_agents']}, S={validated['staleness_window_s']}, hash={res.get('spec_hash')}, 边切率={res.get('partition',{}).get('cut_ratio')})"
                pub_summary = f"发布匿名任务 #{alias} (N={validated['num_agents']}, S={validated['staleness_window_s']})" if is_anon else full_summary
                engine.record_protocol_event(
                    self.client_address[0],
                    "POST",
                    path,
                    200,
                    full_summary,
                    sim_id=str(res.get("sim_id") or ""),
                    public_summary=pub_summary,
                )
                self._send_json(200, res)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if path == "/v1/sims/fork":
            if not self._auth_join_key():
                self._send_json(401, {"error": "invalid_join_key"})
                return
            try:
                owner_toks = self._extract_owner_tokens()
                t_fk = time.time()
                res = engine.fork_simulation(
                    parent_sim_id=body["parent_sim_id"],
                    new_sim_id=body.get("new_sim_id", ""),
                    from_block_height=int(body["from_block_height"]),
                    intervention_overlay=body.get("intervention_overlay"),
                    extra_steps=int(body.get("extra_steps", 3)),
                    owner_tokens=owner_toks,
                )
                fk_ms = round((time.time() - t_fk) * 1000.0, 1)
                is_anon = res.get("visibility") == "anonymous"
                alias = res.get("public_alias") or "ANON"
                full_sum = f"零拷贝分叉 {res.get('sim_id')} <- #{res.get('from_block_height')} ({fk_ms} ms)"
                pub_sum = f"匿名零拷贝分叉 #{alias} <- #{res.get('from_block_height')} ({fk_ms} ms)" if is_anon else full_sum
                engine.record_protocol_event(
                    self.client_address[0],
                    "POST",
                    path,
                    200,
                    full_sum,
                    sim_id=str(res.get("sim_id") or ""),
                    public_summary=pub_sum,
                )
                self._send_json(200, res)
            except PermissionError as exc:
                self._send_json(403, {"error": "anonymous_fork_requires_owner_token", "detail": str(exc)})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        # Worker registration (uses join_key)
        if path == "/v1/workers/register":
            if not self._auth_join_key():
                self._send_json(401, {"error": "invalid_join_key"})
                return
            res = engine.register_worker(body, client_ip=self.client_address[0])
            ws = engine.workers.get(res["worker_id"])
            src = ws.endpoint_addr if ws else self.client_address[0]
            engine.record_protocol_event(
                src,
                "POST",
                path,
                200,
                f"节点入网 {body.get('node_name')} -> 下发 Canary 准入考卷",
            )
            self._send_json(200, res)
            return

        # Worker-authenticated endpoints
        worker_id = self._auth_worker()
        if not worker_id:
            self._send_json(401, {"error": "unauthorized_worker_token"})
            return

        ws_cur = engine.workers.get(worker_id)
        w_src = ws_cur.endpoint_addr if ws_cur else self.client_address[0]
        w_name = ws_cur.manifest.node_name if ws_cur else worker_id

        if path == "/v1/workers/calibrate":
            try:
                res = engine.calibrate_worker(worker_id, body)
                rep = res.get("calibration_report") or {}
                st_str = res.get("status", "UNKNOWN")
                code_log = 200 if st_str == "ACTIVE" else 422
                engine.record_protocol_event(
                    w_src,
                    "POST",
                    path,
                    code_log,
                    f"{w_name} 金丝雀准入 -> {st_str} (Grade {rep.get('trust_grade','REJECT')}, JSD={rep.get('mean_jsd_vs_ref','-')})",
                )
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if path == "/v1/workers/drain":
            res = engine.drain_worker(worker_id)
            engine.record_protocol_event(w_src, "POST", path, 200, f"{w_name} 优雅排水 (DRAINING)")
            self._send_json(200, res)
            return

        if path == "/v1/workers/leave":
            res = engine.leave_worker(worker_id)
            engine.record_protocol_event(
                w_src,
                "POST",
                path,
                200,
                f"{w_name} 优雅退池 (OFFLINE, 释放租约={res.get('released_leases',0)})",
            )
            self._send_json(200, res)
            return

        if path == "/v1/tasks/pull":
            res = engine.pull_tasks(worker_id, body)
            leases = res.get("leases") or []
            if leases:
                ls0 = leases[0]
                ls_sid = str(ls0.get("sim_id") or "")
                sim_obj = engine.sims.get(ls_sid)
                pub_sum = (
                    f"{w_name} 领单 匿名#{sim_obj.public_alias} {ls0.get('shard_id')}@step{ls0.get('target_step')}"
                    if (sim_obj and sim_obj.visibility == "anonymous")
                    else None
                )
                engine.record_protocol_event(
                    w_src,
                    "POST",
                    path,
                    200,
                    f"{w_name} 领单 {ls0.get('shard_id')}@step{ls0.get('target_step')} (fencing_token={ls0.get('fencing_token')})",
                    sim_id=ls_sid,
                    public_summary=pub_sum,
                )
            self._send_json(200, res)
            return

        if path == "/v1/leases/heartbeat":
            res = engine.heartbeat_lease(worker_id, str(body.get("lease_id", "")))
            self._send_json(200 if res.get("ok") else 409, res)
            return

        if path == "/v1/tx/submit":
            code, res = engine.submit_tx(worker_id, body)
            tx_sid = str(body.get("sim_id") or "")
            sim_obj = engine.sims.get(tx_sid)
            pub_sum = (
                f"{w_name} 提交 匿名#{sim_obj.public_alias} {body.get('shard_id')}@step{body.get('target_step')} -> {res.get('status', res.get('error','ok'))}"
                if (sim_obj and sim_obj.visibility == "anonymous")
                else None
            )
            engine.record_protocol_event(
                w_src,
                "POST",
                path,
                code,
                f"{w_name} 提交 {body.get('shard_id')}@step{body.get('target_step')} (token={body.get('fencing_token')}) -> {res.get('status', res.get('error','ok'))}",
                sim_id=tx_sid,
                public_summary=pub_sum,
            )
            self._send_json(code, res)
            return

        self._send_json(404, {"error": "not_found", "path": path})


def start_coordinator_server(
    host: str = "0.0.0.0",
    port: int = 9000,
    data_dir: str = "./ssinfra_data",
    join_key: str = "lab_secret_2026",
    lease_ttl_sec: int = 30,
    block_interval_sec: float = 3.0,
    domain: str = "generic",
    results_dir: Optional[str] = None,
) -> Tuple[CoordinatorHTTPServer, CoordinatorEngine]:
    engine = CoordinatorEngine(
        data_dir=Path(data_dir),
        join_key=join_key,
        lease_ttl_sec=lease_ttl_sec,
        block_interval_sec=block_interval_sec,
        domain=domain,
    )
    httpd = CoordinatorHTTPServer(
        (host, port),
        engine,
        results_dir=Path(results_dir) if results_dir else Path("results"),
    )
    return httpd, engine
