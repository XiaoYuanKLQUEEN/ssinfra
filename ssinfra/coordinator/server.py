"""Lightweight Multi-Threaded HTTP REST Server for Protocol v0.2 (stdlib only)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

from ssinfra import PROTOCOL_VERSION
from ssinfra.coordinator.scheduler import CoordinatorEngine


class CoordinatorHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address: Tuple[str, int], engine: CoordinatorEngine) -> None:
        self.engine = engine
        super().__init__(server_address, CoordinatorRequestHandler)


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

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/health":
            self._send_json(200, {"ok": True, "protocol_version": PROTOCOL_VERSION})
            return

        if path == "/v1/status":
            self._send_json(200, self.server.engine.get_status())
            return

        if path.startswith("/v1/chain/head"):
            status = self.server.engine.get_status()
            self._send_json(200, {"simulations": status["simulations"]})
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

        # Admin / Simulation submission endpoints
        if path == "/v1/sims/create":
            if not self._auth_join_key():
                self._send_json(401, {"error": "invalid_join_key"})
                return
            try:
                res = engine.create_simulation(body)
                self._send_json(200, res)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if path == "/v1/sims/fork":
            if not self._auth_join_key():
                self._send_json(401, {"error": "invalid_join_key"})
                return
            try:
                res = engine.fork_simulation(
                    parent_sim_id=body["parent_sim_id"],
                    new_sim_id=body["new_sim_id"],
                    from_block_height=int(body["from_block_height"]),
                    intervention_overlay=body.get("intervention_overlay"),
                    extra_steps=int(body.get("extra_steps", 3)),
                )
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        # Worker registration (uses join_key)
        if path == "/v1/workers/register":
            if not self._auth_join_key():
                self._send_json(401, {"error": "invalid_join_key"})
                return
            res = engine.register_worker(body)
            self._send_json(200, res)
            return

        # Worker-authenticated endpoints
        worker_id = self._auth_worker()
        if not worker_id:
            self._send_json(401, {"error": "unauthorized_worker_token"})
            return

        if path == "/v1/workers/calibrate":
            try:
                res = engine.calibrate_worker(worker_id, body)
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if path == "/v1/workers/drain":
            res = engine.drain_worker(worker_id)
            self._send_json(200, res)
            return

        if path == "/v1/tasks/pull":
            res = engine.pull_tasks(worker_id, body)
            self._send_json(200, res)
            return

        if path == "/v1/leases/heartbeat":
            res = engine.heartbeat_lease(worker_id, str(body.get("lease_id", "")))
            self._send_json(200 if res.get("ok") else 409, res)
            return

        if path == "/v1/tx/submit":
            code, res = engine.submit_tx(worker_id, body)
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
) -> Tuple[CoordinatorHTTPServer, CoordinatorEngine]:
    engine = CoordinatorEngine(
        data_dir=Path(data_dir),
        join_key=join_key,
        lease_ttl_sec=lease_ttl_sec,
        block_interval_sec=block_interval_sec,
    )
    httpd = CoordinatorHTTPServer((host, port), engine)
    return httpd, engine
