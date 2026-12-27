"""ssinfra v4 Real Multi-Process TCP Transport with Token-Bucket WAN Shaping & RTT Emulation.

Replaces analytical `bytes / wan_bps` estimates with genuine OS kernel TCP sockets across
separate Python worker/coordinator/central-memory processes:
  - Length-prefixed binary framing over persistent TCP connections
  - Token-bucket egress bandwidth pacing (e.g., 20/50/100/1000 Mbps) + RTT propagation delay
  - Exact byte, frame, and real wall-clock critical-path telemetry
"""

from __future__ import annotations

import socket
import struct
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple


_HDR = struct.Struct("!I")


class TokenBucketPacer:
    """Thread-safe token-bucket rate limiter pacing real TCP socket writes."""

    def __init__(self, bandwidth_mbps: float, rtt_ms: float = 0.0, burst_bytes: int = 65536) -> None:
        self.bandwidth_mbps = float(bandwidth_mbps)
        self.bytes_per_sec = (self.bandwidth_mbps * 1e6) / 8.0 if bandwidth_mbps > 0 else 0.0
        self.one_way_delay_s = max(0.0, float(rtt_ms) / 2000.0)
        self.burst_bytes = max(4096, int(burst_bytes))
        self._tokens = float(self.burst_bytes)
        self._last_ts = time.perf_counter()
        self._lock = threading.Lock()

    def pace_frame(self, num_bytes: int, apply_rtt: bool = True) -> None:
        if apply_rtt and self.one_way_delay_s > 0.0:
            time.sleep(self.one_way_delay_s)
        if self.bytes_per_sec <= 0.0 or num_bytes <= 0:
            return
        remaining = float(num_bytes)
        while remaining > 0.0:
            with self._lock:
                now = time.perf_counter()
                elapsed = max(0.0, now - self._last_ts)
                self._last_ts = now
                self._tokens = min(float(self.burst_bytes), self._tokens + elapsed * self.bytes_per_sec)
                if self._tokens >= remaining:
                    self._tokens -= remaining
                    return
                if self._tokens > 0.0:
                    remaining -= self._tokens
                    self._tokens = 0.0
                wait_s = min(0.02, remaining / self.bytes_per_sec)
            if wait_s > 0.0002:
                time.sleep(wait_s)


def _recv_exact(conn: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def send_framed(conn: socket.socket, payload: bytes, pacer: Optional[TokenBucketPacer] = None) -> int:
    """Send a length-prefixed frame over a real OS TCP socket (optionally paced)."""
    wire = _HDR.pack(len(payload)) + payload
    if pacer is not None:
        pacer.pace_frame(len(wire), apply_rtt=True)
    conn.sendall(wire)
    return len(wire)


def recv_framed(conn: socket.socket) -> Optional[Tuple[bytes, int]]:
    """Receive one length-prefixed frame from a real OS TCP socket."""
    hdr = _recv_exact(conn, _HDR.size)
    if hdr is None:
        return None
    (length,) = _HDR.unpack(hdr)
    body = _recv_exact(conn, length)
    if body is None:
        return None
    return body, _HDR.size + length


class FramedTCPServer:
    """Lightweight multi-threaded real TCP framed server for Worker / Coordinator / Memory processes."""

    def __init__(
        self,
        host: str,
        port: int,
        handler: Callable[[bytes], bytes],
        pacer: Optional[TokenBucketPacer] = None,
    ) -> None:
        self.host = host
        self.port = port
        self.handler = handler
        self.pacer = pacer
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self.bound_port = int(self._sock.getsockname()[1])
        self._sock.listen(64)
        self._sock.settimeout(0.5)
        self._stop = threading.Event()
        self.bytes_rx = 0
        self.bytes_tx = 0
        self.frames_rx = 0
        self._stat_lock = threading.Lock()
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)

    def start(self) -> int:
        self._thread.start()
        return self.bound_port

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                threading.Thread(target=self._handle_conn, args=(conn,), daemon=True).start()
            except socket.timeout:
                continue
            except OSError:
                break

    def _handle_conn(self, conn: socket.socket) -> None:
        try:
            while not self._stop.is_set():
                got = recv_framed(conn)
                if got is None:
                    break
                body, n_rx = got
                resp = self.handler(body)
                n_tx = send_framed(conn, resp, pacer=self.pacer)
                with self._stat_lock:
                    self.bytes_rx += n_rx
                    self.bytes_tx += n_tx
                    self.frames_rx += 1
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def stop(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass


class PersistentTCPClient:
    """Persistent TCP client with real framing, pacing, and byte counters."""

    def __init__(self, host: str, port: int, pacer: Optional[TokenBucketPacer] = None) -> None:
        self.host = host
        self.port = port
        self.pacer = pacer
        self._sock = socket.create_connection((host, port), timeout=15.0)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._lock = threading.Lock()
        self.bytes_tx = 0
        self.bytes_rx = 0
        self.frames_tx = 0

    def request(self, payload: bytes) -> bytes:
        with self._lock:
            n_tx = send_framed(self._sock, payload, pacer=self.pacer)
            got = recv_framed(self._sock)
            if got is None:
                raise ConnectionError(f"TCP peer closed on {self.host}:{self.port}")
            resp, n_rx = got
            self.bytes_tx += n_tx
            self.bytes_rx += n_rx
            self.frames_tx += 1
            return resp

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass
