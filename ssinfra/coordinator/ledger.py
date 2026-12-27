"""Blockchain-inspired Merkle Delta State Chain + WAL Crash Recovery + Counterfactual Forking.

Storage layout under `<data_dir>/<sim_id>/`:
  - HEAD                     : 64-byte latest block_hash updated via fsync + atomic os.replace
  - blobs/<sha256>.zjson     : zlib-compressed immutable content-addressed blobs (profiles/globals)
  - wal/pending_txs.wal      : [4B len][UTF-8 JSON][4B CRC32] append-only write-ahead log
  - blocks/block_00000000.json : hash-linked SimulationBlock headers + tx_ids
  - state_trie.sqlite        : 16-ary sparse Merkle Trie + indexed agent step snapshots

Zero cryptocurrency/consensus bloat: pure crash-safe, compact, auditable state engineering.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import struct
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zlib

from ssinfra.protocol.schemas import (
    DecisionTx,
    SimulationBlock,
    canonical_json_bytes,
    sha256_bytes,
    sha256_json,
)

GENESIS_PREV_HASH = "0" * 64


def compute_merkle_root(hashes: Sequence[str]) -> str:
    """Standard binary Merkle root over an ordered sequence of hex hashes."""
    if not hashes:
        return sha256_bytes(b"EMPTY_MERKLE_ROOT")
    level = list(hashes)
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        next_level: List[str] = []
        for i in range(0, len(level), 2):
            combined = (level[i] + level[i + 1]).encode("ascii")
            next_level.append(sha256_bytes(combined))
        level = next_level
    return level[0]


class MerkleStateLedger:
    """Crash-safe incremental state ledger for a single simulation experiment."""

    def __init__(self, root_dir: Path, sim_id: str) -> None:
        self.sim_id = sim_id
        self.sim_dir = Path(root_dir) / sim_id
        self.blobs_dir = self.sim_dir / "blobs"
        self.wal_dir = self.sim_dir / "wal"
        self.blocks_dir = self.sim_dir / "blocks"
        self.head_path = self.sim_dir / "HEAD"
        self.wal_path = self.wal_dir / "pending_txs.wal"
        self.meta_path = self.sim_dir / "sim_meta.json"
        self.db_path = self.sim_dir / "state_trie.sqlite"
        self._lock = threading.RLock()
        self._head_block_cache: Optional[SimulationBlock] = None

        for d in (self.blobs_dir, self.wal_dir, self.blocks_dir):
            d.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._init_db()

    def _init_db(self) -> None:
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trie_nodes (
                    node_hash TEXT PRIMARY KEY,
                    payload TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_states (
                    agent_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    block_height INTEGER NOT NULL,
                    state_hash TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    PRIMARY KEY (agent_id, step)
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tx_records (
                    tx_id TEXT PRIMARY KEY,
                    block_height INTEGER NOT NULL,
                    shard_id TEXT NOT NULL,
                    target_step INTEGER NOT NULL,
                    worker_id TEXT NOT NULL,
                    tx_json TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_agent_states_block
                ON agent_states (agent_id, block_height);
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS blobs (
                    sha256 TEXT PRIMARY KEY,
                    zdata BLOB NOT NULL
                );
                """
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Content-addressed immutable blobs (profiles, global contexts)
    # ------------------------------------------------------------------
    def put_blob(self, obj: Any) -> str:
        raw = canonical_json_bytes(obj)
        digest = sha256_bytes(raw)
        compressed = zlib.compress(raw, level=4)
        with self._lock:
            with self._conn:
                self._conn.execute(
                    "INSERT OR IGNORE INTO blobs (sha256, zdata) VALUES (?, ?)",
                    (digest, compressed),
                )
        return digest

    def put_blobs_bulk(self, objs: Dict[str, Any]) -> Dict[str, str]:
        """Store thousands of immutable content-addressed blobs in one atomic SQLite transaction."""
        rows: List[Tuple[str, bytes]] = []
        hashes: Dict[str, str] = {}
        for key, obj in objs.items():
            raw = canonical_json_bytes(obj)
            digest = sha256_bytes(raw)
            hashes[key] = digest
            rows.append((digest, zlib.compress(raw, level=4)))
        with self._lock:
            with self._conn:
                self._conn.executemany(
                    "INSERT OR IGNORE INTO blobs (sha256, zdata) VALUES (?, ?)",
                    rows,
                )
        return hashes

    def get_blob(self, digest: str) -> Optional[Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT zdata FROM blobs WHERE sha256 = ?", (digest,)
            ).fetchone()
        if row is not None:
            return json.loads(zlib.decompress(row[0]).decode("utf-8"))
        path = self.blobs_dir / f"{digest}.zjson"
        if not path.exists():
            return None
        with open(path, "rb") as f:
            raw = zlib.decompress(f.read())
        return json.loads(raw.decode("utf-8"))

    # ------------------------------------------------------------------
    # Simulation metadata
    # ------------------------------------------------------------------
    def save_sim_meta(self, meta: Dict[str, Any]) -> None:
        raw = json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8")
        tmp = self.sim_dir / "sim_meta.json.tmp"
        with open(tmp, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.meta_path)

    def load_sim_meta(self) -> Optional[Dict[str, Any]]:
        if not self.meta_path.exists():
            return None
        with open(self.meta_path, "r", encoding="utf-8") as f:
            return json.load(f)

    # ------------------------------------------------------------------
    # Write-Ahead Log (WAL) with CRC32 torn-tail protection
    # ------------------------------------------------------------------
    def append_wal(self, tx: DecisionTx) -> None:
        payload = canonical_json_bytes(tx.to_dict())
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        frame = struct.pack(">I", len(payload)) + payload + struct.pack(">I", crc)
        with self._lock:
            with open(self.wal_path, "ab") as f:
                f.write(frame)
                f.flush()
                os.fsync(f.fileno())

    def read_and_repair_wal(self) -> Tuple[List[DecisionTx], int]:
        """Read all valid CRC32 frames from WAL; truncate any torn/corrupt tail safely."""
        with self._lock:
            if not self.wal_path.exists():
                return [], 0
            data = self.wal_path.read_bytes()
            pos = 0
            valid_txs: List[DecisionTx] = []
            corrupt_bytes = 0
            total_len = len(data)

            while pos < total_len:
                if pos + 8 > total_len:
                    corrupt_bytes = total_len - pos
                    break
                length = struct.unpack(">I", data[pos : pos + 4])[0]
                end = pos + 4 + length + 4
                if end > total_len:
                    corrupt_bytes = total_len - pos
                    break
                payload = data[pos + 4 : pos + 4 + length]
                stored_crc = struct.unpack(">I", data[pos + 4 + length : end])[0]
                calc_crc = zlib.crc32(payload) & 0xFFFFFFFF
                if stored_crc != calc_crc:
                    corrupt_bytes = total_len - pos
                    break
                try:
                    tx = DecisionTx.from_dict(json.loads(payload.decode("utf-8")))
                    valid_txs.append(tx)
                except Exception:
                    corrupt_bytes = total_len - pos
                    break
                pos = end

            if corrupt_bytes > 0:
                with open(self.wal_path, "r+b") as f:
                    f.truncate(pos)
                    f.flush()
                    os.fsync(f.fileno())

            return valid_txs, corrupt_bytes

    def clear_wal(self) -> None:
        with self._lock:
            with open(self.wal_path, "wb") as f:
                f.flush()
                os.fsync(f.fileno())

    # ------------------------------------------------------------------
    # Sparse 16-ary Incremental Merkle State Trie
    # ------------------------------------------------------------------
    def _update_sparse_trie(
        self,
        prev_root: str,
        updates: Dict[str, str],
        cur: sqlite3.Cursor,
    ) -> str:
        """Apply incremental agent state hash updates to a 16-ary sparse Merkle Trie (depth=4)."""
        depth = 4  # 16^4 = 65,536 buckets; only modified branches written per block
        node_cache: Dict[str, Dict[str, str]] = {}

        def _load_node(h: str) -> Dict[str, str]:
            if not h or h == GENESIS_PREV_HASH:
                return {}
            if h in node_cache:
                return dict(node_cache[h])
            row = cur.execute("SELECT payload FROM trie_nodes WHERE node_hash=?", (h,)).fetchone()
            if not row:
                return {}
            parsed = json.loads(row[0])
            node_cache[h] = parsed
            return dict(parsed)

        def _save_node(mapping: Dict[str, str]) -> str:
            raw = canonical_json_bytes(mapping)
            h = sha256_bytes(raw)
            cur.execute(
                "INSERT OR IGNORE INTO trie_nodes (node_hash, payload) VALUES (?, ?)",
                (h, raw.decode("utf-8")),
            )
            node_cache[h] = mapping
            return h

        def _insert_batch(node_hash: str, items: List[Tuple[str, str, str]], level: int) -> str:
            node = _load_node(node_hash)
            if level == depth:
                for agent_id, _path_key, leaf_hash in items:
                    node[agent_id] = leaf_hash
                return _save_node(node)

            buckets: Dict[str, List[Tuple[str, str, str]]] = {}
            for item in items:
                nibble = item[1][level]
                buckets.setdefault(nibble, []).append(item)
            for nibble, sub_items in sorted(buckets.items()):
                child_hash = node.get(nibble, "")
                node[nibble] = _insert_batch(child_hash, sub_items, level + 1)
            return _save_node(node)

        if not updates:
            return prev_root or _save_node({})

        keyed_items = [
            (aid, sha256_bytes(aid.encode("utf-8"))[:depth], state_hash)
            for aid, state_hash in sorted(updates.items())
        ]
        return _insert_batch(prev_root, keyed_items, 0)

    # ------------------------------------------------------------------
    # Blocks, Genesis, Sealing & Verification
    # ------------------------------------------------------------------
    def _write_head(self, block_hash: str) -> None:
        tmp = self.sim_dir / "HEAD.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(block_hash.strip() + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.head_path)

    def _block_path(self, height: int) -> Path:
        return self.blocks_dir / f"block_{height:08d}.json"

    def get_head_block(self) -> Optional[SimulationBlock]:
        with self._lock:
            if self._head_block_cache is not None:
                return self._head_block_cache
            if not self.head_path.exists():
                return None
            head_hash = self.head_path.read_text(encoding="utf-8").strip()
            blocks = sorted(self.blocks_dir.glob("block_*.json"), reverse=True)
            for bp in blocks:
                blk = SimulationBlock.from_dict(json.loads(bp.read_text(encoding="utf-8")))
                if blk.block_hash == head_hash:
                    self._head_block_cache = blk
                    return blk
            return None

    def get_block(self, height: int) -> Optional[SimulationBlock]:
        bp = self._block_path(height)
        if not bp.exists():
            return None
        return SimulationBlock.from_dict(json.loads(bp.read_text(encoding="utf-8")))

    def create_genesis(
        self,
        initial_states: Dict[str, Dict[str, Any]],
        staleness_window_s: int,
        prev_block_hash: str = GENESIS_PREV_HASH,
        fork_meta: Optional[Dict[str, Any]] = None,
    ) -> SimulationBlock:
        with self._lock:
            state_hashes: Dict[str, str] = {}
            with self._conn:
                cur = self._conn.cursor()
                for aid, st in sorted(initial_states.items()):
                    st_hash = sha256_json(st)
                    state_hashes[aid] = st_hash
                    cur.execute(
                        """
                        INSERT OR REPLACE INTO agent_states
                        (agent_id, step, block_height, state_hash, state_json)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (aid, int(st.get("step", 0)), 0, st_hash, canonical_json_bytes(st).decode("utf-8")),
                    )
                state_root = self._update_sparse_trie("", state_hashes, cur)

            blk = SimulationBlock(
                sim_id=self.sim_id,
                block_height=0,
                prev_block_hash=prev_block_hash,
                timestamp_ms=int(time.time() * 1000),
                staleness_window_s=staleness_window_s,
                watermark_min_step=0,
                tx_ids=[],
                tx_root=compute_merkle_root([]),
                state_root=state_root,
                provenance_summary={},
                fork_meta=fork_meta,
            )
            blk.block_hash = blk.compute_block_hash()
            self._persist_block_atomic(blk)
            return blk

    def _persist_block_atomic(self, blk: SimulationBlock) -> None:
        bp = self._block_path(blk.block_height)
        tmp = self.blocks_dir / f"block_{blk.block_height:08d}.tmp"
        raw = json.dumps(blk.to_dict(), indent=2, ensure_ascii=False).encode("utf-8")
        with open(tmp, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, bp)
        self._write_head(blk.block_hash)
        self._head_block_cache = blk

    def seal_block(
        self,
        txs: List[DecisionTx],
        updated_agent_states: Dict[str, Dict[str, Any]],
        watermark_min_step: int,
        staleness_window_s: int,
    ) -> SimulationBlock:
        """Atomically pack validated Mempool DecisionTxs into the next SimulationBlock."""
        with self._lock:
            head = self.get_head_block()
            if head is None:
                raise RuntimeError("Genesis block missing; cannot seal block.")

            # Canonical deterministic ordering regardless of async arrival order
            ordered_txs = sorted(txs, key=lambda t: (t.target_step, t.shard_id, t.tx_id))
            next_height = head.block_height + 1
            tx_ids = [t.tx_id for t in ordered_txs]
            provenance: Dict[str, int] = {}
            for t in ordered_txs:
                tier = str(t.telemetry.get("provider_type", "unknown"))
                provenance[tier] = provenance.get(tier, 0) + len(t.decisions)

            state_updates: Dict[str, str] = {}
            with self._conn:
                cur = self._conn.cursor()
                for t in ordered_txs:
                    cur.execute(
                        """
                        INSERT OR REPLACE INTO tx_records
                        (tx_id, block_height, shard_id, target_step, worker_id, tx_json)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            t.tx_id,
                            next_height,
                            t.shard_id,
                            t.target_step,
                            t.worker_id,
                            canonical_json_bytes(t.to_dict()).decode("utf-8"),
                        ),
                    )
                for aid, st in sorted(updated_agent_states.items()):
                    st_hash = sha256_json(st)
                    state_updates[aid] = st_hash
                    cur.execute(
                        """
                        INSERT OR REPLACE INTO agent_states
                        (agent_id, step, block_height, state_hash, state_json)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            aid,
                            int(st["step"]),
                            next_height,
                            st_hash,
                            canonical_json_bytes(st).decode("utf-8"),
                        ),
                    )
                new_state_root = self._update_sparse_trie(head.state_root, state_updates, cur)

            blk = SimulationBlock(
                sim_id=self.sim_id,
                block_height=next_height,
                prev_block_hash=head.block_hash,
                timestamp_ms=int(time.time() * 1000),
                staleness_window_s=staleness_window_s,
                watermark_min_step=watermark_min_step,
                tx_ids=tx_ids,
                tx_root=compute_merkle_root(tx_ids),
                state_root=new_state_root,
                provenance_summary=provenance,
            )
            blk.block_hash = blk.compute_block_hash()
            self._persist_block_atomic(blk)
            self.clear_wal()
            return blk

    def get_agent_state_snapshot(
        self,
        agent_id: str,
        max_step: int,
        max_block_height: int,
    ) -> Optional[Dict[str, Any]]:
        """Dual-clock causal snapshot read: latest state <= max_step committed by max_block_height."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT state_json FROM agent_states
                WHERE agent_id = ? AND step <= ? AND block_height <= ?
                ORDER BY step DESC LIMIT 1
                """,
                (agent_id, max_step, max_block_height),
            ).fetchone()
            if not row:
                return None
            return json.loads(row[0])

    def get_all_latest_states(self, max_block_height: Optional[int] = None) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            if max_block_height is None:
                rows = self._conn.execute(
                    """
                    SELECT a.agent_id, a.state_json
                    FROM agent_states a
                    INNER JOIN (
                        SELECT agent_id, MAX(step) AS max_step
                        FROM agent_states GROUP BY agent_id
                    ) m ON a.agent_id = m.agent_id AND a.step = m.max_step
                    """
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT a.agent_id, a.state_json
                    FROM agent_states a
                    INNER JOIN (
                        SELECT agent_id, MAX(step) AS max_step
                        FROM agent_states WHERE block_height <= ? GROUP BY agent_id
                    ) m ON a.agent_id = m.agent_id AND a.step = m.max_step
                    WHERE a.block_height <= ?
                    """,
                    (max_block_height, max_block_height),
                ).fetchall()
            return {aid: json.loads(js) for aid, js in rows}

    def query_committed_decisions(
        self,
        limit: int = 0,
        step: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Extract real committed agent decision records directly from persisted tx_records.

        Never synthesizes or fabricates decisions. When `limit <= 0`, exports ALL committed
        decisions (up to a safety cap of 100,000 rows). When `limit > 0` and total exceeds
        `limit`, performs deterministic stride sampling and returns `(rows, total_count)`.
        """
        with self._lock:
            if step is not None:
                tx_rows = self._conn.execute(
                    """
                    SELECT block_height, shard_id, target_step, worker_id, tx_id, tx_json
                    FROM tx_records
                    WHERE target_step = ?
                    ORDER BY target_step ASC, block_height ASC, shard_id ASC, tx_id ASC
                    """,
                    (int(step),),
                ).fetchall()
            else:
                tx_rows = self._conn.execute(
                    """
                    SELECT block_height, shard_id, target_step, worker_id, tx_id, tx_json
                    FROM tx_records
                    ORDER BY target_step ASC, block_height ASC, shard_id ASC, tx_id ASC
                    """
                ).fetchall()

        parsed_txs: List[Tuple[int, str, int, str, str, List[Dict[str, Any]]]] = []
        total_decisions = 0
        for bh, sh, tstep, wid, tid, tjson in tx_rows:
            try:
                tx_obj = json.loads(tjson)
            except Exception:
                continue
            decs = tx_obj.get("decisions") or []
            if not isinstance(decs, list):
                continue
            total_decisions += len(decs)
            parsed_txs.append((int(bh), str(sh), int(tstep), str(wid), str(tid), decs))

        cap = 100000 if int(limit) <= 0 else max(1, min(100000, int(limit)))
        stride = max(1, (total_decisions + cap - 1) // cap) if total_decisions > cap else 1
        out: List[Dict[str, Any]] = []
        seen_idx = 0
        for bh, sh, tstep, wid, tid, decs in parsed_txs:
            for d in decs:
                take = (seen_idx % stride == 0) and (len(out) < cap)
                seen_idx += 1
                if not take:
                    continue
                probs = d.get("action_probs") or {}
                prob_vals = [float(v) for v in probs.values() if isinstance(v, (int, float))]
                max_prob = max(prob_vals) if prob_vals else 0.0
                cog = d.get("cognitive_state") or {}
                sys_tier = str(cog.get("system_used") or cog.get("tier") or ("S2" if cog.get("escalated_to_s2") else "S1"))
                out.append(
                    {
                        "block_height": bh,
                        "target_step": tstep,
                        "shard_id": sh,
                        "worker_id": wid,
                        "tx_id": tid,
                        "agent_id": str(d.get("agent_id", "")),
                        "sampled_action": str(d.get("sampled_action", "")),
                        "max_prob": round(max_prob, 5),
                        "system_tier": sys_tier,
                        "rng_seed": int(d.get("rng_seed", 0)),
                        "action_probs_json": json.dumps(probs, ensure_ascii=False, sort_keys=True),
                    }
                )
        return out, total_decisions

    def verify_chain(self) -> Tuple[bool, str, int]:
        """Walk Genesis -> HEAD and verify every block_hash, prev_block_hash, and tx_root."""
        with self._lock:
            head = self.get_head_block()
            if head is None:
                return False, "HEAD missing", 0
            expected_prev: Optional[str] = None
            for h in range(0, head.block_height + 1):
                blk = self.get_block(h)
                if blk is None:
                    return False, f"Missing block at height {h}", h
                if blk.compute_block_hash() != blk.block_hash:
                    return False, f"Block hash mismatch at height {h}", h
                if compute_merkle_root(blk.tx_ids) != blk.tx_root:
                    return False, f"Tx Merkle root mismatch at height {h}", h
                if h > 0 and blk.prev_block_hash != expected_prev:
                    return False, f"Broken hash chain at height {h}", h
                expected_prev = blk.block_hash
            return True, "chain_verified_ok", head.block_height + 1

    def fork_simulation(
        self,
        root_dir: Path,
        new_sim_id: str,
        from_block_height: int,
        intervention_overlay: Optional[Dict[str, Any]] = None,
    ) -> Tuple["MerkleStateLedger", SimulationBlock]:
        """Zero-redundancy counterfactual fork from any historical block height."""
        with self._lock:
            src_block = self.get_block(from_block_height)
            if src_block is None:
                raise ValueError(f"Block height {from_block_height} does not exist in {self.sim_id}")
            snapshot_states = self.get_all_latest_states(max_block_height=from_block_height)
            src_meta = self.load_sim_meta() or {}

            new_ledger = MerkleStateLedger(root_dir=root_dir, sim_id=new_sim_id)
            blob_rows = self._conn.execute("SELECT sha256, zdata FROM blobs").fetchall()
            if blob_rows:
                with new_ledger._conn:
                    new_ledger._conn.executemany(
                        "INSERT OR IGNORE INTO blobs (sha256, zdata) VALUES (?, ?)", blob_rows
                    )
            for bf in self.blobs_dir.glob("*.zjson"):
                dst = new_ledger.blobs_dir / bf.name
                if not dst.exists():
                    dst.write_bytes(bf.read_bytes())

            fork_meta = {
                "parent_sim_id": self.sim_id,
                "parent_block_height": from_block_height,
                "parent_block_hash": src_block.block_hash,
                "intervention_overlay": intervention_overlay,
            }
            new_meta = dict(src_meta)
            new_meta["sim_id"] = new_sim_id
            new_meta["fork_meta"] = fork_meta
            if intervention_overlay:
                overlays = list(new_meta.get("interventions", []))
                overlays.append(intervention_overlay)
                new_meta["interventions"] = overlays
            new_ledger.save_sim_meta(new_meta)

            genesis = new_ledger.create_genesis(
                initial_states=snapshot_states,
                staleness_window_s=src_block.staleness_window_s,
                prev_block_hash=src_block.block_hash,
                fork_meta=fork_meta,
            )
            return new_ledger, genesis
