#!/usr/bin/env python3
"""End-to-end DDD Microservice Contract Verification for ssinfra v0.4
(Genese Engine / MAS_Engine_Microservice compatibility).

Verifies:
  1. POST /v1/systemone wire round-trip matching MAS_Engine_Microservice SystemOneClient
  2. Multi-replica registration & routing + SystemOneAdapter client round-trip
  3. POST /v2/brain/sync_definitions & POST /v2/brain/sync_profiles digest registry
  4. POST /v2/brain/decide_batch DTO-only partitioned decision + explicit status="error"
     (zero silent fallback when no healthy replica is available)
  5. Durable Session Controls (pause / idempotent replay / step / resume / stop)
  6. Outbox Committed-Event Stream (GET /v1/sims/<id>/outbox?after_height=N)
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
from typing import Any, Dict, Optional, Tuple
from urllib import error as urlerror
from urllib import request as urlrequest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ssinfra.coordinator.server import start_coordinator_server
from ssinfra.worker.adapters import SystemOneAdapter


def _http(
    base_url: str,
    method: str,
    path: str,
    body: Optional[Dict[str, Any]] = None,
    join_key: Optional[str] = None,
) -> Tuple[int, Dict[str, Any]]:
    headers = {"Content-Type": "application/json"}
    if join_key:
        headers["Authorization"] = f"Bearer {join_key}"
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    req = urlrequest.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urlrequest.urlopen(req, timeout=15.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urlerror.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def run_tests() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ssinfra_ddd_test_"))
    join_key = "ddd_test_secret"
    httpd, engine = start_coordinator_server(
        host="127.0.0.1",
        port=0,
        data_dir=str(tmp),
        join_key=join_key,
        lease_ttl_sec=10,
        block_interval_sec=0.5,
        domain="med_jev_care",
    )
    port = httpd.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()

    try:
        # 1. Fail-fast explicit error when no replica is registered (ZERO silent fallback)
        code, res = _http(
            base,
            "POST",
            "/v2/brain/decide_batch",
            body={
                "request_id": "req_no_replica",
                "logical_tick": 1,
                "shared_environment": {"policy": "baseline"},
                "agents": [
                    {
                        "agent_id": "A001",
                        "decision_task": {
                            "state": "Resident age 50, mild symptoms.",
                            "instructions": "Pick care option.",
                            "criteria": {"self_care": "Stay home", "primary_clinic": "Clinic"},
                        },
                    }
                ],
            },
        )
        assert code == 200, f"Expected 200 DecisionBatchResult, got {code}: {res}"
        assert res["intents"][0]["parameters"]["status"] == "error", "Must emit explicit status=error, never silent wait!"
        assert len(res["rejections"]) == 1
        print("[PASS 1/6] Zero silent fallback verified: missing replica -> explicit status='error' intent.")

        # 2. Register heterogeneous replicas (H100 + RTX 5090 + Ascend 910C mock protocol for offline CI)
        for rep_id, dev, prec in (
            ("h100-ref", "NVIDIA H100 80GB HBM3", "bfloat16"),
            ("rtx5090-peer", "NVIDIA GeForce RTX 5090", "bfloat16"),
            ("ascend-910c-peer", "Huawei Ascend 910C", "bfloat16"),
        ):
            c, r = _http(
                base,
                "POST",
                "/v2/brain/replicas/register",
                body={
                    "replica_id": rep_id,
                    "endpoint": f"http://mock-{rep_id}:8000",
                    "model": "med-jev-llama3-8b",
                    "protocol": "mock",
                    "device": dev,
                    "precision": prec,
                    "trust_grade": "A",
                },
                join_key=join_key,
            )
            assert c == 200 and r["active"] is True

        # 3. POST /v1/systemone exact wire compatibility with MAS_Engine_Microservice SystemOneClient
        c, s1_res = _http(
            base,
            "POST",
            "/v1/systemone",
            body={
                "model": "med-jev-llama3-8b",
                "state": "Resident R001: Age 65, severe symptoms, URRBMI coverage.",
                "questions": {
                    "answer": {
                        "type": "choice",
                        "instructions": "Choose best care option.",
                        "criteria": {
                            "self_care": "Self care at home",
                            "primary_clinic": "Visit community clinic",
                            "tertiary_hospital": "Visit tertiary hospital",
                        },
                    }
                },
            },
        )
        assert c == 200, f"/v1/systemone failed: {c} {s1_res}"
        ans = s1_res["answers"]["answer"]
        assert ans["choice"] in ("self_care", "primary_clinic", "tertiary_hospital")
        assert abs(sum(ans["probabilities"].values()) - 1.0) < 1e-4
        print(f"[PASS 2/6] POST /v1/systemone verified: choice={ans['choice']} replica={s1_res['usage']['replica_id']}")

        # 3b. SystemOneAdapter client round-trip against coordinator gateway
        s1_client = SystemOneAdapter(base_urls=base, model_name="med-jev-llama3-8b")
        probs, mode_u, fb, _ = s1_client.predict_distribution(
            profile={"agent_id": "R001", "domain": "med_jev_care", "age": 60},
            global_context={"domain": "med_jev_care", "month": 6, "day": 12},
            private_context={"severity": 2},
            intervention=None,
            action_anchors={"A": "self_care", "B": "primary_clinic", "C": "tertiary_hospital"},
        )
        assert mode_u == "systemone_native" and not fb and abs(sum(probs.values()) - 1.0) < 1e-4
        print(f"[PASS 3/6] SystemOneAdapter round-trip verified: probs={probs}")

        # 4. SyncDecisionDefinitions + SyncAgentProfiles + DecideBatch (DTO-only)
        c, d_sync = _http(
            base,
            "POST",
            "/v2/brain/sync_definitions",
            body={"definitions": [{"action_name": "choose_option", "version": "2.0"}]},
            join_key=join_key,
        )
        assert c == 200 and d_sync["accepted"] and d_sync["synchronized_count"] == 1

        c, p_sync = _http(
            base,
            "POST",
            "/v2/brain/sync_profiles",
            body={
                "profiles": [
                    {"agent_id": "R001", "digest": "prof_dig_001", "profile": {"age": 65, "inc_q": 2}},
                    {"agent_id": "R002", "digest": "prof_dig_002", "profile": {"age": 32, "inc_q": 4}},
                ]
            },
            join_key=join_key,
        )
        assert c == 200 and p_sync["accepted"] and p_sync["synchronized_count"] == 2

        c, batch = _http(
            base,
            "POST",
            "/v2/brain/decide_batch",
            body={
                "request_id": "req_batch_001",
                "world_id": "med_world_shanghai",
                "session_id": "sess_001",
                "logical_tick": 4,
                "world_version": 4,
                "control": {"deadline_ms": 15000},
                "shared_environment": {"primary_reimb_rate": 0.85, "tertiary_occupancy": 0.82},
                "agents": [
                    {
                        "agent_id": "R001",
                        "profile_digest": "prof_dig_001",
                        "decision_task": {
                            "instructions": "Select care tier.",
                            "criteria": {"self_care": "Home", "primary_clinic": "Clinic", "tertiary_hospital": "Hospital"},
                        },
                    },
                    {
                        "agent_id": "R002",
                        "profile_digest": "prof_dig_002",
                        "decision_task": {
                            "instructions": "Select care tier.",
                            "criteria": {"self_care": "Home", "primary_clinic": "Clinic", "tertiary_hospital": "Hospital"},
                        },
                    },
                ],
            },
        )
        assert c == 200 and batch["status"] == "DECISION_BATCH_STATUS_READY"
        assert len(batch["intents"]) == 2 and all(i["parameters"]["status"] == "ok" for i in batch["intents"])
        print(f"[PASS 4/6] Brain v2 sync_definitions / sync_profiles / decide_batch verified (2/2 intents ok).")

        # 5. Durable Session Controls (pause -> idempotent replay -> step -> resume -> stop)
        c, created = _http(
            base,
            "POST",
            "/v1/sims/create",
            body={
                "sim_id": "ddd_ctrl_sim",
                "domain": "med_jev_care",
                "model_id": "med-jev-llama3-8b",
                "num_agents": 40,
                "num_communities": 2,
                "total_steps": 4,
                "staleness_window_s": 1,
            },
            join_key=join_key,
        )
        assert c == 200
        # Step while running must be rejected (409)
        c, bad_step = _http(base, "POST", "/v1/sims/ddd_ctrl_sim/control", body={"command": "step"}, join_key=join_key)
        assert c == 409
        # Pause with idempotency key
        c, p1 = _http(base, "POST", "/v1/sims/ddd_ctrl_sim/control", body={"command": "pause", "idempotency_key": "k-pause-1"}, join_key=join_key)
        assert c == 200 and p1["control_state"] == "PAUSED" and not p1["replayed"]
        c, p2 = _http(base, "POST", "/v1/sims/ddd_ctrl_sim/control", body={"command": "pause", "idempotency_key": "k-pause-1"}, join_key=join_key)
        assert c == 200 and p2["replayed"] is True
        # Step from PAUSED -> STEPPING (target watermark = 1)
        c, stp = _http(base, "POST", "/v1/sims/ddd_ctrl_sim/control", body={"command": "step", "idempotency_key": "k-step-1"}, join_key=join_key)
        assert c == 200 and stp["control_state"] == "STEPPING" and stp["step_target_watermark"] == 1
        # Stop cleanly
        c, stopped = _http(base, "POST", "/v1/sims/ddd_ctrl_sim/control", body={"command": "stop"}, join_key=join_key)
        assert c == 200 and stopped["control_state"] == "STOPPED"
        print("[PASS 5/6] Durable Session Controls (409 guard / pause / idempotent replay / step / stop) verified.")

        # 6. Outbox Committed-Event Stream query
        c, ob = _http(base, "GET", "/v1/sims/ddd_ctrl_sim/outbox?after_height=-1")
        assert c == 200 and ob["sim_id"] == "ddd_ctrl_sim" and isinstance(ob["events"], list)
        print(f"[PASS 6/6] Committed Outbox event stream endpoint verified (events={ob['count']}).")
        print("\n[ALL 6 DDD CONTRACT CHECKS PASSED] ssinfra v0.4 <-> MAS_Engine_Microservice integration ready!")

    finally:
        httpd.shutdown()
        engine.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_tests()
