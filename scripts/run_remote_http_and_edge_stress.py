"""Suite S7 (Live CoordinatorHTTPServer Contention & Privacy Stress) + Suite S8 (Fast-Slow Adversarial, Long-Memory & Multi-K Stress).

Runs on remote SenseCore 2-vCPU / 8-GiB CPU node against live H100 80GB + 2x RTX 5090 32GB pods.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import statistics
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ssinfra.coordinator.server import start_coordinator_server
from ssinfra.protocol.schemas import DecisionRecord, DecisionTx, sample_action_deterministic


def http_req(
    url: str,
    method: str = "GET",
    payload: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 120.0,
) -> Tuple[int, Dict[str, Any]]:
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return int(resp.status), json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw else {"error": str(e)}
        except Exception:
            parsed = {"error": raw[:200]}
        return int(e.code), parsed


def percentile(vals: List[float], pct: float) -> float:
    if not vals:
        return 0.0
    sv = sorted(vals)
    idx = min(len(sv) - 1, max(0, int(round((pct / 100.0) * (len(sv) - 1)))))
    return sv[idx]


def discover_pods(runtime_dir: Path, prefix: str = "stress-") -> List[Dict[str, Any]]:
    pods: List[Dict[str, Any]] = []
    for fp in sorted(glob.glob(str(runtime_dir / f"{prefix}*_endpoint.json"))):
        try:
            info = json.loads(Path(fp).read_text(encoding="utf-8"))
            code, h = http_req(info["health_url"], timeout=8.0)
            if code == 200 and h.get("status") == "ok":
                info["health"] = h
                pods.append(info)
        except Exception:
            pass
    pods.sort(key=lambda d: (0 if "H100" in str(d.get("gpu_name", "")).upper() else 1, d.get("node_tag", "")))
    return pods


# =============================================================================
# SUITE S7: LIVE CoordinatorHTTPServer CONCURRENT POLLING + WORKER WRITE STORM
# =============================================================================
def run_suite_s7_http_server(pods: List[Dict[str, Any]], port: int = 18099, poll_threads: int = 48) -> Dict[str, Any]:
    print(f"\n=== [Suite S7] Live CoordinatorHTTPServer Load Test (port={port}, {poll_threads} status-poll threads + {len(pods)} live GPU workers) ===", flush=True)
    join_key = "stress_secret_2026"
    tmpdir = Path(tempfile.mkdtemp(prefix="ssinfra_http_stress_"))
    httpd, eng = start_coordinator_server(
        host="127.0.0.1",
        port=port,
        data_dir=str(tmpdir),
        join_key=join_key,
        lease_ttl_sec=20,
        block_interval_sec=1.0,
        domain="med_jev_care",
    )
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()
    base = f"http://127.0.0.1:{port}"
    time.sleep(0.3)

    try:
        # 1. Register & canary-calibrate all 3 live GPU pods over REAL HTTP
        worker_creds = []
        for idx, pod in enumerate(pods):
            manifest = {
                "node_name": pod["node_tag"],
                "hardware": {
                    "provider_type": "local_cuda",
                    "device_model": pod["gpu_name"],
                    "vram_gb": float(pod["health"].get("vram_total_gb", 32.0)),
                    "precision": pod.get("precision", "bf16+fp32head"),
                },
                "model": {"model_id": "yn9b-generalist-final", "base_model": "Qwen3.5-9B"},
                "policy": {"is_trusted_reference": idx == 0},
                "endpoint_addr": pod["endpoint"],
            }
            code, reg = http_req(f"{base}/v1/workers/register", "POST", manifest, {"X-Join-Key": join_key})
            assert code == 200, f"register failed: {code} {reg}"
            c_suite = reg["canary_suite"]
            c_anchors = c_suite["action_anchors"]
            cids = sorted(c_anchors.keys())
            c_rows = [
                {
                    "qid": cs["case_id"],
                    "state": {"profile": cs.get("profile", {}), "global_context": cs.get("global_context", "")},
                    "question": {"instructions": "Choose realistic action.", "criteria": {k: c_anchors[k] for k in cids}},
                    "candidate_ids": cids,
                }
                for cs in c_suite["cases"]
            ]
            t0 = time.perf_counter()
            _, c_resp = http_req(f"{pod['endpoint']}/v1/s2mas/predict_batch", "POST", {"rows": c_rows})
            c_ms = (time.perf_counter() - t0) * 1000.0
            cal_items = [
                {"case_id": cs["case_id"], "action_probs": {c_anchors[cid]: float(p) for cid, p in zip(pr["candidate_ids"], pr["probabilities"])}}
                for cs, pr in zip(c_suite["cases"], c_resp["predictions"])
            ]
            ccode, cal = http_req(
                f"{base}/v1/workers/calibrate",
                "POST",
                {"results": cal_items, "elapsed_ms_total": c_ms},
                {"Authorization": f"Bearer {reg['worker_token']}"},
            )
            assert ccode == 200 and cal.get("status") == "ACTIVE", f"calibrate failed: {ccode} {cal}"
            worker_creds.append({"wid": reg["worker_id"], "token": reg["worker_token"], "pod": pod})

        # 2. Create 1 Public + 1 Anonymous simulation over REAL HTTP
        c1, pub_sim = http_req(
            f"{base}/v1/sims/create",
            "POST",
            {
                "sim_id": "http_pub_med",
                "domain": "med_jev_care",
                "model_id": "yn9b-generalist-final",
                "num_agents": 180,
                "num_communities": 6,
                "min_shard_size": 30,
                "max_shard_size": 45,
                "total_steps": 3,
                "staleness_window_s": 1,
                "visibility": "public",
            },
            {"X-Join-Key": join_key},
        )
        c2, anon_sim = http_req(
            f"{base}/v1/sims/create",
            "POST",
            {
                "sim_id": "secret_policy_name_do_not_leak",
                "display_name": "Confidential Policy Reform",
                "domain": "info_cascade",
                "model_id": "yn9b-generalist-final",
                "num_agents": 180,
                "num_communities": 6,
                "min_shard_size": 30,
                "max_shard_size": 45,
                "total_steps": 3,
                "staleness_window_s": 1,
                "visibility": "anonymous",
            },
            {"X-Join-Key": join_key},
        )
        assert c1 == 200 and c2 == 200, f"create sims failed: {c1} {pub_sim} | {c2} {anon_sim}"

        # Verify P0 Privacy: public /v1/status MUST NOT leak "secret_policy_name_do_not_leak" or "Confidential Policy Reform"!
        _, pub_status = http_req(f"{base}/v1/status")
        status_blob = json.dumps(pub_status, ensure_ascii=False)
        anon_leaked = ("secret_policy_name_do_not_leak" in status_blob) or ("Confidential Policy Reform" in status_blob)
        # Verify unauthorized anonymous fork returns 403!
        fk_unauth_code, _ = http_req(
            f"{base}/v1/sims/fork",
            "POST",
            {"parent_sim_id": anon_sim["sim_id"], "new_sim_id": "hijack", "from_block_height": 0},
            {"X-Join-Key": join_key},
        )
        # Verify authorized owner-token anonymous fork returns 200!
        fk_auth_code, _ = http_req(
            f"{base}/v1/sims/fork",
            "POST",
            {"parent_sim_id": anon_sim["sim_id"], "new_sim_id": "legit_cf", "from_block_height": 0, "extra_steps": 1},
            {"X-Join-Key": join_key, "X-Owner-Tokens": anon_sim["owner_token"]},
        )
        print(
            f"  [HTTP PRIVACY] anon_leaked={anon_leaked} | unauth_fork_http={fk_unauth_code} (expect 403) | "
            f"owner_fork_http={fk_auth_code} (expect 200)",
            flush=True,
        )

        # 3. Launch 48 concurrent GET /v1/status pollers WHILE 3 live GPU workers execute all steps via HTTP!
        stop_poll = threading.Event()
        poll_lats: List[float] = []
        poll_errs = 0
        poll_lock = threading.Lock()

        def _poller() -> None:
            nonlocal poll_errs
            local_lats: List[float] = []
            local_errs = 0
            while not stop_poll.is_set():
                t0 = time.perf_counter()
                try:
                    code, _ = http_req(f"{base}/v1/status", timeout=15.0)
                    dt = (time.perf_counter() - t0) * 1000.0
                    if code == 200:
                        local_lats.append(dt)
                    else:
                        local_errs += 1
                except Exception:
                    local_errs += 1
                time.sleep(0.05)
            with poll_lock:
                poll_lats.extend(local_lats)
                poll_errs += local_errs

        def _http_worker(wc: Dict[str, Any]) -> Tuple[int, int]:
            commits = 0
            errs = 0
            hdr = {"Authorization": f"Bearer {wc['token']}"}
            pod = wc["pod"]
            while True:
                code, pull = http_req(f"{base}/v1/tasks/pull", "POST", {"desired_shards": 2}, hdr, timeout=30.0)
                if code != 200:
                    errs += 1
                    time.sleep(0.2)
                    continue
                if pull.get("action") == "SIM_FINISHED":
                    break
                leases = pull.get("leases") or []
                if not leases:
                    time.sleep(0.1)
                    continue
                for ls in leases:
                    anchors = ls["action_anchors"]
                    cids = sorted(anchors.keys())
                    rows = [
                        {
                            "qid": f"{ls['sim_id']}_{ag['agent_id']}",
                            "state": {"profile": ag.get("profile", {}), "private_context": ag.get("private_context", {})},
                            "question": {"instructions": "Choose realistic social action.", "criteria": {k: anchors[k] for k in cids}},
                            "candidate_ids": cids,
                        }
                        for ag in ls["agents"]
                    ]
                    metas = [{"circle": "urban_whitecollar", "is_novel_shock": int(ls["target_step"]) >= 2, "enable_slow": True} for _ in rows]
                    t0 = time.perf_counter()
                    pcode, presp = http_req(
                        f"{pod['endpoint']}/v1/s2mas/predict_batch_sys15",
                        "POST",
                        {"rows": rows, "sys15_metas": metas},
                        timeout=180.0,
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if pcode != 200:
                        errs += 1
                        continue
                    recs = []
                    s2_n = 0
                    for ag, pr in zip(ls["agents"], presp["predictions"]):
                        ap = {anchors[cid]: float(v) for cid, v in zip(pr["candidate_ids"], pr["probabilities"])}
                        sampled = sample_action_deterministic(ap, ls["action_space"], int(ag["rng_seed"]))
                        used_s2 = bool(pr.get("used_slow"))
                        if used_s2:
                            s2_n += 1
                        recs.append(
                            DecisionRecord(
                                agent_id=str(ag["agent_id"]),
                                action_probs=ap,
                                sampled_action=sampled,
                                rng_seed=int(ag["rng_seed"]),
                                cognitive_state={"system_used": "S2" if used_s2 else "S1", "escalated_to_s2": used_s2},
                            )
                        )
                    tx = DecisionTx(
                        sim_id=ls["sim_id"],
                        worker_id=wc["wid"],
                        lease_id=ls["lease_id"],
                        fencing_token=int(ls["fencing_token"]),
                        base_block_height=int(ls["base_block_height"]),
                        base_block_hash=str(ls["base_block_hash"]),
                        shard_id=str(ls["shard_id"]),
                        target_step=int(ls["target_step"]),
                        prob_mode_used="sys15_dual_process",
                        decisions=recs,
                        telemetry={"elapsed_ms": round(dt_ms, 2), "s1_calls": len(recs), "s2_calls": s2_n},
                    )
                    scode, _ = http_req(f"{base}/v1/tx/submit", "POST", tx.to_dict(), hdr, timeout=30.0)
                    if scode == 200:
                        commits += 1
                    elif scode != 409:
                        errs += 1
            return commits, errs

        t_run0 = time.perf_counter()
        poll_pool = ThreadPoolExecutor(max_workers=poll_threads)
        poll_futs = [poll_pool.submit(_poller) for _ in range(poll_threads)]
        with ThreadPoolExecutor(max_workers=len(worker_creds)) as wex:
            w_res = [f.result() for f in [wex.submit(_http_worker, wc) for wc in worker_creds]]
        stop_poll.set()
        for pf in poll_futs:
            pf.result()
        poll_pool.shutdown(wait=True)
        wall_s = time.perf_counter() - t_run0

        total_commits = sum(c for c, _ in w_res)
        worker_errs = sum(e for _, e in w_res)
        qps = len(poll_lats) / max(1e-6, wall_s)
        res = {
            "wall_s": round(wall_s, 2),
            "poll_threads": poll_threads,
            "total_status_polls_200": len(poll_lats),
            "status_poll_qps": round(qps, 1),
            "status_p50_ms": round(percentile(poll_lats, 50), 2),
            "status_p95_ms": round(percentile(poll_lats, 95), 2),
            "status_p99_ms": round(percentile(poll_lats, 99), 2),
            "status_poll_errors": poll_errs,
            "worker_http_200_commits": total_commits,
            "worker_http_errors": worker_errs,
            "privacy_anon_leaked": anon_leaked,
            "privacy_unauth_fork_code": fk_unauth_code,
            "privacy_owner_fork_code": fk_auth_code,
        }
        print(
            f"  [HTTP LOAD] wall={wall_s:.2f}s | /v1/status QPS={qps:.1f} ({len(poll_lats)} reqs, P50={res['status_p50_ms']}ms, "
            f"P95={res['status_p95_ms']}ms, P99={res['status_p99_ms']}ms, err={poll_errs}) | worker_commits={total_commits} (err={worker_errs})",
            flush=True,
        )
        return res
    finally:
        httpd.shutdown()
        httpd.server_close()
        eng.shutdown()


# =============================================================================
# SUITE S8: ADVERSARIAL 180-DEG POLICY FLIP + LONG-CONTEXT MEMORY + MULTI-K
# =============================================================================
def run_suite_s8_edge_and_memory(pods: List[Dict[str, Any]]) -> Dict[str, Any]:
    print("\n=== [Suite S8] Adversarial 180-Deg Policy Flip, Long-Context Social Memory & Multi-K (K=2..8) Stress ===", flush=True)
    h100 = pods[0]
    rtx5090 = next((p for p in pods if "5090" in p["gpu_name"]), pods[-1])

    # --- 8A: 180-Degree Policy Flip (Anti-Habit Test) ---
    criteria_flip = {
        "A": "Drive private petrol car solo during rush hour",
        "B": "Take public metro/bus transit",
        "C": "Telecommute / work remotely from home",
    }
    arms_8a = [
        ("arm_pro_transit_subsidy", "POLICY A: City makes metro/bus 100% FREE all month AND imposes a 150 RMB daily congestion toll on private cars; offices require on-site attendance."),
        ("arm_pro_remote_lockdown", "POLICY B (180-DEG REVERSAL): Severe typhoon red alert shuts down all metro/bus lines and floods roads; city mandates paid work-from-home telecommuting for safety."),
        ("arm_pro_car_ev_bonus", "POLICY C: Metro is closed for track upgrade, remote work is prohibited by company audit, and private car commuting receives full company fuel & parking reimbursement."),
    ]
    flip_results = []
    for arm_name, ctx in arms_8a:
        rows = [
            {
                "qid": f"flip_{arm_name}_{i}",
                "state": {
                    "agent_id": f"commuter_{i}",
                    "age": 24 + (i % 35),
                    "circle": "urban_whitecollar",
                    "prior_habit": "Usually takes private car every morning",
                    "breaking_policy": ctx,
                },
                "question": {"instructions": "Choose your commuting mode today given the current city policy.", "criteria": criteria_flip},
                "candidate_ids": ["A", "B", "C"],
            }
            for i in range(32)
        ]
        m_s1 = [{"circle": "urban_whitecollar", "enable_slow": False} for _ in rows]
        m_s15 = [{"circle": "urban_whitecollar", "is_novel_shock": True, "enable_slow": True} for _ in rows]
        m_s2 = [{"circle": "urban_whitecollar", "force_slow": True, "enable_slow": True} for _ in rows]
        _, r1 = http_req(f"{h100['endpoint']}/v1/s2mas/predict_batch_sys15", "POST", {"rows": rows, "sys15_metas": m_s1})
        _, r15 = http_req(f"{h100['endpoint']}/v1/s2mas/predict_batch_sys15", "POST", {"rows": rows, "sys15_metas": m_s15})
        _, r2 = http_req(f"{h100['endpoint']}/v1/s2mas/predict_batch_sys15", "POST", {"rows": rows, "sys15_metas": m_s2})

        def _avg(preds: List[Dict[str, Any]], key: str = "probabilities") -> Dict[str, float]:
            s = {"A": 0.0, "B": 0.0, "C": 0.0}
            for pr in preds:
                for cid, v in zip(pr["candidate_ids"], pr.get(key, pr["probabilities"])):
                    s[cid] += float(v)
            return {k: round(v / len(preds), 4) for k, v in s.items()}

        p_s1 = _avg(r1["predictions"])
        p_s15 = _avg(r15["predictions"])
        p_s2 = _avg(r2["predictions"], "slow_probabilities")
        top_s1 = max(p_s1, key=p_s1.get)
        top_s15 = max(p_s15, key=p_s15.get)
        top_s2 = max(p_s2, key=p_s2.get)
        flip_results.append({"arm": arm_name, "s1": p_s1, "s15": p_s15, "s2_pure": p_s2, "top_s1": top_s1, "top_s15": top_s15, "top_s2": top_s2})
        print(
            f"  [8A FLIP {arm_name:24s}] S1={p_s1}(top={top_s1}) | S1.5={p_s15}(top={top_s15}) | PureS2={p_s2}(top={top_s2})",
            flush=True,
        )

    # --- 8B: Long-Context Social Memory Stress on H100 80GB vs RTX 5090 32GB ---
    mem_levels = [1, 8, 20, 36]  # number of episodic memory entries appended per agent
    mem_results = []
    for target_pod in ([h100, rtx5090] if rtx5090["endpoint"] != h100["endpoint"] else [h100]):
        for n_mem in mem_levels:
            _, h_before = http_req(target_pod["health_url"])
            rows = []
            for i in range(32):
                # Vary length slightly per agent to test real padding waste under heterogeneous memory lengths
                k_entries = max(1, n_mem - (i % 4))
                mem_log = [
                    f"Day {d}: discussed local clinic waiting time, neighbor subsidy experience, and household medical savings budget with circle peers."
                    for d in range(1, k_entries + 1)
                ]
                rows.append(
                    {
                        "qid": f"mem_{n_mem}_{i}",
                        "state": {
                            "agent_id": f"ag_{i}",
                            "circle": "elderly_wechat",
                            "l1_recent_memory": mem_log[-3:],
                            "l2_episodic_history": mem_log,
                            "l3_belief_summary": "Cautious about out-of-pocket medical fees; values community trust.",
                        },
                        "question": {
                            "instructions": "Choose your medical care action after reviewing your memory history.",
                            "criteria": {
                                "A": "Self-care at home",
                                "B": "Community primary clinic (85% reimbursed, open until 20:00)",
                                "C": "Tertiary hospital outpatient",
                            },
                        },
                        "candidate_ids": ["A", "B", "C"],
                    }
                )
            metas = [{"circle": "elderly_wechat", "is_novel_shock": True, "enable_slow": True} for _ in rows]
            t0 = time.perf_counter()
            code, resp = http_req(
                f"{target_pod['endpoint']}/v1/s2mas/predict_batch_sys15",
                "POST",
                {"rows": rows, "sys15_metas": metas},
                timeout=240.0,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            _, h_after = http_req(target_pod["health_url"])
            oom_delta = int(h_after.get("oom_backoffs", 0)) - int(h_before.get("oom_backoffs", 0))
            avg_chars = int(statistics.mean(len(json.dumps(r, ensure_ascii=False)) for r in rows))
            rec = {
                "gpu": target_pod["gpu_name"],
                "node_tag": target_pod["node_tag"],
                "mem_entries": n_mem,
                "avg_prompt_chars": avg_chars,
                "http_code": code,
                "wall_ms": round(dt_ms, 1),
                "vram_peak_mb": h_after.get("vram_peak_mb"),
                "oom_backoffs_delta": oom_delta,
                "slow_count": resp.get("slow_count", 0) if code == 200 else 0,
            }
            mem_results.append(rec)
            print(
                f"  [8B LONG-MEM] {target_pod['node_tag']:13s} | entries={n_mem:2d} (~{avg_chars:4d} chars) | "
                f"HTTP={code} | wall={dt_ms:6.0f}ms | VRAM_peak={rec['vram_peak_mb']}MB | OOM_delta={oom_delta}",
                flush=True,
            )

    # --- 8C: Multi-Cardinality Action Menu Stress (K=2, 3, 5, 8 AND Mixed-K heterogeneous batch!) ---
    k_results = []
    letters = ["A", "B", "C", "D", "E", "F", "G", "H"]
    all_criteria = {
        "A": "Cooperate fully with official policy",
        "B": "Wait and observe peer choices first",
        "C": "Switch to alternative market channel",
        "D": "File formal complaint or feedback",
        "E": "Organize local community mutual aid",
        "F": "Exit platform / boycott entirely",
        "G": "Partial compliance with hedging",
        "H": "Escalate to media / public advocacy",
    }
    for k in [2, 3, 5, 8]:
        cids = letters[:k]
        rows = [
            {
                "qid": f"k{k}_{i}",
                "state": {"agent_id": f"ag_{i}", "circle": "community_kol", "shock": "Sudden platform fee hike by 30%."},
                "question": {"instructions": f"Select one of {k} actions.", "criteria": {c: all_criteria[c] for c in cids}},
                "candidate_ids": cids,
            }
            for i in range(16)
        ]
        metas = [{"circle": "community_kol", "is_novel_shock": True, "enable_slow": True} for _ in rows]
        t0 = time.perf_counter()
        code, resp = http_req(f"{h100['endpoint']}/v1/s2mas/predict_batch_sys15", "POST", {"rows": rows, "sys15_metas": metas})
        dt_ms = (time.perf_counter() - t0) * 1000.0
        preds = resp.get("predictions", []) if code == 200 else []
        valid_simplex = sum(1 for pr in preds if len(pr.get("probabilities", [])) == k and abs(sum(pr["probabilities"]) - 1.0) < 0.01)
        k_results.append({"K": k, "http_code": code, "valid_simplex": f"{valid_simplex}/{len(rows)}", "wall_ms": round(dt_ms, 1)})
        print(f"  [8C MULTI-K] K={k} | HTTP={code} | valid_simplex={valid_simplex}/{len(rows)} | wall={dt_ms:.0f}ms", flush=True)

    # Mixed-K batch in ONE single request (K=2, 3, 5, 8 interleaved -> tests general heterogeneous menu path!)
    mixed_rows = []
    for idx, k in enumerate([2, 3, 5, 8] * 4):
        cids = letters[:k]
        mixed_rows.append(
            {
                "qid": f"mixed_{idx}_k{k}",
                "state": {"agent_id": f"mx_{idx}", "circle": "urban_whitecollar", "shock": "Mixed menu stress"},
                "question": {"instructions": f"Pick 1 of {k}.", "criteria": {c: all_criteria[c] for c in cids}},
                "candidate_ids": cids,
            }
        )
    mixed_metas = [{"circle": "urban_whitecollar", "is_novel_shock": True, "enable_slow": True} for _ in mixed_rows]
    t0 = time.perf_counter()
    mcode, mresp = http_req(f"{h100['endpoint']}/v1/s2mas/predict_batch_sys15", "POST", {"rows": mixed_rows, "sys15_metas": mixed_metas})
    mdt = (time.perf_counter() - t0) * 1000.0
    mpreds = mresp.get("predictions", []) if mcode == 200 else []
    mvalid = sum(
        1 for r, pr in zip(mixed_rows, mpreds)
        if len(pr.get("probabilities", [])) == len(r["candidate_ids"]) and abs(sum(pr["probabilities"]) - 1.0) < 0.01
    )
    mixed_rec = {"K": "mixed(2,3,5,8)", "http_code": mcode, "valid_simplex": f"{mvalid}/{len(mixed_rows)}", "wall_ms": round(mdt, 1)}
    k_results.append(mixed_rec)
    print(f"  [8C MIXED-K] heterogeneous K=(2,3,5,8) | HTTP={mcode} | valid_simplex={mvalid}/{len(mixed_rows)} | wall={mdt:.0f}ms", flush=True)

    return {"policy_flip_8a": flip_results, "long_memory_8b": mem_results, "multi_k_8c": k_results}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="stress-")
    ap.add_argument("--out", default=str(ROOT / "results" / "remote_http_and_edge_stress_v1.json"))
    args = ap.parse_args()

    pods = discover_pods(ROOT / "runtime", prefix=args.prefix)
    if not pods:
        raise SystemExit("FATAL: No live GPU pods discovered.")

    t0 = time.perf_counter()
    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "S7_live_http_server_load": run_suite_s7_http_server(pods),
        "S8_adversarial_longmem_multik": run_suite_s8_edge_and_memory(pods),
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== SUITES S7 + S8 COMPLETE in {report['total_wall_s']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
