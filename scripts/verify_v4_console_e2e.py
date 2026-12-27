"""Automated End-to-End Live Verification of Upgraded ssinfra v4 HTTP Coordinator & White Console."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:18080"
KEY = "ssinfra_demo_2026"


def req(method: str, path: str, body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    r = urllib.request.Request(
        BASE + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json", "X-Join-Key": KEY},
    )
    try:
        with urllib.request.urlopen(r, timeout=10) as resp:
            raw = resp.read().decode("utf-8")
            try:
                return resp.status, json.loads(raw)
            except Exception:
                return resp.status, raw
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, raw


def main() -> None:
    # 1. HTML Console serves cleanly
    code, html = req("GET", "/console")
    assert code == 200 and "Multiplex Social Task Studio" in html and "6-Probe JSD Calibration" in html, f"Console check failed: {code}"

    # 2. Presets + Circle Guide + Benchmarks (including v4 JSON)
    code, pr = req("GET", "/v3/presets")
    assert code == 200 and len(pr["presets"]) == 4 and "circle_ids" in pr["presets"][0]["layers"][0]
    code, gd = req("GET", "/v3/docs/circle-guide")
    assert code == 200 and len(gd["markdown"]) > 500
    code, bm = req("GET", "/v3/benchmarks")
    assert code == 200 and "v4_osdi_real_tcp_adaptive_results.json" in bm["files"]

    # 3. Worker Lifecycle: Pause -> Resume + 6-probe details check
    code, st = req("GET", "/v1/status")
    assert code == 200 and len(st["workers"]) >= 2
    wid = list(st["workers"].keys())[0]
    assert len(st["workers"][wid]["probe_details"]) == 6, "Expected 6 probe_details!"

    code, r_p = req("POST", f"/v1/workers/{wid}/control", {"action": "pause"})
    assert code == 200 and r_p["status"] == "PAUSED", f"Pause failed: {r_p}"
    code, r_r = req("POST", f"/v1/workers/{wid}/control", {"action": "resume"})
    assert code == 200 and r_r["status"] == "ACTIVE", f"Resume failed: {r_r}"

    # 4. Unified Spec Validation: Reject invalid ratio sum & >5000 live agents (NO silent truncation!)
    p0 = dict(pr["presets"][0])
    bad_ratio = json.loads(json.dumps(p0))
    bad_ratio["circles"][0]["ratio"] = 0.50
    code, err1 = req("POST", "/v1/sims/create", bad_ratio)
    assert code == 400 and "sum to 1.00" in err1["error"], f"Expected 400 on bad ratio: {code} {err1}"

    too_big = json.loads(json.dumps(p0))
    too_big["num_agents"] = 100000
    code, err2 = req("POST", "/v1/sims/create", too_big)
    assert code == 400 and "5,000" in err2["error"], f"Expected 400 on >5000 live: {code} {err2}"

    # 5. Preview works for 100,000 agents with is_sampled=True
    code, pv = req("POST", "/v3/multiplex/preview", too_big)
    assert code == 200 and pv["is_sampled"] is True and pv["estimated_omega_simflops"] > 0

    # 6. Full Canonical Multiplex Spec Creation (testing S=0 strict sync!) -> Real execution -> Custom Fork with rebuilt spec_hash!
    valid_spec = json.loads(json.dumps(p0))
    valid_spec["sim_id"] = f"verify_v4_{int(time.time())}"
    valid_spec["num_agents"] = 120
    valid_spec["total_steps"] = 4
    valid_spec["staleness_window_s"] = 0
    valid_spec["memory_mode"] = "shard_local_3tier"
    code, cr = req("POST", "/v1/sims/create", valid_spec)
    assert code == 200 and cr["spec_hash"] and cr["staleness_window_s"] == 0 and cr["partition"]["mode"] == "v3_multiplex_hub_strip", f"Create failed: {cr}"
    sid = cr["sim_id"]

    # Also verify bad circle_ids binding returns 400
    bad_bind = json.loads(json.dumps(p0))
    bad_bind["layers"][0]["circle_ids"] = ["nonexistent_circle"]
    code, err3 = req("POST", "/v1/sims/create", bad_bind)
    assert code == 400 and "unknown circle_id" in err3["error"], f"Expected 400 on bad circle_ids: {code} {err3}"

    # Wait briefly for pre-joined workers to advance steps
    for _ in range(20):
        time.sleep(0.4)
        _, m = req("GET", f"/v1/sims/{sid}/metrics?verify=1")
        if m["watermark_min_step"] >= 2:
            break
    assert m["watermark_min_step"] >= 2, f"Sim did not advance: {m['watermark_min_step']}"
    assert len(m["step_timeseries"]) >= 2 and len(m["blocks_summary"]) >= 1
    assert m["spec_json"]["layers"][0]["name"] == "private_circle"

    # 7. Custom Counterfactual Fork from exact sealed block -> verify fresh spec_hash!
    blk_h = m["blocks_summary"][-1]["block_height"]
    code, fk = req(
        "POST",
        "/v1/sims/fork",
        {
            "parent_sim_id": sid,
            "new_sim_id": sid + "_cf",
            "from_block_height": blk_h,
            "extra_steps": 3,
            "intervention_overlay": {"type": "official_debunk", "strength": 0.0, "step": 2, "end_step": 6},
        },
    )
    assert code == 200 and fk["parent_sim_id"] == sid and fk["from_block_height"] == blk_h
    _, fm = req("GET", f"/v1/sims/{fk['sim_id']}/metrics")
    assert fm["spec_hash"] != m["spec_hash"], "Forked child must have a fresh distinct spec_hash!"
    assert fm["spec_json"]["sim_id"] == fk["sim_id"] and fm["interventions"][-1]["strength"] == 0.0

    print("ALL 9 LIVE v4 LOOP-2 CONSOLE + BACKEND E2E CHECKS PASSED 100%!")
    print(f"  Verified sim={sid} (spec_hash={cr['spec_hash']}, mode={cr['partition']['mode']}, v3_cut={cr['partition']['cut_ratio']}, fork={fk['sim_id']}@blk#{blk_h})")


if __name__ == "__main__":
    main()
