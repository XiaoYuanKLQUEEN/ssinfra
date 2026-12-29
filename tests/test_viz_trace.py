"""End-to-end verification tests for SocietyIR v1.2 Process-Disclosure Trace Exporter and Live UI API."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import threading
import urllib.request
from typing import Any

import pytest

from societyir.personas import load_persona_pool
from societyir.viz_trace import (
    export_process_trace,
    interview_agent,
    run_schema_form_simulation,
)

UI_ROOT = Path(__file__).resolve().parent.parent.parent / "ssinfra-ui"
DEMO_TRACES_PATH = UI_ROOT / "public" / "data" / "demo_traces.json"
SERVE_UI_PATH = UI_ROOT / "serve_ui.py"


def _assert_valid_trace(trace: dict[str, Any], *, expected_min_ticks: int = 1) -> None:
    assert trace["conservation_ok"] is True
    assert trace["invariant_violations"] == []
    assert trace["total_ticks"] >= expected_min_ticks
    assert trace["n_agents"] >= trace["visual_agents_count"] >= 4
    assert isinstance(trace["merkle_final"], str) and len(trace["merkle_final"]) == 64
    assert len(trace["zones"]) == 6
    assert len(trace["kpi_defs"]) == 4
    assert len(trace["agents"]) == trace["visual_agents_count"]
    assert len(trace["ticks"]) == trace["total_ticks"]

    zone_ids = {z["id"] for z in trace["zones"]}
    visual_ids = {a["id"] for a in trace["agents"]}
    kpi_keys = [k["key"] for k in trace["kpi_defs"]]

    for t_idx, frame in enumerate(trace["ticks"]):
        assert frame["tick"] == t_idx
        assert isinstance(frame["merkle"], str) and len(frame["merkle"]) == 64
        assert frame["stage_summary_zh"] and frame["stage_summary_en"]
        assert len(frame["active_kernels"]) >= 1
        for k in kpi_keys:
            assert k in frame["kpis"]
            assert isinstance(frame["kpis"][k], (int, float))
        assert len(frame["agent_states"]) == len(trace["agents"])
        for st in frame["agent_states"]:
            assert st["id"] in visual_ids
            assert st["zone"] in zone_ids
            assert 0.0 <= st["x"] <= 100.0
            assert 0.0 <= st["y"] <= 100.0
            assert st["cog"] in ("S1", "S2")
            assert 0.0 <= st["s2_prob"] <= 1.0
            assert st["speech_zh"] and st["speech_en"]
            assert st["thought_zh"] and st["thought_en"]
            assert isinstance(st["cash"], (int, float))
            assert 1 <= st["wealth_rank"] <= len(trace["agents"])
            assert isinstance(st["employed"], bool)
            assert len(st["probs"]) >= 1
            prob_sum = sum(p["p"] for p in st["probs"])
            assert 0.95 <= prob_sum <= 1.05
            assert len(st["memory_zh"]) >= 1 and len(st["memory_en"]) >= 1
        assert len(frame["events"]) >= 1
        for arc in frame["arcs"]:
            assert arc["from"] in visual_ids and arc["to"] in visual_ids
            assert arc["kind"] in ("money", "policy", "info", "goods")


def test_wonderecon_real_trace_and_6_stylized_facts() -> None:
    trace = run_schema_form_simulation({"preset_id": "wonderecon_macro", "max_visual_agents": 32})
    _assert_valid_trace(trace, expected_min_ticks=13)
    assert trace["n_agents"] == 156
    assert trace["total_ticks"] == 13
    assert trace["ir_version"] == "1.2"

    # Must include all WonderEcon roles including institutions
    roles = {a["role"] for a in trace["agents"]}
    assert {"central_bank", "government", "bank", "firm_nec", "firm_lux", "hh_lf", "hh_nlf"}.issubset(roles)

    # All 6 real macroeconomic stylized facts must pass
    sf_by_id = {sf["id"]: sf for sf in trace["stylized_facts"]}
    for fid in ("ddm", "okun", "credit_channel", "euler", "is_curve", "phillips"):
        assert fid in sf_by_id, f"Missing stylized fact {fid}"
        assert sf_by_id[fid]["passed"] is True, f"Stylized fact failed: {sf_by_id[fid]}"

    # PBOC rate-hike shocks at ticks 6, 9, 10, 12 must be extracted from real event facts
    for shock_tick in (6, 9, 10, 12):
        assert trace["ticks"][shock_tick]["shock"] is not None

    # Real arcs & rich events across ticks
    total_arcs = sum(len(t["arcs"]) for t in trace["ticks"])
    assert total_arcs >= 100


@pytest.mark.parametrize(
    "preset_id,expected_agents,expected_ticks",
    [
        ("medical_insurance", 259, 10),
        ("xiaohongshu_feed", 60, 10),
        ("collective_governance", 40, 12),
    ],
)
def test_other_three_real_benchmark_traces(
    preset_id: str,
    expected_agents: int,
    expected_ticks: int,
) -> None:
    trace = run_schema_form_simulation({"preset_id": preset_id, "max_visual_agents": 32})
    _assert_valid_trace(trace, expected_min_ticks=expected_ticks)
    assert trace["n_agents"] == expected_agents
    assert trace["total_ticks"] == expected_ticks
    assert len(trace["stylized_facts"]) >= 1
    assert all(sf["passed"] for sf in trace["stylized_facts"])


def test_form_overrides_custom_personas_and_shock_injection() -> None:
    pool = load_persona_pool()
    chosen_personas = pool[:4]
    env = run_schema_form_simulation(
        {
            "preset_id": "wonderecon_macro",
            "total_ticks": 6,
            "root_seed": 202699,
            "max_visual_agents": 24,
            "overrides": {"policy_rate_bp": 550},
            "custom_personas": chosen_personas,
            "shock_injection": {
                "tick": 3,
                "kind": "rate_hike",
                "magnitude": 150,
                "label_zh": "测试紧急加息",
                "label_en": "Test Emergency Hike",
            },
        },
        return_envelope=True,
    )
    assert env["ok"] is True
    trace = env["trace"]
    summary = env["compiled_summary"]
    _assert_valid_trace(trace, expected_min_ticks=6)
    assert trace["total_ticks"] == 6
    assert summary["conservation_ok"] is True
    assert summary["ticks_run"] == 6

    # Verify custom persona names landed in visual cast
    cast_names = {a["name_zh"] for a in trace["agents"]}
    assert chosen_personas[0]["name_zh"] in cast_names

    # Verify injected shock took effect at tick 3
    assert trace["ticks"][3]["shock"] is not None
    assert trace["ticks"][3]["kpis"]["policy_rate_pct"] >= 6.5

    # Verify non-benchmark hierarchical_catalog preset also compiles & runs cleanly
    workplace_trace = run_schema_form_simulation(
        {"preset_id": "workplace_involution", "total_ticks": 4, "max_visual_agents": 12}
    )
    _assert_valid_trace(workplace_trace, expected_min_ticks=4)


def test_interview_agent_grounded_bilingual() -> None:
    trace = run_schema_form_simulation({"preset_id": "collective_governance", "total_ticks": 4, "max_visual_agents": 16})
    target_agent = trace["agents"][0]
    res_zh = interview_agent(trace, "你对算力公投和罚金怎么看？", lang="zh", agent_id=target_agent["id"], tick=3)
    res_en = interview_agent(trace, "How do you feel about the compute referendum?", lang="en", agent_id=target_agent["id"], tick=3)

    assert res_zh["ok"] is True
    assert target_agent["name_zh"] in res_zh["reply"]
    assert res_zh["cited_state"]["action"]
    assert res_en["ok"] is True
    assert target_agent["name_en"] in res_en["reply"]


def test_demo_traces_json_bundle_valid_and_compact() -> None:
    assert DEMO_TRACES_PATH.is_file(), f"Missing {DEMO_TRACES_PATH}"
    size_bytes = DEMO_TRACES_PATH.stat().st_size
    assert size_bytes < 1_550_000, f"demo_traces.json too large: {size_bytes} bytes"

    bundle = json.loads(DEMO_TRACES_PATH.read_text(encoding="utf-8"))
    traces = bundle["traces"]
    for pid in ("wonderecon_macro", "medical_insurance", "xiaohongshu_feed", "collective_governance"):
        assert pid in traces
        _assert_valid_trace(traces[pid])
        assert traces[pid]["conservation_ok"] is True


def test_serve_ui_live_api_endpoints() -> None:
    spec = importlib.util.spec_from_file_location("serve_ui_mod", SERVE_UI_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    httpd = mod.UIProxyServer(("127.0.0.1", 0), backend_url="http://127.0.0.1:18080", ui_file=mod.INDEX_HTML)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _get_json(path: str) -> dict[str, Any]:
        with opener.open(f"{base}{path}", timeout=30) as resp:
            assert resp.status == 200
            return json.loads(resp.read().decode("utf-8"))

    def _post_json(path: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{base}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=60) as resp:
            assert resp.status == 200
            return json.loads(resp.read().decode("utf-8"))

    try:
        hz = _get_json("/healthz")
        assert hz["ok"] is True
        assert hz["ui_build"] == "17.0"
        assert hz["societyir_ready"] is True

        schema = _get_json("/api/societyir/schema")
        assert "presets" in schema or "layers" in schema or "summary" in schema

        personas = _get_json("/api/personas?agil=A&limit=5")
        assert personas["ok"] is True
        assert len(personas["personas"]) == 5
        assert all(p["agil_domain"] == "A" for p in personas["personas"])

        traces = _get_json("/api/societyir/traces")
        assert "wonderecon_macro" in traces["traces"]

        run_resp = _post_json(
            "/api/societyir/run",
            {"preset_id": "collective_governance", "total_ticks": 4, "max_visual_agents": 16},
        )
        assert run_resp["ok"] is True
        assert run_resp["trace"]["conservation_ok"] is True
        assert run_resp["compiled_summary"]["ticks_run"] == 4

        shock_resp = _post_json(
            "/api/societyir/shock",
            {"preset_id": "collective_governance", "total_ticks": 4, "shock_tick": 2, "kind": "fiscal_stimulus"},
        )
        assert shock_resp["ok"] is True
        assert shock_resp["trace"]["ticks"][2]["shock"] is not None

        first_aid = run_resp["trace"]["agents"][0]["id"]
        iv_resp = _post_json(
            "/api/societyir/interview",
            {"preset_id": "collective_governance", "agent_id": first_aid, "tick": 3, "question": "怎么看公投结果？", "lang": "zh"},
        )
        assert iv_resp["ok"] is True
        assert iv_resp["agent_id"] == first_aid
        assert len(iv_resp["reply"]) > 15
    finally:
        httpd.shutdown()
        httpd.server_close()
