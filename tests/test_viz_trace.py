"""End-to-end verification tests for SocietyIR v1.2 Process-Disclosure Trace Exporter,
Plain-Language Schema Catalog, Landmark Separation, Overflow Roster, Micro-Events,
External Simulation Adapter, and Live UI API."""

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
    LANDMARK_ROLES,
    OBSERVABLE_CAP_DEFAULT,
    ROSTER_EXPORT_MAX,
    SPOTLIGHT_MAX,
    interview_agent,
    project_external_simulation,
    run_schema_form_simulation,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_ROOT = REPO_ROOT.parent / "ssinfra-ui"
DEMO_TRACES_PATH = UI_ROOT / "public" / "data" / "demo_traces.json"
SCHEMA_BACKEND_PATH = REPO_ROOT / "societyir" / "schema" / "schema_catalog.json"
SCHEMA_UI_PATH = UI_ROOT / "public" / "data" / "schema_catalog.json"
SERVE_UI_PATH = UI_ROOT / "serve_ui.py"

_FORBIDDEN_INTERNAL_TOKENS = (
    "admit.clamped",
    "K12_0",
    "posted_offer.cleared",
    "balance_sheet.",
    "allocation.capacity.resolved",
    "flow.cpr.harvest_sanction",
    "cross_section.aggregated",
)


def _assert_valid_trace(trace: dict[str, Any], *, expected_min_ticks: int = 1) -> None:
    assert trace["conservation_ok"] is True
    assert trace["invariant_violations"] == []
    assert trace["total_ticks"] >= expected_min_ticks
    assert trace["population_total"] == trace["n_agents"]
    assert trace["population_total"] >= trace["human_agents_count"] >= 4
    assert trace["observable_cap_default"] == OBSERVABLE_CAP_DEFAULT
    assert trace["observable_cap_options"] == [12, 18, 24]
    assert isinstance(trace["merkle_final"], str) and len(trace["merkle_final"]) == 64
    assert 4 <= len(trace["zones"]) <= 6
    assert len(trace["kpi_defs"]) == 4
    assert len(trace["ticks"]) == trace["total_ticks"]

    # Every building zone must carry plain-language landmark status + metrics pill
    for z in trace["zones"]:
        assert z["landmark_status_zh"] and z["landmark_status_en"]
        assert z["metrics_pill"]

    # Spotlight + human roster separation
    assert 1 <= len(trace["spotlight_ids"]) <= SPOTLIGHT_MAX
    assert len(trace["agents"]) <= ROSTER_EXPORT_MAX
    assert trace["visual_agents_count"] == len(trace["spotlight_ids"])
    human_ids = {a["id"] for a in trace["agents"]}
    assert set(trace["spotlight_ids"]).issubset(human_ids)
    for a in trace["agents"]:
        assert a["is_institution"] is False
        assert a["role"] not in LANDMARK_ROLES

    eff_cap = min(trace["observable_cap_default"], len(trace["spotlight_ids"]))
    assert trace["overflow_count"] == max(0, trace["human_agents_count"] - eff_cap)

    zone_ids = {z["id"] for z in trace["zones"]}
    kpi_keys = [k["key"] for k in trace["kpi_defs"]]

    for t_idx, frame in enumerate(trace["ticks"]):
        assert frame["tick"] == t_idx
        assert isinstance(frame["merkle"], str) and len(frame["merkle"]) == 64
        assert frame["stage_summary_zh"] and frame["stage_summary_en"]
        assert len(frame["active_kernels"]) >= 1
        for k in kpi_keys:
            assert k in frame["kpis"]
            assert isinstance(frame["kpis"][k], (int, float))

        # Rich states (<=40) + compact roster_states cover EVERY exported human agent with zero overlap
        rich_states = frame["agent_states"]
        roster_states = frame["roster_states"]
        assert len(rich_states) == min(40, len(trace["agents"]))
        assert len(rich_states) + len(roster_states) == len(trace["agents"])
        rich_ids = {s["id"] for s in rich_states}
        roster_ids = {s["id"] for s in roster_states}
        assert rich_ids.isdisjoint(roster_ids)
        assert (rich_ids | roster_ids) == human_ids
        # Spotlight citizens must ALWAYS be in rich_states
        assert set(trace["spotlight_ids"]).issubset(rich_ids)

        for st in rich_states:
            assert st["id"] in human_ids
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
            assert st["status"]
            assert len(st["probs"]) >= 1
            prob_sum = sum(p["p"] for p in st["probs"])
            assert 0.95 <= prob_sum <= 1.05
            assert len(st["memory_zh"]) >= 1 and len(st["memory_en"]) >= 1

        for rs in roster_states:
            for req_key in ("id", "zone", "cog", "action", "speech_zh", "speech_en", "thought_zh", "thought_en", "cash", "status"):
                assert req_key in rs
            assert rs["zone"] in zone_ids
            assert rs["cog"] in ("S1", "S2")
            assert isinstance(rs["cash"], (int, float))
            assert rs["speech_zh"] and rs["speech_en"]

        # Live building telemetry
        zs = frame["zone_stats"]
        assert set(zs.keys()) == zone_ids
        total_counted = 0
        for zid, info in zs.items():
            assert isinstance(info["count_total"], int) and info["count_total"] >= 0
            assert info["landmark_badge_zh"] and info["landmark_badge_en"]
            assert isinstance(info["active_kernels"], list)
            total_counted += info["count_total"]
        assert total_counted == trace["human_agents_count"]

        # Concrete Smallville-style Micro-Events (5-8 per tick, plain language)
        me_list = frame["micro_events"]
        assert 5 <= len(me_list) <= 8
        for me in me_list:
            assert me["id"] and me["time_str"]
            assert me["place_id"] in zone_ids
            assert me["kind"] in ("chat", "trade", "policy", "life")
            assert me["title_zh"] and me["title_en"]
            assert me["story_zh"] and me["story_en"]
            assert me["impact_tag_zh"] and me["impact_tag_en"]
            assert isinstance(me["actors"], list)
            blob = " ".join(
                str(me[k]) for k in ("title_zh", "title_en", "story_zh", "story_en", "impact_tag_zh", "impact_tag_en")
            )
            for bad in _FORBIDDEN_INTERNAL_TOKENS:
                assert bad not in blob, f"Cryptic token {bad!r} leaked into micro_event: {blob}"

        assert len(frame["events"]) >= 1
        for arc in frame["arcs"]:
            assert arc["from"] in human_ids and arc["to"] in human_ids
            assert arc["kind"] in ("money", "policy", "info", "goods")


def test_schema_catalog_plain_language_guides_complete() -> None:
    assert SCHEMA_BACKEND_PATH.is_file()
    assert SCHEMA_UI_PATH.is_file()
    cat_backend = json.loads(SCHEMA_BACKEND_PATH.read_text(encoding="utf-8"))
    cat_ui = json.loads(SCHEMA_UI_PATH.read_text(encoding="utf-8"))
    assert cat_backend == cat_ui

    seen = 0
    by_path: dict[str, dict[str, Any]] = {}

    def _walk(nodes: list[dict[str, Any]]) -> None:
        nonlocal seen
        for node in nodes:
            seen += 1
            by_path[node["path"]] = node
            for k in ("plain_name_zh", "plain_name_en", "fill_guide_zh", "fill_guide_en"):
                assert isinstance(node.get(k), str) and len(node[k].strip()) >= 2, f"Missing {k} on {node['path']}"
            assert "example_val" in node and node["example_val"] is not None, f"Missing example_val on {node['path']}"
            _walk(node.get("children") or [])

    assert len(cat_backend["layers"]) == 7
    for layer in cat_backend["layers"]:
        _walk(layer["fields"])

    assert seen == 196
    assert "步数" in by_path["clock.total_ticks"]["plain_name_zh"]
    assert "种子" in by_path["metadata.root_seed"]["plain_name_zh"]
    assert "总人数" in by_path["population.total_agents"]["plain_name_zh"]


def test_wonderecon_real_trace_and_6_stylized_facts() -> None:
    trace = run_schema_form_simulation({"preset_id": "wonderecon_macro", "max_visual_agents": 24})
    _assert_valid_trace(trace, expected_min_ticks=13)
    assert trace["population_total"] == 156
    assert trace["human_agents_count"] == 152  # 140 households + 12 firm managers
    assert trace["institutions_count"] == 4     # 1 CB + 1 Gov + 2 Banks on landmarks
    assert len(trace["agents"]) == 152
    assert len(trace["spotlight_ids"]) == 24
    assert trace["overflow_count"] == 134       # 152 - 18 default cap
    assert trace["total_ticks"] == 13
    assert trace["ir_version"] == "1.2"

    # Pure institutions live on landmarks, NOT as fake walking citizens
    inst_roles = {lm["role"] for lm in trace["institutions"]}
    assert {"central_bank", "government", "bank"}.issubset(inst_roles)

    # All 4 human roles (incl. firm managers) must appear even in the tightest [:12] spotlight slice!
    agent_by_id = {a["id"]: a for a in trace["agents"]}
    roles_in_12 = {agent_by_id[aid]["role"] for aid in trace["spotlight_ids"][:12]}
    assert {"hh_lf", "hh_nlf", "firm_nec", "firm_lux"}.issubset(roles_in_12)

    # All 6 real macroeconomic stylized facts must pass
    sf_by_id = {sf["id"]: sf for sf in trace["stylized_facts"]}
    for fid in ("ddm", "okun", "credit_channel", "euler", "is_curve", "phillips"):
        assert fid in sf_by_id, f"Missing stylized fact {fid}"
        assert sf_by_id[fid]["passed"] is True, f"Stylized fact failed: {sf_by_id[fid]}"

    # PBOC rate-hike shocks at ticks 6, 9, 10, 12 must be extracted from real event facts
    for shock_tick in (6, 9, 10, 12):
        assert trace["ticks"][shock_tick]["shock"] is not None

    # Off-stage overflow roster citizen must be fully interviewable with grounded state
    roster_sample_id = trace["ticks"][6]["roster_states"][0]["id"]
    iv = interview_agent(trace, "加息后你怎么安排现金和储蓄？", lang="zh", agent_id=roster_sample_id, tick=6)
    assert iv["ok"] is True
    assert iv["agent_id"] == roster_sample_id
    assert iv["cited_state"]["action"]


@pytest.mark.parametrize(
    "preset_id,expected_pop,expected_humans,expected_inst,expected_ticks",
    [
        ("medical_insurance", 259, 240, 19, 10),
        ("xiaohongshu_feed", 60, 60, 0, 10),
        ("collective_governance", 40, 40, 0, 12),
    ],
)
def test_other_three_real_benchmark_traces(
    preset_id: str,
    expected_pop: int,
    expected_humans: int,
    expected_inst: int,
    expected_ticks: int,
) -> None:
    trace = run_schema_form_simulation({"preset_id": preset_id, "max_visual_agents": 24})
    _assert_valid_trace(trace, expected_min_ticks=expected_ticks)
    assert trace["population_total"] == expected_pop
    assert trace["human_agents_count"] == expected_humans
    assert trace["institutions_count"] == expected_inst
    assert len(trace["agents"]) == expected_humans
    assert len(trace["spotlight_ids"]) == 24
    assert trace["total_ticks"] == expected_ticks
    assert len(trace["stylized_facts"]) >= 1
    assert all(sf["passed"] for sf in trace["stylized_facts"])


def test_project_external_simulation_large_n_and_routing() -> None:
    ext_payload = {
        "world_id": "campus_econ_1000",
        "title_zh": "千人校园经济模拟",
        "title_en": "1000-Agent Campus Economy",
        "population_total": 1000,
        "total_ticks": 4,
        "agents": [
            {"id": "campus_bank", "role": "bank", "is_institution": True},
            {"id": "stu_01", "role": "student", "name_zh": "周子涵", "cash": 1200},
            {"id": "stu_02", "role": "student", "name_zh": "王诗涵", "cash": 850},
            {"id": "prof_01", "role": "worker", "name_zh": "李教授", "cash": 5200},
        ],
        "event_logs": [
            {"tick": 0, "actor": "stu_01", "target": "stu_02", "action": "buy", "amount": 45, "message": "周子涵向王诗涵买了二手教材"},
            {"tick": 1, "actor": "prof_01", "target": "stu_01", "action": "chat", "message": "李教授和周子涵讨论奖学金方案"},
            {"tick": 2, "actor": "stu_02", "action": "policy", "message": "学生会发起食堂补助投票"},
        ],
    }
    trace = project_external_simulation(ext_payload)
    _assert_valid_trace(trace, expected_min_ticks=4)
    assert trace["domain_profile"] == "external_adapted"
    assert trace["population_total"] == 1000
    assert trace["institutions_count"] == 1
    assert trace["human_agents_count"] == 999
    assert len(trace["agents"]) == ROSTER_EXPORT_MAX
    assert len(trace["spotlight_ids"]) == SPOTLIGHT_MAX
    assert trace["overflow_count"] == 999 - OBSERVABLE_CAP_DEFAULT
    assert len(trace["ticks"][0]["agent_states"]) == 40
    assert len(trace["ticks"][0]["roster_states"]) == ROSTER_EXPORT_MAX - 40
    assert any("二手教材" in me["story_zh"] for me in trace["ticks"][0]["micro_events"])

    # Also verify automatic dispatch through run_schema_form_simulation
    env = run_schema_form_simulation({"mode": "external", "external_simulation": ext_payload}, return_envelope=True)
    assert env["ok"] is True
    assert env["trace"]["population_total"] == 1000
    assert env["compiled_summary"]["n_agents"] == 1000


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

    # Verify custom persona names landed in exported cast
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
    # Includes real GPU Qwen2.5-3B 347-call WonderEcon reasoning + 26 multi-turn dialogues
    assert size_bytes < 7_500_000, f"demo_traces.json too large: {size_bytes} bytes"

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
        assert float(hz["ui_build"]) >= 21.0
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
