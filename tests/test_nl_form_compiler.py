"""Tests for Natural-Language-to-SocietyIR Auto-Compiler, Rich Cognitive States,
Multi-Turn Peer Dialogues, Real A100 LLM Artifact Auto-Merge, and Live /api/societyir/nl_compile."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import threading
import urllib.request
from typing import Any

import pytest

from societyir.compiler.validator import compile_world
from societyir.schema.nl_form_compiler import (
    compile_nl_to_societyir,
    translate_nl_field_value,
)
from societyir.semantics.engine import ReferenceEngine
from societyir import viz_trace
from societyir.viz_trace import export_process_trace, run_schema_form_simulation

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVE_UI_PATH = REPO_ROOT.parent / "ssinfra-ui" / "serve_ui.py"


def _assert_rich_cognitive_trace(trace: dict[str, Any]) -> None:
    assert "llm_provenance" in trace
    prov = trace["llm_provenance"]
    assert prov["mode"] in ("real_gpu_llm", "deterministic_ir")
    for k in ("gpu_name", "model_id", "total_llm_calls", "tokens_per_sec", "wall_seconds", "n_dialogues"):
        assert k in prov

    assert len(trace["ticks"]) >= 1
    for frame in trace["ticks"]:
        assert isinstance(frame.get("dialogues"), list) and len(frame["dialogues"]) >= 1
        for dlg in frame["dialogues"]:
            assert dlg["id"] and dlg["place_id"]
            assert dlg["topic_zh"] and dlg["topic_en"]
            assert isinstance(dlg["turns"], list) and len(dlg["turns"]) >= 2
            for turn in dlg["turns"]:
                for tk in ("speaker_id", "speaker_name_zh", "speaker_name_en", "text_zh", "text_en"):
                    assert turn.get(tk), f"Missing {tk} in dialogue turn: {turn}"

        assert len(frame["agent_states"]) >= 1
        for st in frame["agent_states"]:
            em = st.get("emotion")
            assert isinstance(em, dict)
            assert em["label_zh"] and em["label_en"]
            assert 0.0 <= float(em["intensity"]) <= 1.0
            assert 0.0 <= float(em["stress_level"]) <= 1.0
            for field in (
                "observation_zh",
                "observation_en",
                "belief_update_zh",
                "belief_update_en",
                "cot_reasoning_zh",
                "cot_reasoning_en",
                "action_plan_zh",
                "action_plan_en",
                "reflection_zh",
                "reflection_en",
            ):
                assert isinstance(st.get(field), str) and len(st[field].strip()) >= 10, f"Thin/missing {field}"
            # CoT reasoning must be multi-sentence, never a single short clause
            assert st["cot_reasoning_zh"].count("。") >= 2, f"Expected multi-sentence ZH CoT: {st['cot_reasoning_zh']}"
            assert st["cot_reasoning_en"].count(".") >= 2, f"Expected multi-sentence EN CoT: {st['cot_reasoning_en']}"


def test_chinese_macro_nl_prompt_compilation_and_execution() -> None:
    res = compile_nl_to_societyir(
        {
            "nl_prompt": "模拟200人连续跑16个月，第5个月加息75bp，个税5%",
            "base_template": "wonderecon_macro",
        }
    )
    assert res["ok"] is True
    assert res["valid"] is True
    assert isinstance(res["extracted_summary_zh"], list) and len(res["extracted_summary_zh"]) >= 3
    assert isinstance(res["extracted_summary_en"], list) and len(res["extracted_summary_en"]) >= 3

    spec = res["world_spec"]
    assert spec["clock"]["total_ticks"] == 16
    assert spec["population"]["total_agents"] == 200
    assert sum(st["weight"] for st in spec["population"]["strata"]) == 200
    assert spec["institutions"]["inst_balance_sheet"]["params"]["pit_bp"] == 500

    # Verify tick 5 rate hike (+75bp over 510bp baseline -> 585bp)
    ev_t5 = next((ev for ev in spec["events"] if ev.get("tick") == 5), None)
    assert ev_t5 is not None
    assert ev_t5["payload"]["public_state"]["policy_rate_bp"] == 585

    # Verify compiled spec executes deterministically with zero invariant violations
    compiled = compile_world(spec)
    sim = ReferenceEngine(compiled).run(ticks=4)
    assert sim.invariant_violations == []
    assert len(sim.final_snapshot.agent_attrs) == 200


def test_english_macro_nl_prompt_compilation() -> None:
    res = compile_nl_to_societyir(
        {
            "nl_prompt": "Simulate 180 agents for 14 months with a 75bp rate hike in month 4 and a 50bp rate hike in month 8, VAT 8%",
            "base_template": "custom_macro",
        }
    )
    assert res["ok"] is True
    assert res["valid"] is True
    spec = res["world_spec"]
    assert spec["clock"]["total_ticks"] == 14
    assert spec["population"]["total_agents"] == 180
    assert spec["institutions"]["inst_goods_necessity"]["params"]["vat_bp"] == 800
    assert spec["institutions"]["inst_goods_luxury"]["params"]["vat_bp"] == 800

    ev_by_tick = {ev["tick"]: ev for ev in spec["events"]}
    assert 4 in ev_by_tick and 8 in ev_by_tick
    assert ev_by_tick[4]["payload"]["public_state"]["policy_rate_bp"] == 585
    assert ev_by_tick[8]["payload"]["public_state"]["policy_rate_bp"] == 635


def test_nl_fields_and_single_field_translation() -> None:
    # Single-field live translations
    roles_t = translate_nl_field_value("population.roles", "120个普通家庭、15家企业、2家银行和1家央行")
    assert roles_t["ok"] is True
    assert roles_t["strata_weights"]["hh_lf"] + roles_t["strata_weights"]["hh_nlf"] == 120
    assert roles_t["strata_weights"]["firm_nec"] + roles_t["strata_weights"]["firm_lux"] == 15
    assert roles_t["strata_weights"]["bank"] == 2
    assert roles_t["strata_weights"]["central_bank"] == 1

    ev_t = translate_nl_field_value("events.emit", "第4个月央行加息75个基点，第8个月再加息50bp")
    assert ev_t["ok"] is True
    assert len(ev_t["shocks"]) == 2
    assert ev_t["shocks"][0]["tick"] == 4 and ev_t["shocks"][0]["delta_bp"] == 75
    assert ev_t["shocks"][1]["tick"] == 8 and ev_t["shocks"][1]["delta_bp"] == 50

    res_t = translate_nl_field_value("resources", "现金、必需品、奢侈品、股票、国债")
    assert res_t["ok"] is True
    assert {"cash", "goods_necessity", "goods_luxury", "stock_necessity", "gov_bond"}.issubset(
        set(res_t["parsed_value"].keys())
    )

    ticks_t = translate_nl_field_value("clock.total_ticks", "连续模拟16个月")
    assert ticks_t["ok"] is True and ticks_t["parsed_value"] == 16

    tax_t = translate_nl_field_value("constraints", "个税降到5%，消费税10%")
    assert tax_t["ok"] is True
    assert tax_t["parsed_value"]["pit_bp"] == 500
    assert tax_t["parsed_value"]["vat_bp"] == 1000

    # Full compilation from nl_fields (zero manual JSON!)
    full = compile_nl_to_societyir(
        {
            "base_template": "wonderecon_macro",
            "nl_fields": {
                "metadata.title": "央行加息与减税联立政策实验",
                "clock.total_ticks": "连续模拟16个月",
                "population.roles": "120个普通家庭、15家企业、2家银行和1家央行",
                "events.emit": "第4个月央行加息75个基点，第8个月再加息50bp",
                "resources": "现金、必需品、奢侈品、股票、国债",
                "constraints": "个税降到5%，消费税10%",
            },
        }
    )
    assert full["ok"] is True and full["valid"] is True
    spec = full["world_spec"]
    assert spec["metadata"]["title"] == "央行加息与减税联立政策实验"
    assert spec["clock"]["total_ticks"] == 16
    assert "gov_bond" in spec["resources"]
    assert spec["institutions"]["inst_balance_sheet"]["params"]["pit_bp"] == 500
    # 120 HH + 15 firms + 2 banks + 1 CB + 1 Gov = 139 agents
    assert spec["population"]["total_agents"] == 139
    compiled = compile_world(spec)
    sim = ReferenceEngine(compiled).run(ticks=3)
    assert sim.invariant_violations == []


def test_custom_non_macro_nl_prompt_routes_to_nl_compiler() -> None:
    res = compile_nl_to_societyir({"nl_prompt": "模拟医院门诊改革与患者排队分流"})
    assert res["ok"] is True
    assert res["valid"] is True
    assert res["domain_archetype"] == "medical_insurance"
    assert any("医疗" in s for s in res["extracted_summary_zh"])

    # Also verify full end-to-end execution through run_schema_form_simulation
    env = run_schema_form_simulation(
        {"nl_prompt": "模拟医院门诊改革与患者排队分流", "total_ticks": 4, "max_visual_agents": 16},
        return_envelope=True,
    )
    assert env["ok"] is True
    assert env["trace"]["conservation_ok"] is True
    assert env["trace"]["domain_profile"] == "medical_insurance"
    assert "nl_compile" in env
    _assert_rich_cognitive_trace(env["trace"])


def test_rich_cognitive_fields_and_real_a100_llm_artifact_merge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Offline/local run has rich multi-field cognitive states & deterministic_ir provenance
    monkeypatch.setattr(viz_trace, "REAL_LLM_A100_ARTIFACT_PATH", tmp_path / "absent.json")
    offline_trace = run_schema_form_simulation(
        {"nl_prompt": "模拟156人连续跑4个月，第2个月加息75bp", "max_visual_agents": 16}
    )
    _assert_rich_cognitive_trace(offline_trace)
    assert offline_trace["llm_provenance"]["mode"] == "deterministic_ir"
    assert offline_trace["llm_provenance"]["n_dialogues"] >= 4

    # 2. When wonderecon_real_llm_a100_run.json exists, auto-merge real GPU LLM cognitive states & dialogues
    sample_aid = offline_trace["ticks"][0]["agent_states"][0]["id"]
    peer_aid = offline_trace["ticks"][0]["agent_states"][1]["id"]
    fake_a100_path = tmp_path / "wonderecon_real_llm_a100_run.json"
    fake_a100_payload = {
        "llm_provenance": {
            "mode": "real_gpu_llm",
            "gpu_name": "NVIDIA A100-SXM4-80GB",
            "model_id": "Qwen/Qwen2.5-14B-Instruct",
            "total_llm_calls": 624,
            "tokens_per_sec": 1842.5,
            "wall_seconds": 38.4,
        },
        "ticks": [
            {
                "tick": 0,
                "agent_states": [
                    {
                        "agent_id": sample_aid,
                        "emotion": {
                            "label_zh": "高度警惕",
                            "label_en": "High Alert",
                            "intensity": 0.86,
                            "stress_level": 0.78,
                        },
                        "observation_zh": "A100实测观察：央行释放紧缩信号，房贷利率上行预期增强。",
                        "observation_en": "A100 live observation: PBOC tightening signal raises mortgage expectations.",
                        "belief_update_zh": "A100实测信念更新：将未来半年利率预期上调 75bp。",
                        "belief_update_en": "A100 belief update: revised 6-month policy rate outlook up by 75bp.",
                        "cot_reasoning_zh": "我先盘点了家庭月供与现金储备，发现加息会显著增加利息支出。结合存款利率上行趋势，我将闲置现金优先配置定期存款并延后非必需消费。这样可以有效对冲未来两个季度的现金流不确定性。",
                        "cot_reasoning_en": "I reviewed our household mortgage obligations and liquid cash buffer under tighter rates. Because deposit yields are rising, shifting idle cash into term deposits beats speculative equity bids. This protects cash flow stability over the next two quarters.",
                        "speech_zh": "加息周期先把现金流守牢，定存更稳妥。",
                        "speech_en": "Locking in term deposits first makes more sense in a rate-hike cycle.",
                        "action_plan_zh": "本月先转存一部分定期，下月再观察股票估值变化。",
                        "action_plan_en": "Move spare cash to deposits this month and reassess equities next month.",
                        "reflection_zh": "面对加息冲击提前留足流动性缓冲非常关键。",
                        "reflection_en": "Building a liquidity buffer early is crucial during rate hikes.",
                        "probs": [
                            {"action": "deposit_order", "label_zh": "存款", "label_en": "Save", "p": 0.72},
                            {"action": "goods_order", "label_zh": "消费", "label_en": "Buy", "p": 0.28},
                        ],
                    }
                ],
                "dialogues": [
                    {
                        "id": "a100_dlg_0",
                        "place_id": "commercial_bank",
                        "topic_zh": "A100实测邻里储蓄对话",
                        "topic_en": "A100 Live Peer Savings Dialogue",
                        "turns": [
                            {
                                "speaker_id": sample_aid,
                                "text_zh": "刚在银行网点看了最新挂牌利率，你打算转定期吗？",
                                "text_en": "Just checked the new deposit board at the bank—are you locking a term deposit?",
                            },
                            {
                                "speaker_id": peer_aid,
                                "text_zh": "打算先转三成现金进去，留一部分应对日常买菜和房租。",
                                "text_en": "Yes, shifting 30% into deposits while keeping liquid cash for rent and groceries.",
                            },
                        ],
                    }
                ],
            }
        ],
    }
    fake_a100_path.write_text(json.dumps(fake_a100_payload, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(viz_trace, "REAL_LLM_A100_ARTIFACT_PATH", fake_a100_path)

    merged_trace = run_schema_form_simulation(
        {"preset_id": "wonderecon_macro", "total_ticks": 3, "max_visual_agents": 16}
    )
    _assert_rich_cognitive_trace(merged_trace)
    assert merged_trace["llm_provenance"]["mode"] == "real_gpu_llm"
    assert merged_trace["llm_provenance"]["gpu_name"] == "NVIDIA A100-SXM4-80GB"
    assert merged_trace["llm_provenance"]["total_llm_calls"] == 624

    merged_st = next(s for s in merged_trace["ticks"][0]["agent_states"] if s["id"] == sample_aid)
    assert merged_st["emotion"]["label_zh"] == "高度警惕"
    assert "A100实测观察" in merged_st["observation_zh"]
    assert "A100实测信念更新" in merged_st["belief_update_zh"]
    assert merged_st["probs"][0]["action"] == "deposit_order"
    assert merged_trace["ticks"][0]["dialogues"][0]["id"] == "a100_dlg_0"

    # 3. Also test exact Colab script schema (`provenance`, dict `ticks["0"]["agents"]`,
    #    flat `emotion_zh`/`emotion_intensity` 0-100, `probs` without `action`, `dialogue_id`)
    colab_a100_path = tmp_path / "wonderecon_colab_exact.json"
    colab_payload = {
        "provenance": {
            "mode": "real_gpu_llm",
            "gpu_name": "NVIDIA A100-SXM4-40GB",
            "model_id": "Qwen/Qwen2.5-7B-Instruct",
            "total_llm_calls": 338,
            "tokens_per_sec": 1245.8,
            "wall_seconds": 64.2,
            "n_dialogues": 26,
        },
        "ticks": {
            "0": {
                "tick": 0,
                "agents": {
                    sample_aid: {
                        "agent_id": sample_aid,
                        "emotion_zh": "审慎紧张",
                        "emotion_en": "Cautiously Tense",
                        "emotion_intensity": 82,
                        "stress_level": 74,
                        "observation_zh": "Colab A100实测观察：首月基准利率设定在 5.10%。",
                        "observation_en": "Colab A100 live observation: initial policy rate set at 5.10%.",
                        "belief_update_zh": "Colab A100信念更新：预计后续加息周期将抬高月供。",
                        "belief_update_en": "Colab A100 belief update: expect further tightening to raise loan costs.",
                        "cot_reasoning_zh": "我仔细核对了家庭现金与房贷月供，发现利率上行对家庭现金流影响显著。相比追高股票，我更倾向于先保留必需品消费并增加银行定期储蓄。等后续利率明朗再考虑调整风险资产配置。",
                        "cot_reasoning_en": "I carefully checked family cash and mortgage costs as rates tighten. Compared with chasing equities, protecting essentials and increasing term deposits is far safer. I will wait for policy clarity before taking new equity risk.",
                        "speech_zh": "先稳住家庭现金流和定期存款，不急着加杠杆。",
                        "speech_en": "Stabilizing household cash flow and deposits comes first.",
                        "action_plan_zh": "优先完成基本采买并将结余存入商业银行。",
                        "action_plan_en": "Cover staples first and deposit surplus cash at the bank.",
                        "reflection_zh": "加息初期守住流动性是应对后续波动的关键。",
                        "reflection_en": "Preserving liquidity early is key to weathering rate hikes.",
                        "probs": [
                            {"label_zh": "银行定存", "label_en": "Bank Deposit", "p": 0.55},
                            {"label_zh": "日常消费", "label_en": "Daily Buy", "p": 0.30},
                            {"label_zh": "股票调仓", "label_en": "Stock Trade", "p": 0.15},
                        ],
                    }
                },
                "dialogues": [
                    {
                        "dialogue_id": "dlg_t00_0",
                        "place_id": "goods_market",
                        "topic_zh": "Colab A100实测菜篮子对话",
                        "topic_en": "Colab A100 Live Grocery Chat",
                        "turns": [
                            {
                                "speaker_id": sample_aid,
                                "speaker_name_zh": "市民甲",
                                "speaker_name_en": "Citizen A",
                                "text_zh": "最近物价和利率都在动，你家这个月怎么安排开销？",
                                "text_en": "With prices and rates moving, how are you budgeting this month?",
                            },
                            {
                                "speaker_id": peer_aid,
                                "speaker_name_zh": "市民乙",
                                "speaker_name_en": "Citizen B",
                                "text_zh": "先保证日用品采买，多余的钱存银行吃利息最安心。",
                                "text_en": "Covering staples first and putting surplus into bank deposits feels safest.",
                            },
                            {
                                "speaker_id": sample_aid,
                                "speaker_name_zh": "市民甲",
                                "speaker_name_en": "Citizen A",
                                "text_zh": "我也是这个打算，等央行后续动作明朗再看。",
                                "text_en": "Same plan here—let's see what the central bank does next.",
                            },
                        ],
                    }
                ],
            }
        },
    }
    colab_a100_path.write_text(json.dumps(colab_payload, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(viz_trace, "REAL_LLM_A100_ARTIFACT_PATH", colab_a100_path)

    colab_trace = run_schema_form_simulation(
        {"preset_id": "wonderecon_macro", "total_ticks": 2, "max_visual_agents": 16}
    )
    _assert_rich_cognitive_trace(colab_trace)
    assert colab_trace["llm_provenance"]["mode"] == "real_gpu_llm"
    assert colab_trace["llm_provenance"]["total_llm_calls"] == 338
    st_c = next(s for s in colab_trace["ticks"][0]["agent_states"] if s["id"] == sample_aid)
    assert st_c["emotion"] == {
        "label_zh": "审慎紧张",
        "label_en": "Cautiously Tense",
        "intensity": 0.82,
        "stress_level": 0.74,
    }
    assert len(st_c["probs"]) == 3
    assert st_c["probs"][0]["label_zh"] == "银行定存"
    assert colab_trace["ticks"][0]["dialogues"][0]["id"] == "dlg_t00_0"


def test_serve_ui_nl_compile_live_http() -> None:
    spec = importlib.util.spec_from_file_location("serve_ui_v19_mod", SERVE_UI_PATH)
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

        # 1. Full NL-to-SocietyIR compilation over HTTP
        comp = _post_json(
            "/api/societyir/nl_compile",
            {
                "nl_prompt": "模拟200人连续跑16个月，第5个月加息75bp，个税5%",
                "base_template": "wonderecon_macro",
            },
        )
        assert comp["ok"] is True
        assert comp["valid"] is True
        assert comp["world_spec"]["clock"]["total_ticks"] == 16
        assert comp["world_spec"]["population"]["total_agents"] == 200

        # 2. Single-field live translation over HTTP
        single = _post_json(
            "/api/societyir/nl_compile",
            {
                "field_path": "events.emit",
                "nl_text": "第4个月央行加息75个基点，第8个月再加息50bp",
            },
        )
        assert single["ok"] is True
        assert len(single["shocks"]) == 2

        # 3. Direct NL run via /api/societyir/run
        run_resp = _post_json(
            "/api/societyir/run",
            {
                "nl_prompt": "模拟医院门诊改革与患者排队分流",
                "total_ticks": 3,
                "max_visual_agents": 12,
            },
        )
        assert run_resp["ok"] is True
        assert run_resp["trace"]["conservation_ok"] is True
        assert "nl_compile" in run_resp
        _assert_rich_cognitive_trace(run_resp["trace"])

        # 4. Live local player speech broadcast via /api/societyir/broadcast
        demo_bundle = _get_json("/api/societyir/traces?preset=wonderecon_macro")
        macro_trace = demo_bundle["trace"]
        local_resp = _post_json(
            "/api/societyir/broadcast",
            {
                "trace": macro_trace,
                "tick": 1,
                "player": {"name": "研究员小李", "role": "Observer", "zone": "goods_market"},
                "message": "听说超市必需品下周要涨价15%，大家怎么看？",
                "scope": "local",
            },
        )
        assert local_resp["ok"] is True
        ev_l = local_resp["broadcast_event"]
        for k in ("id", "time_str", "place_id", "kind", "title_zh", "title_en", "story_zh", "story_en", "actors", "impact_tag_zh", "impact_tag_en"):
            assert ev_l.get(k), f"Missing {k} in local broadcast_event"
        assert ev_l["kind"] == "player_speech"
        assert ev_l["place_id"] == "goods_market"
        assert 2 <= len(local_resp["reactions"]) <= 4
        for rx in local_resp["reactions"]:
            for k in (
                "agent_id",
                "name_zh",
                "name_en",
                "zone",
                "emote",
                "emotion_zh",
                "emotion_en",
                "reply_zh",
                "reply_en",
                "memory_entry_zh",
                "memory_entry_en",
                "belief_shift_zh",
                "belief_shift_en",
            ):
                assert rx.get(k), f"Missing {k} in local reaction: {rx}"
            assert rx["emote"] in ("!", "?", "💬", "🪙", "♥")

        # 5. Live global megaphone broadcast via /api/societyir/broadcast
        global_resp = _post_json(
            "/api/societyir/broadcast",
            {
                "trace": macro_trace,
                "tick": 2,
                "player": {"name": "政策观察员", "role": "Policy Analyst", "zone": "central_bank"},
                "message": "央行下月可能再次加息75bp，是否会影响房贷和定存？",
                "scope": "global",
            },
        )
        assert global_resp["ok"] is True
        ev_g = global_resp["broadcast_event"]
        assert ev_g["kind"] == "player_megaphone"
        assert ev_g["place_id"] == "town_square"
        assert len(global_resp["reactions"]) == 4
        distinct_zones = {rx["zone"] for rx in global_resp["reactions"]}
        assert len(distinct_zones) >= 2
        distinct_replies = {rx["reply_zh"] for rx in global_resp["reactions"]}
        assert len(distinct_replies) == 4
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_multi_circle_and_cross_circle_density_compilation() -> None:
    circles = [
        {
            "circle_id": "family",
            "name": "核心家庭与亲友圈",
            "member_rule_nl": "所有抽样市民（按家庭户号自动成团）",
            "topology": "cliques",
            "intra_density_pct": 85,
            "delay_ticks": 0,
            "fidelity_pct": 95,
        },
        {
            "circle_id": "work_school",
            "name": "职场与校园同行圈",
            "member_rule_nl": "所有在职员工与在校学生",
            "topology": "watts_strogatz_small_world",
            "intra_density_pct": 52,
            "delay_ticks": 0,
            "fidelity_pct": 88,
        },
        {
            "circle_id": "online_media",
            "name": "线上公共平台与意见领袖圈",
            "member_rule_nl": "活跃网民与 KOL",
            "topology": "power_law_hub",
            "intra_density_pct": 22,
            "delay_ticks": 1,
            "fidelity_pct": 74,
        },
        {
            "circle_id": "neighborhood_hoa",
            "name": "小区业主互助群",
            "member_rule_nl": "同城同小区住户",
            "topology": "sbm_community",
            "intra_density_pct": 64,
            "delay_ticks": 0,
            "fidelity_pct": 90,
        },
    ]
    cross_density = {
        "family__work_school": 30,
        "work_school__online_media": 55,
        "family__online_media": 18,
        "family__neighborhood_hoa": 72,
    }
    res = compile_nl_to_societyir(
        {
            "nl_prompt": "模拟200人连续跑12个月，第4个月加息50bp",
            "base_template": "wonderecon_macro",
            "social_circles": circles,
            "cross_circle_density": cross_density,
        }
    )
    assert res["ok"] is True and res["valid"] is True
    spec = res["world_spec"]
    assert spec["ir_version"] == "1.3"
    layers = spec["communication"]["layers"]
    for c in circles:
        cid = c["circle_id"]
        assert cid in layers
        assert layers[cid]["layer_id"] == cid
        assert layers[cid]["generator"] == c["topology"]
        assert layers[cid]["params"]["intra_density_bp"] == c["intra_density_pct"] * 100
        assert layers[cid]["params"]["member_rule_nl"] == c["member_rule_nl"]
        assert layers[cid]["delay"] == c["delay_ticks"]
        assert layers[cid]["fidelity_bp"] == c["fidelity_pct"] * 100

    rels = spec["population"]["role_relations"]
    rel_map = {r["relation"]: r for r in rels if str(r.get("relation", "")).startswith("cross_circle_bridge:")}
    assert len(rel_map) == 4
    for pair_key, pct in cross_density.items():
        r = rel_map[f"cross_circle_bridge:{pair_key}"]
        assert r["strength_bp"] == pct * 100

    compiled = compile_world(spec)
    assert compiled.ir_digest == res["ir_digest"]


def test_custom_rules_non_monetary_quota_and_ab_parallel_world_compilation() -> None:
    res = compile_nl_to_societyir(
        {
            "nl_prompt": "模拟80名患者在三甲医院排队挂号与口碑传播，共7天",
            "enable_resources": True,
            "resources_nl": "三甲医院每日限号30个，无金钱交易",
            "custom_rules_nl": [
                {
                    "rule_id": "r_queue_word",
                    "title": "候诊抱怨与分流口碑",
                    "rule_nl": "若连续两天未挂上号，患者倾向在社区群提醒邻居改去社区诊所",
                }
            ],
            "agent_prompt_instruction": "请结合家庭照护负担与就医距离权衡是否继续排队。",
            "output_charts": [
                "opinion_curve",
                "circle_comparison_bar",
                "network_cascade",
                "event_timeline",
            ],
            "ab_parallel_world": {
                "enabled": True,
                "b_world_change_nl": "B 世界增加 10 个弹性分流号源并提前发布候诊提醒",
            },
        }
    )
    assert res["ok"] is True and res["valid"] is True
    spec = res["world_spec"]
    assert spec["ir_version"] == "1.3"

    # Zero cash injected for explicitly non-monetary capacitated quota!
    assert "cash" not in (spec.get("resources") or {})
    assert "clinic_slots" in spec["resources"]
    assert spec["resources"]["clinic_slots"]["kind"] == "CAPACITATED"
    assert spec["resources"]["clinic_slots"]["capacity"] == 30
    assert spec["resources"]["clinic_slots"]["reset_each_tick"] is True

    # Custom NL rules & prompt addendum stored for 100% reproducibility
    meta_rules = spec["constraints"]["meta_rules"]
    assert any(r["rule_id"] == "nl_r_queue_word" for r in meta_rules)
    manifest = spec["metadata"]["reproducibility_manifest"]
    assert manifest["agent_prompt_instruction"] == "请结合家庭照护负担与就医距离权衡是否继续排队。"
    assert len(manifest["custom_rules_nl"]) == 1
    for dec in spec["decisions"].values():
        assert dec["agent_prompt_instruction"] == "请结合家庭照护负担与就医距离权衡是否继续排队。"

    # Charts & A/B parallel control world
    assert spec["evaluation"]["output_charts"] == [
        "opinion_curve",
        "circle_comparison_bar",
        "network_cascade",
        "event_timeline",
    ]
    assert len(spec["evaluation"]["metrics"]) == 4
    ab = spec["evaluation"]["ab_parallel_world"]
    assert ab["enabled"] is True
    assert ab["same_cohort"] is True
    assert ab["same_seed"] == spec["metadata"]["root_seed"]
    assert any(cf.get("name") == "parallel_ab_world_b" for cf in spec["evaluation"]["counterfactuals"])

    # Cleanly compiles through SocietyIR validator
    compiled = compile_world(spec)
    assert compiled.ir_digest == res["ir_digest"]


def test_schema_catalog_v13_plain_language_and_research_fields() -> None:
    backend_cat = json.loads((REPO_ROOT / "societyir" / "schema" / "schema_catalog.json").read_text(encoding="utf-8"))
    ui_cat = json.loads((REPO_ROOT.parent / "ssinfra-ui" / "public" / "data" / "schema_catalog.json").read_text(encoding="utf-8"))
    assert backend_cat == ui_cat

    steps = {s["step_id"]: s for s in backend_cat["standard_steps"]}
    s1 = {f["key"]: f for f in steps["step_1_world"]["fields"]}
    assert s1["description"]["label_zh"] == "自然语言世界目标（决定重点观测的核心曲线）"
    assert s1["description"]["label_en"] == "World Goal & Core Curves to Observe"
    assert "核心演化曲线" in s1["description"]["help_zh"]
    s2 = {f["key"]: f for f in steps["step_2_persondb"]["fields"]}
    assert s2["source_type"]["default"] == "china_census_cfps_10000"
    assert s2["source_type"]["enum"][0]["value"] == "china_census_cfps_10000"
    assert s2["source_type"]["enum"][0]["label_zh"] == "内置 · ssinfra 自建中国全切面合成人口基准库（2026 版 · NBS 2025 · 10,000 人）"
    assert s2["sample_size"]["max"] == 10000
    assert s2["context_column"]["plain_name_zh"] == "人物背景描述列（给大模型读的人设文本）"
    assert s2["filter_rule"]["plain_name_zh"] == "筛选并抽取哪些人（人群抽样条件）"

    s3 = {f["key"]: f for f in steps["step_3_social"]["fields"]}
    assert len(s3["social_circles"]["default"]) == 3
    assert s3["cross_circle_density"]["default"] == {
        "family__work_school": 30,
        "work_school__online_media": 55,
        "family__online_media": 18,
    }

    s4 = {f["key"]: f for f in steps["step_4_mechanisms"]["fields"]}
    assert s4["custom_mechanisms"]["type"] == "custom_mechanism_list"
    assert s4["enable_resources"]["plain_name_zh"] == "实验中是否存在有限的名额、预算、积分或金钱？（没有可跳过）"
    assert s4["enable_resources"]["default"] is False
    assert "custom_rules_nl" in s4 and "agent_prompt_instruction" in s4 and "resources_nl" in s4

    # Top-level 4-group, 14-chart catalog
    chart_catalog = backend_cat["chart_catalog"]
    assert [g["group_id"] for g in chart_catalog] == ["evolution", "network", "resources", "micro_causal"]
    assert [len(g["charts"]) for g in chart_catalog] == [3, 3, 4, 4]
    assert backend_cat["summary"]["chart_group_count"] == 4
    assert backend_cat["summary"]["chart_count"] == 14

    expected_14 = [
        "opinion_curve",
        "tipping_phase_transition",
        "emotion_stress_timeline",
        "circle_comparison_bar",
        "network_cascade",
        "polarization_echo_chamber",
        "macro_kpi_lines",
        "distribution_gini",
        "market_clearing_gap",
        "queue_congestion_heatmap",
        "ab_ate_did_diff",
        "individual_cot_replay",
        "s1_s2_cognitive_ratio",
        "event_timeline",
    ]
    s5 = {f["key"]: f for f in steps["step_5_shocks"]["fields"]}
    assert s5["metrics"]["plain_name_zh"] == "模拟结束后，想看哪些结果图表？"
    chart_vals = [opt["value"] for opt in s5["metrics"]["options"]]
    assert chart_vals == expected_14
    assert s5["custom_charts_nl"]["type"] == "string_list"
    assert s5["counterfactual_branch"]["plain_name_zh"] == "平行世界 A/B 对照实验（如果不干预会怎样？）"


def test_custom_mechanisms_and_14_charts_compilation() -> None:
    all_14_charts = [
        "opinion_curve",
        "tipping_phase_transition",
        "emotion_stress_timeline",
        "circle_comparison_bar",
        "network_cascade",
        "polarization_echo_chamber",
        "macro_kpi_lines",
        "distribution_gini",
        "market_clearing_gap",
        "queue_congestion_heatmap",
        "ab_ate_did_diff",
        "individual_cot_replay",
        "s1_s2_cognitive_ratio",
        "event_timeline",
    ]
    custom_mechs = [
        {
            "mech_id": "m_custom_1",
            "name": "邻里互助与声誉借贷",
            "trigger_nl": "遭遇突发困难或资金缺口时",
            "interaction_logic_nl": "向同社区高信任邻居求助，对方依据自身储蓄与历史口碑决定是否施援",
            "effect_nl": "更新双边信任度与互助声誉",
        },
        {
            "mech_id": "m_custom_2",
            "name": "社区团购议价联盟",
            "trigger_nl": "必需品价格单期涨幅超过 10% 时",
            "interaction_logic_nl": "同小区居民发起拼单并在群内接龙，凑满阈值后向商户议价",
            "effect_nl": "降低成交单价并提升社区凝聚力",
        },
    ]
    custom_charts = [
        "按学历分组的疫苗接种率对比折线图",
        "不同收入五分位的储蓄率箱线图",
    ]

    res = compile_nl_to_societyir(
        {
            "nl_prompt": "模拟100人连续跑6个月，第3个月加息50bp",
            "base_template": "wonderecon_macro",
            "custom_mechanisms": custom_mechs,
            "output_charts": all_14_charts,
            "custom_charts_nl": custom_charts,
        }
    )
    assert res["ok"] is True and res["valid"] is True
    spec = res["world_spec"]
    assert spec["ir_version"] == "1.3"

    # Custom mechanisms compiled cleanly into decisions, constraints.meta_rules, and reproducibility manifest
    assert len(spec["decisions"]) >= 1
    for dec in spec["decisions"].values():
        assert dec["custom_mechanisms"] == custom_mechs

    meta_rules = {r["rule_id"]: r for r in spec["constraints"]["meta_rules"]}
    assert "nl_mech_m_custom_1" in meta_rules
    assert "nl_mech_m_custom_2" in meta_rules
    assert meta_rules["nl_mech_m_custom_1"]["name"] == "邻里互助与声誉借贷"
    assert meta_rules["nl_mech_m_custom_1"]["trigger_nl"] == "遭遇突发困难或资金缺口时"

    manifest = spec["metadata"]["reproducibility_manifest"]
    assert manifest["custom_mechanisms"] == custom_mechs
    assert manifest["output_charts"] == all_14_charts
    assert manifest["custom_charts_nl"] == custom_charts

    # All 14 catalog charts + 2 bespoke NL charts compiled into evaluation
    ev = spec["evaluation"]
    assert ev["output_charts"] == all_14_charts
    assert ev["custom_charts_nl"] == custom_charts
    assert len(ev["metrics"]) == 16
    assert [m["metric_id"] for m in ev["metrics"][:14]] == all_14_charts
    assert [m["kind"] for m in ev["metrics"][14:]] == ["custom_chart", "custom_chart"]
    assert [m["prompt_nl"] for m in ev["metrics"][14:]] == custom_charts

    # Valid SocietyIR v1.3 compilation + deterministic execution
    compiled = compile_world(spec)
    assert compiled.ir_digest == res["ir_digest"]
    sim = ReferenceEngine(compiled).run(ticks=2)
    assert sim.invariant_violations == []

    # Verify custom_charts_nl alone also compiles cleanly on zero-asset world
    za_res = compile_nl_to_societyir(
        {
            "nl_prompt": "模拟80名居民疫情疫苗接种与口罩防疫，共6天",
            "custom_mechanisms": [custom_mechs[0]],
            "custom_charts_nl": ["按学历分组的疫苗接种率对比折线图"],
        }
    )
    assert za_res["ok"] is True and za_res["valid"] is True
    za_spec = za_res["world_spec"]
    assert za_spec["ir_version"] == "1.3"
    assert za_spec["resources"] == {}
    assert za_spec["evaluation"]["custom_charts_nl"] == ["按学历分组的疫苗接种率对比折线图"]
    assert any(m["kind"] == "custom_chart" for m in za_spec["evaluation"]["metrics"])
    assert za_spec["metadata"]["reproducibility_manifest"]["custom_mechanisms"] == [custom_mechs[0]]
    assert compile_world(za_spec).ir_digest == za_res["ir_digest"]
