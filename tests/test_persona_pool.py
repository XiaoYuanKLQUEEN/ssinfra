"""Unit & Integration Tests for the Multi-Life-Domain Relational Persona Database & SocietyIR Binding."""

from __future__ import annotations

import copy
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from societyir import compile_world
from societyir.experiment import AddressedRNG, generate_population
from societyir.personas import (
    DEFAULT_PERSONA_CSV_PATH,
    DEFAULT_PERSONA_POOL_PATH,
    export_csv,
    filter_personas,
    get_facet_groups,
    get_household_members,
    load_persona_pool,
    load_persona_pool_bundle,
    personas_to_societyir_population,
    sample_cohort,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
FRONTEND_PERSONA_JSON = ROOT_DIR.parent / "ssinfra-ui" / "public" / "data" / "persona_pool.json"
EXAMPLE_WORLD_JSON = ROOT_DIR / "societyir" / "examples" / "01_concert_scalpers_vs_lottery.societyir.json"

EXPECTED_FACET_IDS = [
    "identity",
    "family",
    "school",
    "work",
    "finance",
    "social",
    "health_routine",
    "psych",
]

# All 41 backward-compatible v1 keys MUST still be present
V1_REQUIRED_FIELDS = [
    "persona_id", "name_zh", "name_en", "age", "gender", "city_tier", "education",
    "occupation_zh", "occupation_en", "household_type", "agil_domain", "role_archetype",
    "monthly_income_cny", "liquid_savings_cny", "debt_cny", "skill_productivity",
    "economic_capital", "cultural_capital", "social_capital",
    "openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism",
    "risk_aversion", "loss_aversion_lambda", "price_sensitivity", "discount_factor_beta",
    "conformity_index", "institutional_trust", "fairness_sensitivity", "s2_deliberation_rate",
    "primary_circle", "media_channel", "network_tier", "schwartz_value",
    "bio_zh", "bio_en", "decision_motto_zh", "decision_motto_en", "recommended_scenarios",
]

# New concrete multi-life-domain fields required by v2 relational schema
V2_REQUIRED_FIELDS = [
    # identity
    "household_id", "marital_status_zh", "marital_status_en", "city_tier_zh",
    "city_zh", "city_en", "education_zh",
    # family
    "family_role_zh", "family_role_en", "household_size", "dependents_zh", "dependents_en",
    "housing_status_zh", "housing_status_en", "family_decision_role_zh", "family_decision_role_en",
    # school
    "school_status_zh", "school_status_en", "major_background_zh", "major_background_en",
    "info_learning_habit_zh", "info_learning_habit_en",
    # work
    "employment_status_zh", "employment_status_en", "work_sector_zh", "work_sector_en",
    "isco_group_zh", "isco_group_en", "work_schedule_zh", "work_schedule_en",
    "work_pressure_zh", "work_pressure_en",
    # finance
    "monthly_fixed_cost_cny", "consumption_style_zh", "consumption_style_en",
    "investment_habit_zh", "investment_habit_en",
    # social
    "offline_circles_zh", "offline_circles_en", "online_platforms_zh", "online_platforms_en",
    "community_role_zh", "community_role_en",
    # health_routine
    "health_status_zh", "health_status_en", "daily_routine_zh", "daily_routine_en",
    # psych
    "personality_summary_zh", "personality_summary_en",
]

REQUIRED_FIELDS = V1_REQUIRED_FIELDS + V2_REQUIRED_FIELDS

EDU_SCORE = {
    "MiddleSchool": 0.15,
    "HighSchool": 0.34,
    "Vocational": 0.48,
    "Bachelor": 0.72,
    "Master": 0.88,
    "Doctorate": 0.98,
}

CITY_RANK = {"Tier1": 1.0, "Tier2": 0.74, "Tier3": 0.48, "TownRural": 0.22}


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy)


def test_pool_size_facet_groups_uniqueness_and_bounds() -> None:
    bundle = load_persona_pool_bundle()
    for top_key in ("metadata", "facet_groups", "schema_columns", "summary_stats", "citations", "personas"):
        assert top_key in bundle

    facet_groups = bundle["facet_groups"]
    assert [fg["id"] for fg in facet_groups] == EXPECTED_FACET_IDS
    facet_columns_flat: list[str] = []
    for fg in facet_groups:
        for req_k in ("id", "label_zh", "label_en", "source_standard", "columns"):
            assert req_k in fg and fg[req_k]
        facet_columns_flat.extend(fg["columns"])

    schema_keys = [c["key"] for c in bundle["schema_columns"]]
    assert facet_columns_flat == schema_keys
    assert len(set(schema_keys)) == len(schema_keys) == len(REQUIRED_FIELDS)
    assert set(schema_keys) == set(REQUIRED_FIELDS)
    assert get_facet_groups() == facet_groups
    assert len(bundle["citations"]) >= 12
    assert bundle["summary_stats"]["coherence_violations"] == 0

    personas = bundle["personas"]
    assert len(personas) == 240
    assert Counter(p["agil_domain"] for p in personas) == {"A": 60, "G": 60, "I": 60, "L": 60}

    # Zero duplicates on IDs, bilingual names, and bios
    assert len({p["persona_id"] for p in personas}) == 240
    assert len({p["name_zh"] for p in personas}) == 240
    assert len({p["name_en"] for p in personas}) == 240
    assert len({p["bio_zh"] for p in personas}) == 240
    assert len({p["bio_en"] for p in personas}) == 240
    assert personas[0]["persona_id"] == "P001"
    assert personas[-1]["persona_id"] == "P240"

    # Household IDs exactly span F001-F165 with real multi-person linkages
    hh_ids = {p["household_id"] for p in personas}
    assert hh_ids == {f"F{i:03d}" for i in range(1, 166)}
    hh_counts = Counter(p["household_id"] for p in personas)
    assert sum(1 for c in hh_counts.values() if c >= 2) >= 50

    valid_city = {"Tier1", "Tier2", "Tier3", "TownRural"}
    valid_net = {"hub", "bridge", "regular", "peripheral"}
    valid_gender = {"Female", "Male"}
    valid_marital = {"未婚", "已婚", "离异", "丧偶"}
    valid_housing = {"全款自有房", "按揭供房中", "整租公寓", "合租单间", "高校宿舍", "乡镇自建房"}
    valid_decision = {"家庭财务主导者", "夫妻共同商议", "听从父母建议", "独立个人决策"}
    valid_emp = {"全职在职", "自由职业·平台零工", "私营企业主·个体户", "全日制在读", "已退休", "求职过渡期"}
    valid_sector = {"机关事业单位", "国有企业", "民营互联网与科技", "民营制造与商贸", "平台零工与配送", "医疗教育机构", "高校/无固定单位"}
    valid_cons = {"精打细算比价囤券", "家庭刚需稳健消费", "品质体验与社交打卡", "极简主义高储蓄"}
    valid_inv = {"只存银行定期与大额存单", "稳健货币基金与国债", "A股/偏股基金活跃交易", "现金流紧张暂无理财", "多元资产配置"}
    valid_health = {"身体健康·定期体检", "熬夜亚健康·偶发焦虑", "慢性病管理·定期医院复诊开药", "高龄需家属陪诊关注医保"}

    for p in personas:
        assert list(p.keys()) == schema_keys
        assert 18 <= p["age"] <= 80
        assert p["gender"] in valid_gender
        assert p["marital_status_zh"] in valid_marital
        assert p["city_tier"] in valid_city
        assert p["education"] in EDU_SCORE
        assert 1 <= p["household_size"] <= 6
        assert p["housing_status_zh"] in valid_housing
        assert p["family_decision_role_zh"] in valid_decision
        assert p["employment_status_zh"] in valid_emp
        assert p["work_sector_zh"] in valid_sector
        assert p["monthly_income_cny"] > 0
        assert p["liquid_savings_cny"] > 0
        assert p["debt_cny"] >= 0
        assert p["monthly_fixed_cost_cny"] >= 800
        assert p["consumption_style_zh"] in valid_cons
        assert p["investment_habit_zh"] in valid_inv
        assert p["network_tier"] in valid_net
        assert p["health_status_zh"] in valid_health
        assert 0.40 <= p["skill_productivity"] <= 2.50
        for cap in ("economic_capital", "cultural_capital", "social_capital"):
            assert 0 <= p[cap] <= 100
        for unit_trait in (
            "openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism",
            "risk_aversion", "price_sensitivity", "conformity_index",
            "institutional_trust", "fairness_sensitivity", "s2_deliberation_rate",
        ):
            assert 0.0 <= p[unit_trait] <= 1.0
        assert 1.10 <= p["loss_aversion_lambda"] <= 3.40
        assert 0.70 <= p["discount_factor_beta"] <= 0.99
        assert isinstance(p["recommended_scenarios"], list) and len(p["recommended_scenarios"]) >= 2


def test_strict_internal_coherence_zero_contradictions() -> None:
    personas = load_persona_pool()
    time_arrow_re = re.compile(r"^\d{2}:\d{2}\s.+→\s\d{2}:\d{2}\s.+→\s\d{2}:\d{2}\s.+→\s\d{2}:\d{2}\s.+$")

    by_hh: dict[str, list[dict]] = defaultdict(list)
    for p in personas:
        pid = p["persona_id"]
        age = p["age"]
        emp = p["employment_status_zh"]
        sched = p["work_schedule_zh"]
        housing = p["housing_status_zh"]
        hh = p["household_type"]
        marital = p["marital_status_zh"]
        by_hh[p["household_id"]].append(p)

        # Student coherence
        if emp == "全日制在读":
            assert age <= 30, f"{pid} student age {age}"
            assert sched == "高校课表弹性", f"{pid} student schedule {sched}"
            assert housing != "按揭供房中", f"{pid} student mortgaged"
            assert p["debt_cny"] <= 35000, f"{pid} student debt {p['debt_cny']}"
            assert not any(k in p["dependents_zh"] for k in ("小学", "高中", "中学", "幼儿", "孙辈")), pid
            if age <= 25:
                assert marital == "未婚", pid
            if hh == "CampusDorm":
                assert housing == "高校宿舍", pid

        # Retiree coherence
        if p["role_archetype"] == "retiree" or age >= 60:
            assert emp == "已退休", f"{pid} age {age} emp {emp}"
            assert sched == "退休自由", f"{pid} retiree schedule {sched}"
            assert housing != "按揭供房中", f"{pid} retiree mortgaged"
            assert p["health_status_zh"] != "熬夜亚健康·偶发焦虑", pid
            assert p["debt_cny"] <= 45000, pid
            assert p["liquid_savings_cny"] >= 150000, pid

        # Housing / debt / geography coherence
        if housing == "按揭供房中":
            assert p["debt_cny"] >= 50000, f"{pid} mortgaged with debt {p['debt_cny']}"
        if housing == "高校宿舍":
            assert emp == "全日制在读", pid
        if housing == "乡镇自建房":
            assert p["city_tier"] in ("TownRural", "Tier3"), pid

        # Gender & family role coherence
        if "准妈妈" in p["occupation_zh"]:
            assert p["gender"] == "Female" and marital == "已婚", pid
        if "老大哥" in p["occupation_zh"]:
            assert p["gender"] == "Male", pid
        if "父亲" in p["family_role_zh"]:
            assert p["gender"] == "Male", pid
        if "母亲" in p["family_role_zh"]:
            assert p["gender"] == "Female", pid
        if age < 31:
            assert not any(k in p["dependents_zh"] for k in ("小学", "高中", "中学", "孙辈")), pid
        if hh == "SingleYouth":
            assert p["household_size"] == 1, pid

        # ATUS 4-stop trajectory format
        assert time_arrow_re.match(p["daily_routine_zh"]), f"{pid}: {p['daily_routine_zh']}"
        assert time_arrow_re.match(p["daily_routine_en"]), f"{pid}: {p['daily_routine_en']}"

    # Mortgage fixed cost > owned-outright fixed cost within Tier1/Tier2 working adults
    for tier in ("Tier1", "Tier2"):
        mort = [p["monthly_fixed_cost_cny"] for p in personas if p["city_tier"] == tier and p["housing_status_zh"] == "按揭供房中"]
        owned = [p["monthly_fixed_cost_cny"] for p in personas if p["city_tier"] == tier and p["housing_status_zh"] == "全款自有房"]
        assert mort and owned
        assert sum(mort) / len(mort) > sum(owned) / len(owned) + 1800

    # Relational household consistency across linked members
    for hid, members in by_hh.items():
        if len(members) < 2:
            continue
        assert len({m["city_tier"] for m in members}) == 1, hid
        assert len({m["city_zh"] for m in members}) == 1, hid
        assert len({m["household_type"] for m in members}) == 1, hid
        assert len({m["household_size"] for m in members}) == 1, hid
        assert len({m["housing_status_zh"] for m in members}) == 1, hid
        assert len(members) <= members[0]["household_size"], hid
        working_married = [m for m in members if m["marital_status_zh"] == "已婚" and m["employment_status_zh"] != "已退休"]
        if len(working_married) >= 2:
            assert len({m["dependents_zh"] for m in working_married}) == 1, hid
        fetched = get_household_members(hid, personas)
        assert len(fetched) == len(members)


def test_empirical_correlations_and_social_science_contrasts() -> None:
    personas = load_persona_pool()
    ages = [float(p["age"]) for p in personas]
    edus = [EDU_SCORE[p["education"]] for p in personas]
    cities = [CITY_RANK[p["city_tier"]] for p in personas]
    log_inc = [math.log10(p["monthly_income_cny"]) for p in personas]
    log_sav = [math.log10(p["liquid_savings_cny"]) for p in personas]

    assert _pearson(ages, [p["risk_aversion"] for p in personas]) > 0.35
    assert _pearson(ages, log_sav) > 0.40
    assert _pearson(edus, [p["cultural_capital"] for p in personas]) > 0.70
    assert _pearson(edus, [p["skill_productivity"] for p in personas]) > 0.50
    assert _pearson([p["cultural_capital"] for p in personas], [p["s2_deliberation_rate"] for p in personas]) > 0.65
    assert _pearson([p["skill_productivity"] for p in personas], log_inc) > 0.65
    assert _pearson([p["economic_capital"] for p in personas], [p["price_sensitivity"] for p in personas]) < -0.60
    assert _pearson([p["openness"] for p in personas], [p["risk_aversion"] for p in personas]) < -0.45
    assert _pearson([p["neuroticism"] for p in personas], [p["loss_aversion_lambda"] for p in personas]) > 0.30
    assert _pearson([p["conscientiousness"] for p in personas], [p["discount_factor_beta"] for p in personas]) > 0.45
    assert _pearson([p["extraversion"] for p in personas], [p["social_capital"] for p in personas]) > 0.60
    assert _pearson(cities, log_inc) > 0.35

    retirees = [p for p in personas if p["role_archetype"] == "retiree"]
    entrepreneurs = [p for p in personas if p["role_archetype"] == "entrepreneur"]
    gig_workers = [p for p in personas if p["role_archetype"] == "gig_worker"]
    executives = [p for p in personas if p["role_archetype"] == "executive"]
    kols = [p for p in personas if p["role_archetype"] == "kol_creator"]
    lurkers = [p for p in personas if p["role_archetype"] == "silent_lurker"]

    assert sum(p["risk_aversion"] for p in retirees) / len(retirees) > sum(p["risk_aversion"] for p in entrepreneurs) / len(entrepreneurs) + 0.30
    assert sum(p["openness"] for p in entrepreneurs) / len(entrepreneurs) > sum(p["openness"] for p in retirees) / len(retirees) + 0.25
    assert sum(p["price_sensitivity"] for p in gig_workers) / len(gig_workers) > sum(p["price_sensitivity"] for p in executives) / len(executives) + 0.30
    assert sum(p["liquid_savings_cny"] for p in gig_workers) / len(gig_workers) < sum(p["liquid_savings_cny"] for p in retirees) / len(retirees)
    assert sum(p["debt_cny"] for p in retirees) / len(retirees) < sum(p["debt_cny"] for p in entrepreneurs) / len(entrepreneurs)
    assert sum(p["social_capital"] for p in kols) / len(kols) > sum(p["social_capital"] for p in lurkers) / len(lurkers) + 30
    assert all(p["network_tier"] in ("hub", "bridge") for p in kols)


def test_csv_json_parity_and_frontend_sync(tmp_path: Path) -> None:
    bundle = load_persona_pool_bundle()
    personas = bundle["personas"]
    expected_cols = [c["key"] for c in bundle["schema_columns"]]

    assert DEFAULT_PERSONA_POOL_PATH.is_file()
    assert DEFAULT_PERSONA_CSV_PATH.is_file()
    assert FRONTEND_PERSONA_JSON.is_file()

    # Exact byte sync between backend JSON and frontend public/data JSON
    assert DEFAULT_PERSONA_POOL_PATH.read_text(encoding="utf-8") == FRONTEND_PERSONA_JSON.read_text(encoding="utf-8")

    # UTF-8-SIG BOM & exact 8-facet column order in CSV
    raw_bytes = DEFAULT_PERSONA_CSV_PATH.read_bytes()
    assert raw_bytes.startswith(b"\xef\xbb\xbf")
    with DEFAULT_PERSONA_CSV_PATH.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 240
    assert list(rows[0].keys()) == expected_cols

    for p, r in zip(personas, rows):
        assert r["persona_id"] == p["persona_id"]
        assert r["household_id"] == p["household_id"]
        assert r["name_zh"] == p["name_zh"]
        assert r["housing_status_zh"] == p["housing_status_zh"]
        assert r["employment_status_zh"] == p["employment_status_zh"]
        assert int(r["age"]) == p["age"]
        assert int(r["monthly_income_cny"]) == p["monthly_income_cny"]
        assert int(r["monthly_fixed_cost_cny"]) == p["monthly_fixed_cost_cny"]
        assert int(r["liquid_savings_cny"]) == p["liquid_savings_cny"]
        assert abs(float(r["loss_aversion_lambda"]) - p["loss_aversion_lambda"]) < 1e-6
        assert r["recommended_scenarios"].split("|") == p["recommended_scenarios"]

    subset = filter_personas(agil_domains=["A"], city_tiers=["Tier1"])
    out_csv = export_csv(subset, tmp_path / "subset.csv")
    with out_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        sub_rows = list(csv.DictReader(fh))
    assert len(sub_rows) == len(subset) > 0


def test_filtering_and_deterministic_cohort_sampling() -> None:
    hubs = filter_personas(network_tiers=["hub"], min_s2_rate=0.55)
    assert len(hubs) > 0
    assert all(p["network_tier"] == "hub" and p["s2_deliberation_rate"] >= 0.55 for p in hubs)

    retired = filter_personas(employment_statuses=["已退休"])
    assert len(retired) >= 7
    assert all(p["employment_status_zh"] == "已退休" and p["work_schedule_zh"] == "退休自由" for p in retired)

    mortgaged = filter_personas(housing_statuses=["按揭供房中"])
    assert len(mortgaged) > 20
    assert all(p["debt_cny"] >= 50000 for p in mortgaged)

    found = filter_personas(search_query="小红书")
    assert len(found) > 0

    c1 = sample_cohort(24, agil_domains=["A", "G", "I", "L"], seed=42)
    c2 = sample_cohort(24, agil_domains=["A", "G", "I", "L"], seed=42)
    assert c1 == c2
    assert Counter(p["agil_domain"] for p in c1) == {"A": 6, "G": 6, "I": 6, "L": 6}
    assert len({p["persona_id"] for p in c1}) == 24

    macro_cohort = sample_cohort(
        20,
        role_weights={"household_worker": 8, "firm_manager": 5, "banker": 3, "policymaker": 2, "investor": 2},
        seed=2026,
    )
    assert Counter(p["role_archetype"] for p in macro_cohort) == {
        "household_worker": 8,
        "firm_manager": 5,
        "banker": 3,
        "policymaker": 2,
        "investor": 2,
    }


def test_personas_to_societyir_population_compiles_and_runs_cleanly() -> None:
    cohort = sample_cohort(
        20,
        role_weights={"investor": 4, "entrepreneur": 2, "consumer": 6, "household_worker": 4, "student": 4},
        seed=2026,
    )
    pop_spec = personas_to_societyir_population(
        cohort,
        initial_cash_scale=100,
        role_map={"investor": "scalper", "entrepreneur": "scalper", "*": "fan"},
        cash_asset="cash",
    )
    assert pop_spec["mode"] == "explicit_manifest"
    assert pop_spec["total_agents"] == 20
    assert pop_spec["roles"]["scalper"]["quota"] == 6
    assert pop_spec["roles"]["fan"]["quota"] == 14

    rng = AddressedRNG(2026)
    agent_ids, agent_attrs, ledgers = generate_population(pop_spec, rng)
    assert len(agent_ids) == 20
    for p, aid in zip(cohort, agent_ids):
        assert aid == p["persona_id"]
        assert agent_attrs[aid]["is_institution"] is False
        assert agent_attrs[aid]["household_id"] == p["household_id"]
        assert agent_attrs[aid]["daily_routine_zh"] == p["daily_routine_zh"]
        assert "psych_baseline" in agent_attrs[aid]
        assert "capitals" in agent_attrs[aid]
        assert ledgers[aid]["cash"] == int(p["liquid_savings_cny"] * 100)

    for ag in pop_spec["agents"]:
        ag["attrs"]["bot_speed"] = 960 if ag["role"] == "scalper" else 120

    world_spec = copy.deepcopy(json.loads(EXAMPLE_WORLD_JSON.read_text(encoding="utf-8")))
    world_spec["population"] = pop_spec
    compiled = compile_world(world_spec)
    assert compiled.ir_digest
    assert compiled.canonical_spec["population"]["total_agents"] == 20
    assert len(compiled.canonical_spec["population"]["agents"]) == 20
