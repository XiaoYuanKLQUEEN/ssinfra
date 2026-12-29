"""Unit & Integration Tests for Census-Calibrated N=1,000 PersonDB & Pluggable External Protocol."""

from __future__ import annotations

import copy
import csv
import gzip
import importlib.util
import io
import json
import math
import re
import threading
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from societyir import compile_world
from societyir.experiment import AddressedRNG, generate_population
from societyir.personas import (
    BUILTIN_DATASET_ID,
    PersonDBRegistry,
    DEFAULT_PERSONA_CSV_PATH,
    DEFAULT_PERSONA_POOL_PATH,
    export_csv,
    filter_personas,
    generate_template_csv,
    get_facet_groups,
    get_household_members,
    load_persona_pool,
    load_persona_pool_bundle,
    parse_persondb_file,
    personas_to_societyir_population,
    sample_cohort,
    sample_persondb,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
UI_ROOT = ROOT_DIR.parent / "ssinfra-ui"
FRONTEND_PERSONA_JSON = UI_ROOT / "public" / "data" / "persona_pool.json"
SERVE_UI_PATH = UI_ROOT / "serve_ui.py"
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

# All v2 multi-life-domain fields + v3 pluggable PersonDB interchange keys
V2_V3_REQUIRED_FIELDS = [
    # v3 pluggable protocol keys
    "pid", "context", "context_zh", "context_en",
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

REQUIRED_FIELDS = V1_REQUIRED_FIELDS + V2_V3_REQUIRED_FIELDS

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

    meta = bundle["metadata"]
    assert meta["pool_id"] == BUILTIN_DATASET_ID == "china_census_cfps_1000"
    assert meta["total_personas"] == 1000
    assert len(meta["calibration_report"]) >= 18
    assert all(row["within_tolerance"] for row in meta["calibration_report"])
    benchmarks = meta["database_benchmarks"]
    assert len(benchmarks) >= 6
    bench_text = " ".join(b["dataset"] + " " + b["scale"] for b in benchmarks)
    for token in ("1,052", "10,000+", "33,000", "10,000,000", "1,000"):
        assert token in bench_text

    facet_groups = bundle["facet_groups"]
    assert [fg["id"] for fg in facet_groups] == EXPECTED_FACET_IDS
    facet_columns_flat: list[str] = []
    for fg in facet_groups:
        for req_k in ("id", "label_zh", "label_en", "source_standard", "columns"):
            assert req_k in fg and fg[req_k]
        facet_columns_flat.extend(fg["columns"])

    schema_keys = [c["key"] for c in bundle["schema_columns"]]
    assert facet_columns_flat == schema_keys
    assert schema_keys[0] == "pid"
    assert schema_keys[1] == "context"
    assert len(set(schema_keys)) == len(schema_keys) == len(REQUIRED_FIELDS)
    assert set(schema_keys) == set(REQUIRED_FIELDS)
    assert get_facet_groups() == facet_groups
    assert len(bundle["citations"]) >= 14
    assert bundle["summary_stats"]["coherence_violations"] == 0

    personas = bundle["personas"]
    assert len(personas) == 1000
    assert set(Counter(p["agil_domain"] for p in personas).keys()) == {"A", "G", "I", "L"}

    # Zero duplicates on IDs, bilingual names, and bios
    assert len({p["pid"] for p in personas}) == 1000
    assert len({p["persona_id"] for p in personas}) == 1000
    assert len({p["name_zh"] for p in personas}) == 1000
    assert len({p["name_en"] for p in personas}) == 1000
    assert len({p["bio_zh"] for p in personas}) == 1000
    assert len({p["bio_en"] for p in personas}) == 1000
    assert personas[0]["pid"] == personas[0]["persona_id"] == "P0001"
    assert personas[-1]["pid"] == personas[-1]["persona_id"] == "P1000"

    # Household IDs span F0001..F0xxx with rich multi-person linkages
    hh_counts = Counter(p["household_id"] for p in personas)
    assert all(re.match(r"^F\d{4}$", hid) for hid in hh_counts)
    assert len(hh_counts) >= 400
    assert sum(1 for c in hh_counts.values() if c >= 2) >= 250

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
        assert p["pid"] == p["persona_id"]
        assert p["context"] == p["context_zh"] and len(p["context"]) >= 30
        assert len(p["context_en"]) >= 30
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
        assert 1200 <= p["monthly_income_cny"] <= 55000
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


def test_china_census_2020_nbs_2024_marginal_calibration() -> None:
    personas = load_persona_pool()
    n = len(personas)
    assert n == 1000

    # 1. Gender (±1.5%): Male 51.2% / Female 48.8%
    g = Counter(p["gender"] for p in personas)
    assert abs(g["Male"] / n - 0.512) <= 0.015
    assert abs(g["Female"] / n - 0.488) <= 0.015

    # 2. Urban-Rural & City Tier (±1.5%)
    ct = Counter(p["city_tier"] for p in personas)
    urban = ct["Tier1"] + ct["Tier2"] + ct["Tier3"]
    assert abs(urban / n - 0.660) <= 0.015
    assert abs(ct["Tier1"] / n - 0.085) <= 0.015
    assert abs(ct["Tier2"] / n - 0.225) <= 0.015
    assert abs(ct["Tier3"] / n - 0.350) <= 0.015
    assert abs(ct["TownRural"] / n - 0.340) <= 0.015

    # 3. Adult Age (18+, ±1.5%)
    ages = [p["age"] for p in personas]
    assert abs(sum(1 for a in ages if 18 <= a <= 29) / n - 0.182) <= 0.015
    assert abs(sum(1 for a in ages if 30 <= a <= 44) / n - 0.284) <= 0.015
    assert abs(sum(1 for a in ages if 45 <= a <= 59) / n - 0.296) <= 0.015
    assert abs(sum(1 for a in ages if a >= 60) / n - 0.238) <= 0.015

    # 4. Education Attainment (18+, ±1.5%)
    edu = Counter(p["education"] for p in personas)
    assert abs(edu["MiddleSchool"] / n - 0.460) <= 0.015
    assert abs(edu["HighSchool"] / n - 0.195) <= 0.015
    assert abs(edu["Vocational"] / n - 0.145) <= 0.015
    assert abs(edu["Bachelor"] / n - 0.170) <= 0.015
    assert abs((edu["Master"] + edu["Doctorate"]) / n - 0.030) <= 0.015

    # 5. Household Size (七普 exact 2.62 -> must lie in [2.55, 2.70])
    hh_sizes: dict[str, int] = {}
    for p in personas:
        hh_sizes[p["household_id"]] = p["household_size"]
    avg_hh = sum(hh_sizes.values()) / len(hh_sizes)
    assert 2.55 <= avg_hh <= 2.70, f"avg household size {avg_hh:.3f} outside [2.55, 2.70]"

    # 6. NBS 2024 Monthly Disposable Income Quintiles (right-skewed Pareto tail)
    incomes = sorted(p["monthly_income_cny"] for p in personas)
    q_bounds = [(1200, 2200), (2300, 4000), (4100, 6800), (6900, 12500), (13000, 55000)]
    for qi, (lo, hi) in enumerate(q_bounds):
        seg = incomes[qi * 200 : (qi + 1) * 200]
        assert seg[0] >= lo and seg[-1] <= hi, f"Q{qi+1} out of bounds: {seg[0]}..{seg[-1]}"
    mean_inc = sum(incomes) / n
    median_inc = (incomes[499] + incomes[500]) / 2.0
    assert mean_inc > median_inc * 1.35, "Expected right-skewed income distribution"


def test_strict_internal_coherence_zero_contradictions() -> None:
    personas = load_persona_pool()
    time_arrow_re = re.compile(r"^\d{2}:\d{2}\s.+→\s\d{2}:\d{2}\s.+→\s\d{2}:\d{2}\s.+→\s\d{2}:\d{2}\s.+$")

    by_hh: dict[str, list[dict]] = defaultdict(list)
    for p in personas:
        pid = p["pid"]
        age = p["age"]
        emp = p["employment_status_zh"]
        sched = p["work_schedule_zh"]
        housing = p["housing_status_zh"]
        hh = p["household_type"]
        marital = p["marital_status_zh"]
        by_hh[p["household_id"]].append(p)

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

        if p["role_archetype"] == "retiree" or age >= 60:
            assert emp == "已退休", f"{pid} age {age} emp {emp}"
            assert sched == "退休自由", f"{pid} retiree schedule {sched}"
            assert housing != "按揭供房中", f"{pid} retiree mortgaged"
            assert p["health_status_zh"] != "熬夜亚健康·偶发焦虑", pid
            assert p["debt_cny"] <= 45000, pid
            min_ret_sav = {"Tier1": 120000, "Tier2": 100000, "Tier3": 70000, "TownRural": 35000}[p["city_tier"]]
            assert p["liquid_savings_cny"] >= min_ret_sav, f"{pid} savings {p['liquid_savings_cny']}"

        if housing == "按揭供房中":
            assert p["debt_cny"] >= 50000, f"{pid} mortgaged with debt {p['debt_cny']}"
        if housing == "高校宿舍":
            assert emp == "全日制在读", pid
        if housing == "乡镇自建房":
            assert p["city_tier"] in ("TownRural", "Tier3"), pid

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

        assert time_arrow_re.match(p["daily_routine_zh"]), f"{pid}: {p['daily_routine_zh']}"
        assert time_arrow_re.match(p["daily_routine_en"]), f"{pid}: {p['daily_routine_en']}"

    for tier in ("Tier1", "Tier2"):
        mort = [p["monthly_fixed_cost_cny"] for p in personas if p["city_tier"] == tier and p["housing_status_zh"] == "按揭供房中"]
        owned = [p["monthly_fixed_cost_cny"] for p in personas if p["city_tier"] == tier and p["housing_status_zh"] == "全款自有房"]
        assert mort and owned
        assert sum(mort) / len(mort) > sum(owned) / len(owned) + 1500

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


def test_csv_json_parity_compactness_and_frontend_sync(tmp_path: Path) -> None:
    bundle = load_persona_pool_bundle()
    personas = bundle["personas"]
    expected_cols = [c["key"] for c in bundle["schema_columns"]]

    assert DEFAULT_PERSONA_POOL_PATH.is_file()
    assert DEFAULT_PERSONA_CSV_PATH.is_file()
    assert FRONTEND_PERSONA_JSON.is_file()

    # Exact byte sync between backend JSON and frontend public/data JSON
    backend_bytes = DEFAULT_PERSONA_POOL_PATH.read_bytes()
    assert backend_bytes == FRONTEND_PERSONA_JSON.read_bytes()
    # Compact single-line JSON (no indentation bloat) and fast gzip wire transfer (< 1 MB)
    assert b"\n  " not in backend_bytes[:2000]
    assert len(gzip.compress(backend_bytes, compresslevel=6)) < 1_000_000

    # UTF-8-SIG BOM & Column 1=pid, Column 2=context in CSV (< 3.5 MB)
    raw_csv = DEFAULT_PERSONA_CSV_PATH.read_bytes()
    assert raw_csv.startswith(b"\xef\xbb\xbf")
    assert len(raw_csv) < 3_500_000
    with DEFAULT_PERSONA_CSV_PATH.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1000
    cols = list(rows[0].keys())
    assert cols[0] == "pid"
    assert cols[1] == "context"
    assert cols == expected_cols

    for p, r in zip(personas, rows):
        assert r["pid"] == p["pid"] == r["persona_id"]
        assert r["context"] == p["context"]
        assert r["household_id"] == p["household_id"]
        assert r["name_zh"] == p["name_zh"]
        assert int(r["age"]) == p["age"]
        assert int(r["monthly_income_cny"]) == p["monthly_income_cny"]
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
    assert len(retired) >= 200
    assert all(p["employment_status_zh"] == "已退休" and p["work_schedule_zh"] == "退休自由" for p in retired)

    mortgaged = filter_personas(housing_statuses=["按揭供房中"])
    assert len(mortgaged) > 50
    assert all(p["debt_cny"] >= 50000 for p in mortgaged)

    found = filter_personas(search_query="P0001")
    assert len(found) == 1 and found[0]["pid"] == "P0001"

    c1 = sample_cohort(24, agil_domains=["A", "G", "I", "L"], seed=42)
    c2 = sample_cohort(24, agil_domains=["A", "G", "I", "L"], seed=42)
    assert c1 == c2
    assert Counter(p["agil_domain"] for p in c1) == {"A": 6, "G": 6, "I": 6, "L": 6}
    assert len({p["pid"] for p in c1}) == 24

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


def test_pluggable_external_persondb_protocol_and_pid_sampling() -> None:
    # 1. Template CSV structure
    tpl = generate_template_csv()
    rows = list(csv.DictReader(io.StringIO(tpl)))
    assert len(rows) == 5
    assert list(rows[0].keys()) == ["pid", "name", "age", "gender", "city", "family_role", "school_or_work", "context"]

    # 2. CSV auto-alias ID + auto-synthesized context
    raw_csv = "user_id,age,region,trait\nU01,25,Beijing,cautious\nU02,42,Wuhan,optimistic\nU03,65,County,frugal\n"
    parsed = parse_persondb_file(raw_csv, name="Survey Wave 1", fmt="csv")
    assert parsed["n_rows"] == 3
    assert parsed["columns"][:2] == ["pid", "context"]
    assert parsed["facet_columns"] == ["age", "region", "trait"]
    assert parsed["context_synthesized_count"] == 3
    assert any("Auto-aliased" in w for w in parsed["warnings"])
    assert "Beijing" in parsed["records"][0]["context"]

    # 3. Duplicate pid rejected cleanly
    dup_csv = "pid,name\nX01,Alice\nX02,Bob\nX01,Carol\n"
    with pytest.raises(ValueError, match="Duplicate pid"):
        parse_persondb_file(dup_csv, name="Bad DB", fmt="csv")

    # 4. JSON upload & registry exact-pid + stratified sampling
    reg = PersonDBRegistry()
    reg_info = reg.register_dataset(tpl, name="Starter Lab Panel", fmt="csv")
    assert reg_info["ok"] is True
    ds_id = reg_info["dataset_id"]

    json_payload = json.dumps([
        {"id": "J1", "city": "Shanghai", "score": 90},
        {"id": "J2", "city": "Chengdu", "score": 55},
    ])
    j_info = reg.register_dataset(json_payload, name="JSON Pilot", fmt="json")
    assert j_info["ok"] is True and j_info["n_rows"] == 2

    listing = reg.list_datasets()
    listed_ids = [d["dataset_id"] for d in listing["datasets"]]
    assert BUILTIN_DATASET_ID in listed_ids
    assert ds_id in listed_ids
    assert j_info["dataset_id"] in listed_ids

    # Exact pid lookup on external CSV
    picked = sample_persondb(ds_id, selected_pids=["EXT003", "EXT001", "NO_SUCH_PID"], registry=reg)
    assert picked["ok"] is True
    assert picked["count"] == 2
    assert picked["pids"] == ["EXT003", "EXT001"]
    assert picked["missing_pids"] == ["NO_SUCH_PID"]

    # Exact pid lookup + stratified sampling on built-in N=1,000
    b_exact = sample_persondb(BUILTIN_DATASET_ID, selected_pids=["P0001", "P0500", "P1000"], registry=reg)
    assert b_exact["count"] == 3 and b_exact["pids"] == ["P0001", "P0500", "P1000"]

    b_strat = sample_persondb(
        BUILTIN_DATASET_ID,
        n=100,
        stratify_by="city_tier",
        filters={"age": {"min": 18, "max": 79}},
        seed=2026,
        registry=reg,
    )
    assert b_strat["count"] == 100
    assert len(set(b_strat["pids"])) == 100
    ct = b_strat["breakdown"]["city_tier"]
    assert abs(ct["TownRural"] - 34) <= 2
    assert abs(ct["Tier3"] - 35) <= 2


def test_serve_ui_persondb_http_endpoints_and_ui_build_v20() -> None:
    spec = importlib.util.spec_from_file_location("serve_ui_mod", SERVE_UI_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    server = mod.UIProxyServer(("127.0.0.1", 0), backend_url="http://127.0.0.1:18080", ui_file=mod.INDEX_HTML)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    try:
        # /healthz reports ui_build 20.0 & persondb_ready True
        with opener.open(f"{base_url}/healthz", timeout=10) as r:
            hz = json.loads(r.read().decode("utf-8"))
        assert float(hz["ui_build"]) >= 21.0
        assert hz["persondb_ready"] is True

        # GET /api/persondb/datasets
        with opener.open(f"{base_url}/api/persondb/datasets", timeout=10) as r:
            ds_resp = json.loads(r.read().decode("utf-8"))
        assert ds_resp["ok"] is True
        assert any(d["dataset_id"] == BUILTIN_DATASET_ID and d["n_rows"] == 1000 for d in ds_resp["datasets"])
        assert len(ds_resp["calibration_report"]) >= 18
        assert len(ds_resp["database_benchmarks"]) >= 6

        # GET /api/persondb/template.csv (UTF-8-SIG BOM)
        with opener.open(f"{base_url}/api/persondb/template.csv", timeout=10) as r:
            tpl_bytes = r.read()
        assert tpl_bytes.startswith(b"\xef\xbb\xbf")
        tpl_rows = list(csv.DictReader(io.StringIO(tpl_bytes.decode("utf-8-sig"))))
        assert len(tpl_rows) == 5 and list(tpl_rows[0].keys())[0] == "pid"

        # POST /api/persondb/upload (valid CSV)
        req_up = urllib.request.Request(
            f"{base_url}/api/persondb/upload",
            data=json.dumps({
                "name": "External HTTP Test",
                "format": "csv",
                "content": tpl_bytes.decode("utf-8-sig"),
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req_up, timeout=10) as r:
            up_resp = json.loads(r.read().decode("utf-8"))
        assert up_resp["ok"] is True
        assert up_resp["n_rows"] == 5
        assert len(up_resp["preview_rows"]) == 5

        # POST /api/persondb/sample exact pid lookup
        req_smp = urllib.request.Request(
            f"{base_url}/api/persondb/sample",
            data=json.dumps({
                "dataset_id": up_resp["dataset_id"],
                "selected_pids": ["EXT002", "EXT005"],
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req_smp, timeout=10) as r:
            smp_resp = json.loads(r.read().decode("utf-8"))
        assert smp_resp["ok"] is True
        assert smp_resp["count"] == 2
        assert smp_resp["pids"] == ["EXT002", "EXT005"]

        # Duplicate pid rejected with HTTP 400
        req_bad = urllib.request.Request(
            f"{base_url}/api/persondb/upload",
            data=json.dumps({"name": "Dup", "format": "csv", "content": "pid,a\n1,x\n1,y\n"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            opener.open(req_bad, timeout=10)
        assert exc_info.value.code == 400

        # Static /data/persona_pool.json supports gzip (< 1 MB over the wire)
        req_gz = urllib.request.Request(
            f"{base_url}/data/persona_pool.json",
            headers={"Accept-Encoding": "gzip"},
        )
        with opener.open(req_gz, timeout=10) as r:
            assert r.headers.get("Content-Encoding") == "gzip"
            gz_bytes = r.read()
        assert len(gz_bytes) < 1_000_000
        parsed_gz = json.loads(gzip.decompress(gz_bytes).decode("utf-8"))
        assert len(parsed_gz["personas"]) == 1000
    finally:
        server.shutdown()
        server.server_close()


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
        assert aid == p["pid"] == p["persona_id"]
        assert agent_attrs[aid]["is_institution"] is False
        assert agent_attrs[aid]["pid"] == p["pid"]
        assert agent_attrs[aid]["context"] == p["context"]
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
