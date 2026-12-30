"""Unit & Integration Tests for Census-Calibrated N=10,000 PersonDB v5.0.0 (`SSInfra-CN-Personas-2026`, `columnar_v4`) & Paginated API."""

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
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from societyir import compile_world
from societyir.experiment import AddressedRNG, generate_population
from societyir.personas import (
    BUILTIN_DATASET_ID,
    DATASET_ID_ALIASES,
    DEFAULT_PERSONA_CSV_PATH,
    DEFAULT_PERSONA_POOL_PATH,
    PersonDBRegistry,
    clear_persona_pool_cache,
    export_csv,
    filter_personas,
    generate_template_csv,
    get_facet_groups,
    get_household_members,
    get_persona_by_id,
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
    "civic_wellbeing",
    "psych",
    "nemotron_narratives",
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
    "pid", "context", "context_zh", "context_en",
    "household_id", "marital_status_zh", "marital_status_en", "city_tier_zh",
    "city_zh", "city_en", "education_zh",
    "family_role_zh", "family_role_en", "household_size", "dependents_zh", "dependents_en",
    "housing_status_zh", "housing_status_en", "family_decision_role_zh", "family_decision_role_en",
    "school_status_zh", "school_status_en", "major_background_zh", "major_background_en",
    "info_learning_habit_zh", "info_learning_habit_en",
    "employment_status_zh", "employment_status_en", "work_sector_zh", "work_sector_en",
    "isco_group_zh", "isco_group_en", "work_schedule_zh", "work_schedule_en",
    "work_pressure_zh", "work_pressure_en",
    "monthly_fixed_cost_cny", "consumption_style_zh", "consumption_style_en",
    "investment_habit_zh", "investment_habit_en",
    "offline_circles_zh", "offline_circles_en", "online_platforms_zh", "online_platforms_en",
    "community_role_zh", "community_role_en",
    "health_status_zh", "health_status_en", "daily_routine_zh", "daily_routine_en",
    "personality_summary_zh", "personality_summary_en",
]

# 8 newly audited real-world sociological variables (15 keys) added in v4.0.0
V4_REQUIRED_FIELDS = [
    "province_region_zh", "province_region_en",
    "hukou_type_zh", "hukou_type_en",
    "social_insurance_zh", "social_insurance_en",
    "subjective_class",
    "civic_value_stance_zh", "civic_value_stance_en",
    "life_satisfaction",
    "mental_distress_cesd",
    "digital_literacy_zh", "digital_literacy_en",
    "mobility_commute_zh", "mobility_commute_en",
]

# 26 Nemotron-Personas aligned & official China standards (GB/T 2260 + GB/T 4754-2017) columns added in v5.0.0
V5_REQUIRED_FIELDS = [
    "province_zh", "province_en", "province_code_gb2260",
    "gb4754_industry_code", "gb4754_industry_zh", "gb4754_industry_en",
    "cultural_background_zh", "cultural_background_en",
    "skills_and_expertise_zh", "skills_and_expertise_en",
    "hobbies_and_interests_zh", "hobbies_and_interests_en",
    "career_goals_and_ambitions_zh", "career_goals_and_ambitions_en",
    "persona_general_zh", "persona_general_en",
    "persona_professional_zh", "persona_professional_en",
    "persona_family_social_zh", "persona_family_social_en",
    "persona_consumption_finance_zh", "persona_consumption_finance_en",
    "persona_digital_media_zh", "persona_digital_media_en",
    "persona_lifestyle_wellness_zh", "persona_lifestyle_wellness_en",
]

REQUIRED_FIELDS = V1_REQUIRED_FIELDS + V2_V3_REQUIRED_FIELDS + V4_REQUIRED_FIELDS + V5_REQUIRED_FIELDS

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


def test_columnar_v4_decoding_speed_and_cache() -> None:
    raw_disk = json.loads(DEFAULT_PERSONA_POOL_PATH.read_text(encoding="utf-8"))
    assert raw_disk["format"] == "columnar_v4"
    assert "columns" in raw_disk and "rows" in raw_disk
    assert "personas" not in raw_disk  # No redundant dict bloat on disk
    assert len(raw_disk["rows"]) == 10000
    assert raw_disk["columns"][0] == "pid"
    assert raw_disk["columns"][1] == "context"

    clear_persona_pool_cache()
    t0 = time.perf_counter()
    personas_cold = load_persona_pool()
    cold_s = time.perf_counter() - t0
    assert len(personas_cold) == 10000
    assert cold_s < 1.5, f"Cold columnar decode too slow: {cold_s:.3f}s"

    t1 = time.perf_counter()
    personas_warm = load_persona_pool()
    warm_s = time.perf_counter() - t1
    assert len(personas_warm) == 10000
    assert warm_s < 0.05, f"Warm cached load too slow: {warm_s:.4f}s"

    p5000 = get_persona_by_id("P05000")
    assert p5000 is not None and p5000["pid"] == "P05000"
    assert get_persona_by_id("NO_SUCH_ID") is None


def test_pool_size_9_facets_provenance_uniqueness_and_bounds() -> None:
    bundle = load_persona_pool_bundle()
    for top_key in ("metadata", "facet_groups", "schema_columns", "summary_stats", "citations", "personas"):
        assert top_key in bundle

    meta = bundle["metadata"]
    assert meta["pool_id"] == BUILTIN_DATASET_ID == "china_census_cfps_10000"
    assert meta["version"] == "5.0.0"
    assert meta["dataset_edition"] == "SSInfra-CN-Personas-2026"
    assert meta["edition_year"] == 2026
    assert meta["data_origin"] == "self_curated_synthetic_benchmark"
    assert "2026 版" in meta["title_zh"]
    assert "并非直接下载" in meta["provenance_statement_zh"]
    assert meta["total_personas"] == 10000
    assert meta["facet_group_count"] == 10
    assert meta["field_count"] == len(REQUIRED_FIELDS) == 135
    assert meta["provinces_covered"] == 31
    assert meta["household_province_conflicts"] == 0
    assert meta["gb4754_sectors_covered"] >= 15
    na = meta["nemotron_alignment"]
    assert na["multi_angle_slices"] == 6
    assert na["provinces_covered"] == 31
    assert na["household_province_conflicts"] == 0
    assert "GB/T 2260" in na["standards"] and "GB/T 4754-2017" in na["standards"]
    assert "synthetically calibrated" in meta["provenance_statement_en"].lower()
    assert "迭代分层边际" in meta["provenance_statement_zh"]
    assert "未爬取" in meta["provenance_statement_zh"]
    assert len(meta["calibration_report"]) == 35
    assert all(row["within_tolerance"] for row in meta["calibration_report"]), [
        r for r in meta["calibration_report"] if not r["within_tolerance"]
    ]

    benchmarks = meta["database_benchmarks"]
    assert len(benchmarks) >= 6
    bench_text = " ".join(b["dataset"] + " " + b["scale"] for b in benchmarks)
    for token in ("1,052", "~10,000", "10,000+", "33,000", "10,000,000", "10,000 + External Unlimited"):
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
    assert len(bundle["citations"]) >= 16
    assert bundle["summary_stats"]["coherence_violations"] == 0

    personas = bundle["personas"]
    assert len(personas) == 10000
    assert set(Counter(p["agil_domain"] for p in personas).keys()) == {"A", "G", "I", "L"}

    # Zero duplicates on IDs, bilingual names, bios, and all 6 Nemotron narrative slices across all 10,000 rows
    assert len({p["pid"] for p in personas}) == 10000
    assert len({p["persona_id"] for p in personas}) == 10000
    assert len({p["name_zh"] for p in personas}) == 10000
    assert len({p["name_en"] for p in personas}) == 10000
    assert len({p["bio_zh"] for p in personas}) == 10000
    assert len({p["bio_en"] for p in personas}) == 10000
    for slice_k in (
        "persona_general_zh", "persona_general_en",
        "persona_professional_zh", "persona_professional_en",
        "persona_family_social_zh", "persona_family_social_en",
        "persona_consumption_finance_zh", "persona_consumption_finance_en",
        "persona_digital_media_zh", "persona_digital_media_en",
        "persona_lifestyle_wellness_zh", "persona_lifestyle_wellness_en",
    ):
        assert len({p[slice_k] for p in personas}) == 10000, f"Duplicate detected in {slice_k}"
    assert len({p["province_code_gb2260"] for p in personas}) == 31
    assert len({p["province_zh"] for p in personas}) == 31
    assert personas[0]["pid"] == personas[0]["persona_id"] == "P00001"
    assert personas[-1]["pid"] == personas[-1]["persona_id"] == "P10000"

    # Household IDs span F0001..Fxxxx with rich multi-person linkages
    hh_counts = Counter(p["household_id"] for p in personas)
    assert all(re.match(r"^F\d{4,}$", hid) for hid in hh_counts)
    assert len(hh_counts) >= 4000
    assert sum(1 for c in hh_counts.values() if c >= 2) >= 2000

    valid_city = {"Tier1", "Tier2", "Tier3", "TownRural"}
    valid_net = {"hub", "bridge", "regular", "peripheral"}
    valid_gender = {"Female", "Male"}
    valid_hukou = {"非农/城镇户口", "农业户口"}
    valid_ins = {"职工医保+职工养老", "城乡居民医保+居保", "机关事业/商业补充", "暂无基本医保"}
    valid_civic = {"社会保障与公平优先", "市场效率与竞争优先", "稳健务实折中", "创新开放与多元包容"}
    valid_dig = {"高·善交叉核查", "中·常规检索辨别", "低·易受推送与转发影响"}
    valid_mob = {"地铁/公交 45分钟", "自驾 30分钟", "电动车/步行 15分钟", "居家/无固定通勤"}

    for p in personas:
        assert list(p.keys()) == schema_keys
        assert p["pid"] == p["persona_id"]
        assert p["context"] == p["context_zh"] and len(p["context"]) >= 40
        assert len(p["context_en"]) >= 40
        assert 18 <= p["age"] <= 80
        assert p["gender"] in valid_gender
        assert p["city_tier"] in valid_city
        assert p["province_region_zh"].startswith(("东部·", "中部·", "西部·", "东北·"))
        assert p["hukou_type_zh"] in valid_hukou
        assert p["social_insurance_zh"] in valid_ins
        assert 1 <= p["subjective_class"] <= 10
        assert p["civic_value_stance_zh"] in valid_civic
        assert 1 <= p["life_satisfaction"] <= 10
        assert 0 <= p["mental_distress_cesd"] <= 24
        assert p["digital_literacy_zh"] in valid_dig
        assert p["mobility_commute_zh"] in valid_mob
        assert p["education"] in EDU_SCORE
        assert 1 <= p["household_size"] <= 6
        assert 440 <= p["monthly_income_cny"] <= 44000
        assert p["liquid_savings_cny"] > 0
        assert p["debt_cny"] >= 0
        assert p["monthly_fixed_cost_cny"] >= 450
        assert p["network_tier"] in valid_net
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


def test_china_census_2020_nbs_2025_nhsa_2025_marginal_calibration() -> None:
    personas = load_persona_pool()
    n = len(personas)
    assert n == 10000

    # 1. Gender (七普 exact): Male 51.24% (5,124) / Female 48.76% (4,876)
    g = Counter(p["gender"] for p in personas)
    assert g["Male"] == 5124 and g["Female"] == 4876

    # 2. Urban-Rural & City Tier (NBS 2025 Communiqué, pub. Feb 2026: exact 67.89%)
    ct = Counter(p["city_tier"] for p in personas)
    assert ct["Tier1"] == 870
    assert ct["Tier2"] == 2330
    assert ct["Tier3"] == 3589
    assert ct["TownRural"] == 3211
    assert ct["Tier1"] + ct["Tier2"] + ct["Tier3"] == 6789

    # 3. 4 Macro-Regions (七普 exact): Eastern 39.9%, Central 25.8%, Western 27.1%, Northeast 7.2%
    reg = Counter(p["province_region_zh"].split("·")[0] for p in personas)
    assert reg["东部"] == 3990
    assert reg["中部"] == 2580
    assert reg["西部"] == 2710
    assert reg["东北"] == 720

    # 4. Hukou migrant gap: 46.0% urban hukou vs 67.89% urban residence
    hk = Counter(p["hukou_type_zh"] for p in personas)
    assert hk["非农/城镇户口"] == 4600
    assert hk["农业户口"] == 5400

    # 5. Adult Age 18+ (七普 rescaled exact)
    ages = [p["age"] for p in personas]
    assert sum(1 for a in ages if 18 <= a <= 29) == 1820
    assert sum(1 for a in ages if 30 <= a <= 44) == 2840
    assert sum(1 for a in ages if 45 <= a <= 59) == 2960
    assert sum(1 for a in ages if a >= 60) == 2380

    # 6. Education Attainment 18+ (七普 2020 + NBS 2025 baseline exact)
    edu = Counter(p["education"] for p in personas)
    assert edu["MiddleSchool"] == 4600
    assert edu["HighSchool"] == 1950
    assert edu["Vocational"] == 1450
    assert edu["Bachelor"] == 1700
    assert edu["Master"] + edu["Doctorate"] == 300

    # 7. Household Size (七普 exact 2.62 ± 0.03)
    hh_sizes: dict[str, int] = {}
    for p in personas:
        hh_sizes[p["household_id"]] = p["household_size"]
    avg_hh = sum(hh_sizes.values()) / len(hh_sizes)
    assert 2.59 <= avg_hh <= 2.65, f"avg household size {avg_hh:.4f} outside [2.59, 2.65]"

    # 8. NBS 2025 (pub. Feb 2026) Official Five-Quintile Per-Capita Disposable Income + National Mean (±6%)
    incomes = sorted(p["monthly_income_cny"] for p in personas)
    annual_targets = [10150, 22702, 35536, 55586, 103778]
    for qi, tgt_yr in enumerate(annual_targets):
        seg = incomes[qi * 2000 : (qi + 1) * 2000]
        mean_yr = (sum(seg) / len(seg)) * 12.0
        rel_err = abs(mean_yr - tgt_yr) / tgt_yr
        assert rel_err <= 0.002, f"Q{qi+1} mean ¥{mean_yr:,.0f}/yr vs target ¥{tgt_yr:,}/yr (err={rel_err:.3%})"
    overall_yr = (sum(incomes) / n) * 12.0
    assert abs(overall_yr - 43377) / 43377 <= 0.06, f"Overall mean ¥{overall_yr:,.0f}/yr outside 43,377 ± 6%"
    median_inc = (incomes[4999] + incomes[5000]) / 2.0
    assert (sum(incomes) / n) > median_inc * 1.15

    # 9. NHSA 2025 (pub. 2026) Basic Medical Insurance Coverage (95.0% insured: 27.7% employee/gov, 67.3% resident, 5.0% uninsured)
    ins = Counter(p["social_insurance_zh"] for p in personas)
    assert ins["职工医保+职工养老"] + ins["机关事业/商业补充"] == 2770
    assert ins["城乡居民医保+居保"] == 6730
    assert ins["暂无基本医保"] == 500
    assert n - ins["暂无基本医保"] == 9500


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
            assert age <= 30, pid
            assert sched == "高校课表弹性", pid
            assert housing != "按揭供房中", pid
            assert p["debt_cny"] <= 35000, pid
            assert p["social_insurance_zh"] != "暂无基本医保", pid

        if p["role_archetype"] == "retiree" or age >= 60:
            assert emp == "已退休", pid
            assert sched == "退休自由", pid
            assert housing != "按揭供房中", pid
            assert p["mobility_commute_zh"] == "居家/无固定通勤", pid
            assert p["social_insurance_zh"] != "暂无基本医保", pid
            assert p["health_status_zh"] != "熬夜亚健康·偶发焦虑", pid
            assert p["debt_cny"] <= 45000, pid
            min_ret_sav = {"Tier1": 120000, "Tier2": 100000, "Tier3": 70000, "TownRural": 35000}[p["city_tier"]]
            assert p["liquid_savings_cny"] >= min_ret_sav, pid

        if p["role_archetype"] == "farmer":
            assert p["hukou_type_zh"] == "农业户口", pid
        if p["city_tier"] == "TownRural":
            assert "地铁" not in p["mobility_commute_zh"], pid
        if p["social_insurance_zh"] == "暂无基本医保":
            assert p["work_sector_zh"] not in ("机关事业单位", "国有企业", "医疗教育机构"), pid

        if housing == "按揭供房中":
            assert p["debt_cny"] >= 50000, pid
        if housing == "高校宿舍":
            assert emp == "全日制在读", pid
        if housing == "乡镇自建房":
            assert p["city_tier"] in ("TownRural", "Tier3"), pid

        assert time_arrow_re.match(p["daily_routine_zh"]), pid
        assert time_arrow_re.match(p["daily_routine_en"]), pid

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
        assert len({m["province_region_zh"] for m in members}) == 1, hid
        assert len({m["province_zh"] for m in members}) == 1, hid
        assert len({m["province_code_gb2260"] for m in members}) == 1, hid
        assert len({m["household_type"] for m in members}) == 1, hid
        assert len({m["household_size"] for m in members}) == 1, hid
        assert len({m["housing_status_zh"] for m in members}) == 1, hid
        assert len(members) <= members[0]["household_size"], hid

    sample_multi = next(hid for hid, ms in by_hh.items() if len(ms) >= 2)
    assert len(get_household_members(sample_multi, personas)) == len(by_hh[sample_multi])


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
    assert _pearson([p["skill_productivity"] for p in personas], log_inc) > 0.60
    assert _pearson([p["economic_capital"] for p in personas], [p["price_sensitivity"] for p in personas]) < -0.60
    assert _pearson([p["openness"] for p in personas], [p["risk_aversion"] for p in personas]) < -0.45
    assert _pearson([p["neuroticism"] for p in personas], [p["loss_aversion_lambda"] for p in personas]) > 0.30
    assert _pearson([p["conscientiousness"] for p in personas], [p["discount_factor_beta"] for p in personas]) > 0.45
    assert _pearson([p["extraversion"] for p in personas], [p["social_capital"] for p in personas]) > 0.60
    assert _pearson(cities, log_inc) > 0.35

    # Newly audited v4 sociological correlations
    assert _pearson(log_inc, [float(p["subjective_class"]) for p in personas]) > 0.55
    assert _pearson(edus, [float(p["subjective_class"]) for p in personas]) > 0.45
    assert _pearson([float(p["life_satisfaction"]) for p in personas], [float(p["mental_distress_cesd"]) for p in personas]) < -0.55


def test_csv_columnar_json_parity_and_frontend_sync(tmp_path: Path) -> None:
    bundle = load_persona_pool_bundle()
    personas = bundle["personas"]
    expected_cols = [c["key"] for c in bundle["schema_columns"]]

    assert DEFAULT_PERSONA_POOL_PATH.is_file()
    assert DEFAULT_PERSONA_CSV_PATH.is_file()
    assert FRONTEND_PERSONA_JSON.is_file()

    backend_bytes = DEFAULT_PERSONA_POOL_PATH.read_bytes()
    frontend_bytes = FRONTEND_PERSONA_JSON.read_bytes()
    assert b"\n  " not in backend_bytes[:2000]
    # Cloudflare Pages safe < 14 MB static stratified preview slice covering all 31 provinces
    assert len(frontend_bytes) < 14_000_000, f"Frontend static JSON exceeds 14 MB safety cap: {len(frontend_bytes):,} bytes"
    frontend_parsed = json.loads(frontend_bytes.decode("utf-8"))
    assert frontend_parsed["format"] == "columnar_v4"
    assert frontend_parsed["columns"] == expected_cols
    assert 1000 <= len(frontend_parsed["rows"]) <= 2000
    assert frontend_parsed["metadata"]["total_personas"] == 10000
    assert frontend_parsed["metadata"]["static_preview_rows"] == len(frontend_parsed["rows"])
    prov_idx = expected_cols.index("province_code_gb2260")
    assert len({r[prov_idx] for r in frontend_parsed["rows"]}) == 31
    assert frontend_parsed["metadata"]["calibration_report"] == bundle["metadata"]["calibration_report"]
    assert frontend_parsed["metadata"]["database_benchmarks"] == bundle["metadata"]["database_benchmarks"]
    gz_bytes = gzip.compress(backend_bytes, compresslevel=6)
    assert len(gz_bytes) < 25_000_000, f"gzipped 10k columnar JSON unexpectedly large: {len(gz_bytes):,} bytes"
    assert len(gz_bytes) < len(backend_bytes) * 0.28

    raw_csv = DEFAULT_PERSONA_CSV_PATH.read_bytes()
    assert raw_csv.startswith(b"\xef\xbb\xbf")
    with DEFAULT_PERSONA_CSV_PATH.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 10000
    cols = list(rows[0].keys())
    assert cols[0] == "pid" and cols[1] == "context"
    assert cols == expected_cols

    for idx in (0, 250, 4999, 9999):
        p, r = personas[idx], rows[idx]
        assert r["pid"] == p["pid"] == r["persona_id"]
        assert r["context"] == p["context"]
        assert r["province_region_zh"] == p["province_region_zh"]
        assert r["hukou_type_zh"] == p["hukou_type_zh"]
        assert r["social_insurance_zh"] == p["social_insurance_zh"]
        assert int(r["subjective_class"]) == p["subjective_class"]
        assert int(r["mental_distress_cesd"]) == p["mental_distress_cesd"]
        assert r["recommended_scenarios"].split("|") == p["recommended_scenarios"]

    subset = filter_personas(province_regions=["东部"], hukou_types=["农业户口"], city_tiers=["Tier1"])
    assert len(subset) > 0
    out_csv = export_csv(subset, tmp_path / "subset.csv")
    with out_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == len(subset)


def test_filtering_cohort_sampling_and_external_persondb() -> None:
    found = filter_personas(search_query="P00001")
    assert len(found) == 1 and found[0]["pid"] == "P00001"

    c1 = sample_cohort(24, agil_domains=["A", "G", "I", "L"], seed=42)
    c2 = sample_cohort(24, agil_domains=["A", "G", "I", "L"], seed=42)
    assert c1 == c2 and len({p["pid"] for p in c1}) == 24

    # Legacy dataset ID alias resolves seamlessly
    reg = PersonDBRegistry()
    assert DATASET_ID_ALIASES["china_census_cfps_1000"] == BUILTIN_DATASET_ID
    b_legacy = sample_persondb("china_census_cfps_1000", selected_pids=["P00001", "P05000", "P10000"], registry=reg)
    assert b_legacy["ok"] is True and b_legacy["dataset_id"] == BUILTIN_DATASET_ID and b_legacy["count"] == 3

    # External CSV upload & exact pid lookup
    tpl = generate_template_csv()
    up = reg.register_dataset(tpl, name="Starter Lab Panel", fmt="csv")
    picked = sample_persondb(up["dataset_id"], selected_pids=["EXT003", "EXT001", "NO_SUCH"], registry=reg)
    assert picked["count"] == 2 and picked["pids"] == ["EXT003", "EXT001"] and picked["missing_pids"] == ["NO_SUCH"]

    # Columnar v4 JSON re-upload compatibility
    col_json = json.dumps({"format": "columnar_v4", "columns": ["pid", "city"], "rows": [["C1", "Beijing"], ["C2", "Xi'an"]]})
    parsed_col = parse_persondb_file(col_json, name="Columnar Pilot", fmt="json")
    assert parsed_col["n_rows"] == 2 and parsed_col["records"][1]["city"] == "Xi'an"

    # Stratified sampling on N=10,000 hits exact 67.89%/32.11% urban-rural within ±2
    strat = sample_persondb(BUILTIN_DATASET_ID, n=100, stratify_by="city_tier", seed=2026, registry=reg)
    assert strat["count"] == 100
    assert abs(strat["breakdown"]["city_tier"]["TownRural"] - 32) <= 2


def test_serve_ui_paginated_api_and_ui_build_v22() -> None:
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
        # /healthz reports ui_build 22.0 & persondb_ready True
        with opener.open(f"{base_url}/healthz", timeout=10) as r:
            hz = json.loads(r.read().decode("utf-8"))
        assert hz["ui_build"] == "22.0"
        assert hz["persondb_ready"] is True

        # GET /api/persondb/datasets
        with opener.open(f"{base_url}/api/persondb/datasets", timeout=10) as r:
            ds_resp = json.loads(r.read().decode("utf-8"))
        assert ds_resp["ok"] is True
        assert any(d["dataset_id"] == BUILTIN_DATASET_ID and d["n_rows"] == 10000 for d in ds_resp["datasets"])
        assert len(ds_resp["calibration_report"]) >= 30
        assert len(ds_resp["database_benchmarks"]) >= 6
        assert "synthetically calibrated" in ds_resp["provenance_statement_en"].lower()

        # Warm index once, then benchmark instant server-side pagination/filtering (< 25ms)
        with opener.open(f"{base_url}/api/personas?dataset_id=china_census_cfps_10000&page=1&page_size=25", timeout=15) as r:
            p1 = json.loads(r.read().decode("utf-8"))
        assert p1["ok"] is True
        assert p1["dataset_id"] == BUILTIN_DATASET_ID
        assert p1["total_all"] == 10000
        assert p1["total_filtered"] == 10000
        assert p1["page"] == 1 and p1["page_size"] == 25 and p1["total_pages"] == 400
        assert len(p1["personas"]) == 25
        assert p1["personas"][0]["pid"] == "P00001"
        assert len(p1["facet_groups"]) == 10
        assert len(p1["schema_columns"]) == 135

        # Filtered + sorted pagination using URL-encoded Chinese parameters + legacy alias check
        params = urllib.parse.urlencode({
            "dataset_id": "china_census_cfps_1000",  # legacy alias!
            "page": 2,
            "page_size": 25,
            "region": "东部",
            "hukou": "农业",
            "sort_by": "monthly_income_cny",
            "sort_dir": "desc",
        })
        t0 = time.perf_counter()
        with opener.open(f"{base_url}/api/personas?{params}", timeout=10) as r:
            pf = json.loads(r.read().decode("utf-8"))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert pf["ok"] is True
        assert pf["dataset_id"] == BUILTIN_DATASET_ID
        assert pf["total_all"] == 10000
        assert 0 < pf["total_filtered"] < 3990
        assert len(pf["personas"]) == 25
        assert all("东部" in row["province_region_zh"] and "农业" in row["hukou_type_zh"] for row in pf["personas"])
        incomes_page = [row["monthly_income_cny"] for row in pf["personas"]]
        assert incomes_page == sorted(incomes_page, reverse=True)
        assert elapsed_ms < 50.0, f"Paginated HTTP roundtrip unexpectedly slow: {elapsed_ms:.1f}ms"

        # Backward-compat ?agil=A&limit=5
        with opener.open(f"{base_url}/api/personas?agil=A&limit=5", timeout=10) as r:
            lim = json.loads(r.read().decode("utf-8"))
        assert lim["ok"] is True and len(lim["personas"]) == 5
        assert all(row["agil_domain"] == "A" for row in lim["personas"])

        # External CSV upload + duplicate rejection + paginated external browse
        with opener.open(f"{base_url}/api/persondb/template.csv", timeout=10) as r:
            tpl_bytes = r.read()
        req_up = urllib.request.Request(
            f"{base_url}/api/persondb/upload",
            data=json.dumps({"name": "External HTTP Test", "format": "csv", "content": tpl_bytes.decode("utf-8-sig")}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req_up, timeout=10) as r:
            up_resp = json.loads(r.read().decode("utf-8"))
        assert up_resp["ok"] is True and up_resp["n_rows"] == 5

        with opener.open(f"{base_url}/api/personas?dataset_id={up_resp['dataset_id']}&page=1&page_size=2", timeout=10) as r:
            ext_p = json.loads(r.read().decode("utf-8"))
        assert ext_p["ok"] is True and ext_p["total_all"] == 5 and len(ext_p["personas"]) == 2 and ext_p["total_pages"] == 3

        # Static /data/persona_pool.json serves gzipped columnar_v4
        req_gz = urllib.request.Request(f"{base_url}/data/persona_pool.json", headers={"Accept-Encoding": "gzip"})
        with opener.open(req_gz, timeout=10) as r:
            assert r.headers.get("Content-Encoding") == "gzip"
            gz_bytes = r.read()
        assert len(gz_bytes) < 25_000_000
        parsed_gz = json.loads(gzip.decompress(gz_bytes).decode("utf-8"))
        assert parsed_gz["format"] == "columnar_v4"
        assert len(parsed_gz["rows"]) == 10000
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
    rng = AddressedRNG(2026)
    agent_ids, agent_attrs, ledgers = generate_population(pop_spec, rng)
    assert len(agent_ids) == 20
    for p, aid in zip(cohort, agent_ids):
        assert aid == p["pid"] == p["persona_id"]
        attrs = agent_attrs[aid]
        assert attrs["province_region_zh"] == p["province_region_zh"]
        assert attrs["hukou_type_zh"] == p["hukou_type_zh"]
        assert attrs["social_insurance_zh"] == p["social_insurance_zh"]
        assert attrs["subjective_class"] == p["subjective_class"]
        assert attrs["life_satisfaction"] == p["life_satisfaction"]
        assert attrs["mental_distress_cesd"] == p["mental_distress_cesd"]
        assert ledgers[aid]["cash"] == int(p["liquid_savings_cny"] * 100)

    for ag in pop_spec["agents"]:
        ag["attrs"]["bot_speed"] = 960 if ag["role"] == "scalper" else 120

    world_spec = copy.deepcopy(json.loads(EXAMPLE_WORLD_JSON.read_text(encoding="utf-8")))
    world_spec["population"] = pop_spec
    compiled = compile_world(world_spec)
    assert compiled.ir_digest
    assert compiled.canonical_spec["population"]["total_agents"] == 20
