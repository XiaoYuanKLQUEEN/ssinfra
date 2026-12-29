"""Unit & Integration Tests for the Multi-Faceted Persona Population Pool & SocietyIR Binding."""

from __future__ import annotations

import copy
import csv
import json
import math
from collections import Counter
from pathlib import Path

import pytest

from societyir import compile_world
from societyir.experiment import AddressedRNG, generate_population
from societyir.personas import (
    DEFAULT_PERSONA_CSV_PATH,
    DEFAULT_PERSONA_POOL_PATH,
    export_csv,
    filter_personas,
    load_persona_pool,
    load_persona_pool_bundle,
    personas_to_societyir_population,
    sample_cohort,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
FRONTEND_PERSONA_JSON = ROOT_DIR.parent / "ssinfra-ui" / "public" / "data" / "persona_pool.json"
EXAMPLE_WORLD_JSON = ROOT_DIR / "societyir" / "examples" / "01_concert_scalpers_vs_lottery.societyir.json"

REQUIRED_FIELDS = [
    # Demographics (12)
    "persona_id",
    "name_zh",
    "name_en",
    "age",
    "gender",
    "city_tier",
    "education",
    "occupation_zh",
    "occupation_en",
    "household_type",
    "agil_domain",
    "role_archetype",
    # Socio-Economic & Capitals (7)
    "monthly_income_cny",
    "liquid_savings_cny",
    "debt_cny",
    "skill_productivity",
    "economic_capital",
    "cultural_capital",
    "social_capital",
    # Big Five OCEAN (5)
    "openness",
    "conscientiousness",
    "extraversion",
    "agreeableness",
    "neuroticism",
    # Behavioral Economics & Cognitive (8)
    "risk_aversion",
    "loss_aversion_lambda",
    "price_sensitivity",
    "discount_factor_beta",
    "conformity_index",
    "institutional_trust",
    "fairness_sensitivity",
    "s2_deliberation_rate",
    # Social Circle & Media (4)
    "primary_circle",
    "media_channel",
    "network_tier",
    "schwartz_value",
    # Narrative & Binding (5)
    "bio_zh",
    "bio_en",
    "decision_motto_zh",
    "decision_motto_en",
    "recommended_scenarios",
]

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


def test_pool_size_uniqueness_and_schema_bounds() -> None:
    bundle = load_persona_pool_bundle()
    for top_key in ("metadata", "schema_columns", "summary_stats", "citations", "personas"):
        assert top_key in bundle

    personas = bundle["personas"]
    assert len(personas) == 240
    assert len(bundle["schema_columns"]) == len(REQUIRED_FIELDS)
    assert len(bundle["citations"]) >= 8

    # Exact 60 per AGIL domain
    domain_counts = Counter(p["agil_domain"] for p in personas)
    assert domain_counts == {"A": 60, "G": 60, "I": 60, "L": 60}

    # Zero duplicates on IDs, bilingual names, and bios
    assert len({p["persona_id"] for p in personas}) == 240
    assert len({p["name_zh"] for p in personas}) == 240
    assert len({p["name_en"] for p in personas}) == 240
    assert len({p["bio_zh"] for p in personas}) == 240
    assert len({p["bio_en"] for p in personas}) == 240

    assert personas[0]["persona_id"] == "P001"
    assert personas[-1]["persona_id"] == "P240"

    valid_city = {"Tier1", "Tier2", "Tier3", "TownRural"}
    valid_net = {"hub", "bridge", "regular", "peripheral"}
    valid_gender = {"Female", "Male"}

    for p in personas:
        for field in REQUIRED_FIELDS:
            assert field in p, f"Missing field {field} on {p.get('persona_id')}"
        assert 18 <= p["age"] <= 80
        assert p["gender"] in valid_gender
        assert p["city_tier"] in valid_city
        assert p["network_tier"] in valid_net
        assert p["education"] in EDU_SCORE
        assert p["monthly_income_cny"] > 0
        assert p["liquid_savings_cny"] > 0
        assert p["debt_cny"] >= 0
        assert 0.40 <= p["skill_productivity"] <= 2.50
        for cap in ("economic_capital", "cultural_capital", "social_capital"):
            assert 0 <= p[cap] <= 100
        for unit_trait in (
            "openness",
            "conscientiousness",
            "extraversion",
            "agreeableness",
            "neuroticism",
            "risk_aversion",
            "price_sensitivity",
            "conformity_index",
            "institutional_trust",
            "fairness_sensitivity",
            "s2_deliberation_rate",
        ):
            assert 0.0 <= p[unit_trait] <= 1.0, f"{unit_trait} out of bounds on {p['persona_id']}"
        assert 1.10 <= p["loss_aversion_lambda"] <= 3.40
        assert 0.70 <= p["discount_factor_beta"] <= 0.99
        assert isinstance(p["recommended_scenarios"], list) and len(p["recommended_scenarios"]) >= 2


def test_empirical_correlations_and_social_science_contrasts() -> None:
    personas = load_persona_pool()
    assert isinstance(personas, list)

    ages = [float(p["age"]) for p in personas]
    edus = [EDU_SCORE[p["education"]] for p in personas]
    cities = [CITY_RANK[p["city_tier"]] for p in personas]
    log_inc = [math.log10(p["monthly_income_cny"]) for p in personas]
    log_sav = [math.log10(p["liquid_savings_cny"]) for p in personas]

    # Core sociological & behavioral-economics correlations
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

    # Archetype & lifecycle contrasts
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
    personas = load_persona_pool()
    assert DEFAULT_PERSONA_POOL_PATH.is_file()
    assert DEFAULT_PERSONA_CSV_PATH.is_file()
    assert FRONTEND_PERSONA_JSON.is_file()

    # Exact sync between backend JSON and frontend public/data JSON
    assert DEFAULT_PERSONA_POOL_PATH.read_text(encoding="utf-8") == FRONTEND_PERSONA_JSON.read_text(encoding="utf-8")

    # CSV parity check
    with DEFAULT_PERSONA_CSV_PATH.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 240
    assert list(rows[0].keys()) == REQUIRED_FIELDS

    for p, r in zip(personas, rows):
        assert r["persona_id"] == p["persona_id"]
        assert r["name_zh"] == p["name_zh"]
        assert r["name_en"] == p["name_en"]
        assert int(r["age"]) == p["age"]
        assert int(r["monthly_income_cny"]) == p["monthly_income_cny"]
        assert int(r["liquid_savings_cny"]) == p["liquid_savings_cny"]
        assert abs(float(r["loss_aversion_lambda"]) - p["loss_aversion_lambda"]) < 1e-6
        assert r["recommended_scenarios"].split("|") == p["recommended_scenarios"]

    # Test export_csv helper on a filtered subset
    subset = filter_personas(agil_domains=["A"], city_tiers=["Tier1"])
    out_csv = export_csv(subset, tmp_path / "subset.csv")
    with out_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        sub_rows = list(csv.DictReader(fh))
    assert len(sub_rows) == len(subset) > 0


def test_filtering_and_deterministic_cohort_sampling() -> None:
    hubs = filter_personas(network_tiers=["hub"], min_s2_rate=0.55)
    assert len(hubs) > 0
    assert all(p["network_tier"] == "hub" and p["s2_deliberation_rate"] >= 0.55 for p in hubs)

    # Deterministic balanced multi-domain cohort
    c1 = sample_cohort(24, agil_domains=["A", "G", "I", "L"], seed=42)
    c2 = sample_cohort(24, agil_domains=["A", "G", "I", "L"], seed=42)
    assert c1 == c2
    assert len(c1) == 24
    assert Counter(p["agil_domain"] for p in c1) == {"A": 6, "G": 6, "I": 6, "L": 6}
    assert len({p["persona_id"] for p in c1}) == 24

    # WonderEcon-style weighted macroeconomic role sampling
    macro_cohort = sample_cohort(
        20,
        role_weights={"household_worker": 8, "firm_manager": 5, "banker": 3, "policymaker": 2, "investor": 2},
        seed=2026,
    )
    assert len(macro_cohort) == 20
    assert Counter(p["role_archetype"] for p in macro_cohort) == {
        "household_worker": 8,
        "firm_manager": 5,
        "banker": 3,
        "policymaker": 2,
        "investor": 2,
    }


def test_personas_to_societyir_population_compiles_and_runs_cleanly() -> None:
    # Sample 20 realistic personas across A/L and bind them into a real SocietyIR world
    cohort = sample_cohort(
        20,
        role_weights={"investor": 4, "entrepreneur": 2, "consumer": 6, "household_worker": 4, "student": 4},
        seed=2026,
    )
    pop_spec = personas_to_societyir_population(
        cohort,
        initial_cash_scale=100,
        role_map={
            "investor": "scalper",
            "entrepreneur": "scalper",
            "*": "fan",
        },
        cash_asset="cash",
    )

    assert pop_spec["mode"] == "explicit_manifest"
    assert pop_spec["total_agents"] == 20
    assert set(pop_spec["roles"].keys()) == {"scalper", "fan"}
    assert pop_spec["roles"]["scalper"]["quota"] == 6
    assert pop_spec["roles"]["fan"]["quota"] == 14

    # Check direct generate_population() compatibility
    rng = AddressedRNG(2026)
    agent_ids, agent_attrs, ledgers = generate_population(pop_spec, rng)
    assert len(agent_ids) == 20
    for p, aid in zip(cohort, agent_ids):
        assert aid == p["persona_id"]
        assert agent_attrs[aid]["is_institution"] is False
        assert agent_attrs[aid]["name_zh"] == p["name_zh"]
        assert "psych_baseline" in agent_attrs[aid]
        assert "capitals" in agent_attrs[aid]
        assert ledgers[aid]["cash"] == int(p["liquid_savings_cny"] * 100)

    # Inject bot_speed attribute expected by the showcase concert world & compile + simulate!
    for ag in pop_spec["agents"]:
        ag["attrs"]["bot_speed"] = 960 if ag["role"] == "scalper" else 120

    world_spec = json.loads(EXAMPLE_WORLD_JSON.read_text(encoding="utf-8"))
    world_spec = copy.deepcopy(world_spec)
    world_spec["population"] = pop_spec

    compiled = compile_world(world_spec)
    assert compiled.ir_digest
    assert compiled.canonical_spec["population"]["mode"] == "explicit_manifest"
    assert compiled.canonical_spec["population"]["total_agents"] == 20
    assert len(compiled.canonical_spec["population"]["agents"]) == 20
    assert compiled.effect_report.unit_checks_passed >= 0
