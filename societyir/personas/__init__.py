"""Social-Science-Grounded & Census-Calibrated Person Database API for SocietyIR (`china_census_cfps_10000`).

Provides deterministic loading with module-level caching (supporting both ``columnar_v4``
and legacy ``personas`` JSON formats), multi-facet filtering across 9 sociological facets,
stratified/weighted cohort sampling (using exact Hamilton integer apportionment), CSV export,
pluggable external CSV/JSON PersonDB protocol (`pid` + `context` + custom facets),
and one-step conversion into SocietyIR ``explicit_manifest`` PopulationSpecs.
"""

from __future__ import annotations

import csv
import json
import random
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from societyir.experiment.population import hamilton_quotas
from societyir.personas.persondb_protocol import (
    BUILTIN_DATASET_ID,
    BUILTIN_FACET_METADATA,
    CONTEXT_ALIASES,
    DATABASE_BENCHMARKS,
    DATASET_ID_ALIASES,
    ID_ALIASES,
    LEGACY_BUILTIN_DATASET_IDS,
    NEMOTRON_ALIGNMENT_SCHEMA,
    PersonDBRegistry,
    decode_columnar_bundle,
    generate_template_csv,
    get_default_registry,
    parse_persondb_file,
    resolve_dataset_id,
    sample_persondb,
)

DEFAULT_PERSONA_POOL_PATH: Path = Path(__file__).resolve().parent / "persona_pool.json"
DEFAULT_PERSONA_CSV_PATH: Path = Path(__file__).resolve().parent / "persona_pool.csv"

_POOL_CACHE_LOCK = threading.Lock()
_POOL_BUNDLE_CACHE: dict[tuple[str, int, int], tuple[dict[str, Any], dict[str, dict[str, Any]]]] = {}


def _clone_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(rec)
    scens = out.get("recommended_scenarios")
    if isinstance(scens, list):
        out["recommended_scenarios"] = list(scens)
    return out


def clear_persona_pool_cache() -> None:
    """Clear the module-level persona pool cache (useful after rebuilding JSON files)."""
    with _POOL_CACHE_LOCK:
        _POOL_BUNDLE_CACHE.clear()


def _load_cached_entry(path: str | Path | None = None) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    target = (Path(path) if path is not None else DEFAULT_PERSONA_POOL_PATH).resolve()
    if not target.is_file():
        raise FileNotFoundError(
            f"Persona pool JSON not found at '{target}'. Run `python scripts/build_persona_pool.py` to generate it."
        )
    st = target.stat()
    cache_key = (str(target), st.st_mtime_ns, st.st_size)
    with _POOL_CACHE_LOCK:
        cached = _POOL_BUNDLE_CACHE.get(cache_key)
        if cached is not None:
            return cached
        with target.open("r", encoding="utf-8") as fh:
            raw_bundle = json.load(fh)
        personas = decode_columnar_bundle(raw_bundle)
        by_pid: dict[str, dict[str, Any]] = {}
        for p in personas:
            for k in ("pid", "persona_id"):
                pid_val = str(p.get(k) or "").strip()
                if pid_val:
                    by_pid[pid_val] = p
        decoded_bundle: dict[str, Any] = {
            k: v for k, v in raw_bundle.items() if k not in ("rows", "personas")
        }
        decoded_bundle["personas"] = personas
        entry = (decoded_bundle, by_pid)
        _POOL_BUNDLE_CACHE[cache_key] = entry
        return entry


def load_persona_pool_bundle(path: str | Path | None = None) -> dict[str, Any]:
    """Load the complete persona pool bundle (metadata, facet_groups, schema_columns, summary_stats, citations, personas).

    Transparently decodes both ``columnar_v4`` (``columns`` + ``rows``) and legacy ``personas: [...]`` JSON
    with mtime-validated module-level caching.
    """
    bundle, _ = _load_cached_entry(path=path)
    return {**bundle, "personas": list(bundle["personas"])}


def load_persona_pool(
    path: str | Path | None = None,
    *,
    include_metadata: bool = False,
) -> list[dict[str, Any]] | dict[str, Any]:
    """Load the N=10,000 Census-calibrated persona pool (`china_census_cfps_10000`).

    Returns the ``list[dict]`` of persona records by default, or the complete decoded
    bundle when ``include_metadata=True``.
    """
    bundle, _ = _load_cached_entry(path=path)
    if include_metadata:
        return {**bundle, "personas": list(bundle["personas"])}
    return list(bundle["personas"])


def get_persona_by_id(pid: str, path: str | Path | None = None) -> dict[str, Any] | None:
    """Fast O(1) cached lookup of a single persona by ``pid`` or ``persona_id``."""
    _, by_pid = _load_cached_entry(path=path)
    rec = by_pid.get(str(pid).strip())
    return _clone_record(rec) if rec is not None else None


def _as_set(values: str | Iterable[str] | None, *, upper: bool = False, lower: bool = False) -> set[str] | None:
    if values is None:
        return None
    raw = [values] if isinstance(values, str) else list(values)
    out: set[str] = set()
    for v in raw:
        s = str(v).strip()
        if upper:
            s = s.upper()
        elif lower:
            s = s.lower()
        if s:
            out.add(s)
    return out if out else None


def get_facet_groups(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return the 9 Life-Domain Facet Group definitions from the persona pool bundle."""
    bundle, _ = _load_cached_entry(path=path)
    return list(bundle.get("facet_groups", []))


def get_household_members(
    household_id: str,
    personas: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Return all individuals sharing a given relational ``household_id`` (e.g. ``F0001``)."""
    source: Sequence[Mapping[str, Any]] = (
        personas if personas is not None else load_persona_pool()  # type: ignore[assignment]
    )
    target = str(household_id).strip().upper()
    return [_clone_record(p) for p in source if str(p.get("household_id", "")).upper() == target]


def filter_personas(
    personas: Sequence[Mapping[str, Any]] | None = None,
    *,
    agil_domains: str | Iterable[str] | None = None,
    role_archetypes: str | Iterable[str] | None = None,
    city_tiers: str | Iterable[str] | None = None,
    province_regions: str | Iterable[str] | None = None,
    provinces: str | Iterable[str] | None = None,
    gb4754_industries: str | Iterable[str] | None = None,
    hukou_types: str | Iterable[str] | None = None,
    educations: str | Iterable[str] | None = None,
    genders: str | Iterable[str] | None = None,
    network_tiers: str | Iterable[str] | None = None,
    household_types: str | Iterable[str] | None = None,
    household_ids: str | Iterable[str] | None = None,
    marital_statuses: str | Iterable[str] | None = None,
    housing_statuses: str | Iterable[str] | None = None,
    employment_statuses: str | Iterable[str] | None = None,
    work_sectors: str | Iterable[str] | None = None,
    isco_groups: str | Iterable[str] | None = None,
    consumption_styles: str | Iterable[str] | None = None,
    investment_habits: str | Iterable[str] | None = None,
    health_statuses: str | Iterable[str] | None = None,
    social_insurances: str | Iterable[str] | None = None,
    civic_value_stances: str | Iterable[str] | None = None,
    digital_literacies: str | Iterable[str] | None = None,
    mobility_commutes: str | Iterable[str] | None = None,
    schwartz_values: str | Iterable[str] | None = None,
    scenarios: str | Iterable[str] | None = None,
    min_age: int | None = None,
    max_age: int | None = None,
    min_income: int | float | None = None,
    max_income: int | float | None = None,
    min_savings: int | float | None = None,
    max_savings: int | float | None = None,
    min_subjective_class: int | None = None,
    max_subjective_class: int | None = None,
    min_life_satisfaction: int | None = None,
    max_life_satisfaction: int | None = None,
    min_cesd: int | None = None,
    max_cesd: int | None = None,
    min_risk_aversion: float | None = None,
    max_risk_aversion: float | None = None,
    min_s2_rate: float | None = None,
    max_s2_rate: float | None = None,
    search_query: str | None = None,
) -> list[dict[str, Any]]:
    """Filter personas across all 9 sociological life-domain facets."""
    source: Sequence[Mapping[str, Any]] = (
        personas if personas is not None else load_persona_pool()  # type: ignore[assignment]
    )

    dom_set = _as_set(agil_domains, upper=True)
    role_set = _as_set(role_archetypes, lower=True)
    city_set = _as_set(city_tiers)
    reg_set = _as_set(province_regions)
    prov_set = _as_set(provinces)
    ind_set = _as_set(gb4754_industries, upper=True)
    hukou_set = _as_set(hukou_types)
    edu_set = _as_set(educations)
    gen_set = _as_set(genders)
    net_set = _as_set(network_tiers, lower=True)
    hh_set = _as_set(household_types)
    hhid_set = _as_set(household_ids, upper=True)
    mar_set = _as_set(marital_statuses)
    hou_set = _as_set(housing_statuses)
    emp_set = _as_set(employment_statuses)
    sec_set = _as_set(work_sectors)
    isco_set = _as_set(isco_groups)
    cons_set = _as_set(consumption_styles)
    inv_set = _as_set(investment_habits)
    hea_set = _as_set(health_statuses)
    ins_set = _as_set(social_insurances)
    civ_set = _as_set(civic_value_stances)
    dig_set = _as_set(digital_literacies)
    mob_set = _as_set(mobility_commutes)
    val_set = _as_set(schwartz_values)
    scen_set = _as_set(scenarios)
    q = search_query.strip().lower() if search_query else ""

    matched: list[dict[str, Any]] = []
    for p in source:
        if dom_set and str(p.get("agil_domain", "")).upper() not in dom_set:
            continue
        if role_set and str(p.get("role_archetype", "")).lower() not in role_set:
            continue
        if city_set and str(p.get("city_tier", "")) not in city_set:
            continue
        if reg_set:
            rzh = str(p.get("province_region_zh", ""))
            ren = str(p.get("province_region_en", ""))
            if not any(tok in rzh or tok in ren for tok in reg_set):
                continue
        if prov_set:
            pzh = str(p.get("province_zh", ""))
            pen = str(p.get("province_en", ""))
            pcode = str(p.get("province_code_gb2260", ""))
            if not any(tok in pzh or tok.lower() in pen.lower() or tok == pcode for tok in prov_set):
                continue
        if ind_set:
            icode = str(p.get("gb4754_industry_code", "")).upper()
            izh = str(p.get("gb4754_industry_zh", "")).upper()
            ien = str(p.get("gb4754_industry_en", "")).upper()
            if not any(tok == icode or tok in izh or tok in ien for tok in ind_set):
                continue
        if hukou_set and (
            str(p.get("hukou_type_zh", "")) not in hukou_set
            and str(p.get("hukou_type_en", "")) not in hukou_set
        ):
            continue
        if edu_set and str(p.get("education", "")) not in edu_set:
            continue
        if gen_set and str(p.get("gender", "")) not in gen_set:
            continue
        if net_set and str(p.get("network_tier", "")).lower() not in net_set:
            continue
        if hh_set and str(p.get("household_type", "")) not in hh_set:
            continue
        if hhid_set and str(p.get("household_id", "")).upper() not in hhid_set:
            continue
        if mar_set and (
            str(p.get("marital_status_zh", "")) not in mar_set
            and str(p.get("marital_status_en", "")) not in mar_set
        ):
            continue
        if hou_set and (
            str(p.get("housing_status_zh", "")) not in hou_set
            and str(p.get("housing_status_en", "")) not in hou_set
        ):
            continue
        if emp_set and (
            str(p.get("employment_status_zh", "")) not in emp_set
            and str(p.get("employment_status_en", "")) not in emp_set
        ):
            continue
        if sec_set and (
            str(p.get("work_sector_zh", "")) not in sec_set
            and str(p.get("work_sector_en", "")) not in sec_set
        ):
            continue
        if isco_set and (
            str(p.get("isco_group_zh", "")) not in isco_set
            and str(p.get("isco_group_en", "")) not in isco_set
        ):
            continue
        if cons_set and (
            str(p.get("consumption_style_zh", "")) not in cons_set
            and str(p.get("consumption_style_en", "")) not in cons_set
        ):
            continue
        if inv_set and (
            str(p.get("investment_habit_zh", "")) not in inv_set
            and str(p.get("investment_habit_en", "")) not in inv_set
        ):
            continue
        if hea_set and (
            str(p.get("health_status_zh", "")) not in hea_set
            and str(p.get("health_status_en", "")) not in hea_set
        ):
            continue
        if ins_set and (
            str(p.get("social_insurance_zh", "")) not in ins_set
            and str(p.get("social_insurance_en", "")) not in ins_set
        ):
            continue
        if civ_set and (
            str(p.get("civic_value_stance_zh", "")) not in civ_set
            and str(p.get("civic_value_stance_en", "")) not in civ_set
        ):
            continue
        if dig_set and (
            str(p.get("digital_literacy_zh", "")) not in dig_set
            and str(p.get("digital_literacy_en", "")) not in dig_set
        ):
            continue
        if mob_set and (
            str(p.get("mobility_commute_zh", "")) not in mob_set
            and str(p.get("mobility_commute_en", "")) not in mob_set
        ):
            continue
        if val_set and str(p.get("schwartz_value", "")) not in val_set:
            continue
        if scen_set:
            p_scens = {str(s) for s in p.get("recommended_scenarios", [])}
            if not (p_scens & scen_set):
                continue

        age = int(p.get("age", 0))
        if min_age is not None and age < min_age:
            continue
        if max_age is not None and age > max_age:
            continue

        inc = float(p.get("monthly_income_cny", 0))
        if min_income is not None and inc < min_income:
            continue
        if max_income is not None and inc > max_income:
            continue

        sav = float(p.get("liquid_savings_cny", 0))
        if min_savings is not None and sav < min_savings:
            continue
        if max_savings is not None and sav > max_savings:
            continue

        scls = int(p.get("subjective_class", 5))
        if min_subjective_class is not None and scls < min_subjective_class:
            continue
        if max_subjective_class is not None and scls > max_subjective_class:
            continue

        lsat = int(p.get("life_satisfaction", 5))
        if min_life_satisfaction is not None and lsat < min_life_satisfaction:
            continue
        if max_life_satisfaction is not None and lsat > max_life_satisfaction:
            continue

        cesd = int(p.get("mental_distress_cesd", 0))
        if min_cesd is not None and cesd < min_cesd:
            continue
        if max_cesd is not None and cesd > max_cesd:
            continue

        ra = float(p.get("risk_aversion", 0.5))
        if min_risk_aversion is not None and ra < min_risk_aversion:
            continue
        if max_risk_aversion is not None and ra > max_risk_aversion:
            continue

        s2 = float(p.get("s2_deliberation_rate", 0.5))
        if min_s2_rate is not None and s2 < min_s2_rate:
            continue
        if max_s2_rate is not None and s2 > max_s2_rate:
            continue

        if q:
            haystack = " ".join(
                str(p.get(k, ""))
                for k in (
                    "pid",
                    "context",
                    "context_zh",
                    "context_en",
                    "persona_id",
                    "household_id",
                    "name_zh",
                    "name_en",
                    "city_zh",
                    "city_en",
                    "city_tier",
                    "city_tier_zh",
                    "province_region_zh",
                    "province_region_en",
                    "province_zh",
                    "province_en",
                    "province_code_gb2260",
                    "cultural_background_zh",
                    "cultural_background_en",
                    "gb4754_industry_code",
                    "gb4754_industry_zh",
                    "gb4754_industry_en",
                    "hukou_type_zh",
                    "hukou_type_en",
                    "marital_status_zh",
                    "education_zh",
                    "family_role_zh",
                    "family_role_en",
                    "dependents_zh",
                    "housing_status_zh",
                    "school_status_zh",
                    "major_background_zh",
                    "info_learning_habit_zh",
                    "employment_status_zh",
                    "work_sector_zh",
                    "occupation_zh",
                    "occupation_en",
                    "isco_group_zh",
                    "work_schedule_zh",
                    "work_pressure_zh",
                    "consumption_style_zh",
                    "investment_habit_zh",
                    "role_archetype",
                    "primary_circle",
                    "offline_circles_zh",
                    "media_channel",
                    "online_platforms_zh",
                    "community_role_zh",
                    "digital_literacy_zh",
                    "health_status_zh",
                    "mobility_commute_zh",
                    "daily_routine_zh",
                    "social_insurance_zh",
                    "civic_value_stance_zh",
                    "personality_summary_zh",
                    "personality_summary_en",
                    "bio_zh",
                    "bio_en",
                    "decision_motto_zh",
                    "decision_motto_en",
                    "skills_and_expertise_zh",
                    "skills_and_expertise_en",
                    "hobbies_and_interests_zh",
                    "hobbies_and_interests_en",
                    "career_goals_and_ambitions_zh",
                    "career_goals_and_ambitions_en",
                    "persona_general_zh",
                    "persona_professional_zh",
                    "persona_family_social_zh",
                    "persona_consumption_finance_zh",
                    "persona_digital_media_zh",
                    "persona_lifestyle_wellness_zh",
                )
            ).lower()
            if q not in haystack:
                continue

        matched.append(_clone_record(p))

    return matched


def _to_int_weights(weight_map: Mapping[str, int | float]) -> list[tuple[str, int]]:
    pairs = [(str(k), max(0, int(round(float(v) * 1_000_000)))) for k, v in weight_map.items() if float(v) > 0]
    if not pairs:
        raise ValueError("Weights must contain at least one strictly positive entry")
    return pairs


def _draw_from_bucket(
    bucket: list[dict[str, Any]],
    k: int,
    rng: random.Random,
    *,
    replace: bool,
) -> list[dict[str, Any]]:
    if k <= 0:
        return []
    if not bucket:
        raise ValueError("Cannot draw from an empty persona bucket")
    if k <= len(bucket):
        return [_clone_record(p) for p in rng.sample(bucket, k)]
    if not replace:
        raise ValueError(
            f"Requested {k} personas from bucket of size {len(bucket)} without replacement. "
            "Pass replace=True or reduce cohort size."
        )
    # Sample full permutations first for maximum diversity, then fill remainder
    picked: list[dict[str, Any]] = []
    while len(picked) < k:
        take = min(len(bucket), k - len(picked))
        picked.extend(_clone_record(p) for p in rng.sample(bucket, take))
    return picked


def sample_cohort(
    n: int,
    *,
    personas: Sequence[Mapping[str, Any]] | None = None,
    agil_domains: str | Iterable[str] | None = None,
    role_weights: Mapping[str, int | float] | None = None,
    city_tier_weights: Mapping[str, int | float] | None = None,
    seed: int = 2026,
    replace: bool = False,
    filters: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically sample a cohort of size ``n`` with optional AGIL/role/city stratification.

    - When ``role_weights`` is provided, allocates exact integer quotas per ``role_archetype``
      using Hamilton largest-remainder apportionment.
    - Otherwise, when ``city_tier_weights`` is provided, stratifies across ``city_tier``.
    - Otherwise, when multiple ``agil_domains`` are requested, balances evenly across them via
      Hamilton apportionment.
    - Always reproducible for a given ``seed``.
    """
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise ValueError(f"Cohort size n must be a positive integer, got {n!r}")

    base_pool = list(personas) if personas is not None else list(load_persona_pool())  # type: ignore[arg-type]
    filter_kwargs: dict[str, Any] = dict(filters) if filters else {}
    if agil_domains is not None:
        filter_kwargs["agil_domains"] = agil_domains

    eligible = filter_personas(base_pool, **filter_kwargs)
    if not eligible:
        raise ValueError("No personas matched the requested agil_domains / filters")

    rng = random.Random(seed)

    if role_weights:
        quotas = hamilton_quotas(n, _to_int_weights(role_weights))
        by_role: dict[str, list[dict[str, Any]]] = {}
        for p in eligible:
            by_role.setdefault(str(p["role_archetype"]), []).append(p)
        sampled: list[dict[str, Any]] = []
        for role_key in sorted(quotas.keys()):
            q = quotas[role_key]
            if q <= 0:
                continue
            bucket = by_role.get(role_key, [])
            if not bucket:
                raise ValueError(f"No eligible personas found for requested role_archetype '{role_key}'")
            sampled.extend(_draw_from_bucket(bucket, q, rng, replace=replace))
        return sampled

    if city_tier_weights:
        quotas = hamilton_quotas(n, _to_int_weights(city_tier_weights))
        by_city: dict[str, list[dict[str, Any]]] = {}
        for p in eligible:
            by_city.setdefault(str(p["city_tier"]), []).append(p)
        sampled = []
        for c_key in sorted(quotas.keys()):
            q = quotas[c_key]
            if q <= 0:
                continue
            bucket = by_city.get(c_key, [])
            if not bucket:
                raise ValueError(f"No eligible personas found for requested city_tier '{c_key}'")
            sampled.extend(_draw_from_bucket(bucket, q, rng, replace=replace))
        return sampled

    # Balance across present AGIL domains for clean macro/micro diversity
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for p in eligible:
        by_dom.setdefault(str(p["agil_domain"]), []).append(p)
    if len(by_dom) > 1 and n >= len(by_dom):
        dom_weights = [(d, 1) for d in sorted(by_dom.keys())]
        quotas = hamilton_quotas(n, dom_weights)
        sampled = []
        for d in sorted(quotas.keys()):
            q = quotas[d]
            if q <= 0:
                continue
            sampled.extend(_draw_from_bucket(by_dom[d], q, rng, replace=replace))
        return sampled

    return _draw_from_bucket(eligible, n, rng, replace=replace)


def personas_to_societyir_population(
    personas: Sequence[Mapping[str, Any]],
    *,
    initial_cash_scale: int | float = 100,
    role_map: Mapping[str, str] | Callable[[Mapping[str, Any]], str] | None = None,
    cash_asset: str = "cash",
    cash_source: str = "liquid_savings_cny",
    extra_ledgers: Mapping[str, int] | None = None,
    include_narrative: bool = True,
) -> dict[str, Any]:
    """Convert a list of personas into a schema-valid SocietyIR ``explicit_manifest`` PopulationSpec.

    Parameters
    ----------
    personas:
        Sequence of persona dicts (from ``load_persona_pool``, ``filter_personas``, or ``sample_cohort``).
    initial_cash_scale:
        Multiplier mapping CNY into SocietyIR fixed-point minor units (default ``100`` -> CNY cents).
    role_map:
        Optional mapping ``{role_archetype -> target_role}`` (supports ``"*"`` default fallback)
        or callable ``(persona) -> target_role`` to align with any SocietyIR world's role IDs.
    cash_asset:
        Ledger asset key written into each agent's ``balances`` dict (default ``"cash"``).
    cash_source:
        Persona numeric field used to seed the cash balance (default ``"liquid_savings_cny"``).
    extra_ledgers:
        Optional additional integer ledger balances added to every agent (e.g. ``{"shares": 10}``).
    include_narrative:
        Include ``bio_zh``, ``bio_en``, ``decision_motto_zh``, ``decision_motto_en`` in agent ``attrs``.
    """
    if not personas:
        raise ValueError("personas sequence cannot be empty when building a SocietyIR PopulationSpec")

    def _resolve_role(p: Mapping[str, Any]) -> str:
        raw_role = str(p.get("role_archetype", "citizen"))
        if role_map is None:
            return raw_role
        if callable(role_map):
            return str(role_map(p))
        if raw_role in role_map:
            return str(role_map[raw_role])
        agil = str(p.get("agil_domain", ""))
        if agil in role_map:
            return str(role_map[agil])
        if "*" in role_map:
            return str(role_map["*"])
        return raw_role

    agents: list[dict[str, Any]] = []
    role_counts: Counter[str] = Counter()
    role_hub_flags: dict[str, bool] = {}
    seen_agent_ids: Counter[str] = Counter()

    for idx, p in enumerate(personas):
        base_pid = str(p.get("pid") or p.get("persona_id") or f"P{idx + 1:04d}").strip() or f"P{idx + 1:04d}"
        seen_agent_ids[base_pid] += 1
        agent_id = base_pid if seen_agent_ids[base_pid] == 1 else f"{base_pid}_{seen_agent_ids[base_pid]:02d}"

        mapped_role = _resolve_role(p)
        role_counts[mapped_role] += 1
        is_hub = str(p.get("network_tier", "regular")).lower() == "hub"
        role_hub_flags[mapped_role] = role_hub_flags.get(mapped_role, False) or is_hub

        cash_base = float(p.get(cash_source, p.get("liquid_savings_cny", 0)))
        cash_minor = max(0, int(round(cash_base * float(initial_cash_scale))))
        balances: dict[str, int] = {str(cash_asset): cash_minor}
        if extra_ledgers:
            for asset_k, amt in extra_ledgers.items():
                balances[str(asset_k)] = int(amt)

        risk_aversion = float(p.get("risk_aversion", 0.5))
        loss_lambda = float(p.get("loss_aversion_lambda", 2.0))
        s2_rate = float(p.get("s2_deliberation_rate", 0.5))
        econ_cap = int(round(float(p.get("economic_capital", 50))))
        cult_cap = int(round(float(p.get("cultural_capital", 50))))
        soc_cap = int(round(float(p.get("social_capital", 50))))
        sym_cap = min(100, int(round(0.5 * cult_cap + 0.5 * soc_cap)))

        attrs: dict[str, Any] = {
            "is_institution": False,
            "pid": base_pid,
            "persona_id": base_pid,
            "context": str(p.get("context") or p.get("context_zh") or p.get("bio_zh") or ""),
            "context_zh": str(p.get("context_zh") or p.get("context") or p.get("bio_zh") or ""),
            "context_en": str(p.get("context_en") or p.get("bio_en") or ""),
            "household_id": str(p.get("household_id", "")),
            "name_zh": str(p.get("name_zh", "")),
            "name_en": str(p.get("name_en", "")),
            "age": int(p.get("age", 30)),
            "gender": str(p.get("gender", "")),
            "marital_status_zh": str(p.get("marital_status_zh", "")),
            "marital_status_en": str(p.get("marital_status_en", "")),
            "city_tier": str(p.get("city_tier", "Tier2")),
            "city_tier_zh": str(p.get("city_tier_zh", "")),
            "city_zh": str(p.get("city_zh", "")),
            "city_en": str(p.get("city_en", "")),
            "province_region_zh": str(p.get("province_region_zh", "")),
            "province_region_en": str(p.get("province_region_en", "")),
            "province_zh": str(p.get("province_zh", "")),
            "province_en": str(p.get("province_en", "")),
            "province_code_gb2260": str(p.get("province_code_gb2260", "")),
            "cultural_background_zh": str(p.get("cultural_background_zh", "")),
            "cultural_background_en": str(p.get("cultural_background_en", "")),
            "gb4754_industry_code": str(p.get("gb4754_industry_code", "")),
            "gb4754_industry_zh": str(p.get("gb4754_industry_zh", "")),
            "gb4754_industry_en": str(p.get("gb4754_industry_en", "")),
            "hukou_type_zh": str(p.get("hukou_type_zh", "")),
            "hukou_type_en": str(p.get("hukou_type_en", "")),
            "education": str(p.get("education", "Bachelor")),
            "education_zh": str(p.get("education_zh", "")),
            "agil_domain": str(p.get("agil_domain", "A")),
            "role_archetype": str(p.get("role_archetype", mapped_role)),
            # Family facet
            "family_role_zh": str(p.get("family_role_zh", "")),
            "family_role_en": str(p.get("family_role_en", "")),
            "household_type": str(p.get("household_type", "")),
            "household_size": int(p.get("household_size", 1)),
            "dependents_zh": str(p.get("dependents_zh", "")),
            "dependents_en": str(p.get("dependents_en", "")),
            "housing_status_zh": str(p.get("housing_status_zh", "")),
            "housing_status_en": str(p.get("housing_status_en", "")),
            "family_decision_role_zh": str(p.get("family_decision_role_zh", "")),
            "family_decision_role_en": str(p.get("family_decision_role_en", "")),
            # School facet
            "school_status_zh": str(p.get("school_status_zh", "")),
            "school_status_en": str(p.get("school_status_en", "")),
            "major_background_zh": str(p.get("major_background_zh", "")),
            "major_background_en": str(p.get("major_background_en", "")),
            "info_learning_habit_zh": str(p.get("info_learning_habit_zh", "")),
            "info_learning_habit_en": str(p.get("info_learning_habit_en", "")),
            # Work facet
            "employment_status_zh": str(p.get("employment_status_zh", "")),
            "employment_status_en": str(p.get("employment_status_en", "")),
            "work_sector_zh": str(p.get("work_sector_zh", "")),
            "work_sector_en": str(p.get("work_sector_en", "")),
            "occupation_zh": str(p.get("occupation_zh", "")),
            "occupation_en": str(p.get("occupation_en", "")),
            "isco_group_zh": str(p.get("isco_group_zh", "")),
            "isco_group_en": str(p.get("isco_group_en", "")),
            "work_schedule_zh": str(p.get("work_schedule_zh", "")),
            "work_schedule_en": str(p.get("work_schedule_en", "")),
            "work_pressure_zh": str(p.get("work_pressure_zh", "")),
            "work_pressure_en": str(p.get("work_pressure_en", "")),
            # Finance facet
            "monthly_income_cny": int(p.get("monthly_income_cny", 0)),
            "liquid_savings_cny": int(p.get("liquid_savings_cny", 0)),
            "debt_cny": int(p.get("debt_cny", 0)),
            "monthly_fixed_cost_cny": int(p.get("monthly_fixed_cost_cny", 0)),
            "consumption_style_zh": str(p.get("consumption_style_zh", "")),
            "consumption_style_en": str(p.get("consumption_style_en", "")),
            "investment_habit_zh": str(p.get("investment_habit_zh", "")),
            "investment_habit_en": str(p.get("investment_habit_en", "")),
            # Social facet
            "is_hub": is_hub,
            "network_tier": str(p.get("network_tier", "regular")),
            "primary_circle": str(p.get("primary_circle", "")),
            "offline_circles_zh": str(p.get("offline_circles_zh", "")),
            "offline_circles_en": str(p.get("offline_circles_en", "")),
            "media_channel": str(p.get("media_channel", "")),
            "online_platforms_zh": str(p.get("online_platforms_zh", "")),
            "online_platforms_en": str(p.get("online_platforms_en", "")),
            "community_role_zh": str(p.get("community_role_zh", "")),
            "community_role_en": str(p.get("community_role_en", "")),
            "digital_literacy_zh": str(p.get("digital_literacy_zh", "")),
            "digital_literacy_en": str(p.get("digital_literacy_en", "")),
            # Health & ATUS routine facet
            "health_status_zh": str(p.get("health_status_zh", "")),
            "health_status_en": str(p.get("health_status_en", "")),
            "mobility_commute_zh": str(p.get("mobility_commute_zh", "")),
            "mobility_commute_en": str(p.get("mobility_commute_en", "")),
            "daily_routine_zh": str(p.get("daily_routine_zh", "")),
            "daily_routine_en": str(p.get("daily_routine_en", "")),
            # Civic, Insurance & Well-being facet (v4)
            "social_insurance_zh": str(p.get("social_insurance_zh", "")),
            "social_insurance_en": str(p.get("social_insurance_en", "")),
            "subjective_class": int(p.get("subjective_class", 5)),
            "civic_value_stance_zh": str(p.get("civic_value_stance_zh", "")),
            "civic_value_stance_en": str(p.get("civic_value_stance_en", "")),
            "life_satisfaction": int(p.get("life_satisfaction", 7)),
            "mental_distress_cesd": int(p.get("mental_distress_cesd", 6)),
            # Psych & Calibration facet (v1 compatible)
            "personality_summary_zh": str(p.get("personality_summary_zh", "")),
            "personality_summary_en": str(p.get("personality_summary_en", "")),
            "skill_productivity": round(float(p.get("skill_productivity", 1.0)), 4),
            "economic_capital": econ_cap,
            "cultural_capital": cult_cap,
            "social_capital": soc_cap,
            "openness": round(float(p.get("openness", 0.5)), 4),
            "conscientiousness": round(float(p.get("conscientiousness", 0.5)), 4),
            "extraversion": round(float(p.get("extraversion", 0.5)), 4),
            "agreeableness": round(float(p.get("agreeableness", 0.5)), 4),
            "neuroticism": round(float(p.get("neuroticism", 0.5)), 4),
            "risk_aversion": round(risk_aversion, 4),
            "loss_aversion_lambda": round(loss_lambda, 4),
            "price_sensitivity": round(float(p.get("price_sensitivity", 0.5)), 4),
            "discount_factor_beta": round(float(p.get("discount_factor_beta", 0.9)), 4),
            "conformity_index": round(float(p.get("conformity_index", 0.5)), 4),
            "institutional_trust": round(float(p.get("institutional_trust", 0.5)), 4),
            "fairness_sensitivity": round(float(p.get("fairness_sensitivity", 0.5)), 4),
            "s2_deliberation_rate": round(s2_rate, 4),
            "schwartz_value": str(p.get("schwartz_value", "")),
            # Harmonized SocietyIR canonical sub-structures (matches agil_calibrated)
            "psych_baseline": {
                "authority_trust": round(float(p.get("institutional_trust", 0.5)), 4),
                "risk_tolerance": round(max(0.02, min(0.98, 1.0 - risk_aversion)), 4),
                "loss_sensitivity": round(max(0.02, min(0.98, (loss_lambda - 1.0) / 2.5)), 4),
                "conformity": round(float(p.get("conformity_index", 0.5)), 4),
                "deliberation_threshold": round(max(0.02, min(0.98, 1.0 - s2_rate)), 4),
                "attention_slots": 6 if p.get("network_tier") in ("hub", "bridge") else 4,
            },
            "capitals": {
                "economic": econ_cap * 100,
                "cultural": cult_cap * 100,
                "social": soc_cap * 100,
                "symbolic": sym_cap * 100,
            },
        }

        if include_narrative:
            attrs["bio_zh"] = str(p.get("bio_zh", ""))
            attrs["bio_en"] = str(p.get("bio_en", ""))
            attrs["decision_motto_zh"] = str(p.get("decision_motto_zh", ""))
            attrs["decision_motto_en"] = str(p.get("decision_motto_en", ""))
            attrs["recommended_scenarios"] = list(p.get("recommended_scenarios", []))
            for nk in (
                "skills_and_expertise_zh", "skills_and_expertise_en",
                "hobbies_and_interests_zh", "hobbies_and_interests_en",
                "career_goals_and_ambitions_zh", "career_goals_and_ambitions_en",
                "persona_general_zh", "persona_general_en",
                "persona_professional_zh", "persona_professional_en",
                "persona_family_social_zh", "persona_family_social_en",
                "persona_consumption_finance_zh", "persona_consumption_finance_en",
                "persona_digital_media_zh", "persona_digital_media_en",
                "persona_lifestyle_wellness_zh", "persona_lifestyle_wellness_en",
            ):
                if nk in p:
                    attrs[nk] = str(p.get(nk, ""))

        agents.append(
            {
                "agent_id": agent_id,
                "role": mapped_role,
                "attrs": attrs,
                "balances": balances,
            }
        )

    roles_spec: dict[str, dict[str, Any]] = {}
    for r_id in sorted(role_counts.keys()):
        roles_spec[r_id] = {
            "role_id": r_id,
            "name": r_id,
            "quota": int(role_counts[r_id]),
            "is_hub": bool(role_hub_flags.get(r_id, False)),
        }

    return {
        "mode": "explicit_manifest",
        "total_agents": len(agents),
        "roles": roles_spec,
        "agents": agents,
    }


def export_csv(
    personas: Sequence[Mapping[str, Any]],
    output_path: str | Path,
) -> Path:
    """Export a persona sequence to a UTF-8-SIG CSV file compatible with Excel and Pandas."""
    if not personas:
        raise ValueError("Cannot export an empty persona list to CSV")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Preserve canonical column order from the first record
    fieldnames = list(personas[0].keys())
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for p in personas:
            row = dict(p)
            for k, v in row.items():
                if isinstance(v, list):
                    row[k] = "|".join(str(item) for item in v)
            writer.writerow(row)
    return out


__all__ = [
    "DEFAULT_PERSONA_POOL_PATH",
    "DEFAULT_PERSONA_CSV_PATH",
    "BUILTIN_DATASET_ID",
    "BUILTIN_FACET_METADATA",
    "LEGACY_BUILTIN_DATASET_IDS",
    "DATASET_ID_ALIASES",
    "DATABASE_BENCHMARKS",
    "NEMOTRON_ALIGNMENT_SCHEMA",
    "ID_ALIASES",
    "CONTEXT_ALIASES",
    "resolve_dataset_id",
    "decode_columnar_bundle",
    "PersonDBRegistry",
    "get_default_registry",
    "parse_persondb_file",
    "sample_persondb",
    "generate_template_csv",
    "clear_persona_pool_cache",
    "load_persona_pool_bundle",
    "load_persona_pool",
    "get_persona_by_id",
    "get_facet_groups",
    "get_household_members",
    "filter_personas",
    "sample_cohort",
    "personas_to_societyir_population",
    "export_csv",
]
