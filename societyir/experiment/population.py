"""Theory-Grounded Deterministic Population Generator for SocietyIR v1.0.

Implements exact integer quota apportionment and zero-subclass-explosion agent
instantiation grounded in canonical sociological and economic frameworks:
- Parsons (1951), *The Social System* (AGIL functional subsystems: A, G, I, L).
- Merton (1957), *The Role-Set: Problems in Sociological Theory*, Br. J. Sociology.
- Bourdieu (1986), *The Forms of Capital* (Economic, Cultural, Social, Symbolic).
- Hamilton (Largest-Remainder) exact integer apportionment with deterministic tie-breaks.
"""

from __future__ import annotations

import copy
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from societyir.experiment.random_streams import AddressedRNG


def _resolve_default_agil_pack_dir() -> Path:
    env_dir = os.environ.get("SOCIETYIR_AGIL_PACK_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    pkg_local = Path(__file__).resolve().parents[1] / "agil_packs"
    if pkg_local.is_dir():
        return pkg_local
    sibling_ui = Path(__file__).resolve().parents[3] / "ssinfra-ui" / "public" / "agil_packs"
    if sibling_ui.is_dir():
        return sibling_ui
    return pkg_local


DEFAULT_AGIL_PACK_DIR = _resolve_default_agil_pack_dir()

_AGIL_MEDIA: dict[str, dict[str, Any]] = {
    "A": {
        "subsystem_en": "Adaptation (Economic & Markets)",
        "primary_medium": "money",
        "couplings_bp": {"A": 5_000, "G": 2_000, "I": 1_500, "L": 1_500},
    },
    "G": {
        "subsystem_en": "Goal-Attainment (Polity & Governance)",
        "primary_medium": "power",
        "couplings_bp": {"A": 2_000, "G": 5_000, "I": 2_000, "L": 1_000},
    },
    "I": {
        "subsystem_en": "Integration (Community, Law & Norms)",
        "primary_medium": "influence",
        "couplings_bp": {"A": 1_500, "G": 2_000, "I": 5_000, "L": 1_500},
    },
    "L": {
        "subsystem_en": "Latency (Culture, Media & Public Opinion)",
        "primary_medium": "value_commitments",
        "couplings_bp": {"A": 1_500, "G": 1_000, "I": 2_500, "L": 5_000},
    },
}

_BOURDIEU_DOMAIN_BASE_BP: dict[str, dict[str, int]] = {
    "A": {"economic": 6_200, "cultural": 4_800, "social": 5_200, "symbolic": 4_600},
    "G": {"economic": 5_200, "cultural": 5_400, "social": 5_800, "symbolic": 6_400},
    "I": {"economic": 4_800, "cultural": 5_200, "social": 6_400, "symbolic": 5_400},
    "L": {"economic": 4_600, "cultural": 6_200, "social": 5_600, "symbolic": 5_800},
}


def _clamp_int(val: int, lo: int, hi: int) -> int:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _clamp_float(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def hamilton_quotas(total: int, weights: list[tuple[str, int]]) -> dict[str, int]:
    """Exact largest-remainder (Hamilton) integer apportionment with lexicographic tie-break.

    Guarantees:
    - `sum(result.values()) == total`
    - Every quota `>= 0`
    - Pure integer arithmetic (zero floating-point drift)
    - Deterministic lexicographic tie-breaking on key name when remainders are equal
    """
    if not isinstance(total, int) or isinstance(total, bool) or total < 0:
        raise ValueError(f"total must be a non-negative integer, got {total!r}")
    if not weights:
        if total == 0:
            return {}
        raise ValueError("weights cannot be empty when total > 0")

    seen: set[str] = set()
    clean_weights: list[tuple[str, int]] = []
    for key, w in weights:
        k_str = str(key)
        if k_str in seen:
            raise ValueError(f"Duplicate key '{k_str}' in hamilton_quotas weights")
        if not isinstance(w, int) or isinstance(w, bool) or w < 0:
            raise ValueError(f"Weight for '{k_str}' must be a non-negative int, got {w!r}")
        seen.add(k_str)
        clean_weights.append((k_str, w))

    total_weight = sum(w for _, w in clean_weights)
    if total == 0:
        return {k: 0 for k, _ in clean_weights}
    if total_weight <= 0:
        raise ValueError("Sum of weights must be strictly positive when total > 0")

    quotas: dict[str, int] = {}
    remainders: list[tuple[int, str]] = []
    allocated = 0
    for k, w in clean_weights:
        q, rem = divmod(total * w, total_weight)
        quotas[k] = q
        allocated += q
        remainders.append((-rem, k))

    leftover = total - allocated
    if leftover > 0:
        remainders.sort()
        for idx in range(leftover):
            _, key = remainders[idx]
            quotas[key] += 1

    return quotas


def _normalize_weights_to_ints(items: Sequence[tuple[str, int | float]]) -> list[tuple[str, int]]:
    """Convert mixed integer/float weights into exact non-negative integers for Hamilton apportionment."""
    if all(isinstance(w, int) and not isinstance(w, bool) for _, w in items):
        return [(str(k), int(w)) for k, w in items]
    # Scale floats to 1,000,000 basis units to preserve 6 decimal digits cleanly
    scaled = [(str(k), max(0, int(round(float(w) * 1_000_000)))) for k, w in items]
    if sum(w for _, w in scaled) == 0 and items:
        return [(str(k), 1) for k, _ in items]
    return scaled


def _sample_dag_node(
    node_spec: Mapping[str, Any],
    agent_id: str,
    current_attrs: Mapping[str, Any],
    rng: AddressedRNG,
) -> Any:
    """Deterministically evaluate one conditional attribute node in a population prior DAG."""
    name = str(node_spec["name"])
    parent_field = node_spec.get("parent")
    effective_spec: Mapping[str, Any] = node_spec

    if parent_field is not None:
        parent_val = str(current_attrs.get(str(parent_field), ""))
        by_parent = node_spec.get("by_parent", {})
        if isinstance(by_parent, Mapping):
            override = by_parent.get(parent_val, by_parent.get("default"))
            if isinstance(override, Mapping):
                merged = dict(node_spec)
                merged.update(override)
                effective_spec = merged

    kind = str(effective_spec.get("kind", "uniform_int"))
    st = rng.stream("pop_dag", name, agent_id)

    if kind == "constant":
        return copy.deepcopy(effective_spec.get("value"))

    if kind == "uniform_int":
        lo = int(effective_spec.get("min", 0))
        hi = int(effective_spec.get("max", lo))
        if hi <= lo:
            return lo
        return lo + st.next_int(hi - lo + 1)

    if kind == "normal_int":
        mean = float(effective_spec.get("mean", 0.0))
        std = float(effective_spec.get("std", 1.0))
        val = int(round(st.next_normal(mean, std)))
        if "min" in effective_spec:
            val = max(int(effective_spec["min"]), val)
        if "max" in effective_spec:
            val = min(int(effective_spec["max"]), val)
        return val

    if kind == "lognormal_int":
        mu = float(effective_spec.get("mu", 10.0))
        sigma = float(effective_spec.get("sigma", 0.5))
        val = int(round(math.exp(st.next_normal(mu, sigma))))
        if "min" in effective_spec:
            val = max(int(effective_spec["min"]), val)
        if "max" in effective_spec:
            val = min(int(effective_spec["max"]), val)
        return val

    if kind == "fixed_bp":
        mean_bp = float(effective_spec.get("mean_bp", 5_000))
        std_bp = float(effective_spec.get("std_bp", 1_000))
        lo = int(effective_spec.get("min_bp", 0))
        hi = int(effective_spec.get("max_bp", 10_000))
        return _clamp_int(int(round(st.next_normal(mean_bp, std_bp))), lo, hi)

    if kind == "categorical":
        choices = list(effective_spec.get("choices", []))
        weights = effective_spec.get("weights")
        return st.choice(choices, weights=weights)

    if kind == "derived_int":
        src = str(effective_spec.get("source", ""))
        base = float(current_attrs.get(src, 0))
        scale = float(effective_spec.get("scale", 1.0))
        offset = float(effective_spec.get("offset", 0.0))
        val = int(round(base * scale + offset))
        if "min" in effective_spec:
            val = max(int(effective_spec["min"]), val)
        if "max" in effective_spec:
            val = min(int(effective_spec["max"]), val)
        return val

    raise ValueError(f"Unsupported attribute_dag node kind '{kind}' for attribute '{name}'")


def _generate_exact_quota_stratified(
    pop_spec: Mapping[str, Any],
    rng: AddressedRNG,
) -> tuple[list[str], dict[str, dict[str, Any]], dict[str, dict[str, int]]]:
    total = int(
        pop_spec.get(
            "size",
            pop_spec.get("total", pop_spec.get("total_agents", pop_spec.get("n", 0))),
        )
    )
    raw_strata = pop_spec.get("strata", [])
    if not raw_strata:
        raw_strata = [{"name": "default", "role": pop_spec.get("default_role", "citizen"), "weight": 1}]

    strata_by_name: dict[str, Mapping[str, Any]] = {}
    weight_pairs: list[tuple[str, int | float]] = []
    for idx, s in enumerate(raw_strata):
        s_name = str(s.get("name", s.get("role", f"stratum_{idx}")))
        strata_by_name[s_name] = s
        w = s.get("weight", s.get("share", 1))
        weight_pairs.append((s_name, w))

    int_weights = _normalize_weights_to_ints(weight_pairs)
    quotas = hamilton_quotas(total, int_weights)

    attribute_dag: Sequence[Mapping[str, Any]] = pop_spec.get("attribute_dag", [])
    default_ledgers: Mapping[str, Any] = pop_spec.get("default_ledgers", {})
    ledger_mapping: Mapping[str, str] = pop_spec.get("ledger_mapping", {})

    agent_ids: list[str] = []
    agent_attrs: dict[str, dict[str, Any]] = {}
    ledger_balances: dict[str, dict[str, int]] = {}

    for s_name in sorted(quotas.keys()):
        count = quotas[s_name]
        s_cfg = strata_by_name[s_name]
        role = str(s_cfg.get("role", s_name))
        prefix = str(s_cfg.get("prefix", role))
        base_attrs = s_cfg.get("attributes", s_cfg.get("attrs", {}))
        stratum_ledgers = s_cfg.get("ledgers", s_cfg.get("balances", {}))

        for i in range(count):
            aid = f"{prefix}_{i:05d}" if total >= 10_000 else f"{prefix}_{i:04d}"
            attrs: dict[str, Any] = {
                "agent_id": aid,
                "role": role,
                "stratum": s_name,
            }
            if isinstance(base_attrs, Mapping):
                attrs.update(copy.deepcopy(dict(base_attrs)))

            for node_spec in attribute_dag:
                attrs[str(node_spec["name"])] = _sample_dag_node(node_spec, aid, attrs, rng)

            ledgers: dict[str, int] = {}
            for asset, amt in default_ledgers.items():
                ledgers[str(asset)] = int(amt)
            if isinstance(stratum_ledgers, Mapping):
                for asset, amt in stratum_ledgers.items():
                    ledgers[str(asset)] = int(amt)
            for attr_key, asset_name in ledger_mapping.items():
                if attr_key in attrs:
                    ledgers[str(asset_name)] = int(attrs[attr_key])

            agent_ids.append(aid)
            agent_attrs[aid] = attrs
            ledger_balances[aid] = ledgers

    return agent_ids, agent_attrs, ledger_balances


def _generate_explicit_manifest(
    pop_spec: Mapping[str, Any],
) -> tuple[list[str], dict[str, dict[str, Any]], dict[str, dict[str, int]]]:
    entries = pop_spec.get("entities") or pop_spec.get("agents") or pop_spec.get("manifest") or []
    agent_ids: list[str] = []
    agent_attrs: dict[str, dict[str, Any]] = {}
    ledger_balances: dict[str, dict[str, int]] = {}
    seen: set[str] = set()

    for idx, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise ValueError(f"Manifest entry {idx} must be a mapping")
        aid = str(entry.get("agent_id", entry.get("id", f"inst_{idx:04d}")))
        if aid in seen:
            raise ValueError(f"Duplicate agent_id '{aid}' in explicit_manifest")
        seen.add(aid)

        role = str(entry.get("role", "institution"))
        raw_attrs = entry.get("attributes", entry.get("attrs", {}))
        attrs = copy.deepcopy(dict(raw_attrs)) if isinstance(raw_attrs, Mapping) else {}
        attrs["agent_id"] = aid
        attrs["role"] = role
        attrs.setdefault("is_institution", True)

        raw_ledgers = entry.get("ledgers", entry.get("balances", {}))
        ledgers = {str(k): int(v) for k, v in raw_ledgers.items()} if isinstance(raw_ledgers, Mapping) else {}

        agent_ids.append(aid)
        agent_attrs[aid] = attrs
        ledger_balances[aid] = ledgers

    return agent_ids, agent_attrs, ledger_balances


def _load_agil_domains(
    domains: Sequence[str],
    agil_pack_dir: str | Path | None,
) -> dict[str, dict[str, Any]]:
    pack_dir = Path(agil_pack_dir) if agil_pack_dir is not None else DEFAULT_AGIL_PACK_DIR
    loaded: dict[str, dict[str, Any]] = {}
    for code in domains:
        d_code = str(code).upper().strip()
        path = pack_dir / f"domain_{d_code}.json"
        if not path.is_file():
            raise FileNotFoundError(f"AGIL pack file not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            loaded[d_code] = json.load(fh)
    return loaded


def _build_merton_role_relations(
    role_entry: Mapping[str, Any],
    domain_roles: Sequence[Mapping[str, Any]],
) -> dict[str, list[str]]:
    """Construct Merton (1957) role-set relations from real roles in the AGIL domain pack."""
    rid = str(role_entry["role_id"])
    cat = str(role_entry.get("category_en", ""))
    is_hub = bool(role_entry.get("is_hub", False))

    peer_roles = sorted(
        str(r["role_id"])
        for r in domain_roles
        if str(r["role_id"]) != rid and str(r.get("category_en", "")) == cat
    )[:6]
    hub_counterparts = sorted(
        str(r["role_id"])
        for r in domain_roles
        if str(r["role_id"]) != rid and bool(r.get("is_hub", False))
    )[:6]
    audience_counterparts = sorted(
        str(r["role_id"])
        for r in domain_roles
        if str(r["role_id"]) != rid and (not bool(r.get("is_hub", False)))
    )[:6]

    return {
        "peer_roles": peer_roles,
        "hub_counterparts": hub_counterparts,
        "audience_counterparts": audience_counterparts if is_hub else peer_roles[:4],
    }


def _generate_agil_calibrated(
    pop_spec: Mapping[str, Any],
    rng: AddressedRNG,
    agil_pack_dir: str | Path | None,
) -> tuple[list[str], dict[str, dict[str, Any]], dict[str, dict[str, int]]]:
    raw_domains = pop_spec.get("domains")
    if raw_domains is None:
        single = pop_spec.get("domain", "L")
        raw_domains = [single] if isinstance(single, str) else list(single)
    domains = [str(d).upper() for d in raw_domains]
    domain_packs = _load_agil_domains(domains, agil_pack_dir)

    filter_role_ids = set(pop_spec.get("role_ids", []))
    role_weights_override: Mapping[str, int | float] = pop_spec.get("role_weights", {})
    jitter_std = float(pop_spec.get("psych_jitter_std", 0.04))
    economic_scale_cents = int(pop_spec.get("economic_scale_cents", 10_000))  # 1 bp -> 100 CNY = 10,000 cents / bp? scaled cleanly below

    selected_roles: list[tuple[str, Mapping[str, Any], Sequence[Mapping[str, Any]]]] = []
    for d_code in sorted(domain_packs.keys()):
        pack = domain_packs[d_code]
        pool = pack.get("role_pool", [])
        for role_entry in pool:
            rid = str(role_entry["role_id"])
            if filter_role_ids and rid not in filter_role_ids:
                continue
            selected_roles.append((d_code, role_entry, pool))

    if not selected_roles:
        raise ValueError("No AGIL roles matched the requested domains/role_ids filter")

    max_roles = pop_spec.get("max_roles")
    if max_roles is not None and int(max_roles) > 0:
        selected_roles = selected_roles[: int(max_roles)]

    # Build role-level weights and target total
    role_map: dict[str, tuple[str, Mapping[str, Any], Sequence[Mapping[str, Any]]]] = {}
    weight_pairs: list[tuple[str, int | float]] = []
    default_sum = 0
    for d_code, role_entry, pool in selected_roles:
        rid = str(role_entry["role_id"])
        composite_key = f"{d_code}:{rid}"
        role_map[composite_key] = (d_code, role_entry, pool)
        default_cnt = max(1, int(role_entry.get("default_count", 1)))
        default_sum += default_cnt
        w = role_weights_override.get(rid, role_weights_override.get(composite_key, default_cnt))
        weight_pairs.append((composite_key, w))

    total = int(pop_spec["total"]) if "total" in pop_spec and pop_spec["total"] is not None else default_sum
    role_quotas = hamilton_quotas(total, _normalize_weights_to_ints(weight_pairs))

    agent_ids: list[str] = []
    agent_attrs: dict[str, dict[str, Any]] = {}
    ledger_balances: dict[str, dict[str, int]] = {}

    for composite_key in sorted(role_quotas.keys()):
        role_count = role_quotas[composite_key]
        if role_count <= 0:
            continue
        d_code, role_entry, domain_pool = role_map[composite_key]
        rid = str(role_entry["role_id"])
        is_hub = bool(role_entry.get("is_hub", False))
        base_psych = role_entry.get("psych_baseline", {})
        role_relations = _build_merton_role_relations(role_entry, domain_pool)
        agil_meta = _AGIL_MEDIA.get(d_code, _AGIL_MEDIA["L"])
        cap_base = _BOURDIEU_DOMAIN_BASE_BP.get(d_code, _BOURDIEU_DOMAIN_BASE_BP["L"])

        # Allocate sub-archetypes via exact Hamilton quotas
        raw_subs = role_entry.get("sub_archetypes", [])
        if raw_subs:
            sub_weights = [
                (str(idx), max(1, int(round(float(sub.get("ratio", 1.0)) * 10_000))))
                for idx, sub in enumerate(raw_subs)
            ]
            sub_quotas = hamilton_quotas(role_count, sub_weights)
            sub_assignment: list[Mapping[str, Any]] = []
            for idx_str in sorted(sub_quotas.keys(), key=int):
                sub_obj = raw_subs[int(idx_str)]
                sub_assignment.extend([sub_obj] * sub_quotas[idx_str])
        else:
            sub_assignment = [{"label_en": "General", "label_zh": "通用", "color": "#64748B"}] * role_count

        for i in range(role_count):
            aid = f"{d_code.lower()}_{rid}_{i:04d}"
            st = rng.stream("agil_agent", d_code, rid, aid)
            sub = sub_assignment[i]

            # Calibrated psychological baseline with bounded individual heterogeneity
            psych: dict[str, float | int] = {}
            for trait in (
                "authority_trust",
                "risk_tolerance",
                "loss_sensitivity",
                "conformity",
                "deliberation_threshold",
            ):
                mu = float(base_psych.get(trait, 0.5))
                val = _clamp_float(mu + st.next_normal(0.0, jitter_std), 0.02, 0.98)
                psych[trait] = round(val, 4)
            psych["attention_slots"] = max(1, int(base_psych.get("attention_slots", 6)))

            # Bourdieu (1986) 4 forms of capital in basis points [0, 10000]
            hub_social_bonus = 2_400 if is_hub else 0
            hub_symbolic_bonus = 2_200 if is_hub else 0
            cap_economic = _clamp_int(
                int(round(cap_base["economic"] + st.next_normal(0.0, 900.0))), 500, 10_000
            )
            cap_cultural = _clamp_int(
                int(round(cap_base["cultural"] + st.next_normal(0.0, 900.0))), 500, 10_000
            )
            cap_social = _clamp_int(
                int(round(cap_base["social"] + hub_social_bonus + st.next_normal(0.0, 800.0))),
                500,
                10_000,
            )
            cap_symbolic = _clamp_int(
                int(round(cap_base["symbolic"] + hub_symbolic_bonus + st.next_normal(0.0, 800.0))),
                500,
                10_000,
            )

            # Conserved economic capital mirrored into exact integer minor units (cents)
            currency_cents = max(10_000, (cap_economic * economic_scale_cents) // 100)

            attrs: dict[str, Any] = {
                "agent_id": aid,
                "role": rid,
                "agil_domain": d_code,
                "role_name_en": str(role_entry.get("name_en", rid)),
                "role_name_zh": str(role_entry.get("name_zh", rid)),
                "category_en": str(role_entry.get("category_en", "")),
                "category_zh": str(role_entry.get("category_zh", "")),
                "is_hub": is_hub,
                "prior_source": str(role_entry.get("prior_source", "")),
                "sub_archetype": {
                    "label_en": str(sub.get("label_en", "")),
                    "label_zh": str(sub.get("label_zh", "")),
                    "color": str(sub.get("color", "#64748B")),
                },
                "psych_baseline": psych,
                "attention_slots": int(psych["attention_slots"]),
                "role_relations": copy.deepcopy(role_relations),
                "capitals": {
                    "economic": cap_economic,
                    "cultural": cap_cultural,
                    "social": cap_social,
                    "symbolic": cap_symbolic,
                },
                "functional_links": {
                    "primary_subsystem": d_code,
                    "subsystem_en": agil_meta["subsystem_en"],
                    "primary_medium": agil_meta["primary_medium"],
                    "subsystem_couplings_bp": dict(agil_meta["couplings_bp"]),
                },
            }

            agent_ids.append(aid)
            agent_attrs[aid] = attrs
            ledger_balances[aid] = {"currency_cents": int(currency_cents)}

    return agent_ids, agent_attrs, ledger_balances


def generate_population(
    pop_spec: Mapping[str, Any],
    rng: AddressedRNG,
    agil_pack_dir: str | None = None,
) -> tuple[list[str], dict[str, dict[str, Any]], dict[str, dict[str, int]]]:
    """Generate a deterministic, theory-grounded agent population.

    Returns `(ordered_agent_ids, agent_attrs, initial_ledger_balances)` where all
    ledger balances are exact integers in minor units.

    Supported modes (`pop_spec["mode"]` or `pop_spec["generator"]`):
    - `exact_quota_stratified` / `conditional_prior_dag`
    - `explicit_manifest`
    - `agil_calibrated`
    - Composite `cohorts`: list of sub-population specs merged cleanly
    """
    if "cohorts" in pop_spec and isinstance(pop_spec["cohorts"], Sequence):
        all_ids: list[str] = []
        all_attrs: dict[str, dict[str, Any]] = {}
        all_ledgers: dict[str, dict[str, int]] = {}
        seen: set[str] = set()
        for cohort in pop_spec["cohorts"]:
            c_ids, c_attrs, c_ledgers = generate_population(cohort, rng, agil_pack_dir=agil_pack_dir)
            for aid in c_ids:
                if aid in seen:
                    raise ValueError(f"Duplicate agent_id '{aid}' across population cohorts")
                seen.add(aid)
                all_ids.append(aid)
                all_attrs[aid] = c_attrs[aid]
                all_ledgers[aid] = c_ledgers[aid]
        return all_ids, all_attrs, all_ledgers

    mode = str(pop_spec.get("mode", pop_spec.get("generator", "exact_quota_stratified")))
    if mode in ("exact_quota_stratified", "conditional_prior_dag"):
        return _generate_exact_quota_stratified(pop_spec, rng)
    if mode == "explicit_manifest":
        return _generate_explicit_manifest(pop_spec)
    if mode == "agil_calibrated":
        return _generate_agil_calibrated(pop_spec, rng, agil_pack_dir=agil_pack_dir)
    raise ValueError(f"Unsupported population generator mode: '{mode}'")


__all__ = [
    "DEFAULT_AGIL_PACK_DIR",
    "generate_population",
    "hamilton_quotas",
]
