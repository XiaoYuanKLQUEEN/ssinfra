"""SocietyIR v1.3 Domain-Generalization Stress Test Suite (10 Real-World Domains).

Proves that ``SocietyIR v1.3`` is genuinely domain-general—NOT biased toward
markets or forced initial cash—by compiling, executing, and verifying Theorem 1
schedule invariance across **10 wildly diverse domains**, including **6 ZERO-MONEY
/ ZERO-ASSET social simulation worlds**:

  1. [Zero-Asset #1] Campus Rumor & Trust Erosion (``resources: {}``, K8 + K11)
  2. [Zero-Asset #2] Epidemic Behavioral NPI & Vaccine Hesitancy (resources OMITTED, K8 + broadcast event)
  3. [Zero-Asset #3] Academic Peer Review & Research Bandwagon (``resources: {}``, K6 + K7)
  4. [Zero-Asset #4] Open-Source Community Governance & Maintainer RFC Voting (``resources: []``, K7)
  5. [Zero-Asset #5] Urban Flood Emergency Evacuation & Shelter Routing (K2 shelter capacity, ZERO cash/money)
  6. [Zero-Asset #6] Graduate Advisor-Student Stable Matching (``resources: {}``, K5 Gale-Shapley DA)
  7. [Hybrid #7] Hospital Outpatient Triage & Clinic Diversion (``medical_insurance_reform.societyir.json``)
  8. [Hybrid #8] Social Media Feed Polarization (``xiaohongshu_media_feed.societyir.json``)
  9. [Economic #9] WonderEcon 5-Market Macroeconomy (``wonderecon_macroeconomy.societyir.json``)
 10. [Economic #10] Gig Delivery Rider Dispatch & Surge-Fairness Boycott (B5 Fairness + K5 + cash conservation)

Also tests:
  - ``societyir_v1.schema.json`` v1.3 optional ``resources`` & ``persondb_source`` contract
  - ``standard_steps`` 5-step progressive catalog exported identically to backend & UI
  - ``nl_form_compiler.py`` zero-asset NL prompts inject ZERO fake ``cash``
  - ``Sequential(K8, K11)`` combinator runs cleanly with ``resource_scope: []``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from societyir.benchmarks import load_benchmark_spec
from societyir.compiler.validator import CompileError, compile_world
from societyir.schema.hierarchical_catalog import (
    CATALOG_VERSION,
    materialize_world_from_form,
)
from societyir.schema.nl_form_compiler import (
    compile_nl_to_societyir,
    translate_nl_field_value,
)
from societyir.semantics.engine import ReferenceEngine

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_BACKEND_PATH = REPO_ROOT / "societyir" / "schema" / "schema_catalog.json"
SCHEMA_UI_PATH = REPO_ROOT.parent / "ssinfra-ui" / "public" / "data" / "schema_catalog.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assert_theorem1_and_zero_violations(
    spec: dict[str, Any],
    *,
    ticks: int,
    expect_zero_ledger: bool = False,
) -> tuple[Any, Any]:
    compiled = compile_world(spec)
    report = ReferenceEngine.verify_schedule_independence(compiled, ticks=ticks)
    assert report.equivalent is True, (
        f"Theorem 1 violated for {compiled.world_id}: "
        f"first_div={report.first_divergence_tick} "
        f"seq={report.merkle_root_sequential} reord={report.merkle_root_reordered}"
    )
    assert report.tick_digests_match is True
    assert report.merkle_root_sequential == report.merkle_root_reordered
    res = report.sequential_result
    assert res.invariant_violations == [], (
        f"Invariant violations in {compiled.world_id}: {res.invariant_violations}"
    )
    if expect_zero_ledger:
        assert res.final_snapshot.ledger_balances == {}, (
            f"Expected ZERO ledger assets in {compiled.world_id}, "
            f"got {list(res.final_snapshot.ledger_balances.keys())}"
        )
    return compiled, res


def _fact_list(res: Any, schema_prefix: str) -> list[Any]:
    return [f for f in res.facts if str(f.schema).startswith(schema_prefix)]


# ---------------------------------------------------------------------------
# Pure-Declarative Spec Builders (Domains #1-#6 and #10)
# ---------------------------------------------------------------------------


def _spec_01_campus_rumor_trust_erosion(*, use_sequential_combinator: bool = False) -> dict[str, Any]:
    """Zero-Asset #1: Campus rumor contagion (K8) + homophily unfollow/rewiring (K11)."""
    n_students = 24
    n_seeds = 4
    institutions: dict[str, Any]
    if use_sequential_combinator:
        institutions = {
            "rumor_and_rewire": {
                "institution_id": "rumor_and_rewire",
                "version": 1,
                "resource_scope": [],
                "intent_types": ["observe_rumor", "rewire_tie"],
                "combinator": {
                    "op": "sequential",
                    "steps": [
                        {
                            "kernel": "std.flow.contagion@1",
                            "params": {
                                "mode": "complex_contagion",
                                "layer_id": "dorm_circle",
                                "state_field": "rumor_believed",
                                "rule": "OR",
                                "default_frac_thresh_bp": 1500,
                                "default_abs_thresh": 1,
                            },
                        },
                        {
                            "kernel": "std.network.rewire@1",
                            "params": {
                                "layer_id": "dorm_circle",
                                "max_degree": 10,
                                "attr_key": "trust_bp",
                                "attr_range_bp": 10000,
                                "similarity_threshold_bp": 4000,
                            },
                        },
                    ],
                },
            }
        }
    else:
        institutions = {
            "rumor_contagion": {
                "institution_id": "rumor_contagion",
                "version": 1,
                "order": 1,
                "kernel": "std.flow.contagion@1",
                "intent_types": ["observe_rumor"],
                "resource_scope": [],
                "params": {
                    "mode": "complex_contagion",
                    "layer_id": "dorm_circle",
                    "state_field": "rumor_believed",
                    "rule": "OR",
                    "default_frac_thresh_bp": 1500,
                    "default_abs_thresh": 1,
                },
            },
            "trust_rewire": {
                "institution_id": "trust_rewire",
                "version": 1,
                "order": 2,
                "kernel": "std.network.rewire@1",
                "intent_types": ["rewire_tie"],
                "resource_scope": [],
                "params": {
                    "layer_id": "dorm_circle",
                    "max_degree": 10,
                    "attr_key": "trust_bp",
                    "attr_range_bp": 10000,
                    "similarity_threshold_bp": 4000,
                },
            },
        }

    return {
        "ir_version": "1.3",
        "metadata": {
            "world_id": "d01_campus_rumor_trust_erosion",
            "title": "Campus Rumor & Trust Erosion",
            "domain": "L",
            "root_seed": 202611,
            "determinism_level": "R2_SEEDED_REEXEC",
        },
        "population": {
            "mode": "exact_quota_stratified",
            "total_agents": n_students + n_seeds,
            "persondb_source": {
                "dataset_id": "census_1000_cn",
                "source_type": "builtin_census_1000",
                "pid_column": "pid",
                "context_column": "context",
                "sample_size": n_students + n_seeds,
                "stratify_by": ["age_band", "city_tier"],
            },
            "roles": {
                "student": {"role_id": "student", "name": "Campus Student", "quota": n_students},
                "rumor_seed": {"role_id": "rumor_seed", "name": "Rumor Initiator", "quota": n_seeds},
            },
            "strata": [
                {
                    "name": "student_stratum",
                    "role": "student",
                    "prefix": "stu",
                    "weight": n_students,
                    "attributes": {
                        "rumor_believed": False,
                        "trust_bp": 7500,
                        "frac_thresh_bp": 1500,
                        "abs_thresh": 1,
                    },
                },
                {
                    "name": "seed_stratum",
                    "role": "rumor_seed",
                    "prefix": "seed",
                    "weight": n_seeds,
                    "attributes": {
                        "rumor_believed": True,
                        "trust_bp": 1500,
                        "frac_thresh_bp": 0,
                        "abs_thresh": 0,
                    },
                },
            ],
        },
        "resources": {},
        "public_state": {"debunk_posted": False, "adopted_fraction_bp": 0},
        "clock": {"unit": "hour", "total_ticks": 5, "max_microsteps": 16},
        "communication": {
            "layers": {
                "dorm_circle": {
                    "layer_id": "dorm_circle",
                    "generator": "watts_strogatz_small_world",
                    "representation": "CSR_STATIC",
                    "directed": False,
                    "params": {"k": 6, "beta": 0.25},
                    "p_deliver_bp": 9500,
                }
            }
        },
        "observations": {
            "campus_view": {
                "view_id": "campus_view",
                "roles": ["student", "rumor_seed"],
                "public_fields": ["debunk_posted", "adopted_fraction_bp"],
                "self_fields": ["rumor_believed", "trust_bp"],
                "layers": ["dorm_circle"],
            }
        },
        "intents": {
            "observe_rumor": {"intent_type": "observe_rumor", "allowed_roles": ["student", "rumor_seed"]},
            "rewire_tie": {"intent_type": "rewire_tie", "allowed_roles": ["student"]},
        },
        "decisions": {
            "student_watch": {
                "decision_id": "student_watch",
                "roles": ["student", "rumor_seed"],
                "cognitive_mode": "declarative_algebra",
                "observation_view": "campus_view",
                "allowed_intents": ["observe_rumor"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "check_group", "intent_type": "observe_rumor", "payload": {"action": "OBSERVE"}, "outcomes": [{"prob": 1.0, "payoff": 1.0}]}
                    ],
                },
                "strategy": {"op": "preset.expected_utility_logit@1", "choice": "argmax"},
            },
            "student_unfollow": {
                "decision_id": "student_unfollow",
                "roles": ["student"],
                "cognitive_mode": "declarative_algebra",
                "observation_view": "campus_view",
                "allowed_intents": ["rewire_tie"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "drop_untrusted_seed",
                            "intent_type": "rewire_tie",
                            "payload": {"action": "REMOVE_EDGE", "layer_id": "dorm_circle", "v": "seed_0000"},
                            "outcomes": [{"prob": 1.0, "payoff": 1.0}],
                        }
                    ],
                },
                "strategy": {"op": "preset.expected_utility_logit@1", "choice": "argmax"},
            },
        },
        "institutions": institutions,
        "events": [
            {
                "event_id": "dean_debunk_h3",
                "kind": "emit",
                "topic": "public_patch",
                "tick": 3,
                "payload": {"public_state": {"debunk_posted": True}},
            }
        ],
    }


def _spec_02_epidemic_npi_vaccine_hesitancy() -> dict[str, Any]:
    """Zero-Asset #2: Epidemic behavioral NPI & vaccine hesitancy (resources OMITTED completely!)."""
    return {
        "ir_version": "1.3",
        "metadata": {
            "world_id": "d02_epidemic_npi_vaccine",
            "title": "Epidemic Behavioral NPI & Vaccine Hesitancy",
            "domain": "I",
            "root_seed": 202612,
            "determinism_level": "R2_SEEDED_REEXEC",
        },
        "population": {
            "mode": "exact_quota_stratified",
            "total_agents": 32,
            "persondb_source": {
                "dataset_id": "census_1000_cn",
                "source_type": "builtin_census_1000",
                "sample_size": 32,
                "filters": {"age_min": 18, "age_max": 75},
            },
            "roles": {
                "hesitant": {"role_id": "hesitant", "name": "Vaccine-Hesitant Resident", "quota": 26},
                "early_vax": {"role_id": "early_vax", "name": "Early Adopter", "quota": 6},
            },
            "strata": [
                {
                    "name": "hesitant_stratum",
                    "role": "hesitant",
                    "prefix": "res",
                    "weight": 26,
                    "attributes": {"npi_adopted": False, "frac_thresh_bp": 2000, "abs_thresh": 1},
                },
                {
                    "name": "early_vax_stratum",
                    "role": "early_vax",
                    "prefix": "evx",
                    "weight": 6,
                    "attributes": {"npi_adopted": True, "frac_thresh_bp": 0, "abs_thresh": 0},
                },
            ],
        },
        # NOTE: 'resources' key is intentionally OMITTED!
        "public_state": {"cdc_alert_level": 1, "vaccine_guidance_active": False, "adopted_fraction_bp": 0},
        "clock": {"unit": "day", "total_ticks": 6, "max_microsteps": 16},
        "communication": {
            "layers": {
                "neighborhood": {
                    "layer_id": "neighborhood",
                    "generator": "watts_strogatz_small_world",
                    "representation": "CSR_STATIC",
                    "directed": False,
                    "params": {"k": 6, "beta": 0.2},
                }
            }
        },
        "intents": {
            "npi_check": {"intent_type": "npi_check", "allowed_roles": ["hesitant", "early_vax"]},
        },
        "decisions": {
            "resident_npi": {
                "decision_id": "resident_npi",
                "roles": ["hesitant", "early_vax"],
                "cognitive_mode": "declarative_algebra",
                "allowed_intents": ["npi_check"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [{"action_id": "observe_neighbors", "intent_type": "npi_check", "payload": {"action": "CHECK"}}],
                },
                "strategy": {"op": "preset.planned_behavior@1", "choice": "argmax"},
            }
        },
        "institutions": {
            "npi_diffusion": {
                "institution_id": "npi_diffusion",
                "version": 1,
                "kernel": "std.flow.contagion@1",
                "intent_types": ["npi_check"],
                "resource_scope": [],
                "params": {
                    "mode": "complex_contagion",
                    "layer_id": "neighborhood",
                    "state_field": "npi_adopted",
                    "rule": "AND",
                    "default_frac_thresh_bp": 2000,
                    "default_abs_thresh": 1,
                },
            }
        },
        "events": [
            {
                "event_id": "public_health_broadcast_d2",
                "kind": "emit",
                "topic": "public_patch",
                "tick": 2,
                "payload": {
                    "public_state": {
                        "cdc_alert_level": 3,
                        "vaccine_guidance_active": True,
                    }
                },
            }
        ],
    }


def _spec_03_academic_peer_review_bandwagon() -> dict[str, Any]:
    """Zero-Asset #3: Academic peer review & research bandwagon (resources: {}, K6 + K7)."""
    return {
        "ir_version": "1.3",
        "metadata": {
            "world_id": "d03_academic_peer_review",
            "title": "Academic Peer Review & Research Bandwagon",
            "domain": "L",
            "root_seed": 202613,
            "determinism_level": "R2_SEEDED_REEXEC",
        },
        "population": {
            "mode": "exact_quota_stratified",
            "total_agents": 18,
            "roles": {
                "reviewer": {"role_id": "reviewer", "name": "Peer Reviewer", "quota": 12},
                "area_chair": {"role_id": "area_chair", "name": "Area Chair", "quota": 6},
            },
            "strata": [
                {"name": "rev_high", "role": "reviewer", "prefix": "rev_h", "weight": 8, "attributes": {"rigor": 80}},
                {"name": "rev_trend", "role": "reviewer", "prefix": "rev_t", "weight": 4, "attributes": {"rigor": 40}},
                {"name": "ac_panel", "role": "area_chair", "prefix": "ac", "weight": 6, "attributes": {"rigor": 90}},
            ],
        },
        "resources": {},
        "public_state": {
            "contents": {
                "ms_rigor_01": {
                    "content_id": "ms_rigor_01",
                    "author_id": "ac_0000",
                    "quality_bp": 9200,
                    "engagement_bp": 4800,
                    "tags": ["theory"],
                    "created_tick": 0,
                    "traffic_tier": "tier0",
                },
                "ms_hype_02": {
                    "content_id": "ms_hype_02",
                    "author_id": "rev_t_0000",
                    "quality_bp": 5400,
                    "engagement_bp": 8900,
                    "tags": ["bandwagon"],
                    "created_tick": 0,
                    "traffic_tier": "tier0",
                },
                "ms_solid_03": {
                    "content_id": "ms_solid_03",
                    "author_id": "rev_h_0000",
                    "quality_bp": 8100,
                    "engagement_bp": 6100,
                    "tags": ["systems"],
                    "created_tick": 0,
                    "traffic_tier": "tier0",
                },
            }
        },
        "clock": {"unit": "round", "total_ticks": 4, "max_microsteps": 16},
        "intents": {
            "browse_preprints": {"intent_type": "browse_preprints", "allowed_roles": ["reviewer", "area_chair"]},
            "review_ballot": {"intent_type": "review_ballot", "allowed_roles": ["reviewer", "area_chair"]},
        },
        "decisions": {
            "read_feed": {
                "decision_id": "read_feed",
                "roles": ["reviewer"],
                "cognitive_mode": "declarative_algebra",
                "allowed_intents": ["browse_preprints"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "browse_top", "intent_type": "browse_preprints", "payload": {"action": "BROWSE", "k": 2}, "outcomes": [{"prob": 1.0, "payoff": 1.0}]}
                    ],
                },
                "strategy": {"op": "preset.expected_utility_logit@1", "choice": "argmax"},
            },
            "vote_accept_rigor": {
                "decision_id": "vote_accept_rigor",
                "roles": ["area_chair"],
                "cognitive_mode": "declarative_algebra",
                "allowed_intents": ["review_ballot"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "accept_spotlight",
                            "intent_type": "review_ballot",
                            "payload": {"proposal_id": "best_paper_ms_rigor_01", "choice": "YES"},
                            "outcomes": [{"prob": 1.0, "payoff": 8.0}],
                        },
                        {
                            "action_id": "reject_spotlight",
                            "intent_type": "review_ballot",
                            "payload": {"proposal_id": "best_paper_ms_rigor_01", "choice": "NO"},
                            "outcomes": [{"prob": 1.0, "payoff": 2.0}],
                        },
                    ],
                },
                "strategy": {"op": "preset.expected_utility_logit@1", "choice": "argmax"},
            },
        },
        "institutions": {
            "preprint_ranking": {
                "institution_id": "preprint_ranking",
                "version": 1,
                "order": 1,
                "kernel": "std.rank.feed_exposure@1",
                "intent_types": ["browse_preprints"],
                "resource_scope": [],
                "params": {
                    "default_k": 2,
                    "w_quality": 4500,
                    "w_engagement": 4000,
                    "w_tag": 1000,
                    "w_explore": 500,
                },
            },
            "program_committee_vote": {
                "institution_id": "program_committee_vote",
                "version": 1,
                "order": 2,
                "kernel": "std.vote.collective@1",
                "intent_types": ["review_ballot"],
                "resource_scope": [],
                "params": {
                    "proposal_id": "best_paper_ms_rigor_01",
                    "eligible_voters": [f"ac_{i:04d}" for i in range(6)],
                    "quorum_bp": 6000,
                    "threshold_bp": 5000,
                    "threshold_operator": "gt",
                },
            },
        },
    }


def _spec_04_oss_governance_rfc_voting() -> dict[str, Any]:
    """Zero-Asset #4: Open-source community governance & maintainer RFC voting (resources: [], K7)."""
    return {
        "ir_version": "1.3",
        "metadata": {
            "world_id": "d04_oss_governance_rfc",
            "title": "Open-Source Community Governance & Maintainer RFC Voting",
            "domain": "G",
            "root_seed": 202614,
            "determinism_level": "R2_SEEDED_REEXEC",
        },
        "population": {
            "mode": "exact_quota_stratified",
            "total_agents": 15,
            "roles": {
                "core_maintainer": {"role_id": "core_maintainer", "name": "Core Maintainer", "quota": 9},
                "conservative_reviewer": {"role_id": "conservative_reviewer", "name": "Conservative Reviewer", "quota": 4},
                "lurker_committer": {"role_id": "lurker_committer", "name": "Abstaining Committer", "quota": 2},
            },
            "strata": [
                {"name": "core", "role": "core_maintainer", "prefix": "core", "weight": 9, "attributes": {"stance": "pro"}},
                {"name": "cons", "role": "conservative_reviewer", "prefix": "cons", "weight": 4, "attributes": {"stance": "con"}},
                {"name": "lurk", "role": "lurker_committer", "prefix": "lurk", "weight": 2, "attributes": {"stance": "abstain"}},
            ],
        },
        "resources": [],
        "public_state": {"rfc_id": "rfc_0042_strict_typing", "status": "OPEN"},
        "clock": {"unit": "week", "total_ticks": 3, "max_microsteps": 16},
        "intents": {
            "rfc_ballot": {"intent_type": "rfc_ballot", "allowed_roles": ["core_maintainer", "conservative_reviewer", "lurker_committer"]},
        },
        "decisions": {
            "vote_yes": {
                "decision_id": "vote_yes",
                "role": "core_maintainer",
                "cognitive_mode": "declarative_algebra",
                "allowed_intents": ["rfc_ballot"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "yes", "intent_type": "rfc_ballot", "payload": {"proposal_id": "rfc_0042", "choice": "YES"}, "outcomes": [{"prob": 1.0, "payoff": 10.0}]},
                        {"action_id": "no", "intent_type": "rfc_ballot", "payload": {"proposal_id": "rfc_0042", "choice": "NO"}, "outcomes": [{"prob": 1.0, "payoff": 1.0}]},
                    ],
                },
                "strategy": {"op": "preset.expected_utility_logit@1", "choice": "argmax"},
            },
            "vote_no": {
                "decision_id": "vote_no",
                "role": "conservative_reviewer",
                "cognitive_mode": "declarative_algebra",
                "allowed_intents": ["rfc_ballot"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "no", "intent_type": "rfc_ballot", "payload": {"proposal_id": "rfc_0042", "choice": "NO"}, "outcomes": [{"prob": 1.0, "payoff": 10.0}]},
                        {"action_id": "yes", "intent_type": "rfc_ballot", "payload": {"proposal_id": "rfc_0042", "choice": "YES"}, "outcomes": [{"prob": 1.0, "payoff": 1.0}]},
                    ],
                },
                "strategy": {"op": "preset.expected_utility_logit@1", "choice": "argmax"},
            },
            "vote_abstain": {
                "decision_id": "vote_abstain",
                "role": "lurker_committer",
                "cognitive_mode": "declarative_algebra",
                "allowed_intents": ["rfc_ballot"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "abstain", "intent_type": "rfc_ballot", "payload": {"proposal_id": "rfc_0042", "choice": "ABSTAIN"}, "outcomes": [{"prob": 1.0, "payoff": 1.0}]},
                    ],
                },
                "strategy": {"op": "preset.expected_utility_logit@1", "choice": "argmax"},
            },
        },
        "institutions": {
            "rfc_council": {
                "institution_id": "rfc_council",
                "version": 1,
                "kernel": "std.vote.collective@1",
                "intent_types": ["rfc_ballot"],
                "resource_scope": [],
                "params": {
                    "proposal_id": "rfc_0042",
                    "quorum_bp": 6000,
                    "threshold_bp": 6000,
                    "threshold_operator": "ge",
                    "abstention_mode": "exclude_from_denom",
                    "tie_rule": "reject",
                },
            }
        },
    }


def _spec_05_urban_flood_evacuation() -> dict[str, Any]:
    """Zero-Asset (No-Money) #5: Urban flood emergency evacuation & shelter routing (K2 capacity ONLY)."""
    return {
        "ir_version": "1.3",
        "metadata": {
            "world_id": "d05_urban_flood_evacuation",
            "title": "Urban Flood Emergency Evacuation & Shelter Routing",
            "domain": "I",
            "root_seed": 202615,
            "determinism_level": "R2_SEEDED_REEXEC",
        },
        "population": {
            "mode": "exact_quota_stratified",
            "total_agents": 30,
            "roles": {
                "elderly_lowland": {"role_id": "elderly_lowland", "name": "Elderly Lowland Resident", "quota": 10},
                "general_resident": {"role_id": "general_resident", "name": "General Resident", "quota": 20},
            },
            "strata": [
                {"name": "elderly", "role": "elderly_lowland", "prefix": "eld", "weight": 10, "attributes": {"vulnerability": 95}},
                {"name": "general", "role": "general_resident", "prefix": "gen", "weight": 20, "attributes": {"vulnerability": 45}},
            ],
        },
        "resources": {
            "shelter_spots": {
                "name": "shelter_spots",
                "asset": "spot",
                "kind": "CAPACITATED",
                "unit": "spot",
                "capacity": 12,
                "reset_each_tick": True,
                "description": "Physical emergency shelter cots (ZERO money/cash!).",
            }
        },
        "public_state": {"flood_level_cm": 85, "emergency_stage": "ORANGE"},
        "clock": {"unit": "hour", "total_ticks": 4, "max_microsteps": 16},
        "intents": {
            "request_shelter": {"intent_type": "request_shelter", "allowed_roles": ["elderly_lowland", "general_resident"]},
        },
        "decisions": {
            "elderly_seek": {
                "decision_id": "elderly_seek",
                "role": "elderly_lowland",
                "cognitive_mode": "declarative_algebra",
                "allowed_intents": ["request_shelter"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [{"action_id": "evacuate", "intent_type": "request_shelter", "payload": {"qty": 1, "vulnerability": 95}, "outcomes": [{"prob": 1.0, "payoff": 1.0}]}],
                },
                "strategy": {"op": "preset.expected_utility_logit@1", "choice": "argmax"},
            },
            "general_seek": {
                "decision_id": "general_seek",
                "role": "general_resident",
                "cognitive_mode": "declarative_algebra",
                "allowed_intents": ["request_shelter"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [{"action_id": "evacuate", "intent_type": "request_shelter", "payload": {"qty": 1, "vulnerability": 45}, "outcomes": [{"prob": 1.0, "payoff": 1.0}]}],
                },
                "strategy": {"op": "preset.expected_utility_logit@1", "choice": "argmax"},
            },
        },
        "institutions": {
            "shelter_routing": {
                "institution_id": "shelter_routing",
                "version": 1,
                "kernel": "std.allocate.capacity@1",
                "intent_types": ["request_shelter"],
                "resource_scope": ["shelter_spots"],
                "params": {
                    "resource_id": "shelter_spots",
                    "capacity": 12,
                    "method": "priority_score",
                    "score_field": "vulnerability",
                    "allow_partial": False,
                    "collect_fee": False,
                },
            }
        },
        "events": [
            {
                "event_id": "red_alert_escalation",
                "kind": "emit",
                "topic": "public_patch",
                "tick": 2,
                "payload": {"public_state": {"flood_level_cm": 140, "emergency_stage": "RED"}},
            }
        ],
    }


def _spec_06_graduate_advisor_matching() -> dict[str, Any]:
    """Zero-Asset #6: Graduate advisor-student Gale-Shapley stable matching (resources: {}, K5)."""
    advisors = [f"adv_{i:04d}" for i in range(4)]
    students = [f"gs_{i:04d}" for i in range(8)]
    return {
        "ir_version": "1.3",
        "metadata": {
            "world_id": "d06_graduate_advisor_matching",
            "title": "Graduate Advisor-Student Stable Matching",
            "domain": "I",
            "root_seed": 202616,
            "determinism_level": "R2_SEEDED_REEXEC",
        },
        "population": {
            "mode": "exact_quota_stratified",
            "total_agents": 12,
            "roles": {
                "grad_student": {"role_id": "grad_student", "name": "Graduate Student", "quota": 8},
                "advisor": {"role_id": "advisor", "name": "Faculty Advisor", "quota": 4, "is_hub": True},
            },
            "strata": [
                {"name": "students", "role": "grad_student", "prefix": "gs", "weight": 8, "attributes": {"side": "PROPOSER"}},
                {"name": "advisors", "role": "advisor", "prefix": "adv", "weight": 4, "attributes": {"side": "RECEIVER", "quota": 2}},
            ],
        },
        "resources": {},
        "public_state": {"cohort": "2026_fall", "matching_rule": "deferred_acceptance"},
        "clock": {"unit": "round", "total_ticks": 3, "max_microsteps": 16},
        "intents": {
            "advisor_pref": {"intent_type": "advisor_pref", "allowed_roles": ["grad_student", "advisor"]},
        },
        "decisions": {
            "student_rank": {
                "decision_id": "student_rank",
                "role": "grad_student",
                "cognitive_mode": "declarative_algebra",
                "allowed_intents": ["advisor_pref"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "submit_adv_list",
                            "intent_type": "advisor_pref",
                            "payload": {"side": "PROPOSER", "preferences": advisors},
                            "outcomes": [{"prob": 1.0, "payoff": 1.0}],
                        }
                    ],
                },
                "strategy": {"op": "preset.expected_utility_logit@1", "choice": "argmax"},
            },
            "advisor_rank": {
                "decision_id": "advisor_rank",
                "role": "advisor",
                "cognitive_mode": "declarative_algebra",
                "allowed_intents": ["advisor_pref"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "submit_stu_list",
                            "intent_type": "advisor_pref",
                            "payload": {"side": "RECEIVER", "capacity": 2, "preferences": students},
                            "outcomes": [{"prob": 1.0, "payoff": 1.0}],
                        }
                    ],
                },
                "strategy": {"op": "preset.expected_utility_logit@1", "choice": "argmax"},
            },
        },
        "institutions": {
            "dept_matching_office": {
                "institution_id": "dept_matching_office",
                "version": 1,
                "kernel": "std.match.bilateral@1",
                "intent_types": ["advisor_pref"],
                "resource_scope": [],
                "params": {
                    "market_id": "grad_advisor_2026",
                    "method": "deferred_acceptance",
                    "settle_contracts": False,
                },
            }
        },
    }


def _spec_10_gig_delivery_rider_dispatch(*, commission_bp: int = 1500) -> dict[str, Any]:
    """Economic #10: Gig delivery rider dispatch & surge-fairness boycott (B5 Fairness + K5 + cash)."""
    platforms = ["plat_0000", "plat_0001"]
    riders = [f"rider_{i:04d}" for i in range(12)]
    gross_fare = 2000  # 20.00 CNY in cents
    net_payout = gross_fare * (10000 - commission_bp) // 10000
    fair_payoff = 10.0 if commission_bp <= 2000 else -12.0
    return {
        "ir_version": "1.3",
        "metadata": {
            "world_id": "d10_gig_delivery_rider_dispatch",
            "title": "Gig Delivery Rider Dispatch & Surge-Fairness Boycott",
            "domain": "A",
            "root_seed": 202620,
            "determinism_level": "R2_SEEDED_REEXEC",
            "fixed_point_scale": {"cash": 2},
            "system_accounts": ["@treasury", "@escrow", "@sink"],
        },
        "types": {
            "cash": {"name": "cash", "kind": "fixed", "unit": "CNY_cent", "scale": 2, "min_value": 0},
        },
        "population": {
            "mode": "exact_quota_stratified",
            "total_agents": 14,
            "roles": {
                "rider": {"role_id": "rider", "name": "Delivery Rider", "quota": 12, "initial_balances": {"cash": 50000}},
                "platform": {"role_id": "platform", "name": "Delivery Platform", "quota": 2, "is_hub": True, "initial_balances": {"cash": 500000}},
            },
            "strata": [
                {"name": "rider_stratum", "role": "rider", "prefix": "rider", "weight": 12, "attributes": {"side": "PROPOSER", "fairness_threshold_bp": 7500}, "ledgers": {"cash": 50000}},
                {"name": "platform_stratum", "role": "platform", "prefix": "plat", "weight": 2, "attributes": {"side": "RECEIVER", "capacity": 5}, "ledgers": {"cash": 500000}},
            ],
        },
        "resources": {
            "cash": {
                "name": "cash",
                "asset": "cash",
                "kind": "CONSERVED",
                "unit": "CNY_cent",
                "scale": 2,
                "allow_negative": False,
                "initial_balances": {"@treasury": 0},
            }
        },
        "public_state": {"commission_bp": commission_bp, "gross_fare_cent": gross_fare, "net_payout_cent": net_payout},
        "clock": {"unit": "shift", "total_ticks": 4, "max_microsteps": 16},
        "intents": {
            "dispatch_pref": {"intent_type": "dispatch_pref", "allowed_roles": ["rider", "platform"]},
        },
        "decisions": {
            "rider_accept_or_boycott": {
                "decision_id": "rider_accept_or_boycott",
                "role": "rider",
                "cognitive_mode": "declarative_algebra",
                "allowed_intents": ["dispatch_pref"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "accept_surge",
                            "intent_type": "dispatch_pref",
                            "payload": {"side": "PROPOSER", "preferences": platforms},
                            "features": {"self_payoff": fair_payoff, "other_payoff": 10.0, "intent_sign": 1.0},
                        },
                        {
                            "action_id": "boycott_shift",
                            "intent_type": "dispatch_pref",
                            "payload": {"side": "PROPOSER", "preferences": []},
                            "features": {"self_payoff": 0.0, "other_payoff": 0.0, "intent_sign": 0.0},
                        },
                    ],
                },
                "strategy": {
                    "op": "preset.fairness_reciprocity@1",
                    "alpha": 0.85,
                    "beta": 0.35,
                    "own_payoff_feature": "self_payoff",
                    "peer_payoff_feature": "other_payoff",
                    "choice": "argmax",
                },
            },
            "platform_dispatch": {
                "decision_id": "platform_dispatch",
                "role": "platform",
                "cognitive_mode": "declarative_algebra",
                "allowed_intents": ["dispatch_pref"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {
                            "action_id": "offer_route",
                            "intent_type": "dispatch_pref",
                            "payload": {"side": "RECEIVER", "capacity": 5, "wage": net_payout, "preferences": riders},
                            "outcomes": [{"prob": 1.0, "payoff": 1.0}],
                        }
                    ],
                },
                "strategy": {"op": "preset.expected_utility_logit@1", "choice": "argmax"},
            },
        },
        "institutions": {
            "dispatch_clearing": {
                "institution_id": "dispatch_clearing",
                "version": 1,
                "kernel": "std.match.bilateral@1",
                "intent_types": ["dispatch_pref"],
                "resource_scope": ["cash"],
                "params": {
                    "market_id": "gig_dispatch",
                    "method": "deferred_acceptance",
                    "cash_asset": "cash",
                    "settle_contracts": True,
                    "payer_side": "RECEIVER",
                },
            }
        },
        "settlement": {"mode": "double_entry_strict", "clearing_order": ["dispatch_clearing"], "atomic": True, "fail_on_invariant_violation": True},
    }


# ---------------------------------------------------------------------------
# 10-Domain Stress Tests
# ---------------------------------------------------------------------------


def test_domain_01_campus_rumor_trust_erosion_zero_asset() -> None:
    _, res = _assert_theorem1_and_zero_violations(_spec_01_campus_rumor_trust_erosion(), ticks=5, expect_zero_ledger=True)
    believers = sum(1 for a in res.final_snapshot.agent_attrs.values() if a.get("rumor_believed"))
    assert believers > 4, f"Expected rumor to spread beyond 4 initial seeds, got {believers}"
    assert res.final_snapshot.public_state["debunk_posted"] is True
    assert res.metrics_history[-1]["active_agents"] == 28

    # Also verify Sequential(K8, K11) combinator with resource_scope: [] runs cleanly!
    _, res_seq = _assert_theorem1_and_zero_violations(
        _spec_01_campus_rumor_trust_erosion(use_sequential_combinator=True),
        ticks=4,
        expect_zero_ledger=True,
    )
    seq_believers = sum(1 for a in res_seq.final_snapshot.agent_attrs.values() if a.get("rumor_believed"))
    assert seq_believers > 4


def test_domain_02_epidemic_npi_resources_omitted() -> None:
    spec = _spec_02_epidemic_npi_vaccine_hesitancy()
    assert "resources" not in spec
    _, res = _assert_theorem1_and_zero_violations(spec, ticks=6, expect_zero_ledger=True)
    adopters = sum(1 for a in res.final_snapshot.agent_attrs.values() if a.get("npi_adopted"))
    assert adopters > 6, f"Expected NPI adoption to spread past 6 early adopters, got {adopters}"
    assert res.final_snapshot.public_state["cdc_alert_level"] == 3
    assert res.final_snapshot.public_state["vaccine_guidance_active"] is True


def test_domain_03_academic_peer_review_bandwagon_zero_asset() -> None:
    _, res = _assert_theorem1_and_zero_violations(_spec_03_academic_peer_review_bandwagon(), ticks=4, expect_zero_ledger=True)
    assert res.facts_count > 0
    vote_facts = _fact_list(res, "governance.vote.tallied")
    assert len(vote_facts) >= 1, f"Expected K7 vote facts, saw schemas: {[f.schema for f in res.facts]}"
    assert any(f.payload.get("passed") is True for f in vote_facts)
    rank_facts = _fact_list(res, "feed.ranking.exposures")
    assert len(rank_facts) >= 1


def test_domain_04_oss_governance_rfc_voting_empty_list_resources() -> None:
    spec = _spec_04_oss_governance_rfc_voting()
    assert spec["resources"] == []
    _, res = _assert_theorem1_and_zero_violations(spec, ticks=3, expect_zero_ledger=True)
    vote_facts = _fact_list(res, "governance.vote.tallied")
    assert len(vote_facts) == 3
    last_vote = vote_facts[-1].payload
    # 9 YES, 4 NO, 2 ABSTAIN (excluded from denom -> 9/13 = 69.2% >= 60%)
    assert last_vote.get("passed") is True
    assert last_vote.get("quorum_met") is True


def test_domain_05_urban_flood_evacuation_no_money() -> None:
    spec = _spec_05_urban_flood_evacuation()
    assert "cash" not in spec["resources"]
    _, res = _assert_theorem1_and_zero_violations(spec, ticks=4, expect_zero_ledger=False)
    assert "cash" not in res.final_snapshot.ledger_balances
    assert res.metrics_history[-1]["filled_qty_total"] == 12
    assert res.metrics_history[-1]["outcomes_total"] == 30
    assert res.final_snapshot.public_state["remaining_capacity:shelter_spots"] == 0
    assert res.final_snapshot.public_state["emergency_stage"] == "RED"


def test_domain_06_graduate_advisor_matching_zero_asset() -> None:
    _, res = _assert_theorem1_and_zero_violations(_spec_06_graduate_advisor_matching(), ticks=3, expect_zero_ledger=True)
    match_facts = _fact_list(res, "matching.bilateral.resolved")
    assert len(match_facts) >= 1
    last_match = match_facts[-1].payload
    assert last_match.get("blocking_pairs") == 0
    assert last_match.get("matched_pairs") == 8


def test_domain_07_hybrid_medical_insurance_triage() -> None:
    spec = load_benchmark_spec("medical_insurance_reform.societyir.json")
    _, res = _assert_theorem1_and_zero_violations(spec, ticks=6)
    assert res.metrics_history[-1]["filled_qty_total"] > 0


def test_domain_08_hybrid_xiaohongshu_media_feed() -> None:
    spec = load_benchmark_spec("xiaohongshu_media_feed.societyir.json")
    _, res = _assert_theorem1_and_zero_violations(spec, ticks=5)
    assert res.facts_count > 0


def test_domain_09_economic_wonderecon_macroeconomy() -> None:
    spec = load_benchmark_spec("wonderecon_macroeconomy.societyir.json")
    _, res = _assert_theorem1_and_zero_violations(spec, ticks=5)
    assert res.facts_count > 0
    assert res.metrics_history[0]["ledger_total_cash"] == res.metrics_history[-1]["ledger_total_cash"]


def test_domain_10_economic_gig_rider_dispatch_and_boycott() -> None:
    # Fair commission (15%): riders accept and receive conserved cash payouts
    _, res_fair = _assert_theorem1_and_zero_violations(_spec_10_gig_delivery_rider_dispatch(commission_bp=1500), ticks=4)
    initial_total = 12 * 50000 + 2 * 500000
    assert sum(res_fair.final_snapshot.ledger_balances["cash"].values()) == initial_total
    rider_fair_total = sum(v for k, v in res_fair.final_snapshot.ledger_balances["cash"].items() if k.startswith("rider_"))
    assert rider_fair_total > 12 * 50000

    # Unfair commission (45%): B5 Fairness/Reciprocity triggers rider boycott -> zero earnings transfer!
    _, res_boycott = _assert_theorem1_and_zero_violations(_spec_10_gig_delivery_rider_dispatch(commission_bp=4500), ticks=4)
    assert sum(res_boycott.final_snapshot.ledger_balances["cash"].values()) == initial_total
    rider_boycott_total = sum(v for k, v in res_boycott.final_snapshot.ledger_balances["cash"].items() if k.startswith("rider_"))
    assert rider_boycott_total == 12 * 50000


# ---------------------------------------------------------------------------
# Schema v1.3, Progressive 5-Step Catalog & Zero-Asset NL Compiler Gates
# ---------------------------------------------------------------------------


def test_schema_v13_still_rejects_missing_core_required_keys() -> None:
    spec = _spec_02_epidemic_npi_vaccine_hesitancy()
    del spec["institutions"]
    with pytest.raises(CompileError):
        compile_world(spec)


def test_standard_steps_5_step_progressive_catalog() -> None:
    assert CATALOG_VERSION == "1.3"
    cat_backend = json.loads(SCHEMA_BACKEND_PATH.read_text(encoding="utf-8"))
    cat_ui = json.loads(SCHEMA_UI_PATH.read_text(encoding="utf-8"))
    assert cat_backend == cat_ui
    assert cat_backend["version"] == "1.3"

    steps = cat_backend["standard_steps"]
    assert [s["step_id"] for s in steps] == [
        "step_1_world",
        "step_2_persondb",
        "step_3_social",
        "step_4_mechanisms",
        "step_5_shocks",
    ]
    # Check progressive unfolds_after chain and no mode toggles
    assert steps[0]["unfolds_after"] is None
    for prev, cur in zip(steps, steps[1:]):
        assert cur["unfolds_after"] == prev["step_id"]

    # Check step 4 enable_resources conditional visibility & defaults
    step4_fields = {f["key"]: f for f in steps[3]["fields"]}
    assert step4_fields["enable_resources"]["default"] is False
    assert step4_fields["enable_resources"]["default_by_mechanism"]["K3+K12+K13"] is True
    assert step4_fields["enable_resources"]["default_by_mechanism"]["K8"] is False
    assert step4_fields["resources"]["visible_when"] == {"field": "enable_resources", "equals": True}
    assert step4_fields["resources"]["required"] is False

    # Every field must declare explicit required bool and bilingual labels
    for s in steps:
        for f in s["fields"]:
            assert isinstance(f["required"], bool)
            assert f["label_zh"] and f["label_en"]

    # Form materializer honors enable_resources=False without forcing cash
    mat = materialize_world_from_form({"enable_resources": False, "metadata.title": "Zero Asset Form"})
    assert mat["ir_version"] == "1.3"
    assert "resources" not in mat


@pytest.mark.parametrize(
    "prompt,expected_domain",
    [
        ("模拟30名学生在校园谣言传播与信任流失中的反应，持续6天", "campus_rumor"),
        ("Simulate 40 residents facing epidemic vaccine hesitancy and NPI adoption for 6 days", "epidemic_npi"),
        ("模拟学术同行评审中的论文热点跟风与专家投票，共4轮", "academic_review"),
        ("Simulate open-source community governance maintainer RFC voting for 3 weeks", "oss_governance"),
        ("模拟城市暴雨洪水应急疏散与避难所容量分配，共4小时", "flood_evacuation"),
        ("模拟研究生与导师双向选择稳定匹配，共3轮", "advisor_matching"),
    ],
)
def test_nl_form_compiler_zero_asset_prompts_never_inject_cash(prompt: str, expected_domain: str) -> None:
    res = compile_nl_to_societyir({"nl_prompt": prompt})
    assert res["ok"] is True and res["valid"] is True
    assert res["domain_archetype"] == expected_domain
    spec = res["world_spec"]
    assert spec["ir_version"] == "1.3"
    assert "cash" not in (spec.get("resources") or {})
    assert "cash" not in json.dumps(spec.get("population") or {}, ensure_ascii=False).lower()

    # Must compile and run cleanly in ReferenceEngine!
    compiled = compile_world(spec)
    sim = ReferenceEngine(compiled).run(ticks=2)
    assert sim.invariant_violations == []


def test_nl_field_resources_zero_asset_keyword() -> None:
    r = translate_nl_field_value("resources", "零资产")
    assert r["ok"] is True and r["parsed_value"] == {}
