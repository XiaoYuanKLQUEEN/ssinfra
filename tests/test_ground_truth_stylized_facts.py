"""Permanent CI Regression Suite: 8 Classic Empirical Ground-Truth Stylized Facts.

Every test runs 100% pure declarative JSON (`policies=None`, ZERO custom Python policies)
with deterministic single-seed execution, strict zero invariant violations, and exact
zero integer ledger conservation drift:
  1. GT-1: Ultimatum Game — Responder Envy Curve & Pending-Credit EWA Proposer Convergence
  2. GT-2: Schelling Segregation Phase Transition (`obs.graph` + K11 `enforce_tolerance_guard`)
  3. GT-3: Public Goods Game — Free-Riding Decay vs Graduated-Sanction Restoration (K1 MPCR)
  4. GT-4: El Farol Bar Self-Organization across 30%/60%/80% Capacities (K2 `all_crowded`)
  5. GT-5: Keynesian p-Beauty Contest (p=2/3) — Round-1 Level-k Spikes & Downward Convergence
  6. GT-6: Financial Market Stylized Facts — K3 Herding Volatility & CPT Disposition Effect
  7. GT-7: Deffuant-Weisbuch Bounded-Confidence Polarization & Centola (2010) Complex Contagion
  8. GT-8: Allingham-Sandmo Tax Compliance Puzzle (Endogenous Audit) & Diamond-Dybvig Bank Run
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from typing import Any

from societyir import ReferenceEngine, compile_world


def _make_world(
    *,
    world_id: str,
    population: dict[str, Any],
    intents: dict[str, Any],
    decisions: dict[str, Any],
    institutions: dict[str, Any],
    resources: dict[str, Any] | None = None,
    public_state: dict[str, Any] | None = None,
    communication: dict[str, Any] | None = None,
    observations: dict[str, Any] | None = None,
    events: list[dict[str, Any]] | None = None,
    root_seed: int = 101,
    total_ticks: int = 10,
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "ir_version": "1.1",
        "metadata": {
            "world_id": world_id,
            "root_seed": root_seed,
            "determinism_level": "R2_SEEDED_REEXEC",
        },
        "types": {
            "cash": {"name": "cash", "kind": "fixed", "unit": "cash", "scale": 2},
            "CNY": {"name": "CNY", "kind": "fixed", "unit": "CNY", "scale": 2},
            "shares": {"name": "shares", "kind": "count", "unit": "shares", "scale": 0},
        },
        "population": population,
        "resources": resources
        if resources is not None
        else {"cash": {"name": "cash", "asset": "cash", "kind": "CONSERVED", "unit": "cash"}},
        "public_state": public_state if public_state is not None else {},
        "clock": {"unit": "tick", "total_ticks": total_ticks, "max_microsteps": 16},
        "intents": intents,
        "decisions": decisions,
        "institutions": institutions,
    }
    if communication is not None:
        spec["communication"] = communication
    if observations is not None:
        spec["observations"] = observations
    if events is not None:
        spec["events"] = events
    return spec


def _run_json(spec: dict[str, Any], ticks: int) -> tuple[ReferenceEngine, Any]:
    compiled = compile_world(spec)
    eng = ReferenceEngine(compiled, policies=None)
    res = eng.run(ticks=ticks)
    assert len(res.invariant_violations) == 0
    return eng, res


def _ordered_ckpts(res: Any) -> list[Any]:
    return [res.checkpoints[t] for t in sorted(res.checkpoints.keys())]


# ===========================================================================
# GT-1: Ultimatum Game — Responder Envy & Pending-Credit EWA Proposer
# ===========================================================================


def test_gt1_ultimatum_pending_credit_ewa_proposer_converges_to_empirical_band() -> None:
    n_pairs = 20
    n_rounds = 14
    pot = 100
    neg_expr = "self.pair_prefix + '_r' + to_str(tick // 2)"

    entities = []
    for i in range(n_pairs):
        pref = f"pair_{i:03d}"
        entities.append(
            {
                "agent_id": f"rp_{i:03d}",
                "role": "proposer",
                "attrs": {"pair_prefix": pref, "partner_id": f"rr_{i:03d}"},
                "balances": {"cash": 0},
            }
        )
        entities.append(
            {
                "agent_id": f"rr_{i:03d}",
                "role": "responder",
                "attrs": {"pair_prefix": pref, "partner_id": f"rp_{i:03d}"},
                "balances": {"cash": 0},
            }
        )

    prop_cands = [
        {
            "action_id": f"offer_{pct}",
            "intent_type": "bargain",
            "payload": {
                "action": "OFFER",
                "negotiation_id": {"expr": neg_expr},
                "responder": {"expr": "self.partner_id"},
                "pot_size": pot,
                "proposer_share": pot - pct,
                "responder_share": pct,
            },
            "features": {"wait_u": 0.0},
        }
        for pct in (10, 20, 30, 40, 50)
    ] + [{"action_id": "wait_odd", "intent_type": "noop", "payload": {}, "features": {"wait_u": 10.0}}]

    spec = _make_world(
        world_id="ci_gt1_ultimatum_ewa",
        population={"mode": "explicit_manifest", "entities": entities},
        resources={
            "cash": {
                "name": "cash",
                "asset": "cash",
                "kind": "CONSERVED",
                "unit": "cash",
                "initial_balances": {"@pot": n_pairs * n_rounds * pot},
            }
        },
        intents={
            "bargain": {"allowed_roles": ["proposer", "responder"]},
            "noop": {"allowed_roles": ["proposer", "responder"]},
        },
        decisions={
            "prop_ewa": {
                "decision_id": "prop_ewa",
                "role": "proposer",
                "allowed_intents": ["bargain", "noop"],
                "action_space": {"generator": "static_list", "candidates": prop_cands},
                "strategy": {
                    "op": "std.combine.regime_switch@1",
                    "branches": [
                        {
                            "name": "propose_even",
                            "guard": "tick % 2 == 0",
                            "strategy": {
                                "op": "std.choice.logit@1",
                                "temperature": 7.5,
                                "input": {
                                    "op": "std.value.consideration_filter@1",
                                    "max_considered": 5,
                                    "salience_expr": "-1000.0 if candidate.action_id == 'wait_odd' else 1.0",
                                    "input": {
                                        "op": "std.value.ewa_attraction@1",
                                        "node_id": "prop_ewa_node",
                                        "memory_node_id": "prop_ewa_node",
                                        "default_attraction": 25.0,
                                    },
                                },
                            },
                        }
                    ],
                    "default": {
                        "name": "wait_odd_tick",
                        "strategy": {
                            "op": "std.choice.argmax@1",
                            "input": {
                                "op": "std.value.additive@1",
                                "terms": [{"feature": "wait_u", "weight": 1.0}],
                            },
                        },
                    },
                },
                "learning": [
                    {
                        "op": "std.learn.ewa@1",
                        "target_node_id": "prop_ewa_node",
                        "credit_mode": "pending_credit",
                        "ignore_actions": ["wait_odd"],
                        "credit_zero_feedback": True,
                        "rho": 0.70,
                        "phi": 0.80,
                        "default_attraction": 25.0,
                        "feedback_mode": "chosen_only",
                        "counterfactual_source": "none",
                        "reward_expr": "settlement['cash'] if 'cash' in settlement else 0.0",
                        "missing_feedback": "zero",
                    }
                ],
                "feedback": {"reward_asset": "cash"},
            },
            "resp_fs": {
                "decision_id": "resp_fs",
                "role": "responder",
                "allowed_intents": ["bargain", "noop"],
                "action_space": {
                    "generator": "static_list",
                    "candidates": [
                        {"action_id": "accept", "intent_type": "bargain", "payload": {"action": "ACCEPT", "negotiation_id": {"expr": neg_expr}}, "features": {"wait_u": 0.0}},
                        {"action_id": "reject", "intent_type": "bargain", "payload": {"action": "REJECT", "negotiation_id": {"expr": neg_expr}}, "features": {"wait_u": 0.0}},
                        {"action_id": "wait_even", "intent_type": "noop", "payload": {}, "features": {"wait_u": 10.0}},
                    ],
                },
                "strategy": {
                    "op": "std.combine.regime_switch@1",
                    "branches": [
                        {
                            "name": "respond_odd",
                            "guard": "tick % 2 == 1",
                            "strategy": {
                                "op": "std.choice.logit@1",
                                "temperature": 6.0,
                                "input": {
                                    "op": "std.value.inequity_aversion@1",
                                    "alpha": 2.2,
                                    "beta": 0.3,
                                    "own_payoff_expr": (
                                        f"public['protocol_states:ult'][{neg_expr}]['outstanding_offer']['responder_share'] "
                                        f"if (candidate.action_id == 'accept' and 'protocol_states:ult' in public and ({neg_expr}) in public['protocol_states:ult']) "
                                        "else (-1000.0 if candidate.action_id == 'wait_even' else 0.0)"
                                    ),
                                    "peer_payoff_expr": (
                                        f"public['protocol_states:ult'][{neg_expr}]['outstanding_offer']['proposer_share'] "
                                        f"if (candidate.action_id == 'accept' and 'protocol_states:ult' in public and ({neg_expr}) in public['protocol_states:ult']) "
                                        "else 0.0"
                                    ),
                                },
                            },
                        }
                    ],
                    "default": {
                        "name": "wait_even_tick",
                        "strategy": {
                            "op": "std.choice.argmax@1",
                            "input": {
                                "op": "std.value.additive@1",
                                "terms": [{"feature": "wait_u", "weight": 1.0}],
                            },
                        },
                    },
                },
            },
        },
        institutions={
            "ult": {
                "institution_id": "ult",
                "kernel": "std.protocol.bargain@1",
                "intent_types": ["bargain"],
                "resource_scope": ["cash"],
                "params": {"institution_id": "ult", "protocol_mode": "ultimatum", "pot_account": "@pot"},
            }
        },
        root_seed=1201,
        total_ticks=n_rounds * 2,
    )
    eng, res = _run_json(spec, ticks=n_rounds * 2)
    assert sum(res.final_snapshot.ledger_balances["cash"].values()) == n_pairs * n_rounds * pot

    offers_by_round: dict[int, list[int]] = defaultdict(list)
    for rec in res.oracle_tape.records:
        if rec.agent_id.startswith("rp_") and rec.logical_time[0] % 2 == 0:
            offers_by_round[rec.logical_time[0] // 2].append(int(rec.action_payload["responder_share"]))
    r0_mean = statistics.mean(offers_by_round[0])
    late_mean = statistics.mean([v for r in range(n_rounds - 4, n_rounds) for v in offers_by_round[r]])

    assert 35.0 <= late_mean <= 55.0
    assert late_mean > r0_mean + 8.0
    p0_states = eng.behavior_memory.states_for("rp_000", "prop_ewa")
    assert "wait_odd" not in p0_states[0].slots.get("attractions", {})


# ===========================================================================
# GT-2: Schelling Segregation Phase Transition
# ===========================================================================


def test_gt2_schelling_segregation_nonlinear_tipping_curve() -> None:
    n_agents = 50
    ticks = 12
    segs: dict[int, float] = {}
    for tau_bp in (2000, 3500, 5000, 6500):
        spec = _make_world(
            world_id=f"ci_gt2_schelling_{tau_bp}",
            population={
                "mode": "exact_quota_stratified",
                "total_agents": n_agents,
                "roles": {
                    "red": {"role_id": "red", "quota": n_agents // 2},
                    "blue": {"role_id": "blue", "quota": n_agents // 2},
                },
                "strata": [
                    {"name": "red", "role": "red", "prefix": "r", "weight": n_agents // 2},
                    {"name": "blue", "role": "blue", "prefix": "b", "weight": n_agents // 2},
                ],
                "default_ledgers": {"cash": 0},
            },
            communication={
                "layers": {
                    "nbhd": {
                        "layer_id": "nbhd",
                        "generator": "sparse_erdos_renyi",
                        "directed": False,
                        "params": {"mean_degree": 5},
                    }
                }
            },
            observations={
                "red": {"include_graph_stats": True, "layers": ["nbhd"]},
                "blue": {"include_graph_stats": True, "layers": ["nbhd"]},
            },
            intents={
                "REWIRE_REQUEST": {"allowed_roles": ["red", "blue"]},
                "stay_put": {"allowed_roles": ["red", "blue"]},
            },
            decisions={
                f"{role}_dec": {
                    "decision_id": f"{role}_dec",
                    "role": role,
                    "allowed_intents": ["REWIRE_REQUEST", "stay_put"],
                    "action_space": {
                        "generator": "static_list",
                        "candidates": [
                            {"action_id": "rewire", "intent_type": "REWIRE_REQUEST", "payload": {}, "features": {"mv": 1.0}},
                            {"action_id": "stay", "intent_type": "stay_put", "payload": {}, "features": {"mv": 0.0}},
                        ],
                    },
                    "strategy": {
                        "op": "std.combine.regime_switch@1",
                        "branches": [
                            {
                                "name": "dissatisfied",
                                "guard": f"obs.graph.nbhd.same_role_neighbor_share_bp < {tau_bp}",
                                "strategy": {
                                    "op": "std.choice.argmax@1",
                                    "input": {"op": "std.value.additive@1", "terms": [{"feature": "mv", "weight": 1.0}]},
                                },
                            }
                        ],
                        "default": {
                            "name": "satisfied",
                            "strategy": {
                                "op": "std.choice.argmax@1",
                                "input": {"op": "std.value.additive@1", "terms": [{"feature": "mv", "weight": -1.0}]},
                            },
                        },
                    },
                }
                for role in ("red", "blue")
            },
            institutions={
                "nbhd_rewire": {
                    "institution_id": "nbhd_rewire",
                    "kernel": "std.network.rewire@1",
                    "intent_types": ["REWIRE_REQUEST"],
                    "resource_scope": [],
                    "params": {
                        "layer_id": "nbhd",
                        "max_degree": 24,
                        "enforce_tolerance_guard": True,
                        "tolerance_bp": tau_bp,
                    },
                }
            },
            root_seed=2101,
            total_ticks=ticks,
        )
        eng, _ = _run_json(spec, ticks=ticks)
        ov = eng.graph_overlay("nbhd")
        assert ov is not None
        edges = ov.edges()
        same = sum(1 for u, v in edges if eng._agent_attrs[u]["role"] == eng._agent_attrs[v]["role"])
        segs[tau_bp] = 10_000.0 * same / len(edges)

    assert segs[2000] < segs[3500] < segs[5000] < segs[6500]
    assert segs[2000] < 6200.0
    assert segs[6500] - segs[2000] > 2000.0


# ===========================================================================
# GT-3: Public Goods Game — Free-Riding Decay vs Sanction Restoration
# ===========================================================================


def test_gt3_public_goods_free_riding_decay_vs_sanction_restoration() -> None:
    n_agents = 30
    ticks = 12
    init_cash = 500
    cands = [
        {
            "action_id": f"c_{c}",
            "intent_type": "contribute",
            "payload": {"contribution": c},
            "features": {"own_payoff": 0.0, "action_kindness": (c - 10.0) * 0.05},
        }
        for c in (0, 5, 10, 15, 20)
    ]

    results: dict[bool, tuple[float, float]] = {}
    for sanction_on in (False, True):
        spec = _make_world(
            world_id=f"ci_gt3_pgg_{sanction_on}",
            population={
                "mode": "exact_quota_stratified",
                "total_agents": n_agents,
                "roles": {"citizen": {"role_id": "citizen", "quota": n_agents}},
                "strata": [{"name": "citizen", "role": "citizen", "prefix": "c", "weight": n_agents}],
                "default_ledgers": {"cash": init_cash},
            },
            resources={
                "cash": {
                    "name": "cash",
                    "asset": "cash",
                    "kind": "CONSERVED",
                    "unit": "cash",
                    "initial_balances": {"@pool": 0, "@treasury": 0, "@external_source": 0},
                }
            },
            intents={"contribute": {"allowed_roles": ["citizen"]}},
            decisions={
                "pgg_dec": {
                    "decision_id": "pgg_dec",
                    "role": "citizen",
                    "allowed_intents": ["contribute"],
                    "action_space": {"generator": "static_list", "candidates": cands},
                    "strategy": {
                        "op": "std.choice.logit@1",
                        "temperature": 2.2,
                        "input": {
                            "op": "std.combine.utility_blend@1",
                            "components": [
                                {
                                    "weight": 0.75,
                                    "strategy": {
                                        "op": "std.value.ewa_attraction@1",
                                        "node_id": "pgg_ewa",
                                        "memory_node_id": "pgg_ewa",
                                        "default_attraction": 10.0,
                                    },
                                },
                                {
                                    "weight": 0.25,
                                    "strategy": {
                                        "op": "std.value.reciprocity@1",
                                        "reciprocity_weight": 22.0,
                                        "reference_kindness": 0.5,
                                        "peer_coop_rate_expr": (
                                            "public.pgg_coop_rate_bp * 0.0001 "
                                            "if 'pgg_coop_rate_bp' in public else 0.5"
                                        ),
                                        "own_payoff_feature": "own_payoff",
                                        "action_kindness_feature": "action_kindness",
                                    },
                                },
                            ],
                        },
                    },
                    "learning": [
                        {
                            "op": "std.learn.ewa@1",
                            "target_node_id": "pgg_ewa",
                            "rho": 0.50,
                            "phi": 0.70,
                            "default_attraction": 10.0,
                            "feedback_mode": "chosen_only",
                            "counterfactual_source": "none",
                            "reward_asset": "cash",
                        }
                    ],
                    "feedback": {"reward_asset": "cash"},
                }
            },
            institutions={
                "pgg": {
                    "institution_id": "pgg",
                    "kernel": "std.formula_budgeted@1",
                    "intent_types": ["contribute"],
                    "resource_scope": ["cash"],
                    "params": {
                        "mode": "public_goods_mpcr",
                        "asset": "cash",
                        "mpcr_multiplier_bp": 20_000,
                        "max_contribution": 20,
                        "coop_threshold": 10,
                        "sanction_enabled": sanction_on,
                        "min_contrib_threshold": 15,
                        "base_fine": 16,
                        "fine_per_unit": 3,
                        "monitor_prob_bp": 9500,
                    },
                }
            },
            root_seed=3101,
            total_ticks=ticks,
        )
        _, res = _run_json(spec, ticks=ticks)
        assert sum(res.final_snapshot.ledger_balances["cash"].values()) == n_agents * init_cash
        assert res.final_snapshot.ledger_balances["cash"].get("@pool", 0) == 0

        by_t: dict[int, list[int]] = defaultdict(list)
        for rec in res.oracle_tape.records:
            by_t[rec.logical_time[0]].append(int(rec.action_payload["contribution"]))
        early = statistics.mean([statistics.mean(by_t[t]) for t in (0, 1)])
        late = statistics.mean([statistics.mean(by_t[t]) for t in range(ticks - 3, ticks)])
        results[sanction_on] = (early, late)

    ns_early, ns_late = results[False]
    _, ws_late = results[True]
    assert ns_late < ns_early - 2.0
    assert ws_late > ns_late + 6.0


# ===========================================================================
# GT-4: El Farol Bar Self-Organization (30% / 60% / 80%)
# ===========================================================================


def test_gt4_el_farol_self_organization_tracks_capacity() -> None:
    n_agents = 50
    ticks = 20
    means: dict[int, float] = {}
    for cap in (15, 30, 40):
        spec = _make_world(
            world_id=f"ci_gt4_elfarol_{cap}",
            population={
                "mode": "exact_quota_stratified",
                "total_agents": n_agents,
                "roles": {"patron": {"role_id": "patron", "quota": n_agents}},
                "strata": [{"name": "patron", "role": "patron", "prefix": "p", "weight": n_agents}],
                "default_ledgers": {"cash": 0},
            },
            intents={"attend": {"allowed_roles": ["patron"]}, "stay_home": {"allowed_roles": ["patron"]}},
            decisions={
                "bar_dec": {
                    "decision_id": "bar_dec",
                    "role": "patron",
                    "allowed_intents": ["attend", "stay_home"],
                    "action_space": {
                        "generator": "static_list",
                        "candidates": [
                            {"action_id": "go", "intent_type": "attend", "payload": {"qty": 1}},
                            {"action_id": "stay", "intent_type": "stay_home", "payload": {}},
                        ],
                    },
                    "strategy": {
                        "op": "std.choice.logit@1",
                        "temperature": 25.0,
                        "input": {
                            "op": "std.value.ewa_attraction@1",
                            "node_id": "bar_ewa",
                            "memory_node_id": "bar_ewa",
                            "default_attraction": 0.0,
                        },
                    },
                    "learning": [
                        {
                            "op": "std.learn.ewa@1",
                            "target_node_id": "bar_ewa",
                            "rho": 0.75,
                            "phi": 0.85,
                            "default_attraction": 0.0,
                            "feedback_mode": "chosen_only",
                            "counterfactual_source": "none",
                            "reward_expr": (
                                "(100.0 if (not public['crowded:bar']) else -100.0) "
                                "if selected_action_id == 'go' else 0.0"
                            ),
                        }
                    ],
                }
            },
            institutions={
                "bar": {
                    "institution_id": "bar",
                    "kernel": "std.allocate.capacity@1",
                    "intent_types": ["attend"],
                    "resource_scope": [],
                    "params": {"resource_id": "bar", "capacity": cap, "congestion_mode": "all_crowded"},
                }
            },
            root_seed=4101,
            total_ticks=ticks,
        )
        _, res = _run_json(spec, ticks=ticks)
        demands = [float(ck.public_state["total_demand:bar"]) for ck in _ordered_ckpts(res)]
        conv_mean = statistics.mean(demands[4:])
        means[cap] = conv_mean
        assert abs(conv_mean - cap) <= 5.0

    assert means[15] < means[30] < means[40]


# ===========================================================================
# GT-5: Keynesian p-Beauty Contest (p=2/3)
# ===========================================================================


def test_gt5_keynesian_beauty_contest_spikes_and_convergence() -> None:
    role_specs = [("L0", 6, 0), ("L1", 14, 1), ("L2", 14, 2), ("L3", 6, 3)]
    n_agents = sum(q for _, q, _ in role_specs)
    ticks = 8
    cands = [
        {
            "action_id": f"g_{v}",
            "intent_type": "guess",
            "payload": {"guess": v},
            "features": {"guess_val": float(v)},
            "meta": {"grid_value": float(v)},
        }
        for v in range(0, 101, 2)
    ]

    decisions = {}
    for rname, _, lvl in role_specs:
        decisions[f"dec_{rname}"] = {
            "decision_id": f"dec_{rname}",
            "role": rname,
            "allowed_intents": ["guess"],
            "action_space": {"generator": "static_list", "candidates": cands},
            "strategy": {
                "op": "std.choice.logit@1",
                "temperature": 0.08 if lvl == 0 else 1.8,
                "input": {
                    "op": "std.reasoning.level_k@1",
                    "level": lvl,
                    "value_feature": "guess_val",
                    "level_0_mean_expr": "public.contest_mean if 'contest_mean' in public else null",
                    "payoff_expr": "-abs(candidate.guess_val - 0.6667 * opp_mean)",
                    "response_rule": "logit",
                    "response_temperature": 1.2,
                },
            },
        }

    spec = _make_world(
        world_id="ci_gt5_beauty_contest",
        population={
            "mode": "exact_quota_stratified",
            "total_agents": n_agents,
            "roles": {r: {"role_id": r, "quota": q} for r, q, _ in role_specs},
            "strata": [{"name": r, "role": r, "prefix": r.lower(), "weight": q} for r, q, _ in role_specs],
            "default_ledgers": {"cash": 0},
        },
        resources={
            "cash": {
                "name": "cash",
                "asset": "cash",
                "kind": "CONSERVED",
                "unit": "cash",
                "initial_balances": {"@external_source": 0},
            }
        },
        intents={"guess": {"allowed_roles": [r for r, _, _ in role_specs]}},
        decisions=decisions,
        institutions={
            "contest": {
                "institution_id": "contest",
                "kernel": "std.formula_budgeted@1",
                "intent_types": ["guess"],
                "resource_scope": ["cash"],
                "params": {"mode": "aggregate_contest", "multiplier_bp": 6667, "prize_pool": 400, "asset": "cash"},
            }
        },
        root_seed=5101,
        total_ticks=ticks,
    )
    _, res = _run_json(spec, ticks=ticks)
    assert sum(res.final_snapshot.ledger_balances["cash"].values()) == 0
    means = [float(ck.public_state["contest_mean_bp"]) / 100.0 for ck in _ordered_ckpts(res)]
    assert 25.0 <= means[0] <= 39.0
    assert means[-1] < 10.0 and means[-1] < means[0] * 0.40


# ===========================================================================
# GT-6: Financial Market Herding Volatility & CPT Disposition Effect
# ===========================================================================


def test_gt6_financial_market_herding_volatility_and_cpt_disposition() -> None:
    n_agents = 80
    ticks = 20
    news = [
        {"event_id": "n4", "kind": "emit", "tick": 4, "target_phase": 0, "topic": "public_patch", "payload": {"public_state": {"fundamental": 107}}},
        {"event_id": "n9", "kind": "emit", "tick": 9, "target_phase": 0, "topic": "public_patch", "payload": {"public_state": {"fundamental": 94}}},
        {"event_id": "n14", "kind": "emit", "tick": 14, "target_phase": 0, "topic": "public_patch", "payload": {"public_state": {"fundamental": 105}}},
        {"event_id": "n17", "kind": "emit", "tick": 17, "target_phase": 0, "topic": "public_patch", "payload": {"public_state": {"fundamental": 98}}},
    ]

    vols: dict[float, float] = {}
    for w_herd in (0.0, 0.35, 0.70):
        mkt_p = "(public['clearing_price:shares'] if 'clearing_price:shares' in public else 100)"
        ret_bp = "(public['last_return_bp:shares'] if 'last_return_bp:shares' in public else 0)"
        fair = f"(public.fundamental + self.priv_bias + {w_herd} * clamp({ret_bp} * 0.012, -22.0, 22.0))"
        spec = _make_world(
            world_id=f"ci_gt6_mkt_{int(w_herd * 100)}",
            population={
                "mode": "exact_quota_stratified",
                "total_agents": n_agents,
                "roles": {"trader": {"role_id": "trader", "quota": n_agents}},
                "strata": [{"name": "trader", "role": "trader", "prefix": "tr", "weight": n_agents}],
                "attribute_dag": [{"name": "priv_bias", "kind": "normal_int", "mean": 0, "std": 8, "min": -22, "max": 22}],
                "default_ledgers": {"cash": 50_000, "shares": 50},
            },
            resources={
                "cash": {"name": "cash", "asset": "cash", "kind": "CONSERVED", "unit": "cash"},
                "shares": {"name": "shares", "asset": "shares", "kind": "CONSERVED", "unit": "shares"},
            },
            public_state={"fundamental": 100, "p_ref": 100, "clearing_price:shares": 100, "last_return_bp:shares": 0},
            intents={"limit_order": {"allowed_roles": ["trader"]}, "hold": {"allowed_roles": ["trader"]}},
            decisions={
                "trader_dec": {
                    "decision_id": "trader_dec",
                    "role": "trader",
                    "allowed_intents": ["limit_order", "hold"],
                    "action_space": {
                        "generator": "static_list",
                        "candidates": [
                            {"action_id": "buy_agg", "intent_type": "limit_order", "payload": {"side": "BUY", "price": {"expr": f"clamp(round_floor({fair}) + 2, 20, 250)"}, "qty": 3}, "features": {"edge": {"expr": f"(self.priv_bias * 0.8 + ({fair} - {mkt_p}) * 0.15) - 2.0"}}},
                            {"action_id": "buy_mod", "intent_type": "limit_order", "payload": {"side": "BUY", "price": {"expr": f"clamp(round_floor({fair}), 20, 250)"}, "qty": 2}, "features": {"edge": {"expr": f"(self.priv_bias * 0.7 + ({fair} - {mkt_p}) * 0.12) - 0.3"}}},
                            {"action_id": "hold", "intent_type": "hold", "payload": {}, "features": {"edge": 0.0}},
                            {"action_id": "sell_mod", "intent_type": "limit_order", "payload": {"side": "SELL", "price": {"expr": f"clamp(round_floor({fair}), 20, 250)"}, "qty": 2}, "features": {"edge": {"expr": f"(-self.priv_bias * 0.7 + ({mkt_p} - {fair}) * 0.12) - 0.3"}}},
                            {"action_id": "sell_agg", "intent_type": "limit_order", "payload": {"side": "SELL", "price": {"expr": f"clamp(round_floor({fair}) - 2, 20, 250)"}, "qty": 3}, "features": {"edge": {"expr": f"(-self.priv_bias * 0.8 + ({mkt_p} - {fair}) * 0.15) - 2.0"}}},
                        ],
                    },
                    "strategy": {
                        "op": "std.choice.logit@1",
                        "temperature": 2.5,
                        "input": {"op": "std.value.additive@1", "terms": [{"feature": "edge", "weight": 1.0}]},
                    },
                }
            },
            institutions={
                "call_mkt": {
                    "institution_id": "call_mkt",
                    "kernel": "std.auction.uniform_call@1",
                    "intent_types": ["limit_order"],
                    "resource_scope": ["cash", "shares"],
                    "params": {
                        "asset_id": "shares",
                        "cash_asset": "cash",
                        "tick_size": 1,
                        "allocation_policy": "PRO_RATA",
                        "enforce_balances": True,
                        "publish_extended_telemetry": True,
                    },
                }
            },
            events=news,
            root_seed=6101,
            total_ticks=ticks,
        )
        _, res = _run_json(spec, ticks=ticks)
        assert sum(res.final_snapshot.ledger_balances["cash"].values()) == n_agents * 50_000
        assert sum(res.final_snapshot.ledger_balances["shares"].values()) == n_agents * 50
        assert "last_return_bp:shares" in res.final_snapshot.public_state

        prices = [100.0] + [float(ck.public_state["clearing_price:shares"]) for ck in _ordered_ckpts(res)]
        rets = [(prices[i] - prices[i - 1]) / prices[i - 1] for i in range(1, len(prices))]
        vols[w_herd] = statistics.stdev(rets)

    assert vols[0.0] < vols[0.35] < vols[0.70]

    # CPT Disposition Effect check (PGR - PLR > +0.20)
    rates = {}
    for regime, cur_p, up_p, dn_p in (("gain", 120.0, 140.0, 100.0), ("loss", 80.0, 100.0, 60.0)):
        spec_d = _make_world(
            world_id=f"ci_gt6_cpt_{regime}",
            population={
                "mode": "exact_quota_stratified",
                "total_agents": n_agents,
                "roles": {"holder": {"role_id": "holder", "quota": n_agents}},
                "strata": [{"name": "holder", "role": "holder", "prefix": "h", "weight": n_agents, "attributes": {"entry_price": 100.0}}],
                "default_ledgers": {"cash": 10_000, "shares": 10},
            },
            resources={
                "cash": {"name": "cash", "asset": "cash", "kind": "CONSERVED", "unit": "cash"},
                "shares": {"name": "shares", "asset": "shares", "kind": "CONSERVED", "unit": "shares"},
            },
            intents={"limit_order": {"allowed_roles": ["holder"]}, "hold": {"allowed_roles": ["holder"]}},
            decisions={
                "disp_dec": {
                    "decision_id": "disp_dec",
                    "role": "holder",
                    "allowed_intents": ["limit_order", "hold"],
                    "action_space": {
                        "generator": "static_list",
                        "candidates": [
                            {"action_id": "sell_now", "intent_type": "limit_order", "payload": {"side": "SELL", "price": int(cur_p), "qty": 1}, "outcomes": [{"prob": 1.0, "payoff": cur_p}]},
                            {"action_id": "hold_gamble", "intent_type": "hold", "payload": {}, "outcomes": [{"prob": 0.5, "payoff": up_p}, {"prob": 0.5, "payoff": dn_p}]},
                        ],
                    },
                    "strategy": {
                        "op": "preset.prospect_theory@1",
                        "alpha": 0.88,
                        "beta": 0.88,
                        "loss_aversion": 2.25,
                        "gamma_gain": 0.61,
                        "gamma_loss": 0.69,
                        "reference_point_expr": "self.entry_price",
                        "temperature": 4.0,
                    },
                }
            },
            institutions={
                "mkt": {
                    "institution_id": "mkt",
                    "kernel": "std.auction.uniform_call@1",
                    "intent_types": ["limit_order"],
                    "resource_scope": ["cash", "shares"],
                    "params": {"asset_id": "shares", "cash_asset": "cash", "enforce_balances": True},
                }
            },
            root_seed=6601,
            total_ticks=1,
        )
        _, res_d = _run_json(spec_d, ticks=1)
        rates[regime] = sum(1 for r in res_d.oracle_tape.records if r.selected_action_id == "sell_now") / n_agents

    assert rates["gain"] - rates["loss"] > 0.20


# ===========================================================================
# GT-7: Bounded-Confidence Polarization & Centola (2010) Complex Contagion
# ===========================================================================


def test_gt7_bounded_confidence_polarization_and_centola_complex_contagion() -> None:
    n_agents = 60
    # 7A: Opinion Bounded Confidence (eps=1200 -> multi-cluster; eps=4500 -> consensus)
    op_stats = {}
    for eps_bp in (1200, 4500):
        spec_op = _make_world(
            world_id=f"ci_gt7a_op_{eps_bp}",
            population={
                "mode": "exact_quota_stratified",
                "total_agents": n_agents,
                "roles": {"citizen": {"role_id": "citizen", "quota": n_agents}},
                "strata": [{"name": "citizen", "role": "citizen", "prefix": "op", "weight": n_agents}],
                "attribute_dag": [{"name": "opinion_bp", "kind": "uniform_int", "min": 0, "max": 10_000}],
                "default_ledgers": {"cash": 0},
            },
            intents={"discuss": {"allowed_roles": ["citizen"]}},
            decisions={
                "op_dec": {
                    "decision_id": "op_dec",
                    "role": "citizen",
                    "allowed_intents": ["discuss"],
                    "action_space": {"generator": "static_list", "candidates": [{"action_id": "step", "intent_type": "discuss", "payload": {}}]},
                    "strategy": {"op": "std.choice.argmax@1", "input": {"op": "std.value.additive@1", "terms": [{"expr": "1.0", "weight": 1.0}]}},
                }
            },
            institutions={
                "opinion": {
                    "institution_id": "opinion",
                    "kernel": "std.flow.contagion@1",
                    "intent_types": ["discuss"],
                    "resource_scope": [],
                    "params": {"mode": "opinion_bounded_confidence", "interaction_mode": "hk_mean", "epsilon_bp": eps_bp, "mu_bp": 5000},
                }
            },
            root_seed=7101,
            total_ticks=18,
        )
        _, res_op = _run_json(spec_op, ticks=18)
        op_stats[eps_bp] = (
            int(res_op.final_snapshot.public_state["opinion_cluster_count"]),
            int(res_op.final_snapshot.public_state["opinion_std_bp"]),
        )
    assert op_stats[1200][0] >= 2
    assert op_stats[4500][0] == 1
    assert op_stats[1200][1] > op_stats[4500][1] * 5

    # 7B: Centola (2010) Complex Contagion (live K8 graph_views, WS clustered vs ER random)
    adopted = {}
    for name, lcfg in (
        ("ws", {"layer_id": "social", "generator": "watts_strogatz_small_world", "directed": False, "params": {"k": 6, "beta": 0.05}}),
        ("er", {"layer_id": "social", "generator": "sparse_erdos_renyi", "directed": False, "params": {"mean_degree": 6}}),
    ):
        entities = [
            {"agent_id": f"n_{i:04d}", "role": "node", "attrs": {"adopted": i < 2}, "balances": {"cash": 0}}
            for i in range(n_agents)
        ]
        spec_c = _make_world(
            world_id=f"ci_gt7b_{name}",
            population={"mode": "explicit_manifest", "entities": entities},
            communication={"layers": {"social": lcfg}},
            intents={"spread": {"allowed_roles": ["node"]}},
            decisions={
                "node_dec": {
                    "decision_id": "node_dec",
                    "role": "node",
                    "allowed_intents": ["spread"],
                    "action_space": {"generator": "static_list", "candidates": [{"action_id": "step", "intent_type": "spread", "payload": {}}]},
                    "strategy": {"op": "std.choice.argmax@1", "input": {"op": "std.value.additive@1", "terms": [{"expr": "1.0", "weight": 1.0}]}},
                }
            },
            institutions={
                "contagion": {
                    "institution_id": "contagion",
                    "kernel": "std.flow.contagion@1",
                    "intent_types": ["spread"],
                    "resource_scope": [],
                    "params": {"mode": "complex_contagion", "state_field": "adopted", "rule": "ABS_ONLY", "default_abs_thresh": 2, "graph_layer": "social"},
                }
            },
            root_seed=7601,
            total_ticks=15,
        )
        _, res_c = _run_json(spec_c, ticks=15)
        adopted[name] = sum(1 for a in res_c.final_snapshot.agent_attrs.values() if a.get("adopted")) / n_agents

    assert adopted["ws"] > adopted["er"] + 0.40


# ===========================================================================
# GT-8: Allingham-Sandmo Tax Compliance Puzzle & Diamond-Dybvig Bank Run
# ===========================================================================


def test_gt8_tax_compliance_puzzle_and_diamond_dybvig_bank_run() -> None:
    n_tax = 60
    ticks_tax = 6
    comp: dict[tuple[str, int], float] = {}
    audits_eu_low = 0
    for mkey, strat in (
        ("EU", {"op": "preset.expected_utility_logit@1", "utility_fn": "linear", "temperature": 40.0}),
        ("CPT", {"op": "preset.prospect_theory@1", "alpha": 0.88, "beta": 0.88, "loss_aversion": 2.25, "gamma_gain": 0.61, "gamma_loss": 0.69, "reference_point": 0.0, "temperature": 40.0}),
    ):
        for p_bp in (500, 4500):
            p_aud = p_bp / 10_000.0
            spec_t = _make_world(
                world_id=f"ci_gt8a_{mkey}_{p_bp}",
                population={
                    "mode": "exact_quota_stratified",
                    "total_agents": n_tax,
                    "roles": {"taxpayer": {"role_id": "taxpayer", "quota": n_tax}},
                    "strata": [{"name": "tp", "role": "taxpayer", "prefix": "tp", "weight": n_tax, "attributes": {"true_income": 1_000}}],
                    "default_ledgers": {"cash": 15_000},
                },
                resources={"cash": {"name": "cash", "asset": "cash", "kind": "CONSERVED", "unit": "cash", "initial_balances": {"@tax_pool": 0}}},
                intents={"file_tax": {"allowed_roles": ["taxpayer"]}},
                decisions={
                    "tax_dec": {
                        "decision_id": "tax_dec",
                        "role": "taxpayer",
                        "allowed_intents": ["file_tax"],
                        "action_space": {
                            "generator": "static_list",
                            "candidates": [
                                {"action_id": "honest", "intent_type": "file_tax", "payload": {"income": 1_000}, "outcomes": [{"prob": 1.0, "payoff": 0.0}]},
                                {"action_id": "evade", "intent_type": "file_tax", "payload": {"income": 0}, "outcomes": [{"prob": round(1.0 - p_aud, 4), "payoff": 300.0}, {"prob": round(p_aud, 4), "payoff": -1050.0}]},
                            ],
                        },
                        "strategy": strat,
                    }
                },
                institutions={
                    "irs": {
                        "institution_id": "irs",
                        "kernel": "std.formula_budgeted@1",
                        "intent_types": ["file_tax"],
                        "resource_scope": ["cash"],
                        "params": {
                            "mode": "progressive_tax_subsidy",
                            "asset": "cash",
                            "tax_rate_bp": 3000,
                            "redistribution_bp": 0,
                            "audit_prob_bp": p_bp,
                            "penalty_multiplier_bp": 45_000,
                            "tax_pool_account": "@tax_pool",
                        },
                    }
                },
                root_seed=8101,
                total_ticks=ticks_tax,
            )
            _, res_t = _run_json(spec_t, ticks=ticks_tax)
            assert sum(res_t.final_snapshot.ledger_balances["cash"].values()) == n_tax * 15_000
            comp[(mkey, p_bp)] = sum(1 for r in res_t.oracle_tape.records if r.selected_action_id == "honest") / len(res_t.oracle_tape.records)
            if mkey == "EU" and p_bp == 500:
                audits_eu_low = sum(int(ck.public_state.get("tax_audits_caught", 0)) for ck in _ordered_ckpts(res_t))

    assert comp[("CPT", 500)] > comp[("EU", 500)] + 0.30
    assert comp[("EU", 4500)] > comp[("EU", 500)] + 0.50
    assert audits_eu_low > 0

    # 8B: Diamond-Dybvig Bank Run Tipping Point (rr=0.20, 0.55 suspend; rr=0.90 survives)
    n_dep = 40
    dep_amt = 1_000
    susp: dict[float, bool] = {}
    for rr in (0.20, 0.55, 0.90):
        init_res = int(round(n_dep * dep_amt * rr))
        spec_b = _make_world(
            world_id=f"ci_gt8b_bank_{int(rr * 100)}",
            population={
                "mode": "exact_quota_stratified",
                "total_agents": n_dep,
                "roles": {"impatient": {"role_id": "impatient", "quota": 10}, "patient": {"role_id": "patient", "quota": 30}},
                "strata": [
                    {"name": "impatient", "role": "impatient", "prefix": "imp", "weight": 10, "attributes": {"deposit": dep_amt}},
                    {"name": "patient", "role": "patient", "prefix": "pat", "weight": 30, "attributes": {"deposit": dep_amt}},
                ],
                "attribute_dag": [{"name": "panic_bp", "kind": "uniform_int", "min": 2500, "max": 7500}],
                "default_ledgers": {"CNY": 100},
            },
            resources={"bank_reserve": {"name": "bank_reserve", "asset": "CNY", "kind": "CONSERVED", "unit": "CNY", "initial_minor_units": init_res}},
            public_state={"reserve_ratio_bp": int(round(rr * 10_000)), "bank_suspended": False},
            intents={"withdraw": {"allowed_roles": ["impatient", "patient"]}, "hold_deposit": {"allowed_roles": ["impatient", "patient"]}},
            decisions={
                "imp_dec": {
                    "decision_id": "imp_dec",
                    "role": "impatient",
                    "allowed_intents": ["withdraw", "hold_deposit"],
                    "action_space": {
                        "generator": "static_list",
                        "candidates": [
                            {"action_id": "w", "intent_type": "withdraw", "payload": {"amount": dep_amt}, "outcome_stream": [float(dep_amt), 0.0]},
                            {"action_id": "h", "intent_type": "hold_deposit", "payload": {}, "outcome_stream": [0.0, float(dep_amt) * 1.25]},
                        ],
                    },
                    "strategy": {
                        "op": "std.combine.regime_switch@1",
                        "branches": [{"name": "has_dep", "guard": "self.deposit > 0", "strategy": {"op": "preset.hyperbolic_discount@1", "beta": 0.60, "delta": 0.95, "choice": "argmax"}}],
                        "default": {"name": "done", "strategy": {"op": "std.choice.argmax@1", "input": {"op": "std.value.additive@1", "terms": [{"expr": "10.0 if candidate.action_id == 'h' else -10.0", "weight": 1.0}]}}},
                    },
                },
                "pat_dec": {
                    "decision_id": "pat_dec",
                    "role": "patient",
                    "allowed_intents": ["withdraw", "hold_deposit"],
                    "action_space": {
                        "generator": "static_list",
                        "candidates": [
                            {"action_id": "panic", "intent_type": "withdraw", "payload": {"amount": dep_amt}, "features": {"is_adopt": True}},
                            {"action_id": "calm", "intent_type": "hold_deposit", "payload": {}, "features": {"is_adopt": False}},
                        ],
                    },
                    "strategy": {
                        "op": "std.combine.regime_switch@1",
                        "branches": [{"name": "active", "guard": "self.deposit > 0", "strategy": {"op": "preset.social_conformity@1", "mechanism": "threshold_adoption", "adoption_rate_expr": "10000 - public.reserve_ratio_bp", "threshold_expr": "10000 - self.panic_bp", "adopt_bonus": 5.0, "choice": "argmax"}}],
                        "default": {"name": "done", "strategy": {"op": "std.choice.argmax@1", "input": {"op": "std.value.additive@1", "terms": [{"expr": "10.0 if candidate.action_id == 'calm' else -10.0", "weight": 1.0}]}}},
                    },
                },
            },
            institutions={"bank": {"institution_id": "bank", "macro": "macro.endogenous_bank_run@1", "params": {"reserve_resource": "bank_reserve", "queue_method": "fifo", "deposit_field": "deposit"}}},
            root_seed=8601,
            total_ticks=8,
        )
        _, res_b = _run_json(spec_b, ticks=8)
        assert sum(res_b.final_snapshot.ledger_balances["CNY"].values()) == n_dep * 100 + init_res
        susp[rr] = bool(res_b.final_snapshot.public_state.get("bank_suspended"))

    assert susp[0.20] is True
    assert susp[0.55] is True
    assert susp[0.90] is False
