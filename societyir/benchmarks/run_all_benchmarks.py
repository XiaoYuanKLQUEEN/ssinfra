"""Master RC1 Benchmark Runner for SocietyIR v1.0-rc1.

Read-only scientific evaluation suite loading the exact 6 `.societyir.json`
benchmark files already on disk (NEVER modifying or overwriting them) and
executing:
  1. All 6 `.societyir.json` benchmarks via `compile_world`,
     `lower_to_ssinfra_plan` (asserting Theorem 3 staleness monotonicity),
     `ReferenceEngine` with DEFAULT policies (zero external hacks),
     `ReferenceEngine.verify_agent_visit_order_invariance` (Theorem 1), and
     `R1_EXACT_REPLAY` via `ReplayTapePolicy(..., strict_obs_check=True)`.
  2. All key CRN paired counterfactuals:
       - Medical Insurance: (a) 70% -> 80% reimbursement reform at fork_tick=5;
         (b) 4-mechanism swap (seeded_lottery vs priority_score(severity_bp) vs
         priority_score(-income) vs fifo) on identical population & seed.
       - Ostrom CPR Governance: K7 `abstention_mode` flip (`exclude_from_denom`
         vs `count_as_no`) at fork_tick=1 on identical population & ballots.
       - Xiaohongshu Media Feed: `#Shenzhen` local geo-tag boost vs control at
         fork_tick=0.
       - Complex Contagion Rumor: authoritative official debunk at fork_tick=3
         vs no debunk.
  3. 10,000-Agent Stock Exchange scaling check (`stock_exchange_twinmarket`
     scaled in memory to `population.size = 10000`, 7 ticks).

Usage:
    python -m societyir.benchmarks.run_all_benchmarks
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from societyir import (
    ExecutionPolicy,
    ReferenceEngine,
    ReplayTapePolicy,
    SimulationResult,
    StalenessClass,
    compile_world,
    lower_to_ssinfra_plan,
)
from societyir.benchmarks import ALL_SIX_BENCHMARKS, BENCHMARKS_DIR, load_benchmark_spec
from societyir.semantics.ssinfra_lowering import _STALENESS_STRICTNESS

DEFAULT_OUTPUT_PATH: Path = Path(
    r"C:\Users\guojiamei\.gemini\antigravity\brain\2b1ced93-a864-4396-83c2-7047cbeba153"
    r"\scratch\societyir_r4\rc1_all_6_benchmarks_results.json"
)


# ---------------------------------------------------------------------------
# Integrity & Verification Helpers
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot_benchmark_file_hashes() -> dict[str, str]:
    return {
        filename: _sha256_file(BENCHMARKS_DIR / filename)
        for _, filename in ALL_SIX_BENCHMARKS
    }


def _collect_layer_summaries(engine: ReferenceEngine) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    for lid, layer in sorted(engine._layers.items()):
        lcfg = engine._layer_specs.get(lid, {})
        summaries[lid] = {
            "generator": str(lcfg.get("generator", "unknown")),
            "storage_mode": str(layer.storage_mode.value),
            "num_nodes": int(layer.num_nodes),
            "logical_edges": int(layer.edge_count()),
            "materialized_edges": int(layer.materialized_edge_count()),
            "digest": str(layer.digest()),
        }
    return summaries


def _verify_staleness_monotonicity(
    compiled_map: dict[str, str],
    lowered_plan: dict[str, Any],
    benchmark_key: str,
) -> bool:
    mech_map = lowered_plan["mechanism_staleness"]
    for iid, comp_cls_str in compiled_map.items():
        if iid not in mech_map:
            raise AssertionError(f"{benchmark_key}: missing institution {iid!r} in lowered plan")
        low_cls_str = mech_map[iid]["staleness_class"]
        comp_rank = _STALENESS_STRICTNESS[StalenessClass(comp_cls_str)]
        low_rank = _STALENESS_STRICTNESS[StalenessClass(low_cls_str)]
        if low_rank > comp_rank:
            raise AssertionError(
                f"{benchmark_key}: lowering relaxed staleness for {iid!r} "
                f"from {comp_cls_str} (rank={comp_rank}) to {low_cls_str} (rank={low_rank})"
            )
    return True


def _extract_ledger_drift(res: SimulationResult, asset: str) -> int:
    key = f"ledger_total_{asset}"
    if not res.metrics_history or key not in res.metrics_history[0]:
        return 0
    return int(res.metrics_history[-1][key]) - int(res.metrics_history[0][key])


# ---------------------------------------------------------------------------
# Domain Metric Extractors
# ---------------------------------------------------------------------------


def _extract_stock_metrics(res: SimulationResult) -> dict[str, Any]:
    cleared = [f for f in res.facts if f.schema == "auction.uniform_call.cleared"]
    prices: list[int | None] = [
        int(f.payload["clearing_price"])
        if f.payload.get("clearing_price") is not None
        else None
        for f in cleared
    ]
    effective_prices: list[int] = [
        int(m.get("clearing_price", 0)) for m in res.metrics_history
    ]
    volumes = [int(f.payload.get("clearing_volume", 0)) for f in cleared]
    total_shares = sum(volumes)
    total_cash_vol = sum(int(m.get("volume_cash", 0)) for m in res.metrics_history)
    funnel_delivered = sum(int(m.get("funnel_delivered", 0)) for m in res.metrics_history)
    funnel_absorbed = sum(int(m.get("funnel_absorbed", 0)) for m in res.metrics_history)
    pub = res.final_snapshot.public_state
    non_null_prices = [p for p in prices if p is not None]
    return {
        "total_shares_traded": total_shares,
        "total_cash_volume_cent": total_cash_vol,
        "clearing_prices_by_tick": prices,
        "effective_prices_by_tick": effective_prices,
        "clearing_volumes_by_tick": volumes,
        "final_clearing_price": (
            non_null_prices[-1]
            if non_null_prices
            else int(pub.get("clearing_price:shares", 0))
        ),
        "zero_volume_ticks": sum(1 for v in volumes if v == 0),
        "funnel_delivered_total": funnel_delivered,
        "funnel_absorbed_total": funnel_absorbed,
        "panic_triggered": bool(pub.get("panic_active", False)),
        "panic_triggered_count": int(pub.get("panic_triggered_count", 0)),
        "cash_conservation_drift": _extract_ledger_drift(res, "cash"),
        "shares_conservation_drift": _extract_ledger_drift(res, "shares"),
    }


def _extract_medical_metrics(res: SimulationResult, start_tick: int = 0) -> dict[str, Any]:
    settled = [
        f
        for f in res.facts
        if f.schema == "fiscal.medical_reimbursement.settled"
        and int(f.logical_time[0]) >= start_tick
    ]
    alloc = [
        f
        for f in res.facts
        if f.schema == "allocation.capacity.resolved"
        and int(f.logical_time[0]) >= start_tick
    ]
    total_demand = sum(int(f.payload.get("total_demand", 0)) for f in alloc)
    treated_count = sum(int(f.payload.get("total_allocated", 0)) for f in alloc)
    unmet_demand = total_demand - treated_count

    total_bills = sum(int(f.payload.get("total_bills", 0)) for f in settled)
    total_insurer = sum(int(f.payload.get("total_insurer_paid", 0)) for f in settled)
    total_patient = sum(int(f.payload.get("total_patient_paid", 0)) for f in settled)
    rounding_drift_max = max(
        (abs(int(f.payload.get("rounding_drift", 0))) for f in settled),
        default=0,
    )

    treated_by_role: dict[str, int] = {"urban_high": 0, "urban_mid": 0, "rural_low": 0}
    deferred_by_role: dict[str, int] = {"urban_high": 0, "urban_mid": 0, "rural_low": 0}
    sev_sum = 0
    sev_cnt = 0

    for tk, snap in sorted(res.checkpoints.items()):
        if tk < start_tick:
            continue
        for attrs in snap.agent_attrs.values():
            role = str(attrs.get("role", ""))
            if role not in treated_by_role:
                continue
            li = attrs.get("last_intent")
            lo = attrs.get("last_outcome")
            if isinstance(li, dict) and li.get("intent_type") == "seek_care":
                st = lo.get("status") if isinstance(lo, dict) else None
                if st in ("SETTLED", "SETTLED_HAIRCUT", "SETTLED_BACKSTOP", "SETTLED_ARREARS"):
                    treated_by_role[role] += 1
                    payload = li.get("payload") if isinstance(li.get("payload"), dict) else {}
                    sev_sum += int(payload.get("severity_bp", attrs.get("severity_bp", 0)))
                    sev_cnt += 1
                else:
                    deferred_by_role[role] += 1

    cash_bals = res.final_snapshot.ledger_balances.get("cash", {})
    total_treated_roles = sum(treated_by_role.values())
    return {
        "treated_count": treated_count,
        "total_demand": total_demand,
        "unmet_demand": unmet_demand,
        "treated_by_role": treated_by_role,
        "deferred_by_role": deferred_by_role,
        "low_income_equity_share": round(
            treated_by_role["rural_low"] / max(1, total_treated_roles), 4
        ),
        "mean_treated_severity_bp": round(sev_sum / max(1, sev_cnt), 2),
        "total_bills_cent": total_bills,
        "total_insurer_paid_cent": total_insurer,
        "total_patient_paid_cent": total_patient,
        "rounding_drift_max": rounding_drift_max,
        "final_insurance_pool_cent": int(cash_bals.get("insurance_pool", 0)),
        "total_cash_supply_cent": sum(int(v) for v in cash_bals.values()),
        "final_reimbursement_rate_bp": int(
            res.final_snapshot.public_state.get("reimbursement_rate_bp", 0)
        ),
        "final_institution_version": int(
            res.final_snapshot.institution_versions.get("medical_care_pipeline", 1)
        ),
        "invariant_violations": list(res.invariant_violations),
    }


def _extract_labor_metrics(res: SimulationResult) -> dict[str, Any]:
    matched_facts = [f for f in res.facts if f.schema == "matching.bilateral.resolved"]
    matched_by_tick = [int(f.payload.get("matched_pairs", 0)) for f in matched_facts]
    blocking_by_tick = [int(f.payload.get("blocking_pairs", 0)) for f in matched_facts]
    total_wage = sum(int(m.get("volume_cash", 0)) for m in res.metrics_history)
    extra = res.final_snapshot.extra_state.get("extra_records", {})
    persisted_contracts = len(extra.get("contract", {})) if isinstance(extra, dict) else 0
    return {
        "matched_pairs_by_tick": matched_by_tick,
        "total_matched_contracts": sum(matched_by_tick),
        "blocking_pairs_by_tick": blocking_by_tick,
        "max_blocking_pairs": max(blocking_by_tick, default=0),
        "total_wage_settled_cent": total_wage,
        "persisted_contracts_count": persisted_contracts,
        "cash_conservation_drift": _extract_ledger_drift(res, "cash"),
    }


def _extract_ostrom_metrics(
    res: SimulationResult,
    declared_intents: set[str] | None = None,
) -> dict[str, Any]:
    vote_facts = [
        f.payload
        for f in res.facts
        if f.schema == "governance.vote.tallied" and int(f.payload.get("w_cast", 0)) > 0
    ]
    referendum_tally = copy.deepcopy(vote_facts[-1]) if vote_facts else None
    cpr_facts = [f.payload for f in res.facts if f.schema == "flow.cpr.harvest_sanction"]
    stock_traj = [int(p.get("next_stock", 0)) for p in cpr_facts]
    harvest_by_tick = [int(p.get("total_harvested", 0)) for p in cpr_facts]
    fines_by_tick = [int(p.get("total_fines", 0)) for p in cpr_facts]
    violators_by_tick = [int(p.get("violators_fined", 0)) for p in cpr_facts]

    cpr_ver = int(res.final_snapshot.institution_versions.get("cpr_compute_commons", 1))
    unmatched_count = 0
    if declared_intents is not None:
        unmatched_count = sum(
            1 for r in res.oracle_tape.records if r.selected_action not in declared_intents
        )

    return {
        "referendum_tick1_tally": referendum_tally,
        "cpr_institution_final_version": cpr_ver,
        "rule_enacted_v2": cpr_ver >= 2,
        "cpr_stock_trajectory": stock_traj,
        "final_cpr_stock": stock_traj[-1] if stock_traj else int(
            res.final_snapshot.public_state.get("cpr_stock:compute_commons", 0)
        ),
        "min_cpr_stock": min(stock_traj, default=0),
        "harvested_by_tick": harvest_by_tick,
        "total_harvested_all_ticks": sum(harvest_by_tick),
        "fines_by_tick_cents": fines_by_tick,
        "total_fines_collected_cents": sum(fines_by_tick),
        "total_violators_fined": sum(violators_by_tick),
        "unmatched_intents_count": unmatched_count,
        "currency_conservation_drift": _extract_ledger_drift(res, "currency_cents"),
    }


def _extract_xiaohongshu_metrics(
    res: SimulationResult,
    focal_post_id: str = "post_sz_cafe_01",
) -> dict[str, Any]:
    feed_facts = [f.payload for f in res.facts if f.schema == "feed.ranking.exposures"]
    exposures_by_tick = [int(p.get("exposure_count", 0)) for p in feed_facts]
    focal_per_tick: list[int] = []
    for tk in sorted(res.checkpoints.keys()):
        exps = res.checkpoints[tk].public_state.get("exposures", [])
        if isinstance(exps, list):
            focal_per_tick.append(
                sum(1 for e in exps if isinstance(e, dict) and e.get("content_id") == focal_post_id)
            )
        else:
            focal_per_tick.append(0)

    viral_pool = list(res.final_snapshot.public_state.get("viral_pool", []))
    published_posts = sum(
        1 for rec in res.oracle_tape.records if rec.selected_action == "publish"
    )
    return {
        "total_feed_exposures_all_posts": sum(exposures_by_tick),
        "exposures_by_tick": exposures_by_tick,
        "focal_post_id": focal_post_id,
        "focal_exposures_per_tick": focal_per_tick,
        "focal_total_exposures": sum(focal_per_tick),
        "viral_pool_final": viral_pool,
        "viral_pool_size": len(viral_pool),
        "focal_in_viral_pool": focal_post_id in viral_pool,
        "published_posts_count": published_posts,
        "currency_conservation_drift": _extract_ledger_drift(res, "currency_cents"),
    }


def _extract_contagion_metrics(res: SimulationResult) -> dict[str, Any]:
    step_facts = [f.payload for f in res.facts if f.schema == "flow.complex_contagion.step"]
    believers_traj = [int(p.get("active_after", 0)) for p in step_facts]
    newly_activated = [int(p.get("newly_activated_count", 0)) for p in step_facts]

    believers_by_role: dict[str, int] = {}
    citizen_total = 0
    official_immune = True
    for attrs in res.final_snapshot.agent_attrs.values():
        role = str(attrs.get("role", "unknown"))
        believed = bool(attrs.get("rumor_believed", False))
        if role == "official_media":
            if believed:
                official_immune = False
            continue
        citizen_total += 1
        if believed:
            believers_by_role[role] = believers_by_role.get(role, 0) + 1

    final_believers = believers_traj[-1] if believers_traj else 0
    return {
        "believers_trajectory": believers_traj,
        "newly_activated_by_tick": newly_activated,
        "final_believers": final_believers,
        "citizen_population": citizen_total,
        "final_adoption_rate_pct": round((final_believers * 100.0) / max(1, citizen_total), 2),
        "final_believers_by_role": dict(sorted(believers_by_role.items())),
        "official_media_immune": official_immune,
        "attention_conservation_drift": _extract_ledger_drift(res, "attention_tokens"),
    }


def _extract_domain_metrics(
    benchmark_key: str,
    spec: dict[str, Any],
    res: SimulationResult,
) -> dict[str, Any]:
    if benchmark_key == "stock_exchange_twinmarket":
        m = _extract_stock_metrics(res)
        assert m["total_shares_traded"] > 0, "Stock benchmark must execute real trades"
        assert m["cash_conservation_drift"] == 0 and m["shares_conservation_drift"] == 0
        return m
    if benchmark_key == "medical_insurance_reform":
        m = _extract_medical_metrics(res, start_tick=0)
        assert m["treated_count"] > 0 and m["total_insurer_paid_cent"] > 0
        assert m["rounding_drift_max"] == 0
        return m
    if benchmark_key == "labor_housing_matching":
        m = _extract_labor_metrics(res)
        assert m["total_matched_contracts"] > 0
        assert m["max_blocking_pairs"] == 0, "Gale-Shapley DA must yield 0 blocking pairs"
        assert m["cash_conservation_drift"] == 0
        return m
    if benchmark_key == "collective_governance_ostrom":
        declared = set((spec.get("intents") or {}).keys())
        m = _extract_ostrom_metrics(res, declared_intents=declared)
        assert m["referendum_tick1_tally"] is not None
        assert int(m["referendum_tick1_tally"]["w_cast"]) > 0
        assert m["rule_enacted_v2"] is True
        assert m["total_harvested_all_ticks"] > 0
        assert m["total_fines_collected_cents"] > 0
        assert m["unmatched_intents_count"] == 0
        assert m["currency_conservation_drift"] == 0
        return m
    if benchmark_key == "xiaohongshu_media_feed":
        focal = str((spec.get("public_state") or {}).get("focal_post_id", "post_sz_cafe_01"))
        m = _extract_xiaohongshu_metrics(res, focal_post_id=focal)
        assert m["total_feed_exposures_all_posts"] > 0
        assert m["viral_pool_size"] > 0
        assert m["currency_conservation_drift"] == 0
        return m
    if benchmark_key == "opinion_complex_contagion":
        m = _extract_contagion_metrics(res)
        assert m["final_believers"] > 0
        assert m["official_media_immune"] is True
        assert m["attention_conservation_drift"] == 0
        return m
    return {}


# ---------------------------------------------------------------------------
# Section 1: All 6 Benchmarks on Disk
# ---------------------------------------------------------------------------


def run_six_benchmarks() -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    lowering_policy = ExecutionPolicy(
        num_shards=4,
        hub_mirroring=True,
        logical_observation_lag=0,
    )

    for bkey, filename in ALL_SIX_BENCHMARKS:
        spec = load_benchmark_spec(filename)
        ticks = int(spec["clock"]["total_ticks"])

        # 1. Compile
        t_comp0 = time.perf_counter()
        cw = compile_world(spec)
        compile_sec = round(time.perf_counter() - t_comp0, 4)
        desugared_macros = [
            str(entry.get("macro_id", ""))
            for entry in cw.desugar_trace
            if isinstance(entry, dict)
        ]

        # 2. Lower to ssinfra plan & verify staleness monotonicity
        plan = lower_to_ssinfra_plan(cw, lowering_policy)
        monotonic_ok = _verify_staleness_monotonicity(cw.staleness_map, plan, bkey)

        comm_layers = (spec.get("communication") or {}).get("layers") or {}
        if comm_layers:
            assert len(plan["shard_plan"]["layer_weights"]) > 0, (
                f"{bkey}: non-empty communication.layers must produce non-empty layer_weights"
            )

        # 3. Default ReferenceEngine run (ZERO external policy hacks!)
        engine = ReferenceEngine(cw)
        res = engine.run(ticks=ticks)
        assert res.invariant_violations == [], (
            f"{bkey}: unexpected invariant violations: {res.invariant_violations}"
        )
        complete_digest = engine.complete_state_digest()
        domain_metrics = _extract_domain_metrics(bkey, spec, res)

        # 4. Theorem 1: Agent visit-order invariance
        inv_report = ReferenceEngine.verify_agent_visit_order_invariance(cw, ticks=ticks)
        assert inv_report.equivalent is True, f"{bkey}: visit-order invariance FAILED!"
        assert inv_report.merkle_root_sequential == inv_report.merkle_root_reordered, (
            f"{bkey}: sequential vs reordered merkle mismatch!"
        )
        assert inv_report.merkle_root_sequential == res.merkle_root, (
            f"{bkey}: default run merkle != invariance sequential merkle!"
        )

        # 5. R1 Exact Replay via ReplayTapePolicy(strict_obs_check=True)
        replay_policy = ReplayTapePolicy(res.oracle_tape, strict_obs_check=True)
        replay_engine = ReferenceEngine(
            cw,
            execution_policy=ExecutionPolicy(replay_profile="R1_EXACT_REPLAY"),
            policies=replay_policy,
        )
        replay_res = replay_engine.run(ticks=ticks)
        assert replay_res.invariant_violations == [], (
            f"{bkey}: R1 replay violations: {replay_res.invariant_violations}"
        )
        assert replay_res.merkle_root == res.merkle_root, (
            f"{bkey}: R1 replay merkle mismatch: {replay_res.merkle_root} != {res.merkle_root}"
        )
        assert replay_res.trajectory_digests == res.trajectory_digests, (
            f"{bkey}: R1 replay trajectory digests mismatch!"
        )

        results[bkey] = {
            "spec_file": filename,
            "world_id": cw.world_id,
            "ir_digest": cw.ir_digest,
            "compile_sec": compile_sec,
            "desugared_macros": desugared_macros,
            "desugar_count": len(cw.desugar_trace),
            "execution_order": list(cw.execution_order),
            "staleness_map": dict(cw.staleness_map),
            "unit_checks_passed": int(cw.effect_report.unit_checks_passed),
            "ssinfra_lowering": {
                "staleness_monotonicity_verified": monotonic_ok,
                "strictest_staleness_class": plan["strictest_staleness_class"],
                "effective_max_staleness_S": int(plan["effective_max_staleness_S"]),
                "consistency_contracts": copy.deepcopy(plan["consistency_contracts"]),
                "layer_weights": copy.deepcopy(plan["shard_plan"]["layer_weights"]),
                "hub_mirrors": copy.deepcopy(plan["hub_mirrors"]),
                "schedule_independence_preconditions_satisfied": bool(
                    plan["schedule_independence_preconditions"]["preconditions_satisfied"]
                ),
            },
            "default_run": {
                "agents": len(engine._agent_ids),
                "ticks": int(res.ticks_run),
                "elapsed_sec": round(float(res.elapsed_sec), 4),
                "invariant_violations": list(res.invariant_violations),
                "invariant_violations_count": len(res.invariant_violations),
                "merkle_root": res.merkle_root,
                "complete_state_digest": complete_digest,
                "facts_count": int(res.facts_count),
                "multiplex_layers": _collect_layer_summaries(engine),
                "domain_metrics": domain_metrics,
            },
            "visit_order_invariance": {
                "equivalent": bool(inv_report.equivalent),
                "tick_digests_match": bool(inv_report.tick_digests_match),
                "merkle_root_sequential": inv_report.merkle_root_sequential,
                "merkle_root_reordered": inv_report.merkle_root_reordered,
                "first_divergence_tick": inv_report.first_divergence_tick,
            },
            "r1_exact_replay": {
                "bit_exact": True,
                "strict_obs_check": True,
                "base_merkle_root": res.merkle_root,
                "replay_merkle_root": replay_res.merkle_root,
                "trajectory_digests_match": True,
                "tape_records": len(res.oracle_tape),
                "tape_digest": res.oracle_tape.digest(),
                "replay_violations": list(replay_res.invariant_violations),
            },
        }
        print(
            f"[RC1 Benchmark] {bkey:30s} | N={len(engine._agent_ids):4d} T={ticks:2d} "
            f"| viol=0 | inv=OK | R1=OK | mono=OK | merkle={res.merkle_root[:12]}"
        )

    return results


# ---------------------------------------------------------------------------
# Section 2: CRN Paired Counterfactuals on RC1
# ---------------------------------------------------------------------------


def run_medical_counterfactuals() -> dict[str, Any]:
    spec = load_benchmark_spec("medical_insurance_reform.societyir.json")
    ticks = int(spec["clock"]["total_ticks"])

    # (a) 70% -> 80% reimbursement reform at fork_tick=5
    spec_70 = copy.deepcopy(spec)
    spec_70["events"] = [
        ev for ev in spec_70.get("events", []) if ev.get("event_id") != "day5_nhsa_reimbursement_reform"
    ]
    cw_70 = compile_world(spec_70)
    eng_70 = ReferenceEngine(cw_70)
    eng_70.run(ticks=ticks)

    patch_80 = {
        "institutions": {
            "medical_care_pipeline": {
                "version": 2,
                "params": {"k2": {"default_copay_bp": 2000}},
            }
        },
        "public_state": {
            "reimbursement_rate_bp": 8000,
            "copay_rate": 0.2,
        },
    }
    cf_reform = eng_70.fork_and_intervene(
        fork_tick=5,
        intervention_patch=patch_80,
        end_tick=ticks,
        coupling_group="crn_medical_70_to_80",
    )
    assert cf_reform.pre_fork_delta_max == 0.0, (
        f"Medical 70->80 pre_fork_delta_max != 0: {cf_reform.pre_fork_delta_max}"
    )
    assert cf_reform.baseline.invariant_violations == []
    assert cf_reform.treatment.invariant_violations == []

    base_m = _extract_medical_metrics(cf_reform.baseline, start_tick=5)
    treat_m = _extract_medical_metrics(cf_reform.treatment, start_tick=5)
    assert base_m["total_cash_supply_cent"] == treat_m["total_cash_supply_cent"]
    assert treat_m["total_demand"] > base_m["total_demand"]
    assert treat_m["total_insurer_paid_cent"] > base_m["total_insurer_paid_cent"]

    reform_report = {
        "fork_tick": 5,
        "end_tick": ticks,
        "coupling_group": cf_reform.coupling_group,
        "pre_fork_delta_max": float(cf_reform.pre_fork_delta_max),
        "baseline_70pct_post_fork": base_m,
        "treatment_80pct_post_fork": treat_m,
        "paired_delta": {
            "treated_count_delta": treat_m["treated_count"] - base_m["treated_count"],
            "total_demand_delta": treat_m["total_demand"] - base_m["total_demand"],
            "unmet_demand_delta": treat_m["unmet_demand"] - base_m["unmet_demand"],
            "rural_low_treated_delta": (
                treat_m["treated_by_role"]["rural_low"] - base_m["treated_by_role"]["rural_low"]
            ),
            "low_income_equity_share_delta": round(
                treat_m["low_income_equity_share"] - base_m["low_income_equity_share"], 4
            ),
            "mean_treated_severity_bp_delta": round(
                treat_m["mean_treated_severity_bp"] - base_m["mean_treated_severity_bp"], 2
            ),
            "total_insurer_paid_delta_cent": (
                treat_m["total_insurer_paid_cent"] - base_m["total_insurer_paid_cent"]
            ),
            "final_insurance_pool_delta_cent": (
                treat_m["final_insurance_pool_cent"] - base_m["final_insurance_pool_cent"]
            ),
        },
    }
    print(
        f"[CRN Medical 70->80] demand: {base_m['total_demand']}->{treat_m['total_demand']} "
        f"| rural_low treated: {base_m['treated_by_role']['rural_low']}->{treat_m['treated_by_role']['rural_low']} "
        f"| equity: {base_m['low_income_equity_share']:.4f}->{treat_m['low_income_equity_share']:.4f} "
        f"| pool delta: {reform_report['paired_delta']['final_insurance_pool_delta_cent']}c"
    )

    # (b) 4-mechanism swap on identical population & seed
    swap_configs: tuple[tuple[str, dict[str, Any]], ...] = (
        ("seeded_lottery", {"method": "seeded_lottery", "score_field": "severity_bp"}),
        ("priority_severity", {"method": "priority_score", "score_field": "severity_bp"}),
        ("priority_low_income", {"method": "priority_score", "score_field": "-income"}),
        ("fifo", {"method": "fifo", "score_field": "severity_bp"}),
    )
    swap_results: dict[str, dict[str, Any]] = {}
    cash_supplies: set[int] = set()
    for name, k1_override in swap_configs:
        sp = copy.deepcopy(spec)
        sp["institutions"]["medical_care_pipeline"]["params"]["k1"].update(k1_override)
        cw = compile_world(sp)
        eng = ReferenceEngine(cw, execution_policy=ExecutionPolicy(coupling_group="crn_medical_swap"))
        r = eng.run(ticks=ticks)
        assert r.invariant_violations == [], f"Medical swap {name} violations: {r.invariant_violations}"
        m = _extract_medical_metrics(r, start_tick=0)
        m["merkle_root"] = r.merkle_root
        m["k1_rule"] = copy.deepcopy(k1_override)
        swap_results[name] = m
        cash_supplies.add(m["total_cash_supply_cent"])
        print(
            f"[CRN Medical Swap] {name:20s} | treated={m['treated_count']:3d} "
            f"| rural_low={m['treated_by_role']['rural_low']:3d} ({m['low_income_equity_share']*100:5.2f}%) "
            f"| mean_sev={m['mean_treated_severity_bp']:7.2f}bp | pool={m['final_insurance_pool_cent']}"
        )

    assert len(cash_supplies) == 1, f"Cash supply drift across 4-mechanism swap: {cash_supplies}"
    assert (
        swap_results["priority_severity"]["mean_treated_severity_bp"]
        > swap_results["seeded_lottery"]["mean_treated_severity_bp"]
    ), "priority_score(severity_bp) must raise mean treated severity over seeded_lottery"
    assert (
        swap_results["priority_low_income"]["low_income_equity_share"]
        > swap_results["seeded_lottery"]["low_income_equity_share"]
    ), "priority_score(-income) must raise rural_low equity share over seeded_lottery"

    return {
        "reimbursement_70_to_80_post_tick5": reform_report,
        "allocation_mechanism_swap_10ticks": swap_results,
    }


def run_ostrom_counterfactual() -> dict[str, Any]:
    spec = load_benchmark_spec("collective_governance_ostrom.societyir.json")
    ticks = int(spec["clock"]["total_ticks"])
    declared = set((spec.get("intents") or {}).keys())

    cw = compile_world(spec)
    eng = ReferenceEngine(cw)
    eng.run(ticks=ticks)

    cf = eng.fork_and_intervene(
        fork_tick=1,
        intervention_patch={
            "institutions": {
                "governance_vote": {
                    "params": {"abstention_mode": "count_as_no"},
                }
            }
        },
        end_tick=ticks,
        coupling_group="crn_ostrom",
    )
    assert cf.pre_fork_delta_max == 0.0, f"Ostrom pre_fork_delta_max != 0: {cf.pre_fork_delta_max}"
    assert cf.baseline.invariant_violations == []
    assert cf.treatment.invariant_violations == []

    base_m = _extract_ostrom_metrics(cf.baseline, declared_intents=declared)
    treat_m = _extract_ostrom_metrics(cf.treatment, declared_intents=declared)

    tb = base_m["referendum_tick1_tally"]
    tt = treat_m["referendum_tick1_tally"]
    assert tb is not None and tt is not None
    identical_ballots = (
        tb["w_eligible"] == tt["w_eligible"]
        and tb["w_cast"] == tt["w_cast"]
        and tb["w_yes"] == tt["w_yes"]
        and tb["w_no"] == tt["w_no"]
        and tb["w_abstain"] == tt["w_abstain"]
    )
    assert identical_ballots, f"Ostrom ballots differed across CRN branches: {tb} vs {tt}"
    assert tb["decision"] == "PASSED" and tt["decision"] == "REJECTED", (
        f"Expected PASSED -> REJECTED flip, got {tb['decision']} -> {tt['decision']}"
    )
    assert base_m["cpr_institution_final_version"] == 2
    assert treat_m["cpr_institution_final_version"] == 1
    assert base_m["total_fines_collected_cents"] > 0
    assert treat_m["total_fines_collected_cents"] == 0

    delta = {
        "policy_outcome_flipped": tb["decision"] != tt["decision"],
        "cpr_version_delta": (
            treat_m["cpr_institution_final_version"] - base_m["cpr_institution_final_version"]
        ),
        "final_cpr_stock_delta": treat_m["final_cpr_stock"] - base_m["final_cpr_stock"],
        "total_fines_collected_delta_cents": (
            treat_m["total_fines_collected_cents"] - base_m["total_fines_collected_cents"]
        ),
        "total_violators_fined_delta": (
            treat_m["total_violators_fined"] - base_m["total_violators_fined"]
        ),
    }
    print(
        f"[CRN Ostrom Abstention] ballots={tb['w_yes']}Y/{tb['w_no']}N/{tb['w_abstain']}A "
        f"| {tb['decision']}(v{base_m['cpr_institution_final_version']}) -> "
        f"{tt['decision']}(v{treat_m['cpr_institution_final_version']}) "
        f"| fines={base_m['total_fines_collected_cents']}->{treat_m['total_fines_collected_cents']}c"
    )
    return {
        "intervention": "Flip K7 abstention_mode from exclude_from_denom to count_as_no at fork_tick=1",
        "coupling_group": cf.coupling_group,
        "fork_tick": 1,
        "end_tick": ticks,
        "pre_fork_delta_max": float(cf.pre_fork_delta_max),
        "identical_ballots_verified": identical_ballots,
        "baseline_exclude_from_denom": base_m,
        "treatment_count_as_no": treat_m,
        "delta": delta,
    }


def run_xiaohongshu_counterfactual() -> dict[str, Any]:
    spec = load_benchmark_spec("xiaohongshu_media_feed.societyir.json")
    ticks = int(spec["clock"]["total_ticks"])
    focal_post_id = str(spec["public_state"]["focal_post_id"])

    cw = compile_world(spec)
    eng = ReferenceEngine(cw)
    eng.run(ticks=ticks)

    patched_contents = copy.deepcopy(spec["public_state"]["contents"])
    orig_tags = list(patched_contents[focal_post_id].get("tags", []))
    if "#Shenzhen" not in orig_tags:
        patched_contents[focal_post_id]["tags"] = ["#Shenzhen"] + orig_tags

    cf = eng.fork_and_intervene(
        fork_tick=0,
        intervention_patch={
            "public_state": {
                "contents": patched_contents,
                "geo_tag_treatment_active": True,
            }
        },
        end_tick=ticks,
        coupling_group="crn_xhs_shenzhen_geotag",
    )
    assert cf.baseline.invariant_violations == []
    assert cf.treatment.invariant_violations == []

    base_m = _extract_xiaohongshu_metrics(cf.baseline, focal_post_id=focal_post_id)
    treat_m = _extract_xiaohongshu_metrics(cf.treatment, focal_post_id=focal_post_id)

    exp_delta = treat_m["focal_total_exposures"] - base_m["focal_total_exposures"]
    lift_pct = round((exp_delta * 100.0) / max(1, base_m["focal_total_exposures"]), 2)
    assert exp_delta > 0, f"#Shenzhen geo-tag boost must lift focal exposures, got delta={exp_delta}"

    print(
        f"[CRN Xiaohongshu #Shenzhen] focal exposures: {base_m['focal_total_exposures']} -> "
        f"{treat_m['focal_total_exposures']} (+{exp_delta}, +{lift_pct:.2f}%)"
    )
    return {
        "intervention": f"Add #Shenzhen local geo-tag to {focal_post_id} at fork_tick=0",
        "coupling_group": cf.coupling_group,
        "fork_tick": 0,
        "end_tick": ticks,
        "baseline_no_geotag": base_m,
        "treatment_with_shenzhen_tag": treat_m,
        "delta": {
            "focal_total_exposures_delta": exp_delta,
            "focal_exposure_lift_pct": lift_pct,
            "total_feed_exposures_delta": (
                treat_m["total_feed_exposures_all_posts"] - base_m["total_feed_exposures_all_posts"]
            ),
        },
    }


def run_contagion_counterfactual() -> dict[str, Any]:
    spec = load_benchmark_spec("opinion_complex_contagion.societyir.json")
    ticks = int(spec["clock"]["total_ticks"])

    cw = compile_world(spec)
    eng = ReferenceEngine(cw)
    eng.run(ticks=ticks)

    # Trust-stratified epistemic threshold elevation from official_media debunk at tick 3
    agent_patch: dict[str, dict[str, int]] = {}
    for aid, attrs in sorted(eng._agent_attrs.items()):
        role = str(attrs.get("role", ""))
        trust_bp = int(attrs.get("authority_trust_bp", 0))
        if role == "high_trust_skeptic":
            agent_patch[aid] = {"frac_thresh_bp": 9000, "abs_thresh": 8}
        elif role == "medium_trust_moderate":
            agent_patch[aid] = {"frac_thresh_bp": 8000, "abs_thresh": 6}
        elif role == "low_trust_conformist":
            agent_patch[aid] = {
                "frac_thresh_bp": min(10000, int(attrs.get("frac_thresh_bp", 2000)) + trust_bp // 10),
                "abs_thresh": int(attrs.get("abs_thresh", 2)),
            }

    cf = eng.fork_and_intervene(
        fork_tick=3,
        intervention_patch={
            "public_state": {
                "official_debunk_active": True,
                "debunk_broadcast_tick": 3,
            },
            "agent_attrs": agent_patch,
        },
        end_tick=ticks,
        coupling_group="crn_contagion_official_debunk",
    )
    assert cf.pre_fork_delta_max == 0.0, f"Contagion pre_fork_delta_max != 0: {cf.pre_fork_delta_max}"
    assert cf.baseline.invariant_violations == []
    assert cf.treatment.invariant_violations == []

    base_m = _extract_contagion_metrics(cf.baseline)
    treat_m = _extract_contagion_metrics(cf.treatment)

    believers_delta = treat_m["final_believers"] - base_m["final_believers"]
    protected = base_m["final_believers"] - treat_m["final_believers"]
    rel_reduction_pct = round((protected * 100.0) / max(1, base_m["final_believers"]), 2)
    adoption_delta_pp = round(
        treat_m["final_adoption_rate_pct"] - base_m["final_adoption_rate_pct"], 2
    )
    assert protected > 0, f"Official debunk at tick 3 must reduce rumor adoption, got protected={protected}"

    print(
        f"[CRN Contagion Debunk@t3] believers: {base_m['final_believers']} -> "
        f"{treat_m['final_believers']} (protected={protected}, -{rel_reduction_pct:.2f}%)"
    )
    return {
        "intervention": "Official authoritative debunk broadcast at fork_tick=3 raising trust-stratified thresholds",
        "coupling_group": cf.coupling_group,
        "fork_tick": 3,
        "end_tick": ticks,
        "pre_fork_delta_max": float(cf.pre_fork_delta_max),
        "baseline_no_debunk": base_m,
        "treatment_official_debunk_tick3": treat_m,
        "delta": {
            "final_believers_delta": believers_delta,
            "citizens_protected": protected,
            "relative_rumor_reduction_pct": rel_reduction_pct,
            "adoption_rate_delta_pp": adoption_delta_pp,
        },
    }


# ---------------------------------------------------------------------------
# Section 3: 10,000-Agent Stock Exchange Scaling Check
# ---------------------------------------------------------------------------


def run_scaling_10k_stock_exchange(ticks: int = 7) -> dict[str, Any]:
    spec = load_benchmark_spec("stock_exchange_twinmarket.societyir.json")
    spec_10k = copy.deepcopy(spec)
    spec_10k["population"]["size"] = 10_000
    spec_10k["population"]["total_agents"] = 10_000
    spec_10k["clock"]["total_ticks"] = ticks

    gc.collect()
    t_c0 = time.perf_counter()
    cw = compile_world(spec_10k)
    compile_sec = round(time.perf_counter() - t_c0, 4)

    t_i0 = time.perf_counter()
    eng = ReferenceEngine(cw, save_fork_states=False)
    init_sec = round(time.perf_counter() - t_i0, 4)

    t_r0 = time.perf_counter()
    res = eng.run(ticks=ticks)
    run_sec = round(time.perf_counter() - t_r0, 4)

    assert len(eng._agent_ids) == 10_000, f"Expected 10,000 agents, got {len(eng._agent_ids)}"
    assert res.invariant_violations == [], (
        f"10k scaling invariant violations: {res.invariant_violations}"
    )

    cleared = [f for f in res.facts if f.schema == "auction.uniform_call.cleared"]
    prices: list[int | None] = [
        int(f.payload["clearing_price"])
        if f.payload.get("clearing_price") is not None
        else None
        for f in cleared
    ]
    effective_prices: list[int] = [
        int(m.get("clearing_price", 0)) for m in res.metrics_history
    ]
    volumes = [int(f.payload.get("clearing_volume", 0)) for f in cleared]
    total_shares = sum(volumes)
    total_cash_vol = sum(int(m.get("volume_cash", 0)) for m in res.metrics_history)
    assert total_shares > 0, "10k stock exchange must execute real trades"

    graph_edge_counts: dict[str, int] = {}
    graph_materialized_edges: dict[str, int] = {}
    for lid, layer in sorted(eng._layers.items()):
        graph_edge_counts[lid] = int(layer.edge_count())
        graph_materialized_edges[lid] = int(layer.materialized_edge_count())

    out = {
        "world_id": cw.world_id,
        "ir_digest": cw.ir_digest,
        "agents": len(eng._agent_ids),
        "ticks": int(res.ticks_run),
        "compile_sec": compile_sec,
        "init_sec": init_sec,
        "run_sec": run_sec,
        "total_shares_traded": total_shares,
        "total_cash_volume_cent": total_cash_vol,
        "clearing_prices_by_tick": prices,
        "effective_prices_by_tick": effective_prices,
        "clearing_volumes_by_tick": volumes,
        "panic_triggered": bool(res.final_snapshot.public_state.get("panic_active", False)),
        "cash_conservation_drift": _extract_ledger_drift(res, "cash"),
        "shares_conservation_drift": _extract_ledger_drift(res, "shares"),
        "merkle_root": res.merkle_root,
        "complete_state_digest": eng.complete_state_digest(),
        "invariant_violations": list(res.invariant_violations),
        "invariant_violations_count": len(res.invariant_violations),
        "graph_edge_counts": graph_edge_counts,
        "graph_materialized_edges": graph_materialized_edges,
    }
    print(
        f"[RC1 Scaling 10K] N=10000 T={ticks} | compile={compile_sec:.4f}s "
        f"| init={init_sec:.4f}s | run={run_sec:.4f}s | shares={total_shares} "
        f"| viol=0 | merkle={res.merkle_root[:12]}"
    )
    return out


# ---------------------------------------------------------------------------
# Master Entrypoint
# ---------------------------------------------------------------------------


def run_all(output_path: Path = DEFAULT_OUTPUT_PATH) -> dict[str, Any]:
    t_all0 = time.perf_counter()
    hashes_before = _snapshot_benchmark_file_hashes()

    print("=== SocietyIR v1.0-rc1 Master Read-Only Benchmark Suite ===")
    benchmarks = run_six_benchmarks()

    print("\n=== CRN Paired Counterfactuals (RC1) ===")
    counterfactuals = {
        "medical_insurance": run_medical_counterfactuals(),
        "collective_governance_ostrom": run_ostrom_counterfactual(),
        "xiaohongshu_media_feed": run_xiaohongshu_counterfactual(),
        "opinion_complex_contagion": run_contagion_counterfactual(),
    }

    print("\n=== 10,000-Agent Stock Exchange Scaling Check (RC1) ===")
    scaling_10k = run_scaling_10k_stock_exchange(ticks=7)

    hashes_after = _snapshot_benchmark_file_hashes()
    assert hashes_before == hashes_after, "FATAL: Benchmark .societyir.json files were modified!"

    payload: dict[str, Any] = {
        "suite": "SocietyIR_v1.0-rc1_Master_Benchmark_Suite",
        "total_elapsed_sec": round(time.perf_counter() - t_all0, 4),
        "benchmark_files_read_only_verified": hashes_before == hashes_after,
        "benchmark_file_sha256": hashes_before,
        "benchmarks": benchmarks,
        "counterfactuals": counterfactuals,
        "scaling_10k": scaling_10k,
        "all_checks_passed": True,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nWrote RC1 benchmark results to: {output_path}")
    print(f"Total elapsed: {payload['total_elapsed_sec']:.2f}s | all_checks_passed=True")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the SocietyIR v1.0-rc1 Master Benchmark & Counterfactual Suite."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination JSON file for the structured RC1 evaluation report.",
    )
    args = parser.parse_args(argv)
    run_all(output_path=args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
