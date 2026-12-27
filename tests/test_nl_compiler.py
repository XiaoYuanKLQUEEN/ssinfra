"""Unit and integration tests for the SocietyIR NL-to-IR Compiler & Verification Gate."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from societyir.compiler.desugar import CompileError
from societyir.compiler.nl_compiler import (
    CompilationAttempt,
    NLCompileResult,
    build_grounded_spec,
    compile_from_nl,
    extract_nl_parameters,
    verify_and_dry_run,
)
from societyir.compiler.validator import CompiledWorld
from societyir.semantics.engine import InvariantViolationError


# ---------------------------------------------------------------------------
# 1. Offline NL Compilation + 8-Stage Static Check + 3-Tick Dry-Run (All 6 Archetypes)
# ---------------------------------------------------------------------------


def test_advisor_prompt_stock_exchange_10k_investors() -> None:
    """Advisor's stock market prompt: 10,000 investors, 20% price limit, 3% edge prob, Day 5 bullish shock."""
    prompt = (
        "构造一个包含一万名投资者的股票市场，涨跌幅20%，投资者间存在3%连接概率的社交网络，"
        "第五天发布利好消息，观察市场价格与交易量变化。"
    )
    res = compile_from_nl(prompt, dry_run_ticks=3)

    assert isinstance(res, NLCompileResult)
    assert res.domain_archetype == "stock_exchange"
    assert res.verified_dry_run is True
    assert isinstance(res.compiled_world, CompiledWorld)
    assert res.dry_run_merkle_root is not None
    assert len(res.dry_run_merkle_root) == 64

    assert len(res.attempts) == 1
    attempt = res.attempts[0]
    assert isinstance(attempt, CompilationAttempt)
    assert attempt.attempt_idx == 1
    assert attempt.compiled_ok is True
    assert attempt.dry_run_ok is True
    assert attempt.error_code is None
    assert attempt.invariant_violations == ()

    # Extracted parameters
    assert res.extracted_params["population_size"] == 10_000
    assert res.extracted_params["population_capped_for_dry_run"] is True
    assert res.extracted_params["price_limit_bp"] == 2000
    assert res.extracted_params["connection_prob"] == pytest.approx(0.03)
    assert res.extracted_params["event_day"] == 5
    assert res.extracted_params["shock_direction"] == "positive"

    # Grounded IR verification (macro.stock_call_auction@1 -> K3 std.auction.uniform_call@1)
    canonical = res.compiled_world.canonical_spec
    assert canonical["metadata"]["requested_population_size"] == 10_000
    inst = canonical["institutions"]["twinmarket_call_auction"]
    assert inst["kernel"] == "std.auction.uniform_call@1"
    assert inst["params"]["price_limit_bp"] == 2000
    assert canonical["communication"]["layers"]["investor_circles"]["params"]["intra_p"] == pytest.approx(0.03)
    assert any(
        ev.get("tick") == 5 and ev.get("payload", {}).get("public_state", {}).get("earnings_surprise_bp", 0) > 0
        for ev in canonical["events"]
    )


def test_advisor_prompt_medical_insurance_10k_reimbursement_reform() -> None:
    """Advisor's medical insurance prompt: 10,000 agents, reimbursement 70% -> 80% on Day 5."""
    prompt = (
        "构建一个包含一万名主体的医保社会，将医保报销比例从70%提高到80%，"
        "第五天实施改革，分析居民就医行为与医保基金池余额变化。"
    )
    res = compile_from_nl(prompt, dry_run_ticks=3)

    assert res.domain_archetype == "medical_insurance"
    assert res.verified_dry_run is True
    assert res.compiled_world is not None
    assert res.dry_run_merkle_root is not None and len(res.dry_run_merkle_root) == 64
    assert len(res.attempts) == 1
    assert res.attempts[0].invariant_violations == ()

    # Extracted parameters
    assert res.extracted_params["population_size"] == 10_000
    assert res.extracted_params["reimbursement_from_bp"] == 7000
    assert res.extracted_params["reimbursement_to_bp"] == 8000
    assert res.extracted_params["copay_bp_before"] == 3000
    assert res.extracted_params["copay_bp_after"] == 2000
    assert res.extracted_params["event_day"] == 5

    # Grounded sequential composition K2 -> K1 and Day 5 Enact patch
    canonical = res.compiled_world.canonical_spec
    assert canonical["public_state"]["reimbursement_rate_bp"] == 7000
    inst = canonical["institutions"]["medical_care_pipeline"]
    assert inst["combinator"]["op"] == "sequential"
    assert inst["params"]["k2"]["default_copay_bp"] == 3000
    enact_events = [ev for ev in canonical["events"] if ev.get("topic") == "enact_rule"]
    assert len(enact_events) == 1
    assert enact_events[0]["tick"] == 5
    assert enact_events[0]["payload"]["params"]["k2"]["default_copay_bp"] == 2000
    assert enact_events[0]["payload"]["public_state"]["reimbursement_rate_bp"] == 8000


def test_offline_xiaohongshu_media_geo_tag_prompt() -> None:
    """Xiaohongshu recommendation feed with #深圳 geo-tag boost and 500 users."""
    prompt = (
        "模拟一个包含500个用户的小红书推荐算法社区，测试给本地探店帖子加上#深圳标签后"
        "进入流量池和曝光量的变化。"
    )
    res = compile_from_nl(prompt, dry_run_ticks=3)

    assert res.domain_archetype == "xiaohongshu_media"
    assert res.verified_dry_run is True
    assert res.compiled_world is not None
    assert res.dry_run_merkle_root is not None and len(res.dry_run_merkle_root) == 64
    assert res.extracted_params["population_size"] == 500
    assert "#深圳" in res.extracted_params["geo_tags"]
    assert res.extracted_params["geo_tag_boost"] is True

    canonical = res.compiled_world.canonical_spec
    assert canonical["institutions"]["xiaohongshu_feed_ranker"]["kernel"] == "std.rank.feed_exposure@1"
    assert canonical["public_state"]["geo_tag_treatment_active"] is True
    assert "#深圳" in canonical["public_state"]["contents"]["post_focal_01"]["tags"]


def test_offline_collective_governance_ostrom_prompt() -> None:
    """English Ostrom CPR governance prompt with quorum, threshold, and abstention mode."""
    prompt = (
        "Simulate an Ostrom common-pool governance community of 120 residents with "
        "quorum 60%, approval threshold 65%, and count_as_no abstention mode."
    )
    res = compile_from_nl(prompt, dry_run_ticks=3)

    assert res.domain_archetype == "collective_governance"
    assert res.verified_dry_run is True
    assert res.compiled_world is not None
    assert res.dry_run_merkle_root is not None and len(res.dry_run_merkle_root) == 64
    assert res.extracted_params["population_size"] == 120
    assert res.extracted_params["quorum_bp"] == 6000
    assert res.extracted_params["threshold_bp"] == 6500
    assert res.extracted_params["abstention_mode"] == "count_as_no"

    canonical = res.compiled_world.canonical_spec
    vote_inst = canonical["institutions"]["governance_vote"]
    cpr_inst = canonical["institutions"]["cpr_compute_commons"]
    assert vote_inst["kernel"] == "std.vote.collective@1"
    assert vote_inst["params"]["quorum_bp"] == 6000
    assert vote_inst["params"]["threshold_bp"] == 6500
    assert vote_inst["params"]["abstention_mode"] == "count_as_no"
    assert cpr_inst["kernel"] == "std.flow.contagion@1"


def test_offline_labor_matching_gale_shapley_prompt() -> None:
    """English two-sided labor market matching prompt using K5 Gale-Shapley."""
    prompt = (
        "Build a two-sided labor market with 300 job seekers and 15 employers "
        "using Gale-Shapley deferred acceptance matching and minimum wage 800."
    )
    res = compile_from_nl(prompt, dry_run_ticks=3)

    assert res.domain_archetype == "labor_matching"
    assert res.verified_dry_run is True
    assert res.compiled_world is not None
    assert res.dry_run_merkle_root is not None and len(res.dry_run_merkle_root) == 64
    assert res.extracted_params["population_size"] == 300
    assert res.extracted_params["num_employers"] == 15
    assert res.extracted_params["matching_method"] == "deferred_acceptance"
    assert res.extracted_params["minimum_wage_cent"] == 80_000

    canonical = res.compiled_world.canonical_spec
    assert canonical["institutions"]["labor_clearinghouse"]["kernel"] == "std.match.bilateral@1"
    assert canonical["institutions"]["labor_clearinghouse"]["params"]["method"] == "deferred_acceptance"
    assert canonical["public_state"]["minimum_wage_cent"] == 80_000


def test_offline_opinion_complex_contagion_prompt() -> None:
    """Chinese complex contagion rumor diffusion & official debunk prompt using K8."""
    prompt = (
        "构建一个包含200名居民的复杂传染谣言扩散网络，连接概率为5%，"
        "需要至少3个邻居强化，第4天官方媒体发布辟谣。"
    )
    res = compile_from_nl(prompt, dry_run_ticks=3)

    assert res.domain_archetype == "opinion_contagion"
    assert res.verified_dry_run is True
    assert res.compiled_world is not None
    assert res.dry_run_merkle_root is not None and len(res.dry_run_merkle_root) == 64
    assert res.extracted_params["population_size"] == 200
    assert res.extracted_params["connection_prob"] == pytest.approx(0.05)
    assert res.extracted_params["abs_thresh"] == 3
    assert res.extracted_params["event_day"] == 4

    canonical = res.compiled_world.canonical_spec
    inst = canonical["institutions"]["rumor_complex_contagion"]
    assert inst["kernel"] == "std.flow.contagion@1"
    assert inst["params"]["default_abs_thresh"] == 3
    assert canonical["communication"]["layers"]["interest_communities"]["params"]["intra_p"] == pytest.approx(0.05)


def test_offline_compilation_is_bit_deterministic() -> None:
    """Identical prompts produce bit-identical ir_digest and dry_run_merkle_root."""
    prompt = "构造一个包含1000个投资者的股票市场，涨跌幅10%，第五天发布利空消息。"
    res1 = compile_from_nl(prompt, dry_run_ticks=3)
    res2 = compile_from_nl(prompt, dry_run_ticks=3)

    assert res1.compiled_world is not None and res2.compiled_world is not None
    assert res1.compiled_world.ir_digest == res2.compiled_world.ir_digest
    assert res1.dry_run_merkle_root == res2.dry_run_merkle_root


# ---------------------------------------------------------------------------
# 2. Direct verify_and_dry_run Static & Dynamic Gate Tests
# ---------------------------------------------------------------------------


def _make_clean_stock_spec() -> dict[str, Any]:
    arch, params = extract_nl_parameters("Build a stock market with 40 investors and 20% price limit.")
    return build_grounded_spec(arch, params, "clean stock spec")


def _inject_write_skew_conflict(spec: dict[str, Any]) -> dict[str, Any]:
    """Create two concurrent same-phase institutions writing conserved 'cash' without ordering."""
    bad = copy.deepcopy(spec)
    bad["institutions"]["shadow_auction_conflict"] = {
        "institution_id": "shadow_auction_conflict",
        "version": 1,
        "phase": "resolve",
        "kernel": "std.auction.uniform_call@1",
        "intent_types": ["place_order"],
        "resource_scope": ["cash", "shares"],
        "params": {
            "asset_id": "shares",
            "cash_asset": "cash",
            "price_limit_bp": 2000,
        },
    }
    # Remove explicit clearing_order so the two same-phase writers conflict!
    bad["settlement"].pop("clearing_order", None)
    return bad


def _inject_currency_unit_mismatch(spec: dict[str, Any]) -> dict[str, Any]:
    """Inject a dimensional unit mismatch: Money[CNY] + Money[USD] inside a hard constraint."""
    bad = copy.deepcopy(spec)
    bad["types"]["cny_money"] = {
        "name": "cny_money",
        "kind": "fixed",
        "unit": "CNY",
        "scale": 2,
        "min_value": 0,
    }
    bad["types"]["usd_money"] = {
        "name": "usd_money",
        "kind": "fixed",
        "unit": "USD",
        "scale": 2,
        "min_value": 0,
    }
    bad["resources"]["cash_cny"] = {
        "name": "cash_cny",
        "asset": "cny_money",
        "kind": "CONSERVED",
        "unit": "CNY",
        "scale": 2,
        "allow_negative": False,
    }
    bad["resources"]["cash_usd"] = {
        "name": "cash_usd",
        "asset": "usd_money",
        "kind": "CONSERVED",
        "unit": "USD",
        "scale": 2,
        "allow_negative": False,
    }
    bad["constraints"] = {
        "hard": [
            {
                "id": "bad_cross_currency_add",
                "kind": "hard",
                "scope": "item",
                "intent_types": ["place_order"],
                "expr": "self.cash_cny + self.cash_usd >= 0",
                "on_violation": "reject",
                "message": "Illegally adds Money[CNY] + Money[USD].",
            }
        ]
    }
    return bad


def test_verify_and_dry_run_rejects_write_skew_and_unit_mismatch_and_runtime_violation() -> None:
    clean = _make_clean_stock_spec()
    cw, root = verify_and_dry_run(clean, dry_run_ticks=3)
    assert isinstance(cw, CompiledWorld)
    assert len(root) == 64

    with pytest.raises(CompileError) as exc_ws:
        verify_and_dry_run(_inject_write_skew_conflict(clean), dry_run_ticks=3)
    assert exc_ws.value.code == "WRITE_SKEW_CONFLICT"

    with pytest.raises(CompileError) as exc_unit:
        verify_and_dry_run(_inject_currency_unit_mismatch(clean), dry_run_ticks=3)
    assert exc_unit.value.code == "UNIT_MISMATCH"
    assert "Money[CNY]" in exc_unit.value.message and "Money[USD]" in exc_unit.value.message

    # Runtime dynamic invariant failure must also be caught!
    bad_runtime = copy.deepcopy(clean)
    bad_runtime["invariants"].append(
        {
            "invariant_id": "inv_impossible_price",
            "kind": "custom_assert",
            "expr": "public['clearing_price:shares'] < 0",
            "severity": "fatal",
        }
    )
    with pytest.raises(InvariantViolationError):
        verify_and_dry_run(bad_runtime, dry_run_ticks=2)


# ---------------------------------------------------------------------------
# 3. Pluggable LLM Compile-Verify-Repair Loop Tests
# ---------------------------------------------------------------------------


def test_llm_compile_verify_repair_catches_write_skew_then_unit_mismatch_then_succeeds() -> None:
    """Mock LLM produces WRITE_SKEW_CONFLICT (Attempt 1) -> UNIT_MISMATCH Money[CNY]+Money[USD] (Attempt 2) -> Clean (Attempt 3)."""
    clean_spec = _make_clean_stock_spec()
    write_skew_spec = _inject_write_skew_conflict(clean_spec)
    unit_mismatch_spec = _inject_currency_unit_mismatch(clean_spec)

    received_feedbacks: list[str] = []

    def mock_llm(prompt: str, feedback_from_prev_error: str) -> dict[str, Any]:
        received_feedbacks.append(feedback_from_prev_error)
        call_num = len(received_feedbacks)
        if call_num == 1:
            assert feedback_from_prev_error == ""
            return write_skew_spec
        if call_num == 2:
            assert "WRITE_SKEW_CONFLICT" in feedback_from_prev_error
            assert "$.institutions" in feedback_from_prev_error
            return unit_mismatch_spec
        assert "UNIT_MISMATCH" in feedback_from_prev_error
        assert "Money[CNY]" in feedback_from_prev_error
        assert "Money[USD]" in feedback_from_prev_error
        return clean_spec

    res = compile_from_nl(
        "构造一个包含1000个投资者的股票市场，涨跌幅20%",
        llm_callable=mock_llm,
        max_repair_rounds=3,
        dry_run_ticks=3,
    )

    # Gate caught BOTH static bugs and succeeded on Attempt 3!
    assert len(res.attempts) == 3
    assert len(received_feedbacks) == 3

    a1, a2, a3 = res.attempts
    assert a1.attempt_idx == 1
    assert a1.compiled_ok is False
    assert a1.dry_run_ok is False
    assert a1.error_code == "WRITE_SKEW_CONFLICT"
    assert a1.error_path == "$.institutions"

    assert a2.attempt_idx == 2
    assert a2.compiled_ok is False
    assert a2.dry_run_ok is False
    assert a2.error_code == "UNIT_MISMATCH"
    assert a2.error_path is not None and "constraints" in a2.error_path
    assert "Money[CNY]" in (a2.error_message or "") and "Money[USD]" in (a2.error_message or "")

    assert a3.attempt_idx == 3
    assert a3.compiled_ok is True
    assert a3.dry_run_ok is True
    assert a3.error_code is None
    assert a3.error_path is None
    assert a3.error_message is None
    assert a3.invariant_violations == ()

    assert res.verified_dry_run is True
    assert res.compiled_world is not None
    assert res.dry_run_merkle_root is not None
    assert len(res.dry_run_merkle_root) == 64


def test_llm_repair_loop_catches_dynamic_invariant_violation_and_recovers() -> None:
    """Mock LLM passes static checks on Attempt 1 but triggers dynamic InvariantViolationError, then repairs on Attempt 2."""
    clean_spec = _make_clean_stock_spec()
    failing_runtime_spec = copy.deepcopy(clean_spec)
    failing_runtime_spec["invariants"].append(
        {
            "invariant_id": "inv_bad_runtime_assert",
            "kind": "custom_assert",
            "expr": "public['clearing_price:shares'] == -1",
            "severity": "fatal",
        }
    )

    calls = 0

    def mock_llm(_prompt: str, feedback: str) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return failing_runtime_spec
        assert "INVARIANT_VIOLATION" in feedback
        assert "inv_bad_runtime_assert" in feedback or "clearing_price:shares" in feedback
        return clean_spec

    res = compile_from_nl(
        "Build a stock market with 40 investors.",
        llm_callable=mock_llm,
        max_repair_rounds=3,
        dry_run_ticks=2,
    )

    assert len(res.attempts) == 2
    assert res.attempts[0].compiled_ok is True
    assert res.attempts[0].dry_run_ok is False
    assert res.attempts[0].error_code == "INVARIANT_VIOLATION"
    assert len(res.attempts[0].invariant_violations) >= 1

    assert res.attempts[1].compiled_ok is True
    assert res.attempts[1].dry_run_ok is True
    assert res.verified_dry_run is True
    assert res.dry_run_merkle_root is not None


def test_llm_repair_loop_exhaustion_returns_unverified_result() -> None:
    """If all max_repair_rounds fail, compile_from_nl returns verified_dry_run=False with full attempt audit."""
    bad_spec = _inject_write_skew_conflict(_make_clean_stock_spec())

    def always_bad_llm(_prompt: str, _feedback: str) -> dict[str, Any]:
        return bad_spec

    res = compile_from_nl(
        "Build a stock market.",
        llm_callable=always_bad_llm,
        max_repair_rounds=2,
        dry_run_ticks=2,
    )

    assert len(res.attempts) == 2
    assert res.verified_dry_run is False
    assert res.compiled_world is None
    assert res.dry_run_merkle_root is None
    assert all(a.error_code == "WRITE_SKEW_CONFLICT" for a in res.attempts)
