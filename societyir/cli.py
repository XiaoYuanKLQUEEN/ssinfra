"""Production CLI Entrypoint for SocietyIR v1.0.

Usage:
    python -m societyir validate <spec.json>
    python -m societyir run <spec.json> [--ticks N] [--verify-r1] [--verify-visit-order]
    python -m societyir lower <spec.json> [--shards S]
    python -m societyir compile-nl "<prompt>" [--dry-run-ticks 3] [--out out.societyir.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from societyir.compiler.desugar import CompileError
from societyir.compiler.nl_compiler import compile_from_nl
from societyir.compiler.validator import CompiledWorld, compile_world
from societyir.schema.types import ExecutionPolicy
from societyir.semantics.engine import InvariantViolationError, ReferenceEngine
from societyir.semantics.ssinfra_lowering import lower_to_ssinfra_plan


def _emit_json(payload: dict[str, Any], *, stream: Any = None, compact: bool = False) -> None:
    """Write JSON output safely across UTF-8 and legacy Windows consoles."""
    target = sys.stdout if stream is None else stream
    indent = None if compact else 2
    text = json.dumps(payload, indent=indent, ensure_ascii=False, sort_keys=False)
    try:
        print(text, file=target)
    except UnicodeEncodeError:
        ascii_text = json.dumps(payload, indent=indent, ensure_ascii=True, sort_keys=False)
        print(ascii_text, file=target)


def _load_spec_file(spec_path: str) -> tuple[Path, dict[str, Any]]:
    path = Path(spec_path)
    if not path.is_file():
        raise FileNotFoundError(f"SocietyIR specification file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"SocietyIR specification must be a JSON object, got {type(raw).__name__}")
    return path, raw


def _cmd_validate(args: argparse.Namespace) -> int:
    path, raw_spec = _load_spec_file(args.spec)
    compiled: CompiledWorld = compile_world(raw_spec)
    report = compiled.effect_report
    summary: dict[str, Any] = {
        "command": "validate",
        "status": "ok",
        "spec_path": str(path),
        "world_id": compiled.world_id,
        "ir_version": compiled.canonical_spec.get("ir_version"),
        "ir_digest": compiled.ir_digest,
        "desugar_count": len(compiled.desugar_trace),
        "execution_order": list(compiled.execution_order),
        "staleness_map": dict(compiled.staleness_map),
        "write_skew_conflicts": len(report.write_skew_conflicts),
        "unit_checks_passed": report.unit_checks_passed,
        "generated_obligations": len(report.generated_obligations),
        "causal_cycles": len(report.causal_cycles),
    }
    _emit_json(summary, compact=bool(args.compact))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    path, raw_spec = _load_spec_file(args.spec)
    compiled = compile_world(raw_spec)

    if args.ticks is not None:
        ticks = int(args.ticks)
    else:
        clock = compiled.canonical_spec.get("clock") or {}
        ticks = int(clock.get("total_ticks", 5)) if isinstance(clock, dict) else 5

    if ticks < 0:
        raise ValueError(f"--ticks must be >= 0, got {ticks}")
    if (args.verify_r1 or args.verify_visit_order) and ticks < 1:
        raise ValueError("--ticks must be >= 1 when --verify-r1 or --verify-visit-order is enabled")

    engine = ReferenceEngine(compiled)
    result = engine.run(ticks=ticks)
    state_digest = engine.complete_state_digest()

    ok = len(result.invariant_violations) == 0
    payload: dict[str, Any] = {
        "command": "run",
        "status": "ok" if ok else "failed",
        "spec_path": str(path),
        "world_id": compiled.world_id,
        "ir_digest": compiled.ir_digest,
        "ticks_run": result.ticks_run,
        "merkle_root": result.merkle_root,
        "complete_state_digest": state_digest,
        "facts_count": result.facts_count,
        "invariant_violations": len(result.invariant_violations),
        "invariant_violation_details": list(result.invariant_violations),
        "elapsed_sec": round(result.elapsed_sec, 6),
    }

    if args.verify_r1:
        replay_engine = ReferenceEngine(
            compiled,
            execution_policy=ExecutionPolicy(replay_profile="R1_EXACT_REPLAY"),
            oracle_tape=result.oracle_tape,
        )
        replay_result = replay_engine.run(ticks=ticks)
        r1_ok = (
            replay_result.merkle_root == result.merkle_root
            and replay_result.trajectory_digests == result.trajectory_digests
            and len(replay_result.invariant_violations) == 0
        )
        payload["r1_replay_verified"] = r1_ok
        payload["r1_replay_merkle_root"] = replay_result.merkle_root
        if not r1_ok:
            ok = False

    if args.verify_visit_order:
        inv_report = ReferenceEngine.verify_agent_visit_order_invariance(
            compiled,
            ticks=ticks,
        )
        vo_ok = bool(
            inv_report.equivalent
            and result.merkle_root == inv_report.merkle_root_sequential
        )
        payload["visit_order_invariance_verified"] = vo_ok
        payload["merkle_root_sequential"] = inv_report.merkle_root_sequential
        payload["merkle_root_reordered"] = inv_report.merkle_root_reordered
        payload["first_divergence_tick"] = inv_report.first_divergence_tick
        if not vo_ok:
            ok = False

    payload["status"] = "ok" if ok else "failed"
    _emit_json(payload, compact=bool(args.compact))
    return 0 if ok else 1


def _cmd_lower(args: argparse.Namespace) -> int:
    path, raw_spec = _load_spec_file(args.spec)
    shards = int(args.shards)
    if shards < 1:
        raise ValueError(f"--shards must be >= 1, got {shards}")

    compiled = compile_world(raw_spec)
    policy = ExecutionPolicy(num_shards=shards, hub_mirroring=True, logical_observation_lag=0)
    plan = lower_to_ssinfra_plan(compiled, policy)
    preconds = plan["schedule_independence_preconditions"]

    preconds_ok = bool(preconds["preconditions_satisfied"])
    payload: dict[str, Any] = {
        "command": "lower",
        "status": "ok" if preconds_ok else "failed",
        "spec_path": str(path),
        "world_id": compiled.world_id,
        "ir_digest": compiled.ir_digest,
        "num_shards": shards,
        "strictest_staleness_class": plan["strictest_staleness_class"],
        "effective_max_staleness_S": plan["effective_max_staleness_S"],
        "execution_order": plan["shard_plan"]["execution_order"],
        "consistency_contracts": plan["consistency_contracts"],
        "layer_weights": plan["shard_plan"]["layer_weights"],
        "hub_mirrors": plan["hub_mirrors"],
        "preconditions_satisfied": preconds_ok,
        "warnings": list(preconds["warnings"]),
    }
    _emit_json(payload, compact=bool(args.compact))
    return 0 if preconds_ok else 1


def _cmd_compile_nl(args: argparse.Namespace) -> int:
    dry_run_ticks = int(args.dry_run_ticks)
    if dry_run_ticks < 1:
        raise ValueError(f"--dry-run-ticks must be >= 1 for dry-run verification, got {dry_run_ticks}")

    nl_res = compile_from_nl(args.prompt, dry_run_ticks=dry_run_ticks)
    out_path_str: str | None = None

    if args.out and nl_res.compiled_world is not None:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(nl_res.compiled_world.raw_spec, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        out_path_str = str(out_path)

    ok = bool(nl_res.verified_dry_run and nl_res.compiled_world is not None)
    payload: dict[str, Any] = {
        "command": "compile-nl",
        "status": "ok" if ok else "failed",
        "domain_archetype": nl_res.domain_archetype,
        "world_id": nl_res.compiled_world.world_id if nl_res.compiled_world is not None else None,
        "extracted_params": nl_res.extracted_params,
        "ir_digest": nl_res.compiled_world.ir_digest if nl_res.compiled_world is not None else None,
        "verified_dry_run": nl_res.verified_dry_run,
        "dry_run_ticks": dry_run_ticks,
        "dry_run_merkle_root": nl_res.dry_run_merkle_root,
        "out_path": out_path_str,
    }
    _emit_json(payload, compact=bool(args.compact))
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m societyir",
        description="SocietyIR v1.0 compiler, reference simulator, distributed lowerer, and NL compiler CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. validate
    p_val = sub.add_parser(
        "validate",
        help="Run the 8-stage static SocietyIR compiler and print verification summary.",
    )
    p_val.add_argument("spec", help="Path to a .societyir.json world specification file.")
    p_val.add_argument("--compact", action="store_true", help="Emit single-line compact JSON.")
    p_val.set_defaults(func=_cmd_validate)

    # 2. run
    p_run = sub.add_parser(
        "run",
        help="Compile and execute a SocietyIR world on ReferenceEngine with optional R1 & visit-order checks.",
    )
    p_run.add_argument("spec", help="Path to a .societyir.json world specification file.")
    p_run.add_argument(
        "--ticks",
        type=int,
        default=None,
        help="Number of logical ticks to execute (defaults to clock.total_ticks or 5).",
    )
    p_run.add_argument(
        "--verify-r1",
        action="store_true",
        help="Verify R1 bit-exact OracleTape replay against the primary trajectory.",
    )
    p_run.add_argument(
        "--verify-visit-order",
        action="store_true",
        help="Verify Theorem 1 agent visit-order invariance (sequential vs reversed/shuffled).",
    )
    p_run.add_argument("--compact", action="store_true", help="Emit single-line compact JSON.")
    p_run.set_defaults(func=_cmd_run)

    # 3. lower
    p_low = sub.add_parser(
        "lower",
        help="Compile and lower a SocietyIR world into an ssinfra distributed execution plan.",
    )
    p_low.add_argument("spec", help="Path to a .societyir.json world specification file.")
    p_low.add_argument(
        "--shards",
        type=int,
        default=4,
        help="Target shard count for ssinfra distributed execution (default: 4).",
    )
    p_low.add_argument("--compact", action="store_true", help="Emit single-line compact JSON.")
    p_low.set_defaults(func=_cmd_lower)

    # 4. compile-nl
    p_nl = sub.add_parser(
        "compile-nl",
        help="Compile a Chinese/English natural-language prompt into a verified SocietyIR v1.0 world.",
    )
    p_nl.add_argument("prompt", help="Natural-language experiment description (ZH or EN).")
    p_nl.add_argument(
        "--dry-run-ticks",
        type=int,
        default=3,
        help="Number of ReferenceEngine dry-run verification ticks (default: 3).",
    )
    p_nl.add_argument(
        "--out",
        default=None,
        help="Optional output path to write the verified .societyir.json specification.",
    )
    p_nl.add_argument("--compact", action="store_true", help="Emit single-line compact JSON.")
    p_nl.set_defaults(func=_cmd_compile_nl)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning an integer POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except CompileError as exc:
        _emit_json(
            {
                "command": args.command,
                "status": "error",
                "error_type": "CompileError",
                "error_code": exc.code,
                "error_path": exc.path,
                "error_message": exc.message,
            },
            stream=sys.stderr,
        )
        return 1
    except InvariantViolationError as exc:
        _emit_json(
            {
                "command": args.command,
                "status": "error",
                "error_type": type(exc).__name__,
                "tick": exc.tick,
                "violations": list(exc.violations),
            },
            stream=sys.stderr,
        )
        return 1
    except Exception as exc:
        _emit_json(
            {
                "command": getattr(args, "command", None),
                "status": "error",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            },
            stream=sys.stderr,
        )
        return 1


__all__ = ["build_parser", "main"]
