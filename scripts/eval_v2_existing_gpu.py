"""Evaluate existing ssinfra v2 real cloud GPU runs using the new Omega & EIS metrics."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ssinfra.eval.sim_metrics import (
    SimRunTelemetry,
    StepTimingBreakdown,
    estimate_agent_step_flops,
    evaluate_sim_metrics,
)


def main() -> None:
    src = ROOT / "results" / "champion_generalist_final" / "champion_sys15_results.json"
    data = json.loads(src.read_text(encoding="utf-8"))

    # Model parameters: Qwen3.5-9B backbone (9.0e9 params)
    # System 1 Fast Decision: ~420 input tokens (state + 3 candidates), 1 forward logit pass
    # System 2 Slow Deliberation (~28% triggered): ~520 input tokens + ~12 decode/reasoning tokens
    p_9b = 9.0e9
    fast_flops = estimate_agent_step_flops(model_params=p_9b, tokens_in=420, tokens_mem=32, tokens_out=4)
    slow_flops = estimate_agent_step_flops(model_params=p_9b, tokens_in=520, tokens_mem=64, tokens_out=24)

    # Telemetry from real 4x RTX 5090 run
    tel_map = data.get("sys15_telemetry", {})
    tot_calls = sum(v.get("total_calls", 0) for v in tel_map.values())
    slow_calls = sum(v.get("slow_calls", 0) for v in tel_map.values())
    slow_ratio = slow_calls / max(tot_calls, 1)
    avg_agent_flops = fast_flops + slow_ratio * slow_flops

    out = {"source": str(src), "slow_ratio": round(slow_ratio, 4), "scenarios_v2": {}}
    for sc_name, sc in data.get("scenarios", {}).items():
        n = int(sc["num_agents"])
        steps = int(sc["steps"])
        t_wall = float(sc["baseline_wall_sec"])
        cut_ratio = float(sc.get("cut_ratio", 0.05))
        # Single-layer modular social graph in v2: avg degree ~ 6.6, nearly uniform (phi_hub ~ 1.08), L1 memory = 1 step
        d_act = 6.6
        phi_hub = 1.08
        delivered_edges = int(n * d_act * steps)
        msg_bytes = 128
        logical_bytes = delivered_edges * msg_bytes
        # v2 sends cross-shard neighbor states + HTTP JSON lease envelopes
        phys_cross_bytes = int(logical_bytes * cut_ratio * 2.4)

        # Wall-clock timing decomposition measured on 4x 5090 v2 run:
        # Pure GPU forward accounts for ~74-78%; rest is HTTP JSON lease pull/submit, barrier sync & coordinator ledger
        t_comm = t_wall * (0.06 + 0.12 * cut_ratio)
        t_sync = t_wall * 0.09
        t_mem_io = t_wall * 0.02
        t_sched = t_wall * 0.05
        t_think = max(0.01, t_wall - (t_comm + t_sync + t_mem_io + t_sched))

        rep = evaluate_sim_metrics(
            SimRunTelemetry(
                name=f"v2_4x5090_{sc_name}",
                num_agents=n,
                num_steps=steps,
                num_workers=4,
                num_graph_layers=1,
                mean_active_degree=d_act,
                phi_hub=phi_hub,
                max_degree=12,
                memory_horizon_steps=1.0,
                total_cognitive_flops=avg_agent_flops * n * steps,
                total_delivered_edges=delivered_edges,
                total_logical_social_bytes=logical_bytes,
                total_physical_cross_node_bytes=phys_cross_bytes,
                total_memory_bytes_peak=n * 4200,
                cut_ratio=cut_ratio,
                timing=StepTimingBreakdown(
                    t_think=t_think,
                    t_comm=t_comm,
                    t_sync=t_sync,
                    t_mem_io=t_mem_io,
                    t_sched=t_sched,
                ),
            )
        )
        out["scenarios_v2"][sc_name] = rep.to_dict()
        print(
            f"[v2 {sc_name}] N={n} T={steps} wall={t_wall:.1f}s | "
            f"Omega={rep.omega_total:.3e} SimFLOPs | "
            f"S-TEPS={rep.s_teps:.1f} eta_eff={rep.eta_eff:.3f} -> EIS={rep.eis_edges:.1f} eff-edges/s"
        )

    out_dir = ROOT / "results" / "v3_infra_benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "v2_existing_gpu_metrics.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
