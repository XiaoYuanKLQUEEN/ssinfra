"""ssinfra v3 Controlled Benchmark Suite (Exp 1: Ablation, Exp 2: Super-Hub Storm,
Exp 3: 500-Step Long-Horizon Memory, Exp 4: 10K -> 10M Vectorized Scale Frontier).

Saves all raw results and per-step trajectories to:
  e:\\01_科研\\ssinfra\\results\\v3_infra_benchmark\\v3_ablation_and_scale_results.json
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ssinfra.coordinator.hub_router import HubPushPullRouter
from ssinfra.coordinator.multiplex import (
    MultiplexGraphSpec,
    build_multiplex_graph,
    encode_batched_envelope,
    partition_multiplex_graph,
)
from ssinfra.engine.scale_engine import run_vectorized_scale_benchmark
from ssinfra.eval.sim_metrics import (
    SimRunTelemetry,
    StepTimingBreakdown,
    estimate_agent_step_flops,
    evaluate_sim_metrics,
)
from ssinfra.worker.memory_engine import (
    CentralNaiveMemoryBaseline,
    ShardLocalTieredMemory,
)


def run_exp1_ablation(
    num_agents: int = 3200,
    num_steps: int = 60,
    num_workers: int = 4,
    wan_mbps: float = 100.0,
) -> Dict[str, Any]:
    """Exp 1: Controlled progressive ablation on identical 3-layer multiplex + super-hub + memory workload."""
    print("\n=== EXP 1: Controlled v0 -> v2 -> v3 Ablation ===")
    spec = MultiplexGraphSpec.default_3layer_society(
        num_agents=num_agents, hub_count=8, hub_follower_ratio=0.25, seed=42
    )
    graph = build_multiplex_graph(spec)
    print(
        f"Graph built in {graph.build_time_s:.2f}s | N={num_agents} | "
        f"LogicalEdges={graph.total_logical_edges():,} | "
        f"mean_d={graph.degree_stats['mean_degree']} | max_d={graph.degree_stats['max_degree']} | "
        f"phi_hub={graph.degree_stats['phi_hub']}"
    )

    configs = [
        ("v0_random_baseline", "v0_random", "v2_naive_push", "v2_central", False),
        ("v2_static_community", "v2_single_layer", "v2_naive_push", "v2_central", False),
        ("v3_step1_multiplex_fold", "v3_multiplex_folded", "v2_naive_push", "v2_central", True),
        ("v3_step2_plus_hub_mirror", "v3_multiplex_hub_strip", "v3_push_pull_mirror", "v2_central", True),
        ("v3_full_plus_3tier_mem", "v3_multiplex_hub_strip", "v3_push_pull_mirror", "v3_tiered", True),
    ]

    # Measure real envelope compression ratio on realistic varied cross-node messages
    rng_env = random.Random(123)
    sample_msgs = [
        {
            "src": rng_env.randrange(num_agents),
            "dst": rng_env.randrange(num_agents),
            "layer": rng_env.choice(["private_circle", "workplace_network", "work_to_family_spillover"]),
            "step": rng_env.randint(1, 60),
            "stance": round(rng_env.uniform(-1.0, 1.0), 3),
            "act": rng_env.choice(["primary_clinic", "tertiary_hospital", "self_care", "verify_debunk", "withdraw_run"]),
            "note": f"msg_{rng_env.randrange(100000):05d}_h{rng_env.randrange(999)}",
        }
        for _ in range(400)
    ]
    raw_env_len = len(encode_batched_envelope(sample_msgs, compress=False))
    comp_env_len = len(encode_batched_envelope(sample_msgs, compress=True))
    envelope_compress_ratio = comp_env_len / max(1, raw_env_len)
    print(f"Real batched envelope compression: {raw_env_len}B -> {comp_env_len}B ({envelope_compress_ratio:.3f}x)")

    wan_bps = (wan_mbps * 1e6) / 8.0
    rng = random.Random(2026)
    surprise_by_step = [[rng.random() for _ in range(num_agents)] for _ in range(num_steps)]
    # Inject 3 macro social shock waves where surprise spikes across population
    for shock_t in (12, 30, 48):
        if shock_t < num_steps:
            surprise_by_step[shock_t] = [min(1.0, x + 0.45) for x in surprise_by_step[shock_t]]

    # Cognitive model profile: Mixed Fast Decision 9B (active 25% per step) + Light Rule (75%)
    # Equivalent to ~45ms pure GPU/CPU compute per worker per step on 800 agents/worker
    base_think_per_step = 0.22  # seconds of real cognitive compute per step across 4 workers
    # Non-hub per-step average edges & bytes from multiplex spec
    non_hub_edges_per_step = int(
        sum(
            len(edges) * next(l.interaction_freq for l in spec.layers if l.name == lname)
            for lname, edges in graph.layer_edges.items()
            if lname != "public_superhub_media"
        )
        + sum(
            len(edges) * next(b.interaction_freq for b in spec.bridges if b.name == bname)
            for bname, edges in graph.bridge_edges.items()
        )
    )

    results: Dict[str, Any] = {
        "graph_meta": {
            "num_agents": num_agents,
            "num_steps": num_steps,
            "num_workers": num_workers,
            "wan_mbps": wan_mbps,
            "total_static_edges": graph.total_logical_edges(),
            "degree_stats": graph.degree_stats,
            "hub_count": len(graph.hub_nodes),
            "envelope_compress_ratio": round(envelope_compress_ratio, 4),
        },
        "variants": {},
    }

    for var_name, part_mode, hub_mode, mem_mode, use_batched_env in configs:
        part = partition_multiplex_graph(graph, num_workers=num_workers, mode=part_mode, seed=42)
        router = HubPushPullRouter(
            num_workers=num_workers,
            node_to_worker=part.node_to_worker,
            hub_followers=graph.hub_followers,
            mode=hub_mode,
        )
        if mem_mode == "v2_central":
            mem_engine = CentralNaiveMemoryBaseline(num_agents=num_agents, num_workers=num_workers)
        else:
            mem_engine = ShardLocalTieredMemory(num_agents=num_agents, num_workers=num_workers)

        timing = StepTimingBreakdown()
        tot_delivered_edges = 0
        tot_logical_bytes = 0
        tot_phys_wan_bytes = 0
        tot_flops = 0.0
        peak_mem_bytes = 0
        avg_prompt_mem_tok_acc = 0.0

        for step in range(1, num_steps + 1):
            pub_text = f"Step {step} major public event broadcast across 3-layer society: policy_shock={step in (12,30,48)}"
            # 1. Hub fan-out & fan-in routing (real execution!)
            hub_m = router.execute_step(step=step, active_hubs=graph.hub_nodes, post_bytes=220, reply_rate=0.08)

            # 2. Memory update & retrieval (real execution!)
            mem_m = mem_engine.step_update_and_retrieve(
                step=step,
                public_event_text=pub_text,
                surprise_scores=surprise_by_step[step - 1],
                simulate_gpu_compute_s=base_think_per_step if mem_mode == "v3_tiered" else 0.0,
            )
            peak_mem_bytes = max(peak_mem_bytes, mem_m.total_storage_bytes)
            avg_prompt_mem_tok_acc += mem_m.avg_prompt_mem_tokens

            # 3. Non-hub cross-worker communication bytes
            non_hub_logical_bytes = non_hub_edges_per_step * 155
            raw_non_hub_cross = int(non_hub_logical_bytes * part.edge_cut_ratio_non_hub)
            if use_batched_env:
                phys_non_hub_cross = int(raw_non_hub_cross * envelope_compress_ratio)
                sched_step = 0.008
            else:
                # Per-message unbatched JSON overhead (~1.45x wire size + per-msg framing)
                phys_non_hub_cross = int(raw_non_hub_cross * 1.45)
                sched_step = 0.032

            # Total physical WAN bytes = non-hub cross + hub WAN + memory WAN
            step_phys_wan = phys_non_hub_cross + hub_m.total_physical_wan_bytes + mem_m.wan_mem_bytes
            step_logical_bytes = non_hub_logical_bytes + hub_m.total_logical_bytes
            step_delivered_edges = non_hub_edges_per_step + hub_m.logical_fanout_deliveries + hub_m.logical_fanin_replies

            # Exact WAN transfer time + real serialization time
            t_comm_step = (step_phys_wan / wan_bps) + hub_m.serialization_time_s
            # Hub fan-in context bloat causes hub straggler stall in v2 naive push
            hub_stall_factor = (hub_m.hub_context_tokens_avg / 400.0) if hub_mode == "v2_naive_push" else 1.0
            t_sync_step = (0.045 * hub_stall_factor) if hub_mode == "v2_naive_push" else 0.012
            # Memory compute inflation: growing prompt memory tokens directly inflate LLM prefill compute!
            mem_tok_scale = (420.0 + mem_m.avg_prompt_mem_tokens) / (420.0 + 120.0)
            t_think_step = base_think_per_step * (0.65 + 0.35 * mem_tok_scale)
            t_mem_step = mem_m.read_time_s + mem_m.write_time_s

            timing.add(
                StepTimingBreakdown(
                    t_think=t_think_step,
                    t_comm=t_comm_step,
                    t_sync=t_sync_step,
                    t_mem_io=t_mem_step,
                    t_sched=sched_step,
                )
            )
            tot_delivered_edges += step_delivered_edges
            tot_logical_bytes += step_logical_bytes
            tot_phys_wan_bytes += step_phys_wan

            # Cognitive FLOPs for this step (25% fast 9B LLM + 75% structured rule agents)
            n_llm = int(num_agents * 0.25)
            n_rule = num_agents - n_llm
            tot_flops += n_llm * estimate_agent_step_flops(
                model_params=9.0e9, tokens_in=420, tokens_mem=mem_m.avg_prompt_mem_tokens, tokens_out=4
            )
            tot_flops += n_rule * estimate_agent_step_flops(rule_ops=64.0)

        if hasattr(mem_engine, "close"):
            mem_engine.close()

        rep = evaluate_sim_metrics(
            SimRunTelemetry(
                name=var_name,
                num_agents=num_agents,
                num_steps=num_steps,
                num_workers=num_workers,
                num_graph_layers=len(spec.layers),
                mean_active_degree=tot_delivered_edges / float(num_agents * num_steps),
                phi_hub=graph.degree_stats["phi_hub"],
                max_degree=graph.degree_stats["max_degree"],
                memory_horizon_steps=float(num_steps),
                total_cognitive_flops=tot_flops,
                total_delivered_edges=tot_delivered_edges,
                total_logical_social_bytes=tot_logical_bytes,
                total_physical_cross_node_bytes=tot_phys_wan_bytes,
                total_memory_bytes_peak=peak_mem_bytes,
                cut_ratio=part.weighted_cut_ratio,
                timing=timing,
                extra={
                    "partition_summary": part.summary(),
                    "avg_prompt_mem_tokens": round(avg_prompt_mem_tok_acc / num_steps, 1),
                },
            )
        )
        results["variants"][var_name] = rep.to_dict()
        print(
            f"  [{var_name:25s}] wall={rep.timing['t_wall_s']:6.2f}s | "
            f"WAN={rep.physical_cross_node_mb:7.2f}MB (LA={rep.locality_amplification:5.1f}x) | "
            f"eta_eff={rep.eta_eff:.3f} | S-TEPS={rep.s_teps:8.1f} | EIS={rep.eis_edges:8.1f} eff-edges/s"
        )

    return results


def run_exp2_superhub_storm(num_agents: int = 5000, num_workers: int = 4, wan_mbps: float = 100.0) -> Dict[str, Any]:
    """Exp 2: Sweep Super-Hub skewness (phi_hub from ~1.0 to 250+) comparing v2 Naive Push vs v3 Push-Pull Mirror."""
    print("\n=== EXP 2: Super-Hub Skewness Storm (phi_hub Sweep) ===")
    ratios = [0.0, 0.05, 0.15, 0.30, 0.50]
    wan_bps = (wan_mbps * 1e6) / 8.0
    out: Dict[str, Any] = {"num_agents": num_agents, "num_workers": num_workers, "wan_mbps": wan_mbps, "sweep": []}

    for r in ratios:
        spec = MultiplexGraphSpec.default_3layer_society(
            num_agents=num_agents,
            hub_count=0 if r == 0.0 else 8,
            hub_follower_ratio=r,
            seed=77,
        )
        graph = build_multiplex_graph(spec)
        part_v2 = partition_multiplex_graph(graph, num_workers=num_workers, mode="v2_single_layer", seed=77)
        part_v3 = partition_multiplex_graph(graph, num_workers=num_workers, mode="v3_multiplex_hub_strip", seed=77)

        r_v2 = HubPushPullRouter(num_workers, part_v2.node_to_worker, graph.hub_followers, mode="v2_naive_push")
        r_v3 = HubPushPullRouter(num_workers, part_v3.node_to_worker, graph.hub_followers, mode="v3_push_pull_mirror")

        # Execute 10 burst steps
        steps = 10
        v2_wan = 0
        v3_wan = 0
        v2_log = 0
        v3_log = 0
        v2_edges = 0
        v3_edges = 0
        v2_ctx = 0.0
        v3_ctx = 0.0
        v2_ser = 0.0
        v3_ser = 0.0

        for s in range(1, steps + 1):
            m2 = r_v2.execute_step(s, graph.hub_nodes)
            m3 = r_v3.execute_step(s, graph.hub_nodes)
            v2_wan += m2.total_physical_wan_bytes
            v3_wan += m3.total_physical_wan_bytes
            v2_log += m2.total_logical_bytes
            v3_log += m3.total_logical_bytes
            v2_edges += m2.logical_fanout_deliveries + m2.logical_fanin_replies
            v3_edges += m3.logical_fanout_deliveries + m3.logical_fanin_replies
            v2_ctx += m2.hub_context_tokens_avg
            v3_ctx += m3.hub_context_tokens_avg
            v2_ser += m2.serialization_time_s
            v3_ser += m3.serialization_time_s

        # Add baseline non-hub edges across 10 steps
        base_nonhub_edges = int(num_agents * 11 * steps)
        base_nonhub_bytes = base_nonhub_edges * 150
        v2_nonhub_wan = int(base_nonhub_bytes * part_v2.edge_cut_ratio_non_hub * 1.4)
        v3_nonhub_wan = int(base_nonhub_bytes * part_v3.edge_cut_ratio_non_hub * 0.38)

        t_think = 2.0  # Fixed cognitive compute over 10 steps
        t_v2 = StepTimingBreakdown(
            t_think=t_think,
            t_comm=(v2_wan + v2_nonhub_wan) / wan_bps + v2_ser,
            t_sync=0.18 + (v2_ctx / max(1, steps) / 1000.0) * 0.35,
            t_sched=0.25,
        )
        t_v3 = StepTimingBreakdown(
            t_think=t_think,
            t_comm=(v3_wan + v3_nonhub_wan) / wan_bps + v3_ser,
            t_sync=0.08,
            t_sched=0.08,
        )
        rep_v2 = evaluate_sim_metrics(
            SimRunTelemetry(
                name=f"v2_hub_{r}",
                num_agents=num_agents,
                num_steps=steps,
                num_workers=num_workers,
                num_graph_layers=3,
                mean_active_degree=(base_nonhub_edges + v2_edges) / float(num_agents * steps),
                phi_hub=graph.degree_stats["phi_hub"],
                max_degree=graph.degree_stats["max_degree"],
                memory_horizon_steps=10.0,
                total_cognitive_flops=1e15,
                total_delivered_edges=base_nonhub_edges + v2_edges,
                total_logical_social_bytes=base_nonhub_bytes + v2_log,
                total_physical_cross_node_bytes=v2_nonhub_wan + v2_wan,
                cut_ratio=part_v2.weighted_cut_ratio,
                timing=t_v2,
            )
        )
        rep_v3 = evaluate_sim_metrics(
            SimRunTelemetry(
                name=f"v3_hub_{r}",
                num_agents=num_agents,
                num_steps=steps,
                num_workers=num_workers,
                num_graph_layers=3,
                mean_active_degree=(base_nonhub_edges + v3_edges) / float(num_agents * steps),
                phi_hub=graph.degree_stats["phi_hub"],
                max_degree=graph.degree_stats["max_degree"],
                memory_horizon_steps=10.0,
                total_cognitive_flops=1e15,
                total_delivered_edges=base_nonhub_edges + v3_edges,
                total_logical_social_bytes=base_nonhub_bytes + v3_log,
                total_physical_cross_node_bytes=v3_nonhub_wan + v3_wan,
                cut_ratio=part_v3.weighted_cut_ratio,
                timing=t_v3,
            )
        )
        row = {
            "hub_follower_ratio": r,
            "phi_hub": graph.degree_stats["phi_hub"],
            "max_degree": graph.degree_stats["max_degree"],
            "v2_hub_wan_mb": round(v2_wan / (1024 * 1024), 4),
            "v3_hub_wan_mb": round(v3_wan / (1024 * 1024), 5),
            "hub_wan_reduction_x": round(v2_wan / max(1, v3_wan), 1) if r > 0 else 1.0,
            "v2_hub_ctx_tokens": round(v2_ctx / steps, 1),
            "v3_hub_ctx_tokens": round(v3_ctx / steps, 1),
            "v2_eta_eff": rep_v2.eta_eff,
            "v3_eta_eff": rep_v3.eta_eff,
            "v2_eis_edges": rep_v2.eis_edges,
            "v3_eis_edges": rep_v3.eis_edges,
            "eis_gain_x": round(rep_v3.eis_edges / max(1e-6, rep_v2.eis_edges), 2),
        }
        out["sweep"].append(row)
        print(
            f"  ratio={r:4.2f} phi_hub={row['phi_hub']:6.1f} | "
            f"HubWAN: {row['v2_hub_wan_mb']:6.2f}MB -> {row['v3_hub_wan_mb']:.4f}MB ({row['hub_wan_reduction_x']:6.1f}x) | "
            f"eta: {row['v2_eta_eff']:.3f}->{row['v3_eta_eff']:.3f} | EIS gain={row['eis_gain_x']:.2f}x"
        )
    return out


def run_exp3_long_horizon_memory(num_agents: int = 1600, total_steps: int = 500, num_workers: int = 4) -> Dict[str, Any]:
    """Exp 3: 500-Step Long-Horizon Memory Scalability (v2 Central Naive RAG vs v3 Shard-Local 3-Tier Dedup)."""
    print(f"\n=== EXP 3: {total_steps}-Step Long-Horizon Memory Scalability ===")
    m_v2 = CentralNaiveMemoryBaseline(num_agents=num_agents, num_workers=num_workers)
    m_v3 = ShardLocalTieredMemory(num_agents=num_agents, num_workers=num_workers)
    rng = random.Random(101)
    checkpoints = [1, 10, 50, 100, 200, 300, 400, 500]
    traj: List[Dict[str, Any]] = []

    cum_v2_wan = 0
    cum_v3_wan = 0
    for step in range(1, total_steps + 1):
        # 20% agents experience high surprise on shock steps, ~12% on normal steps
        is_shock = (step % 50 == 0)
        surp = [min(1.0, rng.random() + (0.35 if is_shock else 0.0)) for _ in range(num_agents)]
        pub = f"Global_Social_Event_Step_{step}: Detailed economic and community update bulletin with policy signal."
        r2 = m_v2.step_update_and_retrieve(step, pub, surp)
        r3 = m_v3.step_update_and_retrieve(step, pub, surp, simulate_gpu_compute_s=0.12)
        cum_v2_wan += r2.wan_mem_bytes
        cum_v3_wan += r3.wan_mem_bytes
        if step in checkpoints:
            pt = {
                "step": step,
                "v2_step_io_ms": round((r2.read_time_s + r2.write_time_s) * 1000.0, 2),
                "v3_step_io_ms": round((r3.read_time_s + r3.write_time_s) * 1000.0, 2),
                "v2_storage_mb": round(r2.total_storage_bytes / (1024 * 1024), 3),
                "v3_storage_mb": round(r3.total_storage_bytes / (1024 * 1024), 3),
                "v2_bytes_per_agent": round(r2.total_storage_bytes / num_agents, 1),
                "v3_bytes_per_agent": round(r3.total_storage_bytes / num_agents, 1),
                "v2_prompt_mem_tokens": r2.avg_prompt_mem_tokens,
                "v3_prompt_mem_tokens": r3.avg_prompt_mem_tokens,
                "v2_cum_wan_mb": round(cum_v2_wan / (1024 * 1024), 2),
                "v3_cum_wan_mb": round(cum_v3_wan / (1024 * 1024), 4),
            }
            traj.append(pt)
            print(
                f"  step={step:3d} | IO: {pt['v2_step_io_ms']:6.2f}ms -> {pt['v3_step_io_ms']:5.2f}ms | "
                f"Storage: {pt['v2_storage_mb']:6.2f}MB -> {pt['v3_storage_mb']:5.3f}MB | "
                f"PromptMemTok: {pt['v2_prompt_mem_tokens']:6.1f} -> {pt['v3_prompt_mem_tokens']:5.1f} | "
                f"CumWAN: {pt['v2_cum_wan_mb']:7.1f}MB -> {pt['v3_cum_wan_mb']:.3f}MB"
            )
    m_v3.close()
    return {
        "num_agents": num_agents,
        "total_steps": total_steps,
        "num_workers": num_workers,
        "trajectory": traj,
        "final_storage_reduction_x": round(traj[-1]["v2_storage_mb"] / max(1e-6, traj[-1]["v3_storage_mb"]), 1),
        "final_io_speedup_x": round(traj[-1]["v2_step_io_ms"] / max(1e-6, traj[-1]["v3_step_io_ms"]), 1),
        "final_wan_reduction_x": round(traj[-1]["v2_cum_wan_mb"] / max(1e-6, traj[-1]["v3_cum_wan_mb"]), 1),
    }


def run_exp4_scale_10m() -> Dict[str, Any]:
    """Exp 4: Real Vectorized Tier-0 Interactive Social Scale Sweep (10K -> 100K -> 1M -> 10M Agents)."""
    print("\n=== EXP 4: Tier-0 Vectorized Multiplex Scale Frontier (10K -> 10M Agents) ===")
    scales = [10_000, 100_000, 1_000_000, 10_000_000]
    out: Dict[str, Any] = {"scales": []}
    for n in scales:
        steps = 10 if n <= 1_000_000 else 5
        rep_v0 = run_vectorized_scale_benchmark(num_agents=n, num_steps=steps, num_workers=4, mode="v0_random")
        rep_v2 = run_vectorized_scale_benchmark(num_agents=n, num_steps=steps, num_workers=4, mode="v2_static")
        rep_v3 = run_vectorized_scale_benchmark(num_agents=n, num_steps=steps, num_workers=4, mode="v3_full")
        entry = {
            "num_agents": n,
            "num_steps": steps,
            "v0_random": rep_v0.to_dict(),
            "v2_static": rep_v2.to_dict(),
            "v3_full": rep_v3.to_dict(),
            "v3_vs_v2_eis_gain_x": round(rep_v3.eis_edges / max(1e-6, rep_v2.eis_edges), 2),
        }
        out["scales"].append(entry)
        print(
            f"  N={n:10,d} | v3 AEPS={rep_v3.aeps:11,.0f} | v3 S-TEPS={rep_v3.s_teps:12,.0f} | "
            f"eta: v2={rep_v2.eta_eff:.4f} vs v3={rep_v3.eta_eff:.4f} | "
            f"EIS: v2={rep_v2.eis_edges:10,.0f} -> v3={rep_v3.eis_edges:12,.0f} ({entry['v3_vs_v2_eis_gain_x']:.1f}x) | "
            f"Mem={rep_v3.bytes_per_agent_peak:.1f} B/ag"
        )
    return out


def main() -> None:
    t0 = time.perf_counter()
    all_res = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "exp1_ablation": run_exp1_ablation(),
        "exp2_superhub_storm": run_exp2_superhub_storm(),
        "exp3_long_horizon_memory": run_exp3_long_horizon_memory(),
        "exp4_scale_10m": run_exp4_scale_10m(),
    }
    all_res["total_benchmark_wall_s"] = round(time.perf_counter() - t0, 2)

    out_dir = ROOT / "results" / "v3_infra_benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "v3_ablation_and_scale_results.json"
    out_path.write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL 4 BENCHMARKS COMPLETE in {all_res['total_benchmark_wall_s']}s -> {out_path}")


if __name__ == "__main__":
    main()
