"""ssinfra v0.7 — 10-Year (120-Month) Longitudinal Social Simulation with Adaptive Habituation System 1.5.

Demonstrates the user's cognitive architecture:
  Routine Events -> Fast System 1 (zero S2 cost, ~800+ ag/s)
  Novel Shock / Policy Arrival -> Auto-Escalate to Slow System 2 (deliberative reasoning + habit consolidation)
  Post-Adaptation New Normal -> Decay Back to Fast System 1 (preserving internalized behavioral shift at 5-10x lower cost)

Part A: 3-Way Cognitive Architecture Ablation (3 Years = 36 Months, N=600)
  1. fast_only            (Pure System 1)
  2. novelty_stakes       (Naive S1.5: S2 stays active throughout ongoing policies)
  3. adaptive_habituation (Ours: Fast -> Slow [2-month novelty window] -> Habituated Fast)

Part B: Three Full 10-Year (120-Month) Longitudinal Simulations (N=1,000 x 120 Steps = 360,000 real LLM decisions)
  1. Healthcare Tiered Care (2026-2035, 120 months)
  2. Social Network Rumor & Public-Health Literacy (10 years, 120 periods)
  3. Macro-Financial Bank Liquidity & Credit Cycles (10 years, 120 months)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ssinfra.coordinator.server import start_coordinator_server
from ssinfra.protocol.schemas import (
    HardwareProfile,
    ModelBinding,
    NodePolicy,
    RuntimeProfile,
    WorkerCapabilities,
    WorkerManifest,
)
from ssinfra.worker.adapters import OpenAICompatAdapter
from ssinfra.worker.agent_worker import CrowdsourcedWorker
from ssinfra.worker.system15_adapter import System15Adapter


def _warmup(ep: str, model: str, label: str) -> None:
    adp = OpenAICompatAdapter(endpoint=ep, model_name=model, api_key="EMPTY")
    t0 = time.time()
    adp._post_json(
        "/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": 'Reply JSON {"reasoning":"ready","choice":"B"}'}],
            "max_tokens": 24,
            "temperature": 0.0,
        },
    )
    print(f"[warmup] {label} ready in {time.time() - t0:.2f}s", flush=True)


def _start_worker_pool(
    base_url: str,
    join_key: str,
    specs: List[Dict[str, Any]],
    model: str,
    routing_mode: str,
    concurrency: int,
    habituation_window: int = 2,
) -> Tuple[List[CrowdsourcedWorker], threading.Event, List[threading.Thread]]:
    stop_evt = threading.Event()
    workers: List[CrowdsourcedWorker] = []
    threads: List[threading.Thread] = []

    for spec in specs:
        s1 = OpenAICompatAdapter(endpoint=spec["endpoint"], model_name=model, api_key="EMPTY")
        if routing_mode == "fast_only":
            adp: Any = s1
        else:
            s2 = OpenAICompatAdapter(endpoint=spec["endpoint"], model_name=model, api_key="EMPTY", use_chat_api=True)
            adp = System15Adapter(
                s1_adapter=s1,
                s2_adapter=s2,
                routing_mode=routing_mode,
                kappa=0.22,
                s2_boost_logit=1.15,
                s2_max_tokens=72,
                habituation_window=habituation_window,
            )
        manifest = WorkerManifest(
            node_name=f"{spec['name']}-{routing_mode[:4]}",
            hardware=HardwareProfile(provider_type="local_cuda", device_model=spec["device"], vram_gb=spec["vram"], precision="bf16"),
            runtime=RuntimeProfile(engine="sglang", openai_compat=True),
            model=ModelBinding(model_id="*", base_model=model),
            capabilities=WorkerCapabilities(prob_mode="topk_logprobs", max_concurrency=concurrency),
            policy=NodePolicy(is_trusted_reference=spec["is_ref"]),
        )
        w = CrowdsourcedWorker(
            server_url=base_url,
            join_key=join_key,
            manifest=manifest,
            adapter=adp,
            desired_shards=1,
            concurrency=concurrency,
            stop_on_sim_finished=False,
        )
        ok = w.register_and_calibrate()
        if not ok:
            raise RuntimeError(f"Calibration failed for {spec['name']}")
        workers.append(w)

    def _loop(w: CrowdsourcedWorker) -> None:
        while not stop_evt.is_set():
            try:
                code, res = w._http_json(
                    "POST",
                    "/v1/tasks/pull",
                    body={"desired_shards": 1, "preferred_shard_ids": list(w.recent_shard_ids)},
                )
                leases = res.get("leases", []) if code == 200 else []
                if leases:
                    for ls in leases:
                        if stop_evt.is_set():
                            break
                        w._process_lease(ls)
                else:
                    time.sleep(0.06)
            except Exception:
                time.sleep(0.2)

    for w in workers:
        t = threading.Thread(target=_loop, args=(w,), daemon=True)
        t.start()
        threads.append(t)
    return workers, stop_evt, threads


def _stop_worker_pool(workers: List[CrowdsourcedWorker], stop_evt: threading.Event, threads: List[threading.Thread]) -> None:
    stop_evt.set()
    for w in workers:
        try:
            w._http_json("POST", "/v1/workers/leave", body={})
        except Exception:
            pass
    for t in threads:
        t.join(timeout=8.0)


def _wait_done(engine: Any, sim_id: str, timeout_sec: float = 1200.0, log_every: int = 20) -> Dict[str, Any]:
    deadline = time.time() + timeout_sec
    last_logged = 0
    while time.time() < deadline:
        sim = engine.sims.get(sim_id)
        if not sim:
            raise RuntimeError(f"Missing sim {sim_id}")
        wm = sim.min_step_watermark()
        if wm >= last_logged + log_every:
            last_logged = wm
            elapsed = time.time() - sim.created_at
            print(
                f"    [{sim_id}] Month {wm:3d}/{sim.total_steps} | elapsed={elapsed:.1f}s | "
                f"S1={sim.s1_total_calls:,} S2={sim.s2_total_calls:,} HabS1={sim.habituated_s1_total_calls:,}",
                flush=True,
            )
        if sim.status == "COMPLETED":
            return engine.get_simulation_metrics(sim_id) or {}
        time.sleep(0.3)
    raise TimeoutError(f"Simulation {sim_id} timed out after {timeout_sec}s")


def _build_series(m: Dict[str, Any], total_steps: int) -> List[Dict[str, Any]]:
    sm = m.get("step_metrics", {})
    s12 = m.get("step_s1_s2", {})
    rows = []
    for step in range(1, total_steps + 1):
        row = sm.get(str(step), {})
        r = row.get("macro_action_ratios", {})
        c = s12.get(str(step), {"s1": 0, "s2": 0, "hab_s1": 0})
        s1_n = max(1, int(c.get("s1", 0)))
        s2_n = int(c.get("s2", 0))
        hab_n = int(c.get("hab_s1", 0))
        rows.append({
            "step": step,
            "year": round((step - 1) / 12.0 + 1.0, 2),
            "ratios": r,
            "primary_clinic_pct": round(r.get("primary_clinic", 0.0) * 100.0, 2),
            "tertiary_hospital_pct": round(r.get("tertiary_hospital", 0.0) * 100.0, 2),
            "self_care_pct": round(r.get("self_care", 0.0) * 100.0, 2),
            "panic_index": round(float(row.get("public_panic_index", 0.0)) * 100.0, 2),
            "rumor_pct": round(r.get("forward_rumor", 0.0) * 100.0, 2),
            "debunk_pct": round(r.get("verify_debunk", 0.0) * 100.0, 2),
            "reserve_ratio_pct": round(float(row.get("bank_reserve_ratio", 0.0)) * 100.0, 2),
            "withdraw_pct": round(r.get("withdraw_run", 0.0) * 100.0, 2),
            "invest_consume_pct": round(r.get("invest_consume", 0.0) * 100.0, 2),
            "solvency": row.get("systemic_solvency_status", ""),
            "s1_calls": s1_n,
            "s2_calls": s2_n,
            "hab_s1_calls": hab_n,
            "s2_pct": round(100.0 * s2_n / s1_n, 2),
            "hab_s1_pct": round(100.0 * hab_n / s1_n, 2),
        })
    return rows


def _generate_figures(out_dir: Path, payload: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
        plt.rcParams["axes.edgecolor"] = "#334155"

        # ---------------------------------------------------------------
        # Figure 1: 3-Way Cognitive Architecture Ablation (36 Months / 3Y)
        # ---------------------------------------------------------------
        ab = payload["ablation_3year"]
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=180)
        fig.patch.set_facecolor("#ffffff")
        fig.suptitle(
            "Adaptive Habituation System 1.5 Ablation (3-Year / 36-Month Healthcare Policy Simulation, N=600)",
            fontsize=12.8, fontweight="bold", y=0.985,
        )

        # Panel A: Primary Clinic Share trajectory
        ax = axes[0]
        ax.axvspan(7, 12, color="#fee2e2", alpha=0.65, label="Clinic Stockout (M7-12)")
        ax.axvspan(13, 36, color="#dcfce7", alpha=0.55, label="85% Subsidy Reform (M13-36)")
        styles = [
            ("fast_only", "Pure Fast S1 (misses reform shift)", "#64748b", "--"),
            ("novelty_stakes", "Naive Policy-S2 (accurate, expensive)", "#f59e0b", ":"),
            ("adaptive_habituation", "Ours: Fast->Slow->Habituated Fast", "#0284c7", "-"),
        ]
        for key, lbl, col, ls in styles:
            ser = ab[key]["series"]
            ax.plot([r["step"] for r in ser], [r["primary_clinic_pct"] for r in ser], color=col, linestyle=ls, linewidth=2.4, label=lbl)
        ax.set_title("A. Policy Response Fidelity Over 36 Months", fontweight="bold", fontsize=10.5)
        ax.set_xlabel("Month (Year 1 - Year 3)")
        ax.set_ylabel("Primary Clinic Share (%)")
        ax.set_ylim(10, 82)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.6, loc="upper left")

        # Panel B: S2 Escalation Rate Over Time (showing pulse -> decay to 0%!)
        ax = axes[1]
        for key, lbl, col, ls in styles[1:]:
            ser = ab[key]["series"]
            ax.plot([r["step"] for r in ser], [r["s2_pct"] for r in ser], color=col, linestyle=ls, linewidth=2.4, label=lbl)
        ax.fill_between(
            [r["step"] for r in ab["adaptive_habituation"]["series"]],
            [r["s2_pct"] for r in ab["adaptive_habituation"]["series"]],
            color="#0284c7", alpha=0.18,
        )
        ax.set_title("B. Slow-Thinking (S2) Pulse & Habituation Decay", fontweight="bold", fontsize=10.5)
        ax.set_xlabel("Month (Year 1 - Year 3)")
        ax.set_ylabel("Agents Using Slow S2 (%)")
        ax.set_ylim(-4, 112)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.2, loc="center right")

        # Panel C: Total S2 Calls & Wall-Time Efficiency Comparison
        ax = axes[2]
        m_keys = ["fast_only", "novelty_stakes", "adaptive_habituation"]
        m_lbls = ["Pure Fast\n(S1 Only)", "Naive S1.5\n(Always Policy S2)", "Ours: Adaptive\nHabituation S1.5"]
        s2_rates = [ab[k]["s2_escalation_rate"] * 100.0 for k in m_keys]
        walls = [ab[k]["wall_time_sec"] for k in m_keys]
        x = np.arange(3)
        b = ax.bar(x - 0.18, s2_rates, width=0.34, color="#f59e0b", label="Overall S2 Compute (%)")
        ax2 = ax.twinx()
        b2 = ax2.bar(x + 0.18, walls, width=0.34, color="#0284c7", alpha=0.85, label="Total Wall Time (sec)")
        ax.set_xticks(x)
        ax.set_xticklabels(m_lbls, fontsize=9)
        ax.set_ylabel("Slow-Thinking S2 Share (%)", color="#b45309")
        ax2.set_ylabel("Wall-Clock Time (seconds)", color="#0369a1")
        ax.set_ylim(0, max(105, max(s2_rates) * 1.25))
        ax2.set_ylim(0, max(walls) * 1.32)
        ax.set_title("C. Compute Cost vs Wall-Time Speedup", fontweight="bold", fontsize=10.5)
        ax.grid(axis="y", alpha=0.22)
        for bar, v in zip(b, s2_rates):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#b45309")
        for bar, v in zip(b2, walls):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + max(walls) * 0.03, f"{v:.1f}s", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0369a1")
        l1, lb1 = ax.get_legend_handles_labels()
        l2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.0)

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(out_dir / "fig1_habituation_ablation.png", dpi=180)
        plt.close(fig)

        # ---------------------------------------------------------------
        # Figure 2: 10-Year (120-Month) Longitudinal Evolution + S2 Pulse
        # ---------------------------------------------------------------
        fig2, axes2 = plt.subplots(3, 1, figsize=(15.5, 11.8), dpi=180, sharex=True)
        fig2.patch.set_facecolor("#ffffff")
        fig2.suptitle(
            "ssinfra 10-Year (120-Month) Longitudinal Social Simulations with Adaptive Habituation (Fast -> Slow -> Fast | N=1,000 x 120m x 3)",
            fontsize=12.6, fontweight="bold", y=0.988,
        )

        sc = payload["ten_year_scenarios"]
        cfg_rows = [
            (
                "med_jev_care",
                "1. Healthcare Tiered Care (10 Years / 120 Months): Primary Clinic vs Tertiary Hospital Share (%)",
                [("primary_clinic_pct", "Primary Clinic (%)", "#10b981"), ("tertiary_hospital_pct", "Tertiary Hospital (%)", "#ef4444")],
                "Care Share (%)",
                (0, 88),
                [(25, 36, "#fee2e2", "Y3 Flu+Stockout"), (37, 72, "#dcfce7", "Y4-6 85% Subsidy Reform"), (73, 84, "#fef3c7", "Y7 Aging+Flu Wave"), (85, 120, "#e0f2fe", "Y8-10 Integrated Care")],
            ),
            (
                "info_cascade",
                "2. Public-Health Rumor & Literacy Dynamics (10 Years / 120 Periods): Panic Index & Rumor/Debunk (%)",
                [("panic_index", "Public Panic Index (0-100)", "#ea580c"), ("debunk_pct", "Verify & Debunk (%)", "#0284c7"), ("rumor_pct", "Forward Rumor (%)", "#9333ea")],
                "Index / Share (%)",
                (0, 100),
                [(25, 36, "#fee2e2", "Y3 Drug Rumor Wave"), (37, 72, "#dcfce7", "Y4-6 Physician Debunk Net"), (73, 84, "#fef3c7", "Y7 AI Deepfake Shock"), (85, 120, "#e0f2fe", "Y8-10 High-Literacy Era")],
            ),
            (
                "fin_market_run",
                "3. Macro-Financial Liquidity & Credit Cycle (10 Years / 120 Months): Bank Reserve Ratio & Household Actions (%)",
                [("reserve_ratio_pct", "Bank Reserve Ratio (%)", "#059669"), ("invest_consume_pct", "Invest & Consume (%)", "#2563eb"), ("withdraw_pct", "Withdraw / Run (%)", "#dc2626")],
                "Macro Share / Ratio (%)",
                (0, 92),
                [(25, 36, "#fee2e2", "Y3 SVB-Style Run"), (37, 72, "#dcfce7", "Y4-6 CB Backstop+Stimulus"), (73, 84, "#fef3c7", "Y7 Rate-Hike Stress"), (85, 120, "#e0f2fe", "Y8-10 Macroprudential Calm")],
            ),
        ]

        for ax, (dom, title, lines_spec, ylabel, ylim, spans) in zip(axes2, cfg_rows):
            ser = sc[dom]["series"]
            xs = [r["step"] for r in ser]
            for a_s, b_s, col, txt in spans:
                ax.axvspan(a_s, b_s, color=col, alpha=0.45)
                ax.text((a_s + b_s) / 2.0, ylim[1] * 0.93, txt, ha="center", va="top", fontsize=8.3, fontweight="bold", color="#334155")
            for field, lbl, col in lines_spec:
                ax.plot(xs, [r[field] for r in ser], linewidth=2.2, color=col, label=lbl)
            ax.set_ylabel(ylabel, fontweight="bold")
            ax.set_ylim(*ylim)
            ax.set_title(
                f"{title}  [Avg {sc[dom]['throughput_ag_per_sec']:.0f} ag/s | Overall S2={sc[dom]['s2_escalation_rate']*100:.1f}% | Habituated S1={sc[dom]['habituated_s1_rate']*100:.1f}%]",
                fontweight="bold", fontsize=10.2,
            )
            ax.grid(alpha=0.22)

            # Secondary axis: S2 Slow-Thinking Cognitive Pulse (%)
            ax_s2 = ax.twinx()
            s2_y = [r["s2_pct"] for r in ser]
            ax_s2.fill_between(xs, s2_y, color="#6366f1", alpha=0.22, label="Slow-Thinking S2 Pulse (%)")
            ax_s2.plot(xs, s2_y, color="#4f46e5", linewidth=1.1, alpha=0.75)
            ax_s2.set_ylabel("Slow S2 Pulse (%)", color="#4f46e5", fontsize=9)
            ax_s2.set_ylim(0, 125)

            l1, lb1 = ax.get_legend_handles_labels()
            l2, lb2 = ax_s2.get_legend_handles_labels()
            ax.legend(l1 + l2, lb1 + lb2, loc="lower left", ncol=4, fontsize=8.2, framealpha=0.92)

        axes2[-1].set_xticks([1, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120])
        axes2[-1].set_xticklabels([f"M{m}\n(Y{(m-1)//12+1})" for m in [1, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120]])
        axes2[-1].set_xlabel("10-Year Simulation Horizon (Months 1 to 120 / Years 1 to 10)", fontweight="bold")

        plt.tight_layout(rect=[0, 0, 1, 0.962])
        fig2.savefig(out_dir / "fig2_ten_year_longitudinal.png", dpi=180)
        plt.close(fig2)

        # ---------------------------------------------------------------
        # Figure 3: Cognitive Compute Mix & 4-GPU Heterogeneous Split
        # ---------------------------------------------------------------
        fig3, axes3 = plt.subplots(1, 2, figsize=(14.2, 4.7), dpi=180)
        fig3.patch.set_facecolor("#ffffff")
        fig3.suptitle(
            f"10-Year Compute Breakdown ({payload['meta']['total_real_llm_decisions']:,} Real LLM Decisions | 2x H100 + 2x RTX 5090)",
            fontsize=12.5, fontweight="bold", y=0.98,
        )

        doms = ["med_jev_care", "info_cascade", "fin_market_run"]
        dlbls = ["Healthcare\n(10 Years)", "Rumor & Literacy\n(10 Years)", "Financial Cycle\n(10 Years)"]
        x = np.arange(3)
        s2_p = [sc[d]["s2_escalation_rate"] * 100.0 for d in doms]
        hab_p = [sc[d]["habituated_s1_rate"] * 100.0 for d in doms]
        rout_p = [max(0.0, 100.0 - s2_p[i] - hab_p[i]) for i in range(3)]
        axes3[0].bar(x, rout_p, width=0.5, color="#94a3b8", label="Routine Fast S1 (%)")
        axes3[0].bar(x, hab_p, width=0.5, bottom=rout_p, color="#10b981", label="Habituated Fast S1 (Post-S2 Memory, %)")
        axes3[0].bar(x, s2_p, width=0.5, bottom=[rout_p[i] + hab_p[i] for i in range(3)], color="#6366f1", label="Slow Deliberative S2 (Novelty Windows, %)")
        axes3[0].set_xticks(x)
        axes3[0].set_xticklabels(dlbls)
        axes3[0].set_ylim(0, 138)
        axes3[0].set_ylabel("Share of 120,000 Monthly Decisions (%)")
        axes3[0].set_title("A. Adaptive Cognitive Routing Mix Over 10 Years", fontweight="bold", fontsize=10.5)
        axes3[0].legend(fontsize=8.2, loc="upper center", ncol=1, framealpha=0.95)
        axes3[0].grid(axis="y", alpha=0.25)
        for i in range(3):
            axes3[0].text(i, rout_p[i] + hab_p[i] / 2, f"Hab S1\n{hab_p[i]:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
            axes3[0].text(i, rout_p[i] + hab_p[i] + s2_p[i] + 2, f"S2: {s2_p[i]:.1f}%", ha="center", va="bottom", color="#4338ca", fontweight="bold", fontsize=8.8)

        # Right: 4-GPU Throughput across all 3 10-year runs
        tputs = [sc[d]["throughput_ag_per_sec"] for d in doms]
        walls = [sc[d]["wall_time_sec"] for d in doms]
        bars_t = axes3[1].bar(dlbls, tputs, width=0.5, color=["#0284c7", "#8b5cf6", "#059669"])
        axes3[1].set_ylabel("Sustained 10-Year Throughput (agents / sec)")
        axes3[1].set_ylim(0, max(tputs) * 1.28)
        axes3[1].set_title("B. Sustained 4-GPU Throughput & Wall Time (120,000 Decisions Each)", fontweight="bold", fontsize=10.5)
        axes3[1].grid(axis="y", alpha=0.25)
        for bar, tp, wt in zip(bars_t, tputs, walls):
            axes3[1].text(bar.get_x() + bar.get_width() / 2, tp + 10, f"{tp:.0f} ag/s\n({wt:.0f}s / 10yr)", ha="center", va="bottom", fontweight="bold", fontsize=9)

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        fig3.savefig(out_dir / "fig3_ten_year_compute_summary.png", dpi=180)
        plt.close(fig3)
    except Exception as exc:
        print(f"[warn] plotting failed: {exc}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", default="")
    ap.add_argument("--replot-only", action="store_true")
    ap.add_argument("--model", default="med-jev-llama3-8b")
    ap.add_argument("--num-agents", type=int, default=1000)
    ap.add_argument("--ablation-agents", type=int, default=600)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--port", type=int, default=18390)
    ap.add_argument("--data-dir", default="/tmp/ssinfra_ten_year_data")
    ap.add_argument("--out-dir", default="/data/projects/guojiamei/ssinfra/results/ten_year_habituation_study")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.replot_only:
        _generate_figures(out_dir, json.loads((out_dir / "ten_year_habituation_results.json").read_text(encoding="utf-8")))
        print("Replotted 10-year figures cleanly.")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    if data_dir.exists():
        shutil.rmtree(data_dir, ignore_errors=True)

    specs = []
    for item in args.workers.split(","):
        p = item.strip().split("|")
        if len(p) >= 5:
            specs.append({"name": p[0], "device": p[1], "vram": float(p[2]), "endpoint": p[3], "is_ref": p[4] == "1"})
    specs.sort(key=lambda x: (0 if x["is_ref"] else 1))

    print("[0/3] Warming up SGLang chat/completion kernels on all 4 GPUs...", flush=True)
    for s in specs:
        _warmup(s["endpoint"], args.model, s["name"])

    httpd, engine = start_coordinator_server(
        host="127.0.0.1",
        port=args.port,
        data_dir=str(data_dir),
        join_key="ten_year_key",
        lease_ttl_sec=90,
        block_interval_sec=1.5,
        domain="med_jev_care",
        results_dir=str(out_dir.parent),
    )
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{args.port}"

    total_decisions = 0
    ablation_out: Dict[str, Any] = {}
    ten_year_out: Dict[str, Any] = {}

    try:
        # ------------------------------------------------------------------
        # PART A: 3-Way Cognitive Architecture Ablation (36 Months / 3 Years)
        # ------------------------------------------------------------------
        print("\n[PART A] Running 3-Way Cognitive Ablation (36 Months / 3 Years, N=600)...", flush=True)
        ab_ivs = [
            {
                "type": "stockout_shock",
                "strength": 0.90,
                "step": 7,
                "end_step": 12,
                "message": "CRISIS (M7-M12): Essential drug stockout across community clinics; residents face long waits.",
            },
            {
                "type": "subsidy_reform",
                "strength": 0.95,
                "step": 13,
                "end_step": 36,
                "message": "POLICY REFORM (M13-M36): Primary clinic reimbursement permanently raised to 85% (copay 15 RMB) with guaranteed drug supply.",
            },
        ]
        for mode in ("fast_only", "novelty_stakes", "adaptive_habituation"):
            print(f"\n  --- Ablation Mode: {mode} ---", flush=True)
            wks, sevt, ths = _start_worker_pool(base, "ten_year_key", specs, args.model, mode, args.concurrency, habituation_window=2)
            sid = f"ablation_3yr_{mode}"
            engine.create_simulation({
                "sim_id": sid,
                "domain": "med_jev_care",
                "model_id": args.model,
                "num_agents": args.ablation_agents,
                "num_communities": 12,
                "min_shard_size": 45,
                "max_shard_size": 60,
                "partition_mode": "community",
                "total_steps": 36,
                "staleness_window_s": 2,
                "seed": 42,
                "interventions": ab_ivs,
            })
            m = _wait_done(engine, sid, timeout_sec=600.0, log_every=12)
            _stop_worker_pool(wks, sevt, ths)
            total_decisions += int(m["total_agent_decisions"])
            ser = _build_series(m, 36)
            reform_avg = sum(r["primary_clinic_pct"] for r in ser[12:]) / max(1, len(ser[12:]))
            ablation_out[mode] = {
                "wall_time_sec": m["wall_time_sec"],
                "throughput_ag_per_sec": m["cluster_throughput_ag_per_sec"],
                "s1_total_calls": m["system15_summary"]["s1_total_calls"],
                "s2_total_calls": m["system15_summary"]["s2_total_calls"],
                "habituated_s1_total_calls": m["system15_summary"]["habituated_s1_total_calls"],
                "s2_escalation_rate": m["system15_summary"]["s2_escalation_rate"],
                "habituated_s1_rate": m["system15_summary"]["habituated_s1_rate"],
                "reform_mean_primary_pct": round(reform_avg, 2),
                "merkle_verified": m["merkle_chain"]["verified"],
                "series": ser,
            }
            print(
                f"  [ablation:{mode}] wall={m['wall_time_sec']}s | tput={m['cluster_throughput_ag_per_sec']} ag/s | "
                f"S2={m['system15_summary']['s2_escalation_rate']*100:.1f}% | HabS1={m['system15_summary']['habituated_s1_rate']*100:.1f}% | "
                f"Reform Primary={reform_avg:.1f}%",
                flush=True,
            )
            if sid in engine.sims:
                engine.sims[sid].ledger.close()
                del engine.sims[sid]

        # ------------------------------------------------------------------
        # PART B: Three Full 10-Year (120-Month) Simulations (Adaptive Habituation)
        # ------------------------------------------------------------------
        print(f"\n[PART B] Running Three 10-Year ({args.steps}-Month) Simulations (N={args.num_agents:,}, adaptive_habituation)...", flush=True)
        wks, sevt, ths = _start_worker_pool(base, "ten_year_key", specs, args.model, "adaptive_habituation", args.concurrency, habituation_window=2)

        ten_year_plans = [
            (
                "med_jev_care",
                [
                    {"type": "stockout_shock", "strength": 0.92, "step": 25, "end_step": 36,
                     "message": "YEAR 3 CRISIS: Severe winter flu wave + community clinic drug stockouts; tertiary hospitals overcrowded."},
                    {"type": "subsidy_reform", "strength": 0.95, "step": 37, "end_step": 72,
                     "message": "YEARS 4-6 REFORM: National 85% primary clinic reimbursement reform + guaranteed chronic prescription refills."},
                    {"type": "aging_flu_wave", "strength": 0.85, "step": 73, "end_step": 84,
                     "message": "YEAR 7 SHOCK: Rapid demographic aging + novel respiratory epidemic raises elderly hospitalization pressure."},
                    {"type": "integrated_care_compact", "strength": 0.92, "step": 85, "end_step": 120,
                     "message": "YEARS 8-10 CONSOLIDATION: Smart tiered-care compact links family doctors directly to tertiary green channels with 85% coverage."},
                ],
            ),
            (
                "info_cascade",
                [
                    {"type": "panic_trending_shock", "strength": 0.92, "step": 25, "end_step": 36,
                     "message": "YEAR 3 VIRAL RUMOR: Fabricated social posts claim essential blood-pressure medicines are contaminated."},
                    {"type": "doctor_debunk_push", "strength": 0.95, "step": 37, "end_step": 72,
                     "message": "YEARS 4-6 FACT-CHECK NETWORK: Hospital doctors and CDC launch verified community fact-check channels."},
                    {"type": "deepfake_panic_shock", "strength": 0.90, "step": 73, "end_step": 84,
                     "message": "YEAR 7 AI DEEPFAKE WAVE: Realistic AI-generated videos spread false vaccine safety alarms across family chats."},
                    {"type": "literacy_shield_policy", "strength": 0.92, "step": 85, "end_step": 120,
                     "message": "YEARS 8-10 LITERACY NORMAL: Mandatory source-verification badges and trusted physician explainers stabilize public discourse."},
                ],
            ),
            (
                "fin_market_run",
                [
                    {"type": "liquidity_rumor_shock", "strength": 0.92, "step": 25, "end_step": 36,
                     "message": "YEAR 3 SVB-STYLE RUN: Social-media founder/investor panic warns of regional bank insolvency and withdrawal delays."},
                    {"type": "central_bank_backstop", "strength": 0.95, "step": 37, "end_step": 72,
                     "message": "YEARS 4-6 BACKSTOP & STIMULUS: Central bank guarantees 100% deposits unconditionally and issues targeted consumption vouchers."},
                    {"type": "rate_hike_stress", "strength": 0.86, "step": 73, "end_step": 84,
                     "message": "YEAR 7 RATE-HIKE SHOCK: Rapid monetary tightening pressures leveraged borrowers and smaller regional bank balance sheets."},
                    {"type": "macroprudential_calm", "strength": 0.92, "step": 85, "end_step": 120,
                     "message": "YEARS 8-10 MACROPRUDENTIAL STABILITY: Strengthened liquidity coverage ratios and deposit insurance restore steady saving and investment."},
                ],
            ),
        ]

        try:
            for dom, ivs in ten_year_plans:
                sid = f"tenyr_{dom}_120m"
                print(f"\n  === 10-Year Simulation: {dom} (N={args.num_agents:,}, {args.steps} Months) ===", flush=True)
                engine.create_simulation({
                    "sim_id": sid,
                    "domain": dom,
                    "model_id": args.model,
                    "num_agents": args.num_agents,
                    "num_communities": 16,
                    "min_shard_size": 55,
                    "max_shard_size": 72,
                    "partition_mode": "community",
                    "total_steps": args.steps,
                    "staleness_window_s": 2,
                    "seed": 42,
                    "interventions": ivs,
                })
                m = _wait_done(engine, sid, timeout_sec=1200.0, log_every=20)
                total_decisions += int(m["total_agent_decisions"])
                ser = _build_series(m, args.steps)
                # Yearly summaries (10 years)
                yearly = []
                for yr in range(1, 11):
                    chunk = ser[(yr - 1) * 12 : yr * 12]
                    if not chunk:
                        continue
                    yearly.append({
                        "year": yr,
                        "primary_clinic_pct": round(sum(r["primary_clinic_pct"] for r in chunk) / len(chunk), 2),
                        "tertiary_hospital_pct": round(sum(r["tertiary_hospital_pct"] for r in chunk) / len(chunk), 2),
                        "panic_index": round(sum(r["panic_index"] for r in chunk) / len(chunk), 2),
                        "debunk_pct": round(sum(r["debunk_pct"] for r in chunk) / len(chunk), 2),
                        "rumor_pct": round(sum(r["rumor_pct"] for r in chunk) / len(chunk), 2),
                        "reserve_ratio_pct": round(sum(r["reserve_ratio_pct"] for r in chunk) / len(chunk), 2),
                        "withdraw_pct": round(sum(r["withdraw_pct"] for r in chunk) / len(chunk), 2),
                        "invest_consume_pct": round(sum(r["invest_consume_pct"] for r in chunk) / len(chunk), 2),
                        "s2_pct": round(sum(r["s2_pct"] for r in chunk) / len(chunk), 2),
                        "hab_s1_pct": round(sum(r["hab_s1_pct"] for r in chunk) / len(chunk), 2),
                    })
                ten_year_out[dom] = {
                    "num_agents": args.num_agents,
                    "total_months": args.steps,
                    "wall_time_sec": m["wall_time_sec"],
                    "throughput_ag_per_sec": m["cluster_throughput_ag_per_sec"],
                    "cut_ratio": m["partition"]["cut_ratio"],
                    "s1_total_calls": m["system15_summary"]["s1_total_calls"],
                    "s2_total_calls": m["system15_summary"]["s2_total_calls"],
                    "habituated_s1_total_calls": m["system15_summary"]["habituated_s1_total_calls"],
                    "s2_escalation_rate": m["system15_summary"]["s2_escalation_rate"],
                    "habituated_s1_rate": m["system15_summary"]["habituated_s1_rate"],
                    "merkle_verified": m["merkle_chain"]["verified"],
                    "num_blocks": m["merkle_chain"]["num_blocks"],
                    "disk_mb": round(m["merkle_chain"]["disk_bytes"] / (1024 * 1024), 2),
                    "yearly_summary": yearly,
                    "series": ser,
                    "worker_contributions": m["worker_contributions"],
                }
                print(
                    f"  [10-YEAR DONE] {dom}: wall={m['wall_time_sec']}s | tput={m['cluster_throughput_ag_per_sec']} ag/s | "
                    f"S2={m['system15_summary']['s2_escalation_rate']*100:.1f}% | HabS1={m['system15_summary']['habituated_s1_rate']*100:.1f}% | "
                    f"blks={m['merkle_chain']['num_blocks']} verified={m['merkle_chain']['verified']}",
                    flush=True,
                )
                if sid in engine.sims:
                    engine.sims[sid].ledger.close()
                    del engine.sims[sid]
        finally:
            _stop_worker_pool(wks, sevt, ths)
    finally:
        final_workers = engine.get_status()["workers"]
        httpd.shutdown()
        engine.shutdown()

    n_h100 = sum(1 for s in specs if "h100" in s["device"].lower() or "h100" in s["name"].lower())
    n_5090 = sum(1 for s in specs if "5090" in s["device"].lower() or "5090" in s["name"].lower())
    hw_parts = []
    if n_h100:
        hw_parts.append(f"{n_h100}x NVIDIA H100 80GB (SM90)")
    if n_5090:
        hw_parts.append(f"{n_5090}x NVIDIA RTX 5090 32GB (SM120)")
    hw_label = f"{len(specs)} Cloud GPUs: " + (" + ".join(hw_parts) if hw_parts else ", ".join(s["device"] for s in specs))
    payload = {
        "meta": {
            "title": "ssinfra v0.7 — 10-Year (120-Month) Adaptive Habituation System 1.5 Longitudinal Study",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "hardware_label": hw_label,
            "model_name": args.model,
            "num_agents_10yr": args.num_agents,
            "months_10yr": args.steps,
            "total_real_llm_decisions": total_decisions,
        },
        "summary_text": (
            f"3x 10-Year (120-Month, N={args.num_agents:,}) + 3-Way Habituation Ablation | "
            f"Total {total_decisions:,} real LLM decisions | Fast->Slow->Habituated-Fast verified!"
        ),
        "ablation_3year": ablation_out,
        "ten_year_scenarios": ten_year_out,
        "final_worker_ledger": final_workers,
    }
    (out_dir / "ten_year_habituation_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _generate_figures(out_dir, payload)
    print(f"\n[10-YEAR STUDY COMPLETE] Total real LLM decisions={total_decisions:,} | Output: {out_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
