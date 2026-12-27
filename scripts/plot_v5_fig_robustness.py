"""Generate Publication-Grade Robustness, Admission & Hot-Swap Figure (Okabe-Ito Palette):
  Panel (a): Stepwise Hard-Kill Fault Tolerance (0%, 25%, 50% Abrupt Crash) — Throughput Retention vs Wall Time
  Panel (b): Zero-Copy Counterfactual Merkle Fork Latency Scaling (N = 120, 300, 600, 1200) + Admission & Hot-Swap Summary
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results" / "v3_infra_benchmark"
ART_DIR = Path(r"C:\Users\guojiamei\.gemini\antigravity\brain\2b1ced93-a864-4396-83c2-7047cbeba153")

C_BLUE = "#0072B2"
C_GREEN = "#009E73"
C_VERM = "#D55E00"
C_ORANGE = "#E69F00"
C_BLACK = "#18181B"


def main() -> None:
    d = json.loads((RES_DIR / "v5_robustness_hotswap_results.json").read_text(encoding="utf-8"))
    r3 = d["exp_r3_stepwise_hard_kill"]
    r4 = d["exp_r4_fork_scaling"]
    r2 = d["exp_r2_live_hotswap"]

    plt.rcParams.update(
        {
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "axes.edgecolor": "#D4D4D8",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#EAEAEA",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0), dpi=300)

    # Panel (a): Stepwise Hard-Kill Fault Tolerance (0%, 25%, 50%)
    lbls = [f"0% Crash\n(4/4 Alive)", f"25% Hard-Kill\n(3/4 Alive)", f"50% Hard-Kill\n(2/4 Alive)"]
    tputs = [x["throughput_ag_s"] for x in r3]
    walls = [x["wall_s"] for x in r3]
    base_tp = tputs[0]
    surv_ideal = [base_tp * (x["surviving_nodes"] / 4.0) for x in r3]
    x = np.arange(len(lbls))

    bars = ax1.bar(x - 0.16, tputs, width=0.32, color=[C_GREEN, C_BLUE, C_ORANGE], edgecolor="#27272A", lw=0.7, label="Measured Throughput (ag/s)", zorder=3)
    ax1.bar(x + 0.16, surv_ideal, width=0.32, color="#E4E4E7", edgecolor="#71717A", lw=0.7, hatch="//", label="Surviving Worker-Count Proportional Reference", zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("Effective Cluster Throughput (agents/s)", fontsize=9.8, fontweight="bold")
    ax1.set_ylim(0, max(tputs) * 1.32)
    ax1.set_title("(a) Abrupt Hard-Kill Resilience (TTL=3s, 100% Merkle Verified)", fontsize=10.6, fontweight="bold", pad=10)

    for idx, b in enumerate(bars):
        h = b.get_height()
        pct_ret = 100.0 * h / max(base_tp, 1e-6)
        ax1.text(b.get_x() + b.get_width() / 2, h + 18, f"{h:.0f} ag/s\n({pct_ret:.1f}%, {walls[idx]:.2f}s)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BLACK)

    ax1.text(
        0.97, 0.96,
        f"Admission Gate: 3/3 Adversarial Rejected (100%)\n"
        f"Live Hot-Swap (Join→Pause→Resume→Drain):\n"
        f"  {r2['total_decisions']:,} decisions in {r2['wall_s']}s · Merkle 100% verified",
        transform=ax1.transAxes, va="top", ha="right", fontsize=7.6, family="monospace",
        bbox=dict(boxstyle="round,pad=0.32", fc="#F0FDF4", ec=C_GREEN, lw=0.8),
    )
    ax1.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor="#EAEAEA")

    # Panel (b): Zero-Copy Counterfactual Merkle Fork Scaling (N=120..1200)
    ns = [x["num_agents"] for x in r4]
    lats = [x["fork_latency_ms_mean"] for x in r4]
    shards = [x["num_shards"] for x in r4]
    mins = [min(x["fork_latency_samples_ms"]) for x in r4]
    maxs = [max(x["fork_latency_samples_ms"]) for x in r4]
    yerr = [[l - mn for l, mn in zip(lats, mins)], [mx - l for l, mx in zip(lats, maxs)]]

    ax2.errorbar(ns, lats, yerr=yerr, fmt="-o", color=C_BLUE, linewidth=2.2, markersize=7, capsize=4, label="Zero-Copy Merkle Fork Mean Latency (3-run range)", zorder=4)
    for n_val, lat, sh in zip(ns, lats, shards):
        ax2.text(n_val, lat + 14, f"{lat:.1f} ms\n({sh} shards)", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=C_BLACK)

    ax2.set_xlabel("Population Scale N (Agents)", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Zero-Copy Counterfactual Fork Latency (ms)", fontsize=9.8, fontweight="bold")
    ax2.set_xlim(0, max(ns) * 1.15)
    ax2.set_ylim(0, max(maxs) * 1.30)
    ax2.set_title("(b) Sparse Merkle Zero-Copy Counterfactual Fork Scaling", fontsize=10.6, fontweight="bold", pad=10)
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="#FFFFFF", edgecolor="#EAEAEA")

    fig.tight_layout(pad=1.6)
    out_p = RES_DIR / "fig_v5_robustness_and_hotswap.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    if ART_DIR.exists():
        shutil.copy2(out_p, ART_DIR / out_p.name)
    print(f"SAVED ROBUSTNESS FIGURE -> {out_p}")


if __name__ == "__main__":
    main()
