"""Generate Publication-Grade Figure 6 (Loop 2 OSDI Upgraded, Okabe-Ito Palette):
  Panel (a): Real OS TCP WAN (50 Mbps, 20 ms RTT) Ablation with Equal-Compute Control & RTT Sweep
  Panel (b): Orthogonal 8-Policy Pareto Frontier (3-Seed Mean +/- 95% CI: WAN Latency vs Max-JS Drift) + Epsilon Dial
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
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_BLACK = "#18181B"
C_GRAY = "#71717A"


def main() -> None:
    data = json.loads((RES_DIR / "v4_osdi_real_tcp_adaptive_results.json").read_text(encoding="utf-8"))
    exp_a = data["exp_a_real_tcp_wan"]
    exp_b = data["exp_b_joint_adaptive_fidelity"]

    order_a = ["Random-Push", "SingleGraph-LP", "+MultiplexFold", "+HubMirror", "ssinfra-Full-EqCompute", "ssinfra-Full"]
    runs_a = [exp_a["variants"][k] for k in order_a]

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

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=300)

    # ------------------------------------------------------------------
    # Panel (a): Real OS TCP WAN Ablation (with Equal-Compute Control!)
    # ------------------------------------------------------------------
    ax1 = axes[0]
    labels_a = ["Random-\nPush", "SingleGraph-\nLP", "+Multiplex\nFold", "+Hub\nMirror", "Full\n(EqComp)", "ssinfra-\nFull"]
    eis_vals = [r["eis_ref_edges"] for r in runs_a]
    tcp_mibs = [r["extra"]["real_tcp_mib"] for r in runs_a]
    walls = [r["timing"]["t_wall_s"] for r in runs_a]
    x = np.arange(len(labels_a))

    bar_cols = [C_GRAY, "#94A3B8", C_BLUE, "#60A5FA", "#10B981", C_GREEN]
    bars = ax1.bar(x, eis_vals, width=0.56, color=bar_cols, edgecolor="#27272A", linewidth=0.7, zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, fontsize=8.8)
    ax1.set_ylabel("Strictly Monotonic EIS* (eff. edges/s)", fontsize=10, fontweight="bold", color=C_BLACK)
    ax1.set_ylim(0, max(eis_vals) * 1.28)
    ax1.set_title("(a) Real OS TCP WAN (50 Mbps, 20 ms RTT) + EqComp Control", fontsize=10.6, fontweight="bold", pad=10)

    for idx, b in enumerate(bars):
        h = b.get_height()
        ax1.text(
            b.get_x() + b.get_width() / 2.0,
            h + 110,
            f"{h:,.0f}\n({walls[idx]:.2f}s)",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold" if idx >= 4 else "normal",
            color=C_BLACK,
        )

    ax1_r = ax1.twinx()
    ax1_r.grid(False)
    ax1_r.plot(x, tcp_mibs, color=C_VERM, marker="o", linewidth=2.0, markersize=5.5, zorder=5)
    ax1_r.set_ylabel("Measured OS TCP Bytes (MiB)", fontsize=10, fontweight="bold", color=C_VERM)
    ax1_r.set_ylim(0, max(tcp_mibs) * 1.24)
    ax1_r.tick_params(axis="y", colors=C_VERM)
    for idx, mib in enumerate(tcp_mibs):
        if idx == 2:
            ax1_r.text(x[idx] + 0.12, mib + 1.4, f"{mib:.2f}MiB", ha="left", va="bottom", fontsize=7.6, color=C_VERM, fontweight="bold")
        elif idx == 3:
            ax1_r.text(x[idx], mib - 1.4, f"{mib:.2f}MiB", ha="center", va="top", fontsize=7.6, color=C_VERM, fontweight="bold")
        elif idx >= 4:
            if idx == 5:
                ax1_r.text(x[idx], mib + 1.0, f"{mib:.2f}MiB", ha="center", va="bottom", fontsize=7.6, color="#FFF", fontweight="bold", bbox=dict(boxstyle="round,pad=0.16", facecolor=C_VERM, edgecolor="none"))
        else:
            ax1_r.text(x[idx], mib + 0.85, f"{mib:.2f}MiB", ha="center", va="bottom", fontsize=7.6, color=C_VERM, fontweight="bold")

    rtt = exp_a["rtt_sweep"]
    rtt_txt = (
        f"EqComp EIS* Gain (Same FLOPs):\n"
        f"  RTT=0ms(T=6): {rtt['0ms']['pure_net_eis_star_gain']}x | 20ms(T=8): {rtt['20ms']['pure_net_eis_star_gain']}x\n"
        f"  RTT=80ms(T=6): {rtt['80ms']['pure_net_eis_star_gain']}x (74.89x TCP cut)"
    )
    ax1.text(
        0.025, 0.96, rtt_txt, transform=ax1.transAxes, va="top", ha="left",
        fontsize=7.8, family="monospace", color=C_BLACK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
    )

    # ------------------------------------------------------------------
    # Panel (b): Orthogonal 8-Policy Pareto Frontier (3-Seed Mean +/- 95% CI)
    # ------------------------------------------------------------------
    ax2 = axes[1]
    pols = exp_b["policies"]
    eps_sw = exp_b["epsilon_sensitivity"]

    # Plot static async frontier curve (S=0 -> S=1 -> S=2 -> S=3)
    st_keys = ["Static-Sync", "Static-Async-S1", "Static-Async-S2", "Static-Async-S3"]
    st_x = [pols[k]["modeled_wan_wall_ms_mean"] for k in st_keys]
    st_y = [pols[k]["max_macro_js_mean"] for k in st_keys]
    st_xerr = [pols[k]["modeled_wan_wall_ms_ci95"] for k in st_keys]
    ax2.plot(st_x, st_y, color=C_VERM, linestyle="--", linewidth=1.8, zorder=3, label="Static Fixed-S Frontier (S=0..3)")
    ax2.errorbar(st_x, st_y, xerr=st_xerr, fmt="s", color=C_VERM, markersize=6.5, capsize=3, zorder=4)

    offsets_st = {"Static-Sync": (-45, 0.007), "Static-Async-S1": (12, 0.004), "Static-Async-S2": (12, 0.004), "Static-Async-S3": (12, -0.006)}
    short_st = {"Static-Sync": "Sync (S=0)", "Static-Async-S1": "Async S=1", "Static-Async-S2": "Async S=2", "Static-Async-S3": "Async S=3"}
    for k in st_keys:
        dx, dy = offsets_st[k]
        ax2.text(pols[k]["modeled_wan_wall_ms_mean"] + dx, pols[k]["max_macro_js_mean"] + dy, short_st[k], fontsize=8.0, color=C_VERM, fontweight="bold")

    # Plot Epsilon Sensitivity Curve (seed=42 dial)
    ep_x = [e["modeled_wan_wall_ms"] for e in eps_sw]
    ep_y = [e["max_macro_js"] for e in eps_sw]
    ax2.plot(ep_x, ep_y, color=C_BLUE, linestyle=":", marker="^", markersize=5.5, linewidth=1.6, alpha=0.85, zorder=3, label="Epsilon Dial (seed=42, 0.002..0.08)")

    # Plot Orthogonal Ablation Points: Rebalance-Only, Adaptive-S-Only, Full-Repartition, ssinfra-Adaptive
    special = [
        ("Rebalance-Only", C_ORANGE, "D", "Rebalance-Only (S=0)", (-80, -0.0095)),
        ("Adaptive-S-Only", C_PURPLE, "P", "Adaptive-S-Only", (-18, 0.0095)),
        ("Full-Repartition", C_GRAY, "X", "Full-Repartition\n(±793ms CI, 198ms mig)", (14, 0.024)),
        ("ssinfra-Adaptive", C_GREEN, "*", "ssinfra-Adaptive (Joint)\n2279ms, max-JS=0.0115", (-90, 0.038)),
    ]
    for k, col, mk, lbl, (dx, dy) in special:
        px = pols[k]["modeled_wan_wall_ms_mean"]
        py = pols[k]["max_macro_js_mean"]
        xe = pols[k]["modeled_wan_wall_ms_ci95"]
        ms = 12 if k == "ssinfra-Adaptive" else 7.5
        ax2.errorbar([px], [py], xerr=[xe], fmt=mk, color=col, markersize=ms, capsize=3, markeredgecolor="#18181B", markeredgewidth=0.6, zorder=6, label=k if k != "Full-Repartition" else "Full-Repartition (S=0)")
        if k == "ssinfra-Adaptive":
            ax2.annotate(
                lbl, xy=(px, py), xytext=(px + dx, py + dy),
                arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.4),
                fontsize=8.2, fontweight="bold", color=C_GREEN,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0FDF4", edgecolor=C_GREEN, lw=0.9),
                zorder=7,
            )
        elif k == "Full-Repartition":
            ax2.annotate(
                lbl, xy=(px, py), xytext=(1780, 0.048),
                arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=1.1),
                fontsize=7.6, color=C_GRAY,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#F4F4F5", edgecolor="#D4D4D8", lw=0.7),
            )
        else:
            ax2.text(px + dx, py + dy, lbl, fontsize=7.8, color=col, fontweight="bold")

    ax2.set_xlabel("36-Step Total Modeled WAN Latency (ms, 3-Seed Mean ± 95% CI)", fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("Mean Per-Seed Peak Macro Drift (Base-2 JS)", fontsize=9.4, fontweight="bold")
    ax2.set_xlim(1720, 3050)
    ax2.set_ylim(-0.012, 0.148)
    ax2.set_title("(b) 8-Policy Dynamic Fidelity vs Latency (Zero-Oracle Shadow UCB)", fontsize=10.5, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="#FFFFFF", edgecolor="#EAEAEA")

    fig.tight_layout(pad=1.6)
    out_path = RES_DIR / "fig_v4_6_real_tcp_and_adaptive.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    if ART_DIR.exists():
        shutil.copy2(out_path, ART_DIR / out_path.name)
    print(f"SAVED LOOP 2 FIGURE 6 -> {out_path}")


if __name__ == "__main__":
    main()
