#!/usr/bin/env python3
"""Generate publication-grade vector PDF + 300-DPI PNG figures (Figs 7-9)
for the ssinfra v12 Systems paper from real hardware benchmark JSON files.

Outputs written to: e:\\01_科研\\ssinfra\\paper\\latex\\figures\\
  - fig7_v11_fastslow_breakthrough.{pdf,png}
  - fig8_v11_resilience_and_http_p99.{pdf,png}
  - fig9_societyir_pipeline.{pdf,png}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# ---------------------------------------------------------------------------
# Paths & Publication Style
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
OUT_DIR = ROOT / "paper" / "latex" / "figures"

# Color-blind-safe academic palette (Nature/SOSP aesthetic)
NAVY = "#1B4965"
TEAL = "#2A9D8F"
CORAL = "#E76F51"
STEEL = "#457B9D"
SLATE = "#6C757D"
DARK = "#1E293B"
MUTED = "#475569"
GRID_C = "#94A3B8"
BORDER_C = "#CBD5E1"
BG_BLUE = "#EDF3F8"
BG_TEAL = "#EBF5F3"
BG_CORAL = "#FDF2EE"
BG_SLATE = "#F4F6F8"


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.0,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.labelcolor": DARK,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.8,
            "axes.facecolor": "#FFFFFF",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "figure.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "pdf.fonttype": 42,  # Editable TrueType text in PDF
            "ps.fonttype": 42,
        }
    )


def load_json(name: str) -> Dict[str, Any]:
    path = RESULTS_DIR / name
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def add_panel_title(ax: plt.Axes, letter: str, title: str, y_pad: float = 0.03) -> None:
    """Clean Nature-style bold lowercase panel badge + left-aligned title."""
    ax.text(
        0.0,
        1.0 + y_pad,
        f"{letter}",
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        color=NAVY,
        va="bottom",
        ha="left",
    )
    ax.text(
        0.055,
        1.0 + y_pad,
        title,
        transform=ax.transAxes,
        fontsize=10.0,
        fontweight="bold",
        color=DARK,
        va="bottom",
        ha="left",
    )


def save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.18)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"[SAVED] {pdf_path}  ({pdf_path.stat().st_size:,} B)")
    print(f"[SAVED] {png_path}  ({png_path.stat().st_size:,} B)")


# ---------------------------------------------------------------------------
# Figure 7: v11 Fast/Slow Breakthrough (2x2)
# ---------------------------------------------------------------------------
def build_fig7() -> None:
    r1_lab = load_json("route1_prefix_cache_h100.json")
    r2_dist = load_json("route2_distill_1p7b_h100.json")
    r1_prod = load_json("remote_v11_route1_prefixcache.json")
    v10_http = load_json("remote_http_and_edge_stress_v10_verify.json")
    v11_http = load_json("remote_v11_route1_http_edge.json")
    v9_s456 = load_json("remote_fastslow_stress_s456_v1.json")

    fig = plt.figure(figsize=(13.4, 8.9))
    gs = GridSpec(2, 2, figure=fig, wspace=0.29, hspace=0.40)

    # --- Panel (a): Single-H100 Fast S1 Throughput vs Action Cardinality K ---
    ax_a = fig.add_subplot(gs[0, 0])
    ks = [row["K"] for row in r1_lab["k_sweep"]]
    v10_ags = [row["baseline_ag_s"] for row in r1_lab["k_sweep"]]
    r1_ags = [row["prefix_cache_ag_s"] for row in r1_lab["k_sweep"]]
    r2_map = {row["K"]: row["throughput_ag_s"] for row in r2_dist["single_pass_k_speed"]}
    r2_ags = [r2_map[k] for k in ks]

    x = np.arange(len(ks))
    w = 0.255
    b1 = ax_a.bar(x - w, v10_ags, w, color=CORAL, edgecolor="#FFFFFF", linewidth=0.5, label="v10 YN-9b Baseline")
    b2 = ax_a.bar(x, r1_ags, w, color=NAVY, edgecolor="#FFFFFF", linewidth=0.5, label="Route 1: v11-PrefixCache (9B)")
    b3 = ax_a.bar(x + w, r2_ags, w, color=TEAL, edgecolor="#FFFFFF", linewidth=0.5, label="Route 2: v11-Asym (1.7B Distilled)")

    ax_a.set_yscale("log")
    ax_a.set_ylim(2.5, 3200)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([f"K = {k}" for k in ks])
    ax_a.set_ylabel("Throughput (agents / s, log scale)")
    ax_a.yaxis.grid(True, linestyle="--", alpha=0.28, color=GRID_C)
    ax_a.set_axisbelow(True)
    ax_a.set_yticks([5, 10, 20, 50, 100, 200, 500, 1000, 2000])
    ax_a.get_yaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_a.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())

    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            lbl = f"{h:.1f}"
            ax_a.text(
                rect.get_x() + rect.get_width() / 2.0,
                h * 1.13,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.0,
                color=DARK,
                fontweight="bold" if h > 300 else "normal",
            )

    speedup_k8_r2 = r2_ags[-1] / v10_ags[-1]
    speedup_k8_r1 = r1_ags[-1] / v10_ags[-1]
    ax_a.text(
        0.985,
        0.815,
        f"@ K=8: Route 1 = {speedup_k8_r1:.2f}×  |  Route 2 = {speedup_k8_r2:.1f}×",
        transform=ax_a.transAxes,
        ha="right",
        va="top",
        fontsize=7.4,
        color=NAVY,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.30", facecolor=BG_TEAL, edgecolor=TEAL, linewidth=0.8),
    )
    ax_a.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 0.99),
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E8F0",
        fontsize=7.2,
        handlelength=1.4,
        ncol=2,
        columnspacing=1.1,
    )
    add_panel_title(ax_a, "a", "Single-H100 Fast S1 Throughput vs. Action Cardinality K", y_pad=0.04)

    # --- Panel (b): Long-Context Social Memory E2E Latency ---
    ax_b = fig.add_subplot(gs[0, 1])

    def extract_mem(data: Dict[str, Any], gpu_sub: str) -> List[Dict[str, Any]]:
        rows = [r for r in data["S8_adversarial_longmem_multik"]["long_memory_8b"] if gpu_sub in r["gpu"]]
        return sorted(rows, key=lambda r: r["mem_entries"])

    h100_v10 = extract_mem(v10_http, "H100")
    h100_v11 = extract_mem(v11_http, "H100")
    rtx_v10 = extract_mem(v10_http, "5090")
    rtx_v11 = extract_mem(v11_http, "5090")

    xm = np.arange(len(h100_v10))
    x_labels = [f"{r['mem_entries']}\n({r['avg_prompt_chars']:,} ch)" for r in h100_v10]

    def to_s(rows: List[Dict[str, Any]]) -> np.ndarray:
        return np.array([r["wall_ms"] / 1000.0 for r in rows])

    yh10, yh11 = to_s(h100_v10), to_s(h100_v11)
    yr10, yr11 = to_s(rtx_v10), to_s(rtx_v11)

    ax_b.plot(xm, yr10, marker="^", markersize=6.2, linestyle="--", linewidth=1.8, color=CORAL, label="RTX 5090 · v10 Baseline")
    ax_b.plot(xm, yh10, marker="s", markersize=5.8, linestyle="--", linewidth=1.8, color=STEEL, label="H100 80GB · v10 Baseline")
    ax_b.plot(xm, yr11, marker="D", markersize=5.8, linestyle="-", linewidth=2.2, color=TEAL, label="RTX 5090 · v11-PrefixCache")
    ax_b.plot(xm, yh11, marker="o", markersize=6.0, linestyle="-", linewidth=2.2, color=NAVY, label="H100 80GB · v11-PrefixCache")

    sp_h100 = yh10[-1] / yh11[-1]
    sp_5090 = yr10[-1] / yr11[-1]
    end_notes = [
        (yr10[-1], f"{yr10[-1]:.1f} s", CORAL, 0.0),
        (yh10[-1], f"{yh10[-1]:.1f} s", STEEL, 0.15),
        (yr11[-1], f"{yr11[-1]:.1f} s ({sp_5090:.2f}×)", TEAL, -0.05),
        (yh11[-1], f"{yh11[-1]:.1f} s ({sp_h100:.2f}×)", NAVY, -0.25),
    ]
    for yv, txt, clr, dy in end_notes:
        ax_b.text(3.09, yv + dy, txt, fontsize=7.6, fontweight="bold", color=clr, va="center", ha="left")

    # Compute exact RTX 5090 OOM total from v9 S6 and peak VRAM v9->v11 (decimal GB = MB / 1000, matching paper)
    v9_5090_ooms = sum(p["oom_backoffs"] for p in v9_s456["S6_endurance_burst_and_audit"]["final_pod_health"] if "5090" in p["gpu"])
    v9_5090_vram = max(p["vram_peak_mb"] for p in v9_s456["S6_endurance_burst_and_audit"]["final_pod_health"] if "5090" in p["gpu"]) / 1000.0
    v11_5090_vram = max(p["vram_peak_mb"] for p in r1_prod["S6_endurance_burst_and_audit"]["final_pod_health"] if "5090" in p["gpu"]) / 1000.0
    v11_5090_ooms = sum(p["oom_backoffs"] for p in r1_prod["S6_endurance_burst_and_audit"]["final_pod_health"] if "5090" in p["gpu"])

    ax_b.text(
        0.022,
        0.965,
        f"RTX 5090 (32 GB) S6: v9 → v11-PC\n"
        f"• OOM backoffs: {v9_5090_ooms} → {v11_5090_ooms}\n"
        f"• Peak VRAM: {v9_5090_vram:.1f} → {v11_5090_vram:.1f} GB",
        transform=ax_b.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        color=DARK,
        linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.34", facecolor=BG_BLUE, edgecolor=STEEL, linewidth=0.8),
    )

    ax_b.set_xlim(-0.18, 4.05)
    ax_b.set_ylim(0, 19.8)
    ax_b.set_xticks(xm)
    ax_b.set_xticklabels(x_labels)
    ax_b.set_xlabel("Social Memory Entries (Avg. Prompt Length)")
    ax_b.set_ylabel("End-to-End Batch Latency (s, N=32, K=3)")
    ax_b.yaxis.grid(True, linestyle="--", alpha=0.28, color=GRID_C)
    ax_b.set_axisbelow(True)
    ax_b.legend(loc="upper left", bbox_to_anchor=(0.018, 0.72), frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.05)
    add_panel_title(ax_b, "b", "Long-Context Social Memory Latency (H100 & RTX 5090)", y_pad=0.04)

    # --- Panel (c): Route 2 H100 4-Epoch KL Distillation Convergence ---
    ax_c = fig.add_subplot(gs[1, 0])
    stages = ["Zero-Shot\n(Base 1.7B)", "Epoch 1", "Epoch 2", "Epoch 3", "Epoch 4\n(Final)"]
    xs = np.arange(len(stages))
    mean_jsd = [r2_dist["zero_shot_before"]["mean_jsd"]] + [e["val_mean_jsd"] for e in r2_dist["epoch_logs"]]
    p95_jsd = [r2_dist["zero_shot_before"]["p95_jsd"]] + [e["val_p95_jsd"] for e in r2_dist["epoch_logs"]]
    top1_pct = [r2_dist["zero_shot_before"]["top1_agreement"] * 100.0] + [e["val_top1_agree"] * 100.0 for e in r2_dist["epoch_logs"]]

    l1 = ax_c.plot(xs, mean_jsd, marker="o", markersize=6.3, linewidth=2.2, color=NAVY, label="Val Mean JSD (left)")
    l2 = ax_c.plot(xs, p95_jsd, marker="s", markersize=5.8, linewidth=1.8, linestyle="--", color=STEEL, label="Val P95 JSD (left)")
    l3 = ax_c.axhline(0.020, color=CORAL, linestyle=":", linewidth=1.6, label="Grade-A Limit (0.020)")

    ax_c.set_yscale("log")
    ax_c.set_ylim(0.0020, 0.95)
    ax_c.set_yticks([0.003, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    ax_c.get_yaxis().set_major_formatter(mpl.ticker.FormatStrFormatter("%.3g"))
    ax_c.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax_c.set_ylabel("Held-Out JSD vs. 9B Teacher (log scale)", color=NAVY)
    ax_c.tick_params(axis="y", colors=NAVY)
    ax_c.yaxis.grid(True, linestyle="--", alpha=0.25, color=GRID_C)
    ax_c.set_axisbelow(True)

    # Labels on JSD curves (carefully offset to avoid curve crossings)
    for i, (mj, pj) in enumerate(zip(mean_jsd, p95_jsd)):
        mj_txt = f"{mj:.4f}" if i == 0 else (f"{mj:.5f}" if i == 4 else f"{mj:.4f}")
        if i == 0:
            ax_c.text(i, mj * 0.67, mj_txt, ha="center", va="top", fontsize=6.9, color=NAVY, fontweight="bold")
        else:
            ax_c.text(i, mj * 0.72, mj_txt, ha="center", va="top", fontsize=6.9, color=NAVY, fontweight="bold" if i == 4 else "normal")
        if i == 0:
            ax_c.text(i, pj * 1.22, f"{pj:.3f}", ha="center", va="bottom", fontsize=6.9, color=STEEL)
        elif i == 1:
            ax_c.text(i + 0.12, pj * 1.28, f"{pj:.4f}", ha="center", va="bottom", fontsize=6.8, color=STEEL)
        else:
            ax_c.text(i, pj * 1.26, f"{pj:.4f}", ha="center", va="bottom", fontsize=6.8, color=STEEL)

    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["left"].set_visible(False)
    ax_c2.spines["right"].set_color(TEAL)
    ax_c2.spines["right"].set_linewidth(0.9)
    l4 = ax_c2.plot(xs, top1_pct, marker="^", markersize=6.3, linewidth=2.1, linestyle="-.", color=TEAL, label="Top-1 Agreement (right)")
    ax_c2.set_ylim(56, 118)
    ax_c2.set_yticks([60, 70, 80, 90, 100])
    ax_c2.set_ylabel("Top-1 Action Agreement (%)", color=TEAL)
    ax_c2.tick_params(axis="y", colors=TEAL)

    for i, tp in enumerate(top1_pct):
        dy = -3.8 if i == 0 else 2.6
        va = "top" if i == 0 else "bottom"
        ax_c2.text(i, tp + dy, f"{tp:.2f}%", ha="center", va=va, fontsize=6.85, color="#1D7A6E", fontweight="bold" if i in (0, 4) else "normal")

    ax_c.set_xticks(xs)
    ax_c.set_xticklabels(stages)
    ax_c.set_xlim(-0.38, 4.38)
    ax_c.text(
        0.56,
        0.535,
        f"Mean JSD: {mean_jsd[0]/mean_jsd[-1]:.1f}× ↓ (−{(1 - mean_jsd[-1]/mean_jsd[0])*100:.1f}%)\n"
        f"{r2_dist['train_examples']:,} train / {r2_dist['val_examples']} val · {r2_dist['train_wall_s']:.1f} s (H100)",
        transform=ax_c.transAxes,
        ha="center",
        va="center",
        fontsize=6.75,
        color=DARK,
        linespacing=1.28,
        bbox=dict(boxstyle="round,pad=0.24", facecolor=BG_TEAL, edgecolor=TEAL, linewidth=0.8),
        zorder=10,
    )

    lines = l1 + l2 + [l3] + l4
    labels = [ln.get_label() for ln in lines]
    ax_c.legend(
        lines,
        labels,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E8F0",
        fontsize=6.85,
        ncol=2,
        columnspacing=0.9,
    )
    add_panel_title(ax_c, "c", "Route 2 H100 4-Epoch KL Distillation Convergence", y_pad=0.04)

    # --- Panel (d): 6-Scenario AGIL Behavioral Validity (v11-PrefixCache) ---
    ax_d = fig.add_subplot(gs[1, 1])
    s1_info = r1_prod["S1_six_scenario_validity"]
    scens = s1_info["scenarios"]
    nice_names = {
        "med_jev_care": "Healthcare\n(AGIL-G)",
        "info_cascade": "Rumor Debunk\n(AGIL-L)",
        "fin_market_run": "Bank Run\n(AGIL-A)",
        "workplace_org": "Workplace\n(AGIL-I)",
        "campus_gov": "Campus Gov\n(AGIL-G)",
        "market_ticket": "Ticket Alloc\n(AGIL-A)",
    }
    slabs = [nice_names.get(s["scenario_id"], s["scenario_id"]) for s in scens]
    j_s1 = [s["s1_vs_s2_shock_jsd"] for s in scens]
    j_s15 = [s["s15_vs_s2_shock_jsd"] for s in scens]
    max_xhw = max(c["mean_jsd"] for c in s1_info["cross_hardware"])
    mean_s1 = s1_info["summary"]["mean_s1_vs_s2_jsd"]
    mean_s15 = s1_info["summary"]["mean_s15_vs_s2_jsd"]
    mean_red = (1.0 - mean_s15 / mean_s1) * 100.0

    xd = np.arange(len(scens))
    wd = 0.36
    bd1 = ax_d.bar(xd - wd / 2, j_s1, wd, color=CORAL, edgecolor="#FFFFFF", linewidth=0.5, label="JSD(Fast S1 → Pure S2)")
    bd2 = ax_d.bar(xd + wd / 2, j_s15, wd, color=TEAL, edgecolor="#FFFFFF", linewidth=0.5, label="JSD(Adaptive S1.5 → Pure S2)")
    ax_d.axhline(0.020, color=MUTED, linestyle=":", linewidth=1.35, label="Grade-A Threshold (0.020)")

    for i, (v1, v15) in enumerate(zip(j_s1, j_s15)):
        red = (1.0 - v15 / v1) * 100.0
        # Ensure label above bar never touches dotted 0.020 line
        y_v1_lbl = v1 + 0.0022 if not (0.0165 <= v1 <= 0.0205) else v1 + 0.0032
        ax_d.text(i - wd / 2, y_v1_lbl, f"{v1:.3f}", ha="center", va="bottom", fontsize=6.1, color="#9F3A22",
                  bbox=dict(boxstyle="square,pad=0.05", facecolor="#FFFFFF", edgecolor="none", alpha=0.85))
        ax_d.text(i + wd / 2, v15 + 0.0014, f"{v15:.3f}", ha="center", va="bottom", fontsize=6.1, color="#1D7A6E")
        pill_y = max(max(v1, v15) + 0.0085, 0.0245)
        ax_d.text(
            i,
            pill_y,
            f"−{red:.0f}%",
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold",
            color=NAVY,
            bbox=dict(boxstyle="round,pad=0.18", facecolor=BG_BLUE, edgecolor=BORDER_C, linewidth=0.6),
        )

    ax_d.text(
        0.985,
        0.96,
        f"Mean JSD: {mean_s1:.4f} → {mean_s15:.4f} (−{mean_red:.1f}%)\n"
        f"6/6 directional hits (S1/S1.5/S2)\n"
        f"H100 vs. 5090: JSD ≤ {max_xhw:.1e} · 100% Top-1",
        transform=ax_d.transAxes,
        ha="right",
        va="top",
        fontsize=6.95,
        color=DARK,
        linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.31", facecolor=BG_SLATE, edgecolor=BORDER_C, linewidth=0.8),
    )

    ax_d.set_ylim(0, 0.118)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(slabs, fontsize=7.5)
    ax_d.set_ylabel("Shock-State JSD vs. Pure S2 Oracle")
    ax_d.yaxis.grid(True, linestyle="--", alpha=0.28, color=GRID_C)
    ax_d.set_axisbelow(True)
    ax_d.legend(loc="upper left", bbox_to_anchor=(0.0, 0.99), frameon=False, fontsize=7.1)
    add_panel_title(ax_d, "d", "6-Scenario AGIL Behavioral Validity (v11-PrefixCache)", y_pad=0.04)

    fig.suptitle(
        "ssinfra v11 Fast/Slow Dual-Process Breakthrough: Exact Prefix Caching & 1.7B KL Distillation",
        fontsize=12.6,
        fontweight="bold",
        color=NAVY,
        y=0.99,
    )
    save_fig(fig, "fig7_v11_fastslow_breakthrough")


# ---------------------------------------------------------------------------
# Figure 8: v11 Resilience (S6 Burst + VRAM/OOM) & HTTP P99 Tail Latency
# ---------------------------------------------------------------------------
def build_fig8() -> None:
    v9_s = load_json("remote_fastslow_stress_s456_v1.json")
    v10_s = load_json("remote_fastslow_stress_v10_verify.json")
    v11_s = load_json("remote_v11_route1_prefixcache.json")
    v9_h = load_json("remote_http_and_edge_stress_v1.json")
    v10_h = load_json("remote_http_and_edge_stress_v10_verify.json")
    v11_h = load_json("remote_v11_route1_http_edge.json")

    fig = plt.figure(figsize=(13.6, 4.8))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.10, 1.12, 1.42], wspace=0.34)

    # --- Panel (a): S6 Endurance Burst Throughput ---
    ax_t = fig.add_subplot(gs[0, 0])
    s6_v9 = v9_s["S6_endurance_burst_and_audit"]
    s6_v10 = v10_s["S6_endurance_burst_and_audit"]
    s6_v11 = v11_s["S6_endurance_burst_and_audit"]

    labels_a = [
        "v9 Baseline\n3-GPU · S2 83%\nN = 1,536",
        "v10 Hardened\n2-GPU · S2 47%\nN = 1,024",
        "v11-PrefixCache\n2-GPU · S2 47%\nN = 1,024",
    ]
    tputs = [s6_v9["sustained_pool_ag_s"], s6_v10["sustained_pool_ag_s"], s6_v11["sustained_pool_ag_s"]]
    colors_a = [CORAL, STEEL, NAVY]
    xa = np.arange(3)
    bars_t = ax_t.bar(xa, tputs, width=0.58, color=colors_a, edgecolor="#FFFFFF", linewidth=0.6)
    for rect, err_flag in zip(bars_t, ["0 err\n291 OOM", "0 err\n0 OOM", "0 err\n0 OOM"]):
        h = rect.get_height()
        ax_t.text(rect.get_x() + rect.get_width() / 2, h + 0.9, f"{h:.1f} ag/s", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=DARK)
        ax_t.text(rect.get_x() + rect.get_width() / 2, h * 0.48, err_flag, ha="center", va="center", fontsize=6.7, fontweight="bold", color="#FFFFFF", linespacing=1.25)

    # Speedup arrow from v10 to v11 (points cleanly left of 32.3 label)
    pct_gain = (tputs[2] / tputs[1] - 1.0) * 100.0
    ax_t.annotate(
        f"+{pct_gain:.1f}% vs. v10\n({tputs[2]/tputs[1]:.2f}×)",
        xy=(1.93, tputs[2] + 3.2),
        xytext=(0.95, 37.8),
        ha="center",
        va="bottom",
        fontsize=7.5,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.26", facecolor=BG_TEAL, edgecolor=TEAL, linewidth=0.8),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.4, connectionstyle="arc3,rad=-0.16"),
    )

    ax_t.set_ylim(0, 46.5)
    ax_t.set_xticks(xa)
    ax_t.set_xticklabels(labels_a, fontsize=7.2)
    ax_t.set_ylabel("Sustained Pool Throughput (agents / s)")
    ax_t.yaxis.grid(True, linestyle="--", alpha=0.28, color=GRID_C)
    ax_t.set_axisbelow(True)
    add_panel_title(ax_t, "a", "S6 Sustained Burst Throughput", y_pad=0.04)

    # --- Panel (b): S6 Peak VRAM Footprint (H100 & RTX 5090, decimal GB = MB/1000 matching paper) ---
    ax_v = fig.add_subplot(gs[0, 1])

    def peak_gb(s6: Dict[str, Any], gpu_sub: str) -> float:
        return max(p["vram_peak_mb"] for p in s6["final_pod_health"] if gpu_sub in p["gpu"]) / 1000.0

    def ooms_sum(s6: Dict[str, Any], gpu_sub: str) -> int:
        return sum(p["oom_backoffs"] for p in s6["final_pod_health"] if gpu_sub in p["gpu"])

    h_gb = [peak_gb(s6_v9, "H100"), peak_gb(s6_v10, "H100"), peak_gb(s6_v11, "H100")]
    r_gb = [peak_gb(s6_v9, "5090"), peak_gb(s6_v10, "5090"), peak_gb(s6_v11, "5090")]
    r_ooms = [ooms_sum(s6_v9, "5090"), ooms_sum(s6_v10, "5090"), ooms_sum(s6_v11, "5090")]

    xv = np.arange(3)
    wv = 0.35
    bh = ax_v.bar(xv - wv / 2 - 0.015, h_gb, wv, color=NAVY, edgecolor="#FFFFFF", linewidth=0.5, label="H100 80GB Peak VRAM")
    br = ax_v.bar(xv + wv / 2 + 0.015, r_gb, wv, color=TEAL, edgecolor="#FFFFFF", linewidth=0.5, label="RTX 5090 32GB Peak VRAM")
    ax_v.axhline(32.0, color=CORAL, linestyle=":", linewidth=1.35, label="RTX 5090 Nominal (32 GB)")

    for rect in bh:
        hh = rect.get_height()
        ax_v.text(rect.get_x() + rect.get_width() / 2, hh + 1.0, f"{hh:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=NAVY)
    for rect, om in zip(br, r_ooms):
        hh = rect.get_height()
        om_txt = f"{hh:.1f}\n{om} OOM" if om > 0 else f"{hh:.1f}\n0 OOM"
        y_txt = 33.1 if om > 0 else hh + 0.9
        ax_v.text(
            rect.get_x() + rect.get_width() / 2 + 0.01,
            y_txt,
            om_txt,
            ha="center",
            va="bottom",
            fontsize=6.15,
            fontweight="bold",
            color=CORAL if om > 0 else "#1D7A6E",
            linespacing=1.18,
            bbox=dict(boxstyle="square,pad=0.06", facecolor="#FFFFFF", edgecolor="none", alpha=0.88) if om > 0 else None,
        )

    drop_gb = h_gb[1] - h_gb[2]
    ax_v.annotate(
        f"H100: −{drop_gb:.1f} GB\n(−{drop_gb/h_gb[1]*100:.0f}%)",
        xy=(2 - wv / 2 - 0.015, h_gb[2] + 4.9),
        xytext=(1.78, 48.0),
        ha="center",
        va="bottom",
        fontsize=7.1,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.24", facecolor=BG_BLUE, edgecolor=STEEL, linewidth=0.8),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.3),
    )

    ax_v.set_ylim(0, 67)
    ax_v.set_xticks(xv)
    ax_v.set_xticklabels(["v9\nBaseline", "v10\nHardened", "v11\nPrefixCache"], fontsize=7.8)
    ax_v.set_ylabel("Peak GPU VRAM (GB, 10³ MB)")
    ax_v.yaxis.grid(True, linestyle="--", alpha=0.28, color=GRID_C)
    ax_v.set_axisbelow(True)
    ax_v.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=6.7)
    add_panel_title(ax_v, "b", "S6 Peak VRAM & OOM Elimination", y_pad=0.04)

    # --- Panel (c): Live Coordinator HTTP /v1/status Latency ---
    ax_p = fig.add_subplot(gs[0, 2])
    h9 = v9_h["S7_live_http_server_load"]
    h10 = v10_h["S7_live_http_server_load"]
    h11 = v11_h["S7_live_http_server_load"]
    total_polls = h9["total_status_polls_200"] + h10["total_status_polls_200"] + h11["total_status_polls_200"]
    total_errs = h9["status_poll_errors"] + h10["status_poll_errors"] + h11["status_poll_errors"]

    metrics = ["P50", "P95", "P99 Tail"]
    v9_ms = [h9["status_p50_ms"], h9["status_p95_ms"], h9["status_p99_ms"]]
    v10_ms = [h10["status_p50_ms"], h10["status_p95_ms"], h10["status_p99_ms"]]
    v11_ms = [h11["status_p50_ms"], h11["status_p95_ms"], h11["status_p99_ms"]]

    xp = np.arange(3)
    wp = 0.265
    bp1 = ax_p.bar(xp - wp, v9_ms, wp, color=CORAL, edgecolor="#FFFFFF", linewidth=0.5, label="v9 Baseline (listen q=5)")
    bp2 = ax_p.bar(xp, v10_ms, wp, color=STEEL, edgecolor="#FFFFFF", linewidth=0.5, label="v10 Lock-Free SWR (q=5)")
    bp3 = ax_p.bar(xp + wp, v11_ms, wp, color=NAVY, edgecolor="#FFFFFF", linewidth=0.5, label="v11 SWR + Queue=256")

    ax_p.set_yscale("log")
    ax_p.set_ylim(2, 3600)
    ax_p.set_yticks([5, 10, 20, 50, 100, 200, 500, 1000, 2000])
    ax_p.get_yaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_p.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())

    for b_idx, bars in enumerate((bp1, bp2, bp3)):
        for m_idx, rect in enumerate(bars):
            h = rect.get_height()
            if m_idx == 2 and b_idx in (0, 1):
                lbl = f"{h:,.0f}"
                mult = 1.13 if b_idx == 0 else 1.44  # cleanly stagger 1,045 vs 1,052
                ax_p.text(rect.get_x() + rect.get_width() / 2, h * mult, lbl, ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=DARK)
            else:
                lbl = f"{h:.1f}"
                ax_p.text(rect.get_x() + rect.get_width() / 2, h * 1.13, lbl, ha="center", va="bottom", fontsize=6.8, fontweight="bold" if (m_idx == 2 and b_idx == 2) else "normal", color=DARK)

    p99_drop = h10["status_p99_ms"] / h11["status_p99_ms"]
    ax_p.annotate(
        f"{p99_drop:.1f}× lower P99\n(eliminates 1 s SYN-RTO)",
        xy=(2 + wp, h11["status_p99_ms"] * 1.72),
        xytext=(0.95, 560),
        ha="center",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=BG_TEAL, edgecolor=TEAL, linewidth=0.8),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.4, connectionstyle="arc3,rad=0.14"),
    )

    ax_p.text(
        0.025,
        0.955,
        f"48 concurrent pollers + live GPU workers\n"
        f"{total_polls:,} total HTTP 200 polls · {total_errs} errors\n"
        f"Privacy gate: unauth fork 403 / owner 200",
        transform=ax_p.transAxes,
        ha="left",
        va="top",
        fontsize=6.65,
        color=DARK,
        linespacing=1.32,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=BG_SLATE, edgecolor=BORDER_C, linewidth=0.75),
    )

    ax_p.set_xticks(xp)
    ax_p.set_xticklabels(metrics)
    ax_p.set_ylabel("HTTP /v1/status Latency (ms, log scale)")
    ax_p.yaxis.grid(True, linestyle="--", alpha=0.28, color=GRID_C)
    ax_p.set_axisbelow(True)
    ax_p.legend(loc="lower right", bbox_to_anchor=(0.99, 0.01), frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=6.7)
    add_panel_title(ax_p, "c", "Coordinator HTTP /v1/status Tail Latency (S7)", y_pad=0.04)

    fig.suptitle(
        "Real-Hardware Production Resilience: Hetero-GPU Burst, Memory Headroom & HTTP Tail Latency",
        fontsize=12.1,
        fontweight="bold",
        color=NAVY,
        y=1.02,
    )
    save_fig(fig, "fig8_v11_resilience_and_http_p99")


# ---------------------------------------------------------------------------
# Figure 9: SocietyIR v1.1 Effect-Typed Institutional IR Pipeline Diagram
# ---------------------------------------------------------------------------
def _rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 1.0,
    pad: float = 0.08,
    rounding: float = 0.14,
    zorder: int = 2,
    linestyle: str = "-",
) -> FancyBboxPatch:
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(p)
    return p


def _arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = NAVY,
    lw: float = 1.4,
    rad: float = 0.0,
    style: str = "-|>",
    mutation: float = 11.0,
    ls: str = "-",
    zorder: int = 4,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle=style,
        mutation_scale=mutation,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)


def build_fig9() -> None:
    fig, ax = plt.subplots(figsize=(13.6, 5.95))
    ax.set_xlim(0, 16.0)
    ax.set_ylim(0, 7.05)
    ax.axis("off")

    # Title bar
    ax.text(8.0, 6.72, "SocietyIR v1.1: Effect-Typed Institutional Intermediate Representation & Execution Pipeline",
            ha="center", va="center", fontsize=12.4, fontweight="bold", color=NAVY)

    # ---- Band a: Declarative Specification & Static Compiler ----
    _rbox(ax, 0.25, 4.92, 15.5, 1.45, fc=BG_BLUE, ec="#93B5C6", lw=1.0, pad=0.0, rounding=0.14, zorder=1)
    ax.text(0.45, 6.13, "a   Declarative Social Specification & Static Verification",
            fontsize=9.3, fontweight="bold", color=NAVY, va="center", ha="left", zorder=3)
    ax.text(15.55, 6.13, "Hard Neuro-Symbolic Boundary  ·  SafeExpr DSL (Zero eval)",
            fontsize=7.6, color=MUTED, va="center", ha="right", zorder=3)

    # Three cards in Band a
    top_cards = [
        (
            0.55, 4.50,
            "Declarative World Spec",
            "JSON Schema Draft 2020-12 (19 blocks)\n15+1 Core Ops · 16 EffectKinds · Unit types",
            "#FFFFFF", STEEL,
        ),
        (
            5.75, 4.50,
            "4 AGIL Packs (200 Roles)",
            "Parsons A·G·I·L × 50 role archetypes each\nBourdieu 4 capitals · Merton role-sets",
            "#FFFFFF", TEAL,
        ),
        (
            10.95, 4.50,
            "8-Stage Static Compiler",
            "14 hygienic L1 macros · Tarjan SCC check\nEffect inference · Write-skew & cap. gates",
            "#FFFFFF", NAVY,
        ),
    ]
    for cx, cw, title, body, fc, ec in top_cards:
        _rbox(ax, cx, 5.08, cw, 0.86, fc=fc, ec=ec, lw=1.2, pad=0.0, rounding=0.11, zorder=2)
        # Left accent stripe
        _rbox(ax, cx, 5.08, 0.11, 0.86, fc=ec, ec=ec, lw=0.0, pad=0.0, rounding=0.04, zorder=3)
        ax.text(cx + 0.24, 5.69, title, fontsize=8.45, fontweight="bold", color=DARK, va="center", ha="left", zorder=4)
        ax.text(cx + 0.24, 5.33, body, fontsize=7.2, color=MUTED, va="center", ha="left", linespacing=1.32, zorder=4)

    # Small A G I L color pills inside card 2 (cleanly separated on right)
    agil_pills = [("A", "#C56808", "#FFF7ED"), ("G", "#1B4965", "#EFF6FF"), ("I", "#2A9D8F", "#ECFDF5"), ("L", "#7C3AED", "#F5F3FF")]
    for idx, (lbl, fg, bg) in enumerate(agil_pills):
        px = 8.98 + idx * 0.285
        _rbox(ax, px, 5.58, 0.23, 0.22, fc=bg, ec=fg, lw=0.8, pad=0.0, rounding=0.05, zorder=5)
        ax.text(px + 0.115, 5.69, lbl, fontsize=6.5, fontweight="bold", color=fg, ha="center", va="center", zorder=6)

    _arrow(ax, (5.08, 5.51), (5.72, 5.51), color=STEEL, lw=1.4)
    _arrow(ax, (10.28, 5.51), (10.92, 5.51), color=TEAL, lw=1.4)

    # Downward handoff arrow from compiler to Band b
    _arrow(ax, (13.20, 5.06), (13.20, 4.53), color=NAVY, lw=1.6)
    ax.text(13.36, 4.79, "CompiledWorld\n(ir_digest)", fontsize=6.5, color=NAVY, fontweight="bold", va="center", ha="left")
    # Subtle spec->P0 arrow on left
    _arrow(ax, (2.80, 5.06), (1.35, 4.53), color=STEEL, lw=1.2, ls="--")
    ax.text(2.42, 4.79, "versioned rules", fontsize=6.5, color=STEEL, va="center", ha="left")

    # ---- Band b: 7-Phase Deterministic Execution Pipeline ----
    _rbox(ax, 0.25, 2.02, 15.5, 2.48, fc="#FAFBFD", ec=BORDER_C, lw=1.1, pad=0.0, rounding=0.14, zorder=1)
    ax.text(0.45, 4.28, "b   7-Phase Deterministic Execution Pipeline  (ReferenceEngine)",
            fontsize=9.3, fontweight="bold", color=NAVY, va="center", ha="left", zorder=3)
    ax.text(15.55, 4.28, "Superdense Logical Time:  λ = (tick t, phase p ∈ {0..6}, microstep μ)",
            fontsize=7.6, color=NAVY, fontweight="bold", va="center", ha="right", zorder=3)

    phases = [
        ("P0", "Activate", "Enact versioned\nrules & exogenous\nevents", "#FFFFFF", STEEL, DARK),
        ("P1", "Observe", "Freeze snapshot;\nrole-restricted\nread-only view", "#FFFFFF", STEEL, DARK),
        ("P2", "Decide", "Dual-Process S1.5\n/ OracleTape\n→ typed Intents", BG_TEAL, TEAL, "#155E54"),
        ("P3", "Admit", "Bind snapshot id\n& version; run\neligibility gates", "#FFFFFF", STEEL, DARK),
        ("P4", "Resolve", "Pure K1–K8 kernels\n(v1.1: +K9–K11)\nSeq|Par|Grp|Fix", "#E8F0F6", NAVY, NAVY),
        ("P5", "Settle", "Double-entry\nfixed-point int\nledger postings", "#FFFFFF", STEEL, DARK),
        ("P6", "Publish", "RFC 8785 JSON,\nevents & Merkle\nblock root", "#F0F4F8", NAVY, NAVY),
    ]

    px_starts = [0.48, 2.60, 4.72, 6.84, 8.96, 11.40, 13.52]
    p_widths = [1.84, 1.84, 1.84, 1.84, 2.16, 1.84, 1.84]
    py = 2.94
    ph = 1.12

    for i, ((code, name, desc, fc, ec, tc), px, pw) in enumerate(zip(phases, px_starts, p_widths)):
        _rbox(ax, px, py, pw, ph, fc=fc, ec=ec, lw=1.45 if code in ("P2", "P4", "P6") else 1.0, pad=0.0, rounding=0.11, zorder=2)
        _rbox(ax, px + 0.12, py + ph - 0.31, 0.44, 0.22, fc=ec, ec=ec, lw=0.0, pad=0.0, rounding=0.05, zorder=3)
        ax.text(px + 0.34, py + ph - 0.20, code, fontsize=7.0, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=4)
        ax.text(px + 0.65, py + ph - 0.20, name, fontsize=8.8, fontweight="bold", color=tc, ha="left", va="center", zorder=4)
        ax.text(px + pw / 2, py + 0.39, desc, fontsize=6.95, color=MUTED, ha="center", va="center", linespacing=1.32, zorder=4)

        if i < len(phases) - 1:
            x0 = px + pw + 0.02
            x1 = px_starts[i + 1] - 0.02
            _arrow(ax, (x0, py + ph / 2), (x1, py + ph / 2), color=NAVY, lw=1.4, mutation=10.5)

    # First Axiom ribbon cleanly sized with generous side padding (never overflows!)
    _rbox(ax, 2.35, 2.48, 11.30, 0.28, fc=BG_CORAL, ec=CORAL, lw=0.9, pad=0.0, rounding=0.08, zorder=3)
    ax.text(
        8.0,
        2.62,
        "First Axiom:   Intent (P2)   ≠   Outcome (P4)   ≠   Settlement (P5)   ·   FrozenView + Fail-Closed ResourceEnvelope",
        fontsize=6.9,
        fontweight="bold",
        color="#A23C24",
        ha="center",
        va="center",
        zorder=4,
    )

    # Clean orthogonal return loop (P6 -> bottom rail -> P0) so it never touches the Axiom ribbon!
    loop_y = 2.18
    ax.plot([14.44, 14.44, 1.40, 1.40], [2.92, loop_y, loop_y, 2.86], color=SLATE, lw=1.15, ls="--", zorder=2)
    _arrow(ax, (1.40, 2.75), (1.40, 2.93), color=SLATE, lw=1.15, ls="-", mutation=10.0, zorder=3)
    ax.text(
        8.0,
        loop_y,
        "  Next tick t + 1  ·  Bounded endogenous microsteps μ  (anti-livelock overflow chain)  ",
        fontsize=6.75,
        color=SLATE,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FAFBFD", edgecolor="none"),
        zorder=4,
    )

    # ---- Band c: Formal Guarantees (Left) & Band d: ssinfra Lowering Bridge (Right) ----
    _rbox(ax, 0.25, 0.22, 10.00, 1.46, fc=BG_TEAL, ec="#84BEB6", lw=1.0, pad=0.0, rounding=0.14, zorder=1)
    ax.text(0.45, 1.47, "c   Formal Guarantees & Verification",
            fontsize=9.2, fontweight="bold", color="#155E54", va="center", ha="left", zorder=3)

    g_cards = [
        ("Theorem 1", "Schedule Independence", "Bit-exact Merkle root under\nvisit-order permutation", TEAL),
        ("Theorem 2", "Exact Conservation", "Zero-sum integer double-entry\nledger; zero float drift", NAVY),
        ("CRN Fork", "Counterfactuals", "Addressed BLAKE2b PRNG;\npre_fork_delta = 0.0 exact", STEEL),
        ("232 / 232", "Pytest Suite PASS", "Linux & Windows CI parity\n+ R1 bit-exact tape replay", "#2D6A4F"),
    ]
    gx = 0.44
    gw = 2.26
    for tag, title, desc, ec in g_cards:
        _rbox(ax, gx, 0.36, gw, 0.96, fc="#FFFFFF", ec=ec, lw=1.1, pad=0.0, rounding=0.10, zorder=2)
        _rbox(ax, gx + 0.11, 1.04, 0.88, 0.20, fc=ec, ec=ec, lw=0.0, pad=0.0, rounding=0.05, zorder=3)
        ax.text(gx + 0.55, 1.14, tag, fontsize=6.4, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=4)
        ax.text(gx + 0.11, 0.86, title, fontsize=7.0, fontweight="bold", color=DARK, ha="left", va="center", zorder=4)
        ax.text(gx + 0.11, 0.55, desc, fontsize=6.1, color=MUTED, ha="left", va="center", linespacing=1.28, zorder=4)
        gx += gw + 0.19

    # Right container: Lowering Bridge to ssinfra
    _rbox(ax, 10.53, 0.22, 5.22, 1.46, fc=BG_BLUE, ec="#7DA2B8", lw=1.15, pad=0.0, rounding=0.14, zorder=1)
    ax.text(10.73, 1.47, "d   Lowering Bridge → ssinfra",
            fontsize=9.2, fontweight="bold", color=NAVY, va="center", ha="left", zorder=3)
    _rbox(ax, 10.73, 0.36, 4.82, 0.96, fc="#FFFFFF", ec=NAVY, lw=1.1, pad=0.0, rounding=0.10, zorder=2)
    ax.text(13.14, 1.04, "Distributed Micro-Shard Execution Plan", fontsize=8.3, fontweight="bold", color=NAVY, ha="center", va="center", zorder=4)
    ax.text(
        13.14, 0.64,
        "ConsistencyContract · Monotonic StalenessClass · Hub Mirrors\n"
        "Hetero GPU Pool (H100 + RTX 5090) · Fencing Leases + WAL",
        fontsize=6.45, color=MUTED, ha="center", va="center", linespacing=1.38, zorder=4,
    )

    # Clean vertical connector arrows from Band b -> Band c & Band d (zero label collisions!)
    _arrow(ax, (5.25, 2.00), (5.25, 1.70), color=TEAL, lw=1.45, ls="-")
    ax.text(5.42, 1.85, "Proof & Merkle audit hooks", fontsize=6.7, fontweight="bold", color="#1D7A6E", va="center", ha="left")
    _arrow(ax, (13.14, 2.00), (13.14, 1.70), color=NAVY, lw=1.6, ls="-")
    ax.text(13.31, 1.85, "lower_to_ssinfra_plan()", fontsize=6.75, fontweight="bold", color=NAVY, va="center", ha="left")

    save_fig(fig, "fig9_societyir_pipeline")


def main() -> None:
    configure_style()
    build_fig7()
    build_fig8()
    build_fig9()
    print("[DONE] All 3 publication figures generated successfully.")


if __name__ == "__main__":
    main()
