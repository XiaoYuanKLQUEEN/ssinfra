"""Generate publication-grade v8 figures matching the clean pastel-vector style of Fig 1:
  1. fig_v8_2_lease_state_machine.png  (§4.3: Micro-Shard Lease State Machine + Crash Recovery Timeline)
  2. fig_v8_7_real_llm_10k_scaling_and_fork.png (§5.5: Real 2xH100+2x5090 10K LLM Scaling Law + Real-GPU Snapshot Fork)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
OUT_DIR = RES_DIR / "v3_infra_benchmark"
PAPER_FIG_DIR = ROOT / "paper" / "figures"
ART_DIR = Path(r"C:\Users\guojiamei\.gemini\antigravity\brain\2b1ced93-a864-4396-83c2-7047cbeba153")

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})


def save_all(fig, fname: str) -> None:
    for d in (OUT_DIR, PAPER_FIG_DIR, ART_DIR):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / fname, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"SAVED {fname} -> OUT / paper/figures / Artifact")


def draw_box(ax, x, y, w, h, title, sub, fc, ec, title_col="#0F172A", sub_col="#475569", lw=1.6):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=10.2, fontweight="bold", color=title_col, zorder=4)
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=8.0, color=sub_col, zorder=4)


def draw_arrow(ax, p1, p2, label="", rad=0.0, col="#334155", lw=1.6, ls="-", label_pos=0.5, label_off=(0, 0.22), label_col=None):
    arr = FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=7,head_width=4.5",
        color=col, linewidth=lw, linestyle=ls, zorder=2,
    )
    ax.add_patch(arr)
    if label:
        mx = p1[0] + (p2[0] - p1[0]) * label_pos + label_off[0]
        my = p1[1] + (p2[1] - p1[1]) * label_pos + label_off[1]
        ax.text(
            mx, my, label, ha="center", va="center", fontsize=7.8, fontweight="bold",
            color=label_col or col, zorder=5,
            bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="none", alpha=0.88),
        )


def build_fig_v8_2_state_machine() -> None:
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13.2, 6.4), dpi=300,
        gridspec_kw={"height_ratios": [1.45, 1.0], "hspace": 0.16},
    )

    # ===== Panel (a): Micro-Shard Lease & Speculative Recovery State Machine =====
    ax1.set_xlim(0, 14)
    ax1.set_ylim(0, 5.2)
    ax1.axis("off")

    # Outer pastel frame matching Fig 1 style
    bg1 = FancyBboxPatch((0.08, 0.08), 13.84, 5.0, boxstyle="round,pad=0.02,rounding_size=0.18",
                         facecolor="#F8FBFF", edgecolor="#93C5FD", linewidth=1.3, zorder=0)
    ax1.add_patch(bg1)
    ax1.text(0.32, 4.78, "a   Micro-shard lease & fault-recovery state machine", fontsize=11.0, fontweight="bold", color="#0F172A", va="center")
    ax1.text(13.68, 4.78, "At-least-once execution · At-most-once acceptance", fontsize=8.8, color="#475569", ha="right", va="center")

    # Nodes
    draw_box(ax1, 0.55, 2.25, 2.15, 1.25, "READY", "t_q+1 ≤ min(T, w+S+1)", "#EFF6FF", "#2563EB")
    draw_box(ax1, 3.85, 2.25, 2.25, 1.25, "LEASED", "Primary worker · token=k", "#ECFDF5", "#16A34A")
    draw_box(ax1, 3.85, 0.42, 2.25, 1.10, "SPECULATIVE", "Backup race · token=k+1", "#FFFBEB", "#D97706")
    draw_box(ax1, 7.55, 2.25, 2.45, 1.25, "WAL + ACCEPTED", "CRC32 WAL → Mempool", "#EEF2FF", "#4F46E5")
    draw_box(ax1, 11.15, 2.25, 2.30, 1.25, "SEALED", "16-ary Merkle Block", "#F0FDF4", "#15803D")

    # Reject pill (HTTP 409)
    rej = FancyBboxPatch((7.78, 0.48), 2.0, 0.92, boxstyle="round,pad=0.02,rounding_size=0.12",
                         facecolor="#FEF2F2", edgecolor="#DC2626", linewidth=1.3, linestyle="--", zorder=3)
    ax1.add_patch(rej)
    ax1.text(8.78, 1.08, "HTTP 409 Reject", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#B91C1C", zorder=4)
    ax1.text(8.78, 0.72, "Stale token / Duplicate", ha="center", va="center", fontsize=7.5, color="#991B1B", zorder=4)

    # Transitions
    draw_arrow(ax1, (2.72, 2.88), (3.83, 2.88), "Pull lease\n(affinity first)", col="#1D4ED8", label_off=(0, 0.36))
    draw_arrow(ax1, (4.98, 3.52), (1.62, 3.52), "TTL expired / crash reclaim", rad=0.22, col="#DC2626", ls="--", label_off=(0, 0.62))
    draw_arrow(ax1, (4.98, 2.23), (4.98, 1.54), "Wait > τ_rescue\n(blocks watermark w)", col="#D97706", label_off=(1.22, 0.0))
    draw_arrow(ax1, (6.12, 2.88), (7.53, 2.88), "Valid submit\n(first wins)", col="#16A34A", label_off=(0, 0.36))
    draw_arrow(ax1, (6.12, 0.98), (7.55, 2.55), "Backup wins first", rad=0.18, col="#D97706", label_pos=0.45, label_off=(0.15, -0.30))
    draw_arrow(ax1, (10.02, 2.88), (11.13, 2.88), "Sequencer\nflush", col="#15803D", label_off=(0, 0.36))
    draw_arrow(ax1, (8.78, 2.23), (8.78, 1.42), "Late loser", col="#DC2626", ls=":", label_off=(0.68, 0.0))

    # ===== Panel (b): Concrete Abrupt Crash & Fencing Recovery Timeline =====
    ax2.set_xlim(0, 14)
    ax2.set_ylim(0, 3.25)
    ax2.axis("off")

    bg2 = FancyBboxPatch((0.08, 0.08), 13.84, 3.08, boxstyle="round,pad=0.02,rounding_size=0.18",
                         facecolor="#F7FDF9", edgecolor="#86EFAC", linewidth=1.3, zorder=0)
    ax2.add_patch(bg2)
    ax2.text(0.32, 2.86, "b   Abrupt failure & stale-submission isolation timeline (shard q, step t)", fontsize=11.0, fontweight="bold", color="#0F172A", va="center")
    ax2.text(13.68, 2.86, "Zero step loss · Zero split-brain", fontsize=8.8, color="#15803D", ha="right", va="center")

    # Timeline axis
    ax2.plot([0.8, 13.2], [1.45, 1.45], color="#94A3B8", lw=2.2, zorder=1)
    events = [
        (1.3, "#2563EB", "$t_0$", "W1 pulls q@t", "token = 5"),
        (3.7, "#DC2626", "$t_1$", "W1 abrupt crash", "network / preempt"),
        (6.1, "#D97706", "$t_2$", "TTL expires", "lease reclaimed"),
        (8.5, "#16A34A", "$t_3$", "W2 pulls q@t", "token = 6"),
        (10.8, "#15803D", "$t_4$", "W2 commits", "WAL + Merkle"),
        (12.8, "#DC2626", "$t_5$", "W1 late retry", "HTTP 409 blocked"),
    ]
    for ex, ec, et, top_lbl, bot_lbl in events:
        ax2.scatter([ex], [1.45], s=110, color=ec, edgecolor="#FFFFFF", linewidth=1.8, zorder=4)
        ax2.text(ex, 1.72, et, ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=ec)
        ax2.text(ex, 2.22, top_lbl, ha="center", va="center", fontsize=8.6, fontweight="bold", color="#0F172A",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec=ec, lw=1.0))
        ax2.text(ex, 0.72, bot_lbl, ha="center", va="center", fontsize=7.9, color="#475569",
                 bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="#E2E8F0", lw=0.8))

    save_all(fig, "fig_v8_2_lease_state_machine.png")


def build_fig_v8_7_real_llm_scaling_and_fork() -> None:
    d_scale = json.loads((RES_DIR / "scaling_law_10k/scaling_law_10k_results.json").read_text(encoding="utf-8"))
    d_rob = json.loads((OUT_DIR / "v5_robustness_hotswap_results.json").read_text(encoding="utf-8"))

    pts = d_scale["scaling_points"]
    ns = [p["num_agents"] for p in pts]
    tputs = [p["mean_throughput_ag_per_sec"] for p in pts]
    stds = [p["primary_std_pp"] for p in pts]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.1), dpi=300)

    # Panel (a): Real 2xH100 + 2xRTX5090 10,000-Agent LLM Scaling Law
    l1 = ax1.plot(ns, tputs, "-o", color="#2563EB", lw=2.4, markersize=7.5, label="Hetero Cluster Throughput (ag/s)", zorder=4)
    ax1.set_xscale("log")
    ax1.set_ylim(250, 920)
    ax1.set_xlabel("Real LLM Agent Population N (Log Scale)", fontsize=9.6, fontweight="bold")
    ax1.set_ylabel("Measured Cluster Throughput (agents/s)", fontsize=9.6, fontweight="bold", color="#1D4ED8")
    ax1.set_title("(a) 2×H100 + 2×RTX 5090 Real LLM Scaling (N=100 → 10,000)", fontsize=10.3, fontweight="bold", pad=10)
    ax1.grid(True, linestyle="--", alpha=0.45)

    for xv, yv in zip(ns, tputs):
        dy = 26 if xv != 10000 else -42
        ax1.text(xv, yv + dy, f"{yv:.0f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1E40AF")

    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(ns, stds, "--s", color="#DC2626", lw=2.2, markersize=6.8, label="Macro Estimate Std (pp, α=0.645)", zorder=4)
    ax1_r.set_ylabel("Macro Standard Deviation Across Seeds (pp)", fontsize=9.6, fontweight="bold", color="#B91C1C")
    ax1_r.set_ylim(0, 7.2)
    for xv, sv in zip(ns, stds):
        ax1_r.text(xv, sv + 0.25, f"{sv:.2f}pp", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#B91C1C")

    ax1.text(
        0.97, 0.96,
        "210,185 Real LLM Decisions\n"
        "N=10,000: 43.35s · 692.3 ag/s\n"
        "Cut Ratio: 0.67% · Merkle 100%",
        transform=ax1.transAxes, va="top", ha="right", fontsize=7.8, family="monospace",
        bbox=dict(boxstyle="round,pad=0.30", fc="#EFF6FF", ec="#2563EB", lw=0.9),
    )
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right", bbox_to_anchor=(0.98, 0.50), fontsize=7.9, framealpha=0.94)

    # Panel (b): Replay-Free Snapshot Fork Latency (Real Cloud GPU + Control-Plane Scaling)
    r4 = d_rob["exp_r4_fork_scaling"]
    fns = [x["num_agents"] for x in r4]
    flats = [x["fork_latency_ms_mean"] for x in r4]
    fshards = [x["num_shards"] for x in r4]
    fmins = [min(x["fork_latency_samples_ms"]) for x in r4]
    fmaxs = [max(x["fork_latency_samples_ms"]) for x in r4]
    fyerr = [[l - mn for l, mn in zip(flats, fmins)], [mx - l for l, mx in zip(flats, fmaxs)]]

    ax2.errorbar(fns, flats, yerr=fyerr, fmt="-o", color="#2563EB", lw=2.3, markersize=7, capsize=4,
                 label="Control-Plane Fork Scaling (3-run range)", zorder=4)
    for xv, lv, mx, sh in zip(fns, flats, fmaxs, fshards):
        ax2.text(xv, mx + 9, f"{lv:.1f} ms\n({sh} shards)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F172A")

    # Overlay Real Cloud GPU Fork measurements!
    gpu_ns = [240, 600, 600, 600]
    gpu_ms = [42.79, 59.40, 59.91, 85.09]
    ax2.scatter(gpu_ns, gpu_ms, marker="D", s=68, color="#16A34A", edgecolor="#064E3B", lw=1.0, zorder=5,
                label="Real Cloud GPU Forks (H100+5090 / 4×5090)")
    ax2.annotate("H100+5090 Live Fork\n42.79 ms (N=240)", xy=(240, 42.79), xytext=(290, 22),
                 arrowprops=dict(arrowstyle="->", color="#15803D", lw=1.2), fontsize=7.8, fontweight="bold", color="#15803D")
    ax2.annotate("4×5090 3-Domain Forks\n59.4–85.1 ms (N=600)", xy=(600, 85.09), xytext=(720, 68),
                 arrowprops=dict(arrowstyle="->", color="#15803D", lw=1.2), fontsize=7.8, fontweight="bold", color="#15803D")

    ax2.set_xlabel("Population Scale N (LLM Agents)", fontsize=9.6, fontweight="bold")
    ax2.set_ylabel("Replay-Free Snapshot Fork Latency (ms)", fontsize=9.6, fontweight="bold")
    ax2.set_xlim(0, 1380)
    ax2.set_ylim(0, 320)
    ax2.set_title("(b) Replay-Free Counterfactual Snapshot Forking (Real GPU & Scaling)", fontsize=10.3, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.0, framealpha=0.94)

    fig.tight_layout(pad=1.6)
    save_all(fig, "fig_v8_7_real_llm_10k_scaling_and_fork.png")


if __name__ == "__main__":
    build_fig_v8_2_state_machine()
    build_fig_v8_7_real_llm_scaling_and_fork()
