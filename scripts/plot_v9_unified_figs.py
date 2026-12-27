"""Generate publication-grade v9 figures (100% unified YN-9b-Generalist-Final + Qwen3.5-9B):
  - fig_v9_3_admission_and_elasticity.png   (Fig 3, §5.2: P1 GPU Batch Scaling + E1 4-GPU Elasticity & Fault Gate)
  - fig_v9_4_arch_shootout_and_ablation.png (Fig 4, §5.3: E2 5-Arch Head-to-Head + 50 Mbps Progressive Ablation)
  - fig_v9_5_phase_transition_fidelity.png  (Fig 5, §5.4: E3 Real 9B Fidelity Gate + Sim-Roofline Wall Cost)
  - fig_v9_6_coupling_scaling_and_fork.png  (Fig 6, §5.5: E4 Independent vs Coupled Scaling + Snapshot Fork)
Zero missing glyphs, zero overlapping labels, 300 DPI.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
DATA_PATH = RES_DIR / "v9_unified_yn9b_shootout_final.json"
OUT_DIR = RES_DIR / "v9_figures"
PAPER_FIG_DIR = ROOT / "paper" / "figures"
ART_DIR = Path(r"C:\Users\guojiamei\.gemini\antigravity\brain\2b1ced93-a864-4396-83c2-7047cbeba153")

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.0,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
})

C_BLUE = "#2563EB"
C_BLUE_L = "#93C5FD"
C_GREEN = "#16A34A"
C_GREEN_L = "#86EFAC"
C_TEAL = "#0D9488"
C_SLATE = "#64748B"
C_SLATE_L = "#CBD5E1"
C_AMBER = "#D97706"
C_RED = "#DC2626"
C_RED_L = "#FCA5A5"
C_INDIGO = "#4F46E5"


def style_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.85, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#334155", labelsize=9.2)


def save_all(fig, fname: str) -> None:
    for d in (OUT_DIR, PAPER_FIG_DIR, ART_DIR):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / fname, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"SAVED {fname} -> v9_figures / paper/figures / Artifact")


def build_fig3_admission_elasticity(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8), dpi=300, gridspec_kw={"wspace": 0.25})

    # Panel (a): P1 GPU Batch Throughput & Padding Waste (H100 vs RTX 5090)
    h100_f = data["stage_p1_profile"]["H100"]["fast_sweep"]
    r5090_f = data["stage_p1_profile"]["RTX5090"]["fast_sweep"]

    tps_h = [x["dec_per_s"] for x in h100_f]
    tps_5 = [x["dec_per_s"] for x in r5090_f]
    x_labels = ["24", "48", "96", "192", "384"]
    x_pos_h = np.arange(len(tps_h))
    x_pos_5 = np.arange(len(tps_5))

    ax1.plot(x_pos_h, tps_h, "-o", color=C_BLUE, lw=2.3, ms=7.5, label="H100 80GB Fast (峰值 22.26 dec/s)", zorder=4)
    ax1.plot(x_pos_5, tps_5, "-s", color=C_GREEN, lw=2.3, ms=7.2, label="RTX 5090 32GB Fast (峰值 12.96 dec/s)", zorder=4)
    ax1.axhline(18.65, color=C_BLUE, ls=":", lw=1.4, alpha=0.85, label="H100 Dual System 1.5 (18.65 dec/s)")
    ax1.axhline(10.88, color=C_GREEN, ls=":", lw=1.4, alpha=0.85, label="RTX 5090 Dual System 1.5 (10.88 dec/s)")

    ax1.scatter([2], [22.26], s=140, facecolors="none", edgecolors=C_BLUE, lw=2.0, zorder=5)
    ax1.annotate(
        "最优 bs=96: 22.26 dec/s (pad 1.59%)",
        xy=(2, 22.26), xytext=(2.05, 24.4),
        fontsize=8.2, fontweight="bold", color=C_BLUE, ha="center",
        bbox=dict(boxstyle="round,pad=0.2", fc="#EFF6FF", ec="#93C5FD", lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1),
    )
    ax1.scatter([0], [12.96], s=140, facecolors="none", edgecolors=C_GREEN, lw=2.0, zorder=5)
    ax1.annotate(
        "最优 bs=24: 12.96 dec/s (pad 0.39%)",
        xy=(0, 12.96), xytext=(1.55, 14.9),
        fontsize=8.2, fontweight="bold", color=C_GREEN, ha="center",
        bbox=dict(boxstyle="round,pad=0.2", fc="#ECFDF5", ec="#86EFAC", lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.1),
    )

    ax1.text(
        0.03, 0.04,
        "跨芯片等价验真 (24 探针): max JSD <= $4.43\\times 10^{-5}$ · Top-1 = 100%\n"
        "行为准入闸门: 4/4 正常卡 Grade A 接纳 · 3/3 异常卡拦截",
        transform=ax1.transAxes, fontsize=8.0, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.38", fc="#F8FAFC", ec="#93C5FD", lw=1.0),
    )

    ax1.set_xticks(range(len(x_labels)))
    ax1.set_xticklabels(x_labels)
    ax1.set_xlabel("候选批大小 (Candidate Batch Size)", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax1.set_ylabel("单卡实测吞吐 (dec/s)", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax1.set_ylim(4.5, 31.8)
    ax1.set_title("a   统一 9B 双系统跨芯片批处理剖析与行为等价准入", fontsize=10.5, fontweight="bold", loc="left", color="#0F172A", pad=10)
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.4, columnspacing=0.9)
    style_ax(ax1)

    # Panel (b): E1 Table 2 Real 4-GPU CoordinatorEngine Elasticity (F0 / F1 / F2)
    t2 = data["stage_e1"]["table2_elasticity"]
    traces = ["F0", "F1", "F2"]
    trace_labels = ["F0 常态运行\n(4 GPU 稳定)", "F1 50% 突发强杀\n(SIGKILL 2/4 卡)", "F2 全周期热插拔\n(热加入+排水+重入)"]
    rp_dec = [next(r["dec_per_s"] for r in t2 if r["system"] == "Random-Push" and r["trace"] == tr) for tr in traces]
    ss_dec = [next(r["dec_per_s"] for r in t2 if r["system"] == "ssinfra" and r["trace"] == tr) for tr in traces]
    ss_rec = [next(r["recovery_s"] for r in t2 if r["system"] == "ssinfra" and r["trace"] == tr) for tr in traces]

    x = np.arange(len(traces))
    w = 0.34
    b1 = ax2.bar(x - w / 2, rp_dec, w, color=C_SLATE_L, edgecolor=C_SLATE, lw=1.1, label="Random-Push (基线)", zorder=3)
    b2 = ax2.bar(x + w / 2, ss_dec, w, color=C_BLUE, edgecolor="#1D4ED8", lw=1.1, label="ssinfra (亲和租约+围栏)", zorder=3)

    for bars, col in ((b1, "#475569"), (b2, "#1D4ED8")):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.2f}", ha="center", va="bottom",
                     fontsize=8.5, fontweight="bold", color=col)

    ax2.text(0, 56.8, "+9.1% 吞吐", ha="center", fontsize=8.3, fontweight="bold", color=C_GREEN,
             bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec="#86EFAC", lw=0.8))
    ax2.text(1, 44.5, f"+6.5% · 恢复 {ss_rec[1]:.2f}s\n409 拦截 4 次陈旧提交", ha="center", fontsize=8.0, fontweight="bold", color=C_AMBER,
             bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec="#FCD34D", lw=0.8))
    ax2.text(2, 33.5, f"排水/重入 {ss_rec[2]:.2f}s\n零丢步 · Merkle 100%", ha="center", fontsize=8.0, fontweight="bold", color=C_TEAL,
             bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec="#5EEAD4", lw=0.8))

    ax2.set_xticks(x)
    ax2.set_xticklabels(trace_labels, fontsize=8.8)
    ax2.set_ylabel("端到端实测吞吐 (dec/s)", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax2.set_ylim(0, 65)
    ax2.set_title("b   真实四卡集群 (2×H100+2×5090) 动态弹性与突发强杀恢复", fontsize=10.5, fontweight="bold", loc="left", color="#0F172A", pad=10)
    ax2.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.3)
    style_ax(ax2)

    save_all(fig, "fig_v9_3_admission_and_elasticity.png")


def build_fig4_arch_shootout_ablation(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=300, gridspec_kw={"wspace": 0.30})

    rows = data["stage_e2"]["table3_shootout"]
    archs = ["Random-Push", "Static-Graph", "Batch-Engine", "ssinfra-Sync", "ssinfra-Full"]
    arch_disp = ["Random-\nPush", "Static-\nGraph", "Batch-\nEngine", "ssinfra-\nSync", "ssinfra-\nFull"]

    eis_100 = [next(r["eis_star"] for r in rows if r["system"] == a and r["mbps"] == 100) for a in archs]
    eis_50 = [next(r["eis_star"] for r in rows if r["system"] == a and r["mbps"] == 50) for a in archs]
    wall_50 = [next(r["wall_s"] for r in rows if r["system"] == a and r["mbps"] == 50) for a in archs]

    x = np.arange(len(archs))
    w = 0.35
    ax1.bar(x - w / 2, eis_100, w, color=C_BLUE_L, edgecolor=C_BLUE, lw=1.0, label="100 Mbps (20 ms RTT) EIS*", zorder=3)
    b2 = ax1.bar(x + w / 2, eis_50, w, color=C_BLUE, edgecolor="#1E40AF", lw=1.0, label="50 Mbps (20 ms RTT) EIS*", zorder=3)
    b2[-1].set_facecolor(C_GREEN)
    b2[-1].set_edgecolor("#15803D")

    for i, bar in enumerate(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 7, f"{h:.1f}", ha="center", va="bottom",
                 fontsize=8.2, fontweight="bold", color="#15803D" if i == 4 else "#1E40AF")

    ax1_r = ax1.twinx()
    ax1_r.plot(x, wall_50, "-D", color=C_AMBER, lw=2.1, ms=6.2, label="50 Mbps 墙钟耗时 (s)", zorder=5)
    for xi, ws in zip(x, wall_50):
        off = 10.5 if xi < 2 else (11.0 if xi == 2 else 11.5)
        ax1_r.text(
            xi, ws + off, f"{ws:.1f}s", ha="center", fontsize=8.0, fontweight="bold", color="#92400E", zorder=6,
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="#FCD34D", lw=0.8, alpha=0.94),
        )
    ax1_r.set_ylabel("端到端墙钟耗时 (s)", fontsize=9.5, fontweight="bold", color="#B45309")
    ax1_r.set_ylim(50, 215)
    ax1_r.spines["top"].set_visible(False)
    ax1_r.tick_params(axis="y", colors="#B45309", labelsize=9.0)

    ax1.text(
        0.03, 0.90,
        "ssinfra-Full 全指标领先: 1.83× EIS* (vs Static-Graph) · 1.15× (vs Batch-Engine)",
        transform=ax1.transAxes, fontsize=7.9, fontweight="bold", color="#15803D",
        bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec="#86EFAC", lw=0.9),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(arch_disp, fontsize=8.8)
    ax1.set_ylabel("严格单调有效交互效能分 (EIS*)", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax1.set_ylim(0, 515)
    ax1.set_title("a   统一 9B 五架构头对头对抗 (真实 OS TCP 100 / 50 Mbps)", fontsize=10.3, fontweight="bold", loc="left", color="#0F172A", pad=10)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.7)
    style_ax(ax1)

    # Panel (b): Progressive Ablation @ 50 Mbps (WAN MiB vs EIS*)
    abl_names = ["Batch-Engine", "+MultiplexFold", "+Rebalance", "+HubMirror", "ssinfra-Sync", "ssinfra-Full"]
    abl_disp = ["Batch-\nEngine", "+Multi-\nplexFold", "+Rebal-\nance", "+Hub-\nMirror", "+TieredMem\n(Sync)", "+Overlap\n(Full)"]
    wan_vals = [next(r["wan_mib"] for r in rows if r["system"] == a and r["mbps"] == 50) for a in abl_names]
    eis_vals = [next(r["eis_star"] for r in rows if r["system"] == a and r["mbps"] == 50) for a in abl_names]

    x2 = np.arange(len(abl_names))
    bar_cols = [C_SLATE_L, "#BAE6FD", "#7DD3FC", "#38BDF8", C_BLUE_L, C_GREEN_L]
    edge_cols = [C_SLATE, "#0284C7", "#0284C7", "#0369A1", C_BLUE, C_GREEN]
    bars = ax2.bar(x2, wan_vals, 0.52, color=bar_cols, edgecolor=edge_cols, lw=1.1, label="真实 TCP 跨网流量 (MiB)", zorder=3)

    for i, (bar, wv) in enumerate(zip(bars, wan_vals)):
        ax2.text(bar.get_x() + bar.get_width() / 2, wv + 0.16, f"{wv:.2f} MiB", ha="center", va="bottom",
                 fontsize=8.0, fontweight="bold", color="#15803D" if i >= 4 else "#334155")

    ax2_r = ax2.twinx()
    ax2_r.plot(x2, eis_vals, "-o", color=C_INDIGO, lw=2.3, ms=6.8, label="严格单调 EIS*", zorder=5)
    offsets = [9.5, 9.5, -16.5, -16.5, 10.0, 10.0]
    for xi, ev, off in zip(x2, eis_vals, offsets):
        ax2_r.text(
            xi, ev + off, f"{ev:.1f}", ha="center", fontsize=8.0, fontweight="bold", color=C_INDIGO, zorder=6,
            bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none", alpha=0.88),
        )
    ax2_r.set_ylabel("有效交互效能分 (EIS*)", fontsize=9.5, fontweight="bold", color=C_INDIGO)
    ax2_r.set_ylim(280, 455)
    ax2_r.spines["top"].set_visible(False)
    ax2_r.tick_params(axis="y", colors=C_INDIGO, labelsize=9.0)

    # Clean sky placement for callout box (zero bar/label overlap!)
    ax2.annotate(
        "三级记忆+批量压缩:\nWAN 58.5×↓ · 内存 7.39×↓\nTCP 帧 2,034→200",
        xy=(4.5, 0.65), xytext=(4.15, 2.55),
        fontsize=7.9, fontweight="bold", color="#15803D", ha="center",
        bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec="#86EFAC", lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.3),
        zorder=7,
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(abl_disp, fontsize=8.5)
    ax2.set_ylabel("真实 OS TCP 跨网流量 (MiB)", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax2.set_ylim(0, 8.8)
    ax2.set_title("b   50 Mbps 渐进消融：跨网流量压降与效能协同跃升", fontsize=10.3, fontweight="bold", loc="left", color="#0F172A", pad=10)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.9)
    style_ax(ax2)

    save_all(fig, "fig_v9_4_arch_shootout_and_ablation.png")


def build_fig5_phase_transition_fidelity(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.7), dpi=300, gridspec_kw={"wspace": 0.26})

    rows = data["stage_e3"]["table4_fidelity"]
    pols = [r["policy"] for r in rows]
    jsds = [r["peak_jsd"] for r in rows]
    dtcs = [r["delta_tc"] for r in rows]
    walls = [r["wall_s"] for r in rows]
    passes = [r["pass_pct"] >= 99.0 for r in rows]

    x = np.arange(len(pols))
    # Panel (a): Peak JSD & Tipping-Point Error Δtc
    cols = [C_GREEN if p else C_RED_L for p in passes]
    ecs = ["#15803D" if p else C_RED for p in passes]
    bars = ax1.bar(x, jsds, 0.52, color=cols, edgecolor=ecs, lw=1.2, zorder=3, label="峰值宏观漂移 (Peak JSD)")
    ax1.axhline(0.05, color=C_RED, ls="--", lw=1.5, zorder=4, label="离线保真门槛 (Peak JSD <= 0.05)")

    for bar, jv, dtc, ok in zip(bars, jsds, dtcs, passes):
        tag = "PASS" if ok else "FAIL"
        col = "#15803D" if ok else "#B91C1C"
        ax1.text(bar.get_x() + bar.get_width() / 2, jv + 0.011,
                 f"{jv:.5f}\nΔtc={dtc} ({tag})", ha="center", va="bottom",
                 fontsize=7.6, fontweight="bold", color=col)

    ax1.annotate(
        "零先验 UCB 自适应:\nPeak JSD 较 Fixed-3 降 209.6×\nΔtc = 0 步精确锁定",
        xy=(5.0, 0.068), xytext=(4.52, 0.422),
        fontsize=7.7, fontweight="bold", color="#15803D", ha="center",
        bbox=dict(boxstyle="round,pad=0.30", fc="#ECFDF5", ec="#86EFAC", lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.4, connectionstyle="arc3,rad=-0.10"),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(pols, fontsize=8.9, fontweight="bold")
    ax1.set_ylabel("峰值宏观分布漂移 (Peak JSD)", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax1.set_ylim(0, 0.515)
    ax1.set_title("a   真实 9B 动态改边相变保真度与拐点误差 (N=256, T=20)", fontsize=10.3, fontweight="bold", loc="left", color="#0F172A", pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.0)
    style_ax(ax1)

    # Panel (b): Speed-Fidelity Trade-off & Sim-Roofline Wall Overhead
    w_cols = [C_BLUE if p == "Sync" else (C_GREEN if p == "Adaptive" else C_SLATE_L) for p in pols]
    w_ecs = ["#1D4ED8" if p == "Sync" else ("#15803D" if p == "Adaptive" else C_SLATE) for p in pols]
    bars2 = ax2.bar(x, walls, 0.52, color=w_cols, edgecolor=w_ecs, lw=1.2, zorder=3)

    for i, (bar, wv, ok) in enumerate(zip(bars2, walls, passes)):
        badge = "[PASS] 有效" if ok else "[FAIL] 淘汰"
        col = "#1D4ED8" if pols[i] == "Sync" else ("#15803D" if pols[i] == "Adaptive" else "#64748B")
        ax2.text(bar.get_x() + bar.get_width() / 2, wv + 2.6, f"{wv:.1f}s\n{badge}",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)

    ax2.axhline(115.59, color=C_BLUE, ls=":", lw=1.3, alpha=0.8)
    ax2.text(
        0.03, 0.78,
        "保真门槛筛选结论 (Peak JSD <= 0.05 且 Δtc <= 1):\n"
        "- Fixed-1/2/3 全部失真淘汰 (0% 通过率)，不可用于相变推演\n"
        "- ssinfra-Sync 获唯一最高有效效能分 (EIS* = 879.0, 0 漂移)\n"
        "- ssinfra-Adaptive 零先验锁相 (Peak JSD = 0.00166, 100% 通过)",
        transform=ax2.transAxes, fontsize=7.8, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.38", fc="#F8FAFC", ec="#93C5FD", lw=1.0),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(pols, fontsize=8.9, fontweight="bold")
    ax2.set_ylabel("20 步双系统端到端墙钟耗时 (s)", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax2.set_ylim(0, 222)
    ax2.set_title("b   保真门槛筛选下的端到端执行表现 (仅 ssinfra 双模式通过)", fontsize=10.2, fontweight="bold", loc="left", color="#0F172A", pad=10)
    style_ax(ax2)

    save_all(fig, "fig_v9_5_phase_transition_fidelity.png")


def build_fig6_coupling_scaling_fork(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.7), dpi=300, gridspec_kw={"wspace": 0.27})

    groups = ["N=1,000\n(3卡吞吐加权)", "N=5,000\n(3卡吞吐加权)", "N=10,000\n(4卡均分基线)"]
    be_cpl = [40.52, 51.48, 62.67]
    ss_cpl = [43.12, 52.08, 46.09]
    be_wan = [5.05, 10.47, 14.63]
    ss_wan = [0.11, 0.33, 0.80]
    ret_ss = [97.9, 101.1, 100.0]

    x = np.arange(len(groups))
    w = 0.33
    b1 = ax1.bar(x - w / 2, be_cpl, w, color=C_SLATE_L, edgecolor=C_SLATE, lw=1.1, label="Batch-Engine 社会耦合吞吐 (dec/s)", zorder=3)
    b2 = ax1.bar(x + w / 2, ss_cpl, w, color=C_BLUE, edgecolor="#1D4ED8", lw=1.1, label="ssinfra 社会耦合吞吐 (dec/s)", zorder=3)

    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.2f}", ha="center", va="bottom",
                 fontsize=8.2, fontweight="bold", color="#475569")
    for i, bar in enumerate(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.2f}\n({ret_ss[i]:.1f}%)",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1D4ED8")

    ratios = [5.05 / 0.11, 10.47 / 0.33, 14.63 / 0.80]
    y_badges = [55.0, 65.0, 72.5]
    for xi, r, bw, sw, yb in zip(x, ratios, be_wan, ss_wan, y_badges):
        ax1.text(xi, yb, f"WAN {r:.1f}×↓ ({bw:.2f}→{sw:.2f} MiB)", ha="center", fontsize=7.8, fontweight="bold",
                 color="#15803D", bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec="#86EFAC", lw=0.85))

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=8.9, fontweight="bold")
    ax1.set_ylabel("真实 9B 社会耦合吞吐 (dec/s)", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax1.set_ylim(0, 83)
    ax1.set_title("a   独立批处理 vs 社会耦合规模扩展 (耦合留存率 97.7%–101.1%)", fontsize=10.2, fontweight="bold", loc="left", color="#0F172A", pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.9)
    style_ax(ax1)

    # Panel (b): Replay-Free Snapshot Counterfactual Fork Latency (N=1,000 -> 5,000 -> 10,000)
    ns = np.array([1000, 5000, 10000])
    forks = np.array([32.45, 134.20, 248.57])
    lin_ref = forks[0] * (ns / ns[0])

    ax2.plot(ns, lin_ref, "--", color=C_SLATE, lw=1.6, label="严格线性参考 O(N) (32.45 → 324.5 ms)", zorder=2)
    ax2.plot(ns, forks, "-o", color=C_TEAL, lw=2.6, ms=8.5, label="ssinfra 免重放快照反事实分叉 (实测)", zorder=4)
    ax2.fill_between(ns, forks, lin_ref, color="#CCFBF1", alpha=0.45, zorder=1)

    ann_pos = [(2500, 20), (6400, 92), (8900, 182)]
    for (n_val, f_val), (tx, ty) in zip(zip(ns, forks), ann_pos):
        ax2.annotate(
            f"N={n_val:,}: {f_val:.2f} ms",
            xy=(n_val, f_val), xytext=(tx, ty),
            fontsize=8.4, fontweight="bold", color="#0F766E", ha="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec="#5EEAD4", lw=0.85),
            arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1),
        )

    ax2.text(
        0.04, 0.56,
        "三点实测亚线性扩展:\n"
        "- 人口放大 10× (1K → 10K)\n"
        "- 分叉耗时仅增 7.66× (0.25 s 级)\n"
        "- 按吞吐折算较重跑提速约 1,746×",
        transform=ax2.transAxes, fontsize=8.2, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.38", fc="#F8FAFC", ec="#99F6E4", lw=1.0),
    )

    ax2.set_xticks([1000, 5000, 10000])
    ax2.set_xticklabels(["1,000", "5,000", "10,000"], fontsize=9.2)
    ax2.set_xlabel("真实 9B 智能体规模 N", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax2.set_ylabel("免重放历史快照分叉延迟 (ms)", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax2.set_ylim(0, 365)
    ax2.set_xlim(300, 10800)
    ax2.set_title("b   万人级真实 9B 状态账本免重放反事实分叉时延扩展", fontsize=10.2, fontweight="bold", loc="left", color="#0F172A", pad=10)
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.0)
    style_ax(ax2)

    save_all(fig, "fig_v9_6_coupling_scaling_and_fork.png")


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    build_fig3_admission_elasticity(data)
    build_fig4_arch_shootout_ablation(data)
    build_fig5_phase_transition_fidelity(data)
    build_fig6_coupling_scaling_fork(data)
    print("ALL 4 POLISHED V9 FIGURES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
