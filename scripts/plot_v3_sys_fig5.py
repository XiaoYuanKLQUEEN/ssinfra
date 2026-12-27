"""Generate Fig 5 (WAN Sensitivity 20Mbps->10Gbps & 10K->100M Scale Sweep) with Okabe-Ito colorblind-safe palette."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "v3_infra_benchmark"
ART_DIR = Path(r"C:\Users\guojiamei\.gemini\antigravity\brain\2b1ced93-a864-4396-83c2-7047cbeba153")

# Okabe-Ito colorblind-safe palette (matching paper-writing-cn Section 6)
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_GRAY = "#7F7F7F"


def main() -> None:
    abl = json.loads((OUT_DIR / "v3_ablation_and_scale_results.json").read_text(encoding="utf-8"))
    sup = json.loads((OUT_DIR / "v3_sys_supplemental_results.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4))

    # (a) WAN Bandwidth Sensitivity Sweep (20 Mbps -> 10 Gbps)
    wan_sw = sup["exp_s2_wan_sensitivity"]["sweep"]
    bws = [r["bandwidth_mbps"] for r in wan_sw]
    bw_lbls = ["20M\n家用公网", "50M\n宽带", "100M\n云公网", "500M\n骨干网", "1G\n内网", "10G\n数据中心"]
    eta2 = [r["v2_eta_eff"] * 100 for r in wan_sw]
    eta3 = [r["v3_eta_eff"] * 100 for r in wan_sw]
    gains = [r["eis_gain_x"] for r in wan_sw]

    x = np.arange(len(bws))
    w = 0.34
    ax1.bar(x - w / 2, eta2, width=w, color=OI_VERMILION, label="SingleGraph-LP 算力留存率 η_eff (%)", edgecolor="#1e293b", linewidth=0.6)
    ax1.bar(x + w / 2, eta3, width=w, color=OI_GREEN, label="ssinfra 算力留存率 η_eff (%)", edgecolor="#1e293b", linewidth=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(bw_lbls, fontsize=8.8)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("有效算力留存率 η_eff (%)", fontsize=9.8, fontweight="bold")
    ax1.set_title("(a) 跨带宽敏感度测试 (20 Mbps 公网 → 10 Gbps 内网)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    for xi, e3 in zip(x, eta3):
        ax1.text(xi + w / 2, e3 + 2.0, f"{e3:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065f46")

    ax1_r = ax1.twinx()
    ax1_r.plot(x, gains, color=OI_BLUE, marker="D", linewidth=2.4, markersize=6.5, label="ssinfra 相对基线的 EIS 增益倍数")
    ax1_r.set_yscale("log")
    ax1_r.set_ylim(1.5, 450)
    ax1_r.set_ylabel("EIS 效能增益倍数 (×, 对数坐标)", fontsize=9.8, fontweight="bold", color=OI_BLUE)
    for xi, g in zip(x, gains):
        ax1_r.text(xi, g * 1.22, f"{g:.1f}×", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=OI_BLUE,
                   bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.8, framealpha=0.94)

    # (b) 10K -> 100M (1亿) Scale Sweep
    scales_all = list(abl["exp4_scale_10m"]["scales"]) + list(sup["exp_s1_100m_scale"]["scales"])
    ns = [s["num_agents"] for s in scales_all]
    n_lbls = ["10K", "100K", "1M", "10M", "50M", "100M\n(1亿)"]
    eis_v2 = [s["v2_static"]["eis_edges"] for s in scales_all]
    eis_v3 = [s["v3_full"]["eis_edges"] for s in scales_all]
    steps_v3 = [s["v3_full"]["s_teps"] / 1e6 for s in scales_all]

    xs = np.arange(len(ns))
    ax2.plot(xs, eis_v3, color=OI_GREEN, marker="o", linewidth=2.6, markersize=7.5, label="ssinfra 有效交互分 EIS (eff-edges/s)")
    ax2.plot(xs, eis_v2, color=OI_VERMILION, marker="s", linestyle="--", linewidth=2.2, markersize=6.5, label="SingleGraph-LP EIS (eff-edges/s)")
    ax2.fill_between(xs, eis_v2, eis_v3, color="#d1fae5", alpha=0.35)
    ax2.set_yscale("log")
    ax2.set_ylim(20, 5e6)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(n_lbls, fontsize=9.0, fontweight="bold")
    ax2.set_ylabel("有效交互算力效能分 EIS (对数坐标)", fontsize=9.8, fontweight="bold")
    ax2.set_title("(b) 1万 → 1亿 (100M) 交互Agent 扩展性 (13.0 B/ag, 6,207× 优势)", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)

    for xi, e3, st3 in zip(xs, eis_v3, steps_v3):
        ax2.text(xi, e3 * 1.32, f"{e3/1000:.0f}K\n({st3:.1f}M/s)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#065f46")

    ax2.annotate(
        "1亿 (100M) 实测验证:\n内存仅 1.21 GiB (13.0 B/ag)\nS-TEPS = 35.34M/s\nEIS 领先基线达 6,207×",
        xy=(5, eis_v3[-1]), xytext=(2.2, 1.8e3),
        arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=1.5),
        fontsize=8.2, fontweight="bold", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec=OI_BLUE),
    )
    ax2.legend(loc="lower left", fontsize=8.1, framealpha=0.94)

    fig.suptitle("众包公网带宽敏感度分析与 1亿 (100M) 真实交互智能体规模极限验证", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    p1 = OUT_DIR / "fig_v3_5_wan_sensitivity_and_100m_scale.png"
    fig.savefig(p1, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    if ART_DIR.exists():
        shutil.copy2(p1, ART_DIR / "fig_v3_5_wan_sensitivity_and_100m_scale.png")
    print("Saved Fig 5:", p1)


if __name__ == "__main__":
    main()
