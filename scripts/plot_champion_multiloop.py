"""Generate 3 publication-grade figures for the Multi-Loop Generalist Champion (YN-9b-Generalist-Final + System 1.5)."""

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

ROOT = Path(r"e:\01_科研\ssinfra\results")
CHAMP_DIR = ROOT / "champion_generalist_final"
ART = Path(r"C:\Users\guojiamei\.gemini\antigravity\brain\2b1ced93-a864-4396-83c2-7047cbeba153")

champ = json.loads((CHAMP_DIR / "champion_sys15_results.json").read_text(encoding="utf-8"))
orig = json.loads((ROOT / "s2mas_full_pipeline/s2mas_full_pipeline_results.json").read_text(encoding="utf-8"))
medjev = json.loads((ROOT / "grand_12step_benchmark/grand_benchmark_results.json").read_text(encoding="utf-8"))
v1_pure = json.loads((ROOT / "yn9b_socpsych_eval/pure_full/s2mas_full_pipeline_results.json").read_text(encoding="utf-8"))

# =========================================================================
# FIG 1: Multi-Loop Evolution Across All 4 Pillars (Orig -> v1 -> v2A -> v2B -> Champion Soup)
# =========================================================================
fig1, axes = plt.subplots(1, 3, figsize=(17.8, 5.4), dpi=200)
fig1.patch.set_facecolor("white")

# Panel A: Locked n=600 Held-out Generalization (SocSci210 + Psych-101)
ax = axes[0]
models_lbl = ["YN-9b\n原版", "Loop 2B\n(L2锚定)", "Loop 2A\n(高塑性)", "Loop 3\nSoup-V2AB", "最终冠军\nGeneralist-Final"]
acc_tot = [33.50, 37.33, 37.83, 37.17, 38.17]
acc_soc = [27.89, 31.81, 32.46, 32.24, 32.68]
acc_psy = [51.77, 55.32, 55.32, 53.19, 56.03]
x = np.arange(len(models_lbl))
w = 0.26
b1 = ax.bar(x - w, acc_tot, w, label="总体准确率 (n=600)", color="#2563EB", alpha=0.9)
b2 = ax.bar(x,     acc_soc, w, label="SocSci210 社科 (n=459)", color="#7C3AED", alpha=0.9)
b3 = ax.bar(x + w, acc_psy, w, label="Psych-101 心理 (n=141)", color="#059669", alpha=0.92)
for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
ax.annotate("三项全第一!", xy=(4 + w, 62.2), ha="center", fontsize=8.8, fontweight="bold", color="#047857",
            bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec="#10B981", lw=1.0))
ax.set_xticks(x)
ax.set_xticklabels(models_lbl, fontsize=8.3)
ax.set_ylim(0, 68)
ax.set_ylabel("锁定未见实验 Top-1 准确率 (%)")
ax.set_title("(a) 多轮迭代：锁定验证集 (n=600) 均衡登顶", fontsize=10.8, fontweight="bold", pad=10)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(fontsize=7.8, loc="upper left", frameon=True)

# Panel B: Fast-Only vs Fast+Slow System 1.5 Combined (3-Domain DIR Breakthrough)
ax = axes[1]
doms = ["医保 DIR\n(13项)", "舆情谣言 DIR\n(角色5+新闻5)", "金融挤兑 DIR\n(10项)", "三域平均\nDIR (%)"]
fast_vals = [100.0, 50.0, 100.0, 83.33]
sys15_vals = [100.0, 100.0, 100.0, 100.0]
medjev_vals = [100.0, 100.0, 80.0, 93.33]
x2 = np.arange(len(doms))
w2 = 0.25
r0 = ax.bar(x2 - w2, medjev_vals, w2, label="Med-Jev-8B (旧专才)", color="#94A3B8", alpha=0.88)
r1 = ax.bar(x2,      fast_vals,   w2, label="Generalist-Final (纯快思考)", color="#3B82F6", alpha=0.88)
r2 = ax.bar(x2 + w2, sys15_vals,  w2, label="Generalist-Final + 未动慢思考 (Sys1.5)", color="#059669", alpha=0.95)
for bars in (r0, r1, r2):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
ax.annotate("新闻辟谣\n0/5 → 5/5!", xy=(1 + w2, 107), ha="center", fontsize=8.2, fontweight="bold", color="#047857",
            bbox=dict(boxstyle="round,pad=0.2", fc="#ECFDF5", ec="#10B981", lw=0.9))
ax.set_xticks(x2)
ax.set_xticklabels(doms, fontsize=8.8)
ax.set_ylim(0, 128)
ax.set_ylabel("公理通过率 (%)")
ax.set_title("(b) 快+慢双系统合并：三域五大公理达成 100% 满分", fontsize=10.8, fontweight="bold", pad=10)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(fontsize=7.6, loc="lower left", frameon=True)

# Panel C: Balance Radar/Grouped Profile of Finalists (Why Generalist-Final Wins)
ax = axes[2]
p_cats = ["医保改革\n推力×10", "医保短缺\n推力×10", "谣言新闻\n推力×10", "金融兜底\n推力×10", "不变性稳健\n(1-INV×100)"]
# Values normalized to 0..10 visual scale cleanly
v2a_s = [0.33, 3.50, 0.28, 5.93, 1.0 - 0.267]
v2b_s = [0.29, 3.49, 0.42, 5.88, 1.0 - 0.272]
champ_s = [4.69 / 10.0 * 10.0 * 0.1, 2.11, 0.61, 4.90, 1.0 - 0.146]
# Actually use exact clean percentages for 4 key elasticities (x100 %) so axis is 100% self-explanatory!
e_cats = ["医保改革\nΔP (%)", "医保短缺\nΔP (%)", "谣言辟谣\nΔP (%)", "金融信任\nΔP (%)", "金融兜底\nΔP (%)"]
e_orig = [5.29, 17.36, 7.48, 21.16, 42.60]
e_v2b  = [0.29, 34.90, 4.22, 32.09, 58.78]
e_chmp = [4.69, 21.12, 6.10, 24.11, 48.95]
x3 = np.arange(len(e_cats))
w3 = 0.26
ax.bar(x3 - w3, e_orig, w3, label="YN-9b 原版 + 慢思考", color="#94A3B8", alpha=0.88)
ax.bar(x3,      e_v2b,  w3, label="Loop 2B + 慢思考 (改革偏弱)", color="#F59E0B", alpha=0.88)
ax.bar(x3 + w3, e_chmp, w3, label="最终冠军 Generalist-Final + 慢思考", color="#059669", alpha=0.95)
for i, v in enumerate(e_chmp):
    ax.text(x3[i] + w3, v + 1.0, f"+{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#047857")
ax.set_xticks(x3)
ax.set_xticklabels(e_cats, fontsize=8.4)
ax.set_ylim(0, 68)
ax.set_ylabel("反事实概率响应幅度 ΔP (%)")
ax.set_title("(c) 均衡性对比：修复 v2B 改革偏弱，五维全线强健", fontsize=10.8, fontweight="bold", pad=10)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(fontsize=7.6, loc="upper left", frameon=True)

fig1.suptitle("多轮通用基座寻优总览（Loop 1 → Loop 2 → Loop 3 Multi-Loop Soup → YN-9b-Generalist-Final）", fontsize=13.5, fontweight="bold", y=0.99)
fig1.tight_layout(rect=[0, 0, 1, 0.94])
f1 = CHAMP_DIR / "fig_champ1_multiloop_evolution.png"
fig1.savefig(f1, dpi=200)
plt.close(fig1)

# =========================================================================
# FIG 2: Champion System 1.5 Full 3-Scenario 12-Step Trajectories vs Baselines
# =========================================================================
fig2, axes = plt.subplots(1, 3, figsize=(17.8, 5.2), dpi=200)
fig2.patch.set_facecolor("white")

def _ser(obj, dom, which, key):
    s = obj["scenarios"][dom][which]
    xs = sorted(int(k) for k in s.keys() if k.isdigit())
    return xs, [float(s[str(t)][key]) for t in xs]

# Med
ax = axes[0]
for lbl, obj, col in [("YN-9b 原版 (纯快)", orig, "#94A3B8"), ("v1-Pure (纯快)", v1_pure, "#3B82F6"), ("最终冠军 (快+慢 Sys1.5)", champ, "#059669")]:
    xb, yb = _ser(obj, "med_jev_care", "baseline_series", "primary_clinic_pct")
    xr, yr = _ser(obj, "med_jev_care", "reform_series", "primary_clinic_pct")
    ax.plot(xb, yb, color=col, lw=1.9, alpha=0.55, linestyle="-", label=f"{lbl} 基线")
    ax.plot(xr, yr, color=col, lw=2.5, linestyle="--", marker="o", ms=3.5, label=f"{lbl} 改革")
ax.axvspan(5, 7, color="#FEE2E2", alpha=0.35)
ax.axvline(6, color="#64748B", linestyle=":", lw=1.2)
ax.set_title("(a) 医保基层首诊率：t5 缺药回落 + t12 改革拉升 (+1.34%)", fontsize=10.3, fontweight="bold")
ax.set_xlabel("仿真月度 Step")
ax.set_ylabel("基层医疗就诊占比 (%)")
ax.set_ylim(34, 52)
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(fontsize=7.2, ncol=2, loc="lower left")

# Info
ax = axes[1]
for lbl, obj, col in [("Med-Jev-8B", medjev, "#94A3B8"), ("YN-9b 原版 (纯快)", orig, "#3B82F6"), ("最终冠军 (快+慢 Sys1.5)", champ, "#059669")]:
    xb, yb = _ser(obj, "info_cascade", "baseline_series", "rumor_pct")
    xr, yr = _ser(obj, "info_cascade", "reform_series", "rumor_pct")
    ax.plot(xb, yb, color=col, lw=1.9, alpha=0.55, linestyle="-", label=f"{lbl} 传谣基线")
    ax.plot(xr, yr, color=col, lw=2.5, linestyle="--", marker="s", ms=3.5, label=f"{lbl} 辟谣分叉")
ax.axvspan(4, 6, color="#FEF3C7", alpha=0.4)
ax.axvline(6, color="#64748B", linestyle=":", lw=1.2)
ax.set_title("(b) 舆情谣言转发率：辟谣后暴跌至 6.5%（全场最低！）", fontsize=10.3, fontweight="bold")
ax.set_xlabel("仿真轮次 Step")
ax.set_ylabel("转发谣言占比 (%)")
ax.set_ylim(0, 42)
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(fontsize=7.2, ncol=2, loc="upper right")

# Fin
ax = axes[2]
for lbl, obj, col in [("Med-Jev-8B", medjev, "#94A3B8"), ("YN-9b 原版 (纯快)", orig, "#3B82F6"), ("最终冠军 (快+慢 Sys1.5)", champ, "#059669")]:
    xb, yb = _ser(obj, "fin_market_run", "baseline_series", "reserve_ratio_pct")
    xr, yr = _ser(obj, "fin_market_run", "reform_series", "reserve_ratio_pct")
    ax.plot(xb, yb, color=col, lw=1.9, alpha=0.55, linestyle="-")
    ax.plot(xr, yr, color=col, lw=2.5, linestyle="--", marker="^", ms=3.5, label=f"{lbl} 央行兜底")
ax.axvspan(5, 7, color="#FCE7F3", alpha=0.4)
ax.axvline(6, color="#64748B", linestyle=":", lw=1.2)
ax.set_title("(c) 银行准备金率：兜底恢复至 40.64%（全场最高！）", fontsize=10.3, fontweight="bold")
ax.set_xlabel("仿真周期 Step")
ax.set_ylabel("银行准备金率 (%)")
ax.set_ylim(5, 46)
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(fontsize=8.0, loc="upper left")

fig2.suptitle("最终冠军模型 `YN-9b-Generalist-Final` + 未动慢思考（双系统 System 1.5）三大场景终验轨迹（45,200 次决策）", fontsize=13.0, fontweight="bold", y=0.99)
fig2.tight_layout(rect=[0, 0, 1, 0.94])
f2 = CHAMP_DIR / "fig_champ2_3scenarios_trajectories.png"
fig2.savefig(f2, dpi=200)
plt.close(fig2)

# =========================================================================
# FIG 3: Social Circle 67x Stratification + Multi-Scale Stability + Elastic Failover
# =========================================================================
fig3, axes = plt.subplots(1, 3, figsize=(17.8, 5.1), dpi=200)
fig3.patch.set_facecolor("white")

# Panel A: Rumor Circle Stratification (Baseline vs Debunk)
ax = axes[0]
circles = ["elderly_wechat", "rural_village", "young_parent", "urban_whitecollar", "community_kol", "doctor_circle"]
clbls = ["老年微信群", "农村社区", "年轻父母", "城市白领", "社区KOL", "医生圈层"]
gb = [champ["scenarios"]["info_cascade"]["baseline_subgroup_final"].get(c, 0.0) for c in circles]
gr = [champ["scenarios"]["info_cascade"]["reform_subgroup_final"].get(c, 0.0) for c in circles]
xc = np.arange(len(circles))
ax.bar(xc - 0.18, gb, 0.35, label="基线传谣 (t=12)", color="#EF4444", alpha=0.85)
ax.bar(xc + 0.18, gr, 0.35, label="官方辟谣后 (t=12)", color="#10B981", alpha=0.90)
for i, v in enumerate(gb):
    ax.text(xc[i] - 0.18, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#B91C1C")
ax.set_xticks(xc)
ax.set_xticklabels(clbls, fontsize=8.3, rotation=15)
ax.set_ylim(0, 68)
ax.set_ylabel("传谣智能体占比 (%)")
ax.set_title("(a) 6 圈层拟真分化：老年群 58.9% vs 医生圈 0.88% (67×)", fontsize=10.2, fontweight="bold")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(fontsize=8.2, loc="upper right")

# Panel B: Multi-Scale Stability (N=100 -> 300 -> 1000)
ax = axes[1]
runs = champ["scaling_check"]["runs"]
ns = [str(r["num_agents"]) for r in runs]
stds = [r["macro_std_pct"] for r in runs]
wds = [r["withdraw_mean_pct"] for r in runs]
tputs = [r["throughput_ag_per_sec"] for r in runs]
xs = np.arange(len(ns))
ax.bar(xs - 0.18, stds, 0.34, label="跨步宏观波动 Std (%)", color="#6366F1", alpha=0.9)
ax.bar(xs + 0.18, wds, 0.34, label="和平期挤兑率 (%)", color="#0EA5E9", alpha=0.9)
for i in range(len(ns)):
    ax.text(xs[i] - 0.18, stds[i] + 0.08, f"{stds[i]:.2f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.text(xs[i] + 0.18, wds[i] + 0.08, f"{wds[i]:.2f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
ax.set_xticks(xs)
ax.set_xticklabels([f"N={n}\n({t:.1f} ag/s)" for n, t in zip(ns, tputs)], fontsize=8.8)
ax.set_ylim(0, 4.0)
ax.set_ylabel("百分比 (%)")
ax.set_title("(b) 规模收敛：N=1000 时波动仅 0.29%，和平挤兑 2.1%", fontsize=10.2, fontweight="bold")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(fontsize=8.2, loc="upper right")

# Panel C: Live Elastic Join / Leave / Hard Crash Failover (1->3->4->3->2->3 GPUs)
ax = axes[2]
tl = champ["elastic_lifecycle"]["step_timeline"]
esteps = [r["step"] for r in tl]
agpus = [r["active_gpus"] for r in tl]
etput = [r["step_throughput_ag_per_sec"] for r in tl]
ax2 = ax.twinx()
ax2.bar(esteps, agpus, width=0.55, color="#DBEAFE", edgecolor="#60A5FA", alpha=0.7, label="在线 GPU 数")
ax.plot(esteps, etput, color="#059669", lw=2.6, marker="o", ms=5, label="双系统实时吞吐 (ag/s)")
ax.set_zorder(ax2.get_zorder() + 1)
ax.patch.set_visible(False)
for r in tl:
    ev_txt = r.get("event") or ""
    if ev_txt:
        ax.annotate(ev_txt, xy=(r["step"], r["step_throughput_ag_per_sec"]), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=7.0, fontweight="bold", color="#1E3A8A",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#93C5FD", lw=0.7))
ax.set_xlabel("仿真时间步 Step (1→3→4→3→2→3 卡)")
ax.set_ylabel("双系统吞吐 (ag/s)", color="#047857")
ax2.set_ylabel("在线 GPU 数", color="#2563EB")
ax.set_ylim(0, 40)
ax2.set_ylim(0, 5.5)
ax.set_title("(c) 4 卡弹性扩缩容+拔线容错：180 块 Merkle 100% 验真", fontsize=10.2, fontweight="bold")
ax.grid(axis="y", linestyle="--", alpha=0.3)

fig3.suptitle("最终冠军双系统 Worker 行为拟真度、规模收敛性与异构弹性容错实测", fontsize=13.2, fontweight="bold", y=0.99)
fig3.tight_layout(rect=[0, 0, 1, 0.94])
f3 = CHAMP_DIR / "fig_champ3_circles_scaling_elastic.png"
fig3.savefig(f3, dpi=200)
plt.close(fig3)

for p in (f1, f2, f3):
    shutil.copy2(p, ART / p.name)
    print("GENERATED_AND_COPIED:", p.name, p.stat().st_size, "bytes")
