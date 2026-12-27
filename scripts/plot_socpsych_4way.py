"""Generate 3 publication-grade 4-model comparison figures for YN-9b-SocPsych evaluation."""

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
OUT = ROOT / "yn9b_socpsych_eval"
ART = Path(r"C:\Users\guojiamei\.gemini\antigravity\brain\2b1ced93-a864-4396-83c2-7047cbeba153")

ts = json.loads((OUT / "training_summary.json").read_text(encoding="utf-8"))
medjev = json.loads((ROOT / "grand_12step_benchmark/grand_benchmark_results.json").read_text(encoding="utf-8"))
orig = json.loads((ROOT / "s2mas_full_pipeline/s2mas_full_pipeline_results.json").read_text(encoding="utf-8"))
merged = json.loads((OUT / "merged_full/s2mas_full_pipeline_results.json").read_text(encoding="utf-8"))
pure = json.loads((OUT / "pure_full/s2mas_full_pipeline_results.json").read_text(encoding="utf-8"))

C_MEDJEV = "#94A3B8"
C_ORIG = "#2563EB"
C_MERGED = "#7C3AED"
C_PURE = "#059669"

# =========================================================================
# FIG 1: Held-out SocSci210/Psych-101 Gains + 4-Model Axioms + Cross-HW JSD
# =========================================================================
fig1, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=200)
fig1.patch.set_facecolor("white")

# Panel A: Held-out Unseen Human Experiments (n=320)
ax = axes[0]
cats = ["总体准确率\n(n=320)", "SocSci210 社科\n(n=241)", "Psych-101 心理\n(n=79)"]
vb = ts["val_before"]
vm = ts["val_after_merged"]
vp = ts["val_after_pure"]
y_orig = [vb["acc"], vb["by_source"]["socsci210"]["acc"], vb["by_source"]["psych101"]["acc"]]
y_merg = [vm["acc"], vm["by_source"]["socsci210"]["acc"], vm["by_source"]["psych101"]["acc"]]
y_pure = [vp["acc"], vp["by_source"]["socsci210"]["acc"], vp["by_source"]["psych101"]["acc"]]

x = np.arange(len(cats))
w = 0.25
b1 = ax.bar(x - w, y_orig, w, label="YN-9b 原版 (未动)", color=C_ORIG, alpha=0.88)
b2 = ax.bar(x,     y_merg, w, label="SocPsych-Merged (α=0.55)", color=C_MERGED, alpha=0.90)
b3 = ax.bar(x + w, y_pure, w, label="SocPsych-Pure (全量微调)", color=C_PURE, alpha=0.92)
for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
# Highlight deltas on Pure
deltas = [vp["acc"] - vb["acc"], vp["by_source"]["socsci210"]["acc"] - vb["by_source"]["socsci210"]["acc"], vp["by_source"]["psych101"]["acc"] - vb["by_source"]["psych101"]["acc"]]
for i, dlt in enumerate(deltas):
    ax.annotate(f"+{dlt:.2f}%", xy=(x[i] + w, y_pure[i] + 4.8), ha="center", fontsize=8.5, fontweight="bold", color="#047857",
                bbox=dict(boxstyle="round,pad=0.18", fc="#ECFDF5", ec="#10B981", lw=0.8))
ax.set_xticks(x)
ax.set_xticklabels(cats, fontsize=9.5)
ax.set_ylabel("未见实验 Top-1 行为预测准确率 (%)")
ax.set_ylim(0, 72)
ax.set_title("(a) 真实人类社科/心理实验泛化涨点 (Held-out)", fontsize=11, fontweight="bold", pad=10)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(fontsize=8.2, loc="upper left", frameon=True)

# Panel B: 4-Model Empirical Truth & Domain DIR & Policy Reform Sensitivity
ax = axes[1]
metrics = ["经验真值\n(/100)", "医保 DIR\n(%)", "金融 DIR\n(%)", "医保改革\n敏感度×10"]
def _reform_mean(obj):
    cases = obj["evaluation_6d"]["domains"]["med_jev_care"]["directional"]["cases"]
    vals = [c["delta"] * 100.0 for c in cases if "primary_reform" in c["case"]]
    return float(np.mean(vals)) * 10.0  # scaled x10 for visual comparability (e.g. 3.30% -> 33.0)

m_data = [
    ("Med-Jev-8B", C_MEDJEV, [medjev["evaluation_6d"]["empirical_truth_score"], 100.0, 80.0, _reform_mean(medjev)]),
    ("YN-9b 原版", C_ORIG,   [orig["evaluation_6d"]["empirical_truth_score"],   100.0, 100.0, _reform_mean(orig)]),
    ("SocPsych-Merged", C_MERGED, [merged["evaluation_6d"]["empirical_truth_score"], 100.0, 100.0, _reform_mean(merged)]),
    ("SocPsych-Pure", C_PURE,     [pure["evaluation_6d"]["empirical_truth_score"],   100.0, 100.0, _reform_mean(pure)]),
]
x2 = np.arange(len(metrics))
w2 = 0.19
for idx, (lbl, col, vals) in enumerate(m_data):
    offs = (idx - 1.5) * w2
    bars = ax.bar(x2 + offs, vals, w2, label=lbl, color=col, alpha=0.9)
    for j, bar in enumerate(bars):
        h = bar.get_height()
        txt = f"{h/10:.2f}%" if j == 3 else f"{h:.0f}"
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, txt, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
ax.set_xticks(x2)
ax.set_xticklabels(metrics, fontsize=9)
ax.set_ylim(0, 128)
ax.set_ylabel("得分 / 通过率 (%)")
ax.set_title("(b) 四模型跨场景无遗忘验证与改革敏感度 (+32.7%)", fontsize=11, fontweight="bold", pad=10)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(fontsize=8, loc="upper right", ncol=2, frameon=True)

# Panel C: Cross-HW JSD (H100 vs RTX 5090) & Med Prompt-Invariance JSD (Log Scale)
ax = axes[2]
jsd_cats = ["跨硬件 JSD\n(医保)", "跨硬件 JSD\n(谣言)", "跨硬件 JSD\n(金融)", "医保提示不变性\nINV JSD"]
def _get_jsds(obj):
    doms = obj["evaluation_6d"]["domains"]
    return [
        max(1e-6, float(doms["med_jev_care"]["cross_hardware"]["mean_jsd"])),
        max(1e-6, float(doms["info_cascade"]["cross_hardware"]["mean_jsd"])),
        max(1e-6, float(doms["fin_market_run"]["cross_hardware"]["mean_jsd"])),
        max(1e-6, float(doms["med_jev_care"]["invariance"]["mean_jsd"])),
    ]
j_series = [
    ("Med-Jev-8B", C_MEDJEV, _get_jsds(medjev)),
    ("YN-9b 原版", C_ORIG,   _get_jsds(orig)),
    ("SocPsych-Merged", C_MERGED, _get_jsds(merged)),
    ("SocPsych-Pure", C_PURE,     _get_jsds(pure)),
]
x3 = np.arange(len(jsd_cats))
for idx, (lbl, col, vals) in enumerate(j_series):
    offs = (idx - 1.5) * w2
    bars = ax.bar(x3 + offs, vals, w2, label=lbl, color=col, alpha=0.9)
ax.set_yscale("log")
ax.set_ylim(5e-7, 5e-3)
ax.axhline(0.015, color="#DC2626", linestyle=":", lw=1.2, label="Grade-A 准入门槛 (0.015)")
ax.set_xticks(x3)
ax.set_xticklabels(jsd_cats, fontsize=8.8)
ax.set_ylabel("JSD 散度 (对数坐标，越低越好)")
ax.set_title("(c) H100 vs RTX 5090 跨硬件精度漂移与提示不变性", fontsize=11, fontweight="bold", pad=10)
ax.grid(axis="y", which="both", linestyle="--", alpha=0.3)
ax.legend(fontsize=7.6, loc="upper left", frameon=True)

fig1.suptitle("S²-MAS YN-9b 社科+心理增量微调（75% SocSci210 + 25% Psych-101）核心评测对比", fontsize=13.5, fontweight="bold", y=0.99)
fig1.tight_layout(rect=[0, 0, 1, 0.94])
f1_path = OUT / "fig1_socpsych_training_and_axioms.png"
fig1.savefig(f1_path, dpi=200)
plt.close(fig1)

# =========================================================================
# FIG 2: 3-Scenario 12-Step Trajectories (Baseline vs Policy Fork)
# =========================================================================
fig2, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=200)
fig2.patch.set_facecolor("white")
steps = list(range(1, 13))

def _ser(obj, dom, which, key):
    s = obj["scenarios"][dom][which]
    xs = sorted(int(k) for k in s.keys() if k.isdigit())
    ys = [float(s[str(t)][key]) for t in xs]
    return xs, ys

# Med
ax = axes[0]
for lbl, obj, col in [("YN-9b 原版", orig, C_ORIG), ("SocPsych-Merged", merged, C_MERGED), ("SocPsych-Pure", pure, C_PURE)]:
    xb, yb = _ser(obj, "med_jev_care", "baseline_series", "primary_clinic_pct")
    xr, yr = _ser(obj, "med_jev_care", "reform_series", "primary_clinic_pct")
    ax.plot(xb, yb, color=col, lw=2.0, alpha=0.55, linestyle="-", label=f"{lbl} (基线)")
    ax.plot(xr, yr, color=col, lw=2.4, linestyle="--", marker="o", ms=3.5, label=f"{lbl} (医保改革)")
ax.axvspan(5, 7, color="#FEE2E2", alpha=0.35, label="药品短缺冲击 (t=5..7)")
ax.axvline(6, color="#64748B", linestyle=":", lw=1.2)
ax.set_title("(a) 医保基层首诊率 (t=12 改革拉升: 原版 -0.25% → Pure +1.33%)", fontsize=10.3, fontweight="bold")
ax.set_xlabel("仿真月度 Step")
ax.set_ylabel("基层医疗就诊占比 (%)")
ax.set_ylim(34, 52)
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(fontsize=7.3, ncol=2, loc="lower left")

# Info
ax = axes[1]
for lbl, obj, col in [("YN-9b 原版", orig, C_ORIG), ("SocPsych-Merged", merged, C_MERGED), ("SocPsych-Pure", pure, C_PURE)]:
    xb, yb = _ser(obj, "info_cascade", "baseline_series", "rumor_pct")
    xr, yr = _ser(obj, "info_cascade", "reform_series", "rumor_pct")
    ax.plot(xb, yb, color=col, lw=2.0, alpha=0.55, linestyle="-", label=f"{lbl} (基线传谣)")
    ax.plot(xr, yr, color=col, lw=2.4, linestyle="--", marker="s", ms=3.5, label=f"{lbl} (官方辟谣)")
ax.axvspan(4, 6, color="#FEF3C7", alpha=0.4, label="病毒式谣言冲击 (t=4..6)")
ax.axvline(6, color="#64748B", linestyle=":", lw=1.2)
ax.set_title("(b) 舆情谣言转发率 (辟谣分叉后骤降至 7.8%–9.8%)", fontsize=10.3, fontweight="bold")
ax.set_xlabel("仿真轮次 Step")
ax.set_ylabel("转发谣言智能体占比 (%)")
ax.set_ylim(0, 32)
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(fontsize=7.3, ncol=2, loc="lower left")

# Fin
ax = axes[2]
for lbl, obj, col in [("Med-Jev-8B", medjev, C_MEDJEV), ("YN-9b 原版", orig, C_ORIG), ("SocPsych-Merged", merged, C_MERGED), ("SocPsych-Pure", pure, C_PURE)]:
    xb, yb = _ser(obj, "fin_market_run", "baseline_series", "reserve_ratio_pct")
    xr, yr = _ser(obj, "fin_market_run", "reform_series", "reserve_ratio_pct")
    ax.plot(xb, yb, color=col, lw=1.8, alpha=0.55, linestyle="-")
    ax.plot(xr, yr, color=col, lw=2.3, linestyle="--", marker="^", ms=3.5, label=f"{lbl} (央行兜底)")
ax.axvspan(5, 7, color="#FCE7F3", alpha=0.4, label="流动性挤兑冲击 (t=5..7)")
ax.axvline(6, color="#64748B", linestyle=":", lw=1.2)
ax.set_title("(c) 银行准备金率 (Merged 兜底恢复至 40.11%，全场最高)", fontsize=10.3, fontweight="bold")
ax.set_xlabel("仿真周期 Step")
ax.set_ylabel("银行准备金率 (%)")
ax.set_ylim(5, 46)
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(fontsize=7.8, loc="upper left")

fig2.suptitle("三大真实锚定社会仿真场景 12 步基线 vs 零拷贝 Merkle 政策分叉轨迹对比（N=600）", fontsize=13.2, fontweight="bold", y=0.99)
fig2.tight_layout(rect=[0, 0, 1, 0.94])
f2_path = OUT / "fig2_socpsych_3scenarios_trajectories.png"
fig2.savefig(f2_path, dpi=200)
plt.close(fig2)

# =========================================================================
# FIG 3: Training Curve + Subgroup Persona Stratification (Rumor & Fin)
# =========================================================================
fig3, axes = plt.subplots(1, 3, figsize=(17.5, 5.1), dpi=200)
fig3.patch.set_facecolor("white")

# Panel A: Training trajectory over 375 steps (6000 rows)
ax = axes[0]
tlog = ts["train_log"]
s_x = [r["seen_rows"] for r in tlog]
s_loss = [r["train_loss"] for r in tlog]
s_acc = [r["train_acc"] for r in tlog]
ax.plot(s_x, s_loss, color="#2563EB", lw=2.2, marker="o", ms=4, label="训练滑动 Loss")
ax.axhline(ts["val_before"]["loss"], color="#EF4444", linestyle="--", lw=1.4, label=f"验证前 Loss ({ts['val_before']['loss']:.4f})")
ax.axhline(ts["val_after_pure"]["loss"], color="#059669", linestyle="-.", lw=1.6, label=f"验证后 Pure Loss ({ts['val_after_pure']['loss']:.4f})")
ax.set_xlabel("累计训练样本数 (75% SocSci210 + 25% Psych-101)")
ax.set_ylabel("Cross-Entropy Loss")
ax.set_title("(a) H100 80GB 增量微调收敛过程 (6,000 条, 0 跳过)", fontsize=10.5, fontweight="bold")
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(fontsize=8, loc="upper right")

# Panel B: Rumor Circle Heterogeneity (Baseline Step 12)
ax = axes[1]
circles = ["elderly_wechat", "rural_village", "young_parent", "urban_whitecollar", "community_kol", "doctor_circle"]
c_labels = ["老年微信群", "农村社区", "年轻父母", "城市白领", "社区KOL", "医生圈层"]
xb = np.arange(len(circles))
wb = 0.25
for idx, (lbl, obj, col) in enumerate([("Med-Jev-8B", medjev, C_MEDJEV), ("YN-9b 原版", orig, C_ORIG), ("SocPsych-Pure", pure, C_PURE)]):
    vals = [obj["scenarios"]["info_cascade"]["baseline_subgroup_final"].get(c, 0.0) for c in circles]
    ax.bar(xb + (idx - 1) * wb, vals, wb, label=lbl, color=col, alpha=0.9)
ax.set_xticks(xb)
ax.set_xticklabels(c_labels, fontsize=8.5, rotation=15)
ax.set_ylabel("Step 12 传谣占比 (%)")
ax.set_title("(b) 舆情圈层行为分化：老年群 49% vs 医生圈 2.7%", fontsize=10.5, fontweight="bold")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(fontsize=8.2, loc="upper right")

# Panel C: Financial Depositor Heterogeneity (Baseline Step 12)
ax = axes[2]
fins = ["retiree_saver", "young_consumer", "leveraged_retail", "middle_household", "institutional_anchor", "small_business"]
f_labels = ["退休储户", "年轻消费群", "杠杆散户", "中产家庭", "机构大户", "小微企业"]
xf = np.arange(len(fins))
for idx, (lbl, obj, col) in enumerate([("Med-Jev-8B", medjev, C_MEDJEV), ("YN-9b 原版", orig, C_ORIG), ("SocPsych-Merged", merged, C_MERGED)]):
    vals = [obj["scenarios"]["fin_market_run"]["baseline_subgroup_final"].get(c, 0.0) for c in fins]
    ax.bar(xf + (idx - 1) * wb, vals, wb, label=lbl, color=col, alpha=0.9)
ax.set_xticks(xf)
ax.set_xticklabels(f_labels, fontsize=8.5, rotation=15)
ax.set_ylim(0, 38)
ax.set_ylabel("Step 12 挤兑取现占比 (%)")
ax.set_title("(c) 金融储户和平期分化：YN-9b 系列消除 30% 虚假挤兑", fontsize=10.5, fontweight="bold")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(fontsize=8.2, loc="upper right")

fig3.suptitle("训练收敛曲线与多圈层人设驱动的宏观异质性涌现", fontsize=13.2, fontweight="bold", y=0.99)
fig3.tight_layout(rect=[0, 0, 1, 0.94])
f3_path = OUT / "fig3_socpsych_subgroup_heterogeneity.png"
fig3.savefig(f3_path, dpi=200)
plt.close(fig3)

# Copy all 3 figures to artifacts directory so artifact embeds work seamlessly
for p in (f1_path, f2_path, f3_path):
    shutil.copy2(p, ART / p.name)
    print("GENERATED_AND_COPIED:", p.name, p.stat().st_size, "bytes")
