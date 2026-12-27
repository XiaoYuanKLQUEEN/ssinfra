"""Generate 4 publication-grade 300-DPI figures for the ssinfra v3 Technical Report.

Reads verified raw JSON outputs from:
  - results/v3_infra_benchmark/v2_existing_gpu_metrics.json
  - results/v3_infra_benchmark/v3_ablation_and_scale_results.json
  - results/v3_infra_benchmark/v3_cloud_gpu_results.json (when available)

Saves copies to BOTH:
  - e:\\01_科研\\ssinfra\\results\\v3_infra_benchmark\\*.png
  - C:\\Users\\guojiamei\\.gemini\\antigravity\\brain\\2b1ced93-a864-4396-83c2-7047cbeba153\\*.png
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# Configure crisp Chinese + English font fallback on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "v3_infra_benchmark"
ART_DIR = Path(r"C:\Users\guojiamei\.gemini\antigravity\brain\2b1ced93-a864-4396-83c2-7047cbeba153")


def _save_both(fig: plt.Figure, filename: str) -> None:
    p1 = OUT_DIR / filename
    fig.savefig(p1, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    if ART_DIR.exists():
        shutil.copy2(p1, ART_DIR / filename)
    print(f"Saved figure: {p1}")


def draw_fig1_architecture() -> None:
    """Fig 1: Clean 4-layer ssinfra v3 system architecture and execution dataflow."""
    fig, ax = plt.subplots(figsize=(14, 8.6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9.2)
    ax.axis("off")

    ax.text(
        7.0, 8.85,
        "ssinfra 面向社会结构保真的众包异构社会模拟基础设施总体架构",
        ha="center", va="center", fontsize=15, fontweight="bold", color="#0f172a",
    )
    ax.text(
        7.0, 8.48,
        "Dynamic Multiplex Placement  •  Super-Hub Push-Pull Mirror  •  Shard-Local 3-Tier Memory  •  Zero-Oracle Adaptive S(t)  •  Stratified Ω* & EIS*",
        ha="center", va="center", fontsize=9.2, color="#475569",
    )

    def box(x, y, w, h, title, body, fc, ec, title_color="#0f172a"):
        p = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.6,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="top", fontsize=10.2, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + (h - 0.35) / 2, body, ha="center", va="center", fontsize=8.4, color="#1e293b", linespacing=1.35)

    def arrow(x1, y1, x2, y2, label="", color="#334155"):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, mutation_scale=13),
        )
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.14, label, ha="center", va="center", fontsize=7.8, color=color,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88))

    # Layer 1: Top User DSL + Co-Partitioner
    box(
        0.4, 6.75, 4.1, 1.4,
        "L1. 用户自定义多图声明协议 (Multiplex DSL)",
        "• 自由定义多张子图 (私域圈层 / 职场 / 公域大V)\n"
        "• 声明跨图桥接 (角色桥接 / 节点重合 / 广播频道)\n"
        "• 独立配置交互频率 f_g 与消息载荷 b_g",
        "#eff6ff", "#2563eb", "#1d4ed8",
    )
    box(
        5.0, 6.75, 4.3, 1.4,
        "L2-A. 加权折叠协同切图 & Hub 剥离",
        "• 联合权重折叠: w(u,v) = Σ f_g · b_g · I[(u,v)∈E_g]\n"
        "• 自动识别幂律超级大V (d ≥ θ_hub) 并剥离镜像\n"
        "• 高频强圈层锁入单机，弱跨图边留给公网",
        "#eef2ff", "#4f46e5", "#3730a3",
    )
    box(
        9.8, 6.75, 3.8, 1.4,
        "L2-B. 超级大V 推拉混合路由",
        "• 扇出 Push-Pull: 每台机仅拉1份 HubMirror\n"
        "  跨公网流量 O(d_hub) → O(M) 降百倍!\n"
        "• 扇入 LocalFanInReducer: 本地归并防上下文爆炸",
        "#fdf2f8", "#db2777", "#9d174d",
    )
    arrow(4.55, 7.45, 4.95, 7.45)
    arrow(9.35, 7.45, 9.75, 7.45)

    # Layer 2: Middle Coordinator & Envelopes
    box(
        0.4, 4.75, 6.3, 1.45,
        "L2-C. 协调器、零先知自适应 S(t) 与跨图压缩信封",
        "• 5% 影子探针 UCB 自适应 S(t) + Top-k 增量热边重平衡 + Fencing Token 防脑裂\n"
        "• Batched Cross-Graph Envelope: 跨机小包合并 + zlib 压缩 (线缆体积压缩 ~5x)\n"
        "• 6 探针行为准入 (Qualify Gate): Base-2 JSD 门控 -> Grade A/B/REJECT",
        "#f0fdf4", "#16a34a", "#166534",
    )
    box(
        7.1, 4.75, 6.5, 1.45,
        "L3-A. 分片本地化三级记忆 + 事件去重 (Shard-Local 3-Tier Memory)",
        "• L1 热记忆 (定长环形缓冲 O(1))  →  L2 温记忆 (高惊讶度门控写入，过滤~78%噪声)\n"
        "• L3 冷记忆 (周期性语义信念蒸馏，上下文永远 O(1) 有界，跑到第500+步速度不掉)\n"
        "• SharedPublicEventStore: 全网只存1份大V/公告原文 + 8B引用，最大化 KV-Cache 复用",
        "#fffbeb", "#d97706", "#92400e",
    )
    arrow(7.15, 6.70, 4.2, 6.25, "微分区映射")
    arrow(11.7, 6.70, 10.6, 6.25, "O(M) 镜像与事件去重")

    # Layer 3: Heterogeneous Workers (3 boxes)
    box(
        0.4, 2.35, 4.1, 1.85,
        "Worker Pool A: 云端高端 GPU 池",
        "H100 (80GB) / RTX 5090 (32GB)\n"
        "• Dual-Process System 1.5 (零额外显存):\n"
        "  - 快思考: YN-9b-Generalist-Final LoRA\n"
        "  - 慢思考: 原生 Qwen3.5-9B (disable_adapter)\n"
        "• 承接超级大V VIP 通道 + 核心高熵群体",
        "#f8fafc", "#0284c7", "#0369a1",
    )
    box(
        4.9, 2.35, 4.2, 1.85,
        "Worker Pool B: 异构众包 NPU/A卡/API",
        "华为昇腾 910C / AMD ROCm / 商业 API\n"
        "• 统一 OpenAI-Compat 协议 + 3-Tier 概率抽取\n"
        "• 本机礼让守护 (nvidia-smi / npu-smi)\n"
        "• 内置 LocalHubMirror + 分片本地记忆\n"
        "• CPU 异步预取流水线隐藏记忆 I/O",
        "#f8fafc", "#0891b2", "#0e7490",
    )
    box(
        9.5, 2.35, 4.1, 1.85,
        "Worker Pool C: 向量化 Tier-0 引擎",
        "多核 CPU / NumPy Contiguous CSR 引擎\n"
        "• 13.0 Bytes/Agent 极致内存密度 (1亿=1.21 GiB)\n"
        "• 实测跑通 1 亿 (100M) 真实交互 Agent\n"
        "• 与 GPU 池通过 LocalHubMirror 耦合\n"
        "• 支撑 3-Tier 混合社会与算力上界探索",
        "#f8fafc", "#7c3aed", "#5b21b6",
    )
    arrow(2.6, 4.70, 2.45, 4.25, "压缩微分区")
    arrow(5.2, 4.70, 6.8, 4.25, "异构派单")
    arrow(10.3, 4.70, 11.55, 4.25, "三级记忆+镜像")

    # Layer 4: Bottom Ledger & Computable Benchmark Engine
    box(
        0.4, 0.35, 6.3, 1.45,
        "L4-A. 16叉稀疏 Merkle 增量账本 & 零拷贝反事实分叉",
        "• CRC32 防撕裂 WAL 崩溃恢复 + 不可变去重 Blobs + 全链 SHA-256 验真\n"
        "• 任意历史区块毫秒级零拷贝政策分叉 (59–85 ms) 支持多平行宇宙因果对照\n"
        "• 强杀拔线自动回迁，零丢步完成长周期推演",
        "#f1f5f9", "#475569", "#0f172a",
    )
    box(
        7.1, 0.35, 6.5, 1.45,
        "L4-B. 不可作弊可计算评测契约 (Stratified Ω* & Strictly Monotonic EIS*)",
        "• 分层复杂度 Ω* = Σ C_{k,t} · (1+log2(1+d_{k,t}·φ_{k,t})) · (1+log2(1+H_{k,t}))\n"
        "  消除跨层空壳通胀 (2.98×↓)，单层分解为 2D 能力包络面 X_ind × Y_pop = Ω / T\n"
        "• 严格单调效能分 EIS* = [E/(C+O)] · [R/(R+O)] + 宏观分布保真门槛 (JS ≤ ε)",
        "#fef2f2", "#dc2626", "#991b1b",
    )
    arrow(2.45, 2.30, 3.0, 1.85, "DecisionTx 出块")
    arrow(7.0, 2.30, 8.8, 1.85, "实时遥测")
    arrow(11.55, 2.30, 11.0, 1.85, "边界标定")

    _save_both(fig, "fig_v3_1_architecture_overview.png")


def draw_fig2_ablation_and_overhead(abl: Dict[str, Any]) -> None:
    """Fig 2: Controlled v0 -> v2 -> v3 Progressive Ablation (EIS, WAN MB, Overhead Breakdown)."""
    order = [
        ("v0_random_baseline", "Random-Push\n随机切分\n基线"),
        ("v2_static_community", "SingleGraph-LP\n单图静态\n社区切分"),
        ("v3_step1_multiplex_fold", "+MultiplexFold\n多图折叠\n+压缩信封"),
        ("v3_step2_plus_hub_mirror", "+HubMirror\n枢纽推拉\n本地镜像"),
        ("v3_full_plus_3tier_mem", "ssinfra (完整)\n+本地三级记忆\n+预取去重"),
    ]
    variants = abl["variants"]
    labels = [x[1] for x in order]
    eis_vals = [variants[k]["eis_edges"] for k, _ in order]
    wan_vals = [variants[k]["physical_cross_node_mb"] for k, _ in order]

    pct_think = [variants[k]["timing"]["pct_think"] for k, _ in order]
    pct_comm = [variants[k]["timing"]["pct_comm"] for k, _ in order]
    pct_sync = [variants[k]["timing"]["pct_sync"] for k, _ in order]
    pct_mem = [variants[k]["timing"]["pct_mem_io"] for k, _ in order]
    pct_sched = [variants[k]["timing"]["pct_sched"] for k, _ in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.6))
    x = np.arange(len(labels))

    # Left: EIS bar (log scale or clean dual axis) + WAN line
    colors = ["#94a3b8", "#64748b", "#3b82f6", "#6366f1", "#10b981"]
    bars = ax1.bar(x, eis_vals, width=0.56, color=colors, edgecolor="#0f172a", linewidth=0.8, zorder=3)
    ax1.set_yscale("log")
    ax1.set_ylim(1e3, 3e5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("有效交互算力效能分 EIS (eff-edges/s, 对数坐标)", fontsize=10, fontweight="bold", color="#0f172a")
    ax1.set_title("(a) 渐进式消融: EIS 跃升 (22.6×) 与跨公网流量压缩 (36.9×)", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)

    for b, val in zip(bars, eis_vals):
        ax1.text(b.get_x() + b.get_width() / 2, val * 1.15, f"{val:,.0f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0f172a")

    ax1_r = ax1.twinx()
    ax1_r.plot(x, wan_vals, color="#dc2626", marker="o", linewidth=2.4, markersize=7, label="跨公网物理流量 (MiB)", zorder=5)
    ax1_r.set_ylabel("60步跨公网物理传输量 (MiB)", fontsize=10, fontweight="bold", color="#dc2626")
    ax1_r.set_ylim(0, max(wan_vals) * 1.18)
    for xi, wv in zip(x, wan_vals):
        offset = 28 if wv > 100 else 35
        ax1_r.text(xi, wv + offset, f"{wv:.1f}MiB", ha="center", va="bottom", fontsize=8.3, color="#b91c1c", fontweight="bold")

    # Right: 100% Stacked Wall-Clock Overhead Decomposition
    b_think = np.array(pct_think)
    b_comm = np.array(pct_comm)
    b_sync = np.array(pct_sync)
    b_mem = np.array(pct_mem)
    b_sched = np.array(pct_sched)

    ax2.bar(x, b_think, width=0.56, label="有效认知计算 η_eff (t_think)", color="#10b981", edgecolor="white")
    ax2.bar(x, b_comm, width=0.56, bottom=b_think, label="跨公网通信折损 (t_comm)", color="#ef4444", edgecolor="white")
    ax2.bar(x, b_sync, width=0.56, bottom=b_think + b_comm, label="同步/枢纽排队等待 (t_sync)", color="#f59e0b", edgecolor="white")
    ax2.bar(x, b_mem, width=0.56, bottom=b_think + b_comm + b_sync, label="记忆检索与写入 I/O (t_mem_io)", color="#8b5cf6", edgecolor="white")
    ax2.bar(x, b_sched, width=0.56, bottom=b_think + b_comm + b_sync + b_mem, label="框架调度序列化税 (t_sched)", color="#64748b", edgecolor="white")

    for xi, th in zip(x, b_think):
        ax2.text(xi, th / 2, f"{th:.1f}%", ha="center", va="center", fontsize=9.2, fontweight="bold", color="white")
    for xi, cm, th in zip(x, b_comm, b_think):
        if cm >= 10:
            ax2.text(xi, th + cm / 2, f"{cm:.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylim(0, 124)
    ax2.set_ylabel("墙钟总耗时占比 (%)", fontsize=10, fontweight="bold")
    ax2.set_title("(b) 墙钟耗时与折损结构分解 (η_eff: 19.4% → 81.7%)", fontsize=11, fontweight="bold", pad=10)
    ax2.legend(loc="upper center", fontsize=8.0, framealpha=0.95, ncol=2)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("100 Mbps 受控渐进消融：EIS 跃升与墙钟折损结构分解 (N=3,200, T=60, M=4)",
                 fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_both(fig, "fig_v3_2_ablation_and_overhead.png")


def draw_fig3_hub_and_memory(hub: Dict[str, Any], mem: Dict[str, Any]) -> None:
    """Fig 3: Super-Hub Skewness Storm (phi_hub sweep) + 500-Step Long-Horizon Memory Stability."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.5))

    # Left: Super-Hub Storm Sweep
    sw = hub["sweep"]
    phis = [r["phi_hub"] for r in sw]
    v2_wan = [r["v2_hub_wan_mb"] for r in sw]
    v3_wan = [r["v3_hub_wan_mb"] for r in sw]
    eis_gain = [r["eis_gain_x"] for r in sw]

    x = np.arange(len(phis))
    w = 0.34
    ax1.bar(x - w / 2, v2_wan, width=w, color="#ef4444", label="SingleGraph-LP 跨网流量 (MiB)", edgecolor="#7f1d1d")
    ax1.bar(x + w / 2, v3_wan, width=w, color="#10b981", label="ssinfra LocalHubMirror 跨网流量 (MiB)", edgecolor="#065f46")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"r={r['hub_follower_ratio']:.2f}\nφ={r['phi_hub']:.1f}" for r in sw], fontsize=8.8)
    ax1.set_ylabel("10步高阶枢纽广播跨公网物理流量 (MiB)", fontsize=9.8, fontweight="bold")
    ax1.set_title("(a) 高阶枢纽节点风暴压测: 跨网流量降 651.2× (O(d_hub)→O(M))", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for xi, v2m, red in zip(x, v2_wan, [r["hub_wan_reduction_x"] for r in sw]):
        if v2m > 0:
            ax1.text(xi - w / 2, v2m + 0.8, f"{v2m:.1f}M", ha="center", va="bottom", fontsize=8.0, color="#991b1b")
            ax1.text(xi + w / 2, 1.2, f"0.06M\n({red:.0f}×↓)", ha="center", va="bottom", fontsize=7.6, color="#065f46", fontweight="bold")

    ax1_r = ax1.twinx()
    ax1_r.plot(x, eis_gain, color="#2563eb", marker="D", linewidth=2.3, markersize=6.5, label="ssinfra 相对基线的 EIS 加速倍数")
    ax1_r.set_ylabel("ssinfra 相对基线的 EIS 增益倍数 (×)", fontsize=9.8, fontweight="bold", color="#1d4ed8")
    ax1_r.set_ylim(0, max(eis_gain) * 1.32)
    for xi, g in zip(x, eis_gain):
        dx = 0.22 if xi >= 3 else 0.0
        dy = -0.75 if xi == 4 else 0.55
        ax1_r.text(xi + dx, g + dy, f"{g:.1f}×", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#1d4ed8",
                   bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82))

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.2, framealpha=0.92)

    # Right: 500-Step Long-Horizon Memory Trajectory
    tr = mem["trajectory"]
    steps = [p["step"] for p in tr]
    v2_io = [p["v2_step_io_ms"] for p in tr]
    v3_io = [p["v3_step_io_ms"] for p in tr]
    v2_tok = [p["v2_prompt_mem_tokens"] for p in tr]
    v3_tok = [p["v3_prompt_mem_tokens"] for p in tr]

    ax2.plot(steps, v2_io, color="#ef4444", marker="s", linewidth=2.4, label="中心 RAG 基线单步记忆 I/O (ms)")
    ax2.plot(steps, v3_io, color="#10b981", marker="o", linewidth=2.4, label="ssinfra 分片本地三级记忆 I/O (ms)")
    ax2.fill_between(steps, v3_io, v2_io, color="#fecaca", alpha=0.25)
    ax2.set_xlabel("仿真步数 T (Long-Horizon Steps)", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("单步记忆读写与检索耗时 (ms)", fontsize=9.8, fontweight="bold", color="#0f172a")
    ax2.set_title("(b) 500步长周期记忆压测: 延迟降 37.1×, 存储降 443.6×, 上下文 O(1)", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)

    ax2_r = ax2.twinx()
    ax2_r.plot(steps, v2_tok, color="#f97316", linestyle="--", marker="^", linewidth=1.9, label="基线 Prompt 记忆 Token (线性暴涨→2048)")
    ax2_r.plot(steps, v3_tok, color="#2563eb", linestyle="--", marker="v", linewidth=1.9, label="ssinfra Prompt 记忆 Token (O(1)恒定≈166)")
    ax2_r.set_ylabel("单Agent Prompt 记忆 Token 数", fontsize=9.8, fontweight="bold", color="#1e40af")
    ax2_r.set_ylim(0, 2400)

    ax2.annotate(
        f"t=500:\n266.7ms → 7.2ms\n(37.1× 提速)\n存储 443.6×↓",
        xy=(500, 7.2), xytext=(310, 120),
        arrowprops=dict(arrowstyle="->", color="#065f46", lw=1.4),
        fontsize=8.3, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec="#10b981"),
    )

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.9, framealpha=0.92)

    fig.suptitle("高阶枢纽节点重尾风暴压测与 500 步长周期记忆稳定性验证", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_both(fig, "fig_v3_3_hub_storm_and_500step_memory.png")


def draw_fig4_frontier_and_cloud(
    v2_gpu: Dict[str, Any],
    scale_data: Dict[str, Any],
    cloud_gpu: Dict[str, Any] | None,
) -> None:
    """Fig 4: Iconic 2D Capability Frontier (Omega) + Real Cloud 2x RTX 5090 v2 vs v3 Verification."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8))

    # Left: 2D Capability Frontier (Log-Log) with exact diagonal Iso-Omega/step contours!
    xs_grid = np.logspace(1.2, 14.5, 200)
    for exp in (10, 12, 14, 16, 18):
        ys_iso = (10.0 ** exp) / xs_grid
        ax1.plot(xs_grid, ys_iso, linestyle=":", color="#cbd5e1", linewidth=1.0, zorder=1)
        # Place contour label nicely
        lx = 10.0 ** (exp - 6.8)
        ly = 10.0 ** 6.8
        if 30 < lx < 3e13:
            ax1.text(lx, ly, f"Ω/T=10^{exp}", fontsize=7.5, color="#94a3b8", rotation=-32, ha="center")

    # Plot Tier-0 Scale points (10K -> 10M)
    t0_x, t0_y, t0_n = [], [], []
    for s in scale_data["scales"]:
        r3 = s["v3_full"]
        t0_x.append(r3["frontier_x_individual"])
        t0_y.append(r3["frontier_y_population"])
        t0_n.append(s["num_agents"])
    ax1.plot(t0_x, t0_y, color="#7c3aed", marker="o", linewidth=2.2, markersize=8, label="ssinfra Tier-0 向量化极限轴 (10K→10M 交互Agent)", zorder=4)
    for xi, yi, nn in zip(t0_x, t0_y, t0_n):
        lbl = f"{nn//1_000_000}M" if nn >= 1_000_000 else f"{nn//1000}K"
        ax1.annotate(lbl, (xi, yi), xytext=(8, 3), textcoords="offset points", fontsize=8.3, fontweight="bold", color="#5b21b6")

    # Plot SingleGraph-LP Existing 4x5090 LLM point
    v2_sc = v2_gpu["scenarios_v2"]["info_cascade"]
    ax1.scatter(
        [v2_sc["frontier_x_individual"]], [v2_sc["frontier_y_population"]],
        color="#64748b", marker="s", s=110, edgecolor="black", zorder=5,
        label="SingleGraph-LP: 4×5090 单图 9B LLM (N=600)",
    )
    ax1.annotate("SingleGraph-LP\n4×5090 (N=600)", (v2_sc["frontier_x_individual"], v2_sc["frontier_y_population"]),
                 xytext=(-78, -28), textcoords="offset points", fontsize=8.0, color="#334155")

    # Plot Real Cloud GPU ssinfra & Hybrid 100K points if available
    if cloud_gpu is not None:
        r3_gpu = cloud_gpu["v3_cloud_full"]
        r3_hyb = cloud_gpu["v3_cloud_hybrid_100k"]
        ax1.scatter(
            [r3_gpu["frontier_x_individual"]], [r3_gpu["frontier_y_population"]],
            color="#2563eb", marker="^", s=135, edgecolor="black", zorder=6,
            label="ssinfra 实测: 2×5090 多图枢纽记忆 9B LLM (N=320)",
        )
        ax1.annotate("ssinfra 2×5090\n多图+枢纽+记忆", (r3_gpu["frontier_x_individual"], r3_gpu["frontier_y_population"]),
                     xytext=(-85, 10), textcoords="offset points", fontsize=8.2, fontweight="bold", color="#1d4ed8")

        ax1.scatter(
            [r3_hyb["frontier_x_individual"]], [r3_hyb["frontier_y_population"]],
            color="#10b981", marker="*", s=260, edgecolor="#064e3b", zorder=7,
            label="ssinfra 实测: 3-Tier 混合社会 (100,324 Agents, 统一Ω绘制)",
        )
        ax1.annotate("★ 3-Tier 混合社会\n(10万人群+9B枢纽; 分层Ω*=5.26e17)", (r3_hyb["frontier_x_individual"], r3_hyb["frontier_y_population"]),
                     xytext=(-22, 16), textcoords="offset points", fontsize=8.0, fontweight="bold", color="#065f46",
                     bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec="#10b981"))

        # Connect ssinfra Frontier Envelope
        env_x = [t0_x[-1], r3_hyb["frontier_x_individual"], r3_gpu["frontier_x_individual"]]
        env_y = [t0_y[-1], r3_hyb["frontier_y_population"], r3_gpu["frontier_y_population"]]
        ax1.plot(env_x, env_y, color="#10b981", linestyle="--", linewidth=2.0, alpha=0.85, zorder=3, label="ssinfra 异构混合能力包络线")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(2e1, 3e14)
    ax1.set_ylim(5e2, 3e9)
    ax1.set_xlabel("X_ind: 单Agent 认知算力 × 纵向记忆复杂度 (FLOPs-eq)", fontsize=9.6, fontweight="bold")
    ax1.set_ylabel("Y_pop: 群体规模 × 横向多图枢纽耦合度", fontsize=9.6, fontweight="bold")
    ax1.set_title("(a) 社会模拟 2D 能力包络面 (X_ind × Y_pop = Ω / T)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.legend(loc="lower left", fontsize=7.6, framealpha=0.92)
    ax1.grid(True, which="major", linestyle="--", alpha=0.3)

    # Right: Real Cloud 2x RTX 5090 Verification (v2 vs v3 vs Hybrid 100K)
    if cloud_gpu is not None:
        c_v2 = cloud_gpu["v2_cloud_baseline"]
        c_v3 = cloud_gpu["v3_cloud_full"]
        c_hyb = cloud_gpu["v3_cloud_hybrid_100k"]

        cats = ["SingleGraph-LP\n(2×5090, N=320)", "ssinfra 纯9B\n(2×5090, N=320)", "ssinfra 3-Tier混合\n(2×5090+CPU, 100K)"]
        eis_c = [c_v2["eis_edges"], c_v3["eis_edges"], c_hyb["eis_edges"]]
        eta_c = [c_v2["eta_eff"] * 100, c_v3["eta_eff"] * 100, c_hyb["eta_eff"] * 100]
        wan_c = [c_v2["physical_cross_node_mb"], c_v3["physical_cross_node_mb"], c_hyb["physical_cross_node_mb"]]

        xc = np.arange(len(cats))
        b = ax2.bar(xc, eis_c, width=0.5, color=["#ef4444", "#2563eb", "#10b981"], edgecolor="#0f172a", zorder=3)
        ax2.set_yscale("log")
        ax2.set_ylim(10, max(eis_c) * 8)
        ax2.set_xticks(xc)
        ax2.set_xticklabels(cats, fontsize=9.0, fontweight="bold")
        ax2.set_ylabel("云端实测 EIS (eff-edges/s, 对数坐标)", fontsize=9.8, fontweight="bold")
        ax2.set_title("(b) 商汤 2×RTX 5090 真实云端实测: EIS 与有效算力留存率 η_eff", fontsize=10.8, fontweight="bold", pad=10)
        ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

        for bi, ev, et, wm in zip(b, eis_c, eta_c, wan_c):
            ax2.text(
                bi.get_x() + bi.get_width() / 2, ev * 1.25,
                f"EIS={ev:,.0f}\nη_eff={et:.1f}%\nWAN={wm:.2f}MiB",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0f172a",
            )
    else:
        # Fallback
        ns = [s["num_agents"] for s in scale_data["scales"]]
        e2 = [s["v2_static"]["eis_edges"] for s in scale_data["scales"]]
        e3 = [s["v3_full"]["eis_edges"] for s in scale_data["scales"]]
        xc = np.arange(len(ns))
        ax2.bar(xc - 0.18, e2, width=0.36, color="#ef4444", label="SingleGraph-LP")
        ax2.bar(xc + 0.18, e3, width=0.36, color="#10b981", label="ssinfra")
        ax2.set_yscale("log")
        ax2.set_xticks(xc)
        ax2.set_xticklabels([f"{n:,}" for n in ns])
        ax2.set_ylabel("EIS (eff-edges/s)")
        ax2.legend()

    fig.suptitle("二维能力包络面 (统一口径 Ω 绘制, 精确分层 Ω* 见表 7) 与商汤 2×RTX 5090 真机实测", fontsize=12.0, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_both(fig, "fig_v3_4_capability_frontier_and_cloud_gpu.png")


def main() -> None:
    v2_gpu = json.loads((OUT_DIR / "v2_existing_gpu_metrics.json").read_text(encoding="utf-8"))
    abl_scale = json.loads((OUT_DIR / "v3_ablation_and_scale_results.json").read_text(encoding="utf-8"))
    cloud_path = OUT_DIR / "v3_cloud_gpu_results.json"
    cloud_gpu = json.loads(cloud_path.read_text(encoding="utf-8")) if cloud_path.exists() else None

    draw_fig1_architecture()
    draw_fig2_ablation_and_overhead(abl_scale["exp1_ablation"])
    draw_fig3_hub_and_memory(abl_scale["exp2_superhub_storm"], abl_scale["exp3_long_horizon_memory"])
    draw_fig4_frontier_and_cloud(v2_gpu, abl_scale["exp4_scale_10m"], cloud_gpu)
    print("ALL 4 V3 PUBLICATION FIGURES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
