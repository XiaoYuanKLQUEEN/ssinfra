"""Build a crisp, executive/academic 12-slide PowerPoint (.pptx) for ssinfra SYS Paper & Platform Demo.

Clean light/white frontier visual system matching the new ssinfra v3 Web Console:
  - White slide canvas (#FFFFFF) with subtle slate framing (#F8FAFC / #E2E8F0)
  - Deep navy ink (#0F172A), cobalt accent (#2563EB), emerald highlights (#059669)
  - Embeds all 5 publication-grade 300-DPI figures cleanly with zero text overflow
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "v3_infra_benchmark"
OUT_PPTX = ROOT / "results" / "ssinfra_社会模拟Infra系统与统一复杂度基准_学术汇报.pptx"

C_BG = RGBColor(255, 255, 255)
C_SUBTLE = RGBColor(248, 250, 252)
C_BORDER = RGBColor(226, 232, 240)
C_INK = RGBColor(15, 23, 42)
C_SEC = RGBColor(71, 85, 105)
C_MUTED = RGBColor(100, 116, 139)
C_BLUE = RGBColor(37, 99, 235)
C_BLUE_SOFT = RGBColor(239, 246, 255)
C_GREEN = RGBColor(5, 150, 105)
C_GREEN_SOFT = RGBColor(236, 253, 245)
C_ROSE = RGBColor(225, 29, 72)
C_AMBER = RGBColor(217, 119, 6)
FONT_CN = "Microsoft YaHei"


def _new_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = C_BG
    return slide


def _add_header(slide, section_tag: str, title: str, page_num: int) -> None:
    # Subtle top hairline bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_BLUE
    bar.line.fill.background()

    # Section tag pill
    tag = slide.shapes.add_textbox(Inches(0.6), Inches(0.24), Inches(4.5), Inches(0.3))
    tf = tag.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = section_tag.upper()
    r.font.name = FONT_CN
    r.font.size = Pt(10.5)
    r.font.bold = True
    r.font.color.rgb = C_BLUE

    # Title
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.50), Inches(11.6), Inches(0.55))
    tf2 = tb.text_frame
    tf2.word_wrap = True
    p2 = tf2.paragraphs[0]
    r2 = p2.add_run()
    r2.text = title
    r2.font.name = FONT_CN
    r2.font.size = Pt(22)
    r2.font.bold = True
    r2.font.color.rgb = C_INK

    # Divider line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.12), Inches(12.13), Inches(0.015))
    line.fill.solid()
    line.fill.fore_color.rgb = C_BORDER
    line.line.fill.background()

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.6), Inches(7.12), Inches(12.13), Inches(0.28))
    p_ft = ft.text_frame.paragraphs[0]
    p_ft.alignment = PP_ALIGN.RIGHT
    r_ft = p_ft.add_run()
    r_ft.text = f"ssinfra v5 · 众包异构社会模拟基础设施与可计算评测基准   |   {page_num} / 14"
    r_ft.font.name = FONT_CN
    r_ft.font.size = Pt(9.5)
    r_ft.font.color.rgb = C_MUTED


def _add_card(slide, x: float, y: float, w: float, h: float, title: str, bullets: List[str], fill_rgb=C_SUBTLE, accent_rgb=C_BLUE) -> None:
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    rect.fill.solid()
    rect.fill.fore_color.rgb = fill_rgb
    rect.line.color.rgb = C_BORDER
    rect.line.width = Pt(1.0)
    rect.adjustments[0] = 0.04

    tb = slide.shapes.add_textbox(Inches(x + 0.18), Inches(y + 0.14), Inches(w - 0.36), Inches(h - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = FONT_CN
    r0.font.size = Pt(13.5)
    r0.font.bold = True
    r0.font.color.rgb = accent_rgb
    p0.space_after = Pt(6)

    for b in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(4)
        r = p.add_run()
        r.text = "• " + b
        r.font.name = FONT_CN
        r.font.size = Pt(11.2)
        r.font.color.rgb = C_INK


def _add_kpi_box(slide, x: float, y: float, w: float, h: float, label: str, val: str, sub: str, val_rgb=C_BLUE) -> None:
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    rect.fill.solid()
    rect.fill.fore_color.rgb = C_SUBTLE
    rect.line.color.rgb = C_BORDER
    rect.line.width = Pt(1.0)
    rect.adjustments[0] = 0.06

    tb = slide.shapes.add_textbox(Inches(x + 0.16), Inches(y + 0.12), Inches(w - 0.32), Inches(h - 0.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    r1 = p1.add_run()
    r1.text = label
    r1.font.name = FONT_CN
    r1.font.size = Pt(10.5)
    r1.font.color.rgb = C_MUTED

    p2 = tf.add_paragraph()
    p2.space_before = Pt(4)
    p2.space_after = Pt(4)
    r2 = p2.add_run()
    r2.text = val
    r2.font.name = FONT_CN
    r2.font.size = Pt(24)
    r2.font.bold = True
    r2.font.color.rgb = val_rgb

    p3 = tf.add_paragraph()
    r3 = p3.add_run()
    r3.text = sub
    r3.font.name = FONT_CN
    r3.font.size = Pt(10.0)
    r3.font.color.rgb = C_SEC


def build_deck() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # ---- Slide 1: Cover ----
    s1 = _new_slide(prs)
    accent_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    accent_bar.fill.solid()
    accent_bar.fill.fore_color.rgb = C_BLUE
    accent_bar.line.fill.background()

    tb_tag = s1.shapes.add_textbox(Inches(0.9), Inches(1.2), Inches(11), Inches(0.4))
    r_tag = tb_tag.text_frame.paragraphs[0].add_run()
    r_tag.text = "SYSTEMS PAPER & PLATFORM ARCHITECTURE  ·  SSINFRA V5"
    r_tag.font.name = FONT_CN
    r_tag.font.size = Pt(12)
    r_tag.font.bold = True
    r_tag.font.color.rgb = C_BLUE

    tb_t = s1.shapes.add_textbox(Inches(0.9), Inches(1.75), Inches(11.4), Inches(1.8))
    tf_t = tb_t.text_frame
    tf_t.word_wrap = True
    p_t = tf_t.paragraphs[0]
    r_t = p_t.add_run()
    r_t.text = "ssinfra：面向大规模多图社会模拟的\n众包异构算力基础设施与统一复杂度基准"
    r_t.font.name = FONT_CN
    r_t.font.size = Pt(34)
    r_t.font.bold = True
    r_t.font.color.rgb = C_INK

    p_sub = tf_t.add_paragraph()
    p_sub.space_before = Pt(14)
    r_sub = p_sub.add_run()
    r_sub.text = "A Crowdsourced Heterogeneous Computing Infrastructure and Unified Complexity Benchmark for Society-Scale Multi-Graph Social Simulation"
    r_sub.font.name = FONT_CN
    r_sub.font.size = Pt(14)
    r_sub.font.color.rgb = C_SEC

    # 4 Cover KPI Pills
    _add_kpi_box(s1, 0.9, 4.45, 2.7, 1.55, "实测交互规模上限", "1 亿 (100M)", "13.0 B/ag · 1.21 GiB 内存\n35.34M S-TEPS", C_BLUE)
    _add_kpi_box(s1, 3.8, 4.45, 2.7, 1.55, "真实 OS TCP 严格 EIS*", "10.01×–11.83×", "等算力对照 74.89× TCP 压缩\nRTT 0/20/80ms 全档验证", C_GREEN)
    _add_kpi_box(s1, 6.7, 4.45, 2.7, 1.55, "零先知自适应相变保真", "11.29× ↓漂移", "峰值均值 JS=0.0115 · 低 S=3 5.84ms\n迁移耗时较重切降 140.8×", C_ROSE)
    _add_kpi_box(s1, 9.6, 4.45, 2.7, 1.55, "2×RTX 5090 混合社会", "100,324 人", "η_eff = 99.36% · EIS 69,755\n分层 Ω* = 5.255×10¹⁷", C_AMBER)

    tb_ft = s1.shapes.add_textbox(Inches(0.9), Inches(6.6), Inches(11.4), Inches(0.4))
    r_ft = tb_ft.text_frame.paragraphs[0].add_run()
    r_ft.text = "核桃社 / 社会模拟基础设施研究组  ·  中文 SYS 论文架构 & 平台验收汇报  ·  2026-12"
    r_ft.font.name = FONT_CN
    r_ft.font.size = Pt(11)
    r_ft.font.color.rgb = C_MUTED

    # ---- Slide 2: Sociological First Principles -> Systems Tensions ----
    s2 = _new_slide(prs)
    _add_header(s2, "01 · Background & Motivation", "拟合真实人类社会必须保留的四项基本结构 → 导出的系统张力", 2)
    _add_card(s2, 0.6, 1.35, 5.9, 2.6, "结构 1：社会关系的多重嵌入性（人与谁互动）", [
        "现实个体同时嵌入家庭私域、职业协作与公共舆论等多重重叠圈层，且关系随事件动态重构。",
        "→ 导出动态拓扑与状态放置问题：单图静态切分持续放大跨机切边通信，全图重切则引发严重停顿与状态迁移抖动。",
    ], C_SUBTLE, C_BLUE)
    _add_card(s2, 6.8, 1.35, 5.9, 2.6, "结构 2：社会影响力的非对称分布（谁影响谁）", [
        "极少数机构、媒体与高阶枢纽节点连接社会相当比例受众，双向承担广域扇出广播与海量反馈汇聚。",
        "→ 导出通信偏斜与热点聚集问题：朴素边切分诱发跨网写扩散风暴，原始并发回复拼接迅速撑爆枢纽上下文。",
    ], C_SUBTLE, C_ROSE)
    _add_card(s2, 0.6, 4.2, 5.9, 2.6, "结构 3：个体行动的历史依赖性（过去如何影响现在）", [
        "人类决策依赖长程社会记忆与信念惯性，且在日常直觉习惯与突发审慎推理间呈现分层有限理性。",
        "→ 导出跨期状态维护与异质认知调度问题：中心 RAG 在长周期触发存储锁争用、检索流量暴增与上下文线性膨胀。",
    ], C_SUBTLE, C_AMBER)
    _add_card(s2, 6.8, 4.2, 5.9, 2.6, "结构 4：集体行为的非线性涌现（个体如何形成社会）", [
        "局部互动经阈值与正反馈触发不可逆宏观相变；叠加科研团队跨地域碎片化众包算力（异构、高流动）约束。",
        "→ 导出时间一致性、鲁棒性与评测缺口：固定大异步破坏相变拐点，众包掉线威胁演化完整性，领域缺乏防作弊基准。",
    ], C_SUBTLE, C_GREEN)

    # ---- Slide 3: Computable Benchmark (Stratified Omega* & Strictly Monotonic EIS*) ----
    s3 = _new_slide(prs)
    _add_header(s3, "02 · Formal Benchmark", "模型无关严格单调评测基准：分层 Ω* 与基准归一化 EIS*", 3)
    _add_card(s3, 0.6, 1.35, 5.95, 5.45, "指标 1：分层综合复杂度 Ω* & 2D 能力包络面", [
        "统一认知算力：C_{i,t} = C_rule(i) + 2·P_M·(L_in + L_mem + L_out + L_tool)",
        "按认知层级分别计算以消除跨层混合通胀（实测消除 2.98× 虚假放大）：\n   Ω* = Σ_{t,k} (Σ_{i∈A_k} C_{i,t}) · (1+log₂(1+d̄_{k,t}φ_{k,t})) · (1+log₂(1+H^{eff}_{k,t}))",
        "零超参拓扑偏斜度：φ_hub = E[d²] / (E[d])² = 1 + CV²(d) ≥ 1",
        "单层精确 2D 能力包络面因子分解（X_ind · Y_pop ≡ Ω / T）：\n   • X_ind = C̄ · V_mem  [个体认知 × 记忆深度]\n   • Y_pop = N · H_soc  [规模 × 多图枢纽耦合]",
        "直觉总结：把个体多聪明、关系多复杂、记忆多长久放入同一把物理尺子，堵死靠空壳个体刷规模的漏洞。",
    ], C_BLUE_SOFT, C_BLUE)
    _add_card(s3, 6.8, 1.35, 5.95, 5.45, "指标 2：严格单调基准归一化效能分 EIS*", [
        "引入同负载固定正值参考计算时间 R = T_think^{ref} > 0，消除强通信区名义 EIS 非单调伪影：",
        "参考算力留存率与主指标：\n   η_ref = R / (R + O),    EIS* = [E / (C + O)] × [R / (R + O)]",
        "数学严格单调性（5 项恒等式代码验真）：\n   • ∂EIS*/∂C < 0（全区间计算提速永远加分）\n   • ∂EIS*/∂O < 0（全区间通信/同步/I/O 减损永远加分）",
        "直觉总结：衡量算力究竟花在了真实社交交互还是通信等待上——砍交互直接归零，拖慢计算必然扣分。",
        "配套局部性放大比：LA = 逻辑社交字节 / 跨机物理公网字节。",
    ], C_GREEN_SOFT, C_GREEN)

    # ---- Slide 4: Overall System Architecture ----
    s4 = _new_slide(prs)
    _add_header(s4, "03 · System Architecture", "ssinfra 通用四平面模块化架构（内建准入、热插拔与容错平面）", 4)
    s4.shapes.add_picture(str(FIG_DIR / "fig_v5_1_architecture_overview.png"), Inches(0.85), Inches(1.22), width=Inches(11.6))

    # ---- Slide 5: Core Infra Planes & Mechanisms ----
    s5 = _new_slide(prs)
    _add_header(s5, "04 · Core Planes & Modules", "四平面协同核心机制：从通用系统模块到社会学挑战映射", 5)
    _add_card(s5, 0.6, 1.35, 3.9, 5.45, "平面 1：多图放置与高阶枢纽路由", [
        "Multiplex DSL：声明式定义任意圈层图与跨图桥接，支持导入外部 HF 模型与数据集。",
        "通信加权折叠切分 + Top-k 增量热边重平衡（动态改边迁移仅 1.4 ms，降 140.8×）。",
        "高阶枢纽剥离镜像（HubMirror）：跨公网复杂度 O(d_hub) → O(M)，流量压降 651.2×。",
        "本地扇入归并器（LocalFanInReducer）：各机归并立场/摘要，枢纽上下文锁定 400 Token。",
    ], C_SUBTLE, C_BLUE)
    _add_card(s5, 4.72, 1.35, 3.9, 5.45, "平面 2：准入、热插拔与容错控制", [
        "6 探针行为一致性准入校验：全覆盖唯一校准，拦截漂移/缺探针/篡改节点（实测 100% 拒收）。",
        "异构节点全生命周期热插拔：在线 Hot-Join、礼让暂停、恢复与优雅排水全程零租约丢失。",
        "单调围栏租约 + 短周期 TTL（3s）强杀自愈：突发掉线 50% 节点仍保持 100% 零丢步完成。",
        "16 叉稀疏 Merkle 状态树：全链状态验真 + 57–238 ms 零拷贝反事实分叉。",
    ], C_SUBTLE, C_ROSE)
    _add_card(s5, 8.84, 1.35, 3.9, 5.45, "平面 3 & 4：自适应一致性与本地记忆", [
        "零先知 5% 影子探针 UCB 自适应 S(t)：平稳期并发加速，相变临界期自动收紧保护拐点。",
        "三层认知-算力路由（Tier-2 慢思考 / Tier-1 双系统决策 / Tier-0 向量化规则大众）。",
        "分片本地 L1/L2/L3 三级记忆：99%+ 读写零跨网，惊讶度门控 + 信念蒸馏锁死 O(1) 上下文。",
        "SharedPublicEventStore：BLAKE2b 全网 1 份去重 + 8B 引用，最大化 KV-Cache 复用。",
    ], C_SUBTLE, C_GREEN)

    # ---- Slide 6: Exp 1 Ablation ----
    s6 = _new_slide(prs)
    _add_header(s6, "05 · Evaluation (1/6)", "渐进消融实测：严格 EIS* 跃升 23.55×，有效算力留存 19.4% → 81.7%", 6)
    s6.shapes.add_picture(str(FIG_DIR / "fig_v3_2_ablation_and_overhead.png"), Inches(0.55), Inches(1.28), width=Inches(12.2))
    tb6 = s6.shapes.add_textbox(Inches(0.6), Inches(6.28), Inches(12.1), Inches(0.7))
    tf6 = tb6.text_frame
    tf6.word_wrap = True
    r6 = tf6.paragraphs[0].add_run()
    r6.text = "基线先验痛点与木桶效应：基线有效计算占比仅 19.4%（跨网通信与中心记忆占 80%+）；仅做多图切分或枢纽镜像仍受限于中心记忆（占墙钟 66.1%），四机制协同后跨网流量压降 36.9×、严格 EIS* 跃升 23.55×。"
    r6.font.name = FONT_CN
    r6.font.size = Pt(11.3)
    r6.font.bold = True
    r6.font.color.rgb = C_INK

    # ---- Slide 7: Exp 2 & 3 Hub Storm + 500-Step Memory ----
    s7 = _new_slide(prs)
    _add_header(s7, "05 · Evaluation (2/6)", "高阶枢纽风暴（流量降 651.2×）与 500 步长周期记忆（提速 37.1×）", 7)
    s7.shapes.add_picture(str(FIG_DIR / "fig_v3_3_hub_storm_and_500step_memory.png"), Inches(0.55), Inches(1.28), width=Inches(12.2))
    tb7 = s7.shapes.add_textbox(Inches(0.6), Inches(6.28), Inches(12.1), Inches(0.7))
    tf7 = tb7.text_frame
    tf7.word_wrap = True
    r7 = tf7.paragraphs[0].add_run()
    r7.text = "高阶枢纽风暴：跨网流量恒定 0.058 MiB（651.2×↓），EIS 增益随偏斜度 φ_hub 增至 12.20×。 | 500 步记忆：单步 I/O 266.7ms → 7.2ms（37.1×），存储 110.5MiB → 0.25MiB（443.6×↓），累计跨网降 41,071×。"
    r7.font.name = FONT_CN
    r7.font.size = Pt(11.3)
    r7.font.bold = True
    r7.font.color.rgb = C_INK

    # ---- Slide 8: Exp 4 WAN Sensitivity & 100M Scale ----
    s8 = _new_slide(prs)
    _add_header(s8, "05 · Evaluation (3/6)", "跨公网带宽敏感度（20M→10G）与 1 亿（100M）真实交互 Agent 极限", 8)
    s8.shapes.add_picture(str(FIG_DIR / "fig_v3_5_wan_sensitivity_and_100m_scale.png"), Inches(0.55), Inches(1.28), width=Inches(12.2))
    tb8 = s8.shapes.add_textbox(Inches(0.6), Inches(6.28), Inches(12.1), Inches(0.7))
    tf8 = tb8.text_frame
    tf8.word_wrap = True
    r8 = tf8.paragraphs[0].add_run()
    r8.text = "带宽普适性：20 Mbps 家用众包公网下 EIS 增益高达 150.4×（13.9× 加速），即便 10 Gbps 内网仍获 3.9× 增益。 | 极限规模：1 亿交互智能体仅占 1.21 GiB 内存（13.0 B/ag），实测 35.34M S-TEPS。"
    r8.font.name = FONT_CN
    r8.font.size = Pt(11.3)
    r8.font.bold = True
    r8.font.color.rgb = C_INK

    # ---- Slide 9: Exp 5 2D Frontier & Cloud 2x5090 ----
    s9 = _new_slide(prs)
    _add_header(s9, "05 · Evaluation (4/6)", "2D 能力包络面与商汤 2×RTX 5090 真机（精确分层 Ω* 消除 2.98× 通胀）", 9)
    s9.shapes.add_picture(str(FIG_DIR / "fig_v3_4_capability_frontier_and_cloud_gpu.png"), Inches(0.55), Inches(1.28), width=Inches(12.2))
    tb9 = s9.shapes.add_textbox(Inches(0.6), Inches(6.28), Inches(12.1), Inches(0.7))
    tf9 = tb9.text_frame
    tf9.word_wrap = True
    r9 = tf9.paragraphs[0].add_run()
    r9.text = "云端真机实测（7,712 次双系统决策）：纯 9B 跨网压降 25.97×、内存降 5.59×；3-Tier 混合社会（100,324 智能体）达成 η_eff=99.36%、EIS=69,755，精确分层 Ω* = 5.255×10¹⁷ SimFLOPs（消除旧统一口径 2.98× 跨层通胀）。"
    r9.font.name = FONT_CN
    r9.font.size = Pt(11.3)
    r9.font.bold = True
    r9.font.color.rgb = C_INK

    # ---- Slide 10: Exp 6 Real OS TCP WAN + Zero-Oracle 8-Policy Pareto Frontier ----
    s10_new = _new_slide(prs)
    _add_header(s10_new, "05 · Evaluation (5/6)", "真实 OS 内核 TCP 广域网消融（等算力对照）与 8 策略零先知帕累托前沿", 10)
    s10_new.shapes.add_picture(str(FIG_DIR / "fig_v4_6_real_tcp_and_adaptive.png"), Inches(0.45), Inches(1.28), width=Inches(12.4))
    tb10n = s10_new.shapes.add_textbox(Inches(0.6), Inches(6.30), Inches(12.1), Inches(0.7))
    tf10n = tb10n.text_frame
    tf10n.word_wrap = True
    r10n = tf10n.paragraphs[0].add_run()
    r10n.text = "真实 TCP（50M/20ms）：等算力对照提速 3.16×、TCP 降 74.89×、EIS* 10.01×（RTT=80ms 达 11.83×）。 | 8 策略 × 3 种子动态对照：零先知 ssinfra-Adaptive 较 S=3 漂移降 11.29×（JS=0.0115），迁移降 140.8×。"
    r10n.font.name = FONT_CN
    r10n.font.size = Pt(11.0)
    r10n.font.bold = True
    r10n.font.color.rgb = C_INK

    # ---- Slide 11 (NEW v5!): Robustness, Admission, Live Hot-Swap & Fork Scaling ----
    s11_rob = _new_slide(prs)
    _add_header(s11_rob, "05 · Evaluation (6/6) · System Robustness", "专项系统鲁棒性评估：准入拒收、在线热插拔、50% 强杀自愈与分叉扩展", 11)
    s11_rob.shapes.add_picture(str(FIG_DIR / "fig_v5_robustness_and_hotswap.png"), Inches(0.48), Inches(1.28), width=Inches(12.35))
    tb11r = s11_rob.shapes.add_textbox(Inches(0.6), Inches(6.05), Inches(12.13), Inches(0.95))
    tf11r = tb11r.text_frame
    tf11r.word_wrap = True
    r11r = tf11r.paragraphs[0].add_run()
    r11r.text = "四项本地受控控制面实测（CoordinatorHTTPServer）：① 准入矩阵：4 类正常异构画像全部 Grade A 接纳，3 类异常节点（漂移 JSD=0.3416、不完整探针、篡改锚点）3/3 拒收；② 在线热插拔（N=480, T=10）：动态 Hot-Join→Pause→Resume→Drain 全程 8.788s 完成 4,800 决策且 Merkle 全链校验通过；③ 突发失效恢复：终止 25%/50% 节点均零丢步与 Merkle 全链校验通过（吞吐留存 89.6% / 57.3%）；④ 零拷贝分叉：N=120→1,200 延迟仅 57.03→237.90 ms。"
    r11r.font.name = FONT_CN
    r11r.font.size = Pt(10.6)
    r11r.font.bold = True
    r11r.font.color.rgb = C_INK

    # ---- Slide 12: Multi-Tenant + Related Work Comparison ----
    s10 = _new_slide(prs)
    _add_header(s10, "06 · Related Work Comparison", "多租户并发强杀复验 与 领域主流社会模拟系统全景对比", 12)
    _add_card(s10, 0.6, 1.32, 12.13, 1.45, "多租户 3 任务并发 + 33.3% 突发强杀复验（6 异构节点 + 1 漂移干扰节点）", [
        "异构池同时承接 3 个独立仿真任务并中途强杀 2/6 节点：漂移节点 100% 拒收 | 3 任务全部 COMPLETED（7,200 决策, 931.4 ag/s）|",
        "全链 Merkle 100% 验真 | 零拷贝政策分叉 73.17 ms（与单任务阶梯强杀及分叉扩展实测完全一致）。",
    ], C_GREEN_SOFT, C_GREEN)

    # Compact Comparison Table
    rows_data = [
        ["系统 / 年份", "已报告最大规模", "多图 + 枢纽路由", "本地长程记忆", "广域众包 + 准入热插拔", "可计算基准"],
        ["Repast HPC (2013)", "数百万~亿级规则", "静态切分", "无 LLM 记忆", "✕ (同构超算 MPI)", "✕"],
        ["PowerGraph (OSDI'12)", "亿级图顶点", "✓ Vertex-Cut", "✕", "✕ (数据中心内网)", "✕"],
        ["Petals (ACL'23)", "单大模型协作", "✕ (无交互)", "✕", "✓ (志愿 GPU)", "✕"],
        ["OASIS (arXiv'24)", "1,000,000 Agents", "平台推荐流", "中心数据库", "✕ (集群部署)", "✕"],
        ["AgentSociety (arXiv'25)", "万级 LLM / 百万交互", "城市+社交", "外部记忆库", "✕ (同构 Ray)", "✕"],
        ["SocioVerse (arXiv'25)", "1,000 万用户池", "宏观对齐", "长程状态", "✕", "✕"],
        ["ssinfra (本文)", "1 亿 Tier-0 / 10万混合", "✓ DSL+HubMirror", "✓ L1/L2/L3+去重", "✓ 6探针准入+热插拔自愈", "✓ 分层Ω*+EIS*"],
    ]
    tbl_shape = s10.shapes.add_table(len(rows_data), 6, Inches(0.6), Inches(2.98), Inches(12.13), Inches(3.9))
    tbl = tbl_shape.table
    widths = [2.35, 2.1, 1.85, 1.85, 2.25, 1.73]
    for ci, w_in in enumerate(widths):
        tbl.columns[ci].width = Inches(w_in)
    for ri, rvals in enumerate(rows_data):
        for ci, txt in enumerate(rvals):
            cell = tbl.cell(ri, ci)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = C_INK
            elif ri == len(rows_data) - 1:
                cell.fill.fore_color.rgb = C_BLUE_SOFT
            elif ri % 2 == 0:
                cell.fill.fore_color.rgb = C_SUBTLE
            else:
                cell.fill.fore_color.rgb = C_BG
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = txt
            r.font.name = FONT_CN
            r.font.size = Pt(10.2)
            r.font.bold = (ri == 0 or ri == len(rows_data) - 1)
            r.font.color.rgb = C_BG if ri == 0 else (C_BLUE if ri == len(rows_data) - 1 else C_INK)

    # ---- Slide 13: Platform Product & White Frontier UI ----
    s11 = _new_slide(prs)
    _add_header(s11, "07 · Platform Productization", "全新白底极简控制台（Vercel/Linear 风格）：9/9 全链路实测通过", 13)
    _add_card(s11, 0.6, 1.35, 5.9, 2.6, "01 · 异构算力池：6 探针微型柱图 + 全生命周期热插拔", [
        "严格分离「真实远端节点 CLI 接入」与「本地 Demo 沙盒模拟」，消除假装接入误导。",
        "强制 6 探针全覆盖唯一校准，行内直观渲染 6 条水平 JSD 微型柱图（标注 0.02/0.05 阈值）。",
        "统一管控接口 /v1/workers/{id}/control 支持 Pause/Yield、Resume、Stop、Hard Kill 与 Rejoin。",
    ], C_SUBTLE, C_BLUE)
    _add_card(s11, 6.8, 1.35, 5.9, 2.6, "02 · Task Studio 55:45 工作台：圈层 ↔ 多图 ↔ 桥接实时 SVG", [
        "前后端共用 parse_simulation_spec()，完整持久化 spec.json 与 spec_hash，彻底杜绝静默截断。",
        "内置跨图桥接编辑器与圈层-图层绑定复选，右侧粘滞 SVG 实时联动展示交互拓扑。",
        "350ms 防抖预检标注采样口径，自动校验圈层占比之和=1.00，支持 S=0 严格同步模式。",
    ], C_SUBTLE, C_GREEN)
    _add_card(s11, 0.6, 4.2, 5.9, 2.6, "03 · Experiments 实时观测与父子分支对照", [
        "点击任意任务展开三联实时 SVG 曲线：单步延迟、吞吐（ag/s）与多动作占比演化。",
        "自定义反事实分叉弹窗精确映射「区块高度 → 真实推进步水位」，重建子实验独立 spec_hash。",
        "选中子分支自动叠绘父实验虚线参照轨迹，直观对比政策干预净效应。",
    ], C_SUBTLE, C_AMBER)
    _add_card(s11, 6.8, 4.2, 5.9, 2.6, "04 · 独立 Benchmarks 页与标准圈层参考指南", [
        "首页彻底去除营销卡片，断连自动切换 Stale 告警；独立 Benchmarks 页直读实测 JSON 与全部高清图。",
        "侧滑抽屉内置《社会圈层划定与多图配置参考规范 (.md)》，本地实时可用（http://127.0.0.1:18080/console）。",
    ], C_SUBTLE, C_ROSE)

    # ---- Slide 14: Discussion, Roadmap & Conclusion ----
    s12 = _new_slide(prs)
    _add_header(s12, "08 · Summary & Roadmap", "核心结论、系统边界与下一阶段演进路线", 14)
    _add_card(s12, 0.6, 1.4, 5.9, 5.2, "本文核心结论与科学启示", [
        "提出领域首个模型无关、数学严格单调的评测体系（分层 Ω* 消除 2.98× 跨层通胀 + 严格单调 EIS* 全区间验真）。",
        "构建“动态多图放置 × 零先知临界自适应一致性 S(t)”闭环底座 ssinfra：真实 OS TCP 等算力纯网 EIS* 10.01×–11.83×，8 策略正交动态相变快于 S=3 且漂移降 11.29×。",
        "实证揭示 Sim-Roofline 双极物理边界：1 亿规则受限于通信墙（98.48%），纯 9B 受限于算力墙（99.5%）；3-Tier 混合社会在 2×RTX 5090 上达成 10 万级高保真协同（η_eff=99.36%）。",
    ], C_BLUE_SOFT, C_BLUE)
    _add_card(s12, 6.8, 1.4, 5.9, 5.2, "客观边界与下一阶段推进清单", [
        "P0 国产 NPU 实机闭环：完成华为昇腾 910C 物理卡上 vLLM-Ascend / MindIE 模型推理部署与 NPU+GPU 跨芯 JSD 实机矩阵验收。",
        "P1 跨地域真实公网压测：将本地 OS TCP 令牌桶限速扩展至跨省/跨国真实公网节点，纳入随机丢包与拥塞退避测试。",
        "P2 平台生态与激励：推动白底控制台公开域名部署（用于核桃社展示），远期落地算力互助积分、高质量节点优先调度与收益分成机制。",
    ], C_SUBTLE, C_INK)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved PPTX deck: {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_deck()
