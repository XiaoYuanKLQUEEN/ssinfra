"""Convert ssinfra_完整科研验收总报告.md into a publication-grade Microsoft Word (.docx) document.

Features:
  - Proper Chinese typography (Microsoft YaHei / Calibri / Consolas)
  - Styled title block, colored H1/H2/H3 headings with subtle bottom dividers
  - Renders the two Mermaid architecture blocks into crisp vector-style PNG diagrams
  - Embeds all 7 high-resolution experimental PNG figures with centered captions
  - Styled tables with navy header row, zebra striping, cell margins, and borders
  - Styled callout boxes (blockquote / [!TIP]) with left accent border & light shading
  - Clean conversion of inline LaTeX math ($...$), bold (**...**), inline code (`...`), and links
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SRC_MD = Path(r"C:\Users\guojiamei\.gemini\antigravity\brain\2b1ced93-a864-4396-83c2-7047cbeba153\ssinfra_完整科研验收总报告.md")
OUT_DOCX = Path(r"e:\01_科研\ssinfra\results\ssinfra_完整科研验收总报告.docx")
DIAG_DIR = Path(r"C:\Users\guojiamei\.gemini\antigravity\brain\2b1ced93-a864-4396-83c2-7047cbeba153\scratch\docx_diagrams")
DIAG_DIR.mkdir(parents=True, exist_ok=True)


def _render_arch_diagram_1(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.6), dpi=220)
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Left container: CPU Brain
    ax.add_patch(FancyBboxPatch((0.2, 0.35), 5.3, 3.85, boxstyle="round,pad=0.12,rounding_size=0.18",
                                fc="#EFF6FF", ec="#2563EB", lw=1.6))
    ax.text(2.85, 3.98, "中央 CPU 控制大脑 (sensecore-cpu:18080)", ha="center", va="center",
            fontsize=11, fontweight="bold", color="#1E3A8A")

    brain_boxes = [
        (0.45, 2.85, 4.8, 0.78, "1. 社会网络社区切分 (Partitioner)", "强关系聚内 · 弱关系切口 · 跨机边切率 < 1%"),
        (0.45, 1.90, 4.8, 0.78, "2. 有界异步调度器 (Bounded-Async S=2)", "租约分配 · 心跳监控 · 超时自动故障转派"),
        (0.45, 0.95, 2.32, 0.78, "3. Canary 准入与信誉", "6题上岗校准 (Grade A/B)\n信誉分 & 算力积分核算"),
        (2.93, 0.95, 2.32, 0.78, "4. Merkle 状态账本", "16路增量 (7.9 KB/人)\n毫秒级零拷贝政策分叉"),
    ]
    for x, y, w, h, title, sub in brain_boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.10",
                                    fc="white", ec="#60A5FA", lw=1.2))
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7.6, color="#475569")

    # Right container: Heterogeneous Pool
    ax.add_patch(FancyBboxPatch((6.75, 0.35), 4.55, 3.85, boxstyle="round,pad=0.12,rounding_size=0.18",
                                fc="#ECFDF5", ec="#059669", lw=1.6))
    ax.text(9.02, 3.98, "异构众包算力池 (标准 ssinfra join 协议)", ha="center", va="center",
            fontsize=11, fontweight="bold", color="#065F46")

    pool_boxes = [
        (7.0, 2.85, 4.05, 0.80, "NVIDIA H100 80GB ×2 (Hopper SM90)", "基准参考卡 · BF16 · 高吞吐微片推理"),
        (7.0, 1.85, 4.05, 0.80, "NVIDIA RTX 5090 32GB ×2 (Blackwell SM120)", "Spot 弹性算力 · 支持热加入 / 优雅退卡 / 强杀容错"),
        (7.0, 0.85, 4.05, 0.80, "华为昇腾 Ascend 910C / AutoDL (协议预留)", "统一 OpenAI / SystemOne 接口即插即用"),
    ]
    for x, y, w, h, title, sub in pool_boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.10",
                                    fc="white", ec="#34D399", lw=1.2))
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7.5, color="#475569")

    # Arrows between Brain and Pool
    ax.annotate("", xy=(6.72, 2.75), xytext=(5.55, 2.75),
                arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=2.2))
    ax.text(6.13, 2.95, "派发社区微片", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1D4ED8")

    ax.annotate("", xy=(5.55, 1.70), xytext=(6.72, 1.70),
                arrowprops=dict(arrowstyle="->", color="#047857", lw=2.2))
    ax.text(6.13, 1.48, "返回概率分布\n+快慢思考溯源", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#047857")

    fig.tight_layout(pad=0.2)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _render_arch_diagram_2(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 3.6), dpi=220)
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    nodes = [
        (0.2, 1.25, 2.0, 1.1, "#F1F5F9", "#475569", "JEFF 决策输入", "个体画像 + 公开/私有\n上下文 + 可选干预"),
        (2.65, 1.25, 2.3, 1.1, "#EFF6FF", "#2563EB", "System 1 快思考", "单次前向直出概率分布\n+ 叠加已内化习惯先验"),
        (5.45, 1.25, 2.25, 1.1, "#FEF3C7", "#D97706", "新奇与风险门控", "是否刚遇新政策/危机\n(出现期≤2步)或预警？"),
        (8.35, 2.25, 2.95, 1.05, "#ECFDF5", "#059669", "直接输出（常规/已习惯）", "0 慢思考开销 · 峰值 900 ag/s\n省去 85.2% 慢思考算力"),
        (8.35, 0.30, 2.95, 1.25, "#F5F3FF", "#7C3AED", "System 2 慢思考 + 内化", "自然语言深度权衡 + 贝叶斯更新\n沉淀进个体习惯状态 → 自动回快"),
    ]
    for x, y, w, h, fc, ec, title, sub in nodes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12", fc=fc, ec=ec, lw=1.5))
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7.6, color="#334155")

    ax.annotate("", xy=(2.60, 1.80), xytext=(2.25, 1.80), arrowprops=dict(arrowstyle="->", color="#334155", lw=1.8))
    ax.annotate("", xy=(5.40, 1.80), xytext=(5.00, 1.80), arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.8))
    ax.annotate("", xy=(8.30, 2.75), xytext=(7.75, 2.05), arrowprops=dict(arrowstyle="->", color="#059669", lw=1.8))
    ax.text(7.92, 2.55, "否", fontsize=8.5, fontweight="bold", color="#059669")
    ax.annotate("", xy=(8.30, 0.95), xytext=(7.75, 1.55), arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.8))
    ax.text(7.92, 1.05, "是", fontsize=8.5, fontweight="bold", color="#7C3AED")

    fig.tight_layout(pad=0.2)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def clean_latex_and_links(text: str) -> str:
    # Convert markdown links [label](file:///...) -> label
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Clean HTML <br> -> newline
    text = re.sub(r"<br\s*/?>", "\n", text)
    # Clean common LaTeX math expressions to crisp Unicode
    repls = [
        (r"\\text\{([^}]+)\}", r"\1"),
        (r"\\to\b", "→"),
        (r"\\le\b", "≤"),
        (r"\\ge\b", "≥"),
        (r"\\in\b", "∈"),
        (r"\\propto\b", "∝"),
        (r"\\sigma\b", "σ"),
        (r"\\dots\b", "…"),
        (r"\\times\b", "×"),
        (r"\\pm\b", "±"),
        (r"\^{-0\.64}", "⁻⁰·⁶⁴"),
        (r"\^{-0\.53}", "⁻⁰·⁵³"),
        (r"\^{-0\.5}", "⁻⁰·⁵"),
        (r"_1\b", "₁"),
        (r"_k\b", "ₖ"),
    ]
    def _clean_math(m: re.Match) -> str:
        inner = m.group(1)
        for pat, rep in repls:
            inner = re.sub(pat, rep, inner)
        return inner.replace("{", "").replace("}", "").strip()

    text = re.sub(r"\$([^$]+)\$", _clean_math, text)
    return text


def set_run_font(run, font_cn="Microsoft YaHei", font_en="Calibri", size_pt=10.5, bold=False, italic=False, color=None):
    run.bold = bold
    run.italic = italic
    run.font.name = font_en
    run.font.size = Pt(size_pt)
    if color is not None:
        run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:eastAsia"), font_cn)
    rFonts.set(qn("w:ascii"), font_en)
    rFonts.set(qn("w:hAnsi"), font_en)


def add_formatted_runs(p, text: str, base_size: float = 10.5, base_color=RGBColor(0x1E, 0x29, 0x3B)):
    """Parse **bold**, *italic*, `code` inside text and add styled runs to paragraph p."""
    text = clean_latex_and_links(text)
    pattern = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)")
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos : m.start()])
            set_run_font(r, size_pt=base_size, color=base_color)
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2]
            # Handle inline code nested inside bold
            sub_parts = re.split(r"(`[^`]+`)", inner)
            for sp in sub_parts:
                if not sp:
                    continue
                if sp.startswith("`") and sp.endswith("`"):
                    r = p.add_run(sp[1:-1])
                    set_run_font(r, font_cn="Microsoft YaHei", font_en="Consolas", size_pt=base_size - 0.5, bold=True, color=RGBColor(0x0F, 0x4C, 0x81))
                else:
                    r = p.add_run(sp)
                    set_run_font(r, size_pt=base_size, bold=True, color=base_color)
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            set_run_font(r, font_cn="Microsoft YaHei", font_en="Consolas", size_pt=base_size - 0.5, color=RGBColor(0x0F, 0x4C, 0x81))
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1])
            set_run_font(r, size_pt=base_size, italic=True, color=base_color)
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        set_run_font(r, size_pt=base_size, color=base_color)


def set_cell_shading(cell, hex_color: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color="CBD5E1"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="single" w:sz="8" w:space="0" w:color="1E3A8A"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_callout(doc, lines: List[str]):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.left_indent = Inches(0.18)
    p.paragraph_format.right_indent = Inches(0.12)
    p.paragraph_format.line_spacing = 1.25
    pPr = p._p.get_or_add_pPr()
    pPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F1F5F9"/>'))
    pPr.append(parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:left w:val="single" w:sz="18" w:space="8" w:color="2563EB"/>'
        f'</w:pBdr>'
    ))
    cleaned = [ln for ln in lines if ln.strip() not in ("[!TIP]", "[!NOTE]", "[!IMPORTANT]")]
    for idx, ln in enumerate(cleaned):
        if idx > 0:
            p.add_run("\n")
        add_formatted_runs(p, ln, base_size=9.5, base_color=RGBColor(0x33, 0x41, 0x55))


def add_code_block(doc, lines: List[str]):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.left_indent = Inches(0.15)
    pPr = p._p.get_or_add_pPr()
    pPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="0F172A"/>'))
    r = p.add_run("\n".join(lines))
    set_run_font(r, font_cn="Microsoft YaHei", font_en="Consolas", size_pt=9.0, color=RGBColor(0xE2, 0xE8, 0xF0))


def add_image_with_caption(doc, img_path: Path, caption: str, width_in: float = 6.2):
    if not img_path.exists():
        p = doc.add_paragraph()
        add_formatted_runs(p, f"[图片缺失: {img_path}]", base_size=9.5, base_color=RGBColor(0xDC, 0x26, 0x26))
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    r_cap = p_cap.add_run(caption)
    set_run_font(r_cap, size_pt=9.0, italic=True, color=RGBColor(0x64, 0x74, 0x8B))


def add_md_table(doc, table_lines: List[str]):
    rows_raw: List[List[str]] = []
    for i, ln in enumerate(table_lines):
        if i == 1 and re.match(r"^\s*\|[\s:\-\|]+\|\s*$", ln):
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        rows_raw.append(cells)
    if not rows_raw:
        return
    n_cols = max(len(r) for r in rows_raw)
    tbl = doc.add_table(rows=len(rows_raw), cols=n_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = True
    set_table_borders(tbl)

    # Compact font size for wide tables
    cell_font_sz = 8.2 if n_cols >= 7 else 9.0
    for r_idx, row_vals in enumerate(rows_raw):
        row = tbl.rows[r_idx]
        # Repeat header row on page break
        if r_idx == 0:
            trPr = row._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:tblHeader"))
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))

        for c_idx in range(n_cols):
            cell = row.cells[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=65, bottom=65, left=80, right=80)
            txt = row_vals[c_idx] if c_idx < len(row_vals) else ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.15
            if r_idx == 0:
                set_cell_shading(cell, "1E3A8A")
                add_formatted_runs(p, f"**{txt}**", base_size=cell_font_sz, base_color=RGBColor(0xFF, 0xFF, 0xFF))
            else:
                if r_idx % 2 == 0:
                    set_cell_shading(cell, "F8FAFC")
                add_formatted_runs(p, txt, base_size=cell_font_sz, base_color=RGBColor(0x1E, 0x29, 0x3B))

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(0)
    p_sp.paragraph_format.space_after = Pt(4)


def main() -> None:
    d1 = DIAG_DIR / "diag1_hetero_arch.png"
    d2 = DIAG_DIR / "diag2_habituation_sys15.png"
    _render_arch_diagram_1(d1)
    _render_arch_diagram_2(d2)

    doc = docx.Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)
        # Running header & page footer
        hdr = sec.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        rh = hdr.add_run("Social-Simulation Infra (ssinfra) · 完整研究与实测验收报告")
        set_run_font(rh, size_pt=8.5, color=RGBColor(0x94, 0xA3, 0xB8))

    lines = SRC_MD.read_text(encoding="utf-8").splitlines()
    i = 0
    mermaid_idx = 0
    fig_counter = 0

    while i < len(lines):
        ln = lines[i]
        s = ln.strip()

        if not s or s == "---":
            i += 1
            continue

        # Code / Mermaid fence
        if s.startswith("```"):
            lang = s[3:].strip().lower()
            i += 1
            block = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            i += 1  # skip closing ```
            if lang == "mermaid":
                mermaid_idx += 1
                fig_counter += 1
                if mermaid_idx == 1:
                    add_image_with_caption(doc, d1, f"图 {fig_counter}：ssinfra「中央 CPU 大脑 + 可插拔异构 GPU 众包池」总体架构图", width_in=6.4)
                else:
                    add_image_with_caption(doc, d2, f"图 {fig_counter}：习惯化快慢双加工决策逻辑（Adaptive Habituation System 1.5）流程图", width_in=6.4)
            else:
                add_code_block(doc, block)
            continue

        # Table block
        if s.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            add_md_table(doc, tbl_lines)
            continue

        # Blockquote / Callout
        if s.startswith(">"):
            q_lines = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip()[1:].strip())
                i += 1
            add_callout(doc, q_lines)
            continue

        # Image line: ![caption](/C:/...)
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if m_img:
            cap = m_img.group(1).strip()
            raw_p = m_img.group(2).strip()
            if raw_p.startswith("/") and len(raw_p) > 2 and raw_p[2] == ":":
                raw_p = raw_p[1:]
            raw_p = raw_p.replace("file:///", "")
            fig_counter += 1
            add_image_with_caption(doc, Path(raw_p), f"图 {fig_counter}：{cap}", width_in=6.3)
            i += 1
            continue

        # Headings
        if s.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(8)
            pPr = p._p.get_or_add_pPr()
            pPr.append(parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="16" w:space="6" w:color="1E3A8A"/></w:pBdr>'))
            r = p.add_run(clean_latex_and_links(s[2:].strip()))
            set_run_font(r, size_pt=19, bold=True, color=RGBColor(0x0F, 0x17, 0x2A))
            i += 1
            continue

        if s.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(14)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            pPr = p._p.get_or_add_pPr()
            pPr.append(parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="4" w:color="BFDBFE"/></w:pBdr>'))
            r = p.add_run(clean_latex_and_links(s[3:].strip()))
            set_run_font(r, size_pt=14, bold=True, color=RGBColor(0x1E, 0x3A, 0x8A))
            i += 1
            continue

        if s.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(clean_latex_and_links(s[4:].strip()))
            set_run_font(r, size_pt=11.5, bold=True, color=RGBColor(0x1D, 0x4E, 0xD8))
            i += 1
            continue

        # Unordered list
        m_ul = re.match(r"^(\s*)[-*]\s+(.*)$", ln)
        if m_ul:
            indent_lvl = len(m_ul.group(1)) // 2
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.left_indent = Inches(0.28 + 0.22 * indent_lvl)
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 1.22
            add_formatted_runs(p, m_ul.group(2).strip(), base_size=10.0)
            i += 1
            continue

        # Ordered list
        m_ol = re.match(r"^(\s*)(\d+)\.\s+(.*)$", ln)
        if m_ol:
            indent_lvl = len(m_ol.group(1)) // 2
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.24 + 0.22 * indent_lvl)
            p.paragraph_format.first_line_indent = Inches(-0.20)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.22
            add_formatted_runs(p, f"**{m_ol.group(2)}.** {m_ol.group(3).strip()}", base_size=10.0)
            i += 1
            continue

        # Regular paragraph
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.line_spacing = 1.25
        add_formatted_runs(p, s, base_size=10.2)
        i += 1

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    # Verify round-trip read
    chk = docx.Document(str(OUT_DOCX))
    print(
        f"DOCX_SAVED: {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes) | "
        f"paragraphs={len(chk.paragraphs)} | tables={len(chk.tables)} | inline_shapes={len(chk.inline_shapes)}"
    )


if __name__ == "__main__":
    main()
