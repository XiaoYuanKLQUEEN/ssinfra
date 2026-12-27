"""Convert the ssinfra v3 Technical Report Markdown into a polished publication-grade Word (.docx)."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor


def _set_cell_bg(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_table_borders(table, color: str = "CBD5E1") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1E3A8A"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _clean_inline_md(text: str) -> str:
    # Convert markdown links [label](url) -> label
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Clean LaTeX wrappers for readable Word text
    text = re.sub(r"\\tag\{([^}]+)\}", r"   (\1)", text)
    text = re.sub(r"\\underbrace\{([^{}]+(?:\{[^{}]*\}[^{}]*)*)\}_\{([^}]+)\}", r"[\1] (=\2)", text)
    text = re.sub(r"\\text\{([^}]+)\}", r"\1", text)
    text = re.sub(r"\\mathbb\{([A-Za-z])\}", r"\1", text)
    text = re.sub(r"\\mathcal\{([A-Za-z])\}", r"\1", text)
    repls = [
        (r"\Omega", "Ω"), (r"\eta", "η"), (r"\phi", "φ"), (r"\theta", "θ"),
        (r"\mu", "μ"), (r"\sigma", "σ"), (r"\gamma", "γ"), (r"\epsilon", "ε"),
        (r"\tau", "τ"), (r"\Delta", "Δ"), (r"\partial", "∂"),
        (r"\bar{d}", "d̄"), (r"\bar{C}", "C̄"), (r"\bar{S}", "S̄"), (r"\bar{v}", "v̄"),
        (r"\hat{L}", "L̂"), (r"\hat{T}", "T̂"), (r"\hat{P}", "P̂"), (r"\hat{p}", "p̂"),
        (r"\hat{\mu}", "μ̂"), (r"\hat{\sigma}", "σ̂"), (r"\tilde{p}", "p̃"),
        (r"\times", "×"), (r"\cdot", "·"), (r"\ge", "≥"), (r"\le", "≤"), (r"\approx", "≈"),
        (r"\equiv", "≡"), (r"\rightarrow", "→"), (r"\implies", "⇒"), (r"\sum", "Σ"),
        (r"\in", "∈"), (r"\dots", "..."), (r"\left", ""), (r"\right", ""),
        (r"\Big", ""), (r"\big", ""), (r"\quad", "  "), (r"\qquad", "   "),
        (r"\;", " "), (r"\,", " "), (r"\!", ""), (r"\|", "‖"),
        (r"\lceil", "⌈"), (r"\rceil", "⌉"), (r"\{", "{"), (r"\}", "}"),
    ]
    for old, new in repls:
        text = text.replace(old, new)
    # Clean simple \frac{a}{b} -> (a)/(b)
    for _ in range(3):
        text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1) / (\2)", text)
    text = re.sub(r"\$([^$]+)\$", r"\1", text)
    # Collapse excess braces around subscripts/superscripts like _{eff} -> _eff
    text = re.sub(r"_\{([^{}]+)\}", r"_\1", text)
    text = re.sub(r"\^\{([^{}]+)\}", r"^\1", text)
    return text


def _add_formatted_runs(p, text: str, base_size: float = 10.5, base_color=(30, 41, 59)) -> None:
    text = _clean_inline_md(text)
    tokens = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2])
            r.bold = True
            r.font.name = "Microsoft YaHei"
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
            r.font.size = Pt(base_size)
            r.font.color.rgb = RGBColor(15, 23, 42)
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
            r.font.size = Pt(base_size - 0.8)
            r.font.color.rgb = RGBColor(30, 64, 175)
        else:
            r = p.add_run(tok)
            r.font.name = "Microsoft YaHei"
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
            r.font.size = Pt(base_size)
            r.font.color.rgb = RGBColor(*base_color)


def convert_markdown_to_docx(md_path: Path, docx_path: Path) -> None:
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.8)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)

    style_norm = doc.styles["Normal"]
    style_norm.font.name = "Microsoft YaHei"
    style_norm._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    style_norm.font.size = Pt(10.5)
    style_norm.paragraph_format.line_spacing = 1.25
    style_norm.paragraph_format.space_after = Pt(5)

    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    in_code = False
    code_buf: List[str] = []
    in_math = False
    math_buf: List[str] = []

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Display math block $$ ... $$
        if stripped == "$$":
            if not in_math:
                in_math = True
                math_buf = []
            else:
                in_math = False
                eq_txt = _clean_inline_md(" ".join(math_buf))
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(6)
                p.paragraph_format.space_after = Pt(6)
                r = p.add_run(eq_txt)
                r.font.name = "Cambria Math"
                r.font.size = Pt(10.5)
                r.bold = True
                r.font.color.rgb = RGBColor(15, 23, 42)
            i += 1
            continue
        if in_math:
            math_buf.append(stripped)
            i += 1
            continue

        # Code block ```
        if stripped.startswith("```"):
            if not in_code:
                in_code = True
                code_buf = []
            else:
                in_code = False
                tbl = doc.add_table(rows=1, cols=1)
                tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                cell = tbl.cell(0, 0)
                _set_cell_bg(cell, "F8FAFC")
                p = cell.paragraphs[0]
                p.paragraph_format.line_spacing = 1.1
                r = p.add_run("\n".join(code_buf))
                r.font.name = "Consolas"
                r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
                r.font.size = Pt(8.5)
                r.font.color.rgb = RGBColor(30, 41, 59)
                doc.add_paragraph().paragraph_format.space_after = Pt(2)
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue

        # Horizontal rule
        if stripped == "---":
            i += 1
            continue

        # Image embed ![caption](path)
        img_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if img_m:
            cap, raw_p = img_m.group(1), img_m.group(2)
            img_p = Path(raw_p.replace("file:///", ""))
            if not img_p.is_absolute():
                img_p = md_path.parent / img_p
            if img_p.exists():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.add_run().add_picture(str(img_p), width=Inches(6.5))
                if cap:
                    p_cap = doc.add_paragraph()
                    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    r = p_cap.add_run(cap)
                    r.font.name = "Microsoft YaHei"
                    r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
                    r.font.size = Pt(9.0)
                    r.italic = True
                    r.font.color.rgb = RGBColor(71, 85, 105)
            i += 1
            continue

        # Markdown Table
        if stripped.startswith("|") and stripped.endswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            rows_data = []
            for tl in tbl_lines:
                cells = [c.strip() for c in tl.strip("|").split("|")]
                if all(re.match(r"^:?-{2,}:?$", c) for c in cells):
                    continue
                rows_data.append(cells)
            if rows_data:
                ncols = max(len(r) for r in rows_data)
                table = doc.add_table(rows=len(rows_data), cols=ncols)
                table.alignment = WD_TABLE_ALIGNMENT.CENTER
                _set_table_borders(table)
                for r_idx, r_vals in enumerate(rows_data):
                    for c_idx in range(ncols):
                        val = r_vals[c_idx] if c_idx < len(r_vals) else ""
                        cell = table.cell(r_idx, c_idx)
                        p = cell.paragraphs[0]
                        p.paragraph_format.space_before = Pt(2)
                        p.paragraph_format.space_after = Pt(2)
                        if r_idx == 0:
                            _set_cell_bg(cell, "1E3A8A")
                            _add_formatted_runs(p, val, base_size=8.8, base_color=(255, 255, 255))
                            for run in p.runs:
                                run.bold = True
                                run.font.color.rgb = RGBColor(255, 255, 255)
                        else:
                            if r_idx % 2 == 0:
                                _set_cell_bg(cell, "F8FAFC")
                            _add_formatted_runs(p, val, base_size=8.6)
                doc.add_paragraph().paragraph_format.space_after = Pt(2)
            continue

        # Headings
        if stripped.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(10)
            r = p.add_run(_clean_inline_md(stripped[2:]))
            r.bold = True
            r.font.name = "Microsoft YaHei"
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
            r.font.size = Pt(18)
            r.font.color.rgb = RGBColor(15, 23, 42)
            i += 1
            continue
        if stripped.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run(_clean_inline_md(stripped[3:]))
            r.bold = True
            r.font.name = "Microsoft YaHei"
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
            r.font.size = Pt(13.5)
            r.font.color.rgb = RGBColor(30, 58, 138)
            i += 1
            continue
        if stripped.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(4)
            r = p.add_run(_clean_inline_md(stripped[4:]))
            r.bold = True
            r.font.name = "Microsoft YaHei"
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
            r.font.size = Pt(11.5)
            r.font.color.rgb = RGBColor(3, 105, 161)
            i += 1
            continue
        if stripped.startswith("#### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(3)
            r = p.add_run(_clean_inline_md(stripped[5:]))
            r.bold = True
            r.font.name = "Microsoft YaHei"
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
            r.font.size = Pt(10.5)
            r.font.color.rgb = RGBColor(15, 23, 42)
            i += 1
            continue

        # Blockquote
        if stripped.startswith("> "):
            txt = stripped[2:].strip()
            if txt.startswith("[!") and "]" in txt:
                txt = txt.split("]", 1)[1].strip()
            if txt:
                tbl = doc.add_table(rows=1, cols=1)
                cell = tbl.cell(0, 0)
                _set_cell_bg(cell, "EFF6FF")
                p = cell.paragraphs[0]
                _add_formatted_runs(p, txt, base_size=9.5, base_color=(30, 58, 138))
                doc.add_paragraph().paragraph_format.space_after = Pt(2)
            i += 1
            continue

        # Bullet or numbered list
        if re.match(r"^[-*]\s+", stripped):
            p = doc.add_paragraph(style="List Bullet")
            _add_formatted_runs(p, re.sub(r"^[-*]\s+", "", stripped), base_size=10.0)
            i += 1
            continue
        if re.match(r"^\d+\.\s+", stripped):
            p = doc.add_paragraph(style="List Number")
            _add_formatted_runs(p, re.sub(r"^\d+\.\s+", "", stripped), base_size=10.0)
            i += 1
            continue

        # Normal paragraph
        if stripped:
            p = doc.add_paragraph()
            _add_formatted_runs(p, stripped, base_size=10.2)
        i += 1

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(docx_path))
    print(f"Saved Word report: {docx_path} ({docx_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python build_v3_report_docx.py <input.md> <output.docx>")
        sys.exit(1)
    convert_markdown_to_docx(Path(sys.argv[1]), Path(sys.argv[2]))
