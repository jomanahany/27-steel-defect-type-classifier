"""Build reports/final_report/FINAL_REPORT.docx (and .pdf via Microsoft Word) from FINAL_REPORT.md.

The Markdown file is the single source of truth; this script only typesets it.
Supported Markdown: headings (#, ##, ###), paragraphs, **bold**, *italic*, `code`, nested bullet lists,
numbered lists, pipe tables, images with captions ![caption](path), and --- separators.

Usage:  .venv\\Scripts\\python scripts\\build_report.py [--no-pdf]
PDF export needs Microsoft Word on Windows (driven through PowerShell COM); the DOCX needs only python-docx.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "reports" / "final_report" / "FINAL_REPORT.md"
DOCX = SRC.with_suffix(".docx")
PDF = SRC.with_suffix(".pdf")
ACCENT = RGBColor(0x1F, 0x5F, 0xAD)
INK = RGBColor(0x1D, 0x24, 0x33)
INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`)")


def add_field(paragraph, instr: str):
    run = paragraph.add_run()
    for tag, text in (("begin", None), ("instr", instr), ("separate", None), ("end", None)):
        if tag == "instr":
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = text
        else:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), tag)
        run._r.append(el)
    return run


def inline(paragraph, text: str, size=None, color=None, bold=False):
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", text)
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**"):
            r = paragraph.add_run(part[2:-2]); r.bold = True
        elif part.startswith("`"):
            r = paragraph.add_run(part[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(9.5)
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
        elif part.startswith("*") and part.endswith("*"):
            r = paragraph.add_run(part[1:-1]); r.italic = True
        else:
            r = paragraph.add_run(part)
        if bold:
            r.bold = True
        if size:
            r.font.size = Pt(size)
        if color is not None:
            r.font.color.rgb = color


def set_cell_bg(cell, hex_color: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def table(doc, rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    header, body = cells[0], [r for r in cells[2:]]
    t = doc.add_table(rows=1 + len(body), cols=len(header))
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(header):
        c = t.cell(0, j); c.text = ""; inline(c.paragraphs[0], h, size=9.5, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
        set_cell_bg(c, "1F5FAD")
    for i, r in enumerate(body, start=1):
        for j in range(len(header)):
            c = t.cell(i, j); c.text = ""
            inline(c.paragraphs[0], r[j] if j < len(r) else "", size=9.5)
            if i % 2 == 0:
                set_cell_bg(c, "EEF3FA")
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(1); p.paragraph_format.space_before = Pt(1)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def figure(doc, caption: str, path: str):
    img = (SRC.parent / path).resolve()
    if not img.exists():
        raise FileNotFoundError(img)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    from PIL import Image
    with Image.open(img) as im:
        w_px, h_px = im.size
    width = min(15.5, 10.5 * w_px / h_px)  # cap figure height at about 10.5 cm
    p.add_run().add_picture(str(img), width=Cm(width))
    cap = doc.add_paragraph(); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    inline(cap, caption, size=9, color=RGBColor(0x5B, 0x65, 0x77))
    cap.runs[0].italic = True if cap.runs else None
    cap.paragraph_format.space_after = Pt(10)


def styles(doc):
    st = doc.styles
    st["Normal"].font.name = "Calibri"; st["Normal"].font.size = Pt(11)
    st["Normal"].element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    st["Normal"].paragraph_format.space_after = Pt(6); st["Normal"].paragraph_format.line_spacing = 1.12
    for name, size, before in (("Heading 1", 16, 18), ("Heading 2", 13, 12), ("Heading 3", 11.5, 10)):
        s = st[name]; s.font.name = "Calibri"; s.font.size = Pt(size); s.font.bold = True; s.font.color.rgb = ACCENT
        s.element.rPr.rFonts.set(qn("w:asciiTheme"), "") if False else None
        s.paragraph_format.space_before = Pt(before); s.paragraph_format.space_after = Pt(6)
        s.paragraph_format.keep_with_next = True


def footer(section):
    p = section.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Project 27 · Steel Defect Type Classifier · page "); r.font.size = Pt(8.5)
    add_field(p, "PAGE").font.size = Pt(8.5)


def build():
    lines = SRC.read_text(encoding="utf-8").splitlines()
    doc = Document()
    styles(doc)
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    sec.left_margin = sec.right_margin = Cm(2.3); sec.top_margin = sec.bottom_margin = Cm(2.2)
    footer(sec)
    for level in (1, 2):  # tighter contents lines, so the table stays on one page
        st = doc.styles.add_style(f"toc {level}", WD_STYLE_TYPE.PARAGRAPH, builtin=True); st.base_style = doc.styles["Normal"]
        st.paragraph_format.space_after = Pt(3); st.paragraph_format.left_indent = Cm(0.8 * (level - 1))
        st.paragraph_format.tab_stops.add_tab_stop(Cm(16.4), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)

    i, title_done, toc_done = 0, False, False
    list_buf: list[tuple[int, str, bool]] = []

    def flush_list():
        for indent, text, number in list_buf:
            level = min(indent // 2, 2)
            if number:  # explicit numbers keep each list's own numbering
                p = doc.add_paragraph(); inline(p, f"{number}\t" + text)
                p.paragraph_format.left_indent = Cm(0.9 + 0.6 * level)
                p.paragraph_format.first_line_indent = Cm(-0.6)
                p.paragraph_format.tab_stops.add_tab_stop(Cm(0.9 + 0.6 * level))
            else:
                p = doc.add_paragraph(style="List Bullet" + ("" if level == 0 else f" {level + 1}")); inline(p, text)
            p.paragraph_format.space_after = Pt(3)
        list_buf.clear()

    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        m_list = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", ln)
        if m_list:
            mark = m_list.group(2)
            list_buf.append((len(m_list.group(1)), m_list.group(3), mark if mark[0].isdigit() else None))
            i += 1; continue
        if list_buf and s and ln.startswith("   ") and not s.startswith("|") and not s.startswith("!"):
            # continuation line of a list item
            indent, text, num = list_buf[-1]; list_buf[-1] = (indent, text + " " + s, num); i += 1; continue
        flush_list()
        if not s:
            i += 1; continue
        if s.startswith("# ") and not title_done:
            for _ in range(5):
                doc.add_paragraph()
            p = doc.add_paragraph(); inline(p, s[2:], size=28, color=INK, bold=True)
            title_done = True; i += 1
            while i < len(lines) and not lines[i].strip():
                i += 1
            if i < len(lines) and lines[i].startswith("## "):
                p = doc.add_paragraph(); inline(p, lines[i][3:], size=14, color=ACCENT); i += 1
            doc.add_paragraph()
            while i < len(lines) and lines[i].strip() != "---":
                if lines[i].strip():
                    p = doc.add_paragraph(); inline(p, lines[i].strip(), size=11)
                    p.paragraph_format.space_after = Pt(2)
                i += 1
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            p = doc.add_paragraph()
            inline(p, "Contents", size=16, color=ACCENT, bold=True)
            add_field(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u')
            continue  # the '---' that ends the title block adds the page break before the abstract
        if s == "---":
            if not toc_done:
                toc_done = True  # the next heading starts a new page (a break paragraph could overflow onto a blank page)
                i += 1
                while i < len(lines) and not lines[i].strip():
                    i += 1
                doc.add_heading(lines[i].strip()[3:], level=1).paragraph_format.page_break_before = True
            i += 1; continue
        if s.startswith("### "):
            doc.add_heading(s[4:], level=2); i += 1; continue
        if s.startswith("## "):
            doc.add_heading(s[3:], level=1); i += 1; continue
        if s.startswith("!["):
            m = re.match(r"!\[(.*)\]\((.*)\)", s); figure(doc, m.group(1), m.group(2)); i += 1; continue
        if s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i]); i += 1
            table(doc, rows); continue
        para = [s]; i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"^\s*([-*]|\d+\.)\s|^#|^\||^!\[|^---", lines[i]):
            para.append(lines[i].strip()); i += 1
        p = doc.add_paragraph(); inline(p, " ".join(para))
    flush_list()
    doc.core_properties.author = doc.core_properties.last_modified_by = "Project 27"
    doc.core_properties.title = "Steel Defect Type Classifier: Final Report"
    doc.core_properties.subject = "Machine Learning Project 27"
    doc.save(DOCX)
    print("wrote", DOCX)


PS_EXPORT = r"""
$ErrorActionPreference = 'Stop'
$before = @(Get-Process WINWORD -ErrorAction SilentlyContinue | ForEach-Object Id)
$w = New-Object -ComObject Word.Application
$ours = @(Get-Process WINWORD -ErrorAction SilentlyContinue | Where-Object { $before -notcontains $_.Id }).Count -gt 0
$d = $w.Documents.Open('{docx}')
foreach ($t in $d.TablesOfContents) { $t.Update() }
$d.Save()
$d.ExportAsFixedFormat('{pdf}', 17)
$d.Close([ref]0)
# Quit only a Word instance this script started and that has no other documents open.
if ($ours -and $w.Documents.Count -eq 0) { try { $w.Quit() } catch { } }
"""


def export_pdf():
    ps = PS_EXPORT.replace("{docx}", str(DOCX)).replace("{pdf}", str(PDF))
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    print("wrote", PDF)


if __name__ == "__main__":
    build()
    if "--no-pdf" not in sys.argv:
        export_pdf()
