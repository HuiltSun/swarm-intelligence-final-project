"""文档渲染库：把块列表渲染为 Word 与 Markdown。
由 build_paper_als.py 与历史脚本共用，不依赖任何实验数据。"""
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from config import ROOT


# ---------------------------------------------------------------- 渲染

def _set_run(run, name="宋体", size=12, bold=False):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)


def _para(doc, text, size=12, bold=False, indent=True, align=None, space_after=0):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.5
    pf.space_after = Pt(space_after)
    if indent:
        pf.first_line_indent = Pt(size * 2)
    r = p.add_run(text)
    _set_run(r, "宋体", size, bold)
    if align is not None:
        p.alignment = align
    return p


def _page_number(doc):
    footer = doc.sections[0].footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    r = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = "1"
    r.append(t)
    fld.append(r)
    p._p.append(fld)


def render_docx(blocks, path):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.54)
    sec.left_margin = sec.right_margin = Cm(2.8)
    style = doc.styles["Normal"]
    style.font.name = "宋体"
    style.font.size = Pt(12)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    for blk in blocks:
        kind = blk[0]
        if kind == "title":
            _para(doc, blk[1], size=18, bold=True, indent=False,
                  align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6)
        elif kind == "center":
            _para(doc, blk[1], size=10.5, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=12)
        elif kind == "h":
            level = blk[2]
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.space_before = Pt(12 if level == 1 else 8)
            pf.space_after = Pt(6)
            r = p.add_run(blk[1])
            _set_run(r, "黑体", 15 if level == 1 else 12.5, True)
        elif kind == "p":
            _para(doc, blk[1], size=12)
        elif kind == "img":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.add_run().add_picture(blk[1], width=Cm(15.2))
            _para(doc, blk[2], size=10, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)
        elif kind == "tbl":
            header, rows, caption = blk[1], blk[2], blk[3]
            _para(doc, caption, size=10, bold=True, indent=False,
                  align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
            table = doc.add_table(rows=1, cols=len(header))
            table.style = "Table Grid"
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            for j, h in enumerate(header):
                cell = table.rows[0].cells[j]
                cell.text = ""
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                _set_run(p.add_run(h), "黑体", 9, True)
            for row in rows:
                cells = table.add_row().cells
                for j, v in enumerate(row):
                    cells[j].text = ""
                    p = cells[j].paragraphs[0]
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j else WD_ALIGN_PARAGRAPH.LEFT
                    _set_run(p.add_run(str(v)), "宋体", 9)
            doc.add_paragraph()
        elif kind == "ref":
            _para(doc, blk[1], size=10.5, indent=False)
    _page_number(doc)
    doc.save(path)
    return path


def render_md(blocks, path):
    out = []
    for blk in blocks:
        kind = blk[0]
        if kind == "title":
            out.append("# " + blk[1] + "\n")
        elif kind == "center":
            out.append("_" + blk[1] + "_\n")
        elif kind == "h":
            out.append(("#" * (blk[2] + 1)) + " " + blk[1] + "\n")
        elif kind == "p":
            out.append(blk[1] + "\n")
        elif kind == "img":
            rel = Path(blk[1]).relative_to(ROOT).as_posix()
            out.append("![%s](%s)\n" % (blk[2], rel))
        elif kind == "tbl":
            header, rows, caption = blk[1], blk[2], blk[3]
            out.append("**%s**\n" % caption)
            out.append("| " + " | ".join(header) + " |")
            out.append("|" + "|".join(["---"] * len(header)) + "|")
            for row in rows:
                out.append("| " + " | ".join(str(v).replace("|", "/") for v in row) + " |")
            out.append("")
        elif kind == "ref":
            out.append(blk[1] + "\n")
    Path(path).write_text("\n".join(out), encoding="utf-8")
    return path
