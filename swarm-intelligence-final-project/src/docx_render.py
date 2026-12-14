"""文档渲染库：把块列表渲染为 Word 与 Markdown（学术论文格式版）。

格式规范（中文课程论文/学位论文通行版式）：
- A4，上下边距 2.54 cm，左 3.0 cm（装订线），右 2.5 cm
- 正文：宋体小四（12 pt），西文 Times New Roman，行距 1.5 倍，两端对齐，首行缩进 2 字符
- 标题：一级黑体三号（16 pt）居中，二级黑体四号（14 pt）左对齐，三级黑体小四（12 pt）
- 题注：图题在图下、表题在表上，宋体五号（10.5 pt）居中
- 表格：三线表（顶线 1.5 pt、表头下线 0.75 pt、底线 1.5 pt，无竖线），表内文字五号/小五
- 参考文献：宋体五号，悬挂缩进，编号 [1]
- 页眉：论文题目（小五，居中，下框线）；页脚：页码（小五，居中）
不依赖任何实验数据。"""
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from config import ROOT

CJK_BODY = "宋体"
CJK_HEAD = "黑体"
LATIN = "Times New Roman"


# ---------------------------------------------------------------- 基础工具

def _set_run(run, name=CJK_BODY, size=12, bold=False, latin=LATIN):
    run.font.name = latin
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    fonts.set(qn("w:ascii"), latin)
    fonts.set(qn("w:hAnsi"), latin)
    fonts.set(qn("w:eastAsia"), name)
    fonts.set(qn("w:cs"), latin)


def _fmt(p, size=12, bold=False, indent=True, align="justify",
         before=0, after=0, spacing=1.5, keep_next=False):
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = spacing
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.first_line_indent = Pt(size * 2) if indent else Pt(0)
    pf.keep_with_next = keep_next
    pf.widow_control = True
    p.alignment = {"center": WD_ALIGN_PARAGRAPH.CENTER,
                   "left": WD_ALIGN_PARAGRAPH.LEFT,
                   "justify": WD_ALIGN_PARAGRAPH.JUSTIFY}[align]
    return p


def _para(doc, text, size=12, bold=False, indent=True, align="justify",
          before=0, after=0, spacing=1.5, name=CJK_BODY):
    p = doc.add_paragraph()
    _fmt(p, size, bold, indent, align, before, after, spacing)
    _set_run(p.add_run(text), name, size, bold)
    return p


def _heading(doc, text, level):
    """一级：黑体三号居中；二级：黑体四号；三级：黑体小四。"""
    sizes = {1: 16, 2: 14, 3: 12}
    before = {1: 18, 2: 12, 3: 6}[level]
    after = {1: 12, 2: 6, 3: 3}[level]
    p = doc.add_paragraph()
    _fmt(p, sizes[level], True, False,
         "center" if level == 1 else "left", before, after, 1.35, keep_next=True)
    _set_run(p.add_run(text), CJK_HEAD, sizes[level], True)
    return p


def _caption(doc, text, after=6, before=0):
    p = doc.add_paragraph()
    _fmt(p, 10.5, False, False, "center", before, after, 1.15, keep_next=True)
    _set_run(p.add_run(text), CJK_BODY, 10.5)
    return p


def _cell_border(cell, edge, sz, color="000000"):
    tcpr = cell._tc.get_or_add_tcPr()
    borders = tcpr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcpr.append(borders)
    el = borders.find(qn("w:" + edge))
    if el is None:
        el = OxmlElement("w:" + edge)
        borders.append(el)
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), str(sz))
    el.set(qn("w:space"), "0")
    el.set(qn("w:color"), color)


def _three_line(table, header_rows=1):
    """把表格改成三线表：顶线/底线 1.5 pt、表头下线 0.75 pt、无竖线。"""
    tbl = table._tbl
    tblPr = tbl.tblPr
    for old in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(old)
    borders = OxmlElement("w:tblBorders")
    for edge, sz in (("top", 12), ("bottom", 12), ("left", 0),
                     ("right", 0), ("insideH", 0), ("insideV", 0)):
        el = OxmlElement("w:" + edge)
        if sz:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "000000")
        else:
            el.set(qn("w:val"), "none")
            el.set(qn("w:sz"), "0")
            el.set(qn("w:space"), "0")
        borders.append(el)
    tblPr.append(borders)
    for cell in table.rows[header_rows - 1].cells:
        _cell_border(cell, "bottom", 6)


def _apply_widths(table, widths):
    """固定列宽（cm）：关闭自动调整，写入 tblLayout=fixed 与每格宽度。"""
    table.autofit = False
    tblPr = table._tbl.tblPr
    for old in tblPr.findall(qn("w:tblLayout")):
        tblPr.remove(old)
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    for j, w in enumerate(widths):
        table.columns[j].width = Cm(w)
    for row in table.rows:
        for j, w in enumerate(widths):
            if j < len(row.cells):
                row.cells[j].width = Cm(w)


def _cell_margins(table, twips):
    """缩窄单元格左右内边距（单位 twip，1 cm ≈ 567 twips），为窄列腾出空间。"""
    tblPr = table._tbl.tblPr
    for old in tblPr.findall(qn("w:tblCellMar")):
        tblPr.remove(old)
    mar = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        el = OxmlElement("w:" + side)
        el.set(qn("w:w"), str(twips))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblPr.append(mar)


def _repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    trPr.append(el)


def _no_split(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def _page_number(doc):
    footer = doc.sections[0].footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    _set_run(r, CJK_BODY, 9)
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE \\* MERGEFORMAT")
    inner = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = "1"
    inner.append(t)
    fld.append(inner)
    p._p.append(fld)


def _header(doc, text):
    if not text:
        return
    head = doc.sections[0].header
    p = head.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_run(p.add_run(text), CJK_BODY, 9)
    ppr = p._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "000000")
    bdr.append(bottom)
    ppr.append(bdr)


# ---------------------------------------------------------------- 渲染

def render_docx(blocks, path, header_text=None):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(3.0)
    sec.right_margin = Cm(2.5)

    normal = doc.styles["Normal"]
    normal.font.name = LATIN
    normal.font.size = Pt(12)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), CJK_BODY)

    for blk in blocks:
        kind = blk[0]
        if kind == "title":
            p = doc.add_paragraph()
            _fmt(p, 20, True, False, "center", 6, 8, 1.4)
            lines = blk[1].split("\n")
            for i, line in enumerate(lines):
                if i:
                    p.add_run().add_break()
                _set_run(p.add_run(line), CJK_HEAD, 20, True)
            if header_text is None:
                header_text = blk[1]
        elif kind == "center":
            _para(doc, blk[1], size=10.5, indent=False, align="center", after=14)
        elif kind == "h":
            _heading(doc, blk[1], blk[2])
        elif kind == "p":
            _para(doc, blk[1], size=12)
        elif kind in ("kw", "kw_en"):
            p = doc.add_paragraph()
            _fmt(p, 12, False, False, "left", 6, 6, 1.5)
            _set_run(p.add_run(blk[1]), CJK_HEAD, 12, True)
            _set_run(p.add_run(blk[2]), CJK_BODY, 12, False)
        elif kind == "pb":
            doc.add_page_break()
        elif kind == "img":
            p = doc.add_paragraph()
            _fmt(p, 12, False, False, "center", 6, 2, 1.0, keep_next=True)
            p.add_run().add_picture(blk[1], width=Cm(14.5))
            _caption(doc, blk[2], after=10)
        elif kind == "tbl":
            header, rows, caption = blk[1], blk[2], blk[3]
            widths = blk[4] if len(blk) >= 5 else None
            _caption(doc, caption, after=3)
            table = doc.add_table(rows=1, cols=len(header))
            table.style = "Table Grid"
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            table.autofit = True
            fs = 8.5 if len(header) >= 7 else 10
            for j, h in enumerate(header):
                cell = table.rows[0].cells[j]
                cell.text = ""
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                pf = p.paragraph_format
                pf.space_before = Pt(1.5)
                pf.space_after = Pt(1.5)
                pf.line_spacing = 1.0
                _set_run(p.add_run(h), CJK_HEAD, fs, True)
            _repeat_header(table.rows[0])
            _no_split(table.rows[0])
            for row in rows:
                cells = table.add_row().cells
                _no_split(table.rows[-1])
                for j, v in enumerate(row):
                    cells[j].text = ""
                    p = cells[j].paragraphs[0]
                    p.alignment = (WD_ALIGN_PARAGRAPH.CENTER if j else WD_ALIGN_PARAGRAPH.LEFT)
                    pf = p.paragraph_format
                    pf.space_before = Pt(1.5)
                    pf.space_after = Pt(1.5)
                    pf.line_spacing = 1.0
                    parts = str(v).split("\n")
                    for k, part in enumerate(parts):
                        if k:
                            p.add_run().add_break(WD_BREAK.LINE)
                        _set_run(p.add_run(part), CJK_BODY, fs)
            if widths:
                _apply_widths(table, widths)
            if len(header) >= 8:
                _cell_margins(table, 40)
            _three_line(table)
            gap = doc.add_paragraph()
            _fmt(gap, 10.5, False, False, "center", 0, 8, 1.0)
        elif kind == "ref":
            p = doc.add_paragraph()
            _fmt(p, 10.5, False, False, "justify", 0, 3, 1.25)
            p.paragraph_format.left_indent = Pt(21)
            p.paragraph_format.first_line_indent = Pt(-21)
            _set_run(p.add_run(blk[1]), CJK_BODY, 10.5)

    _header(doc, header_text)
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
        elif kind in ("kw", "kw_en"):
            out.append("**" + blk[1] + "**" + blk[2] + "\n")
        elif kind == "pb":
            out.append("")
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
