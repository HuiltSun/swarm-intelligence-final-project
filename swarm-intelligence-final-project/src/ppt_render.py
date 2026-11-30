"""PPT 渲染库：布局与绘图 helper（不依赖实验数据）。"""
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR


INK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x6B, 0x72, 0x80)
ACCENT = RGBColor(0x0F, 0x76, 0x6E)
ACCENT2 = RGBColor(0xC2, 0x41, 0x0C)
LIGHT = RGBColor(0xF1, 0xF5, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "微软雅黑"

W, H = Inches(13.333), Inches(7.5)


def load_main():
    path = RESULT_DIR / "summary_main.csv"
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def rect(slide, l, t, w, h, color):
    from pptx.enum.shapes import MSO_SHAPE
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, l, t, w, h)
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def textbox(slide, l, t, w, h, text, size=18, color=INK, bold=False,
            align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.3):
    tb = slide.shapes.add_textbox(l, t, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        r = p.add_run()
        r.text = line
        r.font.size = Pt(size)
        r.font.color.rgb = color
        r.font.bold = bold
        r.font.name = FONT
    return tb


def bullets(slide, l, t, w, h, items, size=18, color=INK, spacing=1.5):
    tb = slide.shapes.add_textbox(l, t, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        level = 0
        if isinstance(item, tuple):
            item, level = item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = spacing
        p.space_after = Pt(8)
        r = p.add_run()
        r.text = ("· " if level == 0 else "– ") + item
        r.font.size = Pt(size if level == 0 else size - 2)
        r.font.color.rgb = color if level == 0 else MUTED
        r.font.name = FONT
        p.level = level
    return tb


def header(slide, kicker, title, idx):
    rect(slide, Inches(0.9), Inches(0.62), Inches(0.09), Inches(0.62), ACCENT)
    textbox(slide, Inches(1.15), Inches(0.5), Inches(11), Inches(0.35), kicker,
            size=12, color=ACCENT, bold=True)
    textbox(slide, Inches(1.15), Inches(0.78), Inches(11), Inches(0.55), title,
            size=28, color=INK, bold=True)
    textbox(slide, Inches(12.2), Inches(6.95), Inches(0.7), Inches(0.3), str(idx),
            size=11, color=MUTED, align=PP_ALIGN.RIGHT)


def picture_fit(slide, path, l, t, max_w, max_h):
    from PIL import Image
    with Image.open(path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w, h = int(iw * ratio), int(ih * ratio)
    slide.shapes.add_picture(str(path), l + int((max_w - w) / 2), t, width=w, height=h)


def table(slide, l, t, w, header_row, rows, col_w=None, size=11, head_size=11):
    shape = slide.shapes.add_table(len(rows) + 1, len(header_row), l, t, w,
                                   Inches(0.32) * (len(rows) + 1))
    tbl = shape.table
    if col_w:
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = cw
    for j, h in enumerate(header_row):
        cell = tbl.cell(0, j)
        cell.text = ""
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(0xE2, 0xE8, 0xF0)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h
        r.font.size = Pt(head_size)
        r.font.bold = True
        r.font.name = FONT
        r.font.color.rgb = INK
    for i, row in enumerate(rows, 1):
        for j, v in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = ""
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE if i % 2 else LIGHT
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j < 2 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(v)
            r.font.size = Pt(size)
            r.font.name = FONT
            r.font.color.rgb = INK
    return tbl


