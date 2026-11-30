"""生成答辩 PPT（16:9，12 页），数据来自 results/summary_main.csv。"""
import csv
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ROOT, RESULT_DIR, FIG_DIR  # noqa: E402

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


def build():
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    rows = load_main()

    # ---------- 1 封面
    s = blank(prs)
    rect(s, 0, 0, W, H, WHITE)
    rect(s, Inches(0.9), Inches(2.05), Inches(0.12), Inches(2.0), ACCENT)
    textbox(s, Inches(1.25), Inches(1.95), Inches(10.6), Inches(0.4),
            "群体智能 · 课程期末大作业", size=15, color=ACCENT, bold=True)
    textbox(s, Inches(1.25), Inches(2.35), Inches(10.8), Inches(1.6),
            "基于种群多样性自适应控制的\n二进制灰狼优化算法及其特征选择应用", size=36, color=INK, bold=True, spacing=1.25)
    textbox(s, Inches(1.25), Inches(4.1), Inches(10.6), Inches(0.9),
            "AD-BGWO：把种群多样性写成受控量，再用嵌套交叉验证检验它是否真的有效",
            size=17, color=MUTED, spacing=1.4)
    textbox(s, Inches(1.25), Inches(5.5), Inches(10.6), Inches(0.9),
            "2 人小组 · 各 50%\n2026 年 11 月", size=14, color=MUTED, spacing=1.5)

    # ---------- 2 背景
    s = blank(prs)
    header(s, "01 研究背景", "包装式特征选择：精度与稀疏性的两难", 2)
    bullets(s, Inches(0.95), Inches(1.75), Inches(5.6), Inches(4.6), [
        "高维数据中大量特征冗余或弱相关",
        ("冗余稀释距离度量、放大过拟合、损害可解释性", 1),
        "包裹式（wrapper）把分类器精度当适应度",
        ("精度高，但搜索成本大，子集空间是 2^d", 1),
        "群体智能天然适合做子集搜索",
        ("PSO / ACO / GA / GWO 都有二进制版本", 1),
    ], size=19)
    rect(s, Inches(7.0), Inches(1.9), Inches(5.3), Inches(4.2), LIGHT)
    textbox(s, Inches(7.4), Inches(2.15), Inches(4.6), Inches(0.4), "本文要回答的问题", size=15, color=ACCENT, bold=True)
    textbox(s, Inches(7.4), Inches(2.65), Inches(4.6), Inches(3.1),
            "把“维持多样性”做成\n一个显式的闭环反馈通道，\n\n在严格配对协议下，\n它到底能不能带来\n\n统计显著的精度收益？",
            size=19, color=INK, spacing=1.5)

    # ---------- 3 相关工作
    s = blank(prs)
    header(s, "02 相关工作", "二进制化与“经验扰动”的现状", 3)
    bullets(s, Inches(0.95), Inches(1.75), Inches(11.3), Inches(4.8), [
        "二进制化两条主流路线",
        ("Sigmoid 采样：BPSO（Kennedy 1997）、BGWO（Emary 2016）", 1),
        ("离散算子：BACO（信息素采样）、GA（交叉变异）", 1),
        "BGWO：以 α/β/δ 三领导平均位置引导，控制参数只有收敛因子 a",
        ("a = 2 − 2t/T 线性衰减，探索→开发完全由代数决定", 1),
        "现有改进多依赖经验性扰动：变异、混沌映射、莱维飞行、多子群",
        ("把多样性当“附加噪声”，缺少可解释的反馈通道", 1),
        ("少有工作在同一划分、同一种子下做配对显著性检验", 1),
        "本文定位：显式反馈 + 嵌套 CV + 阴性结果如实报告",
    ], size=18)

    # ---------- 4 GWO / BGWO
    s = blank(prs)
    header(s, "03 方法基础", "从连续 GWO 到 Sigmoid 二值化", 4)
    rect(s, Inches(0.95), Inches(1.8), Inches(5.5), Inches(4.5), LIGHT)
    textbox(s, Inches(1.2), Inches(2.0), Inches(5.0), Inches(0.4), "连续 GWO", size=16, color=ACCENT, bold=True)
    textbox(s, Inches(1.2), Inches(2.5), Inches(5.0), Inches(2.2),
            "D = |C·X_p − X|\nA = 2a·r₁ − a,  C = 2·r₂\nX(t+1) = (X₁ + X₂ + X₃) / 3",
            size=17, color=INK, spacing=1.6)
    textbox(s, Inches(1.2), Inches(4.7), Inches(5.0), Inches(1.4),
            "|A| > 1 探索；|A| < 1 开发\na 是唯一的探索/开发开关",
            size=15, color=MUTED, spacing=1.5)
    rect(s, Inches(6.85), Inches(1.8), Inches(5.5), Inches(4.5), LIGHT)
    textbox(s, Inches(7.1), Inches(2.0), Inches(5.0), Inches(0.4), "Sigmoid 二值化（BGWO）", size=16, color=ACCENT, bold=True)
    textbox(s, Inches(7.1), Inches(2.5), Inches(5.0), Inches(2.2),
            "S(x) = 1 / (1 + e^(−x))\nX_bin[j] = 1  ⇔  rand < S(X[j])\n\nJ = α(1 − macroF1) + (1−α)|X|/d",
            size=17, color=INK, spacing=1.6)
    textbox(s, Inches(7.1), Inches(4.9), Inches(5.0), Inches(1.3),
            "α = 0.8，分类器 RBF-SVM\n比特串缓存：同一子集适应度确定，缓解评价噪声",
            size=14, color=MUTED, spacing=1.5)

    # ---------- 5 AD-BGWO 控制律
    s = blank(prs)
    header(s, "04 方法设计", "AD-BGWO：把多样性做成反馈信号", 5)
    rect(s, Inches(0.95), Inches(1.8), Inches(5.6), Inches(2.0), LIGHT)
    textbox(s, Inches(1.15), Inches(1.95), Inches(5.2), Inches(0.35), "① 多样性度量（决策层）", size=14, color=ACCENT, bold=True)
    textbox(s, Inches(1.15), Inches(2.35), Inches(5.2), Inches(1.2),
            "p_j(t)：第 j 个特征被选中的比例\nD(t) = (1/d)·Σ_j 4·p_j·(1 − p_j) ∈ [0,1]",
            size=15, color=INK, spacing=1.35)
    rect(s, Inches(0.95), Inches(4.05), Inches(5.6), Inches(2.25), LIGHT)
    textbox(s, Inches(1.15), Inches(4.2), Inches(5.2), Inches(0.35), "③ 参考轨迹", size=14, color=ACCENT, bold=True)
    textbox(s, Inches(1.15), Inches(4.6), Inches(5.2), Inches(1.5),
            "D_ref(t) = D_min + (D_0 − D_min)(1 − t/T)\nD_min = 0.05\n\n—— 这条设定后来成了失效的根源",
            size=15, color=INK, spacing=1.4)
    rect(s, Inches(6.95), Inches(1.8), Inches(5.4), Inches(4.5), RGBColor(0xEC, 0xF6, 0xF4))
    textbox(s, Inches(7.2), Inches(2.0), Inches(4.9), Inches(0.35), "② 反馈控制律", size=14, color=ACCENT, bold=True)
    textbox(s, Inches(7.2), Inches(2.45), Inches(4.9), Inches(1.5),
            "a_base = 2(1 − t/T)\na(t) = clip( a_base + η·(D_ref − D), 0, 2 )\nη = 1.0",
            size=17, color=INK, spacing=1.5)
    textbox(s, Inches(7.2), Inches(4.35), Inches(4.9), Inches(1.7),
            "直觉：多样性低于参考 → 加大 a 强化探索\n高于参考 → 减小 a 加快开发\n控制量截断在 [0,2]，有界不发散",
            size=14, color=MUTED, spacing=1.45)

    # ---------- 6 扰动 + 流程
    s = blank(prs)
    header(s, "04 方法设计", "停滞扰动与整体流程", 6)
    rect(s, Inches(0.95), Inches(1.8), Inches(5.2), Inches(4.4), LIGHT)
    textbox(s, Inches(1.15), Inches(1.98), Inches(4.8), Inches(0.35), "停滞扰动", size=15, color=ACCENT2, bold=True)
    textbox(s, Inches(1.15), Inches(2.4), Inches(4.8), Inches(3.4),
            "触发：连续 K = 5 代最优无改进\n\n对象：适应度最差的 30% 个体\n\n动作：每比特以 p = 0.10 翻转\n\n复位：连续分量重置为 ±3\n（与翻转后的比特一致）\n\n作用：反馈调“步长”，扰动改“位置”",
            size=15, color=INK, spacing=1.35)
    steps = [
        "初始化 N 个位置 X ~ U(−4,4)，Sigmoid 采样并评价",
        "计算 D(t) 与 D_ref(t)，得 a(t)",
        "三领导引导更新连续位置，重新采样比特串",
        "评价新子集，更新 α / β / δ",
        "满足停滞条件 → 执行比特翻转扰动",
        "记录最优适应度与多样性，进入下一代",
        "输出全局最优比特串作为特征子集",
    ]
    tb = s.shapes.add_textbox(Inches(6.6), Inches(1.82), Inches(5.85), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, st in enumerate(steps):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.35
        p.space_after = Pt(9)
        r = p.add_run()
        r.text = "%d  %s" % (i + 1, st)
        r.font.size = Pt(15)
        r.font.name = FONT
        r.font.color.rgb = INK
    textbox(s, Inches(6.6), Inches(6.1), Inches(5.85), Inches(0.5),
            "复杂度：约 (T+1)·N ≈ 620 次评价，与 BPSO / BACO 同预算",
            size=13, color=MUTED)

    # ---------- 7 实验设计
    s = blank(prs)
    header(s, "05 实验设计", "三数据集 · 五方法 · 嵌套交叉验证", 7)
    table(s, Inches(0.95), Inches(1.8), Inches(6.1),
          ["数据集", "样本", "特征", "类别"],
          [["Breast Cancer WDBC", "569", "30", "212 / 357"],
           ["Ionosphere", "351", "34", "126 / 225"],
           ["Sonar", "208", "60", "97 / 111"]],
          col_w=[Inches(2.5), Inches(1.1), Inches(1.1), Inches(1.4)], size=12, head_size=12)
    bullets(s, Inches(0.95), Inches(3.9), Inches(6.2), Inches(2.6), [
        "5 种方法：SVM 全特征 / BGWO / AD-BGWO / BPSO / BACO",
        "N = 20，T = 30，种子 {11, 23, 37}，适应度函数完全一致",
        "外层分层 5 折 × 3 重复，内层 3 折评价 → 每数据集 15 个配对样本",
    ], size=15, spacing=1.45)
    rect(s, Inches(7.4), Inches(1.8), Inches(5.0), Inches(4.6), LIGHT)
    textbox(s, Inches(7.65), Inches(1.98), Inches(4.5), Inches(0.35), "为什么用嵌套 CV", size=15, color=ACCENT, bold=True)
    textbox(s, Inches(7.65), Inches(2.4), Inches(4.5), Inches(3.7),
            "若在测试折上做特征选择，\n精度会被系统性高估。\n\n外层测试折不参与\n任何选择或调参，\n\n配对单位 = (repeat, fold)，\n同一划分上比较 5 种方法。\n\n统计：Wilcoxon 符号秩检验，\n双侧，α = 0.05，n = 15。",
            size=14, color=INK, spacing=1.4)

    # ---------- 8 主结果
    s = blank(prs)
    header(s, "06 结果", "主结果：压缩有效，改进不显著", 8)
    short = {"breast_cancer": "Breast", "ionosphere": "Iono", "sonar": "Sonar"}
    order = ["SVM", "BGWO", "AD-BGWO", "BPSO", "BACO"]
    trows = []
    for ds, name in short.items():
        for i, algo in enumerate(order):
            rec = next(r for r in rows if r["dataset"] == ds and r["algo"] == algo)
            trows.append([name if i == 0 else "", algo,
                          "%.4f" % float(rec["f1_mean"]),
                          "%.1f%%" % (100 * float(rec["ratio_mean"]))])
    table(s, Inches(0.95), Inches(1.75), Inches(4.6),
          ["", "方法", "Macro-F1", "特征%"], trows,
          col_w=[Inches(1.0), Inches(1.5), Inches(1.15), Inches(0.95)], size=11, head_size=11)
    picture_fit(s, FIG_DIR / "fig3_performance.png", Inches(5.8), Inches(1.7), Inches(7.0), Inches(3.1))
    bullets(s, Inches(5.85), Inches(4.95), Inches(6.9), Inches(2.0), [
        "AD−BGWO − BGWO：+0.0026 / −0.0033 / −0.0064，p = 0.55 / 0.98 / 0.48",
        "相对全特征 SVM 下降 1.5–3.2 个百分点，Iono / Sonar 上 p < 0.05",
        "BPSO 在 Ionosphere 最强（0.9240）：记忆机制优于三领导引导",
    ], size=13, spacing=1.4)

    # ---------- 9 机制诊断
    s = blank(prs)
    header(s, "06 结果", "轨迹诊断：反馈方向在后期反转", 9)
    picture_fit(s, FIG_DIR / "fig2_diversity.png", Inches(0.9), Inches(1.7), Inches(7.2), Inches(2.7))
    bullets(s, Inches(0.95), Inches(4.55), Inches(7.2), Inches(2.2), [
        "实际多样性在 0.5 附近形成平台（Sigmoid 采样的“地板”）",
        "D_ref 却线性收敛到 0.05 → 第 10 代起 D > D_ref",
        "反馈项转负 → a 被压到 0：13%–17% 的代数完全开发",
    ], size=14, spacing=1.45)
    rect(s, Inches(8.5), Inches(1.75), Inches(3.9), Inches(4.9), RGBColor(0xFD, 0xF2, 0xE7))
    textbox(s, Inches(8.75), Inches(2.0), Inches(3.4), Inches(0.4), "a(t) 诊断", size=15, color=ACCENT2, bold=True)
    textbox(s, Inches(8.75), Inches(2.5), Inches(3.4), Inches(3.8),
            "BGWO\n a(5) = 1.67\n a(29) = 0.07\n 截断为 0：0%\n\nAD-BGWO\n a(5) = 1.78 ~ 1.80\n a(29) = 0.00\n 截断为 0：13%–17%",
            size=14, color=INK, spacing=1.45)

    # ---------- 10 消融 + 敏感性
    s = blank(prs)
    header(s, "06 结果", "消融与参数敏感性：都在噪声带内", 10)
    picture_fit(s, FIG_DIR / "fig5_ablation.png", Inches(0.75), Inches(1.65), Inches(5.9), Inches(2.5))
    picture_fit(s, FIG_DIR / "fig6_sensitivity.png", Inches(6.85), Inches(1.65), Inches(5.9), Inches(2.5))
    textbox(s, Inches(0.95), Inches(4.2), Inches(5.6), Inches(0.3), "(a) 消融：A 基线 / B 多样性 / C 扰动 / D 完整", size=12, color=MUTED)
    textbox(s, Inches(7.05), Inches(4.2), Inches(5.6), Inches(0.3), "(b) 敏感性：η ∈ {0.5, 1, 2}，D_min ∈ {0.15, 0.05, 0.30}", size=12, color=MUTED)
    bullets(s, Inches(0.95), Inches(4.65), Inches(11.4), Inches(2.1), [
        "消融：三数据集上 |ΔF1| ≤ 0.018，p 全部 > 0.11；特征比例确有变化（18.7% vs 19.8%）",
        "敏感性：η 从 1 提到 2，Breast +0.0053（p = 0.28），Sonar −0.0006；响应不单调、数据集间符号相反",
        "结论：机制“动了”，但没有转化为可检出的收益 —— 靠调参救不回来",
    ], size=14, spacing=1.4)

    # ---------- 11 失效机理
    s = blank(prs)
    header(s, "07 讨论", "为什么没有收益：四条机理", 11)
    items = [
        ("参考轨迹与实际多样性失配", "D_ref 线性降到 0.05，实际平台 ≈ 0.5 → 后 2/3 迭代反馈为负、a 归零"),
        ("预算与规模让基线接近上限", "≈620 次评价内 BGWO 已收敛；小样本中低维数据上子集精度本就不敏感"),
        ("适应度地形平坦 + 二值化噪声", "同一连续位置在不同随机数下给出不同比特串，ΔJ 常 < 0.005，被 3 折内层误差淹没"),
        ("机制作用窗口过短", "正向增益只在前 5–8 代；扰动要连续 5 代停滞才触发，二者几乎不重叠"),
    ]
    y = Inches(1.75)
    for i, (t1, t2) in enumerate(items):
        rect(s, Inches(0.95), y, Inches(0.06), Inches(0.95), ACCENT if i % 2 == 0 else ACCENT2)
        textbox(s, Inches(1.2), y, Inches(5.2), Inches(0.4), "%d. %s" % (i + 1, t1), size=17, bold=True)
        textbox(s, Inches(1.2), y + Inches(0.42), Inches(11.2), Inches(0.5), t2, size=14, color=MUTED)
        y += Inches(1.25)
    textbox(s, Inches(0.95), Inches(6.85), Inches(11.5), Inches(0.4),
            "改进方向：用经验平台校准 D_min；参考轨迹改用多样性滑动平均；给 a 设下界 0.2；扰动条件改为“多样性低 + 停滞”",
            size=13, color=ACCENT)

    # ---------- 12 结论
    s = blank(prs)
    header(s, "08 结论", "结论与展望", 12)
    bullets(s, Inches(0.95), Inches(1.8), Inches(6.3), Inches(4.4), [
        "把多样性写成显式状态量，构造闭环反馈 + 停滞扰动（AD-BGWO）",
        "在嵌套 CV 下与 4 种基线配对比较：无统计显著收益",
        "轨迹诊断定位失效原因：参考轨迹形状与二值化平台失配",
        "方法论：以“可证伪”方式报告阴性结果，而非只报最优均值",
    ], size=16, spacing=1.5)
    rect(s, Inches(7.5), Inches(1.8), Inches(4.9), Inches(4.4), LIGHT)
    textbox(s, Inches(7.75), Inches(2.0), Inches(4.4), Inches(0.35), "后续工作", size=15, color=ACCENT, bold=True)
    textbox(s, Inches(7.75), Inches(2.45), Inches(4.4), Inches(3.5),
            "· 以经验平台校准 D_min\n\n· 参考轨迹改为滑动平均/分位数\n\n· 高维强冗余数据（基因表达、纹理）复现\n\n· 单目标 → 精度/稀疏性/稳定性多目标",
            size=14, color=INK, spacing=1.45)
    textbox(s, Inches(0.95), Inches(6.4), Inches(11.5), Inches(0.5),
            "分工：成员 A 算法与实验框架（50%）｜成员 B 数据、结果汇总、图表与论文（50%）",
            size=13, color=MUTED)

    out = ROOT / "期末大作业答辩.pptx"
    prs.save(out)
    print("已生成:", out, "页数:", len(prs.slides.__iter__.__self__._sldIdLst))


if __name__ == "__main__":
    build()
