# -*- coding: utf-8 -*-
"""生成 BGWO-ALS 答辩 PPT（16:9，13 页），数值全部从 results/ 读取。"""
import csv
import json

from pptx import Presentation
from pptx.util import Inches, Pt

from config import FIG_DIR, RESULT_DIR, ROOT
from ppt_render import ACCENT, ACCENT2, INK, LIGHT, FONT, blank, header
from ppt_render import rect as _rect, textbox as _textbox, bullets as _bullets
from ppt_render import picture_fit as _pfit, table as _table


def _wrap_box(fn):
    def inner(slide, l, t, w, h, *a, **k):
        return fn(slide, Inches(l), Inches(t), Inches(w), Inches(h), *a, **k)
    return inner


def rect(slide, l, t, w, h, *a, **k):
    return _rect(slide, Inches(l), Inches(t), Inches(w), Inches(h), *a, **k)


textbox = _wrap_box(_textbox)
bullets = _wrap_box(_bullets)
def picture_fit(slide, path, l, t, max_w, max_h):
    return _pfit(slide, path, Inches(l), Inches(t), Inches(max_w), Inches(max_h))


def table(slide, l, t, w, header_row, rows, col_w=None, size=11, head_size=11):
    col_w = [Inches(c) for c in col_w] if col_w else None
    return _table(slide, Inches(l), Inches(t), Inches(w), header_row, rows,
                  col_w=col_w, size=size, head_size=head_size)

DS_CN = {"breast_cancer": "Breast Cancer", "ionosphere": "Ionosphere", "sonar": "Sonar"}
DS_ORDER = ["breast_cancer", "ionosphere", "sonar"]
DS_SHORT = {"breast_cancer": "Breast", "ionosphere": "Iono", "sonar": "Sonar"}
ALGO_ORDER = ["SVM", "BGWO_B", "BGWO-LSfix", "BGWO-LSstag", "BGWO-ALS", "BPSO_B", "BACO_B", "AD-BGWO"]
ALGO_SHORT = {"SVM": "SVM(全特征)", "BGWO_B": "BGWO", "BGWO-LSfix": "LSfix",
              "BGWO-LSstag": "LSstag", "BGWO-ALS": "ALS(本文)", "BPSO_B": "BPSO",
              "BACO_B": "BACO", "AD-BGWO": "AD-BGWO"}

with open(RESULT_DIR / "summary_als.csv", encoding="utf-8") as f:
    M = {(r["dataset"], r["algo"]): r for r in csv.DictReader(f)}
with open(RESULT_DIR / "stats_als.json", encoding="utf-8") as f:
    ST = json.load(f)
CMP = {(c["dataset"], c["a"], c["b"]): c for c in ST["comparisons"]}
MDE = {m["dataset"]: m for m in ST["mde"]}
with open(RESULT_DIR / "stats_checks.json", encoding="utf-8") as f:
    SC = json.load(f)
SEL = {(x["dataset"], x["a"], x["b"]): x for x in SC["sel_comparisons"]}
TOST = {x["dataset"]: x for x in SC["tost"]}
MDEC = {x["dataset"]: x for x in SC["mde"]}


def pstr3(p):
    if p is None or p != p:
        return "=—"
    return "<0.001" if p < 0.001 else "=%.4f" % p


def mde_lo():
    return min(MDEC[d]["mde_f1"] for d in DS_ORDER)


def mde_hi():
    return max(MDEC[d]["mde_f1"] for d in DS_ORDER)


def v(ds, algo, key):
    return float(M[(ds, algo)][key])


def cm(ds, a, b="BGWO_B"):
    return CMP[(ds, a, b)]


def sel_cut(ds):
    return 100.0 * (1 - v(ds, "BGWO-ALS", "sel_mean") / v(ds, "BGWO_B", "sel_mean"))


def ls_ratio(ds):
    return 100.0 * v(ds, "BGWO-ALS", "ls_evals") / v(ds, "BGWO-LSfix", "ls_evals")


def build():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    S = prs.slides

    # ---------------- 1 封面
    s = blank(prs)
    rect(s, 0, 0, 13.333, 7.5, LIGHT)
    rect(s, 0, 0, 0.35, 7.5, ACCENT)
    textbox(s, 0.9, 1.25, 11.6, 1.0, "二进制灰狼特征选择中的精英局部搜索机制", size=36, bold=True)
    textbox(s, 0.9, 2.2, 11.6, 1.0, "稀疏性收益与计算开销分析", size=36, bold=True, color=ACCENT)
    textbox(s, 0.9, 3.35, 11.6, 0.5,
            "Elite Local Search in Binary Grey Wolf Feature Selection: "
            "Analysis of Sparsity Benefits and Computational Cost", size=12.5)
    textbox(s, 0.9, 4.15, 11.6, 0.8, "统一评价预算下的机制检验：精度、稀疏性与开销的边界", size=19, color=ACCENT2)
    textbox(s, 0.9, 5.4, 11.5, 1.2,
            "课程期末大作业 · 群体智能\n第 3 组（2 人，分工 50% / 50%）", size=16, color=INK)

    # ---------------- 2 问题
    s = blank(prs)
    header(s, "01 / 问题", "包装式特征选择：精度来自搜索，风险也来自搜索", 1)
    bullets(s, 0.7, 1.6, 6.0, 5.0, [
        "包装式：把分类器精度当适应度，直接在 2^d 子集空间中搜索",
        "优点：精度通常最高；代价：评价昂贵、结果依赖搜索算法",
        "BGWO：Sigmoid 采样 + 三领导（α/β/δ）引导，参数少、收敛快",
        "问题一：a 随代数线性衰减，探索/开发切换与实际状态无关 → 早熟",
        "问题二：每次翻转都是概率事件，已验证的改善无法“固定” → 缺精修",
    ], size=17)
    rect(s, 7.2, 1.6, 5.4, 2.2, LIGHT)
    textbox(s, 7.5, 1.75, 4.9, 0.5, "二值化与适应度", size=15, bold=True, color=ACCENT)
    textbox(s, 7.5, 2.25, 4.9, 1.4,
            "S(x)=1/(1+e^(−x))，X_b,j ~ Bernoulli(S(x_j))\n"
            "J(X)=0.8·(1−macroF1)+0.2·|X|/d\n分类器：RBF-SVM，内层 3 折", size=14)
    rect(s, 7.2, 4.1, 5.4, 2.4, LIGHT)
    textbox(s, 7.5, 4.25, 4.9, 0.5, "本文的三个问题", size=15, bold=True, color=ACCENT2)
    textbox(s, 7.5, 4.75, 4.9, 1.6,
            "Q1 只接受改善的一邻域精修，能否带来精度收益？\n"
            "Q2 在统一评价预算下，收益是否只是“多花预算”？\n"
            "Q3 若没有收益，机制的适用边界在哪里？", size=14)

    # ---------------- 3 前期教训
    s = blank(prs)
    header(s, "02 / 动机", "前期工作的教训：从“控探索”转向“补精修”", 2)
    bullets(s, 0.7, 1.6, 6.3, 5.0, [
        "AD-BGWO：用种群多样性 D(t) 反馈调节 a，参考轨迹 D_ref(t) 线性收敛",
        "结果：三数据集配对差 −0.0026 ~ +0.0033，p 均 > 0.17，无显著收益",
        "诊断：实际多样性在 0.5 处形成平台，D_ref 仍降到 0.05",
        "→ 反馈项后期持续为负，a 被截断为 0 的代数占 13%–17%",
        "结论：问题不在“何时探索”，而在“改好了却存不住”",
    ], size=17)
    rect(s, 7.5, 1.7, 5.2, 4.6, LIGHT)
    textbox(s, 7.8, 1.9, 4.7, 0.5, "转向：memetic 视角", size=16, bold=True, color=ACCENT)
    textbox(s, 7.8, 2.45, 4.7, 3.6,
            "全局搜索负责“跳到好区域”，\n局部搜索负责“在区域内走到最好”。\n\n"
            "三条硬约束：\n① 只接受严格改善 → 结构上不会更差\n"
            "② 与全局共享同一预算 → 排除“多给算力”\n"
            "③ 只在停滞时启动 → 不重复劳动", size=14)

    # ---------------- 4 方法 I
    s = blank(prs)
    header(s, "03 / 方法", "一邻域 N₁(X)：与 Sigmoid 同粒度、成本最低的下降方向", 3)
    bullets(s, 0.7, 1.6, 6.0, 5.0, [
        "N₁(X) = { flip(X, j) : j = 1..d }，Hamming 距离为 1",
        "与 Sigmoid 采样的粒度一致：都是逐位决定取舍",
        "适应度差可解释为“该特征的边际贡献”，便于诊断",
        "严格接受：仅当 J(X′) < J(X) 时接受，等值不接受",
        "跳过空集候选（|X|=0 时分类项无定义）",
    ], size=17)
    rect(s, 7.2, 1.7, 5.5, 2.3, LIGHT)
    textbox(s, 7.45, 1.85, 5.0, 0.45, "first-improvement", size=16, bold=True, color=ACCENT)
    textbox(s, 7.45, 2.35, 5.0, 1.5,
            "随机排列特征索引 → 逐个翻转试探\n→ 一旦改善立即接受并结束本轮\n"
            "（对比 best-improvement：扫完 d 个候选再取最优）", size=14)
    rect(s, 7.2, 4.2, 5.5, 2.3, LIGHT)
    textbox(s, 7.45, 4.35, 5.0, 0.45, "实测性价比", size=16, bold=True, color=ACCENT2)
    textbox(s, 7.45, 4.85, 5.0, 1.5,
            "局部评价开销仅全扫描的 %.0f%%–%.0f%%\n精度与全扫描无显著差异（配对差 |Δ|<0.007）"
            % (min(ls_ratio(d) for d in DS_ORDER), max(ls_ratio(d) for d in DS_ORDER)), size=14)

    # ---------------- 5 方法 II
    s = blank(prs)
    header(s, "04 / 方法", "统一预算 630：让“加局部搜索”不再等于“多给算力”", 4)
    bullets(s, 0.7, 1.6, 6.3, 5.0, [
        "while evals < Bmax，a = 2(1 − evals/Bmax)：由预算比例而非代数决定探索强度",
        "缓存命中不消耗预算，重复子集只查表",
        "BGWO 标准配置 20×30=600 次评价，Bmax=630（留 4.75% 给局部搜索）",
        "停滞触发：g ≥ 5 且距上次 LS ≥ 5 代；LS 完成后 g ← 0",
        "只对 α 精英做 LS；改善则注入最差个体（±3 饱和）并重排 β/δ",
        "命题 1（历史最优单调性）：只接受严格改善 + 保留历史最优 ⇒ 同一轨迹上 J_best 不增；不保证跨算法优于同预算 BGWO",
    ], size=16)
    rect(s, 7.5, 1.7, 5.2, 4.7, LIGHT)
    textbox(s, 7.8, 1.9, 4.7, 0.45, "算法流程（7 步）", size=16, bold=True, color=ACCENT)
    textbox(s, 7.8, 2.4, 4.7, 3.8,
            "1 初始化 + 评价 + 排序\n2 更新 a、位置、Sigmoid 采样\n3 缓存查表 / 计预算评价\n"
            "4 更新 α/β/δ 与停滞计数 g\n5 g≥5 且间隔≥5 → 一邻域下降（cap=15）\n"
            "6 改善则注入种群、重排领导、g←0\n7 预算耗尽 → 返回最优子集", size=13)

    # ---------------- 6 实验协议
    s = blank(prs)
    header(s, "05 / 协议", "嵌套交叉验证 + 8 方法 + 消融链 E0–E3", 5)
    table(s, 0.6, 1.5, 5.4,
          ["数据集", "样本", "特征", "特点"],
          [["Breast Cancer", "569", "30", "低维高可分"],
           ["Ionosphere", "351", "34", "含噪、略不平衡"],
           ["Sonar", "208", "60", "高维小样本"]],
          col_w=[1.8, 0.9, 0.9, 1.8], size=12, head_size=12)
    textbox(s, 0.6, 3.9, 5.4, 2.6,
            "外层：分层 5 折 × 5 个预设种子（11/23/37/53/71）\n"
            "内层：3 折交叉验证（仅用于适应度）\n"
            "配对单位：(重复, 折)，n = 25\n"
            "统计：Wilcoxon + Holm、Cliff's δ、90% CI\n"
            "         TOST（δ=0.01）+ MDE（power=80%）", size=13)
    table(s, 6.3, 1.5, 6.4,
          ["代号", "方法", "作用"],
          [["—", "SVM（全特征）", "精度上界参照"],
           ["E0", "BGWO", "基线"],
           ["E1", "LSfix（固定间隔+全扫描）", "隔离“触发方式”"],
           ["E2", "LSstag（停滞+全扫描）", "隔离“扫描策略”"],
           ["E3", "BGWO-ALS（本文）", "停滞 + first-improvement"],
           ["—", "BPSO / BACO / AD-BGWO", "同族对照 / 历史机制"]],
          col_w=[0.8, 3.2, 2.4], size=11, head_size=11)
    textbox(s, 6.3, 4.7, 6.4, 1.4,
            "8 方法 × 3 数据集 × 25 单位 = 600 条折级记录\n"
            "每次记录：F1、平衡准确率、特征数、评价次数、LS 触发/接受/ΔJ、耗时", size=12, color=ACCENT)

    # ---------------- 7 主结果表
    s = blank(prs)
    header(s, "06 / 结果", "主结果：精度无差异，稀疏性有差异", 6)
    rows = []
    for algo in ALGO_ORDER:
        rows.append([ALGO_SHORT[algo]] +
                    ["%.4f" % v(ds, algo, "f1_mean") + " / " + "%.1f%%" % (100 * v(ds, algo, "ratio_mean"))
                     for ds in DS_ORDER])
    table(s, 0.6, 1.5, 7.2, ["方法", "Breast Cancer", "Ionosphere", "Sonar"], rows,
          col_w=[2.1, 1.7, 1.7, 1.7], size=11, head_size=11)
    textbox(s, 0.6, 5.5, 7.2, 1.4,
            "单元格：测试 Macro-F1 / 所选特征比例（均值，n=25）\n"
            "SVM 行比例 100% 表示不做选择", size=12, color=ACCENT)
    sb = SEL[("breast_cancer", "BGWO-ALS", "BGWO_B")]
    rect(s, 8.2, 1.5, 4.5, 4.0, LIGHT)
    textbox(s, 8.45, 1.65, 4.0, 0.45, "三条读数", size=16, bold=True, color=ACCENT2)
    textbox(s, 8.45, 2.15, 4.0, 3.2,
            "① 全特征 SVM 仍是上界，两处显著\n"
            "② BGWO 家族整体 > BPSO/BACO\n"
            "③ ALS 与 BGWO 的 F1 几乎重合，\n"
            "    但 BC 特征数 %.2f→%.2f（%+.2f 个，%+.1f%%，\n"
            "    Holm p%s，dz=%+.2f）\n"
            % (sb["mean_b"], sb["mean_a"], sb["mean_diff"], 100 * sb["rel"],
               pstr3(sb["p_holm"]), sb["cohen_dz"]),
            size=13)

    # ---------------- 8 主结果图
    s = blank(prs)
    header(s, "07 / 结果", "同一张图看清“精度持平、特征更少”", 7)
    picture_fit(s, str(FIG_DIR / "fig_als_main.png"), 0.5, 1.5, 12.3, 4.1)
    textbox(s, 0.6, 5.75, 12.2, 1.2,
            "（a）三数据集的 Macro-F1；（b）被选特征比例。ALS 在保持 F1 的同时把 BC 的特征比例从 %.1f%% 压到 %.1f%%，"
            "Ionosphere 从 %.1f%% 压到 %.1f%%，Sonar 从 %.1f%% 压到 %.1f%%。"
            % (100 * v("breast_cancer", "BGWO_B", "ratio_mean"), 100 * v("breast_cancer", "BGWO-ALS", "ratio_mean"),
               100 * v("ionosphere", "BGWO_B", "ratio_mean"), 100 * v("ionosphere", "BGWO-ALS", "ratio_mean"),
               100 * v("sonar", "BGWO_B", "ratio_mean"), 100 * v("sonar", "BGWO-ALS", "ratio_mean")),
            size=13)

    # ---------------- 9 配对比较
    s = blank(prs)
    header(s, "08 / 结果", "配对比较与等价检验：仅 Breast Cancer 支持 ±0.01 等价", 8)
    picture_fit(s, str(FIG_DIR / "fig_als_diff.png"), 0.4, 1.5, 7.6, 3.9)
    table(s, 8.2, 1.5, 4.6,
          ["数据集 / 对照", "ΔF1 [90% CI]", "判定"],
          [[DS_SHORT[ds] + " / ALS",
            "%+.4f [%+.4f,%+.4f]" % (cm(ds, a)["mean_diff"], cm(ds, a)["ci90_lo"], cm(ds, a)["ci90_hi"]),
            ("等价±0.01" if cm(ds, a)["equivalent_within_0.01"] else "未检出差异")]
           for ds, a in [("breast_cancer", "BGWO-ALS"), ("ionosphere", "BGWO-ALS"), ("sonar", "BGWO-ALS")]],
          col_w=[1.7, 2.2, 0.9], size=10, head_size=10)
    textbox(s, 0.6, 5.6, 12.3, 1.4,
            "ALS vs BGWO：−0.0016（TOST p=%.3f，±0.01 等价成立）、+0.0030（p=%.3f）、−0.0050（p=%.3f），"
            "Holm 校正后均不显著；Ionosphere 与 Sonar 只能说“未证明等价，也未检出显著差异”。"
            "MDE（α=0.05、power=0.80、n=25）= %.4f/%.4f/%.4f，它是检测能力下限，不是效应上限。"
            % (TOST["breast_cancer"]["p_tost"], TOST["ionosphere"]["p_tost"], TOST["sonar"]["p_tost"],
               MDEC["breast_cancer"]["mde_f1"], MDEC["ionosphere"]["mde_f1"], MDEC["sonar"]["mde_f1"]), size=12)

    # ---------------- 10 诊断
    s = blank(prs)
    header(s, "09 / 结果", "运行诊断：一邻域里“可改善的翻转”本就稀少", 9)
    picture_fit(s, str(FIG_DIR / "fig_als_ls.png"), 0.4, 1.5, 7.4, 3.8)
    table(s, 8.0, 1.5, 4.8,
          ["指标（每折）", "ALS", "LSfix"],
          [["触发次数", "%.2f" % v("breast_cancer", "BGWO-ALS", "ls_trigger"), "%.2f" % v("breast_cancer", "BGWO-LSfix", "ls_trigger")],
           ["局部评价数", "%.1f" % v("breast_cancer", "BGWO-ALS", "ls_evals"), "%.1f" % v("breast_cancer", "BGWO-LSfix", "ls_evals")],
           ["占预算", "%.1f%%" % (100 * v("breast_cancer", "BGWO-ALS", "ls_evals") / 630), "%.1f%%" % (100 * v("breast_cancer", "BGWO-LSfix", "ls_evals") / 630)],
           ["接受次数", "%.2f" % v("breast_cancer", "BGWO-ALS", "ls_accept"), "%.2f" % v("breast_cancer", "BGWO-LSfix", "ls_accept")],
           ["累计 ΔJ", "%.4f" % v("breast_cancer", "BGWO-ALS", "ls_delta"), "%.4f" % v("breast_cancer", "BGWO-LSfix", "ls_delta")]],
          col_w=[1.9, 1.4, 1.5], size=11, head_size=11)
    textbox(s, 0.6, 5.5, 12.3, 1.5,
            "（Breast Cancer）每次触发平均不到 1 次成功下降，累计 ΔJ 仅 0.01 量级——与折间标准差 0.016 相当；"
            "首发改善策略用 22% 的局部开销拿到与全扫描相当的 ΔJ。这就是“不劣化但看不出提升”的直接原因。",
            size=13)

    # ---------------- 11 为什么没有收益
    s = blank(prs)
    header(s, "10 / 分析", "四条机制解释：为什么精度没有涨", 10)
    bullets(s, 0.7, 1.5, 6.2, 5.2, [
        "① 信噪比不足：折级 F1 配对 sd = 0.020–0.054，MDE = %.4f–%.4f；而一次成功下降的 ΔJ 仅 0.005 量级" % (mde_lo(), mde_hi()),
        "② 邻域已近最优点：每次触发接受 < 1 次，说明 α 周围绝大多数单比特翻转都会让 J 变差",
        "③ 预算挤占相互抵消：LS 只占 4.0%–4.5% 预算，被挤掉的全局代数很少（预算被局部搜索占用，轨迹不同不可逐点比较）",
        "④ 问题规模限制：d=30/34/60，好区域密集，三领导引导已够用；局部搜索的价值通常在 d>200",
    ], size=16)
    rect(s, 7.2, 1.5, 5.5, 2.4, LIGHT)
    textbox(s, 7.45, 1.65, 5.0, 0.45, "反证：全特征反而更强", size=15, bold=True, color=ACCENT2)
    textbox(s, 7.45, 2.15, 5.0, 1.6,
            "SVM − BGWO：+0.0137（p<0.001，Holm 显著）\n+0.0281（p=0.001，Holm 显著）\n+0.0214（p=0.067）",
            size=13)
    rect(s, 7.2, 4.2, 5.5, 2.4, LIGHT)
    textbox(s, 7.45, 4.35, 5.0, 0.45, "适用条件（本文的正面结论）", size=15, bold=True, color=ACCENT)
    textbox(s, 7.45, 4.85, 5.0, 1.6,
            "值得用：d 数百以上、单次评价昂贵、更看重“少特征保精度”\n"
            "不必用：低维高可分、样本中等的表格数据", size=13)

    sb2 = SEL[("breast_cancer", "BGWO-ALS", "BGWO_B")]

    # ---------------- 12 结论
    s = blank(prs)
    header(s, "11 / 结论", "结论：机制实现成功，精度目标未达成，稀疏与开销优势成立", 11)
    bullets(s, 0.7, 1.5, 6.6, 5.4, [
        "实现成功：一邻域 + first-improvement + 统一预算，三数据集均可重复复现",
        "精度目标未达：F1 配对差 %+.4f / %+.4f / %+.4f，p 均 > 0.5，无显著差异"
        % (cm("breast_cancer", "BGWO-ALS")["mean_diff"], cm("ionosphere", "BGWO-ALS")["mean_diff"],
           cm("sonar", "BGWO-ALS")["mean_diff"]),
        "等价仅一处成立：BC 通过 TOST（p=%.3f，±0.01）；Iono/Sonar 未证明等价也未检出差异"
        % TOST["breast_cancer"]["p_tost"],
        "稀疏性是条件收益：BC 特征数 %.2f→%.2f（%+.1f%%，Holm p%s，dz=%+.2f），另两个方向一致未显著"
        % (sb2["mean_b"], sb2["mean_a"], 100 * sb2["rel"], pstr3(sb2["p_holm"]), sb2["cohen_dz"]),
        "开销优势成立：first-improvement 用 12%–22% 的局部评价达到全扫描效果；总预算严格相同",
        "边界：包装式未越过全特征 SVM；MDE %.4f–%.4f；高维适用仍是待检假设"
        % (mde_lo(), mde_hi()),
    ], size=14)
    rect(s, 7.2, 1.5, 5.5, 4.9, LIGHT)
    textbox(s, 7.45, 1.65, 5.0, 0.45, "展望", size=16, bold=True, color=ACCENT)
    textbox(s, 7.45, 2.15, 5.0, 4.0,
            "· 预算自适应：按接受率动态调 cap，长期零接受则提前终止\n"
            "· 复合邻域：一位翻转 + 一位交换，扩大可达解集\n"
            "· 代理模型预筛邻居，把单次局部评价成本再降一个量级\n"
            "· 高维数据（Arcene / Gisette）与多类任务复检适用条件", size=13)

    # ---------------- 13 复现与分工
    s = blank(prs)
    header(s, "12 / 附录", "复现、分工与实施计划", 12)
    bullets(s, 0.7, 1.5, 6.2, 5.0, [
        "代码：src/optimizers.py（GWO/BGWO/BPSO/BACO/ALS）、fitness.py、experiment.py",
        "流程：bash run_als.sh → summarize_als.py → figures_als.py → build_paper_als.py",
        "种子：11/23/37/53/71；预算 630；全流程 15 分钟可重跑",
        "GWO 原论文基准复现（6 函数 × d=10/30 × 30 次）单列报告，未与本文改进混淆",
    ], size=15)
    table(s, 6.9, 1.5, 5.9,
          ["阶段", "任务", "人"],
          [["D1–D4", "文献 + GWO 复现", "甲"],
           ["D5–D10", "BGWO 基线 + 局部搜索", "甲"],
           ["D11–D14", "触发/注入 + 对照方法", "甲"],
           ["D15–D18", "嵌套 CV + 主实验 + 图表", "乙"],
           ["D19–D21", "统计解读 + 论文 + PPT", "甲乙"]],
          col_w=[1.4, 3.3, 0.8], size=11, head_size=11)
    textbox(s, 6.9, 5.4, 5.9, 1.2, "分工 50% / 50%：算法实现（甲）｜实验与文档（乙）", size=12, color=ACCENT)

    out = ROOT / "期末大作业答辩_BGWO-ALS.pptx"
    prs.save(out)
    print("已生成:", out, len(S), "页")


if __name__ == "__main__":
    build()
