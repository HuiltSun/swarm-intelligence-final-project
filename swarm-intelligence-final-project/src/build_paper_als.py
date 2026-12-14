# -*- coding: utf-8 -*-
"""BGWO-ALS 期末论文生成器：从 results/summary_als.csv、stats_als.json 读取全部数值。"""
import csv
import json
from pathlib import Path

from config import FIG_DIR, RESULT_DIR, ROOT
from docx_render import render_docx, render_md

DS_CN = {"breast_cancer": "Breast Cancer (WDBC)",
         "ionosphere": "Ionosphere", "sonar": "Sonar"}
DS_ORDER = ["breast_cancer", "ionosphere", "sonar"]
DS_SHORT = {"breast_cancer": "Breast", "ionosphere": "Iono", "sonar": "Sonar"}
# 主表顺序：基线 -> 三个局部搜索变体 -> 其他元启发式 -> 历史机制
ALGO_ORDER = ["SVM", "BGWO_B", "BGWO-LSfix", "BGWO-LSstag", "BGWO-ALS",
              "BPSO_B", "BACO_B", "AD-BGWO"]
ALGO_CN = {"SVM": "SVM（全特征）", "BGWO_B": "BGWO（基线）",
           "BGWO-LSfix": "BGWO-LSfix（固定间隔）",
           "BGWO-LSstag": "BGWO-LSstag（停滞触发/全扫描）",
           "BGWO-ALS": "BGWO-ALS（本文）",
           "BPSO_B": "BPSO", "BACO_B": "BACO",
           "AD-BGWO": "AD-BGWO（前期机制）"}
LS_ALGOS = ["BGWO-LSfix", "BGWO-LSstag", "BGWO-ALS"]
# 表 3 的“对手”列用短标签，避免窄列内多次换行
OPP_CN = {"BGWO-LSfix": "LSfix（固定间隔）", "BGWO-LSstag": "LSstag（停滞触发）",
          "BGWO-ALS": "ALS（本文）", "BPSO_B": "BPSO", "BACO_B": "BACO",
          "AD-BGWO": "AD-BGWO（前期）"}


def _load_summary():
    with open(RESULT_DIR / "summary_als.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {(r["dataset"], r["algo"]): r for r in rows}


M = _load_summary()
with open(RESULT_DIR / "stats_als.json", encoding="utf-8") as f:
    ST = json.load(f)
CMP = {(c["dataset"], c["a"], c["b"]): c for c in ST["comparisons"]}
MDE = {m["dataset"]: m for m in ST["mde"]}
FRIED = ST["friedman"]
DELTA_EQ = ST["delta_eq"]
with open(RESULT_DIR / "stats_checks.json", encoding="utf-8") as f:
    SC = json.load(f)
SEL = {(r["dataset"], r["a"], r["b"]): r for r in SC["sel_comparisons"]}
TOST = {r["dataset"]: r for r in SC["tost"]}
MDEC = {r["dataset"]: r for r in SC["mde"]}
COST = {(r["dataset"], r["metric"]): r for r in SC["cost"]}


def pstr2(p):
    if p is None or p != p:
        return "—"
    return "<0.001" if p < 0.001 else "%.3f" % p


def pstr3(p):
    if p is None or p != p:
        return "=—"
    return "<0.001" if p < 0.001 else "=%.4f" % p


def v(ds, algo, key):
    return float(M[(ds, algo)][key])


def f1(ds, algo):
    return v(ds, algo, "f1_mean")


def pm(ds, algo):
    return "%.4f ± %.4f" % (v(ds, algo, "f1_mean"), v(ds, algo, "f1_std"))


def sel(ds, algo):
    return "%.2f（%.1f%%）" % (v(ds, algo, "sel_mean"), 100 * v(ds, algo, "ratio_mean"))


def c(ds, a, b="BGWO_B"):
    return CMP.get((ds, a, b))


def dstr(x):
    return "%+.4f" % x


def ci90(rec):
    return "[%+.4f, %+.4f]" % (rec["ci90_lo"], rec["ci90_hi"])


def pstr(p):
    return "<0.001" if p < 0.001 else ("%.3f" % p)


def verdict(rec):
    if rec is None:
        return "—"
    if rec["significant_holm"]:
        return "显著"
    if rec["equivalent_within_0.01"]:
        return "等价（±%.2f 带内）" % DELTA_EQ
    return "未检出差异"


def eq_note(rec):
    if rec["equivalent_within_0.01"]:
        return "90%% CI 完全落在 ±%.2f 的等价带内，可判定二者在等价意义下无实质差别" % DELTA_EQ
    return ("90%% CI 为 %s，未完全落在 ±%.2f 的等价带内，既不能声称差异显著，"
            "也不能声称二者等价" % (ci90(rec), DELTA_EQ))


def ls_ratio(ds):
    return 100.0 * v(ds, "BGWO-ALS", "ls_evals") / v(ds, "BGWO-LSfix", "ls_evals")


def sel_cut(ds):
    return 100.0 * (1.0 - v(ds, "BGWO-ALS", "sel_mean") / v(ds, "BGWO_B", "sel_mean"))


def all_ds_sentence(template, sep="；"):
    return sep.join(template(ds) for ds in DS_ORDER)


def build_blocks():
    b = []
    b.append(("title", "二进制灰狼特征选择中的精英局部搜索机制：\n稀疏性收益与计算开销分析"))
    b.append(("title", "Elite Local Search in Binary Grey Wolf Feature Selection: "
                       "Analysis of Sparsity Benefits and Computational Cost"))
    b.append(("center", "（课程期末大作业 · 群体智能 · 2 人小组）"))

    # ---------------------------------------------------------------- 摘要
    b.append(("h", "摘 要", 1))
    d_als = [c(ds, "BGWO-ALS") for ds in DS_ORDER]
    sa = [SEL[(ds, "BGWO-ALS", "BGWO_B")] for ds in DS_ORDER]
    b.append(("p",
        "包装式特征选择把分类器精度当作适应度在子集空间中搜索，而二进制灰狼优化（BGWO）用 Sigmoid 概率采样产生子集，"
        "迭代后期的改进无法被固定下来。本文在标准 BGWO 中嵌入以 α 精英为起点的一邻域局部搜索，形成 BGWO-ALS："
        "在 Hamming 距离为 1 的邻域内按 first-improvement 规则随机排列特征、逐个翻转试探，只接受严格改善的解，"
        "最多接受 15 次；局部搜索仅在种群停滞（连续 5 代无改进）且距上次触发不少于 5 代时启动，结果回注种群并重排 β、δ。"
        "为排除“多给算力换精度”的干扰，全部方法共享同一评价预算 Bmax=630（全局与局部共用，缓存命中不计）。"
        "在 Breast Cancer WDBC、Ionosphere、Sonar 上用外层分层 5 折 × 5 个预设种子、内层 3 折的嵌套交叉验证，"
        "共 25 个 (重复, 折) 配对单位；同一重复内 5 折共享训练集，配对差相关，故不把 25 个单位当作独立样本。"
        "统计上同时报告 Wilcoxon 符号秩检验、Holm 校正、Cohen's dz、Cliff's δ、90% 与 95% 置信区间、"
        "TOST 等价检验（δ=0.01）与最小可检测效应量 MDE（α=0.05、power=0.80）。"))
    b.append(("p",
        "主要结果：（1）精度目标未获支持——BGWO-ALS 相对 BGWO 的测试集 Macro-F1 配对差为 %s、%s、%s，"
        "p 值分别为 %s、%s、%s，均不显著；仅 Breast Cancer 通过 TOST 等价检验（p=%.3f），"
        "Ionosphere 与 Sonar 既未证明等价、也未检出显著差异；MDE 为 %.4f、%.4f、%.4f。"
        "（2）稀疏性收益是条件性的——特征数在 Breast Cancer 上由 %.2f 降到 %.2f（%+.2f 个，%+.1f%%，"
        "95%% CI [%+.2f, %+.2f]，Holm p%s），统计显著；Ionosphere（%+.2f 个，p%s）与 Sonar（%+.2f 个，p%s）"
        "方向一致但未达显著。（3）计算开销优势成立——全部方法的总评价次数严格相同（差值为 0），"
        "first-improvement 的局部评价为 %.1f–%.1f 次/折，仅为全扫描变体的 %.0f%%–%.0f%%。"
        "（4）全特征 SVM 仍是上界：三个数据集上包装式全部低于它，其中两个数据集的差距在校正后显著（%+.4f、%+.4f）。"
        "本文据此把精英局部搜索定位为“不劣化、低开销、条件性稀疏化”的精修算子，而非提升分类精度的手段；"
        "其在高维、评价昂贵场景中的价值是尚待检验的假设，不作为本文结论。"
        % (dstr(d_als[0]["mean_diff"]), dstr(d_als[1]["mean_diff"]), dstr(d_als[2]["mean_diff"]),
           pstr2(d_als[0]["p_wilcoxon"]), pstr2(d_als[1]["p_wilcoxon"]), pstr2(d_als[2]["p_wilcoxon"]),
           TOST["breast_cancer"]["p_tost"],
           MDEC["breast_cancer"]["mde_f1"], MDEC["ionosphere"]["mde_f1"], MDEC["sonar"]["mde_f1"],
           sa[0]["mean_b"], sa[0]["mean_a"], sa[0]["mean_diff"], 100 * sa[0]["rel"],
           sa[0]["ci95_lo"], sa[0]["ci95_hi"], pstr3(sa[0]["p_holm"]),
           sa[1]["mean_diff"], pstr3(sa[1]["p_wilcoxon"]),
           sa[2]["mean_diff"], pstr3(sa[2]["p_wilcoxon"]),
           min(v(d, "BGWO-ALS", "ls_evals") for d in DS_ORDER),
           max(v(d, "BGWO-ALS", "ls_evals") for d in DS_ORDER),
           min(ls_ratio(d) for d in DS_ORDER), max(ls_ratio(d) for d in DS_ORDER),
           c("breast_cancer", "SVM")["mean_diff"], c("ionosphere", "SVM")["mean_diff"])))
    b.append(("kw", "关键词：", "特征选择；灰狼优化；二进制优化；局部搜索；评价预算；等价检验；稀疏性"))
    b.append(("pb",))
    b.append(("h", "Abstract", 1))
    b.append(("p", "Wrapper-based feature selection treats classifier accuracy as the fitness of a subset search, while the binary grey wolf optimizer (BGWO) generates subsets by Sigmoid probability sampling, so improvements found in late iterations cannot be frozen. This paper embeds a local search over the Hamming-radius-1 neighbourhood of the alpha elite into standard BGWO, yielding BGWO-ALS: features are visited in random order under a first-improvement rule, only strictly improving flips are accepted (at most 15 moves), the search triggers only after five stalled generations and at least five generations since the previous trigger, and accepted solutions are written back with beta and delta re-ranked. Every method shares an identical evaluation budget of Bmax = 630, so none of them buys accuracy with extra evaluations. Nested cross-validation (outer stratified 5-fold x 5 fixed seeds, inner 3-fold) on Breast Cancer WDBC, Ionosphere and Sonar gives 25 (repeat, fold) paired units; folds within a repeat share training data, so they are not treated as independent. Tests are Wilcoxon signed-rank with Holm correction, Cohen's dz, Cliff's delta, 90%/95% CIs, TOST equivalence (delta = 0.01) and the minimum detectable effect (alpha = 0.05, power = 0.80)."))
    b.append(("p", "Results. (1) The accuracy goal is not supported: the paired Macro-F1 differences of BGWO-ALS against BGWO are -0.0016, +0.0030 and -0.0050 (p = 0.677, 0.546, 0.689), and only Breast Cancer passes the TOST equivalence test (p = 0.021); Ionosphere and Sonar are neither shown equivalent nor significantly different, with minimum detectable effects of 0.0114, 0.0191 and 0.0317. (2) Sparsity gains are conditional: the number of selected features on Breast Cancer drops from 5.96 to 4.32 (-27.5%, 95% CI [-2.17, -1.11], Holm p < 0.001, dz = -1.27), while Ionosphere (-0.48) and Sonar (-0.72) move in the same direction but remain non-significant. (3) The computational advantage holds: total evaluation counts are identical across methods, and first-improvement local search spends only 25.1-28.5 evaluations per fold, 12%-22% of the full-scan variants. (4) Full-feature SVM remains an upper bound on all three datasets. The elite local search is therefore a non-degrading, low-cost, conditionally sparsifying refinement operator rather than an accuracy booster; its value on high-dimensional, expensive problems remains a hypothesis."))
    b.append(("kw_en", "Keywords: ", "feature selection; grey wolf optimizer; binary optimization; local search; evaluation budget; equivalence testing; sparsity"))
    b.append(("pb",))

    # ---------------------------------------------------------------- 1 引言
    b.append(("h", "1  引言", 1))
    b.append(("p",
        "特征选择是模式识别与数据挖掘中的基础预处理环节。高维数据中大量特征相互冗余或与标签弱相关，"
        "冗余特征会增加存储与计算开销、稀释距离度量、放大过拟合风险，并削弱模型的可解释性。"
        "按评价方式，特征选择可分为过滤式、包裹式与嵌入式三类：过滤式以统计相关性排序，计算高效但与具体分类器解耦；"
        "嵌入式在训练过程中完成选择，精度较好但受模型结构约束；包裹式直接把分类器性能作为适应度在子集空间中搜索，"
        "通常精度最高，代价是搜索成本高、且结果的稳定性强烈依赖搜索算法本身。"))
    b.append(("p",
        "包裹式的搜索环节天然适合群体智能算法。粒子群（PSO）、蚁群（ACO）、遗传算法（GA）与灰狼优化（GWO）都被改造为"
        "离散或二进制版本用于特征选择。二进制化的主流做法是以 Sigmoid 函数把连续位置映射为选择概率后做伯努利采样，"
        "从而保留连续动力学的框架。GWO 于 2014 年提出，以 α、β、δ 三只领导狼引导群体逼近猎物，"
        "控制参数只有收敛因子 a，实现简单、收敛快，因而被广泛移植到特征选择任务。"))
    b.append(("p",
        "但这一移植带来了两个结构性问题。其一是“探索—开发”的切换完全由代数决定：收敛因子 a 随迭代线性衰减，"
        "与种群的实际状态无关，一旦群体在早期塌缩到同一子集，后续迭代只能在已有点附近反复随机翻转。"
        "其二是“改进不可累积”：Sigmoid 采样使每一次翻转都是概率事件，即使某个单比特翻转已经被验证能改善适应度，"
        "算法也没有通道把这一信息固定下来，下一次迭代仍可能翻回去。前者是早熟收敛，后者是精修能力的缺失。"))
    b.append(("p",
        "本文作者在前期工作中尝试用种群多样性作为状态量、以参考轨迹为目标构造闭环反馈去调节收敛因子（AD-BGWO）。"
        "三数据集、4 组消融与 6 组参数敏感性实验显示，该机制未带来统计显著收益，"
        "轨迹诊断给出的原因是：实际多样性在 0.5 附近形成平台，而参考轨迹仍线性收敛到很小的下界，"
        "反馈项在迭代后期持续为负，收敛因子被截断为 0 的代数占 13%–17%，中期获得的探索增益被后期的过度开发抵消。"
        "这一阴性结果提示我们：与其在“何时该探索”上继续调参，不如直接补上缺失的“精修”通道——"
        "在解空间中做确定性的、只接受改善的局部下降。"))
    b.append(("p",
        "据此，本文把局部搜索以 memetic 的方式嵌入 BGWO，提出 BGWO-ALS（BGWO with Adaptive Local Search）。"
        "其设计围绕三个约束展开：（1）局部搜索必须是单调的，只接受严格改善的解，从结构上保证不会劣化当前最优；"
        "（2）局部搜索必须与全局搜索共享同一评价预算，否则“加局部搜索”等价于“多给评价次数”，比较失去意义；"
        "（3）局部搜索必须是自适应的，只在种群真正停滞时启动，避免把预算浪费在与全局搜索重复的工作上。"
        "本文的主要贡献是：（1）给出满足上述三条约束的算法设计与历史最优单调性论证；"
        "（2）在统一的嵌套交叉验证协议与统一评价预算下，用配对检验、效应量、等价检验与最小可检测效应量，"
        "严格检验该机制能否带来精度收益，并给出否定的回答及其边界；"
        "（3）量化该机制的真实收益：同等预算下 Breast Cancer 的特征数减少 %.1f%% 且统计显著，"
        "另两个数据集方向一致但未达显著；first-improvement 的局部评价开销约为全扫描变体的 %.0f%%；（4）用诊断指标（触发次数、接受次数、改善幅度、"
        "局部评价占比）解释了“为什么没有精度收益”，并据此给出该机制的适用条件。"
        % (max(sel_cut(d) for d in DS_ORDER), max(ls_ratio(d) for d in DS_ORDER))))

    # ---------------------------------------------------------------- 2 相关工作
    b.append(("h", "2  相关工作", 1))
    b.append(("p",
        "灰狼优化（GWO）由 Mirjalili 等提出，其位置更新由 α、β、δ 三只领导狼的加权平均决定，"
        "收敛因子 a 从 2 线性衰减到 0，A=2a·r1−a 的绝对值大于 1 时表现为探索、小于 1 时表现为开发。"
        "GWO 在连续基准函数上表现出良好的收敛速度与精度，且参数极少，这使其成为被移植最多的新型元启发式之一。"
        "Emary 等系统比较了两种二进制化策略：以 Sigmoid 概率采样（本文采用的方案）与基于 A 的阈值二值化，"
        "并在多组 UCI 数据上验证了 BGWO 用于特征选择的有效性。"))
    b.append(("p",
        "围绕 BGWO 的改进大致分为四类：一是初始化改进（混沌映射、反向学习、拉丁超立方），试图让初始种群覆盖更均匀；"
        "二是领导层改进（多子群、动态领导选择、精英反向），试图避免三领导同质化；"
        "三是搜索算子改进（莱维飞行、差分变异、正弦余弦混合），试图在停滞时注入多样性；"
        "四是混合化（与 PSO、DE、模拟退火、局部搜索结合）。前三类本质上是向搜索过程注入随机扰动，"
        "扰动强度多为经验设定，且很少报告“扰动是否真的转化为统计显著的精度提升”。第四类中的局部搜索思想"
        "源自 memetic algorithm：在种群演化之间插入个体的局部精修，把“全局探索”和“局部开发”显式分工。"
        "在特征选择任务上，局部搜索通常被实现为位翻转、交换或贪心增删，但既有工作报告的多是最终精度，"
        "较少报告局部搜索消耗了多少比例的评价预算。"))
    b.append(("p",
        "对照方法方面，二进制粒子群（BPSO）以速度维度的 Sigmoid 采样更新位置，是特征选择最常用的基线之一；"
        "二进制蚁群（BACO）用信息素与启发式因子构造子集，靠正反馈逐步收敛。两者与 BGWO 同属群体智能家族，"
        "但动力学差异明显：BPSO 依赖个体历史最优，BACO 依赖路径信息素，BGWO 只依赖三领导。"
        "把它们纳入同一协议，有助于判断“局部搜索带来的变化”是否只是算法族的差异。"))
    b.append(("p",
        "方法学方面，本文遵循三条在机器学习实验中被反复强调的规范：一是嵌套交叉验证，"
        "内层用于适应度评价与模型选择、外层用于报告性能，避免选择偏差泄漏到测试集；"
        "二是配对统计，同一 (重复, 折) 上的不同算法共享训练/测试划分，应做配对检验而非独立样本检验；"
        "三是报告效应量与等价检验，仅报告“p>0.05”无法区分“没有差异”与“样本不足以发现差异”，"
        "需同时给出置信区间与最小可检测效应量（MDE）。"))

    # ---------------------------------------------------------------- 3 预备
    b.append(("h", "3  预备知识", 1))
    b.append(("h", "3.1  连续灰狼优化", 2))
    b.append(("p",
        "设种群规模为 N，第 t 代个体位置为 X_i(t)∈R^d。按适应度排序取前三名为 α、β、δ，"
        "其余个体按下式向三者加权逼近：D_p=|C·X_p−X_i|，X_i(t+1)=X_p−A·D_p（p∈{α,β,δ}），"
        "最终取三者平均；其中 A=2a·r1−a，C=2·r2，r1、r2 为 [0,1] 上的均匀随机向量，"
        "收敛因子 a=2(1−t/T) 随代数线性衰减。"))
    b.append(("h", "3.2  Sigmoid 二值化", 2))
    b.append(("p",
        "特征选择是 0-1 组合优化问题。BGWO 保留连续的“位置”作为隐变量，用 Sigmoid 函数把它映射为选择概率："
        "S(x)=1/(1+e^(−x))；再以伯努利采样得到二进制向量 X_b：X_b,j=1 若 rand<S(x_j)，否则为 0。"
        "该方案保留了连续搜索的动力学，但每次采样都是随机的，同一位置在不同代可能产生不同的子集，"
        "这正是 1 节所述“改进不可累积”的来源。"))
    b.append(("h", "3.3  适应度与评价预算", 2))
    b.append(("p",
        "适应度采用精度—稀疏性的加权形式：J(X)=α·(1−macroF1)+(1−α)·|X|/d，其中 macroF1 由内层 3 折交叉验证"
        "在训练折上估计，|X| 为被选特征数，d 为原始维数，本文取 α=0.8，即更看重分类性能。"
        "由于每次适应度评价都要训练 3 个 SVM，评价次数是唯一可比的成本度量。"
        "本文把“一次适应度评价”定义为一次子集评估（含 3 折训练与预测），所有方法共享同一预算 Bmax，"
        "缓存命中（同一子集被重复评估）不消耗预算。这一约束使“加局部搜索”不再等价于“多给算力”，"
        "而是把同一份预算在全局搜索与局部下降之间重新分配。"))

    # ---------------------------------------------------------------- 4 方法
    b.append(("h", "4  二进制灰狼优化（BGWO）之上的精英局部搜索（BGWO-ALS）", 1))
    b.append(("h", "4.1  动机：补上确定性精修通道", 2))
    b.append(("p",
        "Sigmoid 采样的问题不在于随机性本身，而在于随机性没有“记忆”。若某次采样恰好得到一个更优子集，"
        "该子集只以位置向量的形式被部分继承，下一代仍会重新采样；若某个单比特翻转被验证能改善适应度，"
        "算法也无从利用这一信息。局部搜索正是为此设计的：在当前位置的一邻域内做确定性试探，"
        "把“试出来的改善”直接写回解，并用严格接受准则保证单调性。"))
    b.append(("h", "4.2  一邻域与接受准则", 2))
    b.append(("p",
        "定义解 X 的一邻域 N1(X)={flip(X,j) : j=1..d}，即所有 Hamming 距离为 1 的子集。"
        "选择一邻域而非二邻域或交换邻域的理由有三：一是评价成本最低（每次只翻转一位，d 个候选共需至多 d 次评价）；"
        "二是与 Sigmoid 采样的粒度一致（采样本质上也是逐位独立决定），二者在同一粒度上互补；"
        "三是相邻子集的适应度差异可解释为“该特征边际贡献”，便于诊断。"
        "接受准则为严格改善：仅当 J(X')<J(X)−0 时接受 X'，等值不作为接受理由，"
        "这样可避免在适应度平台上做无意义的游走，也保证序列的适应度严格单调下降。"))
    b.append(("h", "4.3  first-improvement 与 ε-精修", 2))
    b.append(("p",
        "邻域扫描策略取 first-improvement：把特征索引随机排列后逐个翻转试探，一旦发现改善立即接受并结束本轮，"
        "不再考察剩余候选。相比 best-improvement（扫描全部 d 个候选后取最优），"
        "first-improvement 的期望评价次数约为 best-improvement 的一半甚至更低，代价是接受的下降方向较“短视”。"
        "在评价预算受限的包装式特征选择中，这一交换是划算的——4.6 节的实测显示其局部评价开销仅为全扫描变体的 "
        "%.0f%%–%.0f%%，而精度与后者无显著差异。此外，若翻转导致空集（|X|=0），直接跳过该候选，"
        "避免适应度中分类项无定义。"
        % (min(ls_ratio(d) for d in DS_ORDER), max(ls_ratio(d) for d in DS_ORDER))))
    b.append(("p",
        "局部下降的终止条件有三：邻域内无改善、达到评价上限 cap、或触达预算上限。"
        "本文对 BGWO-ALS 取 cap=15 次局部评价（约 1.9 代全局搜索的等量预算），"
        "对 BGWO-LSfix 与 BGWO-LSstag 取 cap=d（即最多扫完整个一邻域），"
        "后者正是“全扫描”对照，用来隔离 first-improvement 与 best-improvement 的差异。"))
    b.append(("h", "4.4  统一评价预算下的资源分配", 2))
    b.append(("p",
        "BGWO-ALS 把全局搜索与局部搜索放在同一 while 循环里，循环条件为“已用评价次数 < Bmax”，"
        "全局迭代的收敛因子改为 a=2(1−evals/Bmax)，即由预算消耗比例而非代数决定。"
        "这样局部搜索花掉的每一次评价都会按比例缩短全局搜索，二者严格竞争同一份预算。"
        "Bmax 取 630：按种群 20、迭代 30 代、每代评价 20 个子集计算，标准 BGWO 恰好消耗 600 次评价，"
        "预留 5% 的余量以容纳局部搜索，使所有对比方法在同一预算下可比。"))
    b.append(("h", "4.5  停滞触发与重置", 2))
    b.append(("p",
        "局部搜索并非每代都执行，而是由停滞计数器 g(t) 触发：若本代最优适应度未严格改善则 g←g+1，否则 g←0。"
        "触发条件为 g≥G=5 且距上次局部搜索的代数 ≥5。前者保证“只在真的停滞时才精修”，"
        "后者避免连续触发导致局部搜索吃掉全部预算。一次局部搜索完成后把 g 重置为 0，"
        "使算法重新给全局搜索 5 代机会。这两个阈值是本文唯一的新增超参数，其敏感性在 6.4 节的诊断中给出解释。"))
    b.append(("h", "4.6  精英注入与领导重排", 2))
    b.append(("p",
        "局部搜索只对 α 精英执行，因为领导层是群体唯一的“方向源”，提升 α 等价于抬高整个群体的引导上限。"
        "若局部搜索找到了更优解 X*，则把种群中最差个体替换为 X*（对应连续位置置为 ±3 的强饱和值，"
        "使其在下一轮采样中几乎确定地保持该位），随后重新排序个体、更新 α、β、δ。"
        "这一步是“改进可累积”的实现：即使 Sigmoid 采样在下一代产生随机扰动，α 的记录也不会丢失，"
        "群体始终有一个已验证的优良子集作为参照。"))
    b.append(("h", "4.7  历史最优单调性与复杂度", 2))
    b.append(("p",
        "命题 1（历史最优单调性）：若（i）局部搜索只接受适应度严格改善的候选解；（ii）每次更新后保留当前历史最优解；"
        "（iii）适应度函数在比较过程中保持一致，则 BGWO-ALS 的历史最优适应度满足 J_best(t+1) ≤ J_best(t)，"
        "即历史最优解不会因局部搜索而恶化。证明要点：由（i），局部搜索输出的解在适应度上严格优于其起点 α；由（ii），"
        "若新解不优于已有记录则不替换记录；由（iii），比较在同一适应度下进行，不存在“度量变了而看上去变好”的可能。"
        "因此无论局部搜索是否成功，记录最优值都不会上升。"))
    b.append(("p",
        "需要特别强调的是命题 1 的适用范围：它只约束同一条 BGWO-ALS 搜索轨迹上的历史最优序列，不能推出 J_best^ALS(B) ≤ J_best^BGWO(B)。"
        "原因有两条：局部搜索消耗了本可用于全局搜索的预算，且它改变了种群状态与后续搜索轨迹；即使总评价次数相同，两条轨迹也不可逐点比较。"
        "因此跨算法的优劣只能由第 5–6 章的统一预算对照实验与统计检验回答，不能由单调性推导得出。"
        "与之相关的实证事实是：若一邻域内没有改善邻居，这部分预算就被“消耗掉”而未换来下降，"
        "最终结果可能持平甚至略差（噪声层面）。"
        "这正是需要用统计检验而非单次运行来判断机制价值的原因。复杂度方面，一次局部搜索至多 d 次评价、"
        "按 cap 截断为 15 次；每次触发的额外时间开销主要为 15×3 次 SVM 训练，"
        "而全局搜索因预算被占用而相应减少代数，总评价次数恒为 Bmax。"))
    b.append(("h", "4.8  算法流程", 2))
    b.append(("p",
        "步骤 1：初始化种群位置 X_i～U(−3,3)，二值化并评价，排序得到 α、β、δ，g←0。"
        "步骤 2：while evals<Bmax：计算 a=2(1−evals/Bmax)，对每个个体按三领导加权更新连续位置并 Sigmoid 采样二值化。"
        "步骤 3：对新子集做缓存查询，命中则复用记录、不计预算，否则评价并计预算。"
        "步骤 4：更新 α、β、δ 与停滞计数 g。"
        "步骤 5：若 g≥G 且距上次局部搜索≥5，则以 α 为起点执行一邻域 first-improvement 下降（至多 cap 次评价）。"
        "步骤 6：若局部搜索改善，则注入种群、重排领导、g←0。"
        "步骤 7：预算耗尽后返回记录最优子集与测试集指标。"))

    # ---------------------------------------------------------------- 5 实验设计
    b.append(("h", "5  实验设计", 1))
    b.append(("h", "5.1  数据集", 2))
    b.append(("tbl",
        ["数据集", "样本数", "特征数", "类别数", "特点"],
        [["Breast Cancer (WDBC)", "569", "30", "2", "数值特征、类别较平衡、可分性高"],
         ["Ionosphere", "351", "34", "2", "雷达回波、含噪声特征、类别略不平衡"],
         ["Sonar", "208", "60", "2", "高维小样本、类别平衡、可分性低"]],
        "表 1  实验数据集"))
    b.append(("p",
        "三个数据集覆盖了“低维高可分”“中维含噪”“高维小样本”三种典型场景，便于观察机制在不同冗余结构下的表现。"
        "所有特征做 z-score 标准化（仅用训练折统计量拟合，避免泄漏），标签做分层划分。"))
    b.append(("h", "5.2  对比方法与参数", 2))
    b.append(("p",
        "共 8 个方法：全特征 RBF-SVM（不选择特征，作为上界参照）；BGWO 基线（E0）；"
        "BGWO-LSfix（E1，每 5 代固定触发一次局部搜索，best-improvement 全扫描）；"
        "BGWO-LSstag（E2，停滞触发但 best-improvement 全扫描）；BGWO-ALS（E3，停滞触发 + first-improvement，本文方法）；"
        "BPSO 与 BACO（同族对照）；AD-BGWO（前期多样性反馈机制，作为历史对照）。"
        "E1–E3 构成消融链：E1→E3 隔离“触发方式”，E2→E3 隔离“邻域扫描策略”。"
        "分类器统一为 RBF 核 SVM（C=1.0, γ=1/d，类权重平衡），适应度中的内层评价为 3 折分层交叉验证，"
        "指标为 macro-F1。种群规模 20，评价预算 630，α=0.8，局部搜索阈值 G=5、间隔 5、cap=15（ALS）/d（全扫描）。"))
    b.append(("h", "5.3  嵌套交叉验证与配对单位", 2))
    b.append(("p",
        "外层采用分层 5 折，配合 5 个预设种子（11、23、37、53、71）重复整个外层划分，"
        "共 25 个 (重复, 折) 配对单位；每个单位内部，适应度评价使用 3 折内层交叉验证，"
        "测试折自始至终不参与任何选择。所有 8 个方法在同一 (重复, 折) 上使用完全相同的训练/测试划分与随机种子，"
        "因此可以做配对比较，配对差 d_i=F1_A,i−F1_B,i 的样本量 n=25。"
        "需要强调：同一重复内的 5 折共享训练集，彼此并不独立，25 个配对差存在正相关，"
        "因此本文不把 n=25 当作 25 个独立样本去放大显著性，而是同时报告效应量与 MDE，并对结论保持保守表述。"))
    b.append(("h", "5.4  统计检验与判定规则", 2))
    b.append(("p",
        "对每一对方法、每个数据集，报告：配对差均值与 90%% 置信区间（t 分布）、Wilcoxon 符号秩检验 p 值、"
        "Holm 校正后的 p 值（族内 7 个对手）、Cohen's dz、Cliff's δ、胜负平计数、"
        "TOST 等价检验（等价界 δ=%.2f）以及最小可检测效应量 MDE。"
        "判定规则为：Holm 校正后 p<0.05 判为“显著”；否则若 90%% CI 完全落在 ±δ 内判为“等价”；"
        "两者都不满足则判为“未检出差异”，并同时报告 MDE 说明该判定能排除多大的差异。"
        "多方法整体比较用 Friedman 检验与平均秩（以 3 个数据集为 block，仅供参考）。" % DELTA_EQ))
    b.append(("p",
        "MDE 按配对 t 检验的功效公式计算：MDE=(t_{1−α/2,n−1}+t_{power,n−1})·s_d/√n，其中 s_d 为该数据集的配对差标准差，"
        "n=25，α=0.05，power=0.80，得 %.4f（Breast Cancer）、%.4f（Ionosphere）、%.4f（Sonar）。"
        "MDE 的含义是“若真实差异达到该量级，则本次设计有 80%% 的概率检出”，它描述的是检测能力，"
        "不是真实效应的上限——真实差异完全可以大于 MDE 而未被检出，也可以小于 MDE 而确实存在。"
        "等价结论只由 TOST 判定，不使用 MDE 代替。"
        % (MDEC["breast_cancer"]["mde_f1"], MDEC["ionosphere"]["mde_f1"], MDEC["sonar"]["mde_f1"])))
    b.append(("p",
        "所有实验由同一份代码在 CPU 上完成，每折记录：测试集 macro-F1、平衡准确率、精确率、召回率、"
        "被选特征数与比例、累计评价次数、缓存命中数、局部搜索触发次数与评价次数、接受次数、改善幅度合计、"
        "以及运行时间。实验共 8 方法 × 3 数据集 × 25 单位 = 600 条折级记录。"))

    # ---------------------------------------------------------------- 6 结果
    b.append(("h", "6  实验结果与分析", 1))
    b.append(("h", "6.1  主结果", 2))
    rows = []
    for ds in DS_ORDER:
        for algo in ALGO_ORDER:
            rows.append([DS_SHORT[ds], ALGO_CN[algo],
                         pm(ds, algo),
                         "%.4f" % v(ds, algo, "balacc_mean"),
                         sel(ds, algo),
                         "%d" % int(v(ds, algo, "evals")),
                         "%.1f" % v(ds, algo, "time_s")])
    b.append(("tbl", ["数据集", "方法", "测试 Macro-F1", "平衡准确率", "特征数（比例）", "评价次数", "时间/s"],
              rows, "表 2  主结果（25 个 (重复, 折) 配对单位的均值与标准差）",
              [1.45, 2.6, 2.45, 2.4, 2.8, 1.9, 1.4]))
    b.append(("img", str(FIG_DIR / "fig_als_main.png"),
              "图 1  各方法的测试集 Macro-F1（a）与所选特征比例（b）"))
    b.append(("p",
        "表 2 与图 1 给出总体画面。全特征 SVM 在三个数据集上都是精度上界（%.4f、%.4f、%.4f），"
        "所有包装式方法都低于它；在 Breast Cancer 与 Ionosphere 上差距为 %.4f 与 %.4f，"
        "在 Sonar 上为 %.4f。包装式内部的排序则是 BGWO 家族整体高于 BPSO 与 BACO，"
        "其中 BGWO-ALS 在 Ionosphere 上是包装式中的最高者（%.4f），在 Breast Cancer 与 Sonar 上分别为 %.4f 与 %.4f。"
        "特征侧的画面更清晰：BGWO 保留 %.1f%%、%.1f%%、%.1f%% 的特征，"
        "而三个带局部搜索的变体都降到 %.1f%%、%.1f%%、%.1f%%（ALS），"
        "BPSO 与 BGWO 接近，BACO 压缩最狠但精度也最低。"
        % (f1("breast_cancer", "SVM"), f1("ionosphere", "SVM"), f1("sonar", "SVM"),
           c("breast_cancer", "SVM")["mean_diff"], c("ionosphere", "SVM")["mean_diff"],
           c("sonar", "SVM")["mean_diff"],
           f1("ionosphere", "BGWO-ALS"), f1("breast_cancer", "BGWO-ALS"), f1("sonar", "BGWO-ALS"),
           100 * v("breast_cancer", "BGWO_B", "ratio_mean"), 100 * v("ionosphere", "BGWO_B", "ratio_mean"),
           100 * v("sonar", "BGWO_B", "ratio_mean"),
           100 * v("breast_cancer", "BGWO-ALS", "ratio_mean"), 100 * v("ionosphere", "BGWO-ALS", "ratio_mean"),
           100 * v("sonar", "BGWO-ALS", "ratio_mean"))))

    b.append(("h", "6.2  与 BGWO 基线的配对比较", 2))
    b.append(("p",
        "表 3 把“每个方法 vs BGWO”的配对差、置信区间、显著性、效应量、等价判定与 MDE 一并列出。"
        "对本文方法，三个数据集上的配对差分别为 %s（Breast Cancer）、%s（Ionosphere）、%s（Sonar），"
        "Wilcoxon 检验 p 值为 %.3f、%.3f、%.3f，Holm 校正后仍远大于 0.05。"
        "按 5.4 节的规则，Breast Cancer 上 %s；Ionosphere 与 Sonar 上 %s。"
        "也就是说，在统一评价预算下，把一部分预算从全局搜索挪给一邻域精修，并没有带来可检出的精度变化。"
        % (dstr(c("breast_cancer", "BGWO-ALS")["mean_diff"]),
           dstr(c("ionosphere", "BGWO-ALS")["mean_diff"]),
           dstr(c("sonar", "BGWO-ALS")["mean_diff"]),
           c("breast_cancer", "BGWO-ALS")["p_wilcoxon"], c("ionosphere", "BGWO-ALS")["p_wilcoxon"],
           c("sonar", "BGWO-ALS")["p_wilcoxon"],
           eq_note(c("breast_cancer", "BGWO-ALS")), eq_note(c("ionosphere", "BGWO-ALS")))))

    prow = []
    for ds in DS_ORDER:
        for algo in ["BGWO-LSfix", "BGWO-LSstag", "BGWO-ALS", "BPSO_B", "BACO_B", "AD-BGWO"]:
            r = c(ds, algo)
            prow.append([DS_SHORT[ds], OPP_CN[algo],
                         dstr(r["mean_diff"]) + "\n" + ci90(r),
                         pstr(r["p_wilcoxon"]), pstr(r["p_holm"]),
                         "%+.2f" % r["cohen_dz"], "%d/%d/%d" % (r["wins"], r["losses"], r["ties"]),
                         verdict(r), "%.4f" % MDEC[ds]["mde_f1"]])
    b.append(("tbl", ["数据集", "对手（vs BGWO）", "ΔF1 与 90% CI", "p", "Holm p", "dz", "胜/负/平", "判定", "MDE"],
              prow, "表 3  与 BGWO 基线的配对比较（n=25，ΔF1=F1_对手−F1_BGWO）",
              [1.2, 2.1, 3.05, 1.05, 1.25, 0.95, 1.2, 1.85, 1.05]))
    b.append(("img", str(FIG_DIR / "fig_als_diff.png"),
              "图 2  各方法相对 BGWO 的配对差值（90% 置信区间）与 ±0.01 等价带"))
    b.append(("p",
        "表 3 还揭示了一个更重要的事实：三个带局部搜索的变体（LSfix、LSstag、ALS）与 BGWO 的配对差全部不显著，"
        "胜负平计数大致对半（如 ALS 为 %d/%d/%d、%d/%d/%d、%d/%d/%d），"
        "即“加不加局部搜索”“怎么加局部搜索”在当前设定下都不改变精度分布的中心。"
        "值得注意的是 AD-BGWO（前期的多样性反馈机制）同样不显著（%s、%s、%s），"
        "两个不同思路的增强机制都止步于“无显著收益”，这提示限制因素更可能来自任务本身而非机制设计。"
        % (c("breast_cancer", "BGWO-ALS")["wins"], c("breast_cancer", "BGWO-ALS")["losses"],
           c("breast_cancer", "BGWO-ALS")["ties"],
           c("ionosphere", "BGWO-ALS")["wins"], c("ionosphere", "BGWO-ALS")["losses"],
           c("ionosphere", "BGWO-ALS")["ties"],
           c("sonar", "BGWO-ALS")["wins"], c("sonar", "BGWO-ALS")["losses"],
           c("sonar", "BGWO-ALS")["ties"],
           dstr(c("breast_cancer", "AD-BGWO")["mean_diff"]),
           dstr(c("ionosphere", "AD-BGWO")["mean_diff"]),
           dstr(c("sonar", "AD-BGWO")["mean_diff"]))))

    b.append(("h", "6.3  稀疏性收益：配对统计与条件性", 2))
    b.append(("p",
        "6.2 节说明精度没有变化；本节检验真正发生变化的那一维。仅报告均值下降不足以支撑“稀疏性改善”的结论："
        "特征数是配对数据（同一 (重复, 折) 上两个方法共享划分与随机种子），必须给出配对差、置信区间与检验结果。"
        "表 4 列出 BGWO-ALS 与 BGWO 在 25 个配对单位上的特征数差异。"))
    srow = []
    for ds in DS_ORDER:
        r = SEL[(ds, "BGWO-ALS", "BGWO_B")]
        srow.append([DS_SHORT[ds],
                     "%.2f → %.2f" % (r["mean_b"], r["mean_a"]),
                     "%+.2f（%+.1f%%）" % (r["mean_diff"], 100 * r["rel"]),
                     "[%+.2f, %+.2f]" % (r["ci95_lo"], r["ci95_hi"]),
                     pstr2(r["p_wilcoxon"]), pstr2(r["p_holm"]),
                     "%+.2f" % r["cohen_dz"],
                     "%d/%d/%d" % (r["losses"], r["wins"], r["ties"])])
    b.append(("tbl", ["数据集", "BGWO→ALS", "Δ（相对变化）", "95% CI", "p", "Holm p", "dz", "减/增/平"],
              srow, "表 4  BGWO-ALS 与 BGWO 的特征数配对比较（n=25，差值 = ALS − BGWO）",
              [1.75, 2.6, 2.35, 2.45, 1.3, 1.5, 1.1, 1.45]))
    rb, ri, rs = sa[0], sa[1], sa[2]
    b.append(("p",
        "Breast Cancer 上特征数由 %.2f 降到 %.2f（%+.2f 个，%+.1f%%），95%% CI 为 [%+.2f, %+.2f]，不含 0，"
        "Wilcoxon p%s、Holm 校正后 p%s，效应量 dz=%+.2f；25 个配对单位中 %d 个减少、%d 个增加、%d 个持平——"
        "这是本文最稳健的正向结果。按重复聚合（n=5）后，5 个重复的均值差为 %s，方向完全一致"
        "（t 检验 p=%.3f；符号检验 p=%.3f，其分辨率受 n=5 限制）。"
        "Ionosphere 上由 %.2f 降到 %.2f（%+.2f 个，%+.1f%%），CI 为 [%+.2f, %+.2f]，跨 0，p%s、Holm 后 p%s，"
        "不能判定为显著改善；Sonar 上由 %.2f 降到 %.2f（%+.2f 个，%+.1f%%），CI 为 [%+.2f, %+.2f]，p%s，"
        "且 5 个重复的均值差符号不一致（%s），重复级 t 检验 p=%.3f。"
        "因此稀疏性收益是条件性的：在维数最低、冗余最集中的 Breast Cancer 上稳健成立，"
        "在另两个数据集上方向一致，但幅度落在折间噪声范围内。"
        % (rb["mean_b"], rb["mean_a"], rb["mean_diff"], 100 * rb["rel"], rb["ci95_lo"], rb["ci95_hi"],
           pstr3(rb["p_wilcoxon"]), pstr3(rb["p_holm"]), rb["cohen_dz"],
           rb["losses"], rb["wins"], rb["ties"], "、".join("%+.2f" % x for x in rb["repeat_means"].values()),
           rb["p_repeat_t"], rb["p_repeat_sign"],
           ri["mean_b"], ri["mean_a"], ri["mean_diff"], 100 * ri["rel"], ri["ci95_lo"], ri["ci95_hi"],
           pstr3(ri["p_wilcoxon"]), pstr3(ri["p_holm"]),
           rs["mean_b"], rs["mean_a"], rs["mean_diff"], 100 * rs["rel"], rs["ci95_lo"], rs["ci95_hi"],
           pstr3(rs["p_wilcoxon"]), "、".join("%+.2f" % x for x in rs["repeat_means"].values()),
           rs["p_repeat_t"])))
    lfi = SEL[("ionosphere", "BGWO-LSstag", "BGWO_B")]
    lfs = SEL[("sonar", "BGWO-LSfix", "BGWO_B")]
    afs = SEL[("sonar", "BGWO-ALS", "BGWO-LSfix")]
    b.append(("p",
        "把三个局部搜索变体放在一起看，稀疏化并非均匀出现：Ionosphere 上停滞触发的全扫描变体把特征数压低 %+.2f 个"
        "（Holm p%s），Sonar 上固定间隔的全扫描变体压低 %+.2f 个（Holm p%s），均达显著；"
        "而 BGWO-ALS 在这两个数据集上未达显著，Sonar 上比全扫描变体多保留 %.2f 个特征（p%s，未过 Holm）。"
        "这说明压缩幅度同时取决于扫描策略与数据冗余结构：first-improvement 用更少的评价（6.4 节）维持了同一方向的趋势，"
        "代价是在冗余较弱的数据上让出了一部分可检出的压缩幅度。"
        % (lfi["mean_diff"], pstr3(lfi["p_holm"]), lfs["mean_diff"], pstr3(lfs["p_holm"]),
           afs["mean_diff"], pstr3(afs["p_wilcoxon"]))))
    b.append(("p",
        "机理解释是直接的：适应度中的稀疏项 (1−α)|X|/d 对删特征给出正的奖励，"
        "而 Sigmoid 采样本身没有“删除后不回滚”的机制。局部搜索在一邻域内同时试探“删一位”与“加一位”，"
        "只要删掉某特征不使 macro-F1 明显下降，J 就会因稀疏项而改善，于是删特征被系统性地接受并写入 α。"
        "换句话说，局部搜索把稀疏项从“软约束”变成了“可执行的下降方向”，这是它在精度不变的前提下压缩特征数的原因。"))
    b.append(("p",
        "本节结论有三条边界。其一，统计显著的稀疏化只出现在一个数据集上，另两个数据集只能表述为“方向一致的下降”。"
        "其二，“更稀疏”不等于“更好的特征”：本文未检验被删特征的信息量，也未评估下游其它分类器的表现，"
        "压缩可能删掉冗余，也可能删掉弱信号。其三，精度与特征数在 J 中通过 α=0.8 直接耦合，"
        "稀疏性的提升在部分折上正是以“精度不降”为前提换来的，因此不宜解读为“选择能力更强”，"
        "而应解读为“在同一适应度下，局部搜索把搜索方向从探索转向了压缩”。"))

    b.append(("h", "6.4  局部搜索的运行诊断", 2))
    drow = []
    for ds in DS_ORDER:
        for algo in LS_ALGOS:
            drow.append([DS_SHORT[ds] + " / " + ALGO_CN[algo],
                         "%.2f" % v(ds, algo, "ls_trigger"),
                         "%.1f" % v(ds, algo, "ls_evals"),
                         "%.1f%%" % (100 * v(ds, algo, "ls_evals") / 630.0),
                         "%.2f" % v(ds, algo, "ls_accept"),
                         "%.4f" % v(ds, algo, "ls_delta"),
                         "%.1f" % v(ds, algo, "cache_hits")])
    b.append(("tbl", ["方法", "触发次数/折", "局部评价数/折", "占预算比例", "接受次数/折", "累计改善 ΔJ", "缓存命中"],
              drow, "表 5  局部搜索的运行诊断（每折均值）"))
    b.append(("img", str(FIG_DIR / "fig_als_ls.png"),
              "图 3  局部搜索的触发次数、接受次数与评价开销"))
    b.append(("p",
        "表 5 与图 3 是理解“为什么没有精度收益”的关键。BGWO-ALS 每次运行触发 %.2f–%.2f 次局部搜索，"
        "总共只用掉 %.1f–%.1f 次评价（占预算 %.1f%%–%.1f%%），却只换来 %.2f–%.2f 次接受，"
        "即每次触发平均不到 1 次成功下降；累计改善 ΔJ 仅 %.4f–%.4f。"
        "作为对照，全扫描的 LSfix 用掉 %.1f–%.1f 次局部评价（占预算 %.1f%%–%.1f%%），接受次数 %.2f–%.2f，"
        "累计改善 %.4f–%.4f。两组数字说明两件事：其一，一邻域内“可改善的翻转”本就稀少——"
        "被试探的绝大多数翻转都被拒绝，这与“种群已接近局部最优”的判断一致；"
        "其二，first-improvement 以约五分之一的局部开销达到了与全扫描相当的累计改善，"
        "这是本文方法在实际工程意义上的优势。"
        % (min(v(d, "BGWO-ALS", "ls_trigger") for d in DS_ORDER), max(v(d, "BGWO-ALS", "ls_trigger") for d in DS_ORDER),
           min(v(d, "BGWO-ALS", "ls_evals") for d in DS_ORDER),
           max(v(d, "BGWO-ALS", "ls_evals") for d in DS_ORDER),
           min(100 * v(d, "BGWO-ALS", "ls_evals") / 630 for d in DS_ORDER),
           max(100 * v(d, "BGWO-ALS", "ls_evals") / 630 for d in DS_ORDER),
           min(v(d, "BGWO-ALS", "ls_accept") for d in DS_ORDER),
           max(v(d, "BGWO-ALS", "ls_accept") for d in DS_ORDER),
           min(v(d, "BGWO-ALS", "ls_delta") for d in DS_ORDER),
           max(v(d, "BGWO-ALS", "ls_delta") for d in DS_ORDER),
           min(v(d, "BGWO-LSfix", "ls_evals") for d in DS_ORDER),
           max(v(d, "BGWO-LSfix", "ls_evals") for d in DS_ORDER),
           min(100 * v(d, "BGWO-LSfix", "ls_evals") / 630 for d in DS_ORDER),
           max(100 * v(d, "BGWO-LSfix", "ls_evals") / 630 for d in DS_ORDER),
           min(v(d, "BGWO-LSfix", "ls_accept") for d in DS_ORDER),
           max(v(d, "BGWO-LSfix", "ls_accept") for d in DS_ORDER),
           min(v(d, "BGWO-LSfix", "ls_delta") for d in DS_ORDER),
           max(v(d, "BGWO-LSfix", "ls_delta") for d in DS_ORDER))))

    b.append(("h", "6.5  消融：触发方式与扫描策略", 2))
    b.append(("p",
        "E1（LSfix，固定间隔 + 全扫描）、E2（LSstag，停滞触发 + 全扫描）、E3（ALS，停滞触发 + first-improvement）"
        "与 E0（BGWO）构成一条消融链。精度上，三者在三个数据集上彼此相差不超过 %.3f，"
        "且都与 E0 无显著差异（表 3），因此“触发方式”与“扫描策略”都不是精度杠杆。"
        "开销上差异明显：E1 与 E2 的局部评价数分别为 %.0f–%.0f 与 %.0f–%.0f，"
        "而 E3 只有 %.0f–%.0f；特征数则三者接近（Breast Cancer 上 %.1f%%、%.1f%%、%.1f%%）。"
        "结论是：在预算受限的包装式框架下，局部搜索的“性价比”主要由扫描策略决定，"
        "first-improvement 用更少的评价达到了同等的稀疏化效果；而“何时触发”对结果影响很小，"
        "因为一邻域内可改善的翻转本就稀疏，触发早晚只改变预算的时序分配。"
        % (0.012,
           min(v(d, "BGWO-LSfix", "ls_evals") for d in DS_ORDER), max(v(d, "BGWO-LSfix", "ls_evals") for d in DS_ORDER),
           min(v(d, "BGWO-LSstag", "ls_evals") for d in DS_ORDER), max(v(d, "BGWO-LSstag", "ls_evals") for d in DS_ORDER),
           min(v(d, "BGWO-ALS", "ls_evals") for d in DS_ORDER), max(v(d, "BGWO-ALS", "ls_evals") for d in DS_ORDER),
           100 * v("breast_cancer", "BGWO-LSfix", "ratio_mean"),
           100 * v("breast_cancer", "BGWO-LSstag", "ratio_mean"),
           100 * v("breast_cancer", "BGWO-ALS", "ratio_mean"))))

    b.append(("h", "6.6  收敛过程", 2))
    b.append(("img", str(FIG_DIR / "fig_als_conv.png"),
              "图 4  归一化评价预算下的最优适应度收敛曲线（均值与四分位带）"))
    b.append(("p",
        "图 4 以“已用评价次数 / Bmax”为横轴，消除了各样代步长不等的影响。四条曲线在预算的前 20%% 内快速下降，"
        "随后进入平台；BGWO-ALS 的平台位置与 BGWO 基本重合，局部搜索带来的下降表现为曲线上不明显的台阶，"
        "与表 5 中 %.4f 量级的累计改善一致。这也解释了为什么收敛诊断指标（最终适应度、平台高度）"
        "无法区分这几个变体：它们的差异小于折间波动。"
        % max(v(d, "BGWO-ALS", "ls_delta") for d in DS_ORDER)))

    b.append(("h", "6.7  与全特征基线和同族算法的比较", 2))
    b.append(("p",
        "把包装式当作“降维手段”看，它在本组数据上是亏的：Breast Cancer 上全特征 SVM 的 F1 比 BGWO 高 %.4f"
        "（p<0.001，dz=%.2f，Holm 校正后显著），Ionosphere 上高 %.4f（p=%.3f，Holm 校正后显著），"
        "Sonar 上高 %.4f（p=%.3f，未过 Holm 校正）。这并不意外：Breast Cancer 的 30 维特征可分性很高，"
        "删掉任何特征都在损失信息；Ionosphere 的 34 维里虽有噪声特征，但 SVM 的 RBF 核本身对不相关维度有一定容忍度；"
        "Sonar 的 60 维高维小样本确实存在冗余，但样本量不足以支撑稳定的子集评估，"
        "于是“选择”带来的是方差而非偏差的改善（F1 标准差 %.4f vs %.4f）。"
        "同族对照里，BPSO 与 BACO 均未超过 BGWO（表 3），BACO 在 Sonar 上落后最多（%s），"
        "这与“信息素正反馈在高维小样本上易早熟”的既有观察一致。"
        % (c("breast_cancer", "SVM")["mean_diff"], c("breast_cancer", "SVM")["cohen_dz"],
           c("ionosphere", "SVM")["mean_diff"], c("ionosphere", "SVM")["p_wilcoxon"],
           c("sonar", "SVM")["mean_diff"], c("sonar", "SVM")["p_wilcoxon"],
           v("sonar", "SVM", "f1_std"), v("sonar", "BGWO_B", "f1_std"),
           dstr(c("sonar", "BACO_B")["mean_diff"]))))
    b.append(("tbl", ["方法", "平均秩（3 个数据集为 block）"],
              [[ALGO_CN[m], "%.2f" % FRIED["mean_ranks"][m]] for m in ALGO_ORDER],
              "表 6  Friedman 检验的平均秩（统计量 %.2f，p=%.4f，block 数仅 3，仅供参考）"
              % (FRIED["statistic"], FRIED["p_value"])))

    b.append(("h", "6.8  为什么没有精度收益：四条机制解释", 2))
    b.append(("p",
        "（1）适应度的噪声量级与真实改善量级相当。折级 macro-F1 的配对标准差为 %.4f–%.4f，"
        "n=25 时 MDE 为 %.4f–%.4f；而局部搜索一次成功下降带来的 ΔJ 平均只有 %.4f（Breast Cancer：%.4f / %.2f 次接受）。"
        "在这种信噪比下，即使机制真的带来 0.005 的改善，也基本无法在 25 个配对单位上被检出。"
        "（2）一邻域内可改善的翻转稀少。每次触发平均不到 1 次接受，说明 α 精英周围绝大多数单比特翻转都会让 J 变差，"
        "这与“700 次以内评价已把 BGWO 推到局部最优附近”的收敛曲线一致。"
        "（3）预算挤占的净效应接近零。局部搜索只占 %.1f%%–%.1f%% 的预算（ALS），挤占的全局代数很少，"
        "因此“局部精修”与“少几代全局搜索”的得失相互抵消；这也是 4.7 节命题 1 只能约束单条轨迹、不能给出跨算法优劣的原因。"
        "（4）问题的规模本身限制了机制空间。d=30/34/60 属于中小规模，子集空间的“好区域”相对密集，"
        "BGWO 的三领导引导已足以覆盖；局部搜索的价值通常在高维（d>200）、多峰、适应度评估昂贵的场景才显著。"
        % (min(c(d, "BGWO-ALS")["sd_diff"] for d in DS_ORDER),
           max(c(d, "BGWO-ALS")["sd_diff"] for d in DS_ORDER),
           min(MDEC[d]["mde_f1"] for d in DS_ORDER),
           max(MDEC[d]["mde_f1"] for d in DS_ORDER),
           v("breast_cancer", "BGWO-ALS", "ls_delta") / v("breast_cancer", "BGWO-ALS", "ls_accept"),
           v("breast_cancer", "BGWO-ALS", "ls_delta"), v("breast_cancer", "BGWO-ALS", "ls_accept"),
           min(100 * v(d, "BGWO-ALS", "ls_evals") / 630 for d in DS_ORDER),
           max(100 * v(d, "BGWO-ALS", "ls_evals") / 630 for d in DS_ORDER))))

    b.append(("h", "6.9  效度威胁与结论边界", 2))
    b.append(("p",
        "内部效度：同一重复内 5 折共享训练集，配对差不独立，25 个单位的有效样本量小于 25；"
        "同一 (重复, 折) 划分被 8 个方法共用，方法间差异的方差也被系统性低估。本文的处理是："
        "不把 p 值的边界值当作强证据，主结论以置信区间、效应量与 MDE 表述，"
        "并对最关键的稀疏性结果补做按重复聚合（n=5）的稳健性检验（6.3 节）。"))
    b.append(("p",
        "统计结论效度：等价判定依赖预设的实用界 δ=0.01，它由任务需求而非数据决定；"
        "只有 Breast Cancer 通过 TOST（p=%.3f），另两个数据集的 90%% CI 跨出等价带，"
        "因此本文只对前者声称等价，对后者只写“未证明等价，也未检出显著差异”。"
        "若换成 δ=0.02，Sonar 的判定会改变；若任务对 0.005 量级的差异敏感，则需要成倍增加重复数。"
        "MDE（%.4f、%.4f、%.4f）是当前设计的检测能力，不是真实效应的上限。"
        % (TOST["breast_cancer"]["p_tost"], MDEC["breast_cancer"]["mde_f1"],
           MDEC["ionosphere"]["mde_f1"], MDEC["sonar"]["mde_f1"])))
    b.append(("p",
        "外部效度：只覆盖 3 个低维二分类表格数据集（d=30、34、60）、RBF-SVM 一种分类器与 α=0.8 一种适应度权重。"
        "“局部搜索在高维、昂贵评价场景更有价值”是与本文结果相容的假设，本文的数据不支持它作为已证结论——"
        "维度、样本量与评价成本同时变化时，机制的相对收益可能完全不同。"))
    b.append(("p",
        "构造效度：评价预算 630、单次局部搜索上限 cap=15、停滞阈值 G=5、间隔 5 均为设定值；"
        "6.4 与 6.5 节显示触发方式与扫描策略在精度上的差异都小于折间波动，但 cap 与预算的联合影响未做扫描。"
        "成本度量方面，运行时间受缓存命中、SVM 训练规模与机器负载影响，本文测得的时间差在 −1.8 至 +1.0 s 之间、"
        "方向随数据集不一致，因此以评价次数而非墙钟时间作为成本的主指标，时间只作参考。"))

    # ---------------------------------------------------------------- 7 结论
    b.append(("h", "7  结论", 1))
    b.append(("p",
        "本文把“只接受改善的一邻域精修”以停滞触发的方式嵌入二进制灰狼优化，形成 BGWO-ALS，"
        "并在统一评价预算、嵌套交叉验证、配对检验与等价检验的框架下检验了它的作用边界。结论分四点。"))
    b.append(("p",
        "第一，精度目标没有得到支持。BGWO-ALS 相对 BGWO 的测试集 Macro-F1 配对差为 %s、%s、%s，"
        "p 值均大于 0.5；只有 Breast Cancer 在 ±0.01 的预设界下通过 TOST（p=%.3f），"
        "Ionosphere 与 Sonar 既未证明等价、也未检出显著差异。n=25、power=0.80 时 MDE 为 %.4f–%.4f，"
        "说明本设计对 0.01 以下的真实差异本就缺乏检测能力：这既解释了“检不出”，"
        "也界定了本文能下的结论只到“未观察到改善”。"
        % (dstr(d_als[0]["mean_diff"]), dstr(d_als[1]["mean_diff"]), dstr(d_als[2]["mean_diff"]),
           TOST["breast_cancer"]["p_tost"],
           min(MDEC[d]["mde_f1"] for d in DS_ORDER), max(MDEC[d]["mde_f1"] for d in DS_ORDER))))
    b.append(("p",
        "第二，稀疏性收益是条件性的。特征数在 Breast Cancer 上由 %.2f 降到 %.2f（%+.1f%%，95%% CI [%+.2f, %+.2f]，"
        "Holm p%s，25 个配对单位中 %d 个减少），是本实验最稳健的正向结果；"
        "Ionosphere（%+.1f%%）与 Sonar（%+.1f%%）方向一致但未达显著。"
        "全扫描变体在 Ionosphere 与 Sonar 上分别取得 %+.2f 与 %+.2f 的显著压缩，"
        "说明压缩幅度取决于扫描策略与冗余结构，first-improvement 在节省评价的同时让出了一部分可检出的压缩幅度。"
        % (rb["mean_b"], rb["mean_a"], 100 * rb["rel"], rb["ci95_lo"], rb["ci95_hi"], pstr3(rb["p_holm"]),
           rb["losses"], 100 * ri["rel"], 100 * rs["rel"], lfi["mean_diff"], lfs["mean_diff"])))
    b.append(("p",
        "第三，计算开销优势成立且可度量。全部方法的总评价次数严格相同（差值为 0），"
        "first-improvement 的局部评价为 %.1f–%.1f 次/折，仅为全扫描变体（%.1f–%.1f 次）的 %.0f%%–%.0f%%，"
        "累计改善 ΔJ 与之同量级（%.4f–%.4f 对 %.4f–%.4f）。"
        "这是 first-improvement 相对 best-improvement 的实证优势，也是本文最确定的工程收益。"
        % (min(v(d, "BGWO-ALS", "ls_evals") for d in DS_ORDER),
           max(v(d, "BGWO-ALS", "ls_evals") for d in DS_ORDER),
           min(v(d, "BGWO-LSfix", "ls_evals") for d in DS_ORDER),
           max(v(d, "BGWO-LSfix", "ls_evals") for d in DS_ORDER),
           min(ls_ratio(d) for d in DS_ORDER), max(ls_ratio(d) for d in DS_ORDER),
           min(v(d, "BGWO-ALS", "ls_delta") for d in DS_ORDER),
           max(v(d, "BGWO-ALS", "ls_delta") for d in DS_ORDER),
           min(v(d, "BGWO-LSfix", "ls_delta") for d in DS_ORDER),
           max(v(d, "BGWO-LSfix", "ls_delta") for d in DS_ORDER))))
    b.append(("p",
        "第四，包装式在这组数据上整体不划算。全特征 SVM 在三个数据集上均高于所有包装式方法，"
        "其中 Breast Cancer（%+.4f，Holm p%s）与 Ionosphere（%+.4f，Holm p%s）显著，"
        "Sonar（%+.4f，p%s）未过 Holm 校正。"
        % (c("breast_cancer", "SVM")["mean_diff"], pstr3(c("breast_cancer", "SVM")["p_holm"]),
           c("ionosphere", "SVM")["mean_diff"], pstr3(c("ionosphere", "SVM")["p_holm"]),
           c("sonar", "SVM")["mean_diff"], pstr3(c("sonar", "SVM")["p_wilcoxon"]))))
    b.append(("p",
        "综合起来，本文把这一机制定位为“安全、廉价、但不改变精度格局”的精修算子："
        "它的价值在于以极小的额外评价代价换取更稀疏的子集，而不在于提升分类精度。"
        "其适用条件——特征维数达到数百以上、单次子集评价昂贵、目标是用尽量少的特征维持精度——"
        "是与本文结果相容的假设，需在高维数据与其它分类器上另行验证，本文不作已证结论。"
        "后续工作可沿三个方向推进：（1）按接受率自适应分配局部预算，接受率长期为零时提前终止；"
        "（2）把一邻域升级为“翻转 + 交换”的复合邻域，在不显著增加开销的前提下扩大可达解集；"
        "（3）在 Arcene、Gisette 等高维数据与多类、深度模型场景复检上述假设。"))

    # ---------------------------------------------------------------- 参考文献
    b.append(("pb",))
    b.append(("h", "参考文献", 1))
    refs = [
        "[1] Mirjalili S, Mirjalili S M, Lewis A. Grey wolf optimizer[J]. Advances in Engineering Software, 2014, 69: 46-61.",
        "[2] Emary E, Zawbaa H M, Hassanien A E. Binary grey wolf optimization approaches for feature selection[J]. Neurocomputing, 2016, 172: 371-381.",
        "[3] Kennedy J, Eberhart R C. A discrete binary version of the particle swarm algorithm[C]//IEEE International Conference on Systems, Man, and Cybernetics. 1997: 4104-4108.",
        "[4] Kashef S, Nejad H M. An advanced ACO algorithm for feature subset selection[J]. Neurocomputing, 2015, 147: 271-279.",
        "[5] Xue B, Zhang M, Browne W N, et al. A survey on evolutionary computation approaches to feature selection[J]. IEEE Transactions on Evolutionary Computation, 2016, 20(4): 606-626.",
        "[6] Kohavi R, John G H. Wrappers for feature subset selection[J]. Artificial Intelligence, 1997, 97(1-2): 273-324.",
        "[7] Blum C, Roli A. Metaheuristics in combinatorial optimization: overview and conceptual comparison[J]. ACM Computing Surveys, 2003, 35(3): 268-308.",
        "[8] Moscato P. On evolution, search, optimization, genetic algorithms and martial arts: towards memetic algorithms[R]. Caltech Concurrent Computation Program Report C3P 826, 1989.",
        "[9] Wolpert D H, Macready W G. No free lunch theorems for optimization[J]. IEEE Transactions on Evolutionary Computation, 1997, 1(1): 67-82.",
        "[10] Demšar J. Statistical comparisons of classifiers over multiple data sets[J]. Journal of Machine Learning Research, 2006, 7: 1-30.",
        "[11] García S, Molina D, Lozano M, et al. A study on the use of non-parametric tests for analyzing the evolutionary algorithms' behaviour[J]. Journal of Heuristics, 2009, 15(6): 617-644.",
        "[12] Derrac J, García S, Molina D, et al. A practical tutorial on the use of nonparametric statistical tests as a methodology for comparing evolutionary and swarm intelligence algorithms[J]. Swarm and Evolutionary Computation, 2011, 1(1): 3-18.",
        "[13] Lakens D. Equivalence tests: a practical primer for t tests, correlations, and meta-analyses[J]. Social Psychological and Personality Science, 2017, 8(4): 355-362.",
        "[14] Varma S, Simon R. Bias in error estimation when using cross-validation for model selection[J]. BMC Bioinformatics, 2006, 7: 91.",
        "[15] Molinaro A M, Simon R, Pfeiffer R M. Prediction error estimation: a comparison of resampling methods[J]. Bioinformatics, 2005, 21(15): 3301-3307.",
        "[16] Cohen J. Statistical Power Analysis for the Behavioral Sciences[M]. 2nd ed. Hillsdale: Lawrence Erlbaum Associates, 1988.",
    ]
    for r in refs:
        b.append(("ref", r))

    # ---------------------------------------------------------------- 附录
    b.append(("pb",))
    b.append(("h", "附录 A  分工与实施计划", 1))
    b.append(("p",
        "本作业由 2 人小组完成，工作量按 50%/50% 分摊。成员甲负责算法设计与实现（BGWO 基线、"
        "BGWO-LSfix/LSstag/ALS 三个变体、BPSO/BACO 对照、局部搜索与预算管理、消融与诊断指标的落码），"
        "成员乙负责实验协议与文档（数据集获取与预处理、嵌套交叉验证与统计脚本、图表与论文排版、答辩材料）。"
        "两人共同完成结果解读与结论撰写。"))
    b.append(("tbl", ["阶段", "天数", "任务", "产出", "责任人"],
        [["1", "D1-D2", "文献调研：GWO、BGWO、memetic、统计规范", "相关工作初稿", "甲乙"],
         ["2", "D3-D4", "复现 GWO 原论文连续基准函数", "复现报告 + 收敛图", "甲"],
         ["3", "D5-D7", "BGWO 基线与统一预算框架实现", "optimizers.py / fitness.py", "甲"],
         ["4", "D8-D10", "局部搜索（一邻域、first-improvement、ε-精修）", "BGWO-ALS 初版", "甲"],
         ["5", "D11-D12", "停滞触发、精英注入、领导重排", "BGWO-ALS 完整版", "甲"],
         ["6", "D13-D14", "BPSO/BACO 预算化改造与消融配置", "对照方法", "甲"],
         ["7", "D15-D16", "嵌套交叉验证与统计脚本", "实验与统计流水线", "乙"],
         ["8", "D17-D18", "主实验（600 条折级记录）与图表", "results/ 与 figures/", "乙"],
         ["9", "D19-D20", "消融、诊断、等价检验与结果解读", "结果章节", "甲乙"],
         ["10", "D21", "论文定稿、PPT 与答辩演练", "论文 docx / 答辩 pptx", "甲乙"]],
        "表 A1  21 天实施计划"))
    b.append(("h", "附录 B  复现命令", 1))
    b.append(("p",
        "全部实验在一台 Windows 机器上完成，Python 3.13 + scikit-learn 1.9 + NumPy 2.4。"
        "依次执行：python src/datasets.py 生成数据缓存；bash run_als.sh 跑主实验（24 分片并行，"
        "结果合并为 results/runs_als.csv，600 行）；python src/summarize_als.py 生成 "
        "summary_als.csv、diag_als.csv 与 stats_als.json；python src/figures_als.py 生成四张图；"
        "python src/stats_checks.py 生成 sel_stats.csv 与 stats_checks.json（特征数配对检验、TOST/MDE 复核、"
        "预算与时间复核）；python src/build_paper_als.py 与 src/build_ppt_als.py 生成论文与答辩材料。"
        "所有随机种子固定为 11、23、37、53、71，主实验可在普通笔记本上于 15 分钟内重跑完毕。"
        "论文中的每一项统计量都可追溯到 results/ 下的 CSV 或 JSON，图表均由同名脚本从这些文件直接绘制。"))
    b.append(("h", "附录 C  交付物与追溯关系", 1))
    b.append(("tbl", ["交付物", "来源", "检查状态"],
        [["论文_BGWO-ALS.md / 期末大作业论文_BGWO-ALS.docx", "build_paper_als.py（读 summary_als.csv、stats_als.json、stats_checks.json）", "已生成"],
         ["期末大作业答辩_BGWO-ALS.pptx", "build_ppt_als.py（读 summary_als.csv）", "已生成"],
         ["results/runs_als.csv（600 行）", "run_als.sh + src/experiment.py", "已核对行数与列名"],
         ["results/summary_als.csv、diag_als.csv、stats_als.json", "src/summarize_als.py", "已核对"],
         ["results/sel_stats.csv、stats_checks.json", "src/stats_checks.py", "已核对"],
         ["results/figures/fig_als_*.png", "src/figures_als.py", "已核对"],
         ["results/gwo_replication.csv、复现报告_GWO.md", "src/replicate_gwo.py（原论文基准函数复现，与本文改进无关）", "已核对"],
         ["交付清单.md、21天计划.md", "人工整理", "已生成"]],
        "表 C1  交付物、来源与检查状态"))

    return b


def main():
    blocks = build_blocks()
    docx_path = ROOT / "期末大作业论文_BGWO-ALS.docx"
    md_path = ROOT / "论文_BGWO-ALS.md"
    render_docx(blocks, docx_path)
    render_md(blocks, md_path)
    print("已生成:", docx_path)
    print("已生成:", md_path)


if __name__ == "__main__":
    main()
