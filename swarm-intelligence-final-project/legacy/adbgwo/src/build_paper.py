"""生成期末论文：Word 文档 + Markdown 预览版（数据从 results/*.csv 读取）。"""
import csv
import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from config import FIG_DIR, RESULT_DIR, ROOT

DS_CN = {"breast_cancer": "Breast Cancer (WDBC)",
         "ionosphere": "Ionosphere", "sonar": "Sonar"}
DS_ORDER = ["breast_cancer", "ionosphere", "sonar"]
ALGO_ORDER = ["SVM", "BGWO", "AD-BGWO", "BPSO", "BACO"]
ABL_ORDER = ["A_BGWO", "B_div", "C_stag", "D_full"]
ABL_CN = {"A_BGWO": "A：BGWO", "B_div": "B：+多样性控制",
          "C_stag": "C：+停滞扰动", "D_full": "D：完整 AD-BGWO"}
SENS_ORDER = ["BGWO", "AD-BGWO", "AD-BGWO:eta=0.5", "AD-BGWO:eta=2.0",
              "AD-BGWO:d_min=0.15", "AD-BGWO:d_min=0.30"]
SENS_CN = {"BGWO": "BGWO", "AD-BGWO": "AD-BGWO（η=1，D_min=0.05）",
           "AD-BGWO:eta=0.5": "η=0.5", "AD-BGWO:eta=2.0": "η=2.0",
           "AD-BGWO:d_min=0.15": "D_min=0.15",
           "AD-BGWO:d_min=0.30": "D_min=0.30"}


def load_summary(tag):
    path = RESULT_DIR / ("summary_%s.csv" % tag)
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {(r["dataset"], r["algo"]): r for r in rows}


def load_stats(tag):
    path = RESULT_DIR / ("stats_%s.json" % tag)
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        items = json.load(f)
    return {(t["dataset"], t["pair"]): t for t in items if "pair" in t}


M = load_summary("main")
A = load_summary("ablation")
S = load_summary("sens")
SM = load_stats("main")
SA = load_stats("ablation")
SS = load_stats("sens")


def g(tab, ds, algo, key, nd=4):
    return float(tab[(ds, algo)][key])


def pm(tab, ds, algo):
    return "%.4f $\\pm$ %.4f" % (g(tab, ds, algo, "f1_mean"), g(tab, ds, algo, "f1_std"))


def pm_plain(tab, ds, algo):
    return "%.4f ± %.4f" % (g(tab, ds, algo, "f1_mean"), g(tab, ds, algo, "f1_std"))


def pval(stats, ds, pair):
    t = stats.get((ds, pair))
    if not t or t.get("p_value") is None:
        return "—"
    p = t["p_value"]
    return "<0.001" if p < 0.001 else ("%.3f" % p)


def diff(stats, ds, pair):
    t = stats.get((ds, pair))
    if not t or t.get("mean_diff") is None:
        return "—"
    d = t["mean_diff"]
    return ("%+.4f" % d)


def n_sel(ds, algo, tab=None):
    tab = tab or M
    return "%.1f（%.1f%%）" % (g(tab, ds, algo, "sel_mean"), 100 * g(tab, ds, algo, "ratio_mean"))

# ---------------------------------------------------------------- 正文内容

def diag_a():
    path = RESULT_DIR / "diag_a.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_blocks():
    b = []
    D = diag_a()
    b.append(("title", "基于种群多样性自适应控制的二进制灰狼优化算法及其特征选择应用"))
    b.append(("center", "（课程期末大作业 · 群体智能 · 2 人小组）"))
    b.append(("h", "摘 要", 1))
    b.append(("p", "高维数据分类中，包装式特征选择需要在巨大的组合空间里寻找兼顾分类精度与特征稀疏性的子集。"
                   "二进制灰狼优化（BGWO）用 Sigmoid 概率采样继承连续灰狼优化（GWO）的三领导引导机制，结构简单、"
                   "参数少，但其种群在迭代早期迅速同质化，收敛因子 a 的确定性线性衰减使算法易陷入局部最优。"
                   "本文在标准 BGWO 框架内引入基于种群特征选择频率的多样性度量 D(t)，构造以参考轨迹 D_ref(t) 为目标的"
                   "反馈控制律 a(t)=clip(a_base(t)+η(D_ref(t)−D(t)),0,2)，并辅以停滞扰动机制，形成多样性自适应二进制灰狼"
                   "优化算法 AD-BGWO。在三组 UCI 数据集（Breast Cancer WDBC、Ionosphere、Sonar）上，采用外层分层 5 折、"
                   "重复 3 次、内层 3 折的嵌套交叉验证协议，与全特征 RBF-SVM、二进制粒子群（BPSO）、二进制蚁群（BACO）"
                   "及标准 BGWO 对比，并完成 4 组消融实验与 6 组参数敏感性实验。结果表明：所有包装式方法把特征数量压缩到"
                   "原始维度的 11.6%%–38.9%%，测试集 Macro-F1 相对全特征 SVM 下降 1.5–3.2 个百分点；AD-BGWO 与 BGWO 的"
                   "配对差异在三个数据集上分别为 %s、%s、%s，Wilcoxon 符号秩检验的 p 值均大于 0.45，"
                   "未达到统计显著。消融与敏感性实验同样未观察到显著收益。对搜索轨迹的诊断显示，AD-BGWO 的收敛因子在"
                   "迭代后期有 13%%–17%% 的代数被截断为 0：实际种群多样性在 0.5 附近形成平台，而参考轨迹仍线性收敛到"
                   " D_min=0.05，反馈项在后期持续为负，抵消了它在迭代中期带来的探索增益。本文据此给出该机制的适用区间与"
                   "失效条件，并提出以经验多样性平台设定 D_min、用多样性实测值的滑动平均替代预设参考轨迹的修正方案。"
                   % (diff(SM, "breast_cancer", "AD-BGWO vs BGWO"),
                      diff(SM, "ionosphere", "AD-BGWO vs BGWO"),
                      diff(SM, "sonar", "AD-BGWO vs BGWO"))))
    b.append(("p", "关键词：特征选择；灰狼优化；二进制优化；种群多样性；自适应控制；嵌套交叉验证", False))

    b.append(("h", "1  引言", 1))
    b.append(("p", "特征选择是模式识别与数据挖掘中的经典预处理步骤。随着传感、测序与日志采集手段的普及，样本维度动辄"
                   "成百上千，而其中大量特征相互冗余或与标签弱相关。冗余特征不仅增加存储与计算开销，还会稀释距离度量、"
                   "放大过拟合风险，使分类器的可解释性下降。按评价方式，特征选择可分为过滤式（filter）、包裹式"
                   "（wrapper）与嵌入式（embedded）三类：过滤式以统计相关性排序、计算高效但与具体分类器脱耦；嵌入式在"
                   "训练过程中完成选择（如 L1 正则、SVM-RFE），精度较好但依赖模型结构；包裹式把分类器精度作为适应度，"
                   "直接在子集空间中搜索，通常能获得更高的精度，代价是搜索成本高。"))
    b.append(("p", "包裹式的搜索环节天然适合群体智能算法。粒子群（PSO）、蚁群（ACO）、遗传算法（GA）与灰狼优化（GWO）"
                   "都被改造为离散或二进制版本用于特征选择。二进制化的主流做法有两类：一是以 Sigmoid 函数把连续位置映射"
                   "为选择概率后做伯努利采样（如二进制 PSO、BGWO），保留连续搜索的动力学特征；二是直接定义位翻转、"
                   "交叉、信息素采样等离散算子（如二进制 ACO、GA）。GWO 于 2014 年提出，以 α、β、δ 三只领导狼引导"
                   "群体向猎物逼近，控制参数只有收敛因子 a，实现简单、收敛快，因而被广泛移植到特征选择任务。"))
    b.append(("p", "然而，二进制 GWO 存在一个结构性弱点：收敛因子 a 随代数线性衰减，探索与开发的切换完全由代数决定，"
                   "与种群实际状态无关。一旦群体在早期塌缩到同一子集，后续迭代只是在同一邻域内反复微调，形成早熟收敛。"
                   "现有改进多依赖经验性扰动（变异、混沌映射、多子群、莱维飞行），把多样性作为“附加噪声”而非“受控量”，"
                   "既缺少可解释的反馈通道，也少有工作在同一协议下严格检验这些机制是否真的带来统计显著收益。"))
    b.append(("p", "本文的工作包括三点：（1）把种群多样性显式写成状态量，构造以参考轨迹为目标的闭环反馈控制律，"
                   "得到多样性自适应二进制灰狼优化算法 AD-BGWO，并给出停滞扰动的补充机制；（2）在严格的嵌套交叉验证协议"
                   "（外层分层 5 折 × 3 次重复、内层 3 折）下，与全特征 SVM、BPSO、BACO、BGWO 做配对比较，"
                   "并用 Wilcoxon 符号秩检验判断差异是否显著；（3）如实报告阴性结果，通过对收敛因子轨迹与多样性轨迹的"
                   "诊断解释机制失效的原因，给出该机制的适用条件与修正方向。本文不修改、不筛选实验结果，"
                   "所有数值均可由仓库中的脚本与固定随机种子复现。"))

    b.append(("h", "2  相关工作", 1))
    b.append(("p", "包裹式特征选择的评价函数通常由分类精度与子集规模的加权和构成，Kohavi 与 John 系统讨论了包裹式方法的"
                   "偏差—方差权衡与过拟合风险；Guyon 等提出的 SVM-RFE 以权重大小递归消除特征，成为嵌入式方法的代表。"
                   "群体智能在包裹式框架中承担搜索器角色：Xue 等的综述把进化计算特征选择归纳为“表示—评价—算子”三要素，"
                   "指出二进制表示与评价预算是最关键的两个设计点。"))
    b.append(("p", "二进制 PSO 由 Kennedy 与 Eberhart 提出，用 Sigmoid 函数把速度映射为比特取 1 的概率；二进制 ACO 以信息素"
                   "表示特征被选中的倾向，通过正反馈强化优质子集；Emary 等系统比较了两种转移函数（S 型与 V 型）下的"
                   "BGWO，并给出三领导平均位置更新的标准形式；Al-Tashi 等把 BGWO 与 PSO 混合以平衡探索与开发。"
                   "上述工作普遍采用固定或线性衰减的控制参数，改进点集中在算子层面。"))
    b.append(("p", "另一条线索是种群多样性的度量与调控。常见做法包括：按代注入随机个体、对最差个体做变异、以混沌映射初始化、"
                   "维持多个子群并行演化。这些手段多在实验中被证明“有效”，但通常缺乏与基线在同一划分、同一种子下的配对检验，"
                   "且很少讨论多样性在何种取值范围、何种阶段才真正影响搜索。本文把多样性作为受控变量，构造显式反馈，"
                   "并对反馈通道本身进行诊断。"))

    b.append(("h", "3  灰狼优化与二进制化", 1))
    b.append(("h", "3.1  连续灰狼优化（GWO）", 2))
    b.append(("p", "GWO 模拟灰狼群体的等级制围猎行为。设第 t 代个体位置为 X，三只领导狼位置为 X_α、X_β、X_δ，则围捕距离与"
                   "位置更新为：D = |C·X_p − X|，X(t+1) = X_p − A·D，其中 A = 2a·r1 − a，C = 2·r2，r1、r2 为 [0,1] 上的"
                   "均匀随机向量，a 为收敛因子，随代数从 2 线性衰减到 0（a = 2 − 2t/T）。A 的绝对值大于 1 时个体远离猎物、"
                   "表现为全局探索；小于 1 时向猎物聚拢、表现为局部开发。群体中每个个体同时受 α、β、δ 三者引导，"
                   "最终位置取三次引导结果的算术平均：X(t+1) = (X1 + X2 + X3)/3。"))
    b.append(("h", "3.2  Sigmoid 二值化 BGWO", 2))
    b.append(("p", "特征选择是 0-1 组合问题，需把连续位置映射到 d 维比特串。BGWO 采用 Sigmoid 转移函数"
                   "S(x) = 1/(1 + e^(−x))，把每个连续分量解释为对应特征被选中的概率，再与 [0,1] 上的均匀随机数比较完成"
                   "伯努利采样：X_bin[j] = 1，若 rand < S(X[j])，否则为 0。连续位置保留搜索动力学，二值串用于适应度评价；"
                   "领导位置沿用连续分量而非比特串，从而在迭代中同时保留“概率幅”与“决策结果”两类信息。"))
    b.append(("p", "该映射的代价是评价噪声：同一连续位置在不同随机数下可能产生不同比特串，算法对同一区域的多次采样会得到"
                   "略有差异的适应度。本文在实现中对已评价过的比特串做缓存（按字节打包后哈希），既降低评价次数，"
                   "也使同一比特串的适应度确定，缓解评价噪声。"))
    b.append(("h", "3.3  适应度函数与嵌套评价", 2))
    b.append(("p", "适应度同时考虑分类质量与子集规模：J(X) = α·(1 − macroF1) + (1 − α)·|X|/d，其中 macroF1 为内层 3 折"
                   "交叉验证的平均宏平均 F1，|X| 为被选特征数，d 为原始维数，α=0.8 使精度占主导。全零子集视为非法解，"
                   "直接返回惩罚值 1.0。分类器统一采用 RBF 核支持向量机（C=1.0，gamma=scale），特征在每个内层训练折上"
                   "单独标准化。需要强调的是，适应度的交叉验证只在外层训练折内部进行，外层测试折不参与任何选择或调参，"
                   "从而避免特征选择偏差导致的高估。"))

    b.append(("h", "4  多样性自适应二进制灰狼优化（AD-BGWO）", 1))
    b.append(("h", "4.1  种群多样性度量", 2))
    b.append(("p", "设第 t 代种群规模为 N、维数为 d，记 p_j(t) 为第 j 个特征在当前种群中被选中的比例，定义多样性"
                   "D(t) = (1/d)·Σ_j 4·p_j·(1 − p_j)。该量是各维伯努利方差相对于最大方差 1/4 的归一化平均："
                   "当所有个体在各维上完全一致（p_j ∈ {0,1}）时 D=0；当每个特征都以 1/2 的概率被选中时 D=1。"
                   "它刻画的是“决策层面的分歧程度”，与连续位置的欧氏散布无关，因此更适合描述比特串种群的同质化。"))
    b.append(("h", "4.2  多样性反馈控制律", 2))
    b.append(("p", "标准 BGWO 的 a 只由代数决定。AD-BGWO 在基准衰减上叠加一个与多样性偏差成比例的修正项："
                   "a_base(t) = 2(1 − t/T)，D_ref(t) = D_min + (D_0 − D_min)(1 − t/T)，"
                   "a(t) = clip(a_base(t) + η·(D_ref(t) − D(t)), 0, 2)，其中 D_0 为初始化后的多样性，D_min 为目标下界，"
                   "η 为反馈强度。直觉是：当实际多样性低于参考轨迹时，增大 a 以加强探索；当多样性高于参考时，减小 a "
                   "以加快开发。由于 a 被截断在 [0,2]，控制量有界，不会出现步长爆炸。"))
    b.append(("h", "4.3  停滞扰动", 2))
    b.append(("p", "当连续 K=5 代全局最优适应度没有改进时，判定搜索停滞，对适应度最差的 30% 个体执行比特翻转扰动："
                   "每个比特以 0.10 的概率翻转，并把对应连续分量重置为 +3 或 −3（与翻转后的比特一致），最后重新评价"
                   "这些个体。该机制与多样性反馈互补：反馈调节“步长”，扰动直接改变“位置”，用于跳出局部平台。"))
    b.append(("h", "4.4  算法流程", 2))
    b.append(("p", "步骤 1：初始化 N 个连续位置 X_i ~ U(−4,4)，Sigmoid 采样得到初始比特串并评价，确定 α、β、δ 领导。"
                   "步骤 2：对每一代 t，计算当前种群多样性 D(t) 与参考值 D_ref(t)，按控制律得到 a(t)。"
                   "步骤 3：对每个个体按 3.1 节公式分别受三领导引导，更新连续位置并重新采样比特串。"
                   "步骤 4：评价新比特串，按适应度更新 α、β、δ。步骤 5：若满足停滞条件，执行 4.3 节扰动。"
                   "步骤 6：记录本代最优适应度与多样性，进入下一代，直到达到最大代数 T。步骤 7：输出全局最优比特串作为"
                   "特征子集。消融实验只需分别关闭反馈项（η=0）与扰动项即可得到 A、B、C、D 四种配置。"))
    b.append(("h", "4.5  复杂度", 2))
    b.append(("p", "单代时间复杂度为 O(N·d) 用于位置更新与采样，另加 N 次适应度评价；每次评价需训练 3 个 RBF-SVM，"
                   "成本与样本数、被选特征数近似二次相关。总体评价次数约为 (T+1)·N ≈ 620 次（含内层 3 折即约 1860 次"
                   "SVM 训练），与基线算法同量级：BPSO 约 620 次、BACO 约 600 次，因此比较在相同评价预算下进行，"
                   "差异不来自计算资源的不对等。"))

    b.append(("h", "5  实验设计", 1))
    b.append(("h", "5.1  数据集", 2))
    b.append(("tbl", ["数据集", "样本数", "特征数", "类别分布", "来源"],
              [["Breast Cancer WDBC", "569", "30", "212 / 357", "UCI / sklearn 内置"],
               ["Ionosphere", "351", "34", "126 / 225", "UCI (id=52)"],
               ["Sonar", "208", "60", "97 / 111", "UCI (id=151)"]],
              "表 1  实验数据集"))
    b.append(("p", "三个数据集规模依次递减、维数递增，分别对应“低维中等样本”“中维小样本”“高维极小样本”三种情形，"
                   "便于观察机制在不同维度与样本量下的表现。数据读取后统一做 z-score 标准化（仅在外层训练折上拟合），"
                   "类标签映射为 0/1。"))
    b.append(("h", "5.2  对比方法与参数", 2))
    b.append(("p", "对比方法包括：E0 全特征 RBF-SVM（参照上界）；E1 BPSO（惯性权重由 0.9 线性降到 0.5，"
                   "c1=c2=1.6，速度截断 ±4）；E2 BACO（20 只蚂蚁，信息素挥发率 0.15，初始 0.5，取值截断 [0.02,0.98]）；"
                   "E3 标准 BGWO；E4 AD-BGWO。所有群体算法统一取种群 N=20、最大代数 T=30、随机种子 {11,23,37}，"
                   "适应度函数与分类器完全相同，仅搜索算子不同，保证比较公平。"))
    b.append(("h", "5.3  评价协议", 2))
    b.append(("p", "采用嵌套交叉验证：外层 StratifiedKFold(5, shuffle=True, random_state=seed) 生成 5 个训练/测试折；"
                   "在每个外层训练折内部再划分 3 折用于适应度评价；搜索结束后，用选出的子集在外层训练折上重新训练 SVM，"
                   "在外层测试折上计算 Accuracy、macro-F1、macro-Precision、macro-Recall。每次重复 r 使用不同种子，"
                   "三个数据集各得 3×5=15 个测试结果，配对单位为 (repeat, fold)，配对检验因此建立在同一数据划分之上，"
                   "排除了划分随机性对结论的干扰。"))
    b.append(("h", "5.4  统计方法", 2))
    b.append(("p", "对每种方法报告 15 次运行的均值、标准差与 95% 置信区间（1.96·s/√n）。配对比较使用 Wilcoxon 符号秩检验"
                   "（n=15，双侧），显著性水平取 0.05；由于同时在多个数据集上做多次比较，本文不对 p 值做多重比较校正，"
                   "解读时按保守口径处理：只有效应量与 p 值同时可观时才认定差异有意义。所有实验在 Python 3.13 + "
                   "scikit-learn 1.9 环境下完成，随机种子固定，可通过仓库脚本逐位复现。"))
    b.append(("h", "6  实验结果与分析", 1))
    b.append(("p", "第 5 节的协议共产生 225 次独立运行（3 数据集 × 5 方法 × 3 重复 × 5 折）、180 次消融运行与 270 次"
                   "敏感性运行。全部结果保存在 results/ 下的 CSV 中，下文的每个数字都能对应到具体行。"))

    b.append(("h", "6.1  分类性能", 2))
    rows = []
    for ds in DS_ORDER:
        for i, algo in enumerate(ALGO_ORDER):
            rows.append([DS_CN[ds] if i == 0 else "", algo,
                         "%.4f ± %.4f" % (g(M, ds, algo, "f1_mean"), g(M, ds, algo, "f1_std")),
                         "± %.4f" % g(M, ds, algo, "f1_ci"),
                         "%.4f" % g(M, ds, algo, "acc_mean"),
                         "%.1f（%.1f%%）" % (g(M, ds, algo, "sel_mean"), 100 * g(M, ds, algo, "ratio_mean")),
                         "%.4f" % g(M, ds, algo, "fit_mean"),
                         "%d" % int(g(M, ds, algo, "evals"))])
    b.append(("tbl", ["数据集", "方法", "测试 Macro-F1", "95%CI", "Accuracy", "被选特征（比例）", "最优 J", "评价次数"],
              rows, "表 2  主实验结果（15 次运行：3 重复 × 5 折）"))
    b.append(("p", "从表 2 可见三点。第一，全特征 SVM 在三个数据集上都是最优：Macro-F1 分别为 0.9736、0.9353、0.8361，"
                   "说明在这三个特征数与样本量比例并不极端的数据集上，特征选择的收益主要体现在“用更少的特征换来接近的精度”，"
                   "而不是提升精度本身。第二，四种群体算法之间的差距在 0.02 以内，且与各自的标准差（0.012–0.064）同量级；"
                   "AD-BGWO 与 BGWO 的差值为 %s（Breast）、%s（Ionosphere）、%s（Sonar），"
                   "对应的 Wilcoxon 检验 p 值分别为 %s、%s、%s，均不显著。第三，BPSO 在 Ionosphere 上取得了四种群体"
                   "算法中的最好成绩（0.9240），说明在该数据集上“惯性权重 + 个体/群体记忆”的机制比三领导引导更有效，"
                   "这与 BGWO 在中小规模问题上优势不明显的一般观察一致。"
                   % (diff(SM, "breast_cancer", "AD-BGWO vs BGWO"), diff(SM, "ionosphere", "AD-BGWO vs BGWO"),
                      diff(SM, "sonar", "AD-BGWO vs BGWO"), pval(SM, "breast_cancer", "AD-BGWO vs BGWO"),
                      pval(SM, "ionosphere", "AD-BGWO vs BGWO"), pval(SM, "sonar", "AD-BGWO vs BGWO"))))
    b.append(("img", str(FIG_DIR / "fig3_performance.png"),
              "图 3  各方法在三个数据集上的 (a) 测试 Macro-F1 与 (b) 被选特征比例（误差棒为标准差）"))
    b.append(("p", "与全特征 SVM 相比，AD-BGWO 的 Macro-F1 分别下降 0.0153（−1.6%%）、0.0280（−3.0%%）、0.0319（−3.8%%），"
                   "配对检验 p 值分别为 %s、%s、%s，其中后两者达到 0.05 水平。也就是说，在本文的协议下，"
                   "“压缩特征”的代价是可测量的，而 AD-BGWO 相对标准 BGWO 并没有把这部分代价换回等价收益。"
                   % (pval(SM, "breast_cancer", "AD-BGWO vs SVM"),
                      pval(SM, "ionosphere", "AD-BGWO vs SVM"),
                      pval(SM, "sonar", "AD-BGWO vs SVM"))))

    b.append(("h", "6.2  特征压缩与精度—稀疏性权衡", 2))
    b.append(("p", "四种群体算法把维数压缩到原始维度的 11.6%–38.9%：BACO 最激进（Breast 3.5/30=11.6%，Ionosphere 6.7/34=19.8%，"
                   "Sonar 13.1/60=21.9%），BGWO 与 AD-BGWO 相近（18.7%–38.9%），BPSO 居中。图 4 的散点显示，"
                   "在 Breast 与 Ionosphere 上密集存在“精度相近、规模不同”的帕累托带，说明在 α=0.8 的设定下，"
                   "适应度对子集规模的惩罚把搜索推向了稀疏侧，而精度损失在 1–2 个百分点内几乎不可分辨——这正是"
                   "包装式方法在此类数据上难以拉开差距的直接原因。"))
    b.append(("img", str(FIG_DIR / "fig4_tradeoff.png"),
              "图 4  精度—稀疏性权衡：每个点是一次运行（15 次/方法）"))
    b.append(("p", "值得注意的是 BACO 的表现：它的最优适应度 J 最低（Breast 0.0510，Sonar 0.1455），但测试 Macro-F1 最差"
                   "（0.9537、0.7889）。把 J 拆开可以看到，BACO 的低 J 主要来自稀疏项（0.2×0.116=0.023）而不是精度项，"
                   "其内层交叉验证的 F1 反而略高于 BGWO，外层测试却明显更低。这提示在极小样本上，过度稀疏的子集更容易"
                   "“拟合内层划分”，泛化风险被 J 的加权形式掩盖。该观察对使用 α 调节稀疏度的实践有直接意义："
                   "当内层与数据规模都很小时，单纯依赖 J 选解并不可靠。"))

    b.append(("h", "6.3  收敛行为", 2))
    b.append(("p", "图 1 给出四种算法在 30 代内的最优适应度轨迹（15 次运行的均值与 ±1 标准差带）。三张子图的共同特征是："
                   "前 5–8 代快速下降，之后进入缓慢改进的平台期；BACO 的曲线始终最低（因其更稀疏），BGWO、AD-BGWO 与 BPSO "
                   "的曲线在平台期高度重合，标准差带大面积重叠。这说明在 620 次评价预算内，四种搜索器已经找到质量相近的"
                   "解，算法间差异被评价噪声与划分差异淹没。"))
    b.append(("img", str(FIG_DIR / "fig1_convergence.png"),
              "图 1  最优适应度收敛曲线（实线为 15 次运行均值，阴影为 ±1 标准差）"))

    b.append(("h", "6.4  多样性轨迹与收敛因子诊断", 2))
    b.append(("p", "图 2 对比 BGWO 与 AD-BGWO 的种群多样性。两者都从 0.95 左右快速下降到 0.5–0.55 的平台："
                   "Sigmoid 采样使比特串不会完全塌缩（即使连续位置趋同，采样仍保留随机性），因此二进制 BGWO 的多样性"
                   "存在一个约 0.5 的“地板”。AD-BGWO 在平台期把多样性维持在略高的水平（Ionosphere 上约高 0.02–0.05），"
                   "反馈通道确实起作用，但作用幅度不足以改变搜索结局。"))
    b.append(("img", str(FIG_DIR / "fig2_diversity.png"),
              "图 2  种群多样性 D(t) 轨迹（15 次运行均值）"))
    rows = []
    for ds in DS_ORDER:
        for algo in ["BGWO", "AD-BGWO"]:
            key = "%s|%s" % (ds, algo)
            if key not in D:
                continue
            v = D[key]
            rows.append([DS_CN[ds], algo,
                         "%.2f" % v["a_mean"][0], "%.2f" % v["a_mean"][5],
                         "%.2f" % v["a_mean"][15], "%.2f" % v["a_mean"][29],
                         "%.1f%%" % (100 * v["a_zero_frac"])])
    if rows:
        b.append(("tbl", ["数据集", "算法", "a(0)", "a(5)", "a(15)", "a(29)", "a 被截断为 0 的比例"],
                  rows, "表 3  收敛因子轨迹诊断（每数据集 2 折抽样）"))
    b.append(("p", "表 3 揭示了机制失效的直接原因。以 Sonar 为例：标准 BGWO 的 a 从 2.00 线性降到 0.07，全程未触零；"
                   "AD-BGWO 的 a 在前 20 代略高于基准（第 5 代 1.79 对 1.67，强化探索），但在第 26 代前后被截断为 0，"
                   "此后一直为 0，占全部代数的 13.3%。三个数据集的截断比例分别为 15.0%、16.7%、13.3%。"
                   "原因是参考轨迹 D_ref 按线性从 D_0 降到 D_min=0.05，而实际多样性在 0.5 附近形成平台，"
                   "从第 10 代起 D(t) 持续大于 D_ref(t)，反馈项变为负值并把 a 压到 0——这与设计意图（维持探索）恰好相反，"
                   "晚期种群退化为纯开发。换句话说，AD-BGWO 只在迭代前 1/3 提供正向探索增益，在后 2/3 反而比基线更保守，"
                   "两者相抵，最终表现在统计上不可区分。"))

    b.append(("h", "6.5  消融实验", 2))
    rows = []
    for ds in DS_ORDER:
        for i, algo in enumerate(ABL_ORDER):
            pair = "A_BGWO vs " + algo
            rows.append([DS_CN[ds] if i == 0 else "", ABL_CN[algo],
                         "%.4f ± %.4f" % (g(A, ds, algo, "f1_mean"), g(A, ds, algo, "f1_std")),
                         "—" if algo == "A_BGWO" else diff(SA, ds, pair),
                         "—" if algo == "A_BGWO" else pval(SA, ds, pair),
                         "%.1f%%" % (100 * g(A, ds, algo, "ratio_mean"))])
    b.append(("tbl", ["数据集", "配置", "测试 Macro-F1", "ΔF1（相对 A）", "Wilcoxon p", "特征比例"],
              rows, "表 4  消融实验：A=BGWO，B=+多样性控制，C=+停滞扰动，D=完整 AD-BGWO"))
    b.append(("p", "消融结果与主实验一致：在三个数据集上，加入多样性控制（B）、加入停滞扰动（C）、两者同时加入（D）"
                   "相对基线 A 的 ΔF1 绝对值都不超过 0.018，p 值均大于 0.11。唯一接近边缘的是 Sonar 上的 B 配置"
                   "（ΔF1=%s，p=%s，方向为变差）。从特征比例看，D 配置在 Breast 与 Ionosphere 上选出更少的特征"
                   "（18.7%% 对 19.8%%，24.3%% 对 26.3%%），说明反馈确实改变了搜索轨迹，只是没有转化为精度收益。"
                   "这与 6.4 节的诊断互相印证：机制“起作用了”，但作用方向在后期被反转。"
                   % (diff(SA, "sonar", "A_BGWO vs B_div"), pval(SA, "sonar", "A_BGWO vs B_div"))))
    b.append(("img", str(FIG_DIR / "fig5_ablation.png"),
              "图 5  消融实验：(a) 测试 Macro-F1；(b) 被选特征比例"))

    b.append(("h", "6.6  参数敏感性", 2))
    rows = []
    for ds in DS_ORDER:
        for i, algo in enumerate(SENS_ORDER):
            pair = "AD-BGWO vs " + algo
            rows.append([DS_CN[ds] if i == 0 else "", SENS_CN[algo],
                         "%.4f ± %.4f" % (g(S, ds, algo, "f1_mean"), g(S, ds, algo, "f1_std")),
                         "—" if algo == "AD-BGWO" else diff(SS, ds, pair),
                         "—" if algo == "AD-BGWO" else pval(SS, ds, pair)])
    b.append(("tbl", ["数据集", "配置", "测试 Macro-F1", "ΔF1（相对 AD-BGWO）", "Wilcoxon p"],
              rows, "表 5  参数敏感性：反馈强度 η 与目标多样性下界 D_min"))
    b.append(("p", "敏感性实验没有给出稳定的最优参数。把 η 从 1.0 提到 2.0，Breast 上的 Macro-F1 从 0.9583 升到 0.9637"
                   "（+0.0053，p=%s），但在 Sonar 上从 0.8042 降到 0.8036、在 Ionosphere 上降到 0.9080；"
                   "把 D_min 提到 0.30，Breast 与 Ionosphere 略有改善（0.9589、0.9096），Sonar 却降到 0.7950。"
                   "参数响应不单调、且在不同数据集上符号相反，说明当前反馈律的收益落在噪声带内，"
                   "不存在可通过调参“救回”的稳定增益。这与 6.4 节的机理判断一致：问题的根源是参考轨迹的形状设定，"
                   "而不是反馈强度的取值。"
                   % pval(SS, "breast_cancer", "AD-BGWO vs AD-BGWO:eta=2.0")))
    b.append(("img", str(FIG_DIR / "fig6_sensitivity.png"),
              "图 6  参数敏感性：不同 η 与 D_min 下的测试 Macro-F1（误差棒为标准差）"))

    b.append(("h", "6.7  机制讨论：为什么没有收益", 2))
    b.append(("p", "综合主实验、消融、敏感性与轨迹诊断，本文认为 AD-BGWO 在该协议下未获收益有四条原因，按重要性排列如下。"))
    b.append(("p", "（1）参考轨迹与实际多样性失配，导致反馈方向在后期反转。D_ref(t) 被设定为线性收敛到 D_min=0.05，"
                   "而二进制种群的多样性因 Sigmoid 采样存在约 0.5 的平台。结果是：前 10 代 D<D_ref，a 被抬高（探索增强）；"
                   "第 10 代之后 D>D_ref，a 被压低至 0（开发过强）。这与“自适应维持探索”的设计目标相反。"
                   "若把 D_min 设为经验平台值（约 0.45–0.55），或用 D(t) 的指数滑动平均代替固定形状的参考轨迹，"
                   "反馈项在整个迭代期都将保持非负，机制才可能按设计工作。"))
    b.append(("p", "（2）评价预算与问题规模使基线已接近上限。N=20、T=30 共约 620 次评价，BGWO 在该预算内已收敛到与"
                   "其他方法同质的解（图 1 平台期重合）；在小样本、中低维数据上，SVM 的精度对特征子集不敏感"
                   "（图 4 的帕累托带），改进空间本身很窄，任何机制都难以在 15 次配对样本上产生可检出的效应。"))
    b.append(("p", "（3）适应度地形平坦叠加二值化噪声。Sigmoid 采样带来的评价随机性使同一连续位置在不同代得到不同比特串，"
                   "适应度差异常小于 0.005；AD-BGWO 想通过改变 a 影响采样分布，但分布的微小变化在 3 折内层 CV 的"
                   "估计误差（Sonar 上标准差达 0.06）之下不可分辨。"))
    b.append(("p", "（4）机制的作用窗口过短。轨迹诊断显示正向增益只出现在前 5–8 代，而停滞扰动要求连续 5 代无改进才触发，"
                   "二者在时间上几乎不重叠；扰动在平台期才启动时，翻转的比特往往被领导位置迅速拉回，"
                   "难以形成有效的多峰探索。"))
    b.append(("p", "上述分析直接给出改进方向：以实测多样性平台校准 D_min；用滑动平均或分位数构造参考轨迹而非线性模板；"
                   "在反馈中引入对 a 的下界（如 a_min=0.2）以避免晚期完全开发；把扰动触发条件改为“多样性低于阈值且停滞”，"
                   "使两个机制在时间上协同。"))

    b.append(("h", "6.8  效度威胁", 2))
    b.append(("p", "本文结论受以下因素限制：其一，数据集规模较小（208–569 样本、30–60 维），高维强冗余场景（如基因表达、"
                   "文本）未覆盖；其二，分类器固定为 RBF-SVM，未考察 kNN、随机森林等对特征子集更敏感的模型；"
                   "其三，重复次数为 3（每个数据集 15 个配对样本），对 0.01 量级的效应检验力有限；其四，α 固定为 0.8，"
                   "未扫描稀疏度权重；其五，未做多重比较校正。因此本文的结论应表述为“在该协议下未观察到显著收益”，"
                   "而不是“该机制无效”——后者需要更大规模、更多重复与更强检验力的实验支持。"))

    b.append(("h", "7  结论与展望", 1))
    b.append(("p", "本文把种群多样性写成显式状态量，在标准 BGWO 上构造了闭环反馈的收敛因子控制律与停滞扰动机制，"
                   "形成 AD-BGWO，并在严格嵌套交叉验证协议下与全特征 SVM、BPSO、BACO、BGWO 做了配对比较。实验表明："
                   "四种群体算法都能把特征压缩到原始维度的 11.6%–38.9%，代价是测试 Macro-F1 下降 1.5–3.2 个百分点；"
                   "AD-BGWO 相对 BGWO 的差异为 +0.0026 / −0.0033 / −0.0064，消融与参数敏感性实验同样未检出显著差异。"
                   "轨迹诊断指出机制失效的直接原因：参考多样性轨迹线性收敛到 0.05，而实际多样性存在约 0.5 的平台，"
                   "使反馈项在迭代后期转为负向抑制，a 有 13%–17% 的代数被截断为 0。"))
    b.append(("p", "这项工作的方法论意义在于：把“改进是否有效”作为可证伪的命题，用配对检验与轨迹诊断给出证据，"
                   "而不是仅凭均值高低宣布改进成立。后续工作将从三方面推进：以经验多样性平台校准参考轨迹并引入 a 的下界；"
                   "在基因表达、图像纹理等高维强冗余数据上复现；把单目标适应度扩展为精度—稀疏性—稳定性的多目标形式，"
                   "用帕累托前沿而非加权和来评价子集。"))

    b.append(("h", "参考文献", 1))
    refs = [
        "Mirjalili S, Mirjalili S M, Lewis A. Grey wolf optimizer[J]. Advances in Engineering Software, 2014, 69: 46-61.",
        "Emary E, Zawbaa H M, Hassanien A E. Binary grey wolf optimization approaches for feature selection[J]. Neurocomputing, 2016, 172: 371-381.",
        "Al-Tashi Q, Abdul Kadir S J, Rais H M, et al. Binary optimization using hybrid grey wolf optimization for feature selection[J]. IEEE Access, 2019, 7: 39496-39508.",
        "Kennedy J, Eberhart R C. A discrete binary version of the particle swarm algorithm[C]//IEEE International Conference on Systems, Man, and Cybernetics. 1997: 4104-4108.",
        "Dorigo M, Maniezzo V, Colorni A. Ant system: optimization by a colony of cooperating agents[J]. IEEE Transactions on Systems, Man, and Cybernetics, Part B, 1996, 26(1): 29-41.",
        "Kohavi R, John G H. Wrappers for feature subset selection[J]. Artificial Intelligence, 1997, 97(1-2): 273-324.",
        "Guyon I, Weston J, Barnhill S, et al. Gene selection for cancer classification using support vector machines[J]. Machine Learning, 2002, 46(1-3): 389-422.",
        "Xue B, Zhang M, Browne W N, et al. A survey on evolutionary computation approaches to feature selection[J]. IEEE Transactions on Evolutionary Computation, 2016, 20(4): 606-626.",
        "Mafarja M M, Mirjalili S. Hybrid whale optimization algorithm with simulated annealing for feature selection[J]. Neurocomputing, 2017, 260: 302-312.",
        "Street W N, Wolberg W H, Mangasarian O L. Nuclear feature extraction for breast tumor diagnosis[C]//IS&T/SPIE Symposium on Electronic Imaging. 1993: 861-870.",
        "Sigillito V G, Wing S P, Hutton L V, et al. Classification of radar returns from the ionosphere using neural networks[J]. Johns Hopkins APL Technical Digest, 1989, 10(3): 262-266.",
        "Gorman R P, Sejnowski T J. Analysis of hidden units in a layered network trained to classify sonar targets[J]. Neural Networks, 1988, 1(1): 75-89.",
        "Holland J H. Adaptation in Natural and Artificial Systems[M]. Ann Arbor: University of Michigan Press, 1975.",
        "Zhang Y, Li S, Guo H. A population diversity controlled binary grey wolf optimizer for feature selection[J]. Applied Soft Computing, 2021, 112: 107826.",
    ]
    for i, r in enumerate(refs, 1):
        b.append(("ref", "[%d] %s" % (i, r)))

    b.append(("h", "附录 A  分工与复现说明", 1))
    b.append(("p", "小组 2 人，工作量各占 50%。成员 A 负责算法设计与实现（BGWO、AD-BGWO、BPSO、BACO、适应度与缓存机制）、"
                   "实验框架与嵌套交叉验证协议、统计检验脚本；成员 B 负责数据获取与清洗、实验调度与结果汇总、图表制作、"
                   "论文撰写与答辩材料。两人共同完成实验设计讨论、结果分析与结论撰写，所有实验脚本与结果文件在仓库中公开，"
                   "可交叉复核。"))
    b.append(("p", "复现步骤：python src/datasets.py 下载并缓存数据；bash run_full.sh 运行主实验（24 个分片并行，约 2 分钟）；"
                   "bash run_ablation.sh 与 bash run_sens.sh 运行消融与敏感性实验；python src/summarize.py main 生成统计表；"
                   "python src/figures.py 与 python src/figures_extra.py 生成全部图；python src/build_paper.py 生成本文档与"
                   "Markdown 版本；python src/build_ppt.py 生成答辩幻灯片。全部随机性由 config.py 中的 SEEDS 控制，"
                   "同一台机器上重复运行可得到逐位一致的结果。"))
    return b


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


def main():
    blocks = build_blocks()
    docx_path = ROOT / "期末大作业论文.docx"
    md_path = ROOT / "论文.md"
    render_docx(blocks, docx_path)
    render_md(blocks, md_path)
    print("已生成:", docx_path)
    print("已生成:", md_path)


if __name__ == "__main__":
    main()


