# 课程期末大作业 · 二进制灰狼特征选择中的精英局部搜索机制：稀疏性收益与计算开销分析

2 人小组作业（各 50%）。**本仓库只包含源代码与 README**：数据集缓存、实验原始结果、论文与答辩稿都是可由这些脚本重新生成的本地产物，不进入版本库（见 `.gitignore`）。

英文题目：*Elite Local Search in Binary Grey Wolf Feature Selection: Analysis of Sparsity Benefits and Computational Cost*

## 仓库内容

| 路径 | 说明 |
| --- | --- |
| `src/` | 全部源码：参数配置、数据集、优化器、适应度、实验驱动、汇总统计、作图、文档渲染、交付审计（见下） |
| `run_als.sh` | 主实验入口（24 分片并行：8 方法 × 3 数据集 × 5 重复 × 5 折） |
| `README.md` | 本文档 |

## 本地产物（可由脚本生成，不入库）

| 路径 | 说明 |
| --- | --- |
| `期末大作业论文_BGWO-ALS.docx` | 正式论文（摘要、7 章正文、16 条参考文献、附录 A 分工与 21 天计划、附录 B 复现命令、附录 C 交付清单；8 表 4 图） |
| `论文_BGWO-ALS.md` | 论文 Markdown 版（同一数据源渲染，便于 diff 与快速预览） |
| `期末大作业答辩_BGWO-ALS.pptx` | 16 页答辩 PPT（16:9，8–10 分钟） |
| `大作业实验演示.html` | 单文件可交互演示页（`src/build_demo_html.py` 生成，`file://` 直接打开） |
| `复现报告_GWO.md` | GWO 原论文连续基准函数的**部分实验复现**报告（含核对清单） |
| `data/` | 三个 UCI 数据集的本地 CSV 缓存（`src/datasets.py` 下载） |
| `results/` | 主实验原始行 `runs_als.csv`、汇总 `summary_als.csv`、配对统计 `stats_als.json`、复核 `sel_stats.csv`/`stats_checks.json`、`figures/` |
| 仓库外的 `交付物/` | 论文、答辩稿、前期 AD-BGWO 版本与旧版 13 页答辩稿的归档 |

## 目录结构

```
swarm-intelligence-final-project/
├─ src/
│  ├─ config.py            全局参数：数据集、N/T、预算 BUDGET=630、种子 5 个、α=0.8、路径
│  ├─ datasets.py          UCI 数据集下载与缓存（含 sklearn 内置 fallback）
│  ├─ optimizers.py        bgwo_core / bgwo_budget（LGWO 预算版 + 局部搜索）/ bpso_budget / baco_budget；ALGOS 注册表
│  ├─ fitness.py           嵌套 CV 适应度（折内缓存，命中不消耗预算）
│  ├─ experiment.py        外层 5 折 × 5 重复实验主体，支持 --algo/--dataset/--shard/--shards
│  ├─ merge_parts.py       分片结果合并（按 dataset,algo,repeat,fold 去重）
│  ├─ summarize_als.py     主汇总：均值/CI/配对 Wilcoxon/Holm/TOST/MDE → summary_als.csv、stats_als.json
│  ├─ stats_checks.py      三项复核：特征数配对检验、TOST/MDE 复核、预算与时间分解 → sel_stats.csv、stats_checks.json
│  ├─ figures_als.py       图 1–4（主结果、归一化预算收敛、局部搜索诊断、相对 BGWO 的配对差值）
│  ├─ gwo_original.py      GWO 原论文连续域实现 + 6 个基准函数
│  ├─ replicate_gwo.py     原论文基准复现驱动（N=30、T=500、30 次运行）
│  ├─ docx_render.py       Word/Markdown 渲染库（不依赖任何实验数据）
│  ├─ ppt_render.py        PPT 布局与绘图 helper（不依赖实验数据）
│  ├─ build_paper_als.py   生成论文 docx + md（数字全部从 results/ 读取）
│  ├─ build_demo_html.py   生成单文件可交互演示页（读取 results/ 与模板）
│  ├─ demo_template.html   演示页模板（无外部依赖）
│  ├─ build_ppt_als.py     旧版 13 页 pptx 生成脚本（存档参考）
│  └─ audit_delivery.py    交付一致性审计：docx/md/pptx 与 stats 文件的关键数字、旧表述残留
└─ run_als.sh              主实验（24 分片并行，8 方法 × 3 数据集 × 5 重复 × 5 折）
```

## 快速复现

环境：Python 3.13 + numpy + scikit-learn + matplotlib（实验与作图）；生成文档另需 python-docx / python-pptx。

```bash
cd swarm-intelligence-final-project
python src/datasets.py                    # 下载并缓存三个 UCI 数据集
bash run_als.sh                           # 主实验：8 方法 × 3 数据集 × 5 重复 × 5 折 = 600 行
python src/summarize_als.py               # 汇总 + 配对统计 -> summary_als.csv / stats_als.json
python src/stats_checks.py                # 特征数配对 / TOST+MDE / 预算与时间复核
python src/figures_als.py                 # 图 1–4
python src/replicate_gwo.py               # GWO 原论文连续基准复现（约 10 s）
python src/build_paper_als.py             # 论文 docx + md
python src/build_demo_html.py             # 单文件可交互演示页
python src/audit_delivery.py              # 一致性审计，期望 FAILS = 0
```

> Windows 下若进程池被沙箱拦截（`WinError 5`），实验脚本采用“多进程分片 + 合并”方案：`run_als.sh` 启动 24 个独立 Python 进程，各写 `runs_als_part<k>.csv`，最后由 `merge_parts.py` 合并。全量主实验在本机约 6 分钟（每折 10–11 s）。

## 方法要点

**BGWO 基线**：`S(x)=1/(1+e^-x)`，`X_bin[j]=1 ⇔ rand<S(X[j])`；适应度 `J=α(1−macroF1)+(1−α)|X|/d`，α=0.8，分类器 RBF-SVM，内层 3 折评价。

**BGWO-ALS（本文模型）**：
- 一邻域 `N1(X)={X ⊕ e_j}`（Hamming 距离恰为 1），只在 α 精英上做局部搜索；
- **first-improvement**：随机排列特征索引逐个翻转，一旦严格改善即接受并结束本轮，只接受严格改善，跳过空子集；
- 统一评价预算 `Bmax=630`（全局 + 局部共享，缓存命中不消耗预算），因此“局部精修”与“少几代全局搜索”在预算上等价；
- 自适应触发：停滞 `g(t) ≥ 5` 且距上次局部搜索 ≥ 5 代才启动，每次完成后重置停滞计数；
- 接受后把最差个体替换为局部解（连续分量置 ±3）并重排 α/β/δ。

**评价协议**：外层 StratifiedKFold(5) × 5 个预设种子（11、23、37、53、71），内层 3 折；测试折不参与任何选择；配对单位 (重复, 折) 共 25 个；Wilcoxon 符号秩、Holm 校正（族内 7 个对手）、TOST 等价检验（δ=0.01）、MDE（α=0.05、power=0.80）。

## 主要结果（测试集 Macro-F1，n=25 配对单位均值）

| 数据集 | SVM 全特征 | BGWO | LS-fix | LS-stag | **BGWO-ALS** | BPSO | BACO |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Breast Cancer (WDBC) | **0.9721** | 0.9584 | 0.9565 | 0.9559 | 0.9568 | 0.9530 | 0.9551 |
| Ionosphere | **0.9346** | 0.9065 | 0.9038 | 0.9044 | 0.9095 | 0.9032 | 0.9022 |
| Sonar | **0.8340** | 0.8126 | 0.8123 | 0.8010 | 0.8076 | 0.8003 | 0.7870 |

- **精度**：BGWO-ALS − BGWO = −0.0016 / +0.0030 / −0.0050，p = 0.677 / 0.546 / 0.689，Holm 后均不显著；仅 Breast Cancer 在 ±0.01 界内通过 TOST（p=0.021），另两个数据集只能表述为“未证明等价，也未检出显著差异”。
- **稀疏性**：Breast Cancer 特征数 5.96 → 4.32（−1.64，−27.5%，95% CI [−2.17, −1.11]，Holm p<0.001，dz=−1.27，19 减/0 增/6 平）——唯一有统计支持的收益；Ionosphere −0.48（p=0.080）、Sonar −0.72（p=0.177）均不显著。
- **开销**：局部搜索评价 25.1–28.5 次（占预算 4.0%–4.5%），为固定间隔/非 first-improvement 变体的 12%–22%；总评价次数恒为 630；运行时间差方向随数据集不一致，只作参考，不作效率证据。
- **MDE**：0.0114 / 0.0191 / 0.0317（当前设计的检测能力，不是真实效应的上限）。

**结论**：精英局部搜索未能在三个数据集上带来可确认的分类精度提升，但在 Breast Cancer 上实现了具有统计支持的特征数量减少，同时 first-improvement 显著降低局部搜索开销。收益具有数据集依赖性，稀疏化不必然转化为性能改善；BGWO-ALS 更适合作为低开销的条件性特征精修机制，而非普遍提高分类精度的算法。“高维更有效”目前只是待检验假设，未在本文中验证。

## 说明

实验结果为真实运行所得，未做挑选或修饰：所有种子、参数与脚本都在仓库内，原始行级结果可由上述命令重新生成并逐位复现；阴性结果按课程要求如实保留，并给出机制解释（论文 6.8 节四条）。前期 AD-BGWO 版本完整保留在本地 `交付物/legacy-adbgwo/`，与最终模型彻底区分，不参与结论。
