# 群体智能计算 · 课程期末大作业

本仓库是「群体智能计算」课程期末大作业的代码仓库，**只收录源代码与说明文档**：数据集缓存、实验原始结果、论文与答辩稿均由仓库内脚本生成，保存在本地、不进入版本库。

## 作业信息

| 项目 | 内容 |
| --- | --- |
| 中文题目 | 二进制灰狼特征选择中的精英局部搜索机制：稀疏性收益与计算开销分析 |
| 英文题目 | *Elite Local Search in Binary Grey Wolf Feature Selection: Analysis of Sparsity Benefits and Computational Cost* |
| 课程 | 群体智能计算（人工智能 2304 班） |
| 形式 | 2 人小组作业（各 50%） |
| 核心结论 | 精英局部搜索不是精度提升器，而是低开销、不降级、条件性稀疏化的精修算子 |

## 仓库结构

```
.
├─ swarm-intelligence-final-project/
│  ├─ README.md         完整文档：方法、实验协议、结果表、复现步骤
│  ├─ run_als.sh        主实验入口（24 分片并行）
│  └─ src/              全部源码（17 个 Python 模块 + 1 个 HTML 模板）
└─ .gitignore           只纳入代码与 README 的规则
```

## 快速开始

```bash
cd swarm-intelligence-final-project
python src/datasets.py        # 下载并缓存三个 UCI 数据集
bash run_als.sh               # 主实验：8 方法 × 3 数据集 × 5 重复 × 5 折
python src/summarize_als.py   # 汇总 + 配对统计
python src/stats_checks.py    # 特征数 / TOST / MDE / 预算复核
python src/figures_als.py     # 图 1–4
python src/build_paper_als.py # 论文 docx + md
python src/build_demo_html.py # 单文件可交互演示页
```

环境：Python 3.13 + numpy / scikit-learn / matplotlib；生成文档另需 python-docx。

## 设计约定

- **只提交代码与 README**：`data/`、`results/`、`*.docx`、`*.pptx`、`*.md`（除 README）与本地交付物归档均在 `.gitignore` 中，仓库历史不携带二进制产物。
- **统一评价预算**：所有方法共享 `Bmax = 630` 次分类器评价，不靠多评价换精度。
- **评价协议**：外层分层 5 折 × 5 个固定种子，内层 3 折；25 个 (重复, 折) 配对单位；Wilcoxon 符号秩 + Holm 校正 + TOST 等价检验 + MDE。
- **可复现**：种子、参数与脚本全部在仓库内，结果可由上述命令逐位重建。

完整的方法推导、结果表与参数说明见 [swarm-intelligence-final-project/README.md](swarm-intelligence-final-project/README.md)。
