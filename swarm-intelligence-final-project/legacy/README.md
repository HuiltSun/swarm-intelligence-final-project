# legacy/adbgwo —— 前期 AD-BGWO 版本存档

本目录保存项目第一版模型 **AD-BGWO（基于种群多样性自适应控制的二进制灰狼优化）** 的全部交付物，只作研究历史留证，**不参与最终交付结论**。最终模型为 BGWO-ALS，见上一级目录。

## 版本关系

| 版本 | 创新点 | 实验结论 | 状态 |
| --- | --- | --- | --- |
| AD-BGWO | 多样性度量 `D(t)` 反馈调收敛因子 a + 参考轨迹 `D_ref(t)` + 停滞扰动 | 三个数据集上相对 BGWO 的 Macro-F1 差 +0.0026 / −0.0033 / −0.0064，p=0.55/0.98/0.48，均不显著；诊断发现 a 在第 10 代后因 `D>D_ref` 转负并 13%–17% 的代数被截断为 0 | **已冻结为历史机制**，作为 BGWO-ALS 的研究动机 |
| BGWO-ALS | α 精英一邻域局部搜索 + first-improvement + 统一预算 630 + 停滞触发 | 精度未获支持；Breast Cancer 特征数显著减少（−27.5%，Holm p<0.001）；局部搜索开销为全扫描的 12%–22% | **最终模型** |

## 目录内容

```
legacy/adbgwo/
├─ docs/     期末大作业论文.docx、论文.md、期末大作业答辩.pptx（12 页）、Doc.md（原始任务书）、方案修改建议.md（D1–D7 修改方向）
├─ src/      build_paper.py、build_ppt.py、ablation.py、sensitivity.py、figures_extra.py、summarize.py、diag_a.py、tmp_diag.py
├─ scripts/  run_full.sh、run_ablation.sh、run_sens.sh（24 分片方案）
├─ results/  runs_main.csv、summary_main.csv、stats_main.json、runs_ablation.csv、summary_ablation.csv、stats_ablation.json、runs_sens.csv、summary_sens.csv、stats_sens.json、diag_a.json、curves_*.json
└─ figures/  fig1_convergence.png … fig6_sensitivity.png
```

## 与最终版本的三点差异（避免混用）

1. **渲染依赖已拆分**：最终论文生成器 `src/build_paper_als.py` 只依赖 `src/docx_render.py`（纯渲染，无实验数据依赖），因此本目录的 `build_paper.py` 被整体移出后，最终交付仍可独立重建。
2. **统计口径不同**：AD-BGWO 用 15 个配对单位（3 重复 × 5 折）与 2.802·sd/√n 的近似 MDE；BGWO-ALS 用 25 个配对单位（5 重复 × 5 折）、精确的 MDE 功效公式与 TOST 等价检验。两套数字不可交叉引用。
3. **结论不可混用**：AD-BGWO 的“多样性反馈”与 BGWO-ALS 的“精英局部搜索”是两种不同机制；前者的阴性结果只作为动机，不能作为后者的证据。

## 复现（仅历史用途）

```bash
cd legacy/adbgwo && cd ../..            # 回到项目根后按旧脚本运行（数据依赖 results/ 内旧文件）
bash legacy/adbgwo/scripts/run_full.sh  # 需要先把 scripts 与 src 复制回项目根目录
```

旧脚本中的相对路径按项目根目录书写，直接原地运行会找不到文件；需要复现历史结果时，把 `legacy/adbgwo/src/*.py` 与 `scripts/*.sh` 复制回 `src/` 与项目根，再按旧命令执行。最终交付不需要这一步。
