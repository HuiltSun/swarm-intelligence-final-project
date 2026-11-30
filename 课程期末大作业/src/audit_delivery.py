# -*- coding: utf-8 -*-
"""交付一致性审计：论文 docx / 论文 md / 答辩 pptx 与 stats 文件的关键数字对照。"""
import json, re, sys
from pathlib import Path

ROOT = Path(".")
DOCX = ROOT / "期末大作业论文_BGWO-ALS.docx"
MD = ROOT / "论文_BGWO-ALS.md"
PPTX = ROOT / "期末大作业答辩_BGWO-ALS.pptx"

def docx_text(p):
    from docx import Document
    d = Document(str(p))
    parts = [x.text for x in d.paragraphs]
    for t in d.tables:
        for row in t.rows:
            for c in row.cells:
                parts.append(c.text)
    return "\n".join(parts)

def pptx_text(p):
    from pptx import Presentation
    pr = Presentation(str(p))
    parts = []
    for s in pr.slides:
        for sh in s.shapes:
            if sh.has_text_frame:
                parts.append(sh.text_frame.text)
            if getattr(sh, "has_table", False) and sh.has_table:
                for row in sh.table.rows:
                    for c in row.cells:
                        parts.append(c.text)
    return "\n".join(parts)

T = {"docx": docx_text(DOCX), "md": MD.read_text(encoding="utf-8"), "pptx": pptx_text(PPTX)}

stats = json.loads((ROOT / "results/stats_checks.json").read_text(encoding="utf-8"))
CMP = json.loads((ROOT / "results/stats_als.json").read_text(encoding="utf-8"))

TITLE = "二进制灰狼特征选择中的精英局部搜索机制"
# (标签, 字符串, 需要在哪些文件出现)
must = [
    ("标题", TITLE, ["docx", "md", "pptx"]),
    ("摘要差1 -0.0016", "-0.0016", ["docx", "md", "pptx"]),
    ("摘要差2 +0.0030", "+0.0030", ["docx", "md", "pptx"]),
    ("TOST p=0.021", "0.021", ["docx", "md", "pptx"]),
    ("MDE 0.0114", "0.0114", ["docx", "md", "pptx"]),
    ("MDE 0.0317", "0.0317", ["docx", "md", "pptx"]),
    ("特征数 27.5", "27.5", ["docx", "md", "pptx"]),
    ("BGWO F1 0.9584", "0.9584", ["docx", "md", "pptx"]),
    ("ALS F1 0.9568", "0.9568", ["docx", "md", "pptx"]),
    ("预算 630", "630", ["docx", "md", "pptx"]),
    ("配对单位 25", "25", ["docx", "md", "pptx"]),
    ("分工 50% / 50%", "50%", ["docx", "pptx"]),
]
forbidden = [
    ("旧表述 同预算不劣", "不劣于同预算"),
    ("旧表述 三数据集等价", "三个数据集均等价"),
    ("旧 MDE 0.0109 单元格", "| 0.0109 |"),
    ("旧 MDE 0.0304 单元格", "| 0.0304 |"),
    ("旧题目 自适应局部搜索二进制灰狼", "自适应局部搜索二进制灰狼"),
    ("命题 1 旧推论", "⇒ 记录最优不劣于同预算"),
]

rows, fails = [], 0
print("%-24s %-6s %-6s %-6s" % ("检查项", "docx", "md", "pptx"))
for label, s, where in must:
    cells = []
    for k in ("docx", "md", "pptx"):
        ok = s in T[k]
        cells.append("OK" if ok else ("—" if k not in where else "MISS"))
        if k in where and not ok:
            fails += 1
    print("%-24s %-6s %-6s %-6s" % (label, cells[0], cells[1], cells[2]))

print()
print("--- 禁止出现的旧表述 ---")
for label, s in forbidden:
    hits = [k for k in ("docx", "md", "pptx") if s in T[k]]
    print("%-28s %s" % (label, ("FAIL in " + ",".join(hits)) if hits else "OK"))
    fails += bool(hits)

# 数值回溯源：文档中的 -0.0016 / +0.0030 / -0.0050 与 stats_als 是否一致
pair = [(c["dataset"], c["a"], c["b"]) for c in CMP["comparisons"]]
als = [c for c in CMP["comparisons"] if c["a"] == "BGWO-ALS" and c["b"] == "BGWO_B"]
print()
print("--- stats_als.json 中 ALS vs BGWO 的配对差 ---")
for c in als:
    print("  %-14s mean_diff=%+.4f  p=%.4f  ci90=[%+.4f,%+.4f]"
          % (c["dataset"], c["mean_diff"], c["p_wilcoxon"], c["ci90_lo"], c["ci90_hi"]))
tost = {d["dataset"]: d for d in stats["tost"]}
mde = {d["dataset"]: d for d in stats["mde"]}
print("--- stats_checks.json TOST / MDE ---")
for ds in ("breast_cancer", "ionosphere", "sonar"):
    print("  %-14s p_tost=%.4f equivalent=%s  MDE=%.4f (sd=%.4f)"
          % (ds, tost[ds]["p_tost"], tost[ds]["equivalent"], mde[ds]["mde_f1"], mde[ds]["sd_diff"]))
sel = {(x["dataset"], x["a"]): x for x in stats["sel_comparisons"] if x["b"] == "BGWO_B"}
print("--- 特征数配对（ALS, 差值 = ALS − BGWO） ---")
for ds in ("breast_cancer", "ionosphere", "sonar"):
    x = sel[(ds, "BGWO-ALS")]
    print("  %-14s %.2f→%.2f  %+.2f (%+.1f%%)  CI[%+.2f,%+.2f]  p_holm=%s  dz=%+.2f"
          % (ds, x["mean_b"], x["mean_a"], x["mean_diff"], 100 * x["rel"],
             x["ci95_lo"], x["ci95_hi"], ("<0.001" if x["p_holm"] < 0.001 else "%.4f" % x["p_holm"]), x["cohen_dz"]))

print()
print("FAILS = %d" % fails)
sys.exit(0 if fails == 0 else 1)
