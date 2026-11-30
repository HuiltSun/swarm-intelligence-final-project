"""诊断：记录 BGWO 与 AD-BGWO 的 a(t) 轨迹与多样性轨迹（每数据集 2 折）。"""
import json
import sys

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from config import ALPHA, DATASETS, INNER_FOLDS, OUTER_FOLDS, SEEDS
from datasets import load_dataset
from fitness import FoldFitness
from optimizers import run_algo

out = {}
for ds in DATASETS:
    X, y, _ = load_dataset(ds)
    skf = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEEDS[0])
    folds = list(skf.split(X, y))[:2]
    for algo in ["BGWO", "AD-BGWO"]:
        trajs = []
        for fold, (tr, te) in enumerate(folds):
            sc = StandardScaler().fit(X[tr])
            fit = FoldFitness(sc.transform(X[tr]), y[tr], ALPHA, INNER_FOLDS,
                              SEEDS[0] * 1000 + fold * 17 + 1)
            res = run_algo(algo, fit, X.shape[1], SEEDS[0] * 1000 + fold * 17 + 1)
            trajs.append(res["a_traj"])
        arr = np.array(trajs, float)
        out["%s|%s" % (ds, algo)] = {
            "a_mean": [round(float(v), 4) for v in arr.mean(axis=0)],
            "a_zero_frac": round(float((arr <= 1e-9).mean()), 3),
            "a_ge_1_frac": round(float((arr >= 1.0).mean()), 3),
        }
print(json.dumps(out, ensure_ascii=False, indent=1))
with open("results/diag_a.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
