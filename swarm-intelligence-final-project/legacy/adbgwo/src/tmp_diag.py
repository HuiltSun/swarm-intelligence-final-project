
import sys, numpy as np
sys.path.insert(0, "src")
from datasets import load_dataset
from fitness import FoldFitness
from optimizers import bgwo_core, diversity
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

X, y, _ = load_dataset("breast_cancer")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=11)
tr, te = next(iter(skf.split(X, y)))
sc = StandardScaler().fit(X[tr]); Xtr = sc.transform(X[tr])
f1 = FoldFitness(Xtr, y[tr], 0.8, 3, 11001)
f2 = FoldFitness(Xtr, y[tr], 0.8, 3, 11001)
r1 = bgwo_core(f1, X.shape[1], np.random.default_rng(11001), False, False, pop=20, iters=10)
r2 = bgwo_core(f2, X.shape[1], np.random.default_rng(11001), True, False, pop=20, iters=10)
print("base  best", round(r1["best_fit"],5), "k=", int(r1["best_mask"].sum()))
print("div   best", round(r2["best_fit"],5), "k=", int(r2["best_mask"].sum()))
print("same mask:", np.array_equal(r1["best_mask"], r2["best_mask"]))
print("div curve base:", [round(x,3) for x in r1["diversity"]])
print("div curve adap:", [round(x,3) for x in r2["diversity"]])
print("hist base:", [round(x,4) for x in r1["history"]])
print("hist adap:", [round(x,4) for x in r2["history"]])
print("evals", f1.evals, f2.evals)
