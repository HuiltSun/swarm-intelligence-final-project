"""适应度评价：RBF-SVM + 内层分层 3 折交叉验证。

J(X) = alpha * (1 - macroF1) + (1 - alpha) * |X| / d
输入特征已在外层训练折上做过标准化（无标签信息泄漏）。
"""
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC


class FoldFitness:
    def __init__(self, X_tr, y_tr, alpha, inner_folds, seed, c=1.0):
        self.X_tr = np.asarray(X_tr, float)
        self.y_tr = np.asarray(y_tr, int)
        self.alpha = float(alpha)
        self.dim = self.X_tr.shape[1]
        self.c = c
        skf = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
        self.splits = list(skf.split(self.X_tr, self.y_tr))
        self.cache = {}
        self.evals = 0
        self.hits = 0

    def __call__(self, mask):
        mask = np.asarray(mask).astype(np.int8)
        key = np.packbits(mask.astype(np.uint8)).tobytes()
        hit = self.cache.get(key)
        if hit is not None:
            self.hits += 1
            return hit
        k = int(mask.sum())
        if k == 0:
            val = 1.0
        else:
            Xs = self.X_tr[:, mask.astype(bool)]
            scores = []
            for tr, va in self.splits:
                clf = SVC(kernel="rbf", C=self.c, gamma="scale")
                clf.fit(Xs[tr], self.y_tr[tr])
                scores.append(f1_score(self.y_tr[va], clf.predict(Xs[va]),
                                       average="macro", zero_division=0))
            val = self.alpha * (1.0 - float(np.mean(scores))) + \
                  (1.0 - self.alpha) * (k / float(self.dim))
        self.cache[key] = val
        self.evals += 1
        return val
