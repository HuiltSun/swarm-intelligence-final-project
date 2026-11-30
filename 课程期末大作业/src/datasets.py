"""三个公开数据集的加载、缓存与下载（无网络时使用本地 csv）。

数据集：
  breast_cancer  WDBC 569x30   (sklearn 内置)
  ionosphere     351x34        (UCI id=52)
  sonar          208x60        (UCI id=151)
"""
import io
import zipfile
import urllib.request
from pathlib import Path

import numpy as np

from config import DATA_DIR

UCI = {
    "ionosphere": ("https://archive.ics.uci.edu/static/public/52/ionosphere.zip",
                   "ionosphere.data", ("g", "b")),
    "sonar": ("https://archive.ics.uci.edu/static/public/151/"
              "connectionist+bench+sonar+mines+vs+rocks.zip",
              "sonar.all-data", ("M", "R")),
}


def _csv_path(name):
    return DATA_DIR / (name + ".csv")


def _save_csv(name, X, y, feat):
    path = _csv_path(name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(feat) + ",label" + chr(10))
        for i in range(X.shape[0]):
            f.write(",".join("%.10g" % v for v in X[i]) + "," + str(int(y[i])) + chr(10))
    return path


def _load_csv(path):
    raw = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=float)
    return raw[:, :-1], raw[:, -1].astype(int)


def _download(name):
    url, member, labels = UCI[name]
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        blob = urllib.request.urlopen(req, timeout=45).read()
        zf = zipfile.ZipFile(io.BytesIO(blob))
        target = [n for n in zf.namelist() if n.lower().endswith(member.lower().split("/")[-1])]
        text = zf.read(target[0]).decode("utf-8", "ignore")
    except Exception as exc:                      # 离线回退
        raise RuntimeError("数据下载失败：" + name + " -> " + str(exc))

    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("@"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        vals = [float(p) for p in parts[:-1]]
        rows.append(vals + [1 if parts[-1].lower().startswith(labels[0].lower()) else 0])
    arr = np.array(rows, dtype=float)
    return arr[:, :-1], arr[:, -1].astype(int)


def load_dataset(name):
    """返回 (X: float ndarray, y: int ndarray, feature_names: list)。"""
    path = _csv_path(name)
    if path.exists():
        X, y = _load_csv(path)
    elif name == "breast_cancer":
        from sklearn.datasets import load_breast_cancer
        d = load_breast_cancer()
        X, y = np.asarray(d.data, float), np.asarray(d.target, int)
        feat = [n.replace(" ", "_") for n in d.feature_names]
        _save_csv(name, X, y, feat)
    else:
        X, y = _download(name)
        feat = ["f%02d" % (i + 1) for i in range(X.shape[1])]
        _save_csv(name, X, y, feat)
    feat = ["f%02d" % (i + 1) for i in range(X.shape[1])]
    return np.asarray(X, float), np.asarray(y, int), feat


def describe(name):
    X, y, _ = load_dataset(name)
    return {"dataset": name, "n_samples": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "n_classes": int(len(np.unique(y))),
            "class_balance": {int(c): int((y == c).sum()) for c in np.unique(y)}}


if __name__ == "__main__":
    for name in ("breast_cancer", "ionosphere", "sonar"):
        try:
            print(describe(name))
        except Exception as exc:
            print("FAIL", name, exc)
