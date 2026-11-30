"""全局配置：数据集、算法参数、实验协议。"""
import os
from pathlib import Path

def _env_int(name, default):
    return int(os.environ.get(name, default))

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULT_DIR = ROOT / "results"
FIG_DIR = RESULT_DIR / "figures"

for _d in (DATA_DIR, RESULT_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------- 数据集 ----------
DATASETS = ["breast_cancer", "ionosphere", "sonar"]

# ---------- 实验协议 ----------
ALPHA = 0.8          # 适应度中分类性能权重
OUTER_FOLDS = 5      # 外层分层折数
INNER_FOLDS = 3      # 内层（适应度）分层折数
REPEATS = 5          # 外层划分重复次数（不同划分种子）
SEEDS = [11, 23, 37, 53, 71]  # 与 REPEATS 对应，保证各算法共享同一划分

# ---------- 算法参数 ----------
POP = _env_int("ABG_POP", 20)
ITERS = _env_int("ABG_ITERS", 30)
PROBLEMS = ["BGWO", "AD-BGWO", "BPSO", "BACO"]
ABLATION = ["A_BGWO", "B_div", "C_stag", "D_full"]

# 多样性反馈参数（AD-BGWO）
ETA = 1.0
D_MIN = 0.05
STAG_K = 5           # 连续停滞代数阈值
STAG_RATE = 0.10     # 扰动比特翻转概率
STAG_FRAC = 0.30     # 被扰动的最差个体比例

# BPSO
PSO_W, PSO_C1, PSO_C2 = 0.9, 1.6, 1.6
# BACO
ACO_RHO, ACO_ANTS = 0.15, 20
