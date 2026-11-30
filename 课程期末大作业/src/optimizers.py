"""四种二进制搜索器：BGWO / AD-BGWO / BPSO / BACO（统一接口）。

run_* 返回 dict：
    best_mask  最优特征子集 (int8)
    best_fit   最优适应度
    history    每代结束时的全局最优适应度（长度 = iters + 1）
    diversity  每代结束时的种群多样性 D(t)（长度 = iters + 1）
    evals      适应度评价次数
"""
import time
import numpy as np

from config import (POP, ITERS, ETA, D_MIN, STAG_K, STAG_RATE, STAG_FRAC,
                    PSO_W, PSO_C1, PSO_C2, ACO_RHO, ACO_ANTS)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def diversity(masks):
    p = np.asarray(masks, float).mean(axis=0)
    return float(np.mean(4.0 * p * (1.0 - p)))


def bgwo_core(fitness, dim, rng, use_div=False, use_stag=False,
              pop=POP, iters=ITERS, eta=None, d_min=None):
    eta = ETA if eta is None else eta
    d_min = D_MIN if d_min is None else d_min
    t0 = time.time()
    X = rng.uniform(-4.0, 4.0, size=(pop, dim))
    masks = (sigmoid(X) > rng.random((pop, dim))).astype(np.int8)
    fits = np.array([fitness(m) for m in masks], float)

    order = np.argsort(fits, kind="stable")[:3]
    Xa, Xb, Xd = X[order[0]].copy(), X[order[1]].copy(), X[order[2]].copy()
    fa, fb, fd = float(fits[order[0]]), float(fits[order[1]]), float(fits[order[2]])
    best_mask = masks[order[0]].copy()
    best_fit = fa
    d0 = diversity(masks)
    hist, divs, a_traj = [best_fit], [d0], []
    stag = 0

    for t in range(iters):
        D = diversity(masks)
        progress = t / float(iters)
        a = 2.0 * (1.0 - progress)
        if use_div:
            d_ref = d_min + (d0 - d_min) * (1.0 - progress)
            a = float(np.clip(a + eta * (d_ref - D), 0.0, 2.0))
        a_traj.append(a)

        for i in range(pop):
            r1, r2 = rng.random(dim), rng.random(dim)
            A1, C1 = 2.0 * a * r1 - a, 2.0 * r2
            X1 = Xa - A1 * np.abs(C1 * Xa - X[i])
            r1, r2 = rng.random(dim), rng.random(dim)
            A2, C2 = 2.0 * a * r1 - a, 2.0 * r2
            X2 = Xb - A2 * np.abs(C2 * Xb - X[i])
            r1, r2 = rng.random(dim), rng.random(dim)
            A3, C3 = 2.0 * a * r1 - a, 2.0 * r2
            X3 = Xd - A3 * np.abs(C3 * Xd - X[i])
            X[i] = (X1 + X2 + X3) / 3.0

        masks = (sigmoid(X) > rng.random((pop, dim))).astype(np.int8)
        fits = np.array([fitness(m) for m in masks], float)

        improved = False
        for i in range(pop):
            if fits[i] < fa:
                fd, Xd = fb, Xb.copy()
                fb, Xb = fa, Xa.copy()
                fa, Xa = float(fits[i]), X[i].copy()
                improved = True
            elif fits[i] < fb:
                fd, Xd = fb, Xb.copy()
                fb, Xb = float(fits[i]), X[i].copy()
                improved = True
            elif fits[i] < fd:
                fd, Xd = float(fits[i]), X[i].copy()
                improved = True
            if fits[i] < best_fit - 1e-12:
                best_fit = float(fits[i])
                best_mask = masks[i].copy()
                improved = True

        stag = 0 if improved else stag + 1
        if use_stag and stag >= STAG_K:
            n_bad = max(1, int(round(pop * STAG_FRAC)))
            for i in np.argsort(fits)[-n_bad:]:
                flip = rng.random(dim) < STAG_RATE
                if not flip.any():
                    continue
                m = masks[i].copy()
                m[flip] = 1 - m[flip]
                if m.sum() == 0:
                    m[rng.integers(0, dim)] = 1
                masks[i] = m
                X[i][flip] = np.where(m[flip] > 0, 3.0, -3.0)
                fits[i] = fitness(m)
                if fits[i] < best_fit - 1e-12:
                    best_fit, best_mask = float(fits[i]), m.copy()
            stag = 0

        hist.append(best_fit)
        divs.append(diversity(masks))

    return {"best_mask": best_mask, "best_fit": float(best_fit),
            "history": hist, "diversity": divs, "a_traj": a_traj,
            "evals": int(fitness.evals), "time": time.time() - t0}


def bpso_core(fitness, dim, rng, pop=POP, iters=ITERS):
    t0 = time.time()
    V = rng.uniform(-1.0, 1.0, size=(pop, dim))
    M = (rng.random((pop, dim)) < 0.5).astype(np.int8)
    fits = np.array([fitness(m) for m in M], float)
    pbest, pfits = M.copy(), fits.copy()
    g = int(np.argmin(fits))
    gbest, gfit = M[g].copy(), float(fits[g])
    hist, divs = [gfit], [diversity(M)]

    for t in range(iters):
        w = PSO_W - 0.4 * (t / float(iters))
        r1, r2 = rng.random((pop, dim)), rng.random((pop, dim))
        V = w * V + PSO_C1 * r1 * (pbest - M) + PSO_C2 * r2 * (gbest - M)
        V = np.clip(V, -4.0, 4.0)
        M = (sigmoid(V) > rng.random((pop, dim))).astype(np.int8)
        empty = M.sum(axis=1) == 0
        if empty.any():
            M[empty, rng.integers(0, dim, size=int(empty.sum()))] = 1
        fits = np.array([fitness(m) for m in M], float)
        better = fits < pfits
        pbest[better] = M[better]
        pfits[better] = fits[better]
        g = int(np.argmin(pfits))
        if pfits[g] < gfit:
            gfit, gbest = float(pfits[g]), pbest[g].copy()
        hist.append(gfit)
        divs.append(diversity(M))

    return {"best_mask": gbest, "best_fit": gfit, "history": hist,
            "diversity": divs, "evals": int(fitness.evals),
            "time": time.time() - t0}


def baco_core(fitness, dim, rng, ants=ACO_ANTS, iters=ITERS):
    t0 = time.time()
    tau = np.full(dim, 0.5)
    best_mask, best_fit = None, np.inf
    hist, divs = [], []

    for t in range(iters):
        masks = (rng.random((ants, dim)) < tau).astype(np.int8)
        empty = masks.sum(axis=1) == 0
        if empty.any():
            masks[empty, rng.integers(0, dim, size=int(empty.sum()))] = 1
        fits = np.array([fitness(m) for m in masks], float)

        i = int(np.argmin(fits))
        if fits[i] < best_fit:
            best_fit, best_mask = float(fits[i]), masks[i].copy()

        lo, hi = float(fits.min()), float(fits.max())
        quality = 1.0 - (fits - lo) / (hi - lo + 1e-12)
        tau = (1.0 - ACO_RHO) * tau + ACO_RHO * (quality[:, None] * masks).mean(axis=0)
        tau[best_mask.astype(bool)] = np.minimum(0.98, tau[best_mask.astype(bool)] + 0.05)
        tau = np.clip(tau, 0.02, 0.98)

        hist.append(best_fit)
        divs.append(diversity(masks))

    return {"best_mask": best_mask, "best_fit": float(best_fit), "history": hist,
            "diversity": divs, "evals": int(fitness.evals),
            "time": time.time() - t0}


ALGOS = {
    "BGWO": lambda f, d, r: bgwo_core(f, d, r, False, False),
    "AD-BGWO": lambda f, d, r: bgwo_core(f, d, r, True, True),
    "A_BGWO": lambda f, d, r: bgwo_core(f, d, r, False, False),
    "B_div": lambda f, d, r: bgwo_core(f, d, r, True, False),
    "C_stag": lambda f, d, r: bgwo_core(f, d, r, False, True),
    "D_full": lambda f, d, r: bgwo_core(f, d, r, True, True),
    "BPSO": bpso_core,
    "BACO": baco_core,
}


def run_algo(name, fitness, dim, seed):
    """支持 "AD-BGWO:eta=0.5:d_min=0.15" 形式的参数化写法（敏感性分析用）。"""
    rng = np.random.default_rng(seed)
    if name in ALGOS:
        return ALGOS[name](fitness, dim, rng)
    if name.startswith("AD-BGWO:"):
        kv = dict(part.split("=", 1) for part in name.split(":")[1:] if "=" in part)
        return bgwo_core(fitness, dim, rng, True, True,
                         eta=float(kv["eta"]) if "eta" in kv else None,
                         d_min=float(kv["d_min"]) if "d_min" in kv else None)
    raise KeyError("未知算法: " + name)

# =====================================================================
# 统一评价预算版本（B = 630），BGWO-ALS 主线使用
# =====================================================================
BUDGET = 630          # Bmax：全局搜索 + 局部搜索共享的新增适应度评价预算
LS_G = 5              # 停滞触发阈值 G
LS_GAP = 5            # 两次局部搜索之间的最小代数间隔
LS_CAP_ALS = 15       # BGWO-ALS 单次局部搜索的评价上限（first-improvement）
FIX_INTERVAL = 5      # 固定触发消融（E1）的间隔


def _leaders_of(fits, masks):
    order = np.argsort(np.where(np.isfinite(fits), fits, np.inf), kind="stable")
    return order


def local_search_alpha(fitness, dim, rng, mask, fit, budget, cap, first_improve):
    """一位邻域局部搜索：只接受严格改善的邻居；cap 为本次评价上限。"""
    order = rng.permutation(dim)
    best_m, best_f = mask.copy(), float(fit)
    tried = 0
    for j in order:
        if fitness.evals >= budget or tried >= cap:
            break
        cand = mask.copy()
        cand[j] = 1 - cand[j]
        if int(cand.sum()) == 0:
            continue
        tried += 1
        f = float(fitness(cand))
        if f < best_f - 1e-12:
            best_m, best_f = cand, f
            if first_improve:
                break
    return best_m, best_f, tried


def bgwo_budget(fitness, dim, rng, budget=BUDGET, pop=POP, use_ls=False,
                trigger="stag", first_improve=False, ls_cap=None,
                g_stag=LS_G, min_gap=LS_GAP, fixed_interval=FIX_INTERVAL):
    t0 = time.time()
    if ls_cap is None:
        ls_cap = dim
    X = rng.uniform(-4.0, 4.0, size=(pop, dim))
    masks = (sigmoid(X) > rng.random((pop, dim))).astype(np.int8)
    fits = np.full(pop, np.inf)
    for i in range(pop):
        if fitness.evals >= budget:
            break
        fits[i] = float(fitness(masks[i]))
    idx = _leaders_of(fits, masks)
    Xa, Xb, Xd = X[idx[0]].copy(), X[idx[1]].copy(), X[idx[2]].copy()
    best_mask, best_fit = masks[idx[0]].copy(), float(fits[idx[0]])
    hist, divs = [best_fit], [diversity(masks)]
    stag, gens, last_ls = 0, 0, -10 ** 9
    ls_triggers = ls_evals = ls_accepts = 0
    ls_delta_sum = 0.0

    while fitness.evals < budget:
        gens += 1
        progress = min(1.0, fitness.evals / float(budget))
        a = 2.0 * (1.0 - progress)
        for i in range(pop):
            r1, r2 = rng.random(dim), rng.random(dim)
            A1, C1 = 2.0 * a * r1 - a, 2.0 * r2
            X1 = Xa - A1 * np.abs(C1 * Xa - X[i])
            r1, r2 = rng.random(dim), rng.random(dim)
            A2, C2 = 2.0 * a * r1 - a, 2.0 * r2
            X2 = Xb - A2 * np.abs(C2 * Xb - X[i])
            r1, r2 = rng.random(dim), rng.random(dim)
            A3, C3 = 2.0 * a * r1 - a, 2.0 * r2
            X3 = Xd - A3 * np.abs(C3 * Xd - X[i])
            X[i] = (X1 + X2 + X3) / 3.0

        masks = (sigmoid(X) > rng.random((pop, dim))).astype(np.int8)
        stag_improved = False
        for i in range(pop):
            if fitness.evals >= budget:
                break
            fits[i] = float(fitness(masks[i]))
            if fits[i] < best_fit - 1e-12:
                best_fit, best_mask = float(fits[i]), masks[i].copy()
                stag_improved = True

        idx = _leaders_of(fits, masks)
        Xa, Xb, Xd = X[idx[0]].copy(), X[idx[1]].copy(), X[idx[2]].copy()
        stag = 0 if stag_improved else stag + 1

        trig = False
        if use_ls and fitness.evals < budget:
            if trigger == "fixed":
                trig = (gens % fixed_interval == 0)
            else:
                trig = (stag >= g_stag and gens - last_ls >= min_gap)
        if trig:
            ls_triggers += 1
            last_ls = gens
            new_m, new_f, tried = local_search_alpha(
                fitness, dim, rng, best_mask, best_fit, budget, ls_cap, first_improve)
            ls_evals += tried
            if new_f < best_fit - 1e-12:
                ls_accepts += 1
                ls_delta_sum += best_fit - new_f
                best_fit, best_mask = new_f, new_m.copy()
                worst = int(np.argsort(np.where(np.isfinite(fits), fits, -np.inf))[-1])
                masks[worst] = new_m
                X[worst] = np.where(new_m > 0, 3.0, -3.0)
                fits[worst] = new_f
            stag = 0

        hist.append(best_fit)
        divs.append(diversity(masks))

    return {"best_mask": best_mask, "best_fit": float(best_fit), "history": hist,
            "diversity": divs, "evals": int(fitness.evals),
            "hits": int(getattr(fitness, "hits", 0)),
            "ls_triggers": ls_triggers, "ls_evals": ls_evals,
            "ls_accepts": ls_accepts, "ls_delta_sum": float(ls_delta_sum),
            "gens": gens, "time": time.time() - t0}


def bpso_budget(fitness, dim, rng, budget=BUDGET, pop=POP):
    t0 = time.time()
    V = rng.uniform(-1.0, 1.0, size=(pop, dim))
    M = (rng.random((pop, dim)) < 0.5).astype(np.int8)
    fits = np.full(pop, np.inf)
    for i in range(pop):
        if fitness.evals >= budget:
            break
        fits[i] = float(fitness(M[i]))
    pbest, pfits = M.copy(), fits.copy()
    g = int(np.argmin(pfits))
    gbest, gfit = M[g].copy(), float(pfits[g])
    hist, divs = [gfit], [diversity(M)]
    while fitness.evals < budget:
        progress = min(1.0, fitness.evals / float(budget))
        w = PSO_W - 0.4 * progress
        r1, r2 = rng.random((pop, dim)), rng.random((pop, dim))
        V = w * V + PSO_C1 * r1 * (pbest - M) + PSO_C2 * r2 * (gbest - M)
        V = np.clip(V, -4.0, 4.0)
        M = (sigmoid(V) > rng.random((pop, dim))).astype(np.int8)
        empty = M.sum(axis=1) == 0
        if empty.any():
            M[empty, rng.integers(0, dim, size=int(empty.sum()))] = 1
        for i in range(pop):
            if fitness.evals >= budget:
                break
            fits[i] = float(fitness(M[i]))
        better = fits < pfits
        pbest[better] = M[better]
        pfits[better] = fits[better]
        g = int(np.argmin(pfits))
        if pfits[g] < gfit:
            gfit, gbest = float(pfits[g]), pbest[g].copy()
        hist.append(gfit)
        divs.append(diversity(M))
    return {"best_mask": gbest, "best_fit": gfit, "history": hist, "diversity": divs,
            "evals": int(fitness.evals), "hits": int(getattr(fitness, "hits", 0)),
            "time": time.time() - t0}


def baco_budget(fitness, dim, rng, budget=BUDGET, ants=ACO_ANTS):
    t0 = time.time()
    tau = np.full(dim, 0.5)
    best_mask, best_fit = None, np.inf
    hist, divs = [], []
    while fitness.evals < budget:
        masks = (rng.random((ants, dim)) < tau).astype(np.int8)
        empty = masks.sum(axis=1) == 0
        if empty.any():
            masks[empty, rng.integers(0, dim, size=int(empty.sum()))] = 1
        fits = np.full(ants, np.inf)
        for i in range(ants):
            if fitness.evals >= budget:
                break
            fits[i] = float(fitness(masks[i]))
        good = np.isfinite(fits)
        if not good.any():
            break
        i = int(np.argmin(np.where(good, fits, np.inf)))
        if fits[i] < best_fit:
            best_fit, best_mask = float(fits[i]), masks[i].copy()
        lo, hi = float(np.min(fits[good])), float(np.max(fits[good]))
        quality = 1.0 - (np.where(good, fits, hi) - lo) / (hi - lo + 1e-12)
        tau = (1.0 - ACO_RHO) * tau + ACO_RHO * (quality[:, None] * masks).mean(axis=0)
        tau[best_mask.astype(bool)] = np.minimum(0.98, tau[best_mask.astype(bool)] + 0.05)
        tau = np.clip(tau, 0.02, 0.98)
        hist.append(best_fit)
        divs.append(diversity(masks))
    return {"best_mask": best_mask, "best_fit": float(best_fit), "history": hist,
            "diversity": divs, "evals": int(fitness.evals),
            "hits": int(getattr(fitness, "hits", 0)), "time": time.time() - t0}


ALGOS.update({
    "BGWO_B": lambda f, d, r: bgwo_budget(f, d, r),
    "BGWO-LSfix": lambda f, d, r: bgwo_budget(f, d, r, use_ls=True, trigger="fixed",
                                              first_improve=False, ls_cap=d),
    "BGWO-LSstag": lambda f, d, r: bgwo_budget(f, d, r, use_ls=True, trigger="stag",
                                               first_improve=False, ls_cap=d),
    "BGWO-ALS": lambda f, d, r: bgwo_budget(f, d, r, use_ls=True, trigger="stag",
                                            first_improve=True, ls_cap=LS_CAP_ALS),
    "BPSO_B": bpso_budget,
    "BACO_B": baco_budget,
})
