"""Train on shops 0-11 only. Test shops are 100-129 and use seeds 0-9; training uses seeds >= 1000.
LIN rule: priority = w . (op time, half of downstream work, time to due, wait at machine, rush flag), smallest first.
Weights found by the cross-entropy method on the objective J = mean tardiness + lam * max tardiness (averaged over
12 training shops, three breakdown levels in rotation, estimate noise 0.25, 10 % rush). The same objective picks AGE's alpha."""
import json, sys
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
from jobshop_sim import Config
from layouts import random_layout

BREAK = [0.0, 40.0, 20.0]
TRAIN = list(range(12))
BASE = dict(rush_share=0.1, est_sigma=0.25, t_end=1500.0, warmup=150.0)
ALPHAS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]

def one(a):
    from jobshop_sim import simulate
    lid, rule, kw, seed, lam = a
    cfg = Config(mtbf=BREAK[lid % 3], rule=rule, **BASE, **kw, **random_layout(lid))
    r = simulate(cfg, seed)
    return r["mean_tardiness"] + lam * r["max_tardiness"]

def score(pool, rule, kw, seed, lam):
    return float(np.mean(pool.map(one, [(l, rule, kw, seed, lam) for l in TRAIN])))

def cem(pool, lam, iters=14, pop=24, elite=6, seed=0):
    rng = np.random.default_rng(seed); mu = np.zeros(5); sd = np.ones(5); hist = []
    for it in range(iters):
        cand = rng.normal(mu, sd, (pop, 5))
        fit = []
        for w in cand:
            w = w / (np.linalg.norm(w) + 1e-9)
            fit.append(score(pool, "LIN", dict(weights=tuple(w)), 1000 + it, lam))
        e = cand[np.argsort(fit)[:elite]]
        mu = 0.3 * mu + 0.7 * e.mean(0); sd = np.maximum(0.3 * sd + 0.7 * e.std(0), 0.05)
        hist.append(float(np.min(fit))); print(f"  lam={lam} iter {it:2d} best J {hist[-1]:.3f}", flush=True)
    w = mu / np.linalg.norm(mu)
    return w, hist

if __name__ == "__main__":
    out = {}
    with Pool(2) as pool:
        for lam in (0.0, 0.03):
            print("CEM lam", lam, flush=True)
            w, hist = cem(pool, lam)
            final = score(pool, "LIN", dict(weights=tuple(w)), 2000, lam)
            spt = score(pool, "SPT", {}, 2000, lam); edd = score(pool, "EDD", {}, 2000, lam)
            ages = {a: score(pool, "AGE", dict(age_alpha=a), 2000, lam) for a in ALPHAS}
            best_a = min(ages, key=ages.get)
            print(f"  train J (fresh seed): LIN {final:.3f}  SPT {spt:.3f}  EDD {edd:.3f}  AGE best alpha {best_a} {ages[best_a]:.3f}")
            out[str(lam)] = dict(weights=[float(x) for x in w], train_J_lin=final, train_J_spt=spt, train_J_edd=edd,
                                 age_scores={str(k): v for k, v in ages.items()}, best_alpha=best_a, history=hist)
    json.dump(out, open("learned.json", "w"), indent=1); print("saved learned.json")
