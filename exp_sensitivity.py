"""One-factor-at-a-time sensitivity on layout A (10% rush, no priority, MTBF 40 h unless varied), plus run length and warm-up."""
from dataclasses import replace
from multiprocessing import Pool
import pandas as pd
from jobshop_sim import Config

RULES = ["FIFO", "SPT", "EDD", "SLACK", "CR"]; SEEDS = range(20)
BASE = dict(mtbf=40.0, mttr=4.0, rush_share=0.1, rho=0.8, due_factor=3.0, gamma_shape=2.0, t_end=3000.0, warmup=300.0)
FACTORS = {
    "rho": [dict(rho=0.7), dict(rho=0.8), dict(rho=0.9)],
    "due_factor": [dict(due_factor=2.0), dict(due_factor=3.0), dict(due_factor=5.0)],
    "gamma_shape": [dict(gamma_shape=1.0), dict(gamma_shape=2.0), dict(gamma_shape=4.0)],
    "repair (avail 0.91 fixed)": [dict(mttr=1.0, mtbf=10.0), dict(mttr=4.0, mtbf=40.0), dict(mttr=8.0, mtbf=80.0)],
    "run length": [dict(t_end=1500.0), dict(t_end=3000.0), dict(t_end=6000.0)],
    "warm-up": [dict(warmup=0.0), dict(warmup=300.0), dict(warmup=1000.0)],
}

def work(a):
    from jobshop_sim import simulate
    fac, lvl, kw, rule, seed = a
    cfg = Config(**{**BASE, **kw}, rule=rule)
    r = simulate(cfg, seed); r.update(factor=fac, level=lvl, rule=rule, seed=seed)
    return r

if __name__ == "__main__":
    tasks = [(f, str(list(kw.values())[0]), kw, r, s) for f, lv in FACTORS.items() for kw in lv for r in RULES for s in SEEDS]
    print(len(tasks), "runs", flush=True)
    with Pool(2) as p: rows = p.map(work, tasks, chunksize=20)
    pd.DataFrame(rows).to_csv("results_sensitivity.csv", index=False); print("done")
