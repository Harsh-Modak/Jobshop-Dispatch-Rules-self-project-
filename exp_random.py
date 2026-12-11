"""Generalisation: 30 random synthetic shops (ids 100-129), 10 seeds each, 3 breakdown levels, estimate noise 0 / 0.5."""
import itertools
from multiprocessing import Pool
import pandas as pd
from jobshop_sim import Config
from layouts import random_layout

BREAK = {"none": 0.0, "mtbf40": 40.0, "mtbf20": 20.0}
LAYOUTS = range(100, 130); SEEDS = range(10)

def rule_cfgs():
    yield "FIFO", 0.0; yield "EDD", 0.0
    for r in ("SPT", "SLACK", "CR"):
        for sg in (0.0, 0.5):
            yield r, sg

def work(a):
    from jobshop_sim import simulate
    lid, b, mtbf, rule, sg, seed = a
    cfg = Config(mtbf=mtbf, rush_share=0.1, rule=rule, est_sigma=sg, **random_layout(lid))
    r = simulate(cfg, seed); r.update(layout=lid, breakdown=b, rule=rule, est_sigma=sg, seed=seed)
    return r

if __name__ == "__main__":
    tasks = [(l, b, m, r, sg, s) for l in LAYOUTS for b, m in BREAK.items() for r, sg in rule_cfgs() for s in SEEDS]
    print(len(tasks), "runs", flush=True)
    with Pool(2) as p: rows = p.map(work, tasks, chunksize=30)
    pd.DataFrame(rows).to_csv("results_random.csv", index=False); print("done")
