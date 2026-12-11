"""Held-out test of the 7->8 rules: shops 100-129 (never used in training), seeds 0-9 (training used >=1000),
noise 0.25, 10 % rush, three breakdown levels."""
import json
from multiprocessing import Pool
import pandas as pd
from jobshop_sim import Config
from layouts import random_layout

BREAK = {"none": 0.0, "mtbf40": 40.0, "mtbf20": 20.0}
L = json.load(open("learned.json"))
RULES = [("FIFO", {}), ("EDD", {}), ("SPT", {}), ("SLACK", {}), ("CR", {})] + \
        [(f"AGE{a}", dict(rule_="AGE", age_alpha=a)) for a in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0)] + \
        [("LIN_mean", dict(rule_="LIN", weights=tuple(L["0.0"]["weights"]))),
         ("LIN_mix", dict(rule_="LIN", weights=tuple(L["0.03"]["weights"])))]

def work(a):
    from jobshop_sim import simulate
    lid, b, mtbf, name, kw, seed = a
    kw = dict(kw); rule = kw.pop("rule_", name)
    cfg = Config(mtbf=mtbf, rush_share=0.1, est_sigma=0.25, rule=rule, **kw, **random_layout(lid))
    r = simulate(cfg, seed); r.update(layout=lid, breakdown=b, rule=name, seed=seed)
    return r

if __name__ == "__main__":
    tasks = [(l, b, m, n, kw, s) for l in range(100, 130) for b, m in BREAK.items() for n, kw in RULES for s in range(10)]
    print(len(tasks), "runs", flush=True)
    with Pool(2) as p: rows = p.map(work, tasks, chunksize=30)
    pd.DataFrame(rows).to_csv("results_frontier.csv", index=False); print("done")
