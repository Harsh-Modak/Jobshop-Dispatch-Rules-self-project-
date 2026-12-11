"""Full factorial grid with common random numbers (same seed => same jobs, failures and estimate noise
for every rule and policy). Layout A is the main study; layout B repeats a reduced grid on a different shop."""
import itertools
from multiprocessing import Pool
import pandas as pd
from jobshop_sim import Config

SEEDS = range(40)
BREAKDOWNS = {"none": 0.0, "mtbf40": 40.0, "mtbf20": 20.0}   # MTTR fixed at 4 h; effective load held constant
SHARES = [0.0, 0.1, 0.2]
POLICIES = ["none", "local", "route"]
RULES = ["FIFO", "SPT", "EDD", "SLACK"]
SIGMAS = [0.0, 0.25, 0.5]        # estimate noise; only SPT and SLACK read processing-time estimates

LAYOUT_B = dict(
    routes=(((0, 0.8), (1, 1.2), (4, 1.0)), ((2, 1.0), (1, 1.5), (3, 0.9)),
            ((0, 0.7), (2, 0.8), (1, 1.0), (4, 0.6)), ((3, 0.9), (4, 1.1))),
    n_machines=5, bottleneck=1)

def cells():
    for layout in ("A", "B"):
        for (bname, mtbf), share, rule in itertools.product(BREAKDOWNS.items(), SHARES, RULES):
            if layout == "B" and (share != 0.1):
                continue
            for pol in (["none"] if share == 0 else (POLICIES if layout == "A" else ["none"])):
                for sg in (SIGMAS if rule in ("SPT", "SLACK") else [0.0]):
                    if layout == "B" and sg == 0.25:
                        continue
                    yield layout, bname, mtbf, share, pol, rule, sg

def work(args):
    from jobshop_sim import simulate
    layout, bname, mtbf, share, pol, rule, sg, seed = args
    extra = LAYOUT_B if layout == "B" else {}
    cfg = Config(mtbf=mtbf, rush_share=share, rush_policy=pol, rule=rule, est_sigma=sg, **extra)
    r = simulate(cfg, seed)
    r.update(layout=layout, breakdown=bname, rush_share=share, rush_policy=pol, rule=rule, est_sigma=sg, seed=seed)
    return r

if __name__ == "__main__":
    tasks = [c + (s,) for c in cells() for s in SEEDS]
    print(len(tasks), "runs", flush=True)
    with Pool(2) as p:
        rows = p.map(work, tasks, chunksize=20)
    pd.DataFrame(rows).to_csv("results.csv", index=False)
    print("done")
