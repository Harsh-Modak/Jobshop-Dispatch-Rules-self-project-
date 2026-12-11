import numpy as np, pandas as pd
from scipy import stats
df = pd.read_csv("results.csv")
B = ["none", "mtbf40", "mtbf20"]

def get(layout="A", b="none", share=0.1, pol="none", rule="FIFO", sg=0.0, metric="mean_tardiness"):
    s = df[(df.layout == layout) & (df.breakdown == b) & (df.rush_share == share) & (df.rush_policy == pol)
           & (df.rule == rule) & (df.est_sigma == sg)].sort_values("seed")
    return s[metric].to_numpy()

def diff(a, b, m):
    """mean(a-b) and half-width of a Bonferroni-adjusted (m comparisons) paired 95% interval."""
    d = a - b; q = stats.t.ppf(1 - 0.025 / m, len(d) - 1)
    return d.mean(), q * d.std(ddof=1) / np.sqrt(len(d))

def flag(d, h): return "SPT<" if d + h < 0 else (">" if d - h > 0 else "~")

print("Runs per cell:", df.groupby(["layout","breakdown","rush_share","rush_policy","rule","est_sigma"]).size().unique())

# T1: effective load held constant, perfect estimates, 10% rush, no rush priority
print("\n=== T1  Mean tardiness (h), layout A, 10% rush, no rush priority, perfect estimates ===")
rows = []
for b in B:
    v = {r: get(b=b, rule=r).mean() for r in ["FIFO", "SPT", "EDD", "SLACK"]}
    d, h = diff(get(b=b, rule="SPT"), get(b=b, rule="EDD"), 3)
    rows.append(dict(breakdown=b, **v, SPT_minus_EDD=d, hw=h, verdict=flag(d, h),
                     pct_tardy_SPT=get(b=b, rule="SPT", metric="pct_tardy").mean(),
                     pct_tardy_EDD=get(b=b, rule="EDD", metric="pct_tardy").mean()))
t1 = pd.DataFrame(rows); t1.to_csv("table_T1.csv", index=False); print(t1.round(2).to_string(index=False))

# T2: noisy estimates
print("\n=== T2  Does SPT's lead survive noisy time estimates? (layout A, 10% rush, no priority) ===")
rows = []
for b in B:
    edd = get(b=b, rule="EDD"); fifo = get(b=b, rule="FIFO")
    for sg in [0.0, 0.25, 0.5]:
        spt, sl = get(b=b, rule="SPT", sg=sg), get(b=b, rule="SLACK", sg=sg)
        d, h = diff(spt, edd, 9); d2, h2 = diff(sl, edd, 9)
        rows.append(dict(breakdown=b, est_sigma=sg, FIFO=fifo.mean(), EDD=edd.mean(), SPT=spt.mean(), SLACK=sl.mean(),
                         SPT_minus_EDD=d, hw=h, verdict=flag(d, h), SLACK_minus_EDD=d2, hw2=h2))
t2 = pd.DataFrame(rows); t2.to_csv("table_T2.csv", index=False); print(t2.round(2).to_string(index=False))

# T3: rush policy effect with paired intervals (vs no priority), 20% rush
print("\n=== T3  Rush priority effect, 20% rush (h), difference vs no priority, Bonferroni 95% half-width (m=24) ===")
rows = []
for b in B:
    for rule in ["SPT", "EDD"]:
        base = {m: get(b=b, share=0.2, rule=rule, metric=m) for m in ["tard_rush", "tard_normal", "mean_tardiness"]}
        for pol in ["local", "route"]:
            r = dict(breakdown=b, rule=rule, policy=pol)
            for m, lab in (("tard_rush", "rush"), ("tard_normal", "normal"), ("mean_tardiness", "all")):
                d, h = diff(get(b=b, share=0.2, pol=pol, rule=rule, metric=m), base[m], 24)
                r[f"{lab}_base"] = base[m].mean(); r[f"{lab}_delta"] = d; r[f"{lab}_hw"] = h
            rows.append(r)
t3 = pd.DataFrame(rows); t3.to_csv("table_T3.csv", index=False); print(t3.round(2).to_string(index=False))

# T4: second layout
print("\n=== T4  Layout B (5 machines, 4 routes), 10% rush, no priority ===")
rows = []
for b in B:
    edd = get("B", b, rule="EDD")
    for sg in [0.0, 0.5]:
        spt = get("B", b, rule="SPT", sg=sg); d, h = diff(spt, edd, 6)
        rows.append(dict(breakdown=b, est_sigma=sg, FIFO=get("B", b, rule="FIFO").mean(), EDD=edd.mean(), SPT=spt.mean(),
                         SLACK=get("B", b, rule="SLACK", sg=sg).mean(), SPT_minus_EDD=d, hw=h, verdict=flag(d, h)))
t4 = pd.DataFrame(rows); t4.to_csv("table_T4.csv", index=False); print(t4.round(2).to_string(index=False))

# Does the best rule change? Count of conditions where each rule wins on mean tardiness (layout A, sigma 0)
print("\n=== Best rule on mean tardiness by condition (layout A, perfect estimates) ===")
for b in B:
    for share, pol in [(0.0, "none"), (0.1, "none"), (0.1, "route"), (0.2, "none"), (0.2, "route")]:
        v = {r: get(b=b, share=share, pol=pol, rule=r).mean() for r in ["FIFO", "SPT", "EDD", "SLACK"]}
        o = sorted(v, key=v.get)
        print(f"{b:7s} rush {share:.1f} {pol:6s}: {' < '.join(o)}   ({v[o[0]]:.2f}, {v[o[1]]:.2f})")
print("\nMean tardy % at 10% rush, none, sigma 0:")
for b in B: print(b, {r: round(get(b=b, rule=r, metric='pct_tardy').mean(), 1) for r in ["FIFO","SPT","EDD","SLACK"]})
