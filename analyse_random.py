import numpy as np, pandas as pd
from scipy import stats
df = pd.read_csv("results_random.csv")
B = ["none", "mtbf40", "mtbf20"]
g = df.groupby(["layout", "breakdown", "rule", "est_sigma"]).mean(numeric_only=True).reset_index()
def col(b, rule, sg, metric):
    s = g[(g.breakdown == b) & (g.rule == rule) & (g.est_sigma == sg)].sort_values("layout")
    return s[metric].to_numpy()
def diff(a, b, m):
    d = a - b; q = stats.t.ppf(1 - 0.025 / m, len(d) - 1)
    return d.mean(), q * d.std(ddof=1) / np.sqrt(len(d)), int((d < 0).sum())

print("Layouts:", g.layout.nunique(), "| seeds per layout:", df.groupby(["layout","breakdown","rule","est_sigma"]).size().unique())
rows = []
for b in B:
    for sg in (0.0, 0.5):
        e = col(b, "EDD", 0.0, "mean_tardiness")
        row = dict(breakdown=b, est_sigma=sg, FIFO=col(b, "FIFO", 0.0, "mean_tardiness").mean(), EDD=e.mean())
        for r in ("SPT", "SLACK", "CR"):
            row[r] = col(b, r, sg, "mean_tardiness").mean()
        d, h, w = diff(col(b, "SPT", sg, "mean_tardiness"), e, 6); row.update(SPT_minus_EDD=d, hw=h, SPT_wins=f"{w}/30")
        d, h, w = diff(col(b, "CR", sg, "mean_tardiness"), e, 6); row.update(CR_minus_EDD=d, hw_cr=h, CR_wins=f"{w}/30")
        rows.append(row)
t = pd.DataFrame(rows); t.to_csv("table_R1.csv", index=False)
print("\n=== R1  Mean tardiness (h), 30 random shops, 10% rush, no priority ===\n", t.round(2).to_string(index=False))

print("\n=== R2  Tail behaviour (mean over shops), noise 0 ===")
rows = []
for b in B:
    for rule in ("FIFO", "EDD", "SPT", "SLACK", "CR"):
        rows.append(dict(breakdown=b, rule=rule, mean_tard=col(b, rule, 0.0, "mean_tardiness").mean(),
                         p95=col(b, rule, 0.0, "p95_tardiness").mean(), max=col(b, rule, 0.0, "max_tardiness").mean(),
                         short_third=col(b, rule, 0.0, "tard_short").mean(), long_third=col(b, rule, 0.0, "tard_long").mean()))
t2 = pd.DataFrame(rows); t2.to_csv("table_R2.csv", index=False); print(t2.round(2).to_string(index=False))

print("\nSPT worst-case ratio vs EDD (max tardiness), shops where SPT max > EDD max:")
for b in B:
    s, e = col(b, "SPT", 0.0, "max_tardiness"), col(b, "EDD", 0.0, "max_tardiness")
    print(f"  {b}: {(s > e).sum()}/30 shops, median ratio {np.median(s / e):.2f}")

# ---------- sensitivity
sd = pd.read_csv("results_sensitivity.csv")
rows = []
facs = list(dict.fromkeys(sd.factor))
for f in facs:
    for lv in list(dict.fromkeys(sd[sd.factor == f].level)):
        s = sd[(sd.factor == f) & (sd.level == lv)]
        p = s.pivot(index="seed", columns="rule", values="mean_tardiness")
        d = p.SPT - p.EDD; q = stats.t.ppf(1 - 0.025 / 18, len(d) - 1)
        mx = s.pivot(index="seed", columns="rule", values="max_tardiness").mean()
        rows.append(dict(factor=f, level=lv, **{r: p[r].mean() for r in ["FIFO", "SPT", "EDD", "SLACK", "CR"]},
                         best=p.mean().idxmin(), SPT_minus_EDD=d.mean(), hw=q * d.std(ddof=1) / np.sqrt(len(d)),
                         rel_lead=1 - p.SPT.mean() / p.EDD.mean(), SPT_max_over_EDD_max=mx.SPT / mx.EDD))
ts = pd.DataFrame(rows); ts.to_csv("table_S1.csv", index=False)
print("\n=== S1  One-factor sensitivity (layout A, 20 seeds, Bonferroni m=18) ===\n", ts.round(2).to_string(index=False))
