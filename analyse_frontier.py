import numpy as np, pandas as pd
from scipy import stats
df = pd.read_csv("results_frontier.csv"); B = ["none", "mtbf40", "mtbf20"]
LAM = 0.03
df["J"] = df.mean_tardiness + LAM * df.max_tardiness
g = df.groupby(["layout", "breakdown", "rule"]).mean(numeric_only=True).reset_index()
names = ["FIFO", "EDD", "SLACK", "CR", "SPT", "AGE0.02", "AGE0.05", "AGE0.1", "AGE0.2", "AGE0.5", "AGE1.0", "AGE2.0", "LIN_mean", "LIN_mix"]
def col(b, r, m): return g[(g.breakdown == b) & (g.rule == r)].sort_values("layout")[m].to_numpy()
def diff(a, b, m):
    d = a - b; q = stats.t.ppf(1 - 0.025 / m, len(d) - 1); return d.mean(), q * d.std(ddof=1) / np.sqrt(len(d)), int((d < 0).sum())
print("shops", g.layout.nunique(), "seeds per shop", df.groupby(["layout", "breakdown", "rule"]).size().unique())
rows = []
for b in B:
    for r in names:
        rows.append(dict(breakdown=b, rule=r, mean_tard=col(b, r, "mean_tardiness").mean(), p95=col(b, r, "p95_tardiness").mean(),
                         max_tard=col(b, r, "max_tardiness").mean(), J=col(b, r, "J").mean()))
t = pd.DataFrame(rows); t.to_csv("table_F1.csv", index=False)
print("\n=== F1  held-out shops, noise 0.25, mean over 30 shops ===")
print(t.pivot(index="rule", columns="breakdown", values="mean_tard").loc[names, B].round(2).rename(columns=lambda c: "mean_" + c).join(
      t.pivot(index="rule", columns="breakdown", values="max_tard").loc[names, B].round(1).rename(columns=lambda c: "max_" + c)).to_string())
print("\n=== F2  paired differences across 30 held-out shops (Bonferroni m=18), negative = first is better ===")
rows = []
for b in B:
    for a, c, label in [("LIN_mix", "SPT", "mean_tardiness"), ("LIN_mix", "SPT", "max_tardiness"), ("LIN_mix", "EDD", "mean_tardiness"),
                        ("LIN_mix", "EDD", "max_tardiness"), ("LIN_mix", "AGE0.1", "mean_tardiness"), ("LIN_mix", "AGE0.1", "max_tardiness"),
                        ("AGE0.1", "SPT", "mean_tardiness"), ("AGE0.1", "SPT", "max_tardiness"), ("AGE0.1", "EDD", "mean_tardiness"),
                        ("AGE0.1", "EDD", "max_tardiness"), ("LIN_mix", "SPT", "J"), ("LIN_mix", "EDD", "J"), ("LIN_mix", "AGE0.1", "J"),
                        ("LIN_mean", "SPT", "mean_tardiness"), ("AGE0.1", "SPT", "J"), ("SPT", "EDD", "J")]:
        d, h, w = diff(col(b, a, label), col(b, c, label), 48)
        rows.append(dict(breakdown=b, a=a, vs=c, metric=label, diff=d, hw=h, a_better_in=f"{w}/30", decisive=bool(d + h < 0 or d - h > 0)))
t2 = pd.DataFrame(rows); t2.to_csv("table_F2.csv", index=False)
print(t2.round(2).to_string(index=False))
print("\nLong-job (top third by work) mean tardiness, mean over shops:")
print(pd.DataFrame({b: {r: col(b, r, "tard_long").mean() for r in ["EDD", "SPT", "CR", "AGE0.1", "LIN_mix"]} for b in B}).round(2).to_string())
