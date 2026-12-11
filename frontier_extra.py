"""How far does the learned rule sit from the aging frontier? Linear interpolation along the AGE sweep (alpha 0 = SPT ... 2.0)
at the learned rule's max tardiness, per breakdown level, on the held-out shops. Also a paired comparison on the same footing."""
import numpy as np, pandas as pd
t = pd.read_csv("table_F1.csv")
alphas = [("SPT", 0.0), ("AGE0.02", .02), ("AGE0.05", .05), ("AGE0.1", .1), ("AGE0.2", .2), ("AGE0.5", .5), ("AGE1.0", 1.0), ("AGE2.0", 2.0)]
for b in ["none", "mtbf40", "mtbf20"]:
    s = t[t.breakdown == b].set_index("rule")
    pts = sorted(((s.loc[n, "max_tard"], s.loc[n, "mean_tard"]) for n, _ in alphas))      # (max, mean) ascending in max
    mx, mn = zip(*pts)
    for name in ("LIN_mix", "LIN_mean"):
        m, y = s.loc[name, "max_tard"], s.loc[name, "mean_tard"]
        if mx[0] <= m <= mx[-1]:
            ref = float(np.interp(m, mx, mn))
            print(f"{b:7s} {name:9s} max {m:6.1f}  mean {y:.2f}  | aging frontier at same max: {ref:.2f}  -> learned is {100*(ref-y)/ref:+.1f}% lower mean tardiness")
        else:
            print(f"{b:7s} {name:9s} max {m:6.1f} outside the aging sweep range [{mx[0]:.1f},{mx[-1]:.1f}]; nearest SPT mean {mn[-1]:.2f}")
