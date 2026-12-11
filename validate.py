"""Validation against closed-form queueing results. Nothing else is reported unless this passes."""
import numpy as np
from scipy import stats
from dataclasses import replace
from jobshop_sim import Config, simulate

one = Config(routes=(((0, 1.0),),), n_machines=1, bottleneck=0, rho=0.7,
             t_end=20000.0, warmup=1000.0, due_factor=4.0, rule="FIFO")

def ci(x):
    x = np.asarray(x); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), h

checks = []
# 1. M/M/1: W = 1/(mu - lambda) = 3.333, utilisation 0.7
r = [simulate(replace(one, gamma_shape=1.0), s) for s in range(20)]
m, h = ci([x["mean_flow"] for x in r]); checks.append(("M/M/1 mean flow time", 1/(1-0.7), m, h))
m, h = ci([x["util_bottleneck"] for x in r]); checks.append(("M/M/1 utilisation", 0.7, m, h))
# 2. M/G/1 with gamma(2) service: Pollaczek-Khinchine, E[S^2]=1.5 -> Wq=1.75, W=2.75
r = [simulate(replace(one, gamma_shape=2.0), s) for s in range(20)]
m, h = ci([x["mean_flow"] for x in r]); checks.append(("M/G/1 (gamma-2) mean flow time", 2.75, m, h))
# 3. Breakdown availability = MTBF/(MTBF+MTTR) = 40/44
r = [simulate(replace(one, gamma_shape=1.0, mtbf=40.0, mttr=4.0), s) for s in range(20)]
m, h = ci([x["availability"] for x in r]); checks.append(("Availability MTBF 40 MTTR 4", 40/44, m, h))

# 4. Constant effective load: bottleneck busy time / available time should equal rho at every breakdown level
for name, mtbf in (("none", 0.0), ("MTBF 40", 40.0), ("MTBF 20", 20.0)):
    from jobshop_sim import Config as C
    r = [simulate(C(mtbf=mtbf, rho=0.7, t_end=6000.0, warmup=500.0), s) for s in range(20)]
    m, h = ci([x["util_bottleneck"] / x["availability"] for x in r]); checks.append((f"Effective load, {name}", 0.7, m, h))

ok = True
print(f"{'check':36s}{'theory':>9s}{'simulated':>11s}{'95% half-width':>16s}  pass")
for name, th, m, h in checks:
    p = abs(m - th) <= h  # theory must sit inside the 95% CI
    ok &= p
    print(f"{name:36s}{th:9.4f}{m:11.4f}{h:16.4f}  {'yes' if p else 'NO'}")
print("ALL PASS" if ok else "FAIL")
