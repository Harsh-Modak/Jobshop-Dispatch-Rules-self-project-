"""Single-machine check of the SPT rule itself against the non-preemptive SPT formula (Phipps/Cobham, continuous).
Exponential service, mean 1, arrival rate lam. Wait of a job with service time x: W0 / (1 - sigma(x))^2,
W0 = lam*E[S^2]/2 = lam, sigma(x) = lam * integral_0^x t e^-t dt = lam*(1 - (1+x) e^-x). Mean flow = 1 + E[W]."""
import numpy as np
from scipy import integrate, stats
from jobshop_sim import Config, simulate

lam = 0.7
f = lambda x: np.exp(-x) * lam / (1 - lam * (1 - (1 + x) * np.exp(-x))) ** 2
theory = 1 + integrate.quad(f, 0, np.inf)[0]
one = Config(routes=(((0, 1.0),),), n_machines=1, bottleneck=0, rho=lam, gamma_shape=1.0,
             t_end=20000.0, warmup=1000.0, rule="SPT")
x = np.array([simulate(one, s)["mean_flow"] for s in range(20)])
h = stats.t.ppf(0.975, 19) * x.std(ddof=1) / np.sqrt(20)
fifo = 1 / (1 - lam)
print(f"SPT mean flow time: theory {theory:.4f}, simulated {x.mean():.4f} +- {h:.4f}, FIFO theory {fifo:.4f}")
print("PASS" if abs(x.mean() - theory) <= h else "FAIL")
