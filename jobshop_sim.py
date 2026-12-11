"""Discrete-event job-shop simulation: dispatch rules under breakdowns and rush orders.

Every input here is a synthetic design choice (see CONFIG). Results describe this model,
not any real shop.

Design notes
- Machines pick the next job when idle, using a dispatch rule evaluated at that moment.
- Breakdowns are preempt-resume: a failure interrupts the job in process, which later
  resumes with its remaining time. Failures follow calendar time, not busy time.
- Common random numbers: job stream (arrivals, types, processing times, rush flags) and
  per-machine failure streams depend only on the seed, never on the rule or policy.
- Rules see ESTIMATES: actual time x lognormal noise (est_sigma; 0 = perfect knowledge). Own RNG stream.
- Config.rho is the EFFECTIVE bottleneck load: arrivals are scaled by availability, so breakdown levels
  carry the same load and differ only in disruption.
"""
from dataclasses import dataclass, field, replace
import numpy as np
import simpy

# Routes: (machine index, mean processing time in hours). Machine 2 is the bottleneck.
ROUTES = [
    [(0, 1.0), (2, 1.5), (3, 0.8)],
    [(1, 0.8), (2, 1.2), (0, 0.7)],
    [(0, 0.6), (1, 1.0), (2, 1.0), (3, 0.9)],
]
BOTTLENECK = 2


@dataclass(frozen=True)
class Config:
    routes: tuple = tuple(tuple(r) for r in ROUTES)
    n_machines: int = 4
    bottleneck: int = BOTTLENECK
    rho: float = 0.80              # EFFECTIVE bottleneck load (work / available time); arrival rate is
                                   # scaled by availability so breakdown levels share the same load
    gamma_shape: float = 2.0       # processing time shape; 1.0 = exponential
    t_end: float = 3000.0          # arrivals stop here (hours)
    warmup: float = 300.0          # jobs arriving before this are not measured
    due_factor: float = 3.0        # due date = arrival + factor * mean route work
    rush_due_factor: float = 1.5
    rush_share: float = 0.0
    mtbf: float = 0.0              # mean time between failures, hours; 0 = no breakdowns
    mttr: float = 4.0              # mean time to repair, hours
    est_sigma: float = 0.0         # rules see time*exp(N(0, sigma)); 0 = perfect knowledge
    age_alpha: float = 0.0         # AGE rule: key = est_op_time - alpha * wait_at_machine
    weights: tuple = (1.0, 0.0, 0.0, 0.0, 0.0)  # LIN rule: linear score over 5 features, smallest first
    rule: str = "FIFO"             # FIFO | SPT | EDD | SLACK | CR | AGE | LIN
    rush_policy: str = "none"      # none | local (bottleneck only) | route (every machine)


class Job:
    __slots__ = ("id", "arrive", "due", "rush", "route", "times", "est", "step", "done_at")

    def __init__(self, id, arrive, due, rush, route, times, est=None):
        self.id, self.arrive, self.due, self.rush = id, arrive, due, rush
        self.route, self.times, self.step, self.done_at = route, times, 0, None
        self.est = times if est is None else est   # what the dispatch rule sees


def arrival_rate(cfg):
    """Rate that puts nominal utilisation `rho` on the bottleneck."""
    load = np.mean([sum(t for m, t in r if m == cfg.bottleneck) for r in cfg.routes])
    avail = cfg.mtbf / (cfg.mtbf + cfg.mttr) if cfg.mtbf > 0 else 1.0
    return cfg.rho * avail / load


def make_jobs(cfg, seed):
    rng = np.random.default_rng([seed, 0])
    rng_est = np.random.default_rng([seed, 2])   # separate stream: estimate noise never shifts the job stream
    lam = arrival_rate(cfg)
    n = int(lam * cfg.t_end * 1.3) + 50
    arrivals = np.cumsum(rng.exponential(1 / lam, n))
    arrivals = arrivals[arrivals < cfg.t_end]
    n = len(arrivals)
    types = rng.integers(0, len(cfg.routes), n)
    u_rush = rng.random(n)
    jobs = []
    for i in range(n):
        route = cfg.routes[types[i]]
        times = [rng.gamma(cfg.gamma_shape, mt / cfg.gamma_shape) for _, mt in route]
        noise = np.exp(rng_est.normal(0.0, cfg.est_sigma, len(times))) if cfg.est_sigma > 0 else 1.0
        est = [t * z for t, z in zip(times, noise)] if cfg.est_sigma > 0 else times
        rush = bool(u_rush[i] < cfg.rush_share)
        work = sum(mt for _, mt in route)
        f = cfg.rush_due_factor if rush else cfg.due_factor
        jobs.append(Job(i, float(arrivals[i]), float(arrivals[i] + f * work), rush,
                        [m for m, _ in route], times, est))
    return jobs


class Machine:
    def __init__(self, env, idx, cfg, seed, shop):
        self.env, self.idx, self.cfg, self.shop = env, idx, cfg, shop
        self.queue, self.down, self.busy_now = [], False, False
        self.busy_time = self.down_time = 0.0
        self.wake = env.event()
        self.rng = np.random.default_rng([seed, 1000 + idx])
        self.rush_active = (cfg.rush_policy == "route" or
                            (cfg.rush_policy == "local" and idx == cfg.bottleneck))
        self.proc = env.process(self.run())
        if cfg.mtbf > 0:
            env.process(self.failures())

    def _wake(self):
        if not self.wake.triggered:
            self.wake.succeed()

    def put(self, job):
        self.queue.append((job, self.env.now))
        self._wake()

    def key(self, job, entered):
        rush_first = 0 if (job.rush and self.rush_active) else 1
        r = self.cfg.rule
        if r == "FIFO":
            k = entered
        elif r == "SPT":
            k = job.est[job.step]
        elif r == "EDD":
            k = job.due
        elif r == "SLACK":
            k = job.due - self.env.now - sum(job.est[job.step:])
        elif r == "CR":     # critical ratio: time left / estimated work left (smallest = most urgent)
            k = (job.due - self.env.now) / max(sum(job.est[job.step:]), 1e-9)
        elif r == "AGE":    # SPT with aging: waiting at this machine lowers the key
            k = job.est[job.step] - self.cfg.age_alpha * (self.env.now - entered)
        elif r == "LIN":
            now = self.env.now
            f = (job.est[job.step], sum(job.est[job.step + 1:]) / 2.0, (job.due - now) / 10.0,
                 (now - entered) / 5.0, 1.0 if job.rush else 0.0)
            k = sum(w * x for w, x in zip(self.cfg.weights, f))
        else:
            raise ValueError(r)
        return (rush_first, k, job.id)

    def run(self):
        env = self.env
        while True:
            while self.down or not self.queue:
                self.wake = env.event()
                yield self.wake
            best = min(range(len(self.queue)), key=lambda i: self.key(*self.queue[i]))
            job, _ = self.queue.pop(best)
            remaining = job.times[job.step]
            while remaining > 1e-12:
                if self.down:
                    self.wake = env.event()
                    yield self.wake
                    continue
                start = env.now
                self.busy_now = True
                try:
                    yield env.timeout(remaining)
                    remaining = 0.0
                except simpy.Interrupt:
                    remaining -= env.now - start
                self.busy_now = False
                self.busy_time += env.now - start
            self.shop.advance(job)

    def failures(self):
        env = self.env
        while True:
            yield env.timeout(self.rng.exponential(self.cfg.mtbf))
            self.down = True
            t0 = env.now
            if self.busy_now:
                self.proc.interrupt()
            yield env.timeout(self.rng.exponential(self.cfg.mttr))
            self.down = False
            self.down_time += env.now - t0
            self._wake()


class Shop:
    def __init__(self, env, cfg, jobs, seed):
        self.env, self.cfg, self.jobs = env, cfg, jobs
        self.finished = 0
        self.all_done = env.event()
        self.machines = [Machine(env, i, cfg, seed, self) for i in range(cfg.n_machines)]
        env.process(self.source())

    def source(self):
        for job in self.jobs:
            yield self.env.timeout(job.arrive - self.env.now)
            self.machines[job.route[0]].put(job)

    def advance(self, job):
        job.step += 1
        if job.step < len(job.route):
            self.machines[job.route[job.step]].put(job)
        else:
            job.done_at = self.env.now
            self.finished += 1
            if self.finished == len(self.jobs):
                self.all_done.succeed()


def simulate(cfg, seed, jobs=None):
    env = simpy.Environment()
    jobs = make_jobs(cfg, seed) if jobs is None else jobs
    shop = Shop(env, cfg, jobs, seed)
    env.run(until=shop.all_done)
    measured = [j for j in jobs if j.arrive >= cfg.warmup]
    flow = np.array([j.done_at - j.arrive for j in measured])
    tard = np.array([max(0.0, j.done_at - j.due) for j in measured])
    rush = np.array([j.rush for j in measured])
    end = env.now
    out = {
        "n_jobs": len(measured),
        "mean_flow": flow.mean(),
        "mean_tardiness": tard.mean(),
        "pct_tardy": 100 * (tard > 0).mean(),
        "util_bottleneck": shop.machines[cfg.bottleneck].busy_time / end,
        "availability": 1 - np.mean([m.down_time for m in shop.machines]) / end,
        "max_tardiness": tard.max(),
        "p95_tardiness": float(np.percentile(tard, 95)),
    }
    work = np.array([sum(j.times) for j in measured])
    third = np.argsort(work)
    k3 = len(work) // 3
    out["tard_short"] = tard[third[:k3]].mean()    # shortest third of jobs by total work
    out["tard_long"] = tard[third[-k3:]].mean()    # longest third
    for name, mask in (("rush", rush), ("normal", ~rush)):
        out[f"tard_{name}"] = tard[mask].mean() if mask.any() else np.nan
        out[f"flow_{name}"] = flow[mask].mean() if mask.any() else np.nan
    return out
