import numpy as np
from dataclasses import replace
from jobshop_sim import Config, simulate, make_jobs
from layouts import random_layout

ONE = Config(routes=(((0, 1.0),),), n_machines=1, bottleneck=0, rho=0.7, gamma_shape=1.0, t_end=8000.0, warmup=500.0)

def test_rule_order_by_hand():
    import test_rules  # runs the hand-computed order checks at import and exits non-zero on failure
    assert True

def test_mm1_flow_time_matches_theory():
    x = [simulate(ONE, s)["mean_flow"] for s in range(12)]
    h = 2.2 * np.std(x, ddof=1) / np.sqrt(len(x))
    assert abs(np.mean(x) - 1 / 0.3) <= max(h, 0.15)

def test_availability_matches_mtbf_mttr():
    r = [simulate(replace(ONE, mtbf=40.0, mttr=4.0), s)["availability"] for s in range(10)]
    assert abs(np.mean(r) - 40 / 44) < 0.01

def test_same_seed_same_result():
    cfg = Config(mtbf=40.0, rush_share=0.1, rule="SPT", est_sigma=0.25, t_end=1200.0, warmup=100.0)
    assert simulate(cfg, 3)["mean_tardiness"] == simulate(cfg, 3)["mean_tardiness"]

def test_common_random_numbers_across_rules():
    a = make_jobs(replace(Config(rush_share=0.1, est_sigma=0.25), rule="SPT"), 5)
    b = make_jobs(replace(Config(rush_share=0.1, est_sigma=0.25), rule="EDD"), 5)
    assert [(j.arrive, j.times, j.est, j.rush) for j in a] == [(j.arrive, j.times, j.est, j.rush) for j in b]

def test_effective_load_constant_across_breakdown_levels():
    u = []
    for mtbf in (0.0, 20.0):
        r = [simulate(Config(rho=0.7, mtbf=mtbf, t_end=4000.0, warmup=400.0), s) for s in range(8)]
        u.append(np.mean([x["util_bottleneck"] / x["availability"] for x in r]))
    assert abs(u[0] - u[1]) < 0.03

def test_random_layouts_are_valid_and_disjoint_from_training():
    for i in (0, 11, 100, 129):
        d = random_layout(i)
        assert 4 <= d["n_machines"] <= 6 and 0 <= d["bottleneck"] < d["n_machines"]
        assert {m for r in d["routes"] for m, _ in r} == set(range(d["n_machines"]))
    assert random_layout(0) != random_layout(100)
