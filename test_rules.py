"""Hand-computed dispatch-order test. One machine is busy until t=10; jobs A, B, C wait together.
Expected order at t=10 (computed by hand):
  FIFO  : A, B, C   (entered at 1, 2, 3)
  SPT   : B(2), C(3), A(5)
  EDD   : A(due 6), C(due 9), B(due 20)
  SLACK : A(6-10-5=-9), C(9-10-3=-4), B(20-10-2=8)
  RUSH  : with B flagged rush and policy route, B goes first under every rule."""
import simpy
from dataclasses import replace
from jobshop_sim import Config, Job, Shop

base = Config(routes=(((0, 1.0),),), n_machines=1, bottleneck=0)

def order(rule, rush_b=False, policy="none", **kw):
    cfg = replace(base, rule=rule, rush_policy=policy, **kw)
    jobs = [Job(0, 0.0, 99, False, [0], [10.0]),
            Job(1, 1.0, 6, False, [0], [5.0]),            # A
            Job(2, 2.0, 20, rush_b, [0], [2.0]),          # B
            Job(3, 3.0, 9, False, [0], [3.0])]            # C
    env = simpy.Environment(); shop = Shop(env, cfg, jobs, 0)
    env.run(until=shop.all_done)
    return ["?ABC"[j.id] for j in sorted(jobs[1:], key=lambda j: j.done_at)]

expect = {"FIFO": "ABC", "SPT": "BCA", "EDD": "ACB", "SLACK": "ACB"}
ok = True
for rule, want in expect.items():
    got = "".join(order(rule)); p = got == want; ok &= p
    print(f"{rule:6s} expected {want} got {got} {'ok' if p else 'FAIL'}")
# New rules, hand computed at t=10 (waits: A 9, B 8, C 7)
#  CR   : (due-now)/work left: A -0.8, C -0.33, B 5            -> A, C, B
#  AGE a=0 equals SPT -> B, C, A ; a=2: key = p - 2*wait: A -13, B -14, C -11 -> B, A, C
#  LIN weight on (due-now) only equals EDD -> A, C, B ; weight on -wait only equals FIFO -> A, B, C
extra = [("CR", {}, "ACB"), ("AGE", {"age_alpha": 0.0}, "BCA"), ("AGE", {"age_alpha": 2.0}, "BAC"),
         ("LIN", {"weights": (0, 0, 1, 0, 0)}, "ACB"), ("LIN", {"weights": (0, 0, 0, -1, 0)}, "ABC")]
for rule, kw, want in extra:
    got = "".join(order(rule, **kw)); p = got == want; ok &= p
    print(f"{rule:6s} {str(kw):32s} expected {want} got {got} {'ok' if p else 'FAIL'}")
for rule in expect:
    got = "".join(order(rule, True, "route")); p = got[0] == "B"; ok &= p
    print(f"{rule:6s} rush B first: got {got} {'ok' if p else 'FAIL'}")
print("ALL PASS" if ok else "FAIL")
if not ok:
    raise SystemExit(1)
