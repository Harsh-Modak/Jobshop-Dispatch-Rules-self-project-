"""Random synthetic shop layouts. Layout id fixes the shop, so train (0-11) and test (100-129) sets are disjoint."""
import numpy as np

def random_layout(layout_id):
    rng = np.random.default_rng([777, layout_id])
    n_m = int(rng.integers(4, 7))
    n_r = int(rng.integers(3, 6))
    routes = []
    for _ in range(n_r):
        length = int(rng.integers(2, min(4, n_m) + 1))
        ms = rng.permutation(n_m)[:length]
        routes.append([(int(m), float(rng.uniform(0.5, 1.5))) for m in ms])
    used = {m for r in routes for m, _ in r}
    for m in range(n_m):                       # every machine appears on at least one route
        if m not in used:
            r = routes[int(rng.integers(0, n_r))]
            r.insert(int(rng.integers(0, len(r) + 1)), (m, float(rng.uniform(0.5, 1.5))))
    load = np.zeros(n_m)
    for r in routes:
        for m, t in r:
            load[m] += t / n_r
    return dict(routes=tuple(tuple(r) for r in routes), n_machines=n_m, bottleneck=int(load.argmax()))

if __name__ == "__main__":
    for i in (0, 100):
        d = random_layout(i); print(i, d["n_machines"], len(d["routes"]), "bottleneck", d["bottleneck"])
