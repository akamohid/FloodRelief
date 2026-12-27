"""Correctness tests. Run: python tests.py"""
import itertools, random
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra as sp_dijkstra
from scipy.optimize import linprog
from network import make_instance
from routing import sssp, astar, td_dijkstra, CachedRouter, INF
from facility import *
from flow import transport_ssp, greedy_nearest
from knapsack import dp_bounded, greedy_ratio, fractional_bound
from dispatch import HeapQueue, SortedListQueue, ResortQueue


def test_routing():
    I = make_instance(800, seed=3, n_cands=40)
    rng = random.Random(1)
    for t in (0.0, 300.0, 900.0):
        keep = I.tau > t
        A = coo_matrix((I.ew[keep], (I.eu[keep], I.ev[keep])), shape=(I.n, I.n))
        for _ in range(5):
            s, d = rng.randrange(I.n), rng.randrange(I.n)
            ref = sp_dijkstra(A, directed=False, indices=s)[d]
            mine = sssp(I.adj, s, I.tau, t)[0][d]
            a = astar(I.adj, I.xy, s, d, I.tau, t)[0]
            assert (np.isinf(ref) and mine == INF and a == INF) or (abs(ref - mine) < 1e-6 and abs(ref - a) < 1e-6)
    # cached router must equal a fresh computation at every time step
    cr = CachedRouter(I.adj, I.tau)
    pairs = [(rng.randrange(I.n), rng.randrange(I.n)) for _ in range(15)]
    for t in range(0, 1500, 100):
        for s, d in pairs:
            fresh = sssp(I.adj, s, I.tau, float(t), target=d)[0][d]
            got = cr.query(s, d, float(t))
            assert (fresh == INF and got == INF) or abs(fresh - got) < 1e-6
    # clairvoyant routing is never worse than static routing's feasible time and never faster than snapshot-at-0 optimum
    s, d = I.demand[0], I.cands[0]
    d0 = sssp(I.adj, int(s), I.tau, 0.0, target=int(d))[0][int(d)]
    td = td_dijkstra(I.adj, int(s), int(d), I.tau, 0.0)[0]
    assert td >= d0 - 1e-9
    print("routing ok")


def test_facility():
    rng = np.random.default_rng(5)
    for trial in range(5):
        n, C, p = 14, 9, 3
        D = rng.uniform(1, 50, (n, C)); w = rng.integers(1, 100, n).astype(float)
        brute = min(cost(D, w, S) for S in itertools.combinations(range(C), p))
        obj, sel, _, st = pmedian_ilp(D, w, p)
        assert abs(obj - brute) < 1e-6 and abs(cost(D, w, sel) - brute) < 1e-6
        S, _ = swap_local_search(D, w, greedy_add(D, w, p))
        assert cost(D, w, S) >= brute - 1e-9 and cost(D, w, S) <= cost(D, w, greedy_add(D, w, p)) + 1e-9
        lp = pmedian_ilp(D, w, p, integer=False)[0]
        assert lp <= brute + 1e-6
    print("facility ok")


def test_flow():
    rng = random.Random(2)
    for trial in range(10):
        m, k = rng.randint(2, 5), rng.randint(3, 8)
        supply = [rng.randint(5, 40) for _ in range(m)]
        demand = [rng.randint(5, 30) for _ in range(k)]
        C = [[rng.randint(1, 60) if rng.random() > 0.15 else None for _ in range(k)] for _ in range(m)]
        f1, c1, s1, _ = transport_ssp(supply, demand, C, "dijkstra")
        f2, c2, s2, _ = transport_ssp(supply, demand, C, "bellman")
        assert (c1, s1) == (c2, s2)
        # LP reference: maximise shipped first, then min cost (big-M on shipped)
        var = [(i, j) for i in range(m) for j in range(k) if C[i][j] is not None]
        M = 10 ** 5
        c = [C[i][j] - M for i, j in var]
        Aub, bub = [], []
        for i in range(m): Aub.append([1 if v[0] == i else 0 for v in var]); bub.append(supply[i])
        for j in range(k): Aub.append([1 if v[1] == j else 0 for v in var]); bub.append(demand[j])
        res = linprog(c, A_ub=Aub, b_ub=bub, bounds=(0, None), method="highs")
        shipped = sum(res.x)
        assert abs(shipped - s1) < 1e-6
        assert abs(sum(C[i][j] * x for (i, j), x in zip(var, res.x)) - c1) < 1e-4
    print("flow ok")


def test_knapsack():
    rng = random.Random(3)
    for trial in range(30):
        m = rng.randint(2, 4)
        w = [rng.randint(2, 12) for _ in range(m)]; v = [rng.randint(1, 30) for _ in range(m)]
        cnt = [rng.randint(1, 4) for _ in range(m)]; W = rng.randint(10, 60)
        best = 0
        for ks in itertools.product(*[range(c + 1) for c in cnt]):
            if sum(k * x for k, x in zip(ks, w)) <= W:
                best = max(best, sum(k * x for k, x in zip(ks, v)))
        dp, ch = dp_bounded(w, v, cnt, W)
        assert dp == best and sum(a * b for a, b in zip(ch, v)) == best and sum(a * b for a, b in zip(ch, w)) <= W
        g, _ = greedy_ratio(w, v, cnt, W)
        assert g <= best <= fractional_bound(w, v, cnt, W) + 1e-9
    print("knapsack ok")


def test_dispatch():
    rng = random.Random(4)
    items = [(rng.random(), i) for i in range(500)]
    outs = []
    for Q in (HeapQueue, SortedListQueue, ResortQueue):
        q = Q(); res = []
        for k, (u, x) in enumerate(items):
            q.push(u, x)
            if k % 3 == 2:
                res.append(abs(q.pop()[0]))
        outs.append(res)
    assert outs[0] == outs[1] == outs[2]
    print("dispatch ok")


if __name__ == "__main__":
    test_routing(); test_facility(); test_flow(); test_knapsack(); test_dispatch()
    print("ALL TESTS PASSED")
