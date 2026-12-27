"""All experiments -> results/*.csv.   python experiments.py [quick]"""
import csv, gc, os, random, sys, time, statistics as st
import numpy as np
from network import make_instance
from routing import sssp, astar, CachedRouter, INF
from facility import *
from flow import transport_ssp, greedy_nearest
from knapsack import dp_bounded, greedy_ratio, fractional_bound
from dispatch import HeapQueue, SortedListQueue, ResortQueue
import pipeline
from pipeline import run, plan_matrix, DEFAULT

QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"
SEEDS = [0, 1] if QUICK else [0, 1, 2, 3, 4]
OUT = "results"; os.makedirs(OUT, exist_ok=True)
BASE = dict(DEFAULT)


def write(name, header, rows):
    with open(f"{OUT}/{name}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    print("wrote", name, len(rows), flush=True)


def tm(fn, reps=3):
    ts = []
    for _ in range(reps):
        gc.collect(); t = time.perf_counter(); r = fn(); ts.append(time.perf_counter() - t)
    return st.mean(ts), r


# ---------- E1: facility location quality and scaling ----------
rows = []
sizes = [100, 200, 400] if QUICK else [100, 200, 400, 800, 1600]
for seed in SEEDS[:3]:
    I = make_instance(8000, seed=seed, n_cands=100)
    Dfull, _ = plan_matrix(I, 0.0, I.cands, I.demand)
    wfull = I.pop[I.demand].astype(float)
    rng = np.random.default_rng(seed)
    for nd in sizes:
        if nd > len(I.demand): continue
        idx = rng.choice(len(I.demand), nd, replace=False)
        D, w, p = Dfull[idx], wfull[idx], 10
        lp, _, t_lp, _ = pmedian_ilp(D, w, p, integer=False, time_limit=120)
        ex = None
        if nd <= 400:
            obj, sel, t_ex, status = pmedian_ilp(D, w, p, integer=True, time_limit=120)
            ex = (obj, t_ex, status)
        algos = {
            "random": lambda: random_sel(D, w, p, np.random.default_rng(seed)),
            "greedy": lambda: greedy_add(D, w, p),
            "greedy+swap": lambda: swap_local_search(D, w, greedy_add(D, w, p))[0],
            "minimax": lambda: greedy_minimax(D, p)}
        for name, fn in algos.items():
            t, S = tm(fn, 3)
            c = cost(D, w, S); mx = float(D[:, S].min(axis=1).max())
            rows.append([seed, nd, name, f"{c:.1f}", f"{100*(c-lp)/lp:.3f}", f"{mx:.1f}", f"{t:.5f}"])
        rows.append([seed, nd, "LP bound", f"{lp:.1f}", "0", "", f"{t_lp:.5f}"])
        if ex:
            rows.append([seed, nd, "ILP exact", f"{ex[0]:.1f}", f"{100*(ex[0]-lp)/lp:.3f}", "", f"{ex[1]:.5f}"])
write("fl_quality", ["seed", "n_demand", "algo", "cost", "gap_vs_lp_pct", "max_time_min", "time_s"], rows)

# ---------- E1b: siting quality as p grows ----------
rows = []
for seed in SEEDS[:3]:
    I = make_instance(8000, seed=seed, n_cands=100)
    Dfull, _ = plan_matrix(I, 0.0, I.cands, I.demand)
    wfull = I.pop[I.demand].astype(float)
    idx = np.random.default_rng(seed).choice(len(I.demand), 400, replace=False)
    D, w = Dfull[idx], wfull[idx]
    for p in ([5, 20] if QUICK else [3, 5, 10, 20, 30, 40]):
        lp = pmedian_ilp(D, w, p, integer=False, time_limit=120)[0]
        g = greedy_add(D, w, p); s, it = swap_local_search(D, w, g)
        rows.append([seed, p, f"{100*(cost(D,w,g)-lp)/lp:.3f}", f"{100*(cost(D,w,s)-lp)/lp:.3f}", it])
write("fl_vs_p", ["seed", "p", "greedy_gap_pct", "swap_gap_pct", "swap_iters"], rows)

# ---------- E2: trade-offs (p sweep, risk alpha, soft radius) ----------
rows = []
for seed in SEEDS:
    I = make_instance(2500, seed=seed)
    for p in ([4, 8, 12, 20] if QUICK else [3, 4, 6, 8, 10, 12, 16, 20, 30]):
        for fl in ("local", "minimax"):
            r = run(I, {**BASE, "p": p, "fl": fl, "policy": "static"}, seed)
            rows.append([seed, "p_sweep", fl, p, f"{r['evac_mean_min']:.2f}", f"{r['evac_p95_min']:.2f}", f"{r['stranded_pct']:.2f}"])
    for a in [0, 1, 2, 4, 8, 16]:
        for pol in ("static", "reactive"):
            r = run(I, {**BASE, "alpha": a, "policy": pol}, seed)
            rows.append([seed, "alpha_sweep", pol, a, f"{r['evac_mean_min']:.2f}", f"{r['evac_p95_min']:.2f}", f"{r['stranded_pct']:.2f}"])
    for R in [30, 45, 60, 90, 150, None]:
        r = run(I, {**BASE, "R": R, "policy": "static"}, seed)
        rows.append([seed, "radius_sweep", "local", R if R else 0, f"{r['evac_mean_min']:.2f}", f"{r['evac_p95_min']:.2f}", f"{r['stranded_pct']:.2f}"])
write("tradeoffs", ["seed", "sweep", "variant", "x", "evac_mean_min", "evac_p95_min", "stranded_pct"], rows)

# ---------- E3: min-cost flow ----------
rows = []
rng = random.Random(7)
grid = [(5, 50), (10, 200), (20, 400)] if QUICK else [(5, 50), (10, 100), (10, 200), (20, 400), (30, 800)]
for m, k in grid:
    for rep in range(2 if QUICK else 3):
        pts_s = [(rng.random() * 200, rng.random() * 200) for _ in range(m)]
        pts_d = [(rng.random() * 200, rng.random() * 200) for _ in range(k)]
        C = [[None if rng.random() < 0.05 else int(10 * 1.2 * ((a - c) ** 2 + (b - d) ** 2) ** .5) + 1 for (c, d) in pts_d] for (a, b) in pts_s]
        dem = [rng.randint(100, 900) for _ in range(k)]
        sup = [int(sum(dem) * 0.9 / m)] * m
        prio = [rng.random() for _ in range(k)]
        res = {}
        for meth in ("dijkstra", "bellman"):
            t0 = time.perf_counter(); f, c, s, aug = transport_ssp(sup, dem, C, meth); res[meth] = (time.perf_counter() - t0, c, s, aug)
        t0 = time.perf_counter(); fg, cg, sg = greedy_nearest(sup, dem, C); tg = time.perf_counter() - t0
        for meth in ("dijkstra", "bellman"):
            rows.append([m, k, rep, f"SSP-{meth}", f"{res[meth][0]:.5f}", res[meth][1], res[meth][2], res[meth][3]])
        rows.append([m, k, rep, "greedy-nearest", f"{tg:.5f}", cg, sg, 0])
write("flow", ["m", "k", "rep", "algo", "time_s", "cost", "shipped", "augmentations"], rows)

# ---------- E4: routing under closures ----------
rows = []
for n in ([2500] if QUICK else [2500, 8000, 20000]):
    I = make_instance(n, seed=1)
    rng = random.Random(n)
    steps = list(range(0, 36 * 60 + 1, 180))
    pairs = [(int(rng.choice(I.warehouses)), int(rng.choice(I.cands))) for _ in range(60)] + \
            [(int(rng.choice(I.demand)), int(rng.choice(I.cands))) for _ in range(140)]
    tot = {"dijkstra": 0.0, "astar": 0.0, "cached": 0.0}
    cr = CachedRouter(I.adj, I.tau)
    mism = 0; nq = 0
    for t in steps:
        for s, d in pairs:
            nq += 1
            t0 = time.perf_counter(); a = sssp(I.adj, s, I.tau, float(t), target=d)[0][d]; tot["dijkstra"] += time.perf_counter() - t0
            t0 = time.perf_counter(); b = astar(I.adj, I.xy, s, d, I.tau, float(t))[0]; tot["astar"] += time.perf_counter() - t0
            t0 = time.perf_counter(); c = cr.query(s, d, float(t)); tot["cached"] += time.perf_counter() - t0
            if not ((a == INF and b == INF and c == INF) or (abs(a - b) < 1e-6 and abs(a - c) < 1e-6)):
                mism += 1
    for k, v in tot.items():
        rows.append([n, len(I.eu), k, nq, f"{1000*v/nq:.4f}", mism, f"{cr.hits/max(1,cr.hits+cr.recomputes):.3f}" if k == "cached" else ""])
write("routing", ["n", "edges", "method", "queries", "ms_per_query", "mismatches", "cache_hit_rate"], rows)

# ---------- E5: knapsack ----------
rows = []
rng = random.Random(11)
for regime, (wlo, whi) in {"small items": (2, 20), "mixed": (5, 80), "chunky items": (20, 200)}.items():
    for W in ([500, 2000] if QUICK else [500, 2000, 10000, 50000]):
        for m in (8, 24):
            gaps, tdp, tgr, ratio_ub = [], [], [], []
            for rep in range(10):
                w = [rng.randint(wlo, whi) * (W // 500) for _ in range(m)]
                v = [int(x * rng.uniform(0.5, 1.5)) + 1 for x in w]
                cnt = [rng.randint(1, 6) for _ in range(m)]
                a = time.perf_counter(); opt, _ = dp_bounded(w, v, cnt, W); tdp.append(time.perf_counter() - a)
                a = time.perf_counter(); g, _ = greedy_ratio(w, v, cnt, W); tgr.append(time.perf_counter() - a)
                ub = fractional_bound(w, v, cnt, W)
                gaps.append(100 * (opt - g) / opt); ratio_ub.append(100 * (ub - opt) / opt)
            rows.append([regime, W, m, f"{st.mean(gaps):.3f}", f"{max(gaps):.3f}", f"{st.mean(ratio_ub):.3f}", f"{1000*st.mean(tdp):.3f}", f"{1000*st.mean(tgr):.4f}"])
write("knapsack", ["regime", "W", "items", "greedy_gap_pct_mean", "greedy_gap_pct_max", "frac_bound_gap_pct", "dp_ms", "greedy_ms"], rows)

# ---------- E6: priority queue ----------
rows = []
for m in ([1000, 10000] if QUICK else [1000, 10000, 20000, 100000]):
    rng = random.Random(m)
    items = [(rng.random(), i) for i in range(m)]
    for Q in (HeapQueue, SortedListQueue, ResortQueue):
        if Q is ResortQueue and m > 20000: continue
        q = Q(); t0 = time.perf_counter()
        for k, (u, x) in enumerate(items):
            q.push(u, x)
            if k % 3 == 2: q.pop()
        while (hasattr(q, "h") and q.h) or (hasattr(q, "a") and q.a): q.pop()
        rows.append([m, Q.name, f"{time.perf_counter()-t0:.5f}"])
write("dispatch", ["requests", "structure", "time_s"], rows)

# ---------- E7: ablation (end to end) ----------
variants = {
    "full system": {},
    "- local search (random camps)": {"fl": "random"},
    "- local search (greedy only)": {"fl": "greedy"},
    "- min-cost flow (nearest camp)": {"assign": "nearest"},
    "- dynamic routing (static routes)": {"policy": "static"},
    "+ risk-aware weights (alpha=2)": {"alpha": 2.0},
    "- knapsack DP (greedy loading)": {"kn": "greedy"},
    "clairvoyant routing (assigned camp)": {"policy": "oracle"},
}
rows = []
for seed in SEEDS:
    I = make_instance(2500, seed=seed)
    for name, ov in variants.items():
        r = run(I, {**BASE, **ov}, seed)
        rows.append([seed, name] + [f"{r[k]:.3f}" for k in ["stranded_pct", "evac_mean_min", "evac_p95_min", "overload_pct", "supply_delivered_pct", "supply_cost", "kit_utility", "t_matrix", "t_select", "t_assign"]])
write("ablation", ["seed", "variant", "stranded_pct", "evac_mean_min", "evac_p95_min", "overload_pct", "supply_delivered_pct", "supply_cost", "kit_utility", "t_matrix", "t_select", "t_assign"], rows)

# ---------- E8: pipeline scalability ----------
rows = []
for n in ([2500, 5000] if QUICK else [2500, 5000, 10000, 20000]):
    I = make_instance(n, seed=2)
    t0 = time.perf_counter(); r = run(I, {**BASE, "p": 12}, 2); tt = time.perf_counter() - t0
    rows.append([n, len(I.eu), len(I.demand), f"{tt:.2f}", f"{r['t_matrix']:.2f}", f"{r['t_select']:.3f}", f"{r['t_assign']:.2f}", f"{r['stranded_pct']:.2f}", f"{r['evac_mean_min']:.1f}"])
write("scalability", ["n_nodes", "edges", "demand_nodes", "total_s", "t_matrix_s", "t_select_s", "t_assign_s", "stranded_pct", "evac_mean_min"], rows)
print("DONE")
