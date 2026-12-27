"""End-to-end relief pipeline: siting -> assignment -> evacuation under closures -> supply flow -> truck loading."""
import time
import numpy as np
from network import plan_adj, TMAX_H
from routing import sssp, td_dijkstra, INF
from facility import greedy_add, swap_local_search, greedy_minimax, random_sel
from flow import transport_ssp, greedy_nearest
from knapsack import dp_bounded, greedy_ratio

PEN = 600.0            # minutes: cost of a demand node with no road route (needs boat/airlift)
KITS = [               # name, kg per unit, utility per unit, stock (units)
    ("food pallet", 800, 600, 40), ("water tank", 1500, 700, 30), ("medical pallet", 350, 1500, 12),
    ("tent bundle", 900, 700, 30), ("blanket bale", 250, 260, 40), ("generator", 2200, 2000, 6),
    ("boat + engine", 3100, 2500, 5), ("water purifier", 1700, 1900, 6)]
DEFAULT = dict(p=12, alpha=0.0, fl="local", assign="mcmf", policy="reactive", kn="dp",
               cap_factor=1.25, tdep=360.0, t_supply=900.0, R=None, trucks=12, truck_kg=10000, shortage=0.8)


def plan_matrix(inst, alpha, nodes_from, nodes_to):
    """Cost matrix over the t=0 road graph with risk-adjusted weights; parents kept for path reconstruction."""
    adjp = plan_adj(inst, alpha)
    D = np.full((len(nodes_to), len(nodes_from)), PEN)
    pars = []
    for j, c in enumerate(nodes_from):
        dist, par, _ = sssp(adjp, int(c), inst.tau, 0.0)
        pars.append(par)
        dv = np.array([dist[int(i)] for i in nodes_to])
        D[:, j] = np.where(np.isinf(dv), PEN, dv)
    return D, pars


def select(D, w, cfg, rng):
    p = cfg["p"]
    if cfg["R"] is not None:
        D = D + 2.0 * np.maximum(0.0, D - cfg["R"])
    f = cfg["fl"]
    if f == "random":
        return random_sel(D, w, p, rng)
    if f == "greedy":
        return greedy_add(D, w, p)
    if f == "minimax":
        return greedy_minimax(D, p)
    return swap_local_search(D, w, greedy_add(D, w, p))[0]


def walk(inst, par, i, t):
    """Follow parent pointers from node i toward the tree root. Returns edges."""
    out = []
    v = i
    while par[v] is not None:
        u, e = par[v]
        out.append((v, u, e))
        v = u
    return out


def run(inst, cfg=None, seed=0):
    cfg = {**DEFAULT, **(cfg or {})}
    rng = np.random.default_rng(seed)
    dem, cands = inst.demand, inst.cands
    w = inst.pop[dem].astype(float)
    tot_pop = float(w.sum())
    t0 = time.perf_counter()
    D, pars = plan_matrix(inst, cfg["alpha"], cands, dem)
    t_matrix = time.perf_counter() - t0
    t1 = time.perf_counter()
    S = select(D, w, cfg, rng)
    t_select = time.perf_counter() - t1
    t2 = time.perf_counter()
    cap = cfg["cap_factor"] * tot_pop / len(S)
    Ds = D[:, S]
    if cfg["assign"] == "mcmf":
        C = [[None if Ds[i, j] >= PEN else int(round(Ds[i, j] * 10)) for j in range(len(S))] for i in range(len(dem))]
        flows, _, shipped, aug = transport_ssp([int(x) for x in w], [int(cap)] * len(S), C)
        groups = [(i, S[j], f) for (i, j), f in flows.items()]
        assigned = np.zeros(len(dem))
        for i, _, f in groups:
            assigned[i] += f
        unassigned = float((w - assigned).clip(0).sum())
    else:
        groups, unassigned = [], 0.0
        for i in range(len(dem)):
            j = int(Ds[i].argmin())
            if Ds[i, j] >= PEN:
                unassigned += w[i]
            else:
                groups.append((i, S[j], w[i]))
    t_assign = time.perf_counter() - t2
    load = {}
    for _, c, f in groups:
        load[c] = load.get(c, 0) + f
    overload = sum(max(0.0, v - cap) for v in load.values()) / tot_pop
    # --- evacuation under closures
    tdep = rng.uniform(0, cfg["tdep"], len(dem))
    camp_set = {int(cands[c]) for c in S}
    tau, ew = inst.tau, inst.ew
    stranded = unassigned
    times, weights = [], []
    reroutes = 0
    for i, c, f in groups:
        src = int(dem[i]); camp = int(cands[c]); t = float(tdep[i]); start = t
        pol = cfg["policy"]
        if pol == "oracle":
            tt, _ = td_dijkstra(inst.adj, src, camp, tau, t)
            if tt == INF:
                stranded += f
            else:
                times.append(tt); weights.append(f)
            continue
        edges = walk(inst, pars[c], src, t)
        node, ok, k = src, True, 0
        while True:
            blocked = False
            for (u, v, e) in edges:
                if tau[e] <= t:
                    blocked = True
                    node = u
                    break
                t += ew[e]
            if not blocked:
                break
            if pol == "static" or k >= 6:
                ok = False
                break
            k += 1; reroutes += 1
            dist, par, hit = sssp(inst.adj, node, tau, t, targets=camp_set)
            if hit is None:
                ok = False
                break
            edges = []
            v = hit
            while v != node:
                u, e = par[v]
                edges.append((u, v, e)); v = u
            edges.reverse()
        if ok:
            times.append(t - start); weights.append(f)
        else:
            stranded += f
    times, weights = np.array(times), np.array(weights)
    evac_mean = float((times * weights).sum() / weights.sum()) if len(times) else float("nan")
    evac_p95 = float(np.quantile(np.repeat(times, 1), 0.95)) if len(times) else float("nan")
    # --- supply (warehouse -> camps), priority by camp load; routes planned at t0 (static) or at t_supply (fresh)
    camps_nodes = [int(cands[c]) for c in S]
    camp_ids = list(load.keys())
    need = [int(load[c]) for c in camp_ids]
    stock = int(sum(need) * cfg["shortage"] / len(inst.warehouses))
    prio = [n_ / max(need) for n_ in need]
    ts = cfg["t_supply"]
    t_plan = 0.0 if cfg["policy"] == "static" else ts
    Cw, stale_par = [], []
    for wnode in inst.warehouses:
        dist, par, _ = sssp(inst.adj, int(wnode), tau, t_plan)
        stale_par.append(par)
        Cw.append([None if dist[int(cands[c])] == INF else int(round(dist[int(cands[c])] * 10)) for c in camp_ids])
    ts0 = time.perf_counter()
    if cfg["assign"] == "mcmf":
        sflows, scost, shipped_s, _ = transport_ssp([stock] * len(inst.warehouses), need, Cw, prio=prio)
    else:
        sflows, scost, shipped_s = greedy_nearest([stock] * len(inst.warehouses), need, Cw)
    t_supply_solve = time.perf_counter() - ts0
    delivered = 0
    for (a, b), f in sflows.items():
        par = stale_par[a]
        v, okp = int(cands[camp_ids[b]]), True
        while par[v] is not None:
            u, e = par[v]
            if tau[e] <= ts:
                okp = False; break
            v = u
        delivered += f if okp else 0
    total_need = sum(need)
    wgt_unmet = sum((1 - 0) * 0 for _ in [0])
    # --- truck loading
    wts = [k[1] for k in KITS]; vals = [k[2] for k in KITS]; stk = [k[3] for k in KITS]
    util = 0
    tk0 = time.perf_counter()
    for _ in range(cfg["trucks"]):
        best, ch = (dp_bounded if cfg["kn"] == "dp" else greedy_ratio)(wts, vals, stk, cfg["truck_kg"])
        util += best
        stk = [s - c for s, c in zip(stk, ch)]
    t_kn = time.perf_counter() - tk0
    return dict(camps=len(S), tot_pop=tot_pop, stranded_pct=100 * stranded / tot_pop, unassigned_pct=100 * unassigned / tot_pop,
                evac_mean_min=evac_mean, evac_p95_min=evac_p95, overload_pct=100 * overload, reroutes=reroutes,
                supply_delivered_pct=100 * delivered / total_need, supply_shipped_pct=100 * shipped_s / total_need,
                supply_cost=scost, kit_utility=util, t_matrix=t_matrix, t_select=t_select, t_assign=t_assign,
                t_supply=t_supply_solve, t_knap=t_kn, selection=S)
