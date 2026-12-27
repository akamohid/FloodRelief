"""Synthetic flood-region generator: road network, river, population, time-dependent road closures.

Units: km for distance, minutes for time, people for population.
"""
import math
import numpy as np
from dataclasses import dataclass
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

L = 200.0                 # region is L x L km
R0, G = 1.0, 0.6          # initial flood radius (km) and growth (km/h)
TMAX_H = 36.0             # horizon (hours)
R_AFF = 16.0              # nodes closer than this to the river are flooded within ~25 h (demand)
R_SAFE = 22.0             # candidate camps must stay dry for the whole horizon
SPEEDS, SPEED_P = [20.0, 35.0, 55.0], [0.5, 0.35, 0.15]   # km/h
VMAX = 55.0


@dataclass
class Instance:
    n: int
    xy: np.ndarray
    eu: np.ndarray
    ev: np.ndarray
    ew: np.ndarray          # travel time, minutes
    tau: np.ndarray         # closure time per edge, minutes (inf = never closes)
    risk: np.ndarray        # 0..1, higher = closes sooner
    is_bridge: np.ndarray
    adj: list               # adj[u] = [(v, w, eid), ...]
    pop: np.ndarray
    dr: np.ndarray          # node distance to river, km
    demand: np.ndarray      # node ids that will be flooded (need evacuation)
    cands: np.ndarray       # candidate camp sites (always dry)
    warehouses: np.ndarray
    seed: int


def river_y(x):
    return L / 2 + 25.0 * np.sin(2 * np.pi * x / 140.0 + 0.7)


def dist_to_river(x, y):
    dx = 1e-3
    f = river_y(x)
    slope = (river_y(x + dx) - f) / dx
    return np.abs(y - f) / np.sqrt(1 + slope ** 2)


def make_instance(n=2500, seed=0, n_cands=150, n_wh=3, p_bridge=0.05, mean_pop=900.0):
    rng = np.random.default_rng(seed)
    # nodes: mix of uniform villages and clustered towns
    n_cl = int(0.4 * n)
    centers = rng.uniform(10, L - 10, size=(max(4, n // 60), 2))
    cl = centers[rng.integers(0, len(centers), n_cl)] + rng.normal(0, 6.0, (n_cl, 2))
    xy = np.vstack([rng.uniform(0, L, (n - n_cl, 2)), cl]).clip(0, L)
    # k nearest neighbour roads
    tree = cKDTree(xy)
    _, nb = tree.query(xy, k=5)
    pairs = {(min(i, j), max(i, j)) for i in range(n) for j in nb[i, 1:] if i != j}
    side = np.sign(xy[:, 1] - river_y(xy[:, 0]))
    # roads crossing the river exist only at a few bridges
    pairs = [(a, b) for a, b in pairs if side[a] == side[b] or rng.random() < p_bridge]
    # connect remaining components with the nearest pair
    def comps(pr):
        a = np.array([p[0] for p in pr]); b = np.array([p[1] for p in pr])
        return connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)[1]
    lab = comps(pairs)
    big = np.bincount(lab).argmax()
    gi = np.where(lab == big)[0]
    gtree = cKDTree(xy[gi])
    pairs = list(pairs)
    for c in np.unique(lab):
        if c == big:
            continue
        mem = np.where(lab == c)[0]
        dd, ii = gtree.query(xy[mem])
        k = dd.argmin()
        pairs.append((int(mem[k]), int(gi[ii[k]])))
    eu = np.array([p[0] for p in pairs]); ev = np.array([p[1] for p in pairs])
    length = np.linalg.norm(xy[eu] - xy[ev], axis=1)
    speed = rng.choice(SPEEDS, size=len(eu), p=SPEED_P)
    ew = length / speed * 60.0
    # closures
    mid = (xy[eu] + xy[ev]) / 2
    d_e = dist_to_river(mid[:, 0], mid[:, 1])
    is_bridge = side[eu] != side[ev]
    close_h = (d_e + rng.normal(0, 1.5, len(eu)) - R0) / G
    close_h = np.where(close_h < 0, 0.0, close_h)
    close_h = np.where(is_bridge, rng.uniform(10, 30, len(eu)), close_h)   # bridges fail at random times
    tau = np.where(close_h <= TMAX_H, close_h * 60.0, np.inf)
    risk = np.where(np.isinf(tau), 0.0, 1.0 - tau / (TMAX_H * 60.0))
    adj = [[] for _ in range(n)]
    for e in range(len(eu)):
        u, v, w = int(eu[e]), int(ev[e]), float(ew[e])
        adj[u].append((v, w, e)); adj[v].append((u, w, e))
    # population and node roles
    pop = rng.lognormal(math.log(mean_pop), 0.9, n)
    pop = np.round(pop * (mean_pop * n / pop.sum())).astype(int).clip(50)
    dr = dist_to_river(xy[:, 0], xy[:, 1])
    demand = np.where(dr <= R_AFF)[0]
    dry = np.where(dr >= R_SAFE)[0]
    cands = rng.choice(dry, size=min(n_cands, len(dry)), replace=False)
    far = np.where(dr >= 35.0)[0]
    wh = rng.choice(far, size=n_wh, replace=False)
    return Instance(n, xy, eu, ev, ew, tau, risk, is_bridge, adj, pop, dr, demand, np.sort(cands), wh, seed)


def plan_adj(inst, alpha):
    """Adjacency with risk-adjusted weights w*(1+alpha*risk) for planning."""
    if alpha == 0:
        return inst.adj
    out = [[] for _ in range(inst.n)]
    for u in range(inst.n):
        out[u] = [(v, w * (1.0 + alpha * inst.risk[e]), e) for v, w, e in inst.adj[u]]
    return out
