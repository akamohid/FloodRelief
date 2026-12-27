"""Facility location (relief camp siting): p-median family. NP-hard, so we compare heuristics to exact ILP/LP bound.
D is an (n_demand x n_candidates) cost matrix, w the demand weights (population)."""
import time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix, csr_matrix, hstack, vstack, identity, kron


def cost(D, w, S):
    return float((w * D[:, list(S)].min(axis=1)).sum())


def random_sel(D, w, p, rng):
    return list(rng.choice(D.shape[1], p, replace=False))


def greedy_add(D, w, p):
    n, C = D.shape
    cur = np.full(n, D.max() * 2 + 1.0)
    S = []
    for _ in range(p):
        tot = (w[:, None] * np.minimum(D, cur[:, None])).sum(axis=0)
        tot[S] = np.inf
        j = int(tot.argmin())
        S.append(j)
        cur = np.minimum(cur, D[:, j])
    return S


def swap_local_search(D, w, S0, max_iter=200):
    """Best-improvement interchange (Teitz-Bart / Whitaker style), vectorised over all (add, drop) pairs."""
    n, C = D.shape
    S = list(S0)
    it = 0
    while it < max_iter:
        it += 1
        sub = D[:, S]
        order = np.argsort(sub, axis=1)
        c1 = order[:, 0]
        d1 = sub[np.arange(n), c1]
        d2 = sub[np.arange(n), order[:, 1]] if len(S) > 1 else np.full(n, np.inf)
        M1 = np.minimum(D, d1[:, None])
        M2 = np.minimum(D, d2[:, None])
        base = (w[:, None] * (M1 - d1[:, None])).sum(axis=0)          # change from adding f, per f
        diff = w[:, None] * (M2 - M1)
        best, bf, br = 0.0, -1, -1
        for r in range(len(S)):
            extra = diff[c1 == r].sum(axis=0)
            delta = base + extra
            delta[S] = np.inf
            f = int(delta.argmin())
            if delta[f] < best - 1e-9:
                best, bf, br = float(delta[f]), f, r
        if bf < 0:
            break
        S[br] = bf
    return S, it


def greedy_minimax(D, p):
    """Greedy k-center style: add the site that most reduces the worst-case distance."""
    n, C = D.shape
    cur = np.full(n, np.inf)
    S = []
    for _ in range(p):
        worst = np.minimum(D, cur[:, None]).max(axis=0)
        worst[S] = np.inf
        j = int(worst.argmin())
        S.append(j)
        cur = np.minimum(cur, D[:, j])
    return S


def pmedian_ilp(D, w, p, integer=True, time_limit=60):
    """Exact p-median via MILP (HiGHS). integer=False gives the LP relaxation (a lower bound)."""
    n, C = D.shape
    nv = C + n * C            # y_j then x_ij (row-major)
    c = np.concatenate([np.zeros(C), (w[:, None] * D).ravel()])
    # sum_j x_ij = 1
    A1 = kron(identity(n), np.ones((1, C)), format="csr")
    A1 = hstack([csr_matrix((n, C)), A1])
    # x_ij - y_j <= 0
    X = identity(n * C, format="csr")
    Y = kron(np.ones((n, 1)), identity(C), format="csr")
    A2 = hstack([-Y, X])
    # sum y = p
    A3 = csr_matrix(np.concatenate([np.ones(C), np.zeros(n * C)])[None, :])
    cons = [LinearConstraint(A1, 1, 1), LinearConstraint(A2, -np.inf, 0), LinearConstraint(A3, p, p)]
    integrality = np.concatenate([np.ones(C) if integer else np.zeros(C), np.zeros(n * C)])
    t = time.perf_counter()
    res = milp(c, constraints=cons, integrality=integrality, bounds=Bounds(0, 1),
               options={"time_limit": time_limit, "disp": False})
    el = time.perf_counter() - t
    sel = [int(j) for j in np.where(res.x[:C] > 0.5)[0]] if (integer and res.x is not None) else None
    return res.fun, sel, el, res.status
