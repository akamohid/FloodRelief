"""Min-cost max-flow by successive shortest paths (SSP), with Dijkstra + potentials or plain Bellman-Ford."""
import heapq
from collections import deque

INF = float("inf")


class MCMF:
    def __init__(self, n):
        self.n = n
        self.g = [[] for _ in range(n)]     # edge = [to, cap, cost, rev_idx]

    def add_edge(self, u, v, cap, cost):
        self.g[u].append([v, cap, cost, len(self.g[v])])
        self.g[v].append([u, 0, -cost, len(self.g[u]) - 1])
        return len(self.g[u]) - 1

    def solve(self, s, t, method="dijkstra", limit=INF):
        n, g = self.n, self.g
        flow = cost = 0
        aug = 0
        h = [0] * n                          # potentials (all initial costs are >= 0 here)
        while flow < limit:
            if method == "dijkstra":
                dist = [INF] * n
                prev = [None] * n
                dist[s] = 0
                pq = [(0, s)]
                while pq:
                    d, u = heapq.heappop(pq)
                    if d > dist[u]:
                        continue
                    for i, (v, cap, c, _) in enumerate(g[u]):
                        if cap > 0:
                            nd = d + c + h[u] - h[v]
                            if nd < dist[v]:
                                dist[v] = nd
                                prev[v] = (u, i)
                                heapq.heappush(pq, (nd, v))
                if dist[t] == INF:
                    break
                for v in range(n):
                    if dist[v] < INF:
                        h[v] += dist[v]
            else:                              # Bellman-Ford / SPFA, no potentials
                dist = [INF] * n
                prev = [None] * n
                dist[s] = 0
                inq = [False] * n
                dq = deque([s])
                while dq:
                    u = dq.popleft()
                    inq[u] = False
                    for i, (v, cap, c, _) in enumerate(g[u]):
                        if cap > 0 and dist[u] + c < dist[v]:
                            dist[v] = dist[u] + c
                            prev[v] = (u, i)
                            if not inq[v]:
                                inq[v] = True
                                dq.append(v)
                if dist[t] == INF:
                    break
            # bottleneck
            f = limit - flow
            v = t
            while v != s:
                u, i = prev[v]
                f = min(f, g[u][i][1])
                v = u
            v = t
            while v != s:
                u, i = prev[v]
                e = g[u][i]
                e[1] -= f
                g[v][e[3]][1] += f
                cost += f * e[2]
                v = u
            flow += f
            aug += 1
        return flow, cost, aug


def transport_ssp(supply, demand, C, method="dijkstra", unmet_cost=None, prio=None):
    """Transportation problem supply[i] -> demand[j] with unit cost C[i][j] (None = no road).
    Returns flows dict {(i,j): units}, total cost, shipped, augmentations.
    prio[j] in [0,1] makes high-priority demands be served first when supply is short."""
    m, k = len(supply), len(demand)
    S, T = m + k, m + k + 1
    net = MCMF(m + k + 2)
    for i in range(m):
        net.add_edge(S, i, supply[i], 0)
    idx = {}
    for i in range(m):
        for j in range(k):
            if C[i][j] is not None:
                idx[(i, j)] = (i, net.add_edge(i, m + j, 10 ** 12, int(C[i][j])))
    big = 0 if prio is None else 100000
    for j in range(k):
        pc = 0 if prio is None else int(big * (1.0 - prio[j]))
        net.add_edge(m + j, T, demand[j], pc)
    flow, cst, aug = net.solve(S, T, method)
    flows = {}
    for (i, j), (u, ei) in idx.items():
        e = net.g[u][ei]
        f = net.g[e[0]][e[3]][1]
        if f > 0:
            flows[(i, j)] = f
    real_cost = sum(f * C[i][j] for (i, j), f in flows.items())
    return flows, real_cost, flow, aug


def greedy_nearest(supply, demand, C, order=None):
    """Heuristic: serve demands in the given order, each from the cheapest warehouse with stock left."""
    s = list(supply); flows = {}; cst = 0; shipped = 0
    for j in (order if order is not None else range(len(demand))):
        need = demand[j]
        for i in sorted(range(len(s)), key=lambda i: C[i][j] if C[i][j] is not None else INF):
            if C[i][j] is None or need == 0:
                continue
            f = min(s[i], need)
            if f:
                flows[(i, j)] = flows.get((i, j), 0) + f
                s[i] -= f; need -= f; cst += f * C[i][j]; shipped += f
    return flows, cst, shipped
