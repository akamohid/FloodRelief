"""Shortest-path routines on a graph whose edges close over time (deletion-only)."""
import heapq, math

INF = float("inf")


def sssp(adj, src, tau, t=0.0, target=None, targets=None):
    """Dijkstra on the snapshot at time t (edge usable iff tau[e] > t).
    Stops early at `target` or at the first node in `targets` (set). Returns dist, parent."""
    n = len(adj)
    dist = [INF] * n
    par = [None] * n          # (prev_node, eid)
    dist[src] = 0.0
    pq = [(0.0, src)]
    done = [False] * n
    while pq:
        d, u = heapq.heappop(pq)
        if done[u]:
            continue
        done[u] = True
        if u == target or (targets is not None and u in targets):
            return dist, par, u
        for v, w, e in adj[u]:
            if tau[e] > t and not done[v]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    par[v] = (u, e)
                    heapq.heappush(pq, (nd, v))
    return dist, par, None


def path_edges(par, src, dst):
    out = []
    v = dst
    while v != src:
        u, e = par[v]
        out.append((u, v, e))
        v = u
    out.reverse()
    return out


def astar(adj, xy, src, dst, tau, t=0.0, vmax=55.0):
    """A* with Euclidean-distance / vmax heuristic (admissible and consistent here)."""
    n = len(adj)
    X = xy[:, 0].tolist(); Y = xy[:, 1].tolist()
    gx, gy = X[dst], Y[dst]
    k = 60.0 / vmax
    h = lambda u: math.hypot(X[u] - gx, Y[u] - gy) * k
    g = [INF] * n
    par = [None] * n
    g[src] = 0.0
    pq = [(h(src), src)]
    done = [False] * n
    while pq:
        f, u = heapq.heappop(pq)
        if done[u]:
            continue
        done[u] = True
        if u == dst:
            return g[dst], par
        gu = g[u]
        for v, w, e in adj[u]:
            if tau[e] > t and not done[v]:
                ng = gu + w
                if ng < g[v]:
                    g[v] = ng
                    par[v] = (u, e)
                    heapq.heappush(pq, (ng + h(v), v))
    return INF, par


def td_dijkstra(adj, src, dst, tau, t0):
    """Time-dependent Dijkstra with full knowledge of future closures: an edge can be
    entered at time t only if tau[e] > t. Closures are deletions, so FIFO holds and this is exact."""
    n = len(adj)
    arr = [INF] * n
    par = [None] * n
    arr[src] = t0
    pq = [(t0, src)]
    done = [False] * n
    while pq:
        t, u = heapq.heappop(pq)
        if done[u]:
            continue
        done[u] = True
        if u == dst:
            return t - t0, par
        for v, w, e in adj[u]:
            if tau[e] > t and not done[v]:
                nt = t + w
                if nt < arr[v]:
                    arr[v] = nt
                    par[v] = (u, e)
                    heapq.heappush(pq, (nt, v))
    return INF, par


class CachedRouter:
    """Reuse a previously computed path while none of its edges has closed.
    Correct because closures only delete edges: a shortest path that survives is still shortest."""
    def __init__(self, adj, tau):
        self.adj, self.tau = adj, tau
        self.cache = {}
        self.recomputes = 0
        self.hits = 0

    def query(self, s, d, t):
        hit = self.cache.get((s, d))
        if hit is not None:
            cost, edges = hit
            if edges is None:              # unreachable stays unreachable: edges are only ever deleted
                self.hits += 1
                return INF
            if all(self.tau[e] > t for e in edges):
                self.hits += 1
                return cost
        dist, par, _ = sssp(self.adj, s, self.tau, t, target=d)
        self.recomputes += 1
        if dist[d] == INF:
            self.cache[(s, d)] = (INF, None)
            return INF
        self.cache[(s, d)] = (dist[d], [e for _, _, e in path_edges(par, s, d)])
        return dist[d]
