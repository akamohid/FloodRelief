"""Bounded knapsack for loading a relief truck (capacity in kg)."""
import numpy as np


def dp_bounded(weights, values, counts, W):
    """Exact DP, O(m' * W) where m' is the number of items after binary splitting."""
    items = []                               # (orig index, multiplicity, weight, value)
    for i, (w, v, c) in enumerate(zip(weights, values, counts)):
        k = 1
        while c > 0:
            take = min(k, c)
            items.append((i, take, w * take, v * take))
            c -= take; k *= 2
    dp = np.zeros(W + 1, dtype=np.int64)
    keep = np.zeros((len(items), W + 1), dtype=bool)
    for r, (_, _, w, v) in enumerate(items):
        if w > W:
            continue
        cand = dp[:W + 1 - w] + v
        better = cand > dp[w:]
        keep[r, w:] = better
        dp[w:] = np.where(better, cand, dp[w:])
    # reconstruct
    chosen = [0] * len(weights)
    cap = int(dp.argmax()) if False else W
    for r in range(len(items) - 1, -1, -1):
        if keep[r, cap]:
            i, mult, w, v = items[r]
            chosen[i] += mult
            cap -= w
    return int(dp[W]), chosen


def greedy_ratio(weights, values, counts, W):
    order = sorted(range(len(weights)), key=lambda i: -values[i] / weights[i])
    chosen = [0] * len(weights); cap = W; tot = 0
    for i in order:
        k = min(counts[i], cap // weights[i])
        chosen[i] = k; cap -= k * weights[i]; tot += k * values[i]
    return tot, chosen


def fractional_bound(weights, values, counts, W):
    order = sorted(range(len(weights)), key=lambda i: -values[i] / weights[i])
    cap = W; tot = 0.0
    for i in order:
        k = min(counts[i], cap / weights[i])
        tot += k * values[i]; cap -= k * weights[i]
        if cap <= 0:
            break
    return tot
