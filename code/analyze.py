"""results/*.csv -> charts/*.png and results/report_data.json"""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "results"; os.makedirs("charts", exist_ok=True)
fq = pd.read_csv(f"{R}/fl_quality.csv"); tr = pd.read_csv(f"{R}/tradeoffs.csv"); fl = pd.read_csv(f"{R}/flow.csv")
ro = pd.read_csv(f"{R}/routing.csv"); kn = pd.read_csv(f"{R}/knapsack.csv"); dq = pd.read_csv(f"{R}/dispatch.csv")
ab = pd.read_csv(f"{R}/ablation.csv"); sc = pd.read_csv(f"{R}/scalability.csv")
out = {}

# Fig 1: facility location
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
g = fq[fq.algo.isin(["random", "greedy", "greedy+swap", "minimax"])].groupby(["algo", "n_demand"]).gap_vs_lp_pct.mean().unstack(0)
g.plot(ax=ax[0], marker="o", logy=True); ax[0].set_ylabel("gap to LP lower bound (%)"); ax[0].set_xlabel("demand nodes"); ax[0].set_title("Siting quality (p = 10)"); ax[0].grid(alpha=.3)
tt = fq[fq.algo.isin(["greedy", "greedy+swap", "ILP exact", "LP bound"])].groupby(["algo", "n_demand"]).time_s.mean().unstack(0)
tt.plot(ax=ax[1], marker="o", logy=True); ax[1].set_ylabel("seconds"); ax[1].set_xlabel("demand nodes"); ax[1].set_title("Siting time"); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig("charts/fl_quality.png", dpi=130); plt.close(fig)
q = fq.groupby(["algo", "n_demand"]).agg(gap=("gap_vs_lp_pct", "mean"), t=("time_s", "mean"), mx=("max_time_min", "mean")).reset_index()
out["fl"] = q.round(4).to_dict("records")

# Fig 2: trade-offs
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for fl_, d in tr[tr.sweep == "p_sweep"].groupby("variant"):
    m = d.groupby("x")[["evac_mean_min", "evac_p95_min"]].mean()
    ax[0].plot(m.index, m.evac_mean_min, marker="o", label=f"{fl_}: mean"); ax[0].plot(m.index, m.evac_p95_min, ls="--", marker="x", label=f"{fl_}: p95")
ax[0].set_xlabel("camps opened (p)"); ax[0].set_ylabel("evacuation time (min)"); ax[0].legend(fontsize=7); ax[0].set_title("Cost vs speed"); ax[0].grid(alpha=.3)
for pol, d in tr[tr.sweep == "alpha_sweep"].groupby("variant"):
    m = d.groupby("x")[["evac_mean_min", "stranded_pct"]].mean()
    ax[1].plot(m.evac_mean_min, m.stranded_pct, marker="o", label=pol)
    for a, (x, y) in zip(m.index, zip(m.evac_mean_min, m.stranded_pct)): ax[1].annotate(f"a={a}", (x, y), fontsize=7)
ax[1].set_xlabel("mean evacuation time (min)"); ax[1].set_ylabel("people stranded (%)"); ax[1].legend(); ax[1].set_title("Speed vs safety (risk weight a)"); ax[1].grid(alpha=.3)
m = tr[tr.sweep == "radius_sweep"].groupby("x")[["evac_mean_min", "evac_p95_min"]].mean()
ax[2].plot(m.index, m.evac_mean_min, marker="o", label="mean"); ax[2].plot(m.index, m.evac_p95_min, marker="x", label="p95")
ax[2].set_xlabel("soft coverage radius R (min; 0 = none)"); ax[2].set_ylabel("minutes"); ax[2].legend(); ax[2].set_title("Average vs worst-served"); ax[2].grid(alpha=.3)
fig.tight_layout(); fig.savefig("charts/tradeoffs.png", dpi=130); plt.close(fig)
out["tradeoffs"] = {s: tr[tr.sweep == s].groupby(["variant", "x"])[["evac_mean_min", "evac_p95_min", "stranded_pct"]].mean().round(2).reset_index().to_dict("records") for s in tr.sweep.unique()}

# Fig 3: components
fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
r = ro.set_index(["n", "method"]).ms_per_query.unstack(); r.plot.bar(ax=ax[0, 0], rot=0, logy=True); ax[0, 0].set_ylabel("ms per query"); ax[0, 0].set_xlabel("graph nodes"); ax[0, 0].set_title("Routing under closures")
f = fl.groupby(["k", "algo"]).time_s.mean().unstack(); f.plot(ax=ax[0, 1], marker="o", logy=True, logx=True); ax[0, 1].set_ylabel("seconds"); ax[0, 1].set_xlabel("demand nodes k"); ax[0, 1].set_title("Transportation problem"); ax[0, 1].grid(alpha=.3)
k_ = kn.groupby(["regime", "W"]).greedy_gap_pct_mean.mean().unstack(0); k_.plot(ax=ax[1, 0], marker="o", logx=True); ax[1, 0].set_ylabel("greedy gap to DP optimum (%)"); ax[1, 0].set_xlabel("truck capacity W (scaled)"); ax[1, 0].set_title("Truck loading"); ax[1, 0].grid(alpha=.3)
d_ = dq.set_index(["requests", "structure"]).time_s.unstack(); d_.plot(ax=ax[1, 1], marker="o", logy=True, logx=True); ax[1, 1].set_ylabel("seconds"); ax[1, 1].set_title("Priority dispatch queue"); ax[1, 1].grid(alpha=.3)
fig.tight_layout(); fig.savefig("charts/components.png", dpi=130); plt.close(fig)
out["routing"] = ro.to_dict("records"); out["dispatch"] = dq.to_dict("records")
out["flow"] = fl.groupby(["m", "k", "algo"]).agg(t=("time_s", "mean"), cost=("cost", "mean"), shipped=("shipped", "mean"), aug=("augmentations", "mean")).round(5).reset_index().to_dict("records")
out["knapsack"] = kn.to_dict("records")

# Ablation table
cols = ["stranded_pct", "evac_mean_min", "evac_p95_min", "overload_pct", "supply_delivered_pct", "supply_cost", "kit_utility"]
a = ab.groupby("variant")[cols].agg(["mean", "std"])
order = list(dict.fromkeys(ab.variant))
out["ablation"] = {v: {c: [round(a.loc[v, (c, "mean")], 2), round(a.loc[v, (c, "std")], 2)] for c in cols} for v in order}
out["scalability"] = sc.to_dict("records")
json.dump(out, open(f"{R}/report_data.json", "w"), indent=1, default=float)
pd.set_option("display.width", 220)
print(a.xs("mean", axis=1, level=1).loc[order].round(2).to_string())
print(sc.to_string())
