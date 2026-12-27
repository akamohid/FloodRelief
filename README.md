# FloodRelief

When a river floods, roads close while the relief work is still going on. A plan that looks good in the first hour can be useless by the tenth.

This project plans flood relief on a road network that keeps losing roads. It decides which camps to open, which camp each community goes to, how supplies reach the camps, what each truck carries, and how people are rerouted when a road closes.

We built it as our semester project for Design and Analysis of Algorithms at NUST SEECS.

## How it works

| Step | Method | Compared with |
|---|---|---|
| Choose camps (p-median, NP-hard) | Greedy, then swap local search | Exact ILP, LP bound, greedy only, random, minimax |
| Assign communities, send supplies | Min-cost flow | Greedy nearest, Bellman-Ford version |
| Route people | Dijkstra with rerouting | Static routes, A*, a router that knows all closures |
| Load trucks | Bounded knapsack DP | Greedy by value per kg |
| Order urgent requests | Binary heap | Sorted list, unsorted scan |

The route cache and the request queue are tested on their own. They are not part of the end-to-end run yet.

## Results

Averages over 5 generated districts with 2,500 road nodes and 12 camps:

| | Static routes | With rerouting |
|---|---|---|
| People stranded | 18.9% | 8.2% |
| Supplies delivered | 65.6% | 77.8% |

About 8% of people are cut off before they can leave, whichever routing is used.

- With 10 camps, siting stayed within 0.07% of the LP bound on average at every size we tried.
- Min-cost flow kept every camp within capacity. Sending everyone to the nearest camp overloaded camps by 12.3%.
- Planning took 19.5 seconds on 10,000 nodes and 96.4 seconds on 20,000. The assignment step is the slow part.

![Routing, flow, truck loading and queue comparisons](code/charts/components.png)

## Running it

You need Python 3.10 or newer.

```
pip install -r requirements.txt
cd code
python tests.py
```

Run everything from inside `code`. To try one full plan on a small district:

```
python -c "from network import make_instance; from pipeline import run; r = run(make_instance(2500, seed=1), {}, seed=1); print(round(r['stranded_pct'], 1), '% stranded,', round(r['evac_mean_min'], 1), 'min average trip')"
```

To repeat the experiments:

```
python experiments.py quick    # short version, a few minutes
python experiments.py          # full version, 35 to 60 minutes
python run_stage.py E2 E7      # only the ones you name
python analyze.py              # redraws the charts
```

These overwrite the files in `results` and `charts`.

## Files

| File | What it does |
|---|---|
| `network.py` | Generates the district: roads, river, bridges, population, closures |
| `routing.py` | Dijkstra, A*, time-dependent Dijkstra, cached router |
| `facility.py` | Camp siting methods and the exact ILP and LP |
| `flow.py` | Min-cost flow and the greedy baseline |
| `knapsack.py` | Truck loading |
| `dispatch.py` | Request queues |
| `pipeline.py` | Runs the whole plan from start to finish |
| `experiments.py`, `run_stage.py` | Experiments E1 to E8 |
| `analyze.py` | Charts and summary data |
| `tests.py` | Checks against SciPy, brute force and an LP solver |

## Data

The data is synthetic. We had no live road or flood data, so `make_instance` in `network.py` generates a 200 km by 200 km district with a river, a few bridges and clustered towns. Seeds are fixed, so the same district comes out every time. To use a real network, replace that function.

## Limitations

- The numbers depend on our generator and need checking on a real district.
- Camp siting ignores capacity. It is only enforced in the assignment step.
- There is no traffic, and the flood spreads out from the river at a steady rate.

## Team Members

- **Mohid Arshad** — [GitHub](https://github.com/akamohid) | [LinkedIn](https://www.linkedin.com/in/akamohid/)  
- **Mohammad Hasnain** — [LinkedIn](https://www.linkedin.com/in/mohammad-hasnain-3670452a7/)  
- **Tahir Mehmood** — [LinkedIn](https://www.linkedin.com/in/tahir-mehmood-622a412a0/)

## License

MIT, see [LICENSE](LICENSE).
