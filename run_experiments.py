"""Run the paper's experiments (E1-E4) and the extensions (extensions: E5 Predictor, E6 Zone Brokers).

Usage
  .venv/bin/python run_experiments.py                 # everything
  .venv/bin/python run_experiments.py e1 e5           # selected experiments
  .venv/bin/python run_experiments.py e6 --seeds 3    # fewer seeds (quick look)

Writes results/<exp>.json (mean, 95% CI with Student's t, raw values) and
results/REPORT.md (markdown tables).
"""
import argparse
import json
import math
import pathlib
import statistics
import sys
import time
from multiprocessing import Pool

from predictive_agent_negotiation_for_dynamic_allocation import ClusterModel

OUT = pathlib.Path(__file__).parent / "results"
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}

S10, S5 = 10, 5
# Predictor variants: name -> extra ClusterModel kwargs
PRED = {"predictor-q50": dict(predictor=True, pred_q=0.5),
        "predictor-q90": dict(predictor=True, pred_q=0.9)}


def kw(policy):
    base = {"rr": dict(policy="rr"), "swarm": dict(policy="swarm"), "k8s": dict(policy="k8s"),
            "pada": dict(policy="agent"), "pada-k8": dict(policy="agent", cfp_k=8)}
    if policy in base:
        return base[policy]
    if policy in PRED:
        return dict(policy="agent", **PRED[policy])
    if policy.startswith("zone-brokers"):          # zone-brokers<size>[t<tries>]
        size, _, tries = policy[len("zone-brokers"):].partition("t")
        return dict(policy="agent", zone_size=int(size), zones_try=int(tries or 2))
    raise ValueError(policy)


def experiments():
    """Each experiment: list of (row label, column label, model kwargs, n seeds)."""
    E = {}
    E["e1"] = [(f"rho={ld}", p, dict(kw(p), load=ld), S10)
               for ld in (0.8, 1.0, 1.2) for p in ("rr", "swarm", "k8s", "pada")]
    E["e2"] = [(f"sigma={s}", p, dict(kw(p), load=1.0, noise=s), S10)
               for s in (0.0, 0.2, 0.4, 0.6) for p in ("k8s", "pada")]
    E["e3"] = [(f"nodes={n}", p, dict(kw(p), n_nodes=n, load=1.0, horizon=1200, warmup=200), S5)
               for n in (10, 50, 100, 200) for p in ("k8s", "pada", "pada-k8")]
    E["e4"] = [(f"theta={th}", f"A={ag}", dict(kw("pada"), load=1.0, thresh=th, aging=ag), S5)
               for th in (0.85, 0.90, 0.95) for ag in (15, 30)]
    # Extension 1: Predictor Agent
    E["e5"] = [(f"rho={ld} sigma={s}", p, dict(kw(p), load=ld, noise=s), S10)
               for ld, s in ((1.0, 0.2), (1.0, 0.4), (1.0, 0.6), (1.2, 0.4))
               for p in ("k8s", "pada", "predictor-q50", "predictor-q90")]
    # Extension 2: Zone Brokers (hierarchical control plane)
    E["e6"] = [(f"nodes={n}", p, dict(kw(p), n_nodes=n, load=1.0, horizon=1200, warmup=200), S5)
               for n in (50, 100, 200)
               for p in ("k8s", "pada", "pada-k8", "zone-brokers10", "zone-brokers10t3")] + \
              [("nodes=20 rho=1.2", p, dict(kw(p), load=1.2), S10)
               for p in ("k8s", "pada", "pada-k8", "zone-brokers5")]
    return E


def run_one(args):
    kwargs, seed = args
    return ClusterModel(seed=seed, **kwargs).run()


def summarise(rows):
    out = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        m = statistics.mean(vals)
        n = len(vals)
        ci = T95[n - 1] * statistics.stdev(vals) / math.sqrt(n) if n > 1 else 0.0
        out[k] = {"mean": m, "ci": ci, "median": statistics.median(vals), "raw": vals}
    return out


COLS = [("sla_viol", "SLA viol %", 1, True), ("evictions", "evictions (median)", 1, False),
        ("cpu_util", "CPU util %", 1, False), ("resp_mean", "mean resp s", 1, False),
        ("resp_p95", "p95 resp s", 0, False), ("msgs_per_task", "msgs/task", 0, False),
        ("decision_us", "µs/decision", 1, False)]


def table(name, res):
    lines = [f"## {name.upper()}", "",
             "| config | policy | " + " | ".join(c[1] for c in COLS) + " |",
             "|---|---|" + "---|" * len(COLS)]
    for key, s in res.items():
        row, col = key.split(" | ")
        cells = []
        for k, _, d, ci in COLS:
            v = s[k]["median"] if k == "evictions" else s[k]["mean"]
            cells.append(f"{v:,.{d}f}" + (f" ± {s[k]['ci']:.{d}f}" if ci else ""))
        lines.append(f"| {row} | {col} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="*", default=["e1", "e2", "e3", "e4", "e5", "e6"])
    ap.add_argument("--seeds", type=int, help="override number of seeds")
    ap.add_argument("--jobs", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    E = experiments()
    with Pool(a.jobs) as pool:
        for name in a.exps:
            t0 = time.time()
            res = {}
            for row, col, kwargs, n in E[name]:
                seeds = range(1, (a.seeds or n) + 1)
                rows = pool.map(run_one, [(kwargs, s) for s in seeds])
                res[f"{row} | {col}"] = summarise(rows)
                print(f"{name} {row:>20} {col:>14}  SLA {res[f'{row} | {col}']['sla_viol']['mean']:6.2f}%"
                      f"  evict {res[f'{row} | {col}']['evictions']['median']:8.1f}"
                      f"  msgs {res[f'{row} | {col}']['msgs_per_task']['mean']:7.1f}",
                      file=sys.stderr, flush=True)
            (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
            print(f"{name} done in {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    report = ["# Predictive Agent Negotiation for Dynamic Allocation results (PADA = paper baseline)", "",
              "Mean ± 95% CI (Student's t); evictions are medians.", ""]
    for name in ("e1", "e2", "e3", "e4", "e5", "e6"):
        p = OUT / f"{name}.json"
        if p.exists():
            report.append(table(name, json.loads(p.read_text())))
    (OUT / "REPORT.md").write_text("\n".join(report))
    print("wrote results/REPORT.md", file=sys.stderr)


if __name__ == "__main__":
    main()
