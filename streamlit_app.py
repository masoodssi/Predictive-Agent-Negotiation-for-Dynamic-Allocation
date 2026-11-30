"""Web GUI for testing the simulator.

Run:  .venv/bin/streamlit run streamlit_app.py      (opens http://localhost:8501)

Tabs
  Single run         - one simulation with live charts (queue, utilisation, completions)
  Compare policies   - several policies over several seeds, mean +/- 95% CI
  Saved experiments  - the E1-E6 tables from results/*.json
  Equivalence test   - checks the code still matches the paper's original simulator
"""
import json
import math
import pathlib
import statistics
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import streamlit as st

from predictive_agent_negotiation_for_dynamic_allocation import ClusterModel
from run_experiments import T95, kw, run_one

ROOT = pathlib.Path(__file__).parent
RESULTS = ROOT / "results"

POLICIES = {
    "rr": "Round robin",
    "swarm": "Docker Swarm (spread)",
    "k8s": "Kubernetes (LeastAllocated)",
    "pada": "PADA (all nodes bid)",
    "pada-k8": "PADA (8 sampled nodes bid)",
    "predictor-q50": "PADA + Predictor q=0.5",
    "predictor-q90": "PADA + Predictor q=0.9",
    "zone-brokers5": "PADA + Zone Brokers (zones of 5)",
    "zone-brokers10": "PADA + Zone Brokers (zones of 10, try 2)",
    "zone-brokers10t3": "PADA + Zone Brokers (zones of 10, try 3)",
}
METRICS = {
    "sla_viol": "SLA violations %",
    "evictions": "Evictions",
    "cpu_util": "CPU util %",
    "mem_util": "Memory util %",
    "resp_mean": "Mean response s",
    "resp_p95": "p95 response s",
    "msgs_per_task": "Messages / task",
    "decision_us": "µs / decision",
    "sla_viol_web": "SLA viol. web %",
    "sla_viol_batch": "SLA viol. batch %",
    "sla_viol_mem": "SLA viol. mem %",
}

st.set_page_config(page_title="Agent Negotiation Simulator", layout="wide")
st.title("Predictive Agent Negotiation for Dynamic Allocation")
st.caption("Mesa simulation of PADA (Contract Net scheduler) with the Predictor Agent and "
           "Zone Broker extensions. Set the parameters in the sidebar, then run.")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Cluster & workload")
    n_nodes = st.slider("Nodes", 5, 200, 20, 5)
    load = st.slider("Load ρ (requested CPU / cluster cores)", 0.5, 1.5, 1.0, 0.05)
    noise = st.slider("Request inaccuracy σ", 0.0, 0.8, 0.4, 0.05)
    horizon = st.select_slider("Horizon (simulated s)", [600, 900, 1200, 1800, 3600], 1200)
    warmup = st.number_input("Warm-up (s, not measured)", 0, horizon - 100, min(300, horizon // 6), 50)
    st.header("PADA tuning")
    thresh = st.slider("Refusal threshold θ", 0.70, 1.0, 0.90, 0.01)
    aging = st.slider("Aging A (s before accepting up to 100%)", 5, 60, 15, 5)

common = dict(n_nodes=n_nodes, load=load, noise=noise, horizon=int(horizon),
              warmup=int(warmup), thresh=thresh, aging=aging)


def summarise(rows):
    out = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        n = len(vals)
        ci = T95[n - 1] * statistics.stdev(vals) / math.sqrt(n) if 1 < n <= 10 else 0.0
        out[k] = (statistics.mean(vals), ci)
    return out


tab_run, tab_cmp, tab_saved, tab_test = st.tabs(
    ["▶ Single run", "⚖ Compare policies", "📊 Saved experiments", "✅ Equivalence test"])

# ---------------------------------------------------------------- single run
with tab_run:
    c1, c2 = st.columns([2, 1])
    policy = c1.selectbox("Policy", list(POLICIES), index=3, format_func=lambda p: POLICIES[p])
    seed = c2.number_input("Seed", 1, 10_000, 1)
    if st.button("Run simulation", type="primary", key="run1"):
        model = ClusterModel(seed=int(seed), **common, **kw(policy))
        bar = st.progress(0.0, text="Simulating…")
        trace = []
        end = model.horizon * 2.0
        while model.now < model.horizon or (
                (model.queue or any(n.tasks for n in model.nodes)) and model.now < end):
            model.step()
            if model.now % 10 == 0:
                cores = sum(n.cpu for n in model.nodes)
                mem = sum(n.mem for n in model.nodes)
                trace.append({
                    "time s": model.now,
                    "queued": len(model.queue),
                    "running": sum(len(n.tasks) for n in model.nodes),
                    "completed": len(model.completed),
                    "evictions": model.evictions,
                    "CPU demand %": 100 * sum(t.use_cpu for n in model.nodes for t in n.tasks) / cores,
                    "CPU requested %": 100 * sum(n.req_cpu for n in model.nodes) / cores,
                    "memory used %": 100 * sum(t.use_mem for n in model.nodes for t in n.tasks) / mem,
                })
            if model.now % 100 == 0:
                bar.progress(min(1.0, model.now / end), text=f"Simulating… t = {model.now} s")
        bar.empty()
        m = model.metrics()
        st.success(f"Done: {len(model.all_tasks):,} tasks, simulation ended at t = {model.now} s "
                   f"({m['tasks']:,} measured after warm-up).")

        k = st.columns(6)
        k[0].metric("SLA violations", f"{m['sla_viol']:.1f}%")
        k[1].metric("Evictions", f"{m['evictions']:,}")
        k[2].metric("CPU util", f"{m['cpu_util']:.1f}%")
        k[3].metric("Mean response", f"{m['resp_mean']:.0f} s")
        k[4].metric("p95 response", f"{m['resp_p95']:.0f} s")
        k[5].metric("Messages / task", f"{m['msgs_per_task']:.0f}")

        df = pd.DataFrame(trace).set_index("time s")
        g1, g2 = st.columns(2)
        g1.subheader("Tasks over time")
        g1.line_chart(df[["queued", "running"]])
        g2.subheader("Cluster utilisation %")
        g2.line_chart(df[["CPU demand %", "CPU requested %", "memory used %"]])
        g3, g4 = st.columns(2)
        g3.subheader("Cumulative completions & evictions")
        g3.line_chart(df[["completed", "evictions"]])
        g4.subheader("Per-node mean utilisation % (measured window)")
        nodes_df = pd.DataFrame({
            "CPU %": [100 * statistics.mean(u[0] for u in n.util_samples) for n in model.nodes],
            "memory %": [100 * statistics.mean(u[1] for u in n.util_samples) for n in model.nodes],
        }, index=[f"n{i:03d} ({n.cpu}c)" for i, n in enumerate(model.nodes)])
        g4.bar_chart(nodes_df, stack=False)
        with st.expander("All metrics"):
            st.json(m)

# ---------------------------------------------------------------- compare
with tab_cmp:
    chosen = st.multiselect("Policies", list(POLICIES), ["k8s", "pada", "predictor-q90"],
                            format_func=lambda p: POLICIES[p])
    n_seeds = st.slider("Seeds per policy", 1, 10, 3)
    st.caption(f"{len(chosen) * n_seeds} simulations; they run in parallel on all CPU cores.")
    if st.button("Run comparison", type="primary", disabled=not chosen):
        jobs = [(p, s) for p in chosen for s in range(1, n_seeds + 1)]
        bar = st.progress(0.0, text="Running…")
        rows = {p: [] for p in chosen}
        with ProcessPoolExecutor() as ex:
            futs = {ex.submit(run_one, (dict(common, **kw(p)), s)): p for p, s in jobs}
            for i, f in enumerate(futs):
                rows[futs[f]].append(f.result())
                bar.progress((i + 1) / len(jobs), text=f"{i + 1}/{len(jobs)} simulations")
        bar.empty()
        summ = {p: summarise(r) for p, r in rows.items()}
        table = pd.DataFrame({
            POLICIES[p]: {lab: (f"{s[k][0]:,.1f} ± {s[k][1]:.1f}" if n_seeds > 1 else f"{s[k][0]:,.1f}")
                          for k, lab in METRICS.items()}
            for p, s in summ.items()}).T
        st.subheader("Results (mean ± 95% CI)")
        st.dataframe(table, width="stretch")
        means = pd.DataFrame({POLICIES[p]: {k: s[k][0] for k in METRICS} for p, s in summ.items()}).T
        b1, b2, b3 = st.columns(3)
        b1.subheader("SLA violations %"); b1.bar_chart(means["sla_viol"], horizontal=True)
        b2.subheader("Messages / task"); b2.bar_chart(means["msgs_per_task"], horizontal=True)
        b3.subheader("p95 response s"); b3.bar_chart(means["resp_p95"], horizontal=True)

# ---------------------------------------------------------------- saved results
with tab_saved:
    files = sorted(RESULTS.glob("e*.json"))
    if not files:
        st.info("No saved results yet. Run `.venv/bin/python run_experiments.py`.")
    else:
        desc = {"e1": "E1: policies vs load ρ", "e2": "E2: request inaccuracy σ",
                "e3": "E3: cluster size", "e4": "E4: threshold θ and aging A",
                "e5": "E5: Predictor Agent", "e6": "E6: Zone Brokers"}
        exp = st.selectbox("Experiment", [f.stem for f in files], format_func=lambda e: desc.get(e, e))
        data = json.loads((RESULTS / f"{exp}.json").read_text())
        recs = []
        for key, s in data.items():
            cfg, pol = key.split(" | ")
            r = {"config": cfg, "policy": pol}
            for k, lab in METRICS.items():
                if k in s:
                    v = s[k]["median"] if k == "evictions" else s[k]["mean"]
                    r[lab] = round(v, 1)
            recs.append(r)
        df = pd.DataFrame(recs)
        st.dataframe(df, width="stretch", hide_index=True)
        metric = st.selectbox("Chart metric", [c for c in df.columns if c not in ("config", "policy")])
        st.bar_chart(df.pivot(index="config", columns="policy", values=metric), stack=False)

# ---------------------------------------------------------------- equivalence test
with tab_test:
    st.write("Runs the 19 cases from `tests/test_equivalence.py`: the modular code must give exactly "
             "the same metrics as the paper's original simulator (`reference/masim_original.py`).")
    if st.button("Run equivalence test", type="primary"):
        import tests.test_equivalence as te
        out = []
        bar = st.progress(0.0)
        for i, case in enumerate(te.CASES):
            try:
                te.check(case)
                out.append({"case": str(case), "result": "✅ match"})
            except AssertionError as e:
                out.append({"case": str(case), "result": f"❌ {e}"})
            bar.progress((i + 1) / len(te.CASES))
        bar.empty()
        ok = all(r["result"].startswith("✅") for r in out)
        (st.success if ok else st.error)("ALL MATCH" if ok else "Mismatch found")
        st.dataframe(pd.DataFrame(out), width="stretch", hide_index=True)
