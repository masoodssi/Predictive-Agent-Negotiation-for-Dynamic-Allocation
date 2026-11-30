"""Web GUI for testing the simulator.

Run:  .venv/bin/streamlit run streamlit_app.py      (opens http://localhost:8501)

Tabs
  Folder jobs        - one job per file in a folder you choose; live pending / running / completed
  Live cluster       - watch each server, the queue and every broker/agent message second by second
  Single run         - one simulation with live charts (queue, utilisation, completions)
  Compare policies   - several policies over several seeds, mean +/- 95% CI
  Saved experiments  - the E1-E6 tables from results/*.json
  Equivalence test   - checks the code still matches the paper's original simulator
"""
import html
import json
import math
import pathlib
import statistics
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import streamlit as st

from predictive_agent_negotiation_for_dynamic_allocation import ClusterModel
from make_test_docs import DEFAULT_DIR as TEST_DOCS, make_docs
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

def server_setup(prefix, horizontal=True):
    """Server setup control: mixed sizes, or every server identical with chosen cores / memory.
    Returns node_type for ClusterModel (None = mixed)."""
    cols = st.columns([2, 1, 1]) if horizontal else [st.container()] * 3
    same = cols[0].radio(
        "Server setup", ["mixed", "same"], horizontal=True, key=prefix + "_setup",
        format_func=lambda x: "Mixed sizes (4 / 8 / 16 cores)" if x == "mixed" else "All servers the same",
        help="Every server runs at the same speed (1 core = 1 s of work per second). "
             "Only the number of cores and the memory differ.") == "same"
    if not same:
        return None
    cores = cols[1].number_input("Cores per server", 4, 128, 8, 1, key=prefix + "_cores",
                                 help="At least 4: the biggest job asks for 4 cores.")
    mem = cols[2].number_input("Memory per server (GB)", 8, 512, 16, 1, key=prefix + "_mem",
                               help="At least 8: the biggest job asks for 8 GB.")
    return (int(cores), int(mem))


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Cluster & workload")
    n_nodes = st.slider("Nodes", 5, 200, 20, 5)
    st.caption("Server setup below is for the Single run and Compare tabs; "
               "Folder jobs and Live cluster have their own.")
    node_type = server_setup("sb", horizontal=False)
    load = st.slider("Load ρ (requested CPU / cluster cores)", 0.5, 1.5, 1.0, 0.05)
    noise = st.slider("Request inaccuracy σ", 0.0, 0.8, 0.4, 0.05)
    horizon = st.select_slider("Horizon (simulated s)", [600, 900, 1200, 1800, 3600], 1200)
    warmup = st.number_input("Warm-up (s, not measured)", 0, horizon - 100, min(300, horizon // 6), 50)
    st.header("PADA tuning")
    thresh = st.slider("Refusal threshold θ", 0.70, 1.0, 0.90, 0.01)
    aging = st.slider("Aging A (s before accepting up to 100%)", 5, 60, 15, 5)

common = dict(n_nodes=n_nodes, node_type=node_type, load=load, noise=noise, horizon=int(horizon),
              warmup=int(warmup), thresh=thresh, aging=aging)


def summarise(rows):
    out = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        n = len(vals)
        ci = T95[n - 1] * statistics.stdev(vals) / math.sqrt(n) if 1 < n <= 10 else 0.0
        out[k] = (statistics.mean(vals), ci)
    return out


tab_folder, tab_live, tab_run, tab_cmp, tab_saved, tab_test = st.tabs(
    ["📁 Folder jobs", "🖥 Live cluster", "▶ Single run", "⚖ Compare policies", "📊 Saved experiments", "✅ Equivalence test"],
    default="📁 Folder jobs")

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

# ---------------------------------------------------------------- folder jobs
MAX_FILES = 20_000


def scan_folder(folder, recursive):
    """(path, size) for every regular, non-hidden file in the folder."""
    it = folder.rglob("*") if recursive else folder.glob("*")
    out = []
    for p in it:
        rel = p.relative_to(folder)
        if any(part.startswith(".") for part in rel.parts) or not p.is_file():
            continue
        try:
            out.append((str(p), p.stat().st_size))
        except OSError:
            continue
        if len(out) > MAX_FILES:
            break
    return sorted(out)


def fmt_bytes(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:,.0f} {unit}" if unit == "B" else f"{n:,.1f} {unit}"
        n /= 1024


with tab_folder:
    st.write("Pick a folder: every file in it becomes one job for the cluster. Data files "
             "(csv, json, parquet…) are memory-heavy jobs, other files of 10 MB or more are batch "
             "jobs, the rest are web jobs. Bigger files ask for more CPU and memory and run longer. "
             "Cluster size and request inaccuracy come from the sidebar.")
    st.subheader("1. Create test documents (optional)")
    d1, d2 = st.columns([3, 1])
    n_docs = d1.number_input("How many documents?", min_value=10, max_value=20_000, value=300,
                             step=100, help="e.g. 200, 300, 400. The mix: 40% reports, 23% data "
                             "files, 27% web files, 10% large archives.")
    d2.write(""); d2.write("")
    if d2.button("Create documents", type="primary"):
        with st.spinner(f"Creating {n_docs:,} documents…"):
            made = make_docs(int(n_docs))
        st.session_state["folder_in"] = str(TEST_DOCS)
        st.success(f"Created {int(n_docs):,} documents in `{TEST_DOCS}` "
                   f"({', '.join(f'{v:,} {k}' for k, v in made.items())}). "
                   "The old contents of that folder were replaced. Now click **Run folder jobs**.")

    st.subheader("2. Run the agents on a folder")
    folder_in = st.text_input("Folder path", key="folder_in",
                              placeholder="/Users/you/Documents/some-folder")
    f1, f2, f3 = st.columns([2, 2, 1])
    fpolicy = f1.selectbox("Policy", list(POLICIES), index=3, format_func=lambda p: POLICIES[p],
                           key="fpolicy")
    arrival = f2.radio("Submit jobs", ["all", "rate"], horizontal=True,
                       format_func=lambda a: "All at once" if a == "all" else "Spread out at load ρ")
    recursive = f3.checkbox("Include subfolders", True)
    fnode_type = server_setup("f")

    folder = pathlib.Path(folder_in).expanduser() if folder_in.strip() else None
    if folder is not None and not folder.is_dir():
        st.error(f"Not a folder: `{folder}`")
        folder = None
    if st.button("Run folder jobs", type="primary", disabled=folder is None):
        files = scan_folder(folder, recursive)
        if not files:
            st.warning("No files found (hidden files are skipped).")
            st.stop()
        if len(files) > MAX_FILES:
            files = files[:MAX_FILES]
            st.warning(f"Only the first {MAX_FILES:,} files are used.")
        st.caption(f"{len(files):,} files, {fmt_bytes(sum(sz for _, sz in files))} in total.")

        model = ClusterModel(seed=1, n_nodes=n_nodes, node_type=fnode_type, load=load, noise=noise,
                             horizon=10**9,
                             warmup=0, thresh=thresh, aging=aging, files=files, arrival=arrival,
                             **kw(fpolicy))
        live = st.empty()
        bar = st.progress(0.0, text="Running…")
        trace, cap = [], 200_000
        total = len(files)

        def counts():
            running = sum(len(n.tasks) for n in model.nodes)
            return {"not submitted": len(model.files), "pending": len(model.queue),
                    "running": running, "completed": len(model.completed),
                    "evictions": model.evictions}

        def show(c):
            with live.container():
                k = st.columns(6)
                k[0].metric("Total jobs", f"{total:,}")
                k[1].metric("Not submitted yet", f"{c['not submitted']:,}")
                k[2].metric("Pending (queued)", f"{c['pending']:,}")
                k[3].metric("Running", f"{c['running']:,}")
                k[4].metric("Completed", f"{c['completed']:,}")
                k[5].metric("Evictions", f"{c['evictions']:,}")

        while model.busy() and model.now < cap:
            model.step()
            if model.now % 5 == 0 or not model.busy():
                c = counts()
                trace.append({"time s": model.now, **c})
                show(c)
                bar.progress(c["completed"] / total,
                             text=f"t = {model.now} s · {c['completed']:,}/{total:,} completed")
        bar.empty()
        show(counts())
        if model.busy():
            st.warning(f"Stopped at t = {model.now:,} s with jobs still unfinished.")
        else:
            st.success(f"All {total:,} jobs completed at t = {model.now:,} s.")

        sizes = dict(files)
        rows = []
        for t in model.all_tasks:
            status = ("completed" if t.finish is not None else
                      "running" if t.node is not None else "pending")
            path = pathlib.Path(model.path_of[t.tid])
            rows.append({
                "file": str(path.relative_to(folder)),
                "job type": t.kind,
                "size": fmt_bytes(sizes[str(path)]),
                "status": status,
                "node": f"n{t.node:03d}" if t.node is not None else "",
                "CPU req": t.req_cpu, "mem req GB": t.req_mem,
                "wait s": (t.start - t.arrival) if t.start is not None else None,
                "response s": (t.finish - t.arrival + 1) if t.finish is not None else None,
                "evictions": t.evictions,
            })
        jobs_df = pd.DataFrame(rows)

        df = pd.DataFrame(trace).set_index("time s")
        g1, g2 = st.columns(2)
        g1.subheader("Jobs over time")
        g1.line_chart(df[["pending", "running", "completed"]])
        g2.subheader("Jobs by type and status")
        g2.bar_chart(jobs_df.groupby(["job type", "status"]).size().unstack(fill_value=0))
        st.subheader("Every job")
        st.dataframe(jobs_df, width="stretch", hide_index=True)
        st.download_button("Download as CSV", jobs_df.to_csv(index=False), "folder_jobs.csv",
                           "text/csv")

# ---------------------------------------------------------------- live cluster view
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
STATUS_STYLE = {   # status -> (label, colour)
    "evict": ("💥 job killed (out of memory)", "#d64545"),
    "award": ("✅ won a job", "#2e9d5b"),
    "finish": ("🏁 finished a job → told Broker", "#3b7dd8"),
    "bid": ("✋ bid, but lost", "#c98a1a"),
    "refuse": ("❌ refused (too busy)", "#8a8f98"),
}
STATUS_RANK = ["evict", "award", "finish", "bid", "refuse"]


def sname(i):
    return f"Server {LETTERS[i]}" if i < len(LETTERS) else f"Server {i + 1}"


def job_name(model, t):
    p = model.path_of.get(t.tid)
    return pathlib.Path(p).name if p else f"job-{t.tid}"


def live_new_model(cfg):
    files = None
    if cfg["source"] == "folder":
        files = scan_folder(pathlib.Path(cfg["folder"]).expanduser(), True)
        if len(files) > cfg["max_jobs"]:          # spread the pick over the folder for a mix of types
            files = [files[i * len(files) // cfg["max_jobs"]] for i in range(cfg["max_jobs"])]
    m = ClusterModel(seed=int(cfg["seed"]), n_nodes=cfg["nodes"], node_type=cfg["node_type"], load=load,
                     noise=noise,
                     horizon=10**9 if files is not None else cfg["horizon"], warmup=0,
                     thresh=thresh, aging=aging, files=files, arrival=cfg["arrival"],
                     **kw(cfg["policy"]))
    m.trace = []
    return m


def live_advance(n_seconds):
    """Run the model n seconds, turning its trace into log lines and per-server statuses."""
    S = st.session_state.live
    m = S["model"]
    agent_policy = m.broker.policy == "agent"
    for _ in range(n_seconds):
        if not m.busy() and m.now > 0:
            break
        before = len(m.all_tasks)
        m.step()
        now = m.now - 1
        lines, status, announced = [], {}, set()
        new = m.all_tasks[before:]
        if len(new) > 5:
            lines.append(("📥", f"{len(new)} jobs arrived and joined the queue"))
        for t in new if len(new) <= 5 else []:
            lines.append(("📥", f"<b>{html.escape(job_name(m, t))}</b> ({t.kind}) arrived and joined the queue"))

        def mark(nd, st_):
            i = m.nodes.index(nd)
            if i not in status or STATUS_RANK.index(st_) < STATUS_RANK.index(status[i]):
                status[i] = st_

        for ev in m.trace:
            kind, t = ev[1], ev[2]
            j = f"<b>{html.escape(job_name(m, t))}</b>"
            if kind == "announce":
                announced.add(t.tid)
                lines.append(("📢", f"Broker announces {j} ({t.kind}, {t.req_cpu} CPU, {t.req_mem} GB) "
                                    f"to {ev[3]} server agent(s): who can run it?"))
                continue
            nd = ev[3]
            nm = sname(m.nodes.index(nd)) if nd is not None else ""
            if kind == "bid":
                mark(nd, "bid")
                lines.append(("✋", f"{nm} agent bids for {j}: it would be {ev[4] * 100:.0f}% busy"))
            elif kind == "refuse":
                mark(nd, "refuse")
                why = ("no room left for its request" if ev[4] is None
                       else f"it would be {ev[4] * 100:.0f}% busy, above its limit")
                lines.append(("❌", f"{nm} agent refuses {j}: {why}"))
            elif kind == "award":
                mark(nd, "award")
                how = "lowest bid wins" if agent_policy else f"{POLICIES[S['cfg']['policy']]} rule"
                lines.append(("✅", f"{j} is given to <b>{nm}</b> ({how}) and starts running"))
            elif kind == "wait" and t.tid in announced:
                lines.append(("⏳", f"{j} stays in the queue: every agent refused"))
            elif kind == "finish":
                mark(nd, "finish")
                lines.append(("🏁", f"{j} finished on {nm} → {nm} agent tells the Broker it has free space"))
            elif kind == "evict":
                mark(nd, "evict")
                lines.append(("💥", f"{j} was killed on {nm} (out of memory) and goes back to the queue"))
        m.trace.clear()
        for icon, text in reversed(lines):
            S["log"].appendleft((now, icon, text))
        S["status"] = status
        S["history"].append({"time s": m.now, "pending": len(m.queue),
                             "running": sum(len(n.tasks) for n in m.nodes),
                             "completed": len(m.completed)})


def bar(pct, colour, theta=None):
    mark = (f'<div style="position:absolute;left:{theta}%;top:-2px;bottom:-2px;width:2px;'
            f'background:#d64545" title="refusal limit θ"></div>') if theta else ""
    return (f'<div style="position:relative;height:10px;border-radius:5px;background:rgba(128,128,128,.22);'
            f'margin:2px 0 6px">{mark}<div style="width:{min(100, pct):.0f}%;height:100%;border-radius:5px;'
            f'background:{colour}"></div></div>')


def server_card(m, i, nd, status):
    demand = sum(t.use_cpu for t in nd.tasks) / nd.cpu * 100
    used_mem = sum(t.use_mem for t in nd.tasks) / nd.mem * 100
    sees = max((nd.obs_cpu + nd.pending_cpu) / nd.cpu, (nd.obs_mem + nd.pending_mem) / nd.mem) * 100
    promised = max(nd.req_cpu / nd.cpu, nd.req_mem / nd.mem) * 100
    lab, col = STATUS_STYLE.get(status, ("💤 idle this second", "#8a8f98"))
    cpu_col = "#d64545" if demand > 100 else "#3b7dd8"
    mem_col = "#d64545" if used_mem > 95 else "#7a5cc7"
    chips = "".join(
        f'<span style="display:inline-block;font-size:11px;padding:1px 6px;margin:2px;border-radius:9px;'
        f'background:rgba(59,125,216,.15)">{html.escape(job_name(m, t)[:22])}</span>'
        for t in nd.tasks[:8])
    if len(nd.tasks) > 8:
        chips += f'<span style="font-size:11px;opacity:.7"> +{len(nd.tasks) - 8} more</span>'
    th = int(thresh * 100)
    return (
        f'<div style="border:2px solid {col};border-radius:10px;padding:10px 12px;min-height:220px">'
        f'<div style="display:flex;justify-content:space-between;align-items:baseline">'
        f'<b style="font-size:16px">🖥 {sname(i)}</b><span style="font-size:12px;opacity:.7">'
        f'{nd.cpu} cores · {nd.mem} GB</span></div>'
        f'<div style="font-size:12px;color:{col};font-weight:600;margin:4px 0 8px">{lab}</div>'
        f'<div style="font-size:12px">CPU really used: <b>{demand:.0f}%</b></div>{bar(demand, cpu_col, th)}'
        f'<div style="font-size:12px">Memory really used: <b>{used_mem:.0f}%</b></div>{bar(used_mem, mem_col, th)}'
        f'<div style="font-size:11px;opacity:.75;margin-bottom:6px">Agent sees: {sees:.0f}% '
        f'(last 5-s reading + jobs just accepted) · Promised by requests: {promised:.0f}%</div>'
        f'<div style="font-size:12px"><b>{len(nd.tasks)}</b> job(s) running</div><div>{chips}</div></div>')


def live_render():
    S = st.session_state.live
    m = S["model"]
    k = st.columns(6)
    not_sub = len(m.files) if m.files is not None else 0
    k[0].metric("Time", f"{m.now} s")
    k[1].metric("Pending (queue)", f"{len(m.queue):,}")
    k[2].metric("Running", f"{sum(len(n.tasks) for n in m.nodes):,}")
    k[3].metric("Completed", f"{len(m.completed):,}")
    k[4].metric("Evictions", f"{m.evictions:,}")
    k[5].metric("Messages", f"{m.broker.messages:,}")
    if not m.busy() and m.now > 0:
        st.success(f"Queue is empty: all {len(m.completed):,} jobs completed at t = {m.now} s.")
    left, right = st.columns([3, 1.4])
    with left:
        st.caption("Each card is one server and its Resource Agent. The red line on the bars is the refusal "
                   f"limit θ = {thresh:.0%}. Border colour = what the agent did in the last second.")
        per_row = 3 if len(m.nodes) <= 9 else 4
        for r in range(0, len(m.nodes), per_row):
            cols = st.columns(per_row)
            for c, i in zip(cols, range(r, min(r + per_row, len(m.nodes)))):
                c.markdown(server_card(m, i, m.nodes[i], S["status"].get(i)), unsafe_allow_html=True)
        if len(S["history"]) > 1:
            st.line_chart(pd.DataFrame(S["history"]).set_index("time s"), height=200)
    with right:
        st.markdown(f"**📋 Queue — {len(m.queue):,} pending**" +
                    (f" · {not_sub:,} not submitted yet" if not_sub else ""))
        rows = "".join(
            f'<div style="font-size:12px;padding:2px 0;border-bottom:1px solid rgba(128,128,128,.2)">'
            f'{"⏰ " if m.now - t.arrival >= m.aging else ""}{html.escape(job_name(m, t)[:28])} '
            f'<span style="opacity:.65">({t.kind}, waiting {m.now - t.arrival} s)</span></div>'
            for t in sorted(m.queue, key=lambda x: x.arrival)[:12])
        more = f'<div style="font-size:12px;opacity:.65">+{len(m.queue) - 12} more</div>' if len(m.queue) > 12 else ""
        st.markdown(f'<div style="max-height:200px;overflow:auto">{rows or "<i>empty</i>"}{more}</div>',
                    unsafe_allow_html=True)
        st.caption(f"⏰ = waited ≥ A = {aging} s, so agents now accept it up to 100%.")
        st.markdown("**💬 What the agents are saying** (newest first)")
        log = "".join(
            f'<div style="font-size:12px;padding:3px 0;border-bottom:1px solid rgba(128,128,128,.2)">'
            f'<span style="opacity:.6">t={t_}s</span> {icon} {text}</div>'
            for t_, icon, text in list(S["log"])[:120])
        st.markdown(f'<div style="max-height:520px;overflow:auto">{log or "<i>press Step or Play</i>"}</div>',
                    unsafe_allow_html=True)


with tab_live:
    from collections import deque
    st.write("Watch the negotiation second by second: the Broker announces each queued job, every server's "
             "agent checks its **real** usage and bids or refuses, the lowest bid wins, and when a job "
             "finishes the agent tells the Broker it has free space. Use a few servers so you can follow it.")
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    lpolicy = c1.selectbox("Policy", list(POLICIES), index=3, format_func=lambda p: POLICIES[p], key="lpolicy")
    lnodes = c2.slider("Servers", 2, 12, 3, key="lnodes")
    lseed = c3.number_input("Seed", 1, 10_000, 1, key="lseed")
    speed = c4.select_slider("Play speed", ["slow", "normal", "fast"], "normal", key="lspeed")
    lnode_type = server_setup("l")
    d1, d2, d3 = st.columns([2, 1, 1])
    source = d1.radio("Jobs from", ["folder", "random"], horizontal=True, key="lsource",
                      format_func=lambda x: "Files in a folder" if x == "folder" else "Random jobs")
    if source == "folder":
        lfolder = d1.text_input("Folder", str(TEST_DOCS), key="lfolder")
        lmax = d2.number_input("Max jobs", 1, 5000, 30, 10, key="lmax")
        larrival = d3.radio("Submit", ["rate", "all"], key="larrival",
                            format_func=lambda a: "Spread out" if a == "rate" else "All at once")
    else:
        lfolder, lmax, larrival = "", 0, "all"
        lhorizon = d2.number_input("Jobs arrive for (s)", 30, 3600, 120, 30, key="lhorizon")
    cfg = dict(policy=lpolicy, nodes=lnodes, node_type=lnode_type, seed=lseed, source=source, folder=lfolder,
               max_jobs=int(lmax), arrival=larrival, horizon=int(lhorizon) if source == "random" else 0)

    b = st.columns(5)
    reset = b[0].button("🔄 Load jobs / reset", type="primary")
    if reset or "live" not in st.session_state or st.session_state.live["cfg"] != cfg:
        if source == "folder" and not pathlib.Path(lfolder).expanduser().is_dir():
            st.warning("That folder doesn't exist. Create test documents in the 📁 Folder jobs tab first, "
                       "or choose Random jobs.")
            st.stop()
        st.session_state.live = dict(cfg=cfg, model=live_new_model(cfg), log=deque(maxlen=400),
                                     status={}, history=[])
    step1 = b[1].button("▶ Step 1 s")
    step10 = b[2].button("⏩ Step 10 s")
    play = b[3].button("⏯ Play")
    finish = b[4].button("⏭ Run to end")
    if step1:
        live_advance(1)
    if step10:
        live_advance(10)
    if finish:
        with st.spinner("Running to the end…"):
            live_advance(200_000)
    view = st.empty()
    if play:
        delay = {"slow": 1.0, "normal": 0.4, "fast": 0.1}[speed]
        st.caption("Playing… click any button (or Stop, top right) to pause.")
        m = st.session_state.live["model"]
        while (m.busy() or m.now == 0) and m.now < 200_000:
            live_advance(1)
            with view.container():
                live_render()
            time.sleep(delay)
    with view.container():
        live_render()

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
