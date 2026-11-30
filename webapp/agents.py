"""Multi-agent orchestration: Planner -> Simulation tool -> Analyst <-> Critic.

Planner (Sonnet, tool use)  : turns a plain-English cluster scenario into experiments and
                              calls the `run_experiment` tool (the Mesa simulator) one or more times.
Analyst (Sonnet)            : reads every experiment result and recommends a scheduling policy.
Critic  (Haiku)             : checks every number the Analyst cites against the raw results;
                              if it rejects, the Analyst revises once with the Critic's issues.

`run(question)` yields step events (dicts) so the UI can show each agent's work live.
"""
import json
import math
import statistics
import time

from predictive_agent_negotiation_for_dynamic_allocation import ClusterModel
from run_experiments import kw

from .llm import HAIKU, SONNET, chat, parse_json

POLICIES = {
    "rr": "Round robin over nodes whose free requested capacity fits",
    "swarm": "Docker Swarm spread (fewest running tasks)",
    "k8s": "Kubernetes LeastAllocated scoring (requests only)",
    "pada": "PADA: node Resource Agents bid, Broker awards (Contract Net, all nodes)",
    "pada-k8": "PADA with sampled Contract Net (8 nodes bid)",
    "predictor-q50": "PADA + Predictor Agent (median of actual/request)",
    "predictor-q90": "PADA + Predictor Agent (90th percentile of actual/request)",
    "zone-brokers5": "PADA + Zone Brokers (zones of 5 nodes, try 2)",
    "zone-brokers10": "PADA + Zone Brokers (zones of 10 nodes, try 2)",
    "zone-brokers10t3": "PADA + Zone Brokers (zones of 10 nodes, try 3)",
}
METRICS = ["sla_viol", "evictions", "cpu_util", "mem_util", "resp_mean", "resp_p95",
           "msgs_per_task", "sla_viol_web", "sla_viol_batch", "sla_viol_mem"]
MAX_TOOL_CALLS = 3
MAX_SIMS_PER_CALL = 24

TOOL = {"type": "function", "function": {
    "name": "run_experiment",
    "description": ("Run the container-cluster scheduling simulator (synthetic workload: 60% short web "
                    "tasks, 25% batch, 15% memory-heavy). Each listed policy is simulated over the "
                    "given seeds; returns mean and 95% CI of SLA violation %, evictions, CPU/memory "
                    "utilisation %, mean and p95 response time (s), and control messages per task."),
    "parameters": {"type": "object", "properties": {
        "policies": {"type": "array", "items": {"type": "string", "enum": list(POLICIES)},
                     "description": "2-5 policies to compare"},
        "load": {"type": "number", "description": "Offered load rho = requested CPU / cluster cores, 0.5-1.5"},
        "noise": {"type": "number", "description": "Request inaccuracy sigma 0-0.8 (how wrong users' "
                                                   "resource requests are vs real use)"},
        "n_nodes": {"type": "integer", "description": "Cluster size 5-100 nodes"},
        "seeds": {"type": "integer", "description": "Random seeds per policy, 1-5 (default 3)"},
        "rationale": {"type": "string", "description": "One sentence: what this experiment tests"},
    }, "required": ["policies", "load", "noise", "n_nodes", "rationale"]}}}

PLANNER_SYS = f"""You are the Planner Agent of a cloud capacity-planning team.
A user describes their container cluster and workload in plain English. Your job is to design
simulation experiments that answer their question, and run them with the `run_experiment` tool.

Policies available:
{json.dumps(POLICIES, indent=1)}

Guidance:
- Map vague words to parameters: "busy / overloaded / peak" -> load 1.1-1.3, "normal" -> 0.8-1.0;
  "users over-request / requests are guesses" -> noise 0.5-0.7, "accurate requests" -> 0.1-0.2.
- Always include a common baseline (k8s) and PADA; add predictor-q90 when requests are inaccurate,
  zone-brokers when the cluster is large (>= 40 nodes) or the user cares about control-plane messages.
- You may call the tool at most {MAX_TOOL_CALLS} times (e.g. a main run, then a sensitivity check at
  another load or noise level). Keep each call to <= 5 policies and <= 5 seeds.
- When you have enough evidence, reply with a short plain-text summary of what you ran and why.
  Do not make the final recommendation; the Analyst does that."""

ANALYST_SYS = """You are the Analyst Agent. You receive the user's question and the raw results of
simulation experiments (mean and 95% CI per metric). Recommend ONE scheduling policy for the user.
Lower SLA violations, evictions, response time and messages are better; higher utilisation is better.
Treat differences whose 95% CIs overlap as not significant and say so. Cite exact numbers from the data.
Reply with ONLY a JSON object:
{"recommended_policy": "<policy id>",
 "headline": "<one sentence answer>",
 "evidence": ["<bullet citing exact numbers and the experiment>", ...],
 "trade_offs": ["<cost or risk of the recommendation>", ...],
 "confidence": "high|medium|low"}"""

CRITIC_SYS = """You are the Critic Agent. You check the Analyst's recommendation against the raw
experiment results. For every number the Analyst cites, verify it appears in (or is correctly rounded
from) the data. Check the recommended policy is actually supported (e.g. it is not significantly worse
on SLA violations than another tested policy without a stated reason) and that overlapping CIs are not
claimed as wins. Reply with ONLY a JSON object:
{"verdict": "approve" | "revise",
 "checks": [{"claim": "<short claim>", "ok": true|false, "note": "<why>"}],
 "issues": ["<what must be fixed>", ...]}"""


# ------------------------------------------------------------------ tool
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}


def run_experiment(args):
    pols = [p for p in args.get("policies", []) if p in POLICIES][:5] or ["k8s", "pada"]
    load = min(1.5, max(0.5, float(args.get("load", 1.0))))
    noise = min(0.8, max(0.0, float(args.get("noise", 0.4))))
    n_nodes = int(min(100, max(5, int(args.get("n_nodes", 20)))))
    seeds = int(min(5, max(1, int(args.get("seeds", 3)))))
    # compute budget: ~480 node-simulations per call keeps each call to a few seconds
    seeds = min(seeds, max(1, MAX_SIMS_PER_CALL // len(pols)), max(2, 480 // (len(pols) * n_nodes)))
    horizon, warmup = (900, 150) if n_nodes <= 50 else (600, 100)
    t0 = time.time()
    out = {"config": dict(load=load, noise=noise, n_nodes=n_nodes, seeds=seeds,
                          horizon_s=horizon, warmup_s=warmup), "results": {}}
    for p in pols:
        rows = [ClusterModel(seed=s, n_nodes=n_nodes, load=load, noise=noise, horizon=horizon,
                             warmup=warmup, **kw(p)).run() for s in range(1, seeds + 1)]
        res = {}
        for m in METRICS:
            vals = [r[m] for r in rows if m in r]
            if not vals:
                continue
            mean = statistics.mean(vals)
            ci = T95[len(vals) - 1] * statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
            res[m] = {"mean": round(mean, 2), "ci95": round(ci, 2)}
        out["results"][p] = res
    out["sim_seconds"] = round(time.time() - t0, 2)
    return out


# ------------------------------------------------------------------ orchestration
def step(agent, kind, title, **data):
    return {"agent": agent, "kind": kind, "title": title, "ts": round(time.time(), 2), **data}


def run(question):
    question = (question or "").strip()[:2000]
    if not question:
        yield step("System", "error", "Please describe your cluster scenario.")
        return

    # 1. Planner: tool-use loop
    yield step("Planner", "start", "Designing experiments", model=SONNET)
    msgs = [{"role": "system", "content": PLANNER_SYS}, {"role": "user", "content": question}]
    experiments, plan_summary = [], ""
    for _ in range(MAX_TOOL_CALLS + 1):
        tools = [TOOL] if len(experiments) < MAX_TOOL_CALLS else None
        reply = chat(SONNET, msgs, tools=tools, max_tokens=1200)
        calls = reply.get("tool_calls") or []
        if not calls:
            plan_summary = reply.get("content") or ""
            break
        msgs.append({"role": "assistant", "content": reply.get("content") or "", "tool_calls": calls})
        if reply.get("content"):
            yield step("Planner", "thought", "Reasoning", text=reply["content"])
        for c in calls:
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            yield step("Planner", "tool_call", "Calls run_experiment", args=args)
            if len(experiments) >= MAX_TOOL_CALLS:
                result = {"error": "tool call limit reached"}
            else:
                result = run_experiment(args)
                result["rationale"] = args.get("rationale", "")
                experiments.append(result)
                yield step("Simulator", "tool_result",
                           f"Ran {len(result['results'])} policies x {result['config']['seeds']} seeds "
                           f"in {result['sim_seconds']} s", result=result)
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(result)})
    if not experiments:  # Planner never used the tool: run a sensible default so the flow completes
        args = {"policies": ["k8s", "pada", "predictor-q90"], "load": 1.0, "noise": 0.4,
                "n_nodes": 20, "seeds": 3, "rationale": "default comparison"}
        yield step("Planner", "tool_call", "Calls run_experiment (default)", args=args)
        r = run_experiment(args); r["rationale"] = args["rationale"]; experiments.append(r)
        yield step("Simulator", "tool_result", f"Ran default comparison in {r['sim_seconds']} s", result=r)
    yield step("Planner", "done", "Hands experiments to Analyst", text=plan_summary)

    # 2. Analyst <-> Critic (one revision round)
    data = json.dumps({"question": question, "experiments": experiments})
    analyst_msgs = [{"role": "system", "content": ANALYST_SYS}, {"role": "user", "content": data}]
    rec, critique = None, None
    for round_ in range(2):
        yield step("Analyst", "start", "Writing recommendation" if round_ == 0 else "Revising after Critic",
                   model=SONNET)
        reply = chat(SONNET, analyst_msgs, max_tokens=1200)
        try:
            rec = parse_json(reply.get("content"))
        except (ValueError, json.JSONDecodeError):
            rec = {"recommended_policy": "?", "headline": reply.get("content", ""), "evidence": [],
                   "trade_offs": [], "confidence": "low"}
        yield step("Analyst", "output", "Recommendation", rec=rec)

        yield step("Critic", "start", "Verifying claims against raw results", model=HAIKU)
        creply = chat(HAIKU, [{"role": "system", "content": CRITIC_SYS},
                              {"role": "user", "content": json.dumps(
                                  {"experiments": experiments, "analyst": rec})}], max_tokens=1200)
        try:
            critique = parse_json(creply.get("content"))
        except (ValueError, json.JSONDecodeError):
            critique = {"verdict": "approve", "checks": [], "issues": [],
                        "note": "Critic reply was not JSON"}
        yield step("Critic", "output", f"Verdict: {critique.get('verdict', '?')}", critique=critique)
        if critique.get("verdict") != "revise" or round_ == 1:
            break
        analyst_msgs += [{"role": "assistant", "content": reply.get("content") or ""},
                         {"role": "user", "content": "The Critic found these issues; fix them and reply "
                          "with the corrected JSON only:\n" + json.dumps(critique.get("issues", []))}]

    yield step("System", "final", "Final recommendation", rec=rec, critique=critique,
               experiments=experiments)
