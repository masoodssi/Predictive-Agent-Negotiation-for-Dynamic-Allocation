# Predictive Agent Negotiation for Dynamic Allocation

Predictive Agent Negotiation for Dynamic Allocation builds on PADA, the scheduler from the paper *A Multi-Agent Framework for Dynamic Resource Allocation in
Container-Based Cloud Environments*. It is a Mesa agent-based simulation of PADA plus two extensions:

1. **PADA (baseline)**: the paper's single Broker Agent + per-node Resource Agents (Contract Net),
   with RR, Docker Swarm spread and Kubernetes LeastAllocated as baselines.
2. **Predictor Agent** (workload side): learns how much of its request each task class really
   uses, and Resource Agents bid with that prediction instead of the raw request.
3. **Zone Brokers** (control plane): a Top Broker forwards each task to a few Zone Brokers,
   each running Contract Net over only its own nodes, which cuts messages.

## Live app: Scheduler Advisor (multi-agent, LLM-powered)

You describe a cluster in plain English, and a team of LLM agents runs experiments on the simulator:

```
User question
   │
   ▼
Planner Agent (claude-sonnet-5-5, tool use) ──calls──► run_experiment tool (Mesa simulator, synthetic workload)
   │   up to 3 tool calls: main comparison + sensitivity checks          │
   │◄──────────────────────── results (mean ± 95% CI) ───────────────────┘
   ▼
Analyst Agent (claude-sonnet-5-5) ── recommendation JSON ──► Critic Agent (claude-haiku)
   ▲                                                           │ checks every cited number
   └──────────── "revise" + issues (one revision round) ◄──────┘
   ▼
Final recommendation + Critic verdict (every agent step is streamed to the UI)
```

- `api/index.py`: FastAPI entry point for Vercel (`/` UI, `POST /api/run` streams NDJSON agent steps)
- `webapp/agents.py`: Planner / Simulator tool / Analyst / Critic orchestration
- `webapp/llm.py`: OpenAI-compatible client for SSI's LiteLLM gateway (stdlib only)

**Environment variables** (set them in Vercel and never commit them): `LITELLM_API_KEY` (required),
`LITELLM_BASE_URL` (default `https://apissidevbuddy-qa.ssidecisions.com/litellm/v1`).

Run locally: `LITELLM_API_KEY=... .venv/bin/uvicorn api.index:app --port 8000`

## Setup and run

```bash
uv venv --python 3.11 .venv            # Mesa 3.0.3 needs Python >= 3.10
uv pip install --python .venv/bin/python mesa==3.0.3
.venv/bin/python tests/test_equivalence.py     # base == paper's original code
.venv/bin/python run_experiments.py            # E1-E6, about 2 min on 10 cores
.venv/bin/python run_experiments.py e5 --seeds 3   # one experiment, quick
```

Results go to `results/<exp>.json` and `results/REPORT.md`.

## Web GUI (for testing)

```bash
uv pip install --python .venv/bin/python streamlit
.venv/bin/streamlit run streamlit_app.py                 # opens http://localhost:8501
```

Tabs: **Single run** (one simulation with live charts), **Compare policies** (several
policies x seeds, mean ± 95% CI), **Saved experiments** (E1-E6 from `results/*.json`),
**Equivalence test** (code still matches the paper's original). Parameters are in the sidebar.
The GUI never writes to `results/`.

## Layout

| File | Diagram box | Role |
|---|---|---|
| `predictive_agent_negotiation_for_dynamic_allocation/workload.py` | Workload Generator | `Task`, task classes, request vs actual use |
| `predictive_agent_negotiation_for_dynamic_allocation/node.py` | Worker node + Resource Agent | Monitor, Guarantee, Bid; CPU sharing, OOM killer |
| `predictive_agent_negotiation_for_dynamic_allocation/broker.py` | Control plane | `BrokerAgent` (paper), `HierarchicalBroker` (Zone Brokers) |
| `predictive_agent_negotiation_for_dynamic_allocation/predictor.py` | Predictor Agent | per-class quantile of actual/request ratio |
| `predictive_agent_negotiation_for_dynamic_allocation/model.py` | Wiring + Metrics | `ClusterModel(policy, ..., predictor=, zone_size=)` |
| `run_experiments.py` | Experiment Runner | E1-E4 (paper), E5 Predictor, E6 Zone Brokers |
| `reference/masim_original.py` | | the paper's Appendix code, unchanged |
| `tests/test_equivalence.py` | | checks the base version matches the original exactly |

```python
from predictive_agent_negotiation_for_dynamic_allocation import ClusterModel
ClusterModel("agent", load=1.2, seed=1).run()                                # PADA (paper baseline)
ClusterModel("agent", load=1.2, seed=1, predictor=True, pred_q=0.9).run()    # + Predictor
ClusterModel("agent", n_nodes=200, seed=1, zone_size=10, zones_try=3,
             horizon=1200, warmup=200).run()                                 # + Zone Brokers
```

## Extension design notes

**Predictor Agent.** Each finished or evicted task reports its real use (1 message, counted).
Per class, the agent keeps the last 500 `actual/request` ratios and predicts
`request x quantile(q)`. Until 20 samples exist it uses the request. The Kubernetes request
guarantee (`fits`) is unchanged, and only the bid estimate uses the prediction.

**Zone Brokers.** Messages counted: 1 summary per zone every 5 s, 1 capacity-freed
notification per event, 2 per zone tried (forward + answer), plus the Contract Net round
inside the zone. The Top Broker ranks zones by estimated load, counting its own awards since
the last summary to avoid a herd effect. It skips zones whose largest free *request* slot is
too small for the task (piggybacked on existing messages). Without that filter the Top
Broker kept sending tasks to zones full of over-requesting tasks, which use little but have
reserved everything.

## Results (from `results/REPORT.md`)

**PADA baseline:** matches the paper. At ρ = 1.2 SLA violations are 26.8 ± 2.6% (PADA) vs 61.0–61.7%
(baselines); messages per task are 50 / 207 / 610 at ρ = 0.8 / 1.0 / 1.2.

**Predictor Agent (E5, 10 seeds):**

| setting | PADA SLA viol. | Predictor q=0.9 | cost |
|---|---|---|---|
| ρ=1.0, σ=0.2 | 8.2 ± 2.5% | 7.9 ± 2.6% | none: requests already accurate |
| ρ=1.0, σ=0.4 | 11.4 ± 2.6% | 11.1 ± 1.7% | −2.2 pts CPU util, p95 428 → 511 s |
| ρ=1.0, σ=0.6 | 23.5 ± 4.5% | **12.6 ± 1.1%** | −7.1 pts CPU util, p95 524 → 905 s, 417 msgs/task |
| ρ=1.2, σ=0.4 | 26.8 ± 2.6% | **19.7 ± 1.7%** | p95 1,183 → 1,292 s |

q = 0.9 helps where requests are least accurate, because it predicts the bursting tasks'
true size. q = 0.5 (typical use) is *worse* than plain PADA (37.9% at ρ = 1.2): it
under-estimates bursts and packs nodes too tightly. The gain is paid for by large batch
tasks (longer p95) and lower utilisation.

**Zone Brokers (E6):**

| cluster | PADA full CFP | PADA sampled k=8 | zones of 10 (try 2) | zones of 10 (try 3) |
|---|---|---|---|---|
| 50 nodes | 1.7% · 197 msgs | 5.6% · 57 | 1.6% · 89 | 1.7% · 86 |
| 100 nodes | 3.1% · 466 | 6.8% · 62 | 3.6% · 190 | 3.2% · 195 |
| 200 nodes | 1.7% · 820 | 5.9% · 59 | 5.5% · 308 | 3.5% · 352 |
| 20 nodes, ρ=1.2 (zones of 5) | 26.8% · 610 | 30.4% · 349 | 26.4% · 139 | |

Zone Brokers keep full-CFP quality while cutting messages by 55–77% up to 100 nodes and on
the 20-node heavy-load case. At 200 nodes they sit between full CFP and sampling. The
`µs/decision` column for zones is simulator CPU time and is not a meaningful cost estimate.
