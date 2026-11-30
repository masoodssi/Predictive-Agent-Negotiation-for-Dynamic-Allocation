"""ClusterModel: wires workload, control plane and worker nodes together.

Policies
  rr, swarm, k8s   baselines (paper)
  agent            PADA, single Broker Agent (paper baseline)
Extensions (both only with policy="agent")
  predictor=True   Predictor Agent supplies predicted usage for bids
  zone_size=k      Top Broker + Zone Brokers of k nodes each
Real jobs
  node_type=(cores, GB)      every server the same size (default: mixed 4/8/16 cores)
  files=[(path, size), ...]  submit one job per file instead of random tasks;
                             arrival="all" submits them all at t=0, "rate" at the load-rho rate
"""
import math
import random
import statistics

import mesa

from .broker import BrokerAgent, HierarchicalBroker
from .node import NodeAgent
from .predictor import PredictorAgent
from .workload import NODE_TYPES, Task, mean_cpu_seconds


class ClusterModel(mesa.Model):
    def __init__(self, policy, n_nodes=20, load=0.75, noise=0.4, seed=1,
                 horizon=3600, warmup=300, aging=15, cfp_k=None, thresh=0.90,
                 predictor=False, pred_q=0.9, zone_size=None, zones_try=2,
                 files=None, arrival="all", node_type=None):
        super().__init__(seed=seed)
        self.rng = random.Random(seed)
        self.now, self.horizon, self.warmup, self.aging = 0, horizon, warmup, aging
        self.noise = noise
        self.version_events = 0
        # mixed sizes (4/8/16 cores) by default; node_type=(cores, GB) makes every server identical
        types = [node_type or NODE_TYPES[i % 3] for i in range(n_nodes)]
        self.nodes = [NodeAgent(self, c, m, thresh) for c, m in types]
        self.predictor = PredictorAgent(self, q=pred_q) if predictor else None
        if zone_size:
            self.broker = HierarchicalBroker(self, zone_size, zones_try)
        else:
            self.broker = BrokerAgent(self, policy, cfp_k)
        self.queue, self.completed, self.all_tasks = [], [], []
        self.evictions = 0
        # arrival rate so that requested CPU-seconds = load x cluster cores
        self.lam = load * sum(n.cpu for n in self.nodes) / mean_cpu_seconds()
        self.files = list(files) if files is not None else None   # not yet submitted
        self.arrival = arrival
        self.path_of = {}                                         # tid -> file path
        self.trace = None       # set to [] to record negotiation events for the live view

    # --- hooks used by the agents
    def reserve_amount(self, t):
        """What a Resource Agent assumes the task will use when estimating its load."""
        if self.predictor is not None:
            return self.predictor.predict(t)
        return t.req_cpu, t.req_mem

    def on_observed(self, t):
        """A node saw the task's real usage (it finished or was evicted)."""
        if self.predictor is not None:
            self.predictor.learn(t)

    # --- simulation
    def poisson(self, lam):
        l, k, p = math.exp(-lam), 0, 1.0
        while True:
            p *= self.rng.random()
            if p <= l:
                return k
            k += 1

    def submit_files(self):
        n = len(self.files) if self.arrival == "all" else self.poisson(self.lam)
        for path, size in self.files[:n]:
            t = Task.from_file(len(self.all_tasks), self.rng, self.now, self.noise, path, size)
            self.path_of[t.tid] = path
            self.all_tasks.append(t)
            self.queue.append(t)
        del self.files[:n]

    def busy(self):
        """True while any job is still waiting to be submitted, queued or running."""
        return bool(self.files) or bool(self.queue) or any(n.tasks for n in self.nodes)

    def step(self):
        if self.files is not None:
            self.submit_files()
        elif self.now < self.horizon:
            for _ in range(self.poisson(self.lam)):
                t = Task(len(self.all_tasks), self.rng, self.now, self.noise)
                self.all_tasks.append(t)
                self.queue.append(t)
        self.broker.step()
        for nd in self.nodes:
            nd.step()
        self.now += 1

    def run(self, cap=2.0):
        while self.now < self.horizon or (
                (self.queue or any(n.tasks for n in self.nodes)) and self.now < self.horizon * cap):
            self.step()
        return self.metrics()

    # --- metrics
    def sla_ok(self, t):
        if t.finish is None:
            return False
        rt = t.finish - t.arrival + 1
        return not (rt > 1.5 * t.nominal + 10 or t.evictions)   # SLA: <= 1.5x nominal + 10 s

    def metrics(self):
        meas = [t for t in self.all_tasks if self.warmup <= t.arrival < self.horizon]
        resp, viol = [], 0
        for t in meas:
            if t.finish is not None:
                resp.append(t.finish - t.arrival + 1)
            if not self.sla_ok(t):
                viol += 1
        node_cpu = [statistics.mean(u[0] for u in n.util_samples) for n in self.nodes]
        node_mem = [statistics.mean(u[1] for u in n.util_samples) for n in self.nodes]
        resp.sort()
        msgs = self.broker.messages + (self.predictor.messages if self.predictor else 0)
        out = {
            "tasks": len(meas),
            "cpu_util": statistics.mean(node_cpu) * 100,
            "mem_util": statistics.mean(node_mem) * 100,
            "imbalance": statistics.pstdev(node_cpu) * 100,
            "resp_mean": statistics.mean(resp),
            "resp_p95": resp[int(0.95 * (len(resp) - 1))],
            "sla_viol": viol / len(meas) * 100,
            "evictions": self.evictions,
            "msgs_per_task": msgs / max(1, len(self.all_tasks)),
            "decision_us": statistics.mean(self.broker.decision_ns) / 1000,
        }
        for kind in ("web", "batch", "mem"):           # per-class SLA (Table V)
            ts = [t for t in meas if t.kind == kind]
            out[f"sla_viol_{kind}"] = sum(not self.sla_ok(t) for t in ts) / max(1, len(ts)) * 100
        return out
