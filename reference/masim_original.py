"""
Multi-agent resource allocation for container clusters - Mesa simulation.

Policies compared
  rr     : Round Robin over nodes whose free *requested* capacity fits the task
  k8s    : Kubernetes-style NodeResourcesFit / LeastAllocated scoring (requests only)
  swarm  : Docker Swarm "spread" strategy (fewest running tasks among feasible nodes)
  agent  : proposed framework - node Resource Agents bid, Broker Agent awards (Contract Net)

Time step = 1 simulated second.
"""
import math
import random
import statistics
import time

import mesa

# ---------------------------------------------------------------- workload
TASK_CLASSES = [
    # name, share, cpu req range (cores), mem req range (GB), duration range (s)
    ("web",   0.60, (0.25, 1.0), (0.25, 1.0), (5, 30)),
    ("batch", 0.25, (1.0, 4.0),  (1.0, 4.0),  (60, 300)),
    ("mem",   0.15, (0.5, 2.0),  (2.0, 8.0),  (60, 180)),
]
NODE_TYPES = [(4, 8), (8, 16), (16, 32)]   # (cores, GB)


class Task:
    __slots__ = ("tid", "kind", "req_cpu", "req_mem", "use_cpu", "use_mem", "work", "done",
                 "arrival", "start", "finish", "evictions", "nominal", "seen", "pool", "aged")

    def __init__(self, tid, rng, t, noise):
        r = rng.random()
        acc = 0.0
        for name, share, cpu, mem, dur in TASK_CLASSES:
            acc += share
            if r <= acc:
                break
        self.tid, self.kind = tid, name
        self.req_cpu = round(rng.uniform(*cpu), 2)
        self.req_mem = round(rng.uniform(*mem), 2)
        # actual usage differs from the declared request (users over/under-request)
        f_cpu = min(2.0, max(0.2, rng.lognormvariate(math.log(0.75), noise)))
        f_mem = min(1.6, max(0.3, rng.lognormvariate(math.log(0.80), noise * 0.6)))
        self.use_cpu = self.req_cpu * f_cpu
        self.use_mem = self.req_mem * f_mem
        self.nominal = rng.randint(*dur)          # seconds at full CPU share
        self.work = float(self.nominal)
        self.done = 0.0
        self.arrival, self.start, self.finish, self.evictions = t, None, None, 0
        self.seen, self.pool, self.aged = None, None, False


# ---------------------------------------------------------------- agents
class NodeAgent(mesa.Agent):
    """Resource Agent: owns one worker node, executes tasks, monitors usage, bids."""

    SCRAPE = 5          # monitoring interval (s), like metrics-server
    THRESH = 0.90       # utilisation above which the agent declines new work

    def __init__(self, model, cpu, mem):
        super().__init__(model)
        self.cpu, self.mem = cpu, mem
        self.tasks = []
        self.req_cpu = self.req_mem = 0.0          # sum of requests (allocatable view)
        self.obs_cpu = self.obs_mem = 0.0          # last monitored actual usage
        self.pending_cpu = self.pending_mem = 0.0  # reservations since last scrape
        self.util_samples = []
        self.version = 0          # bumped whenever capacity is freed

    # --- helpers used by every scheduler (Kubernetes "filter" step)
    def fits(self, t):
        return (self.req_cpu + t.req_cpu <= self.cpu + 1e-9 and
                self.req_mem + t.req_mem <= self.mem + 1e-9)

    def bind(self, t, now):
        t.start = now if t.start is None else t.start
        self.tasks.append(t)
        self.req_cpu += t.req_cpu
        self.req_mem += t.req_mem
        self.pending_cpu += t.req_cpu
        self.pending_mem += t.req_mem

    def unbind(self, t):
        self.version += 1
        self.tasks.remove(t)
        self.req_cpu -= t.req_cpu
        self.req_mem -= t.req_mem

    # --- Contract Net participant: answer a call for proposals
    def propose(self, t, waited):
        if not self.fits(t):
            return None                                   # refuse: no guaranteed capacity
        est_cpu = (self.obs_cpu + self.pending_cpu + t.req_cpu) / self.cpu
        est_mem = (self.obs_mem + self.pending_mem + t.req_mem) / self.mem
        limit = 1.0 if waited >= self.model.aging else self.THRESH   # aging = anti-starvation
        if max(est_cpu, est_mem) > limit:
            return None                                   # refuse: node would be hot
        return 0.6 * max(est_cpu, est_mem) + 0.4 * (est_cpu + est_mem) / 2   # lower = better

    # --- execute one second of work
    def step(self):
        now = self.model.now
        demand = sum(t.use_cpu for t in self.tasks)
        rate = 1.0 if demand <= self.cpu else self.cpu / demand   # CPU contention (CFS share)
        used_mem = sum(t.use_mem for t in self.tasks)
        # memory over-commit -> kernel OOM killer evicts the newest task, which is re-queued
        while used_mem > self.mem and self.tasks:
            victim = max(self.tasks, key=lambda x: x.start or 0)
            self.unbind(victim)
            used_mem -= victim.use_mem
            victim.evictions += 1
            victim.done = 0.0
            victim.seen = None
            self.model.evictions += 1
            self.model.queue.append(victim)
        for t in list(self.tasks):
            t.done += rate
            if t.done >= t.work:
                t.finish = now
                self.unbind(t)
                self.model.completed.append(t)
        if now % self.SCRAPE == 0:
            cpu = sum(t.use_cpu for t in self.tasks)
            mem = sum(t.use_mem for t in self.tasks)
            if cpu + mem < self.obs_cpu + self.obs_mem + self.pending_cpu + self.pending_mem:
                self.version += 1              # capacity freed: refusals may now change
            self.obs_cpu, self.obs_mem = cpu, mem
            self.pending_cpu = self.pending_mem = 0.0
        if self.model.warmup <= now < self.model.horizon:
            self.util_samples.append((min(1.0, demand / self.cpu), min(1.0, used_mem / self.mem)))


class BrokerAgent(mesa.Agent):
    """Places queued tasks with the configured policy; counts messages and decision time."""

    def __init__(self, model, policy, cfp_k=None):
        super().__init__(model)
        self.policy = policy
        self.cfp_k = cfp_k        # None = announce to all nodes, k = sampled CFP
        self.rr = 0
        self.messages = 0
        self.decision_ns = []

    def choose(self, t):
        nodes = self.model.nodes
        if self.policy == "rr":
            n = len(nodes)
            for k in range(n):
                cand = nodes[(self.rr + k) % n]
                if cand.fits(t):
                    self.rr = (self.rr + k + 1) % n
                    return cand
            return None
        if self.policy == "k8s":
            best, score = None, -1.0
            for nd in nodes:
                if nd.fits(t):
                    s = ((nd.cpu - nd.req_cpu - t.req_cpu) / nd.cpu +
                         (nd.mem - nd.req_mem - t.req_mem) / nd.mem) * 50
                    if s > score:
                        best, score = nd, s
            return best
        if self.policy == "swarm":
            feas = [nd for nd in nodes if nd.fits(t)]
            return min(feas, key=lambda nd: len(nd.tasks)) if feas else None
        # agent: Contract Net - CFP, collect bids, award the lowest.
        # A queued task is re-announced only to nodes whose state changed since they
        # last refused it (event-driven retry); crossing the aging limit resets this.
        waited = self.model.now - t.arrival
        seen = t.seen
        if seen is None or (waited >= self.model.aging and not t.aged):
            if waited >= self.model.aging:
                t.aged = True
            seen = t.seen = {}
            if self.cfp_k and self.cfp_k < len(nodes):
                t.pool = self.model.rng.sample(nodes, self.cfp_k)
            else:
                t.pool = nodes
        targets = [nd for nd in t.pool if seen.get(nd.unique_id) != nd.version]
        if self.cfp_k and not targets and waited % 10 == 0:   # sampled pool exhausted: resample
            t.pool = self.model.rng.sample(nodes, self.cfp_k)
            t.seen = seen = {}
            targets = t.pool
        self.messages += len(targets)                  # call for proposals
        best, bid = None, math.inf
        for nd in targets:
            b = nd.propose(t, waited)
            self.messages += 1                         # propose or refuse
            seen[nd.unique_id] = nd.version
            if b is not None and b < bid:
                best, bid = nd, b
        if best is not None:
            self.messages += 1                         # accept-proposal (award)
            t.seen = None
        return best

    def step(self):
        q = self.model.queue
        q.sort(key=lambda x: x.arrival)               # FIFO with backfilling
        still = []
        for t in q:
            t0 = time.perf_counter_ns()
            nd = self.choose(t)
            self.decision_ns.append(time.perf_counter_ns() - t0)
            if nd is None:
                still.append(t)
            else:
                nd.bind(t, self.model.now)
        self.model.queue = still


# ---------------------------------------------------------------- model
class ClusterModel(mesa.Model):
    def __init__(self, policy, n_nodes=20, load=0.75, noise=0.4, seed=1,
                 horizon=3600, warmup=300, aging=15, cfp_k=None, thresh=0.90):
        super().__init__(seed=seed)
        self.rng = random.Random(seed)
        self.now, self.horizon, self.warmup, self.aging = 0, horizon, warmup, aging
        self.noise = noise
        types = [NODE_TYPES[i % 3] for i in range(n_nodes)]
        self.nodes = [NodeAgent(self, c, m) for c, m in types]
        self.broker = BrokerAgent(self, policy, cfp_k)
        NodeAgent.THRESH = thresh
        self.queue, self.completed, self.all_tasks = [], [], []
        self.evictions = 0
        # arrival rate so that requested CPU-seconds = load x cluster cores
        mean_cs = sum(sh * (sum(c) / 2) * (sum(d) / 2) for _, sh, c, _, d in TASK_CLASSES)
        self.lam = load * sum(n.cpu for n in self.nodes) / mean_cs

    def poisson(self, lam):
        l, k, p = math.exp(-lam), 0, 1.0
        while True:
            p *= self.rng.random()
            if p <= l:
                return k
            k += 1

    def step(self):
        if self.now < self.horizon:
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

    def metrics(self):
        meas = [t for t in self.all_tasks if self.warmup <= t.arrival < self.horizon]
        resp, viol = [], 0
        for t in meas:
            if t.finish is None:
                viol += 1
                continue
            rt = t.finish - t.arrival + 1
            resp.append(rt)
            if rt > 1.5 * t.nominal + 10 or t.evictions:   # SLA: <=1.5x nominal + 10 s
                viol += 1
        node_cpu = [statistics.mean(u[0] for u in n.util_samples) for n in self.nodes]
        node_mem = [statistics.mean(u[1] for u in n.util_samples) for n in self.nodes]
        resp.sort()
        return {
            "tasks": len(meas),
            "cpu_util": statistics.mean(node_cpu) * 100,
            "mem_util": statistics.mean(node_mem) * 100,
            "imbalance": statistics.pstdev(node_cpu) * 100,       # std-dev of node CPU util (pp)
            "resp_mean": statistics.mean(resp),
            "resp_p95": resp[int(0.95 * (len(resp) - 1))],
            "sla_viol": viol / len(meas) * 100,
            "evictions": self.evictions,
            "msgs_per_task": self.broker.messages / max(1, len(self.all_tasks)),
            "decision_us": statistics.mean(self.broker.decision_ns) / 1000,
        }


# ---------------------------------------------------------------- experiments
def summarise(rows):
    keys = rows[0].keys()
    out = {}
    for k in keys:
        vals = [r[k] for r in rows]
        m = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        out[k] = (m, 1.96 * sd / math.sqrt(len(vals)))       # mean, 95% CI half-width
    return out


if __name__ == "__main__":
    import json
    import sys
    POLICIES = ["rr", "swarm", "k8s", "agent"]
    SEEDS = list(range(1, 11))
    results = {"load": {}, "noise": {}, "scale": {}, "param": {}}

    def log(group, key):
        print(group, key, {k: round(v[0], 2) for k, v in results[group][key].items()},
              file=sys.stderr, flush=True)

    # E1: four policies at three load levels (load = requested CPU / cluster cores)
    for load in (0.8, 1.0, 1.2):
        for p in POLICIES:
            key = f"{p}@{load}"
            results["load"][key] = summarise([ClusterModel(p, load=load, seed=s).run() for s in SEEDS])
            log("load", key)

    # E2: how far actual usage drifts from requests (lognormal sigma)
    for noise in (0.0, 0.2, 0.4, 0.6):
        for p in ("k8s", "agent"):
            key = f"{p}@{noise}"
            results["noise"][key] = summarise(
                [ClusterModel(p, load=1.0, noise=noise, seed=s).run() for s in SEEDS])
            log("noise", key)

    # E3: scalability of the negotiation (full CFP vs sampled CFP to k=8 nodes)
    for n in (10, 50, 100, 200):
        for p, k in (("k8s", None), ("agent", None), ("agent", 8)):
            key = f"{p}{'-k8' if k else ''}@{n}"
            results["scale"][key] = summarise(
                [ClusterModel(p, n_nodes=n, load=1.0, seed=s, horizon=1200, warmup=200, cfp_k=k).run()
                 for s in SEEDS[:5]])
            log("scale", key)

    # E4: sensitivity to the refusal threshold and the aging limit
    for th in (0.85, 0.90, 0.95):
        for ag in (15, 30):
            key = f"{th}/{ag}"
            results["param"][key] = summarise(
                [ClusterModel("agent", load=1.0, seed=s, thresh=th, aging=ag).run() for s in SEEDS[:5]])
            log("param", key)

    json.dump(results, open("results.json", "w"), indent=1)
