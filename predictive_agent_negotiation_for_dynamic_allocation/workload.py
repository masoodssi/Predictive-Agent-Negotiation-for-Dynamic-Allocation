"""Workload: task classes, node types and the Task object.

Each task declares a *request* (what it asks for) but has a different *actual*
usage, as in production traces. That gap is what PADA and Predictive Agent Negotiation for Dynamic Allocation exploit.
"""
import math

TASK_CLASSES = [
    # name,   share, cpu req (cores), mem req (GB), duration (s)
    ("web",   0.60, (0.25, 1.0), (0.25, 1.0), (5, 30)),
    ("batch", 0.25, (1.0, 4.0),  (1.0, 4.0),  (60, 300)),
    ("mem",   0.15, (0.5, 2.0),  (2.0, 8.0),  (60, 180)),
]

NODE_TYPES = [(4, 8), (8, 16), (16, 32)]  # (cores, GB), repeated across the cluster


class Task:
    __slots__ = ("tid", "kind", "req_cpu", "req_mem", "use_cpu", "use_mem",
                 "work", "done", "arrival", "start", "finish", "evictions",
                 "nominal", "seen", "pool", "aged")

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
        self.nominal = rng.randint(*dur)  # seconds at full CPU share
        self.work = float(self.nominal)
        self.done = 0.0
        self.arrival, self.start, self.finish, self.evictions = t, None, None, 0
        # negotiation state used by the Broker Agents
        self.seen, self.pool, self.aged = None, None, False


def mean_cpu_seconds():
    """Mean requested CPU-seconds per task, used to set the arrival rate."""
    return sum(sh * (sum(c) / 2) * (sum(d) / 2) for _, sh, c, _, d in TASK_CLASSES)
