"""Predictor Agent (extension, option 2).

Learns, per task class, how much of its request a task really uses, from the
usage observed on tasks that finished or were evicted. Resource Agents then
bid with the *predicted* usage of the incoming task instead of its raw request.

Prediction = request x (q-quantile of observed actual/request ratios).
q = 0.5 predicts typical use; q = 0.9 is conservative and covers most bursts.
Until `min_samples` observations exist for a class it falls back to the request.
"""
from collections import deque

import mesa


class PredictorAgent(mesa.Agent):
    def __init__(self, model, q=0.9, window=500, min_samples=20):
        super().__init__(model)
        self.q, self.min_samples = q, min_samples
        self.hist = {}            # kind -> (deque cpu ratios, deque mem ratios)
        self.cache = {}           # kind -> (cpu factor, mem factor)
        self.window = window
        self.messages = 0         # usage reports from Resource Agents

    def learn(self, t):
        cpu_h, mem_h = self.hist.setdefault(
            t.kind, (deque(maxlen=self.window), deque(maxlen=self.window)))
        cpu_h.append(t.use_cpu / t.req_cpu)
        mem_h.append(t.use_mem / t.req_mem)
        self.cache.pop(t.kind, None)
        self.messages += 1        # one report message per observed task

    def _quantile(self, xs):
        s = sorted(xs)
        return s[min(len(s) - 1, int(self.q * len(s)))]

    def factors(self, kind):
        f = self.cache.get(kind)
        if f is None:
            h = self.hist.get(kind)
            if h is None or len(h[0]) < self.min_samples:
                f = (1.0, 1.0)
            else:
                f = (self._quantile(h[0]), self._quantile(h[1]))
            self.cache[kind] = f
        return f

    def predict(self, t):
        fc, fm = self.factors(t.kind)
        return t.req_cpu * fc, t.req_mem * fm
