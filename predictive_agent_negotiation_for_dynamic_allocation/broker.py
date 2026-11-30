"""Control plane: Broker Agents.

BrokerAgent        - the paper's single broker (rr / swarm / k8s / agent policies).
HierarchicalBroker - extension (option 3): a Top Broker ranks zones from cheap
                     zone summaries and forwards the task to a Zone Broker,
                     which runs a Contract Net round among its own nodes only.
"""
import math
import time

import mesa


def cnp_round(model, t, nodes, waited, seen):
    """One Contract Net round over `nodes`. Returns (winner, messages)."""
    msgs, best, bid = 0, None, math.inf
    tr = model.trace
    if tr is not None:
        tr.append((model.now, "announce", t, len(nodes)))
    for nd in nodes:
        msgs += 2                                   # CFP + propose/refuse
        b = nd.propose(t, waited)
        seen[nd.unique_id] = nd.version
        if tr is not None:
            tr.append((model.now, "bid" if b is not None else "refuse", t, nd, nd.last_est))
        if b is not None and b < bid:
            best, bid = nd, b
    if best is not None:
        msgs += 1                                   # accept-proposal (award)
    return best, msgs


class BrokerAgent(mesa.Agent):
    """Places queued tasks with the configured policy; counts messages and decision time."""

    def __init__(self, model, policy, cfp_k=None):
        super().__init__(model)
        self.policy = policy
        self.cfp_k = cfp_k            # None = announce to all nodes, k = sampled CFP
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
        return self.choose_agent(t, nodes)

    def choose_agent(self, t, nodes):
        # Contract Net. A queued task is re-announced only to nodes whose state changed
        # since they last refused it (event-driven retry); crossing the aging limit resets this.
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
        # sampled pool exhausted: resample (not needed when the pool is already every node)
        if self.cfp_k and self.cfp_k < len(nodes) and not targets and waited % 10 == 0:
            t.pool = self.model.rng.sample(nodes, self.cfp_k)
            t.seen = seen = {}
            targets = t.pool
        best, msgs = cnp_round(self.model, t, targets, waited, seen)
        self.messages += msgs
        if best is not None:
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
            if self.model.trace is not None:
                self.model.trace.append((self.model.now, "award" if nd else "wait", t, nd))
        self.model.queue = still


class HierarchicalBroker(BrokerAgent):
    """Top Broker + Zone Brokers.

    - Every SCRAPE seconds each Zone Broker sends the Top Broker one summary
      message: its mean observed utilisation (1 message per zone).
    - When a node frees capacity its Zone Broker tells the Top Broker
      (1 message per capacity-freed event), so the Top Broker knows which
      zones are worth asking again.
    - Zone Brokers also piggyback their largest free request slot on those
      messages, so the Top Broker skips zones where the task cannot fit.
    - For each task the Top Broker tries up to `zones_try` zones, least loaded
      first, among zones with at least one node that changed since it refused.
      An aged task may try every zone.
    - Forwarding a task to a zone and getting its answer costs 2 messages,
      plus the Contract Net round inside the zone.
    """

    def __init__(self, model, zone_size, zones_try=2):
        super().__init__(model, policy="agent")
        nodes = model.nodes
        self.zones = [nodes[i:i + zone_size] for i in range(0, len(nodes), zone_size)]
        for z, members in enumerate(self.zones):
            for nd in members:
                nd.zone = z
        self.zones_try = zones_try
        self.cap = [(sum(nd.cpu for nd in m), sum(nd.mem for nd in m)) for m in self.zones]
        self.used = [[0.0, 0.0] for _ in self.zones]   # observed use from last summary
        self.res = [[0.0, 0.0] for _ in self.zones]    # awarded since last summary
        self.last_events = 0

    def refresh(self):
        now = self.model.now
        if now % self.model.nodes[0].SCRAPE == 0:
            for z, members in enumerate(self.zones):
                self.used[z] = [sum(nd.obs_cpu + nd.pending_cpu for nd in members),
                                sum(nd.obs_mem + nd.pending_mem for nd in members)]
                self.res[z] = [0.0, 0.0]
            self.messages += len(self.zones)        # one summary message per zone
        ev = self.model.version_events
        self.messages += ev - self.last_events      # capacity-freed notifications
        self.last_events = ev

    def zone_load(self, z, t):
        """Top Broker's estimate of zone z's utilisation if it takes t.
        Like a node's reservations, awards since the last summary are counted
        so that stale summaries cannot send a whole burst to one zone."""
        n_cpu, n_mem = self.model.reserve_amount(t)
        c, m = self.cap[z]
        return max((self.used[z][0] + self.res[z][0] + n_cpu) / c,
                   (self.used[z][1] + self.res[z][1] + n_mem) / m)

    def choose(self, t):
        waited = self.model.now - t.arrival
        if t.seen is None or (waited >= self.model.aging and not t.aged):
            if waited >= self.model.aging:
                t.aged = True
            t.seen = {}
        seen = t.seen
        thresh = self.model.nodes[0].thresh
        ranked = []
        for z, members in enumerate(self.zones):
            changed = [nd for nd in members if seen.get(nd.unique_id) != nd.version]
            if not changed:
                continue
            # Largest free request slot in the zone (CPU and memory taken separately).
            # Zone Brokers piggyback it on their capacity-freed and award messages.
            free_cpu = max(nd.cpu - nd.req_cpu for nd in members)
            free_mem = max(nd.mem - nd.req_mem for nd in members)
            if t.req_cpu > free_cpu + 1e-9 or t.req_mem > free_mem + 1e-9:
                continue                            # cannot fit anywhere in this zone
            load = self.zone_load(z, t)
            if load > thresh and not t.aged:        # whole zone is hot: don't bother asking
                continue
            ranked.append((load, z, changed))
        ranked.sort(key=lambda x: (x[0], x[1]))
        limit = len(ranked) if t.aged else self.zones_try
        for _, z, changed in ranked[:limit]:
            self.messages += 2                      # top -> zone broker, and its answer
            best, msgs = cnp_round(self.model, t, changed, waited, seen)
            self.messages += msgs
            if best is not None:
                n_cpu, n_mem = self.model.reserve_amount(t)
                self.res[z][0] += n_cpu
                self.res[z][1] += n_mem
                t.seen = None
                return best
        return None

    def step(self):
        self.refresh()
        super().step()
