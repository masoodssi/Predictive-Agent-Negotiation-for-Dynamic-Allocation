"""Worker node + its Resource Agent (Monitor, Guarantee, Bid)."""
import mesa


class NodeAgent(mesa.Agent):
    SCRAPE = 5  # monitoring interval (s), like metrics-server

    def __init__(self, model, cpu, mem, thresh=0.90, zone=0):
        super().__init__(model)
        self.cpu, self.mem = cpu, mem
        self.thresh = thresh                 # utilisation above which the agent refuses
        self.zone = zone                     # used by hierarchical (zone) brokers
        self.tasks = []
        self.req_cpu = self.req_mem = 0.0          # sum of requests (allocatable view)
        self.obs_cpu = self.obs_mem = 0.0          # last monitored actual usage
        self.pending_cpu = self.pending_mem = 0.0  # reservations since last scrape
        self.util_samples = []
        self.version = 0                     # bumped whenever capacity is freed
        self.last_est = None                 # utilisation it estimated in its last bid (live view)

    def bump(self):
        self.version += 1
        self.model.version_events += 1

    # --- Guarantee: Kubernetes NodeResourcesFit (used by every policy)
    def fits(self, t):
        return (self.req_cpu + t.req_cpu <= self.cpu + 1e-9 and
                self.req_mem + t.req_mem <= self.mem + 1e-9)

    def bind(self, t, now):
        t.start = now if t.start is None else t.start
        self.tasks.append(t)
        t.node = self.model.nodes.index(self)
        self.req_cpu += t.req_cpu
        self.req_mem += t.req_mem
        r_cpu, r_mem = self.model.reserve_amount(t)
        self.pending_cpu += r_cpu
        self.pending_mem += r_mem

    def unbind(self, t):
        self.bump()
        self.tasks.remove(t)
        t.node = None if t.finish is None else t.node
        self.req_cpu -= t.req_cpu
        self.req_mem -= t.req_mem

    # --- Bid: Contract Net participant answering a call for proposals
    def propose(self, t, waited):
        if not self.fits(t):
            self.last_est = None
            return None                                   # refuse: no guaranteed capacity
        n_cpu, n_mem = self.model.reserve_amount(t)       # request, or predicted use
        est_cpu = (self.obs_cpu + self.pending_cpu + n_cpu) / self.cpu
        est_mem = (self.obs_mem + self.pending_mem + n_mem) / self.mem
        limit = 1.0 if waited >= self.model.aging else self.thresh   # aging = anti-starvation
        self.last_est = max(est_cpu, est_mem)
        if max(est_cpu, est_mem) > limit:
            return None                                   # refuse: node would be hot
        return 0.6 * max(est_cpu, est_mem) + 0.4 * (est_cpu + est_mem) / 2   # lower = better

    # --- execute one second of work, then Monitor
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
            self.model.on_observed(victim)
            self.model.queue.append(victim)
            if self.model.trace is not None:
                self.model.trace.append((now, "evict", victim, self))
        for t in list(self.tasks):
            t.done += rate
            if t.done >= t.work:
                t.finish = now
                self.unbind(t)
                self.model.completed.append(t)
                if self.model.trace is not None:
                    self.model.trace.append((now, "finish", t, self))
                self.model.on_observed(t)
        if now % self.SCRAPE == 0:
            cpu = sum(t.use_cpu for t in self.tasks)
            mem = sum(t.use_mem for t in self.tasks)
            if cpu + mem < self.obs_cpu + self.obs_mem + self.pending_cpu + self.pending_mem:
                self.bump()                               # capacity freed: refusals may change
            self.obs_cpu, self.obs_mem = cpu, mem
            self.pending_cpu = self.pending_mem = 0.0
        if self.model.warmup <= now < self.model.horizon:
            self.util_samples.append((min(1.0, demand / self.cpu), min(1.0, used_mem / self.mem)))
