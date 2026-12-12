"""Modulo schedules for continuously pipelined loops."""
from dataclasses import dataclass
from itertools import combinations
import re

SPEC = """PotetoPipe launches one iteration of a loop every P cycles forever.
Write one line 'issue JOB T' for every job in any order (decimal integers).
Iteration i=0,1,... issues that job at cycle T + i*P. Each T is in 0..H inclusive.
Jobs have a fixed port and latency L. Each port can ISSUE one job per cycle,
even if earlier results are pending. Thus jobs on the same port must have
distinct T modulo P across the entire schedule. Each dependency (u,v,d) means
job u of iteration i supplies job v of iteration i+d for every i >= 0. Require
T[v] + d*P >= T[u] + L[u]. Prior iterations before i=0 supply initialized values.
For example, if P=4, u starts at 6 with latency 3, and d=1, then v must start
at 5 or later. H limits issue times only. No other constraints."""


@dataclass(frozen=True)
class Loop:
    period: int
    horizon: int
    jobs: tuple[tuple[int, int], ...]
    edges: tuple[tuple[int, int, int], ...]

    def constraints(self):
        for u, v in combinations(range(len(self.jobs)), 2):
            if self.jobs[u][0] == self.jobs[v][0]:
                yield f"port collision {u},{v}", u, v, None
        for u, v, d in self.edges:
            yield f"late result {u}->{v} at distance {d}", u, v, d

    def check(self, lines):
        starts = {}
        for line in lines:
            m = re.fullmatch(r"issue ([0-9]+) ([0-9]+)", line)
            if not m:
                raise ValueError(f"invalid instruction {line!r}")
            job, t = map(int, m.groups())
            if job >= len(self.jobs) or job in starts or t > self.horizon:
                raise ValueError("unknown job, duplicate job or issue time outside horizon")
            starts[job] = t
        if len(starts) != len(self.jobs):
            raise ValueError("missing job")
        errors = []
        for reason, u, v, d in self.constraints():
            delta = starts[v] - starts[u]
            if d is None:
                ok = delta % self.period != 0
            else:
                ok = delta + d * self.period >= self.jobs[u][1]
            errors.append(None if ok else reason)
        return errors
