import time
from fractions import Fraction as F

import numpy as np

from .affine import seed_solutions


def q2(d):
    return F(d, d + 1) if d % 2 else F(d + 1, d + 2) if d else F(0)


class Design:
    def __init__(self, edges, n):
        self.edges = np.asarray(edges, dtype=np.int32)
        self.n = n
        self.m = len(edges)
        self.k = self.m.bit_length()
        self.N = 1 << self.k
        self.inc = [[] for _ in range(n)]
        for t, (u, v) in enumerate(self.edges):
            self.inc[int(u)].append((t, 1))
            self.inc[int(v)].append((t, 0))
        self.degree = np.array([len(x) for x in self.inc])
        assert self.degree.min() > 0 and np.all(self.edges[:, 0] != self.edges[:, 1])

    def inactive(self, v, codes, flips):
        return seed_solutions(((codes[e], b ^ int(flips[e])) for e, b in self.inc[v]), self.k)

    def certify(self, codes, flips):
        assert (
            len(set(map(int, codes))) == self.m
            and int(np.min(codes)) > 0
            and (int(np.max(codes)) < self.N)
        )
        sets = [self.inactive(v, codes, flips) for v in range(self.n)]
        inactive = np.zeros(self.N, dtype=np.int32)
        for s in sets:
            inactive[s] += 1
        return (sets, inactive)

    def optimize(self, codes, flips, initial, method, fees, seed, seconds=10.0, proposals=1000):
        assert (
            np.issubdtype(fees.dtype, np.integer) and fees.min() > 0
        ), "Fees are positive integer half-units, not currency floats."
        started = time.perf_counter()
        cpu = time.process_time()
        rng = np.random.default_rng(seed)
        codes = codes.copy()
        flips = flips.copy()
        sets = initial[0].copy()
        inactive = initial[1].copy()
        used = set(map(int, codes))
        fee_num = self.N * int(sum(fees)) - sum((int(f) * len(s) for f, s in zip(fees, sets)))
        score = (self.n - int(inactive.min()), fee_num)
        priority = (
            self.degree[self.edges].sum(1)
            if method == "degree_greedy"
            else fees[self.edges].sum(1)
        )
        order = np.argsort(-priority, kind="stable")
        accepted = 0
        tried = 0
        for step in range(proposals):
            if time.perf_counter() - started >= seconds:
                break
            i = (
                int(order[step % self.m])
                if method != "graph_aware"
                else int(rng.integers(self.m))
            )
            changed = [i]
            oldcode = {i: int(codes[i])}
            oldflip = int(flips[i])
            op = rng.random() if method == "graph_aware" else 0.0
            if op < 0.5:
                flips[i] ^= 1
            elif op < 0.75 or self.m == self.N - 1:
                j = int(rng.integers(self.m - 1))
                j += j >= i
                changed.append(j)
                oldcode[j] = int(codes[j])
                codes[i], codes[j] = (codes[j], codes[i])
            else:
                c = int(rng.integers(1, self.N))
                while c in used:
                    c = int(rng.integers(1, self.N))
                codes[i] = c
            affected = np.unique(self.edges[changed])
            newsets = {int(v): self.inactive(int(v), codes, flips) for v in affected}
            new_num = fee_num
            for v, s in newsets.items():
                inactive[sets[v]] -= 1
                inactive[s] += 1
                new_num += int(fees[v]) * (len(sets[v]) - len(s))
            candidate = (self.n - int(inactive.min()), new_num)
            tried += 1
            if candidate <= score:
                for v, s in newsets.items():
                    sets[v] = s
                if op >= 0.75 and len(changed) == 1:
                    used.remove(oldcode[i])
                    used.add(int(codes[i]))
                score = candidate
                fee_num = new_num
                accepted += 1
            else:
                for v, s in newsets.items():
                    inactive[s] -= 1
                    inactive[sets[v]] += 1
                for e, c in oldcode.items():
                    codes[e] = c
                flips[i] = oldflip
        return (
            codes,
            flips,
            sets,
            inactive,
            {
                "optimization_wall_seconds": time.perf_counter() - started,
                "optimization_cpu_seconds": time.process_time() - cpu,
                "proposals": tried,
                "accepted": accepted,
                "time_budget_seconds": seconds,
                "time_limit_reached": tried < proposals,
            },
        )


def independent_cap(n, edges):
    parent = list(range(n))
    size = [1] * n
    counts = [0] * n

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for u, v in edges:
        a, b = (find(int(u)), find(int(v)))
        if a != b:
            parent[b] = a
            size[a] += size[b]
            counts[a] += counts[b]
        counts[a] += 1
    return sum((min(size[v], counts[v]) for v in range(n) if parent[v] == v))
