import time

import numpy as np

from .affine import affine_basis, seed_solutions, walsh
from .reference import Design


class CompactDesign(Design):
    def certify(self, codes, flips, weights=None):
        assert (
            len(set(map(int, codes))) == self.m
            and 0 < int(np.min(codes)) <= int(np.max(codes)) < self.N
        )
        weights = np.ones(self.n, dtype=np.int64) if weights is None else np.asarray(weights)
        assert np.issubdtype(
            weights.dtype, np.integer
        ), "Use integer half-units; currency floats must not be truncated."
        assert len(weights) == self.n and np.all(weights >= 0)
        assert sum(map(int, weights)) * self.N < 2**62
        weights = weights.astype(np.int64, copy=False)
        fourier = np.zeros(self.N, dtype=np.int64)
        direct = np.zeros(self.N, dtype=np.int64)
        counts = np.zeros(self.n, dtype=np.int64)
        for v in range(self.n):
            basis = affine_basis(((codes[e], b ^ int(flips[e])) for e, b in self.inc[v]))
            if basis is None:
                continue
            rank = len(basis)
            counts[v] = self.N >> rank
            if rank <= self.k - rank:
                chars = np.array([0], dtype=np.uint32)
                signs = np.array([1], dtype=np.int64)
                for c, b in basis:
                    chars = np.concatenate((chars, chars ^ c))
                    signs = np.concatenate((signs, signs * (-1 if b else 1)))
                fourier[chars] += signs * int(counts[v]) * int(weights[v])
            else:
                direct[seed_solutions(basis, self.k)] += weights[v]
        transformed = walsh(fourier)
        assert not np.any(transformed % self.N)
        inactive = direct + transformed // self.N
        assert np.all(inactive >= 0) and np.all(inactive <= weights.sum())
        assert int(inactive.sum()) == int(counts @ weights)
        return (counts, inactive)

    def optimize(
        self,
        codes,
        flips,
        initial,
        method,
        fees,
        seed,
        seconds=10.0,
        proposals=1000,
        checkpoints=(),
    ):
        assert np.issubdtype(fees.dtype, np.integer) and fees.min() > 0
        started = time.perf_counter()
        cpu = time.process_time()
        rng = np.random.default_rng(seed)
        codes = codes.copy()
        flips = flips.copy()
        counts = initial[0].copy()
        inactive = initial[1].copy()
        used = set(map(int, codes))
        fee_num = self.N * int(sum(fees)) - int(counts @ fees)
        score = (self.n - int(inactive.min()), fee_num)
        degree3 = (
            np.flatnonzero(self.degree == 3)
            if method == "degree3_xor"
            else np.empty(0, dtype=int)
        )
        structured = bool(len(degree3))
        owners = {int(c): i for i, c in enumerate(codes)} if structured else None
        effective = "graph_aware" if method == "degree3_xor" and (not structured) else method
        priority = (
            self.degree[self.edges].sum(1)
            if effective == "degree_greedy"
            else fees[self.edges].sum(1)
        )
        order = np.argsort(-priority, kind="stable")
        accepted = tried = 0
        trace = []

        def record():
            t = time.perf_counter()
            other = self.certify(codes, flips)
            assert np.array_equal(other[0], counts) and np.array_equal(other[1], inactive)
            trace.append(
                {
                    "proposals": tried,
                    "cumulative_optimization_and_verification_seconds": time.perf_counter()
                    - started,
                    "prefix_verification_seconds": time.perf_counter() - t,
                    "hard_capacity": score[0],
                    "expected_fee": fee_num / (2 * self.N),
                    "expected_contacts": self.n - float(counts.sum()) / self.N,
                }
            )

        for step in range(proposals):
            if time.perf_counter() - started >= seconds:
                break
            if structured:
                vertex = int(degree3[int(rng.integers(len(degree3)))])
                inc = self.inc[vertex]
                target = int(rng.integers(3))
                i = inc[target][0]
                other = [e for e, b in inc if e != i]
                desired = int(codes[other[0]]) ^ int(codes[other[1]])
                j = owners.get(desired)
                assert desired and j not in other
                changed = [i] + ([j] if j is not None and j != i else [])
                oldcode = {e: int(codes[e]) for e in changed}
                oldflip = int(flips[i])
                op = None
            else:
                i = (
                    int(order[step % self.m])
                    if effective != "graph_aware"
                    else int(rng.integers(self.m))
                )
                changed = [i]
                oldcode = {i: int(codes[i])}
                oldflip = int(flips[i])
                op = rng.random() if effective == "graph_aware" else 0.0
                if op >= 0.5 and (op < 0.75 or self.m == self.N - 1):
                    j = int(rng.integers(self.m - 1))
                    j += j >= i
                    changed.append(j)
                    oldcode[j] = int(codes[j])
            affected = np.unique(self.edges[changed])
            oldsets = {int(v): self.inactive(int(v), codes, flips) for v in affected}
            if structured:
                if len(changed) == 2:
                    codes[i], codes[j] = (codes[j], codes[i])
                else:
                    codes[i] = desired
                rhs = 0
                for e, b in inc:
                    rhs ^= b ^ int(flips[e])
                flips[i] ^= rhs
            elif op < 0.5:
                flips[i] ^= 1
            elif len(changed) == 2:
                codes[i], codes[changed[1]] = (codes[changed[1]], codes[i])
            else:
                c = int(rng.integers(1, self.N))
                while c in used:
                    c = int(rng.integers(1, self.N))
                codes[i] = c
            newsets = {int(v): self.inactive(int(v), codes, flips) for v in affected}
            new_num = fee_num
            if structured:
                assert len(newsets[vertex]) == self.N // 4
            for v, s in newsets.items():
                inactive[oldsets[v]] -= 1
                inactive[s] += 1
                new_num += int(fees[v]) * (len(oldsets[v]) - len(s))
            candidate = (self.n - int(inactive.min()), new_num)
            tried += 1
            if candidate <= score:
                for v, s in newsets.items():
                    counts[v] = len(s)
                if len(changed) == 1 and int(codes[i]) != oldcode[i]:
                    used.remove(oldcode[i])
                    used.add(int(codes[i]))
                    if owners is not None:
                        owners.pop(oldcode[i])
                if owners is not None:
                    for e in changed:
                        owners[int(codes[e])] = e
                score = candidate
                fee_num = new_num
                accepted += 1
            else:
                for v, s in newsets.items():
                    inactive[s] -= 1
                    inactive[oldsets[v]] += 1
                for e, c in oldcode.items():
                    codes[e] = c
                flips[i] = oldflip
            if tried in checkpoints:
                record()
        if checkpoints and (not trace or trace[-1]["proposals"] != tried):
            record()
        return (
            codes,
            flips,
            counts,
            inactive,
            {
                "optimization_wall_seconds": time.perf_counter() - started,
                "optimization_cpu_seconds": time.process_time() - cpu,
                "proposals": tried,
                "accepted": accepted,
                "time_budget_seconds": seconds,
                "time_limit_reached": tried < proposals,
                "trace": trace,
                "degree3_vertices": len(degree3),
                "structured_proposals": tried if structured else 0,
                "original_graph_aware_fallback": method == "degree3_xor" and (not structured),
            },
        )
