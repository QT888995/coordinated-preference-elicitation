"""Independently enumerate supports, integer moments, costs, and the registered search optimum."""
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from itertools import combinations
import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
GROUPS = ['expert', 'normal']


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def span(rows):
    values = {0}
    for r in rows:
        values = values | {x ^ r for x in values}
    return frozenset(values)


def tags(basis):
    return [sum(((u & row).bit_count() & 1) << j for j, row in enumerate(basis)) for u in range(64)]


def bucket_max(costs, hashed, k):
    result = [0] * (1 << k)
    for cost, s in zip(costs, hashed):
        result[s] = max(result[s], cost)
    return tuple(result)


def mapping(a, b):
    left = sorted(range(len(a)), key=lambda s: (a[s], s))
    right = sorted(range(len(b)), key=lambda s: (b[s], s))
    pi = [0] * len(a)
    for s, t in zip(left, reversed(right)):
        pi[s] = t
    return tuple(pi)


def main():
    started = time.perf_counter()
    registration = json.loads((OUT / 'PROTOCOL.registered.json').read_text(encoding='utf-8'))
    result = json.loads((OUT / 'result.json').read_text(encoding='utf-8'))
    assert sha(OUT / 'PROTOCOL.md') == result['protocol_sha256'] == registration['protocol_sha256']
    assert sha(ROOT / registration['source_file']) == result['source_sha256'] == registration['source_sha256']
    assert sha(OUT / 'search.py') == result['code_sha256']
    assert sha(OUT / 'space_catalog.json') == result['space_catalog_sha256']
    assert sha(OUT / 'FIXED_MARGINAL_BOUND_SUPPLEMENT.md') == result['fixed_marginal_supplement_sha256']
    assert not any(result[k] for k in ['preference_labels_accessed', 'wave2_accessed', 'GPU_used', 'global_graph_optimality_claimed'])
    source_data = json.loads((ROOT / registration['source_file']).read_text(encoding='utf-8'))
    assert source_data['labels_gradients_test_used'] is False
    source = {(c['batch_id'], c['group']): c for c in source_data['cases']}
    people = {g: {p for c in source_data['cases'] if c['group'] == g for pair in c['pairs'] for p in pair} for g in GROUPS}
    assert people['expert'].isdisjoint(people['normal'])
    catalogs = json.loads((OUT / 'space_catalog.json').read_text(encoding='utf-8'))['canonical_bases']
    cached_tags = {}
    for k in range(4):
        bases = [tuple(b) for b in catalogs[str(k)]]
        assert bases == sorted(set(bases)) and len(bases) == [1, 63, 651, 1395][k]
        actual = {span(b) for b in bases}
        # An independent generating-set enumeration checks every RREF subspace is present.
        expected = {ss for b in combinations(range(1, 64), k) if len(ss := span(b)) == 1 << k}
        assert actual == expected
        for b in bases:
            pivots = [(r & -r).bit_length()-1 for r in b]
            assert pivots == sorted(set(pivots))
            assert all(((r >> p) & 1) == (i == j) for i, r in enumerate(b) for j, p in enumerate(pivots))
            cached_tags[b] = tags(b)
            assert Counter(cached_tags[b]) == Counter({s: 64 >> k for s in range(1 << k)})
    assert len(result['cases']) == 64
    assert {(r['seed'], r['batch_id']) for r in result['cases']} == {(s, f'b{i:03d}') for s in [20261201, 20261202] for i in range(32)}
    checked, summaries = [], []
    for r in result['cases']:
        seed, bid = r['seed'], r['batch_id']
        dirs, active, costs, laws = {}, {}, {}, {}
        for g in GROUPS:
            c = source[bid, g]
            law = next(l for l in c['laws'] if l['method'] == 'graph_aware_characters' and l['seed'] == seed)
            laws[g] = law
            aa = np.array([[sign * (1 if ((code & u).bit_count() & 1) == 0 else -1)
                            for code, sign in zip(law['codes'], law['signs'])] for u in range(64)], dtype=np.int64)
            assert aa.shape == (64, 32) and np.array_equal(aa.T @ aa, 64 * np.eye(32, dtype=np.int64))
            dirs[g] = aa
            active[g] = [frozenset(pair[int(a > 0)] for pair, a in zip(c['pairs'], row)) for row in aa]
            costs[g] = [len(v) for v in active[g]]
            assert costs[g] == law['route_contacts']
        # Verify the exhaustive optimum using unique sorted profiles, not the producer's cost tensor.
        best, search_counts = None, []
        for center in GROUPS:
            other = GROUPS[1-GROUPS.index(center)]
            codes = set(laws[center]['codes'])
            for k in range(4):
                legal = [tuple(b) for b in catalogs[str(k)] if not (span(b) & codes)]
                search_counts.append({'center_role': center, 'k': k, 'legal_center_spaces': len(legal),
                                      'other_spaces': len(catalogs[str(k)]), 'hash_pairs': len(legal)*len(catalogs[str(k)])})
                profiles = []
                for g, bb in [(center, legal), (other, [tuple(b) for b in catalogs[str(k)]])]:
                    unique = {}
                    for b in bb:
                        prof = tuple(sorted(bucket_max(costs[g], cached_tags[b], k)))
                        unique.setdefault(prof, b)
                    profiles.append(unique)
                for a, hb in profiles[0].items():
                    for b, kb in profiles[1].items():
                        cap = max(x+y for x, y in zip(a, reversed(b)))
                        key = (cap, 4096 >> k, center, hb, kb)
                        if best is None or key < best:
                            best = key
        assert r['search_counts'] == search_counts
        d = r['chosen']; k = d['k']; n = 4096 >> k
        hb, kb, pi = tuple(d['H_basis']), tuple(d['K_basis']), tuple(d['mapping'])
        assert (d['joint_cap'], d['support_size'], d['center_role'], hb, kb) == best
        center = d['center_role']; other = GROUPS[1-GROUPS.index(center)]
        assert len(hb) == len(kb) == k and not (span(hb) & set(laws[center]['codes']))
        hh, kk = tags(hb), tags(kb)
        assert sorted(pi) == list(range(1 << k))
        av, bv = bucket_max(costs[center], hh, k), bucket_max(costs[other], kk, k)
        assert list(av) == d['center_bucket_maxima'] and list(bv) == d['other_bucket_maxima']
        assert pi == mapping(av, bv)
        assert all((dirs[center][np.array(hh) == s].sum(0) == 0).all() for s in range(1 << k))
        pairs = []
        for s in range(1 << k):
            for u in range(64):
                if hh[u] != s:
                    continue
                for v in range(64):
                    if kk[v] == pi[s]:
                        pairs.append((u, v) if center == 'expert' else (v, u))
        assert len(pairs) == len(set(pairs)) == n
        uv = np.array(pairs, dtype=np.int64)
        for col in range(2):
            assert np.array_equal(np.bincount(uv[:, col], minlength=64), np.full(64, n//64))
        joint = np.column_stack([dirs['expert'][uv[:, 0]], dirs['normal'][uv[:, 1]]])
        assert (joint.sum(0) == 0).all()
        assert np.array_equal(joint.T @ joint, n * np.eye(64, dtype=np.int64))
        union_costs = [len(active['expert'][u] | active['normal'][v]) for u, v in pairs]
        assert max(union_costs) == d['joint_cap'] == max(av[s] + bv[pi[s]] for s in range(1 << k))
        means = {g: Fraction(sum(costs[g]), 64) for g in GROUPS}
        assert r['expected_contacts_by_role_exact'] == {g: str(m) for g, m in means.items()}
        mean = sum(means.values(), Fraction())
        assert mean == Fraction(sum(union_costs), n) == Fraction(r['expected_contacts_exact'])
        for col, g in enumerate(GROUPS):
            counts = Counter(costs[g][u] for u in uv[:, col])
            assert counts == Counter({c: count*(n//64) for c, count in Counter(costs[g]).items()})
        baseline = max(costs['expert']) + max(costs['normal'])
        lower = max(x+y for x, y in zip(sorted(costs['expert']), sorted(costs['normal'], reverse=True)))
        assert r['baseline_cap'] == baseline and r['fixed_marginal_cap_lower'] == lower <= d['joint_cap'] <= baseline
        assert r['certified_optimal_with_fixed_role_marginals'] == (lower == d['joint_cap'])
        checked.append({'seed': seed, 'batch_id': bid, 'support_size': n, 'baseline_cap': baseline,
                        'coupled_cap': d['joint_cap'], 'fixed_marginal_cap_lower': lower,
                        'expected_contacts_exact': str(mean), 'union_cost_histogram': dict(sorted(Counter(union_costs).items()))})
    for seed in [20261201, 20261202]:
        rr = [r for r in result['cases'] if r['seed'] == seed]
        s = next(s for s in result['summary'] if s['seed'] == seed)
        mean = sum((Fraction(r['expected_contacts_exact']) for r in rr), Fraction())
        expected_summary = {'seed': seed, 'batches': 32, 'baseline_global_peak': max(r['baseline_cap'] for r in rr),
            'coupled_global_peak': max(r['chosen']['joint_cap'] for r in rr), 'baseline_sum_caps': sum(r['baseline_cap'] for r in rr),
            'coupled_sum_caps': sum(r['chosen']['joint_cap'] for r in rr),
            'fixed_marginal_lower_global_peak': max(r['fixed_marginal_cap_lower'] for r in rr),
            'fixed_marginal_lower_sum_caps': sum(r['fixed_marginal_cap_lower'] for r in rr),
            'fixed_marginal_optimal_batches': sum(r['chosen']['joint_cap'] == r['fixed_marginal_cap_lower'] for r in rr),
            'improved_batches': sum(r['chosen']['joint_cap'] < r['baseline_cap'] for r in rr),
            'selected_rank_counts': {str(k): v for k, v in sorted(Counter(r['chosen']['k'] for r in rr).items())},
            'baseline_total_support_routes': 32*4096, 'coupled_total_support_routes': sum(r['chosen']['support_size'] for r in rr),
            'expected_contacts_before_exact': str(mean), 'expected_contacts_after_exact': str(mean)}
        assert s == expected_summary
        summaries.append(s)
    output = {'passed': True, 'checked_utc': datetime.now(timezone.utc).isoformat(), 'cases_checked': len(checked),
        'joint_paths_checked': sum(r['support_size'] for r in checked), 'subspaces_checked': 2110,
        'integer_first_and_second_moment_max_error': 0, 'complete_role_marginals_verified': True,
        'all_selection_tuples_independently_recomputed': True, 'role_ID_sets_disjoint': True,
        'preference_labels_accessed': False, 'wave2_accessed': False, 'GPU_used': False,
        'result_sha256': sha(OUT / 'result.json'), 'checker_sha256': sha(Path(__file__)),
        'summary': summaries, 'cases': checked, 'seconds': time.perf_counter()-started}
    path = OUT / 'independent_check.json'
    if not path.exists():
        path.write_text(json.dumps(output, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in output.items() if k != 'cases'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
