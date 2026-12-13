"""Exhaust the registered linear-hash couplings of the two frozen character laws."""
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from itertools import combinations
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'round12/src'))
from orthogonal_routes import routes, certificate

GROUPS = ['expert', 'normal']
SEEDS = [20261201, 20261202]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, data):
    assert path.parent == OUT
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2)
        stream.write('\n')


def spaces(k):
    result = []
    for pivots in combinations(range(6), k):
        free = [(i, j) for i, p in enumerate(pivots) for j in range(p+1, 6) if j not in pivots]
        for value in range(1 << len(free)):
            rows = [1 << p for p in pivots]
            for bit, (i, j) in enumerate(free):
                rows[i] |= ((value >> bit) & 1) << j
            result.append(tuple(rows))
    result.sort()
    assert len(result) == len(set(result)) == [1, 63, 651, 1395][k]
    return result


def span(basis):
    points = {0}
    for row in basis:
        points |= {p ^ row for p in points}
    return points


def hash_table(bases):
    k = len(bases[0])
    tags = np.zeros((len(bases), 64), dtype=np.int8)
    parity = np.array([i.bit_count() % 2 for i in range(64)], dtype=np.int8)
    for j in range(k):
        codes = np.array([b[j] for b in bases])
        tags |= parity[codes[:, None] & np.arange(64)] << j
    assert all(np.array_equal(np.bincount(row, minlength=1 << k), np.full(1 << k, 64 >> k)) for row in tags)
    return tags


def maxima(costs, tags, k):
    result = np.full((len(tags), 1 << k), -1, dtype=np.int16)
    np.maximum.at(result, (np.arange(len(tags))[:, None], tags), np.broadcast_to(costs, tags.shape))
    assert result.min() > 0
    return result


def permutation(a, b):
    left = sorted(range(len(a)), key=lambda s: (int(a[s]), s))
    right = sorted(range(len(b)), key=lambda s: (int(b[s]), s))[::-1]
    result = [None] * len(a)
    for s, t in zip(left, right):
        result[s] = t
    return result


def selection_key(c):
    return (c['joint_cap'], c['support_size'], c['center_role'], tuple(c['H_basis']), tuple(c['K_basis']), tuple(c['mapping']))


def sample_source_routes(design, rng):
    """Return source-route indices in fixed expert/normal order, using integer draws only."""
    hb, kb, pi = design['H_basis'], design['K_basis'], design['mapping']
    def tag(u, basis):
        return sum(((row & u).bit_count() % 2) << j for j, row in enumerate(basis))
    s = int(rng.integers(1 << design['k']))
    first = [u for u in range(64) if tag(u, hb) == s]
    second = [v for v in range(64) if tag(v, kb) == pi[s]]
    u = first[int(rng.integers(len(first)))]
    v = second[int(rng.integers(len(second)))]
    return (u, v) if design['center_role'] == 'expert' else (v, u)


def main():
    assert not (OUT / 'result.json').exists(), 'Preserve this registered structural experiment.'
    started = time.perf_counter()
    registration = json.loads((OUT / 'PROTOCOL.registered.json').read_text(encoding='utf-8'))
    assert sha(OUT / 'PROTOCOL.md') == registration['protocol_sha256']
    supplement = OUT / 'FIXED_MARGINAL_BOUND_SUPPLEMENT.md'
    supplement_receipt = json.loads(supplement.with_suffix('.registered.json').read_text(encoding='utf-8'))
    assert sha(supplement) == supplement_receipt['sha256']
    source_path = ROOT / registration['source_file']
    assert sha(source_path) == registration['source_sha256']
    data = json.loads(source_path.read_text(encoding='utf-8'))
    assert data['labels_gradients_test_used'] is False
    source = {(c['batch_id'], c['group']): c for c in data['cases']}
    assert len(source) == 64
    people = {g: {p for c in data['cases'] if c['group'] == g for pair in c['pairs'] for p in pair} for g in GROUPS}
    assert people['expert'].isdisjoint(people['normal'])
    catalogs = {k: spaces(k) for k in range(4)}
    tags = {k: hash_table(v) for k, v in catalogs.items()}
    masks = {k: np.array([sum(1 << p for p in span(b) if p) for b in v], dtype=np.uint64) for k, v in catalogs.items()}
    write(OUT / 'space_catalog.json', {'dimension': 6, 'counts': [len(catalogs[k]) for k in range(4)],
                                     'canonical_bases': {str(k): v for k, v in catalogs.items()}})
    results = []
    for seed in SEEDS:
        for bi in range(32):
            before = time.perf_counter()
            bid = f'b{bi:03d}'
            laws, costs = {}, {}
            for group in GROUPS:
                c = source[bid, group]
                law = next(l for l in c['laws'] if l['method'] == 'graph_aware_characters' and l['seed'] == seed)
                aa = routes(law['codes'], law['signs'])
                cert = certificate(c['pairs'], law['codes'], law['signs'], aa)
                assert cert['route_contacts'] == law['route_contacts'] and len(aa) == 64
                laws[group], costs[group] = law, np.array(law['route_contacts'], dtype=np.int16)
            profiles = {g: {k: maxima(costs[g], tags[k], k) for k in range(4)} for g in GROUPS}
            candidates, search_counts = [], []
            for center in GROUPS:
                other = GROUPS[1 - GROUPS.index(center)]
                code_mask = np.uint64(sum(1 << c for c in laws[center]['codes']))
                for k in range(4):
                    valid = np.flatnonzero((masks[k] & code_mask) == 0)
                    count = len(valid) * len(catalogs[k])
                    search_counts.append({'center_role': center, 'k': k, 'legal_center_spaces': len(valid),
                                          'other_spaces': len(catalogs[k]), 'hash_pairs': count})
                    if not count:
                        continue
                    av = np.sort(profiles[center][k][valid], axis=1)
                    bv = np.sort(profiles[other][k], axis=1)[:, ::-1]
                    pair_caps = (av[:, None, :] + bv[None, :, :]).max(axis=2)
                    i, j = np.unravel_index(int(pair_caps.argmin()), pair_caps.shape)
                    h = int(valid[i]); j = int(j)
                    a, b = profiles[center][k][h], profiles[other][k][j]
                    pi = permutation(a, b)
                    cap = max(int(a[s]) + int(b[pi[s]]) for s in range(1 << k))
                    assert cap == int(pair_caps[i, j])
                    candidates.append({'joint_cap': cap, 'support_size': 4096 >> k, 'k': k, 'center_role': center,
                        'H_basis': list(catalogs[k][h]), 'K_basis': list(catalogs[k][j]), 'mapping': pi,
                        'center_bucket_maxima': a.tolist(), 'other_bucket_maxima': b.tolist()})
            chosen = min(candidates, key=selection_key)
            baseline = int(costs['expert'].max() + costs['normal'].max())
            lower = int((np.sort(costs['expert']) + np.sort(costs['normal'])[::-1]).max())
            assert lower <= chosen['joint_cap']
            assert chosen['joint_cap'] <= baseline
            means = {g: Fraction(int(costs[g].sum()), 64) for g in GROUPS}
            results.append({'seed': seed, 'batch_id': bid, 'baseline_cap': baseline,
                'baseline_support_size': 4096, 'chosen': chosen,
                'fixed_marginal_cap_lower': lower,
                'certified_optimal_with_fixed_role_marginals': lower == chosen['joint_cap'],
                'expected_contacts_by_role_exact': {g: str(v) for g, v in means.items()},
                'expected_contacts_exact': str(sum(means.values(), Fraction())),
                'search_counts': search_counts, 'best_by_center_and_rank': candidates,
                'seconds': time.perf_counter() - before})
            if (bi + 1) % 8 == 0:
                print(json.dumps({'seed': seed, 'batches': bi+1, 'elapsed_seconds': round(time.perf_counter()-started, 3)}), flush=True)
    summaries = []
    for seed in SEEDS:
        rr = [r for r in results if r['seed'] == seed]
        mean = sum((Fraction(r['expected_contacts_exact']) for r in rr), Fraction())
        summaries.append({'seed': seed, 'batches': 32, 'baseline_global_peak': max(r['baseline_cap'] for r in rr),
            'coupled_global_peak': max(r['chosen']['joint_cap'] for r in rr),
            'baseline_sum_caps': sum(r['baseline_cap'] for r in rr),
            'coupled_sum_caps': sum(r['chosen']['joint_cap'] for r in rr),
            'fixed_marginal_lower_global_peak': max(r['fixed_marginal_cap_lower'] for r in rr),
            'fixed_marginal_lower_sum_caps': sum(r['fixed_marginal_cap_lower'] for r in rr),
            'fixed_marginal_optimal_batches': sum(r['certified_optimal_with_fixed_role_marginals'] for r in rr),
            'improved_batches': sum(r['chosen']['joint_cap'] < r['baseline_cap'] for r in rr),
            'selected_rank_counts': dict(sorted(Counter(r['chosen']['k'] for r in rr).items())),
            'baseline_total_support_routes': 32*4096,
            'coupled_total_support_routes': sum(r['chosen']['support_size'] for r in rr),
            'expected_contacts_before_exact': str(mean), 'expected_contacts_after_exact': str(mean)})
    assert sha(source_path) == registration['source_sha256']
    result = {'created_utc': datetime.now(timezone.utc).isoformat(), 'protocol_sha256': registration['protocol_sha256'],
        'fixed_marginal_supplement_sha256': supplement_receipt['sha256'],
        'source_sha256': registration['source_sha256'], 'code_sha256': sha(Path(__file__)),
        'space_catalog_sha256': sha(OUT / 'space_catalog.json'), 'searched_rank_counts': [1, 63, 651, 1395],
        'source_people_by_role': {g: len(v) for g, v in people.items()}, 'role_ID_sets_disjoint': True,
        'preference_labels_accessed': False, 'wave2_accessed': False, 'GPU_used': False,
        'global_graph_optimality_claimed': False, 'cases': results, 'summary': summaries,
        'seconds': time.perf_counter() - started}
    write(OUT / 'result.json', result)
    print(json.dumps({'all_cases': len(results), 'summary': summaries, 'seconds': result['seconds']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
