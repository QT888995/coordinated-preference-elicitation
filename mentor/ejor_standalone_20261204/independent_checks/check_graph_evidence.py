"""Check every law by an independent low-pivot basis and inverse certificate test."""
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
import json, os, sys
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import numpy as np

BASE = Path(__file__).resolve().parent
ACTIVE = BASE.parent/'graph_evidence'
from graph_solutions import solutions

def low_basis(equations, k):
    mask = (1 << k)-1; basis = {}
    for code, bit in equations:
        row = int(code) | (int(bit) << k)
        while row & mask:
            pivot = ((row & mask) & -(row & mask)).bit_length()-1
            if pivot in basis:
                row ^= basis[pivot]
            else:
                basis[pivot] = row
                break
        else:
            if row:
                return None
    return [(row & mask, row >> k) for row in basis.values()]

def check_vector(contacts, incidence, codes, flips, k):
    states = 1 << k; n = len(incidence)
    residual = n-contacts.astype(np.int64); coefficients = np.zeros(states, dtype=np.int64)
    counts = np.zeros(n, dtype=np.int64)
    for v, edges in enumerate(incidence):
        basis = low_basis(((codes[e], bit ^ int(flips[e])) for e, bit in edges), k)
        if basis is None:
            continue
        rank = len(basis); counts[v] = states >> rank
        if rank > k-rank:
            indices = np.array(solutions(basis, k), dtype=np.int64)
            assert len(indices) == counts[v]
            residual[indices] -= 1
        else:
            chars = np.array([0], dtype=np.int64); signs = np.array([1], dtype=np.int64)
            for c, bit in basis:
                chars = np.r_[chars, chars ^ c]; signs = np.r_[signs, signs*(-1 if bit else 1)]
            coefficients[chars] += signs*counts[v]
    # Reverse butterfly order and transform the delivered residual, rather than
    # using the producer's coefficient-to-seed construction.
    for bit in range(k-1, -1, -1):
        span = 1 << bit; view = residual.reshape(-1, 2, span); left = view[:, 0, :].copy()
        view[:, 0, :] = left+view[:, 1, :]; view[:, 1, :] = left-view[:, 1, :]
    assert np.array_equal(residual, coefficients)
    return counts

def main():
    # The certificate test itself must reject a changed supported-route value.
    incidence = [[(0, 1)], [(0, 0)]]; codes = np.array([1]); flips = np.array([0])
    assert np.array_equal(check_vector(np.array([1, 1]), incidence, codes, flips, 1), [1, 1])
    rejected = False
    try:
        check_vector(np.array([2, 1]), incidence, codes, flips, 1)
    except AssertionError:
        rejected = True
    assert rejected
    primary = json.loads((ACTIVE/'inputs/CASE_REGISTRY.json').read_text(encoding='utf-8'))['cases']
    small = json.loads((ACTIVE/'inputs/SMALL_CASE_REGISTRY.json').read_text(encoding='utf-8'))
    development = json.loads((ACTIVE/'inputs/DEGREE3_CASE_REGISTRY.json').read_text(encoding='utf-8'))
    registry = [('primary', r) for r in primary] + [('small_unit', r) for r in small] + [('development', r) for r in development]
    assert len({r['id'] for _, r in registry}) == len(registry)
    checked = laws = trace_points = 0; group_counts = Counter()
    for group, row in registry:
        data = np.load(ACTIVE/row['input']); edges = data['edges']; n, m = row['people'], row['queries']
        result = json.loads((ACTIVE/'results/operational'/row['id']/'result.json').read_text(encoding='utf-8'))
        expected_records = 2*len(row.get('methods', ['independent', 'random', 'degree_greedy', 'fee_greedy', 'graph_aware']))*len(row.get('fee_scenarios', ['unit', 'fixed_hash_fee']))
        assert result['status'] == 'complete' and len(result['records']) == expected_records
        assert len({(v['seed'], v['fee_scenario'], v['method']) for v in result['records']}) == expected_records
        inc = [[] for _ in range(n)]; parents = list(range(n)); sizes = [1]*n; component_edges = [0]*n
        def find(v):
            while parents[v] != v:
                parents[v] = parents[parents[v]]; v = parents[v]
            return v
        for e, (u, v) in enumerate(edges.tolist()):
            inc[u].append((e, 1)); inc[v].append((e, 0)); a, b = find(u), find(v)
            if a != b:
                if sizes[a] < sizes[b]:
                    a, b = b, a
                parents[b] = a; sizes[a] += sizes[b]; component_edges[a] += component_edges[b]
            component_edges[a] += 1
        independent_cap = sum(min(sizes[v], component_edges[v]) for v in range(n) if parents[v] == v)
        degree = np.array(list(map(len, inc)), dtype=np.int64); states = 1 << m.bit_length(); assert np.all(degree > 0)
        references = list(result['records'])
        if 'original_case_id' in row:
            original_id = row['original_case_id']
            for candidate in [original_id, original_id+'__hash_baselines']:
                path = ACTIVE/'results/operational'/candidate/'result.json'
                if path.exists():
                    references += json.loads(path.read_text(encoding='utf-8'))['records']
        random_rows = {(v['seed'], v['fee_scenario']): v for v in references if v['method'] == 'random'}
        for rec in result['records']:
            fees = np.full(n, 2, dtype=np.int64) if rec['fee_scenario'] == 'unit' else data['fee_units']
            by_degree = Counter()
            for d, fee in zip(degree, fees):
                by_degree[int(d)] += int(fee)
            indfee = sum(F(w, 2)*(1-F(1, 1 << d)) for d, w in by_degree.items())
            lower = sum(F(w, 2)*(F(d, d+1) if d % 2 else F(d+1, d+2)) for d, w in by_degree.items())
            assert abs(float(lower)-rec['weighted_lower_bound']) < 1e-9
            assert abs(float(indfee-lower)-rec['prospective_fee_opportunity_upper']) < 1e-9
            if rec['method'] == 'independent':
                expected = sum(F(1)-F(1, 1 << int(d)) for d in degree)
                assert rec['hard_capacity'] == independent_cap
                assert abs(rec['expected_contacts']-float(expected)) < 1e-9
                assert abs(rec['expected_fee']-float(indfee)) < 1e-9
                for screen in rec['screen_decisions']:
                    assert screen['skip_search_certified'] == (indfee-lower <= F(screen['relative_tolerance'])*indfee)
            else:
                name = f"{rec['seed']}_{rec['fee_scenario']}_{rec['method']}.npz"
                with np.load(ACTIVE/'results/operational'/row['id']/name) as saved:
                    codes, flips, contacts = saved['codes'], saved['flips'], saved['contacts']
                    assert len(codes) == m == np.unique(codes).size and 0 < codes.min() <= codes.max() < states
                    assert contacts.shape == (states,) and np.all((flips == 0) | (flips == 1))
                    counts = check_vector(contacts, inc, codes, flips, m.bit_length())
                    assert np.array_equal(counts, saved['inactive_counts'])
                assert int(contacts.max()) == rec['hard_capacity']
                assert float(contacts.mean()) == rec['expected_contacts']
                assert (states*int(fees.sum())-int(counts@fees))/(2*states) == rec['expected_fee']
                assert dict(Counter(map(int, contacts))) == {int(k): v for k, v in rec['complete_support_contact_histogram'].items()}
                initial = random_rows[rec['seed'], rec['fee_scenario']]
                point = rec['trajectory'][0]
                assert point['proposals'] == 0 and point['hard_capacity'] == initial['hard_capacity']
                assert point['expected_contacts'] == initial['expected_contacts'] and point['expected_fee'] == initial['expected_fee']
                laws += 1
            times = [x['cumulative_end_to_end_seconds'] for x in rec['trajectory']]
            assert all(a <= b for a, b in zip(times, times[1:]))
            assert all(t >= 0 for t in rec['route_generation_seconds']) and len(rec['route_generation_seconds']) == 32
            trace_points += len(times); checked += 1; group_counts[group] += 1
        print(json.dumps({'case_checked': row['id'], 'resource_records': checked}), flush=True)
    report = {'passed': True, 'execution_case_directories': len(registry), 'primary_fixed_cases': len(primary), 'small_reference_graphs': len(small), 'records': checked, 'records_by_group': dict(group_counts), 'all_supported_route_contact_vectors_verified': laws, 'marginal_and_pair_moments_certified': True, 'vertex_inactivity_counts_and_weighted_means_verified': True, 'initial_trace_values_and_trace_timing_order_verified': trace_points, 'checker': 'low-pivot augmented equations; transform of delivered residual against independently reconstructed Fourier coefficients; no producer certificate or optimizer imported', 'negative_control_corruption_rejected': rejected}
    (BASE/'OPERATIONAL_RECORDS_INDEPENDENT_CHECK.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)

if __name__ == '__main__':
    main()
