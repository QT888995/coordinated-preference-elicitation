"""Run the complete registered labeled-panel resource grid, retaining every cell."""
from pathlib import Path
from fractions import Fraction as F
from math import ceil
from collections import Counter
import hashlib, json, csv, os
from panel_design import optimize, symmetric_workload_baseline

BASE = Path(__file__).resolve().parent
FEES = {'unit': [F(1)] * 5, 'forward': list(map(F, ['1/2', '1', '1', '2', '4'])),
        'reverse': list(map(F, ['4', '2', '1', '1', '1/2']))}


def write(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8'); os.replace(temp, path)


def main():
    registration = json.loads((BASE / 'PROTOCOL.registered.json').read_text(encoding='utf-8'))
    assert registration['sha256'] == hashlib.sha256((BASE / 'PROTOCOL.md').read_bytes()).hexdigest()
    out = BASE / 'results/panel_frontiers'; out.mkdir(exist_ok=True)
    jobs = [(m, 1) for m in [4, 5, 6, 8, 10, 16, 32]] + [(m, 4) for m in [4, 5, 10, 32]]
    jobs += [(m, r) for m in [4, 5] for r in [2, 3]] + [(m, 5) for m in [4, 5, 10, 32]]
    rows = []
    for m, r in jobs:
        l0 = ceil(F(m * r + 5 - r, 5))
        profiles = {'unrestricted': [m] * 5, 'common': [l0] * 5, 'identity': [l0, l0, m, m, m]}
        for fee_id, fees in FEES.items():
            for limit_id, limits in profiles.items():
                for b in range(1, 6):
                    key = f'm{m:02d}_r{r}_{fee_id}_{limit_id}_b{b}'
                    path = out / (key + '.json')
                    if path.exists():
                        row = json.loads(path.read_text(encoding='utf-8'))
                    else:
                        row = optimize(5, m, r, fees, limits, b)
                        row.update(case=key, fee_id=fee_id, limit_id=limit_id)
                        row['independent_expected_fee'] = str(sum(fees) * (1 - F(5 - r, 5) ** m))
                        row['independent_expected_active'] = str(5 * (1 - F(5 - r, 5) ** m))
                        row['independent_hard_capacity'] = min(5, m * r)
                        row['independent_feasible'] = b >= min(5, m * r) and min(limits) >= m
                        if r in (1, 4):
                            row['reviewer_symmetric_baseline'] = symmetric_workload_baseline(5, m, r, fees, limits, b)
                            baseline = row['reviewer_symmetric_baseline']
                            if row['status'] == baseline['status'] == 'optimal':
                                assert F(row['value']) <= F(baseline['value'])
                        write(path, row)
                    rows.append(row)
        print(json.dumps({'completed_m_r': [m, r], 'cells': len(rows)}), flush=True)
    assert len(rows) == 855 and len({r['case'] for r in rows}) == 855
    improvements = [r for r in rows if r['status'] == 'optimal' and r.get('reviewer_symmetric_baseline', {}).get('status') == 'optimal'
                    and F(r['value']) < F(r['reviewer_symmetric_baseline']['value'])]
    frontier = [{'case': r['case'], 'm': r['m'], 'r': r['r'], 'fee': r['fee_id'], 'limits': r['limit_id'],
                 'B': r['capacity_budget'], 'status': r['status'], 'fee_exact': r.get('value'),
                 'mean_active_exact': r.get('expected_active'), 'hard_capacity': r.get('hard_capacity'),
                 'symmetric_fee_exact': r.get('reviewer_symmetric_baseline', {}).get('value'),
                 'independent_fee_exact': r['independent_expected_fee'], 'independent_feasible': r['independent_feasible']}
                for r in rows]
    with (BASE / 'results/PANEL_FRONTIERS.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=frontier[0]); writer.writeheader(); writer.writerows(frontier)
    report = {'passed': True, 'protocol_sha256': registration['sha256'], 'cells': len(rows),
              'statuses': dict(Counter(r['status'] for r in rows)), 'strict_identity_cost_improvements': len(improvements),
              'improvement_cases': [r['case'] for r in improvements], 'formal_performance_timing': False,
              'state_counts': {f'm{r["m"]}_r{r["r"]}': r['enumerated_states'] for r in rows}, 'rows': frontier}
    write(BASE / 'results/PANEL_FRONTIER_SUMMARY.json', report)
    print(json.dumps({key: value for key, value in report.items() if key not in ['rows', 'improvement_cases']}, indent=2))


if __name__ == '__main__':
    main()
