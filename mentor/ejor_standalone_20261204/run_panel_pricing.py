"""Exact staffing and quotation scenarios on lawful native-panel count designs."""
from pathlib import Path
from fractions import Fraction as F
from math import ceil
from itertools import combinations
import hashlib, json, os
from panel_design import optimize
from run_panel_frontiers import FEES

BASE = Path(__file__).resolve().parent
ALPHAS = list(map(F, ['0', '1/100', '1/20', '1/4', '1/2', '3/4', '1']))
PREMIUMS = list(map(F, ['0', '1/4', '1', '2', '5']))
INTERVALS = [(F(0), F(1, 4)), (F(1, 4), F(1)), (F(1), F(5)), (F(0), F(5))]


def write(path, value):
    temp = path.with_suffix(path.suffix + '.tmp'); temp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8'); os.replace(temp, path)


def minimax_catalog(policies, lower, upper, rho):
    def cost(row, premium):
        return F(row['expected_fee']) + premium * F(row['expected_overflow']) + rho * row['reserve']
    best = [min(cost(row, price) for row in policies) for price in [lower, upper]]
    regret = [[cost(row, price) - value for price, value in zip([lower, upper], best)] for row in policies]
    options = [(max(d), [(j, F(1))]) for j, d in enumerate(regret)]
    for i, j in combinations(range(len(policies)), 2):
        a, b = regret[i]; c, d = regret[j]; denominator = (a - b) - (c - d)
        if denominator:
            x = (d - c) / denominator
            if 0 <= x <= 1:
                options.append((max(x * a + (1 - x) * c, x * b + (1 - x) * d), [(i, x), (j, 1 - x)]))
    value, mix = min(options, key=lambda z: (z[0], z[1])); mix = [(j, x) for j, x in mix if x]
    assert sum(x for j, x in mix) == 1
    return {'worst_regret': str(value), 'policy_mixture': [{'case': policies[j]['case'], 'probability': str(x)} for j, x in mix],
            'expected_reserve': str(sum(x * policies[j]['reserve'] for j, x in mix)),
            'hard_capacity': max(policies[j]['hard_capacity'] for j, x in mix),
            'expected_fee': str(sum(x * F(policies[j]['expected_fee']) for j, x in mix)),
            'expected_overflow': str(sum(x * F(policies[j]['expected_overflow']) for j, x in mix)),
            'overflow_probability': str(sum(x * F(policies[j]['overflow_probability']) for j, x in mix)),
            'candidate_policies': len(policies), 'scope': 'finite lawful candidate catalog, before route sampling'}


def main():
    reg = json.loads((BASE / 'PRICING_SLA_ADDENDUM.registered.json').read_text(encoding='utf-8'))
    assert reg['sha256'] == hashlib.sha256((BASE / 'PRICING_SLA_ADDENDUM.md').read_bytes()).hexdigest()
    out = BASE / 'results/panel_pricing'; out.mkdir(exist_ok=True)
    rows = []; decisions = []; uncertain = []
    for m, r in [(5, 2), (10, 1)]:
        l0 = ceil(F(m * r + 5 - r, 5))
        for fee_id in ['unit', 'forward']:
            fees = FEES[fee_id]
            for limit_id, limits in [('unrestricted', [m] * 5), ('identity', [l0, l0, m, m, m])]:
                for alpha in ALPHAS:
                    current = []
                    for b in range(1, 6):
                        for premium in PREMIUMS:
                            key = f'm{m}_r{r}_{fee_id}_{limit_id}_b{b}_a{str(alpha).replace("/", "-")}_l{str(premium).replace("/", "-")}'
                            path = out / (key + '.json')
                            if path.exists():
                                row = json.loads(path.read_text(encoding='utf-8'))
                            else:
                                row = optimize(5, m, r, fees, limits, 5, reserve=b, premium=premium, alpha=alpha)
                                row.update(case=key, fee_id=fee_id, limit_id=limit_id)
                                if row['status'] == 'optimal':
                                    hist = {int(a): F(p) for a, p in row['active_distribution'].items()}
                                    row['expected_overflow'] = str(sum(max(a - b, 0) * p for a, p in hist.items()))
                                    row['overflow_probability'] = str(sum(p for a, p in hist.items() if a > b))
                                    assert F(row['overflow_probability']) <= alpha
                                write(path, row)
                            rows.append(row)
                            if row['status'] == 'optimal':
                                current.append(row)
                    for rho in list(map(F, ['0', '1/4', '1'])):
                        for premium in PREMIUMS:
                            if current:
                                chosen = min(current, key=lambda row: (F(row['expected_fee']) + premium * F(row['expected_overflow']) + rho * row['reserve'], row['reserve'], row['case']))
                                decisions.append({'m': m, 'r': r, 'fee_id': fee_id, 'limit_id': limit_id, 'alpha': str(alpha),
                                                  'rho': str(rho), 'premium': str(premium), 'case': chosen['case'], 'reserve': chosen['reserve'],
                                                  'total_scenario_cost': str(F(chosen['expected_fee']) + premium * F(chosen['expected_overflow']) + rho * chosen['reserve']),
                                                  'hard_capacity': chosen['hard_capacity'], 'expected_active': chosen['expected_active'],
                                                  'overflow_probability': chosen['overflow_probability']})
                        for lower, upper in INTERVALS:
                            if current:
                                result = minimax_catalog(current, lower, upper, rho)
                                result.update(m=m, r=r, fee_id=fee_id, limit_id=limit_id, alpha=str(alpha), rho=str(rho), interval=[str(lower), str(upper)])
                                assert F(result['overflow_probability']) <= alpha
                                uncertain.append(result)
                    print(json.dumps({'pricing_family': [m, r, fee_id, limit_id, str(alpha)], 'rows': len(rows)}), flush=True)
    assert len(rows) == 1400
    write(BASE / 'results/PANEL_PRICING_SUMMARY.json', {'passed': True, 'cells': len(rows), 'optimal_cells': sum(row['status'] == 'optimal' for row in rows),
          'decision_rows': len(decisions), 'quote_interval_rows': len(uncertain), 'decisions': decisions, 'uncertain': uncertain,
          'original_strict_alphas_retained': True, 'scenario_cost_units': 'normal activation units, not measured prices', 'formal_performance_timing': False})


if __name__ == '__main__':
    main()
