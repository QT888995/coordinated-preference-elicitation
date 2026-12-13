"""Derive local manuscript summaries and CSVs from freshly computed panel results."""
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict
import json,csv,shutil
BASE=Path(__file__).resolve().parent

def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')

def main():
    receipt={}
    (BASE/'supplement_data').mkdir(exist_ok=True)
    rows = json.loads((BASE / 'results/PANEL_FRONTIER_SUMMARY.json').read_text(encoding='utf-8'))['rows']
    comparable = [r for r in rows if r['fee_exact'] is not None and r['symmetric_fee_exact'] is not None]
    gains = [r for r in comparable if F(r['fee_exact']) < F(r['symmetric_fee_exact'])]
    merged = defaultdict(list)
    for row in gains:
        merged[row['m'], row['r'], row['fee'], row['limits'], row['fee_exact'], row['symmetric_fee_exact']].append(row['B'])
    improvement = [{'m': key[0], 'r': key[1], 'fee': key[2], 'limits': key[3], 'B': budgets,
                    'lp_fee': key[4], 'symmetric_fee': key[5],
                    'relative_gain_percent': float(100 * (F(key[5]) - F(key[4])) / F(key[5]))}
                   for key, budgets in sorted(merged.items())]
    write(BASE / 'results/EJOR_EVIDENCE_SUMMARY.json', {'resource_cells': len(rows), 'optimal': sum(r['status'] == 'optimal' for r in rows),
          'infeasible': sum(r['status'] == 'infeasible' for r in rows), 'same_B_limits_contract_comparisons': len(comparable),
          'strict_improvement_cells': len(gains), 'tied_cells': len(comparable) - len(gains),
          'improvement_groups': improvement, 'source_files': receipt})
    for name in ['PANEL_FRONTIERS.csv']:
        shutil.copy2(BASE / 'results' / name, BASE / 'supplement_data' / name)
    for name in ['PUBLIC_PANEL_OUTCOMES', 'TASTE_SESSION_REPLAY']:
        data = json.loads((BASE / 'results' / (name + '.json')).read_text(encoding='utf-8'))
        with (BASE / 'supplement_data' / (name + '.csv')).open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=data[0]); writer.writeheader(); writer.writerows(data)
    print(json.dumps({'comparable_cells':len(comparable),'strict_cells':len(gains),'summary_recomputed':True}))

if __name__=='__main__':main()
