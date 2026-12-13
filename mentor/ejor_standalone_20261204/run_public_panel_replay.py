"""Raw-rank audit and full fixed-panel/weight replay for the preselected new laws."""
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict, Counter
import hashlib, json, os
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import numpy as np
import pyarrow.parquet as pq
from panel_design import compositions, states, full_lift

BASE = Path(__file__).resolve().parent


def write(path, value):
    temp = path.with_suffix(path.suffix + '.tmp'); temp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8'); os.replace(temp, path)


def select_law(m, r, fee='unit', limit='common'):
    rows = [json.loads(p.read_text(encoding='utf-8')) for p in (BASE / 'results/panel_frontiers').glob(f'm{m:02d}_r{r}_{fee}_{limit}_b*.json')]
    rows = [row for row in rows if row['status'] == 'optimal']
    assert rows
    return min(rows, key=lambda row: (F(row['value']), row['capacity_budget'], row['case']))


def main():
    assert json.loads((BASE / 'results/PANEL_FRONTIER_SUMMARY.json').read_text(encoding='utf-8'))['passed']
    ranks = pq.read_table(BASE / 'data/taste/rankings.parquet').to_pylist()
    assets = {int(r['asset_id']): r for r in pq.read_table(BASE / 'data/taste/assets.parquet').to_pylist()}
    prompts = {int(r['prompt_id']): r for r in pq.read_table(BASE / 'data/taste/prompts.parquet').to_pylist()}
    tasks = json.loads((BASE / 'inputs/TASTE_VALID_TASKS.json').read_text(encoding='utf-8'))
    models = sorted({r['model'] for r in assets.values()}); raw = defaultdict(list)
    for row in ranks:
        raw[row['track'], row['dimension'], int(row['prompt_id']), int(row['eval_round_stage_id'])].append(row)
    valid_keys = set(); grouped = defaultdict(list)
    for task in tasks:
        key = (task['track'], task['dimension'], task['prompt_id'], task['session']); rows = raw[key]
        assert len(rows) == 20 and len(task['people']) == 5 and len(task['assets']) == 4
        matrix = np.zeros((5, 4), dtype=np.int64)
        for row in rows:
            matrix[task['people'].index(row['evaluator_id']), models.index(assets[row['asset_id']]['model'])] = 4 - row['rank']
        assert matrix.tolist() == task['borda3'] and all(sorted(row) == [0, 1, 2, 3] for row in matrix)
        assert sorted({row['asset_id'] for row in rows}) == task['assets']
        grouped[task['canonical']].append(task); valid_keys.add(key)
    excluded = [key for key in raw if key not in valid_keys]
    assert len(tasks) == 719 and {key[2] for key in excluded} == {213, 217}
    complete = {track: [sorted(ts, key=lambda t: t['dimension']) for ts in grouped.values()
                         if ts[0]['track'] == track and len(ts) == m] for track, m in [('aesthetics', 5), ('descriptions', 4)]}
    for track, briefs in complete.items():
        assert len(briefs) == (79 if track == 'aesthetics' else 80)
        for brief in briefs:
            assert len({prompts[t['prompt_id']]['prompt_text'] for t in brief}) == 1
            assert all(t['assets'] == brief[0]['assets'] and t['people'] == brief[0]['people'] for t in brief)
    audit = {'passed': True, 'raw_rank_rows': len(ranks), 'valid_criterion_tasks': 719, 'ranking_bundles': 3595,
             'excluded_prompt_ids': [213, 217], 'complete_matched_panels': {k: len(v) for k, v in complete.items()},
             'group_join': 'exact asset set and exact prompt text; criterion-specific released prompt IDs',
             'cohorts': {track: complete[track][0][0]['people'] for track in complete},
             'source_query': 'one released four-model ranking bundle, originally derived from six pair comparisons'}
    write(BASE / 'results/TASTE_RAW_AUDIT.json', audit)
    old_path = BASE / 'inputs/reference/query_budget/ALL_BRIEF_WEIGHT_BUDGET_RESULTS.json'
    old = json.loads(old_path.read_text(encoding='utf-8')); lookup = {(r['canonical'], r['weight_id'], r['r'], r['method']): r for r in old}
    assert len(old) == 84090
    records = []; checks = []; laws = {}
    for track, briefs in complete.items():
        m = len(briefs[0]); nums = list(compositions(4, m)); den = [4] * len(nums)
        if m == 5:
            nums.append((1,) * 5); den.append(5)
        nums = np.array(nums, dtype=np.int64); den = np.array(den, dtype=np.int64)
        assert len(nums) == (71 if m == 5 else 35)
        for r in range(1, 6):
            law = select_law(m, r); laws[f'm{m}_r{r}'] = law['case']; routes, exact_ps = full_lift(law)
            ps = np.array(list(map(float, exact_ps))); action_list = states(5, m, r)[0]
            incidence = np.array([[int(v in a) for v in range(5)] for a in action_list], dtype=np.int64)
            for brief in briefs:
                values = np.array([task['borda3'] for task in brief], dtype=np.int64)
                action_scores = np.einsum('kv,tvd->tkd', incidence, values)
                observations = action_scores[np.arange(m)[None, :], routes]
                sample = np.einsum('ntd,wt->nwd', observations, nums, optimize=True)
                full = nums @ values.sum(1); fullmax = full.max(1); chosen = np.argmax(sample, axis=2)
                selected = full[np.arange(len(nums))[None, :], chosen]
                regret = (fullmax[None, :] - selected) / (15 * den[None, :])
                is_best = selected == fullmax[None, :]
                centered = values / 3 - values.mean(1)[:, None, :] / 3
                local_cov = np.einsum('tvd,tve->tde', centered, centered) / 5 * F(5-r, 4*r)
                local_cov = np.asarray(local_cov, dtype=float)
                risk = np.einsum('wt,td->w', (nums / den[:, None]) ** 2, np.diagonal(local_cov, axis1=1, axis2=2)) / 4
                flat = observations.reshape(len(routes), -1) / (3 * r)
                mu = values.mean(1).reshape(-1) / 3
                actual_mu = ps @ flat; actual_cov = (flat.T * ps) @ flat - np.outer(actual_mu, actual_mu)
                expected_cov = np.zeros_like(actual_cov)
                for t in range(m):
                    expected_cov[t*4:(t+1)*4, t*4:(t+1)*4] = local_cov[t]
                err = max(float(abs(actual_mu - mu).max()), float(abs(actual_cov - expected_cov).max()))
                assert err < 5e-12, (track, r, brief[0]['canonical'], err)
                checks.append(err)
                for wi in range(len(nums)):
                    independent = lookup[brief[0]['canonical'], wi, r, 'independent']
                    assert abs(risk[wi] - independent['linear_score_mse']) < 5e-12
                    records.append({'track': track, 'canonical': brief[0]['canonical'], 'weight_id': wi, 'r': r,
                                    'query_budget': m*r, 'method': 'identity_count_lp', 'law': law['case'],
                                    'expected_regret': float(ps @ regret[:, wi]), 'probability_full_panel_optimal': float(ps @ is_best[:, wi]),
                                    'linear_score_mse': float(risk[wi]), 'expected_active': law['expected_active'], 'hard_capacity': law['hard_capacity']})
            print(json.dumps({'track': track, 'r': r, 'new_outcome_rows': len(records), 'exact_lift_routes': len(routes)}), flush=True)
    assert len(records) == 42045
    write(BASE / 'results/PUBLIC_PANEL_OUTCOMES.json', records)
    summary = []
    for track in complete:
        for r in range(1, 6):
            new = [row for row in records if row['track'] == track and row['r'] == r]
            for method, rr in [('identity_count_lp', new)]:
                delta = [row['expected_regret'] - lookup[row['canonical'], row['weight_id'], r, 'independent']['expected_regret'] for row in rr]
                summary.append({'track': track, 'r': r, 'method': method, 'panels': len(complete[track]), 'weights': 71 if track == 'aesthetics' else 35,
                                'mean_regret': float(np.mean([row['expected_regret'] for row in rr])),
                                'mean_score_mse': float(np.mean([row['linear_score_mse'] for row in rr])),
                                'regret_lower_equal_higher': [sum(d < -1e-12 for d in delta), sum(abs(d) <= 1e-12 for d in delta), sum(d > 1e-12 for d in delta)]})
    sessions = []
    for track in complete:
        ts = [t for t in tasks if t['track'] == track]
        for m in [5, 10, 32]:
            for order in ['dimension', '20261204', '20261205']:
                ordered = sorted(ts, key=lambda t: (t['dimension'], t['prompt_id'], t['session'])) if order == 'dimension' else sorted(ts, key=lambda t: hashlib.sha256((order+':'+t['canonical']+':'+t['dimension']).encode()).hexdigest())
                full_sessions, tail = divmod(len(ordered), m)
                for fee in ['unit', 'forward', 'reverse']:
                    for limits in ['unrestricted', 'common', 'identity']:
                        law = select_law(m, 1, fee, limits)
                        ind = F(law['independent_expected_active']); mean = F(law['expected_active'])
                        tail_mean = 5 * (1 - F(4, 5) ** tail) if tail else F(0)
                        sessions.append({'track': track, 'm': m, 'order': order, 'fee_id': fee, 'limit_id': limits,
                                         'full_sessions': full_sessions, 'tail_tasks': tail, 'ranking_queries': len(ordered),
                                         'independent_session_activations': str(full_sessions * ind + tail_mean),
                                         'lp_session_activations': str(full_sessions * mean + tail_mean),
                                         'full_session_capacity': law['hard_capacity'], 'tail_capacity': min(tail, 5),
                                         'tail_policy': 'same independent reference in both methods; unrestricted tail limit',
                                         'task_order_sha256': hashlib.sha256(json.dumps([t['prompt_id'] for t in ordered]).encode()).hexdigest()})
    write(BASE / 'results/TASTE_SESSION_REPLAY.json', sessions)
    write(BASE / 'results/PUBLIC_PANEL_REPLAY_CHECK.json', {'passed': True, 'new_outcomes': len(records), 'old_comparison_outcomes': len(old),
          'full_covariance_checks': len(checks), 'maximum_covariance_error': max(checks), 'representative_laws_fixed_before_scores': laws,
          'all_panels_weights_and_query_budgets_retained': True, 'session_scenarios': len(sessions), 'summary': summary,
          'old_outcome_source_sha256': hashlib.sha256(old_path.read_bytes()).hexdigest(), 'formal_performance_timing': False})


if __name__ == '__main__':
    main()
