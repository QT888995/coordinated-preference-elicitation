"""One frozen wave1 comparison; never access wave2 vote values."""
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
import numpy as np
from scipy.special import expit
from calibrate_development import BASE, digest

PAIRS = [('covariance_preserving', method) for method in
         ['uniform_resource_projection', 'minimum_squared_load', 'minimum_squared_gradient_load', 'independent_one_per_role']]
PAIRS += [('graph_aware_characters', method) for method in
          ['random_characters', 'canonical_characters', 'independent_one_per_role']]

def proper_scores(z, mu):
    p = expit(z)
    return np.logaddexp(0., z)-mu*z, p*p-2*mu*p+mu

def calibrated(score, coefficient):
    x = (score-coefficient['center'])/coefficient['scale'] if coefficient['scale'] > 1e-10 else np.zeros_like(score)
    return coefficient['intercept']+coefficient['slope']*x

def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

def main():
    freeze_path = BASE / 'MODEL_FREEZE.json'
    freeze = json.loads(freeze_path.read_text())
    freeze_sha = digest(freeze_path)
    for relative, sha in freeze['files_sha256'].items():
        assert digest(BASE / relative) == sha, relative
    for name, record in freeze['models'].items():
        assert digest(BASE / record['adapter_path'] / 'adapter_model.safetensors') == record['adapter_sha256']
    assert len(freeze['models']) == 22 and len(PAIRS) == 7
    # Analytic random-tie score equals averaging the two possible broken ties.
    z = np.array([-2., 0., 2.]); mu = np.array([0., .5, 1.])
    ce, brier = proper_scores(z, mu)
    p = expit(z)
    assert np.allclose(brier, mu*(1-p)**2+(1-mu)*p*p)
    assert np.allclose(ce, mu*np.logaddexp(0., -z)+(1-mu)*np.logaddexp(0., z))
    items = [json.loads(line) for line in (BASE / 'tokens/confirmation_wave1.jsonl').open(encoding='utf-8')]
    ids = [r['id'] for r in items]
    group_indices = defaultdict(list)
    for i, item in enumerate(items):
        group_indices[item['prompt_hash']].append(i)
    groups = [group_indices[k] for k in sorted(group_indices)]
    assert len(items) == 1025 and len(groups) == 1024
    prediction_dir = BASE / 'confirmation_predictions'
    predictions, prediction_hashes = {}, {}
    for name in ['base', *freeze['models']]:
        path = prediction_dir / (name+'.npz')
        receipt = json.loads(path.with_suffix('.json').read_text())
        assert receipt['model_freeze_sha256'] == freeze_sha and digest(path) == receipt['predictions_sha256']
        with np.load(path) as archive:
            assert int(archive['done']) == len(items) and archive['ids'].tolist() == ids
            assert str(archive['model_freeze_sha256']) == freeze_sha
            predictions[name] = {'logps': archive['logps'].astype(float), 'scores': archive['scores'].astype(float)}
        prediction_hashes[name] = {'npz': digest(path), 'receipt': digest(path.with_suffix('.json'))}
    prediction_freeze_path = BASE / 'PREDICTION_FREEZE.json'
    prediction_freeze = {'model_freeze_sha256': freeze_sha, 'predictions': prediction_hashes,
                         'scope': 'All23 complete predictions locked before wave1 comparison.'}
    if prediction_freeze_path.exists():
        assert json.loads(prediction_freeze_path.read_text()) == prediction_freeze
    else:
        prediction_freeze_path.write_text(json.dumps(prediction_freeze, indent=2), encoding='utf-8')
    out = BASE / 'confirmation_results'
    out.mkdir(exist_ok=True)
    if (out / 'result.json').exists():
        assert json.loads((out / 'result.json').read_text())['model_freeze_sha256'] == freeze_sha
        print(json.dumps({'already_evaluated': True})); return
    label_path = BASE / 'data/sealed/wave1.jsonl'
    assert digest(label_path) == freeze['sealed_wave1_sha256']
    first = {'model_freeze_sha256': freeze_sha, 'prediction_freeze_sha256': digest(prediction_freeze_path),
             'evaluator_sha256': digest(BASE / 'evaluate_confirmation.py'),
             'wave1_label_sha256': freeze['sealed_wave1_sha256']}
    first_path = out / 'FIRST_EVALUATION.json'
    if first_path.exists():
        previous = json.loads(first_path.read_text())
        assert all(previous[k] == v for k, v in first.items())
    else:
        first_path.write_text(json.dumps({'first_comparison_utc': datetime.now(timezone.utc).isoformat(), **first}, indent=2), encoding='utf-8')
    # This is the first outcome-analysis read. No wave2 path is opened here.
    labels = {}
    with label_path.open(encoding='utf-8') as stream:
        for record in map(json.loads, stream):
            values = record['raw_strengths']
            assert record['id'] not in labels and values and all(isinstance(v, int) and -3 <= v <= 3 for v in values)
            labels[record['id']] = np.array(values)
    assert set(labels) == set(ids)
    strengths = [labels[key] for key in ids]
    target = np.array([np.mean(np.where(v < 0, 1., np.where(v == 0, .5, 0.))) for v in strengths])
    raw_counts = Counter(int(v) for values in strengths for v in values)
    score_map = {}
    base = predictions['base']['logps']
    lengths = np.array([[len(v)-r['prefix_length'] for v in r['input_ids']] for r in items])
    assert lengths.min() > 0
    for name, score in {'constant': np.zeros(len(items)), 'base_lm_sum': base[:, 0]-base[:, 1],
                        'base_lm_mean': base[:, 0]/lengths[:, 0]-base[:, 1]/lengths[:, 1]}.items():
        score_map[name] = {'method': name, 'seed': 0, 'calibrated': 1,
                           'z': calibrated(score, freeze['baseline_calibration'][name]),
                           'train_labels': 0, 'contacts': 0, 'different_IDs': 0, 'selected_step': 0}
    for name, record in freeze['models'].items():
        for calibration in [0, 1]:
            z = predictions[name]['scores']
            if calibration:
                z = calibrated(z, record['calibration'])
            score_map[f'{name}_cal{calibration}'] = {'method': record['method'], 'seed': record['seed'],
                'calibrated': calibration, 'z': z, 'train_labels': record['resources']['labels'],
                'contacts': record['resources']['sum_contact_events'], 'different_IDs': record['resources']['different_IDs'],
                'selected_step': record['selected_step']}
    loss, individual, by_method = {}, [], defaultdict(list)
    for name, record in score_map.items():
        ce, brier = proper_scores(record['z'], target)
        prompt_ce = np.array([ce[ix].mean() for ix in groups])
        prompt_brier = np.array([brier[ix].mean() for ix in groups])
        assert np.isfinite(prompt_ce).all() and np.isfinite(prompt_brier).all()
        loss[name] = (prompt_ce, prompt_brier)
        row = {'method': record['method'], 'seed': record['seed'], 'calibrated': record['calibrated'],
               'train_labels': record['train_labels'], 'development_labels': 1024,
               'contacts': record['contacts'], 'different_IDs': record['different_IDs'],
               'selected_step': record['selected_step'], 'soft_ce': float(prompt_ce.mean()),
               'expected_binary_brier': float(prompt_brier.mean())}
        individual.append(row)
        by_method[record['method'], record['calibrated']].append(name)
    aggregate, method_loss = [], {}
    for (method, calibration), names in by_method.items():
        values = [r for r in individual if r['method'] == method and r['calibrated'] == calibration]
        row = {'method': method, 'calibrated': calibration, 'seeds': len(names)}
        row.update({key: float(np.mean([v[key] for v in values])) for key in
                    ['train_labels', 'development_labels', 'contacts', 'different_IDs', 'selected_step', 'soft_ce', 'expected_binary_brier']})
        aggregate.append(row)
        method_loss[method, calibration] = tuple(np.mean([loss[name][i] for name in names], axis=0) for i in [0, 1])
    delta_ce = np.column_stack([method_loss[b, 1][0]-method_loss[c, 1][0] for c, b in PAIRS])
    delta_brier = np.column_stack([method_loss[b, 1][1]-method_loss[c, 1][1] for c, b in PAIRS])
    rng = np.random.default_rng(20261203)
    boot_ce, boot_brier = np.empty((10000, 7)), np.empty((10000, 7))
    for start in range(0, 10000, 200):
        ix = rng.integers(len(groups), size=(200, len(groups)))
        boot_ce[start:start+200] = delta_ce[ix].mean(axis=1)
        boot_brier[start:start+200] = delta_brier[ix].mean(axis=1)
    comparisons = []
    for j, (candidate, baseline) in enumerate(PAIRS):
        lower, upper = np.quantile(boot_ce[:, j], [.05/(2*7), 1-.05/(2*7)])
        low_b, high_b = np.quantile(boot_brier[:, j], [.025, .975])
        comparisons.append({'comparison': candidate+' vs '+baseline, 'ce_improvement': float(delta_ce[:, j].mean()),
                            'simultaneous_ce_ci_low': float(lower), 'simultaneous_ce_ci_high': float(upper),
                            'brier_improvement': float(delta_brier[:, j].mean()),
                            'descriptive_brier_ci_low': float(low_b), 'descriptive_brier_ci_high': float(high_b)})
    write_csv(out / 'individual_scores.csv', individual)
    write_csv(out / 'aggregate_scores.csv', aggregate)
    write_csv(out / 'paired_comparisons.csv', comparisons)
    np.savez_compressed(out / 'prompt_losses.npz', names=np.array(list(loss)),
                        ce=np.array([loss[k][0] for k in loss]), brier=np.array([loss[k][1] for k in loss]),
                        prompt_hashes=np.array(sorted(group_indices)), targets=target, ids=np.array(ids))
    profile = {'prompts': len(groups), 'pairs': len(items), 'raw_votes': sum(map(len, strengths)),
               'strength_counts': dict(sorted(raw_counts.items())),
               'tie_fraction': float(raw_counts[0]/sum(raw_counts.values())),
               'votes_per_pair_min': min(map(len, strengths)), 'votes_per_pair_median': float(np.median(list(map(len, strengths)))),
               'votes_per_pair_max': max(map(len, strengths)),
               'mean_direction_target': float(target.mean()),
               'scope': 'Fixed full-input length-eligible wave1 subset; no cross-prompt person IDs.'}
    (out / 'sample_profile.json').write_text(json.dumps(profile, indent=2), encoding='utf-8')
    result = {'completed_utc': datetime.now(timezone.utc).isoformat(), 'model_freeze_sha256': freeze_sha,
              'prediction_freeze_sha256': digest(prediction_freeze_path), 'sample': profile,
              'comparisons': comparisons, 'aggregate_scores': aggregate,
              'files_sha256': {p.name: digest(p) for p in out.iterdir() if p.is_file() and p.name != 'result.json'},
              'wave2_evaluated': False,
              'inference_scope': 'Prompt bootstrap conditional on the22 frozen fits and observed vote panels; two seeds do not estimate the full training-randomness distribution.'}
    (out / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'sample': profile, 'comparisons': comparisons, 'wave2_evaluated': False}, indent=2))

if __name__ == '__main__':
    main()
