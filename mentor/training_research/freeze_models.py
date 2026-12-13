"""Freeze the complete preregistered model family before external label evaluation."""
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
from calibrate_development import BASE, digest

def main():
    out = BASE / 'MODEL_FREEZE.json'
    assert not out.exists(), 'Model family already frozen.'
    protocol = BASE / 'T4_CONFIRMATION_PROTOCOL.md'
    registration = protocol.with_suffix('.registered.json')
    sha = digest(protocol)
    if not registration.exists():
        registration.write_text(json.dumps({'registered_utc': datetime.now(timezone.utc).isoformat(), 'sha256': sha}), encoding='utf-8')
    assert json.loads(registration.read_text())['sha256'] == sha
    selfcheck = json.loads((BASE / 'confirmation_pipeline_selfcheck.json').read_text())
    assert selfcheck['passed'] and not selfcheck['real_confirmation_labels_read']
    assert selfcheck['evaluator_sha256'] == digest(BASE / 'evaluate_confirmation.py')
    calibration = json.loads((BASE / 'development_calibration.json').read_text())
    assert calibration['script_sha256'] == digest(BASE / 'calibrate_development.py')
    expected = {f'{method}_seed{seed}' for method in ['hard', 'soft'] for seed in [20261201, 20261202]}
    audits = {}
    approved_designs = {}
    for name in ['T2_PRETRAIN_AUDIT.json', 'T3_PRETRAIN_AUDIT.json']:
        audit = json.loads((BASE / name).read_text())
        assert audit['passed']
        for run in audit['runs']:
            assert digest(Path(run['path'])) == run['sha256']
            expected.add(f"{run['method']}_seed{run['seed']}")
            approved_designs[f"{run['method']}_seed{run['seed']}"] = run['sha256']
        audits[name] = digest(BASE / name)
    assert len(expected) == 22 and set(calibration['trained_model_sources']) == expected
    paths = {p.parent.name: p for p in (BASE / 'runs').glob('*/result.json')}
    assert set(paths) == expected
    development = [json.loads(line) for line in (BASE / 'tokens/development.jsonl').open(encoding='utf-8')]
    prompt_indices = defaultdict(list)
    for i, r in enumerate(development):
        prompt_indices[r['prompt_hash']].append(i)
    target = np.array([r['target_soft'] for r in development])
    manifest = json.loads((BASE.parents[1] / 'round11/inputs/training_manifest.json').read_text())
    models = {}
    for name, path in sorted(paths.items()):
        run = json.loads(path.read_text())
        assert run.get('design_manifest_sha256') == approved_designs.get(name)
        assert run['optimizer_steps'] == 128 and run['training_pairs'] == 1024 and run['beta'] == .1
        best = min(r['development_soft_ce'] for r in run['history'])
        step = min(r['step'] for r in run['history'] if r['development_soft_ce'] <= best+1e-10)
        assert step == run['selected_step']
        folder = BASE / run['selected_adapter_path']
        assert digest(folder / 'adapter_model.safetensors') == run['selected_adapter_sha256']
        assert calibration['trained_model_sources'][name]['result_sha256'] == digest(path)
        with np.load(folder / 'development_predictions.npz') as archive:
            assert archive['ids'].tolist() == [r['id'] for r in development]
            assert np.allclose(archive['targets'], target)
            z = archive['scores']
        ce = np.logaddexp(0., z)-target*z
        value = float(np.mean([ce[ix].mean() for ix in prompt_indices.values()]))
        assert abs(value-run['selected_metrics']['development_soft_ce']) < 1e-9
        if run['design'] is not None:
            resources = run['design']['resources']
        else:
            order = np.random.default_rng(run['seed']).permutation(1024)
            counts, ids = [], set()
            for start in range(0, 1024, 8):
                active = {p for i in order[start:start+8] for pair in manifest['rows'][int(i)]['pairs'].values() for p in pair}
                counts.append(len(active)); ids.update(active)
            resources = {'labels': 4096, 'sum_contact_events': sum(counts),
                         'peak_sum_role_contacts': max(counts), 'different_IDs': len(ids)}
        models[name] = {'method': run['method'], 'seed': run['seed'], 'selected_step': step,
                        'adapter_path': run['selected_adapter_path'], 'adapter_sha256': run['selected_adapter_sha256'],
                        'adapter_config_sha256': digest(folder / 'adapter_config.json'),
                        'result_sha256': digest(path), 'resources': resources,
                        'calibration': calibration['coefficients'][name]}
    source_files = ['T0_TRAINING_AND_CONFIRMATION.md', 'T0B_INPUT_ISOLATION.md',
                    'T1_BASELINE_PROTOCOL.md', 'T1C_CALIBRATION_PROTOCOL.md', 'T2_TRAINING_PROTOCOL.md',
                    'T3_TRAINING_PROTOCOL.md', 'T4_CONFIRMATION_PROTOCOL.md', 'requirements.lock.txt',
                    'tokens/manifest.json', 'tokens/train.jsonl', 'tokens/development.jsonl',
                    'tokens/confirmation_wave1.jsonl', 'tokens/confirmation_wave2.jsonl',
                    'data/sealed/manifest.json', 'features/reference_receipt.json', 'development_calibration.json',
                    'freeze_models.py', 'predict_confirmation.py', 'evaluate_confirmation.py',
                    'training_core.py', 'text_inputs.py', 'train_baseline.py', 'calibrate_development.py', 'run.ps1',
                    'prepare_resource_training.py', 'check_confirmation_pipeline.py', 'confirmation_pipeline_selfcheck.json']
    files = {p: digest(BASE / p) for p in source_files}
    sealed = json.loads((BASE / 'data/sealed/manifest.json').read_text())
    result = {'frozen_utc': datetime.now(timezone.utc).isoformat(), 'models': models,
              'baseline_calibration': {k: calibration['coefficients'][k] for k in ['constant', 'base_lm_sum', 'base_lm_mean']},
              'files_sha256': files, 'audits_sha256': audits, 'sealed_wave1_sha256': sealed['sha256']['1'],
              'sealed_wave2_sha256': sealed['sha256']['2'], 'confirmation_labels_used_for_comparison': False,
              'scope': 'All22 fixed runs and old-development calibration included. Wave1 prediction/evaluation only; wave2 reserved.'}
    out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'frozen_models': len(models), 'sha256': digest(out), 'labels_evaluated': False}, indent=2))

if __name__ == '__main__':
    main()
