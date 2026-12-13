"""Freeze old-development logistic calibration; never open confirmation labels."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

BASE = Path(__file__).resolve().parent

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def fit(score, target, weight):
    center = float(weight @ score)
    scale = float(np.sqrt(weight @ (score - center)**2))
    x = (score - center) / scale if scale > 1e-10 else np.zeros_like(score)
    def objective(b):
        z = b[0] + b[1]*x
        residual = weight * (expit(z) - target)
        return (float(weight @ (np.logaddexp(0., z) - target*z) + .0005*b[1]**2),
                np.array([residual.sum(), residual @ x + .001*b[1]]))
    result = minimize(objective, np.zeros(2), jac=True, method='L-BFGS-B',
                      options={'gtol': 1e-9, 'ftol': 1e-13, 'maxiter': 500})
    assert result.success and np.max(np.abs(objective(result.x)[1])) < 2e-6
    z = result.x[0] + result.x[1]*x
    p = expit(z)
    return {'center': center, 'scale': scale, 'intercept': float(result.x[0]),
            'slope': float(result.x[1]), 'development_soft_ce': float(weight @ (np.logaddexp(0., z) - target*z)),
            'development_expected_binary_brier': float(weight @ (p*p - 2*target*p + target))}

def main():
    out = BASE / 'development_calibration.json'
    assert not out.exists(), 'Calibration already frozen.'
    protocol = BASE / 'T1C_CALIBRATION_PROTOCOL.md'
    registration = protocol.with_suffix('.registered.json')
    sha = digest(protocol)
    if not registration.exists():
        registration.write_text(json.dumps({'registered_utc': datetime.now(timezone.utc).isoformat(), 'sha256': sha}), encoding='utf-8')
    assert json.loads(registration.read_text())['sha256'] == sha
    items = [json.loads(line) for line in (BASE / 'tokens/development.jsonl').open(encoding='utf-8')]
    target = np.array([r['target_soft'] for r in items])
    counts = Counter(r['prompt_hash'] for r in items)
    weight = np.array([1/(len(counts)*counts[r['prompt_hash']]) for r in items])
    assert np.isclose(weight.sum(), 1)
    with np.load(BASE / 'features/references.npz') as archive:
        assert archive['development_ids'].tolist() == [r['id'] for r in items]
        lp = archive['development_logps'].astype(float)
    lengths = np.array([[len(v) - r['prefix_length'] for v in r['input_ids']] for r in items])
    scores = {'constant': np.zeros(len(items)), 'base_lm_sum': lp[:, 0] - lp[:, 1],
              'base_lm_mean': lp[:, 0]/lengths[:, 0] - lp[:, 1]/lengths[:, 1]}
    sources = {}
    results = sorted((BASE / 'runs').glob('*/result.json'))
    assert len(results) >= 4 and {'hard', 'soft'} <= {json.loads(p.read_text())['method'] for p in results}
    for path in results:
        run = json.loads(path.read_text())
        selected = BASE / run['selected_adapter_path']
        assert digest(selected / 'adapter_model.safetensors') == run['selected_adapter_sha256']
        prediction = selected / 'development_predictions.npz'
        with np.load(prediction) as archive:
            assert archive['ids'].tolist() == [r['id'] for r in items]
            assert np.allclose(archive['targets'], target)
            scores[path.parent.name] = archive['scores'].astype(float)
        sources[path.parent.name] = {'result_sha256': digest(path), 'predictions_sha256': digest(prediction),
                                    'adapter_path': run['selected_adapter_path'],
                                    'adapter_sha256': run['selected_adapter_sha256'], 'step': run['selected_step']}
    coefficients = {name: fit(score, target, weight) for name, score in scores.items()}
    # Proper binary score agrees with averaging the three possible per-vote scores.
    p = np.array([.2, .4, .8]); y = np.array([0., .5, 1.])
    assert np.allclose(p*p - 2*y*p + y, y*(1-p)**2 + (1-y)*p*p)
    constant = fit(np.zeros(4), np.array([0., .5, 1., 1.]), np.full(4, .25))
    assert abs(expit(constant['intercept']) - .625) < 1e-6 and constant['slope'] == 0
    result = {'created_utc': datetime.now(timezone.utc).isoformat(), 'protocol_sha256': sha,
              'script_sha256': digest(Path(__file__)), 'token_manifest_sha256': digest(BASE / 'tokens/manifest.json'),
              'development_sha256': digest(BASE / 'tokens/development.jsonl'),
              'coefficients': coefficients, 'trained_model_sources': sources,
              'scope': 'Only old development labels used; in-sample diagnostics, no confirmation labels accessed.'}
    out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'models': len(coefficients), 'coefficients': coefficients}, indent=2))

if __name__ == '__main__':
    main()
