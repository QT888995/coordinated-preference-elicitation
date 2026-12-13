"""Independently audit frozen R12 votes/laws and make T2 training copies."""
from collections import defaultdict
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--orthogonal', action='store_true')
    args = parser.parse_args()
    stage = 'T3' if args.orthogonal else 'T2'
    protocol = BASE / f'{stage}_TRAINING_PROTOCOL.md'
    registration = protocol.with_suffix('.registered.json')
    protocol_sha = digest(protocol)
    if not registration.exists():
        registration.write_text(json.dumps({'registered_utc': datetime.now(timezone.utc).isoformat(), 'sha256': protocol_sha}), encoding='utf-8')
    assert json.loads(registration.read_text())['sha256'] == protocol_sha
    frozen = json.loads((ROOT / 'round12/TRAINING_INTERFACE_MANIFEST.json').read_text())
    for path, sha in frozen['files'].items():
        assert digest(ROOT / path) == sha, path
    source = {}
    with (BASE / 'data/multipref_pairs.jsonl').open(encoding='utf-8') as stream:
        for item in map(json.loads, stream):
            source[item['id']] = {role: dict(zip(item['annotators_by_role'][role], item['votes_by_role'][role]))
                                  for role in ['expert', 'normal']}
    tokens = [json.loads(line) for line in (BASE / 'tokens/train.jsonl').open(encoding='utf-8')]
    token_ids = {r['id'] for r in tokens}
    contract_path = ROOT / 'round12' / ('OA_TARGET_INTERFACE.json' if args.orthogonal else 'TARGET_INTERFACE.json')
    contract = json.loads(contract_path.read_text())
    for path, sha in contract['files'].items():
        assert digest(ROOT / path) == sha
    matched_methods = contract.get('matched_methods', [])
    design = json.loads((ROOT / 'round12/results/training_designs.json').read_text())
    batches = json.loads((ROOT / 'round12/results/training_batches.json').read_text())['batches']
    case_map = {c['case_id']: c for c in design['cases']}
    with np.load(ROOT / 'round12/results/training_laws.npz') as archive:
        laws = {k: archive[k] for k in archive.files}
    oa = None
    if args.orthogonal:
        experiment_path = ROOT / 'round12/results/orthogonal_route_experiment.json'
        assert digest(experiment_path) == contract['laws_sha256']
        experiment = json.loads(experiment_path.read_text())
        assert not experiment['labels_gradients_test_used']
        oa = {(c['batch_id'], c['group']): c for c in experiment['cases'] if c['size'] == 8}
    max_cov_error = 0.
    with np.load(ROOT / 'round12/results/training_laws.npz') as archive:
        for case in design['cases']:
            key = case['case_id']
            signs, contacts = archive[key+'__signs'], archive[key+'__contacts']
            actual = np.array([len({pair[int(a > 0)] for pair, a in zip(case['pairs'], row)}) for row in signs])
            assert np.array_equal(contacts, actual)
            for method in matched_methods:
                p = archive[key+'__p__'+method]
                assert p.min() >= -1e-10 and abs(p.sum()-1) < 1e-8 and np.max(abs(p @ signs)) < 1e-8
                assert max(contacts[p > 1e-10]) <= case['cap']
                for c, mass in case['resource_histogram'].items():
                    assert abs(p[contacts == int(c)].sum()-mass) < 1e-8
                if method == 'covariance_preserving':
                    error = float(np.max(abs(signs.T @ (p[:, None]*signs) - np.eye(case['m']))))
                    assert error < 1e-8
                    max_cov_error = max(max_cov_error, error)
    out = BASE / 'designs'
    out.mkdir(exist_ok=True)
    checked, matches, runs = 0, {}, []
    common_order = None
    for run in contract['runs']:
        original = ROOT / run['path']
        item = json.loads(original.read_text(encoding='utf-8'))
        assert len(item['order']) == len(set(item['order'])) == len(item['targets']) == 1024
        assert set(item['order']) == token_ids
        assert common_order is None or item['order'] == common_order
        assert item['order'] == [cid for b in batches for cid in b['ids']]
        common_order = item['order']
        expected = {}
        for bi, batch in enumerate(batches):
            for gi, group in enumerate(['expert', 'normal']):
                key = batch['batch_id']+'_'+group
                case = case_map[key]
                pairs = case['pairs']
                if args.orthogonal:
                    law = next(l for l in oa[batch['batch_id'], group]['laws']
                               if l['method'] == item['method'] and l['seed'] == (None if item['method'] == 'canonical_characters' else item['seed']))
                    count = 1 << len(pairs).bit_length()
                    signs = np.array([[s*(-1)**((c & r).bit_count() % 2) for c, s in zip(law['codes'], law['signs'])]
                                      for r in range(count)], dtype=np.int32)
                    assert np.all(signs.sum(0) == 0) and np.array_equal(signs.T @ signs, count*np.eye(len(pairs), dtype=np.int32))
                    costs = [len({p[int(a > 0)] for p, a in zip(pairs, row)}) for row in signs]
                    assert costs == law['route_contacts']
                    selected = signs[int(np.random.default_rng(np.random.SeedSequence([item['seed'], bi, gi, 11])).integers(count))]
                elif item['method'] == 'full_votes_reference':
                    selected = None
                else:
                    signs = laws[key+'__signs']
                    u = np.random.default_rng(np.random.SeedSequence([item['seed'], bi, gi])).random(2)
                    if item['method'] == 'independent_one_per_role':
                        index = min(int(u[1]*(1 << len(pairs))), (1 << len(pairs))-1)
                        selected = np.where((index >> np.arange(len(pairs)-1, -1, -1)) & 1, 1., -1.)
                    else:
                        histogram = {int(c): mass for c, mass in case['resource_histogram'].items()}
                        cs = sorted(histogram)
                        c = cs[min(int(np.searchsorted(np.cumsum([histogram[c] for c in cs]), u[0])), len(cs)-1)]
                        ix = np.flatnonzero(laws[key+'__contacts'] == c)
                        mass = laws[key+'__p__'+item['method']][ix]
                        chosen = min(int(np.searchsorted(np.cumsum(mass/mass.sum()), u[1])), len(ix)-1)
                        selected = signs[ix[chosen]]
                expected[batch['batch_id'], group] = [set(pair) if selected is None else {pair[int(a > 0)]}
                                                     for pair, a in zip(pairs, np.zeros(len(pairs)) if selected is None else selected)]
        votes = [json.loads(line) for line in original.with_suffix('.votes.jsonl').open(encoding='utf-8')]
        active, all_ids = defaultdict(set), set()
        for position, (cid, target, record) in enumerate(zip(item['order'], item['targets'], votes)):
            assert cid == record['id'] and len(record['observed']) == (4 if item['method'] == 'full_votes_reference' else 2)
            assert record['batch_id'] == batches[position//8]['batch_id'] and record['batch_position'] == position % 8
            assert all(sum(v['group'] == g for v in record['observed']) == (2 if item['method'] == 'full_votes_reference' else 1)
                       for g in ['expert', 'normal'])
            assert abs(target - np.mean([v['value'] for v in record['observed']])) < 1e-12
            for g in ['expert', 'normal']:
                assert {v['person'] for v in record['observed'] if v['group'] == g} == expected[record['batch_id'], g][position % 8], (item['method'], item['seed'], record['batch_id'], g, position % 8)
            for obs in record['observed']:
                assert source[cid][obs['group']][obs['person']] == obs['value']
                active[record['batch_id'], obs['group']].add(obs['person'])
                all_ids.add(obs['person']); checked += 1
        assert len(votes) == 1024 and len(all_ids) == item['resources']['different_IDs']
        assert sum(map(len, active.values())) == item['resources']['sum_contact_events']
        if item['method'] in matched_methods:
            assert item['seed'] not in matches or matches[item['seed']] == item['resources']['per_batch']
            matches[item['seed']] = item['resources']['per_batch']
        item['source_protocol_sha256'] = item['protocol_sha256']
        item['protocol_sha256'] = protocol_sha
        item['token_manifest_sha256'] = digest(BASE / 'tokens/manifest.json')
        item['source_target_sha256'] = digest(original)
        item['source_target_path'] = str(original)
        if args.orthogonal:
            item['training_protocol_file'] = 'T3_TRAINING_PROTOCOL.md'
            item['audit_file'] = 'T3_PRETRAIN_AUDIT.json'
        destination = out / original.name
        if destination.exists():
            assert json.loads(destination.read_text()) == item
        else:
            destination.write_text(json.dumps(item, indent=2), encoding='utf-8')
        runs.append({'method': item['method'], 'seed': item['seed'], 'path': str(destination),
                     'sha256': digest(destination), 'labels': item['resources']['labels'],
                     'contact_events': item['resources']['sum_contact_events']})
    assert len(runs) == (6 if args.orthogonal else 12) and len(matches) == (0 if args.orthogonal else 2)
    result = {'passed': True, 'checked_real_source_votes': checked, 'runs': runs,
              'max_identity_covariance_error': max_cov_error, 'matched_seed_count': len(matches),
              'source_manifest_sha256': digest(ROOT / 'round12/TRAINING_INTERFACE_MANIFEST.json'),
              'protocol_sha256': protocol_sha,
              'scope': 'Independent parent replay against original-order raw training vote map; no confirmation labels read.'}
    (BASE / f'{stage}_PRETRAIN_AUDIT.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'runs'}, indent=2))

if __name__ == '__main__':
    main()
