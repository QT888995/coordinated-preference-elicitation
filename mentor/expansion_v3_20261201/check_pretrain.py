"""Independent source-vote and original finite-field sampler audit before T7 fitting."""
from collections import defaultdict
from itertools import product
import hashlib,json
from pathlib import Path
import sys
import numpy as np

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
PREVIOUS=BASE.parent/'deeper_20261201'
sys.path.insert(0,str(PREVIOUS))
from median_routing import omissions,CODES


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    freeze=json.loads((BASE/'RECIPE_FREEZE.json').read_text(encoding='utf-8'))
    for rel,sha in freeze['files_sha256'].items():assert digest(BASE/rel)==sha,rel
    for rel,sha in freeze['original_sources_sha256'].items():assert digest(ROOT/rel)==sha,rel
    manifest=json.loads((ROOT/'round11/inputs/training_manifest.json').read_text(encoding='utf-8'))['rows']
    raw={r['id']:r for r in map(json.loads,(ROOT/'data/derived/multipref.jsonl').open(encoding='utf-8'))}
    structure={r['batch_id']:r for r in map(json.loads,(PREVIOUS/'median_routing_cases.jsonl').open(encoding='utf-8'))}
    levels={'B-is-clearly-better':0.,'B-is-slightly-better':.25,'Tie':.5,'A-is-slightly-better':.75,'A-is-clearly-better':1.}
    audit=json.loads((BASE/'T7_PRETRAIN_AUDIT.json').read_text(encoding='utf-8'));checked=0
    for run in audit['runs']:
        path=Path(run['path']);assert digest(path)==run['sha256']
        design=json.loads(path.read_text(encoding='utf-8'));active=defaultdict(set);all_people=set()
        method,seed=run['method'],run['seed']
        for bi in range(32):
            bid=f'b{bi:03d}';case=structure[bid]
            if method.endswith('ind3'):
                expected=np.random.default_rng(np.random.SeedSequence([seed,bi,20261208])).integers(0,4,32)
            elif method.endswith('graph3'):
                law=next(l for l in case['laws'] if l['method']=='graph_aware' and l['seed']==seed)
                state=int(np.random.default_rng(np.random.SeedSequence([seed,bi,20261209])).integers(256))
                expected=omissions(CODES[np.array(law['code_indices'])],np.array(law['offsets'],dtype=np.int8))[state]
            else:expected=np.full(32,-1)
            for j,index in enumerate(case['indices']):
                position=bi*32+j;draw=design['draws'][position];row=manifest[index]
                people=row['pairs']['expert']+row['pairs']['normal']
                assert draw['id']==design['order'][position]==row['id'] and draw['omitted_index']==expected[j]
                source={v['evaluator']:levels[v['overall_pref']] for g in ['expert','normal'] for v in raw[row['id']]['groups'][g]}
                observed=[p for k,p in enumerate(people) if k!=expected[j]]
                assert [v['person'] for v in draw['observed']]==observed
                assert all(v['value']==source[v['person']] for v in draw['observed'])
                values=[source[p] for p in observed]
                target=float(np.mean(values)) if method=='ordinal_mean_full4' else float(np.median(values))
                assert design['targets'][position]==target
                active[bid].update(observed);all_people.update(observed);checked+=len(observed)
        assert sum(map(len,active.values()))==run['resources']['contact_events']
        assert max(map(len,active.values()))==run['resources']['realized_peak']
        assert len(all_people)==run['resources']['different_IDs']
    assert checked==28672 and len(audit['runs'])==8
    train=[json.loads(l) for l in (BASE/'tokens/train.jsonl').open(encoding='utf-8')]
    dev=[json.loads(l) for l in (BASE/'tokens/development.jsonl').open(encoding='utf-8')]
    prompt_sets=[{r['prompt_hash'] for r in rows} for rows in [train,dev]]
    for split in ['multipref','helpsteer']:
        items=[json.loads(l) for l in (BASE/f'evaluation_inputs/{split}.jsonl').open(encoding='utf-8')]
        assert items and len(items)==len({r['prompt_hash'] for r in items})
        assert all('target_soft' not in r and 'complete_values' not in r and max(map(len,r['input_ids']))<=512 for r in items)
        prompt_sets.append({r['prompt_hash'] for r in items})
    assert all(not a&b for i,a in enumerate(prompt_sets) for b in prompt_sets[i+1:])
    result={'passed':True,'vote_records_checked':checked,'fixed_fits':8,'four_prompt_sets_disjoint':True,
        'source_sampler_independently_reused':True,'sealed_targets_not_opened':True,
        'recipe_sha256':digest(BASE/'RECIPE_FREEZE.json'),'pretrain_audit_sha256':digest(BASE/'T7_PRETRAIN_AUDIT.json'),
        'checker_sha256':digest(Path(__file__))}
    with (BASE/'INDEPENDENT_PRETRAIN_CHECK.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
