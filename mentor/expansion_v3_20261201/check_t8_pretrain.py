"""Independently replay compact-state draws, source identities, votes and resources."""
import hashlib,json
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    recipe=json.loads((BASE/'T8_RECIPE_FREEZE.json').read_text())
    for rel,value in recipe['files_sha256'].items():assert sha(BASE/rel)==value,rel
    rows=json.loads((ROOT/'round11/inputs/training_manifest.json').read_text())['rows']
    raw={r['id']:r for r in map(json.loads,(ROOT/'data/derived/multipref.jsonl').open(encoding='utf-8'))}
    levels={'B-is-clearly-better':0,'B-is-slightly-better':.25,'Tie':.5,'A-is-slightly-better':.75,'A-is-clearly-better':1}
    bases=json.loads((BASE/'maximum41/geometry.json').read_text())['bases']
    cases=list(map(json.loads,(BASE/'maximum41/cases.jsonl').open()))
    count=0
    for seed in [20261201,20261202]:
        design=json.loads((BASE/f'designs/ordinal_median_compact3_seed{seed}.json').read_text());active_all=set();contacts=[]
        for bi,case in enumerate(cases):
            law=next(v for v in case['laws'] if v['method']=='graph_aware' and v['seed']==seed)
            state=int(np.random.default_rng(np.random.SeedSequence([seed,bi,20261213])).integers(0,128))
            active=set()
            for j,ix in enumerate(case['indices']):
                a,b=bases[law['columns'][j]]
                category=sum((state>>k&1)*(a>>k&1) for k in range(7))%2+2*(sum((state>>k&1)*(b>>k&1) for k in range(7))%2)
                omitted=law['permutations'][j][category];row=rows[ix]
                people=row['pairs']['expert']+row['pairs']['normal'];source=raw[row['id']]
                source_people={r['evaluator']:levels[r['overall_pref']] for role in ['expert','normal'] for r in source['groups'][role]}
                observed=[{'person':p,'value':source_people[p]} for k,p in enumerate(people) if k!=omitted]
                pos=bi*32+j;draw=design['draws'][pos]
                assert design['order'][pos]==draw['id']==row['id'] and draw['source_state']==state
                assert draw['omitted_index']==omitted and draw['observed']==observed
                assert design['targets'][pos]==sorted(v['value'] for v in observed)[1]
                active.update(v['person'] for v in observed);count+=3
            assert len(active)==law['contacts_by_route'][state]
            contacts.append(len(active));active_all.update(active)
        resource=design['resources']
        assert resource['contacts_by_batch']==contacts and resource['contact_events']==sum(contacts)
        assert resource['different_IDs']==len(active_all) and resource['realized_peak']==max(contacts)
        assert resource['support_capacity_sum']=={20261201:2220,20261202:2216}[seed] and resource['support_peak']==83
    assert count==6144
    result={'passed':True,'runs':2,'source_opinions_verified':count,'complete_source_identity_vote_and_target_replay':True,
        'checker_sha256':sha(Path(__file__)),'recipe_sha256':sha(BASE/'T8_RECIPE_FREEZE.json')}
    with (BASE/'T8_INDEPENDENT_PRETRAIN_CHECK.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__=='__main__':main()
