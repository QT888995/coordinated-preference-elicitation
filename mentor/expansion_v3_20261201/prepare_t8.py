"""Bind two prospectively registered compact-sampler fits to original opinions."""
import ast,json
from datetime import datetime,timezone
from fractions import Fraction
from pathlib import Path
import numpy as np
from prepare_t7 import digest,write_json,complete_votes

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]


def main():
    assert not (BASE/'T8_RECIPE_FREEZE.json').exists() and not (BASE/'FIRST_EVALUATION.json').exists()
    protocol=BASE/'T8_COMPACT_TRAINING_PROTOCOL.md'
    assert json.loads(protocol.with_suffix('.registered.json').read_text())['sha256']==digest(protocol)
    assert json.loads((BASE/'COMPACT_INDEPENDENT_CHECK.json').read_text())['passed']
    raw={r['id']:r for r in map(json.loads,(ROOT/'data/derived/multipref.jsonl').open(encoding='utf-8'))}
    manifest=json.loads((ROOT/'round11/inputs/training_manifest.json').read_text())['rows']
    cases=list(map(json.loads,(BASE/'maximum41/cases.jsonl').open()))
    geometry=json.loads((BASE/'maximum41/geometry.json').read_text())
    table=np.array([[(s&a).bit_count()%2+2*((s&b).bit_count()%2) for a,b in geometry['bases']] for s in range(128)])
    assert table.shape==(128,41)
    audits=[];method='ordinal_median_compact3'
    for seed in [20261201,20261202]:
        order=[];targets=[];draws=[];contacts=[];capacities=[];all_people=set();means=[]
        for bi,case in enumerate(cases):
            law=next(v for v in case['laws'] if v['method']=='graph_aware' and v['seed']==seed)
            state=int(np.random.default_rng(np.random.SeedSequence([seed,bi,20261213])).integers(128))
            omit=np.array(law['permutations'])[np.arange(32),table[state,law['columns']]]
            active=set()
            for i,index in enumerate(case['indices']):
                panel=manifest[index];cid=panel['id'];people=panel['pairs']['expert']+panel['pairs']['normal']
                assert cid==case['task_ids'][i]
                values=complete_votes(raw[cid],people)
                observed=[{'person':p,'value':values[j]} for j,p in enumerate(people) if j!=int(omit[i])]
                active.update(r['person'] for r in observed)
                order.append(cid);targets.append(float(np.median([v['value'] for v in observed])))
                draws.append({'id':cid,'batch_id':case['batch_id'],'source_state':state,'omitted_index':int(omit[i]),'observed':observed})
            all_people.update(active);contacts.append(len(active));capacities.append(law['capacity']);means.append(Fraction(law['mean_contacts_exact']))
            assert len(active)==law['contacts_by_route'][state] and len(active)<=law['capacity']
        assert len(order)==len(set(order))==1024 and sum(map(lambda d:len(d['observed']),draws))==3072
        resources={'labels':3072,'comparisons':1024,'contact_events':sum(contacts),'realized_peak':max(contacts),
            'support_peak':max(capacities),'support_capacity_sum':sum(capacities),'expected_contact_events':float(sum(means)),
            'expected_contact_events_exact':str(sum(means)),'different_IDs':len(all_people),
            'contacts_by_batch':contacts,'capacities_by_batch':capacities,'seed_support_size':128}
        design={'method':method,'seed':seed,'batch_size':32,'order':order,'targets':targets,'draws':draws,'resources':resources,
            'protocol_sha256':digest(protocol),'token_manifest_sha256':digest(BASE/'tokens/manifest.json'),
            'audit_file':'T8_PRETRAIN_AUDIT.json','training_protocol_file':protocol.name,
            'structural_source_sha256':digest(BASE/'maximum41/cases.jsonl')}
        path=BASE/f'designs/{method}_seed{seed}.json';write_json(path,design)
        audits.append({'method':method,'seed':seed,'path':str(path),'sha256':digest(path),'resources':resources})
    write_json(BASE/'T8_PRETRAIN_AUDIT.json',{'passed':True,'runs':audits,'run_vote_records_checked':6144,
        'common_development_target':True,'evaluation_outcomes_compared':False,'preparer_sha256':digest(Path(__file__))})
    source=(BASE/'train_t7.py').read_text()
    changes=[("choices=['ordinal_mean_full4', 'ordinal_median_full4', 'ordinal_median_ind3', 'ordinal_median_graph3']","choices=['ordinal_median_compact3']",1),
        ('T7_PRETRAIN_AUDIT.json','T8_PRETRAIN_AUDIT.json',2),('T7_NONLINEAR_TRAINING_PROTOCOL.md',protocol.name,2),
        ('T7 ordinal consensus training; common median development target; no evaluation outcome selection.',
         'T8 compact sampler training; common median development target; supplementary comparison.',1)]
    for old,new,n in changes:
        assert source.count(old)==n,(old,source.count(old));source=source.replace(old,new)
    ast.parse(source);(BASE/'train_compact.py').write_text(source,encoding='utf-8')
    files=[protocol.name,protocol.with_suffix('.registered.json').name,'prepare_t8.py','train_compact.py',
        'T8_PRETRAIN_AUDIT.json','RECIPE_FREEZE.json','COMPACT_INDEPENDENT_CHECK.json','maximum41/geometry.json',
        'maximum41/cases.jsonl','tokens/manifest.json','tokens/train.jsonl','tokens/development.jsonl','features/references.npz',
        *[str(Path(v['path']).relative_to(BASE)) for v in audits]]
    write_json(BASE/'T8_RECIPE_FREEZE.json',{'frozen_utc':datetime.now(timezone.utc).isoformat(),'fits':2,
        'files_sha256':{v:digest(BASE/v) for v in files},'evaluation_outcomes_compared':False})
    print(json.dumps({'passed':True,'additional_fits':2,'source_opinions_checked':6144,'primary_family_unchanged':True}))


if __name__=='__main__':main()
