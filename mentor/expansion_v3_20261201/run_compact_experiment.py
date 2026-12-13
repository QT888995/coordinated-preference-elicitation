"""Full-permutation ablation on every fixed public batch, with complete finite supports."""
from datetime import datetime,timezone
from fractions import Fraction
import hashlib,json,time
from pathlib import Path
import numpy as np
from categorical_arrays import templates,choices,loads,improve,PERMUTATIONS

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
OLD=BASE.parent/'deeper_20261201'


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def certify(table,ids,columns,permutations):
    omitted=choices(table,columns,permutations);n=len(table)
    onehot=np.eye(4,dtype=np.int16)[omitted].reshape(n,-1)
    expected=np.full((128,128),n//16,dtype=np.int16)
    for t in range(32):expected[4*t:4*t+4,4*t:4*t+4]=(n//4)*np.eye(4,dtype=np.int16)
    assert np.array_equal(onehot.T@onehot,expected)
    contacts=np.count_nonzero(loads(omitted,ids),axis=1)
    return {'columns':columns.tolist(),'permutations':permutations.tolist(),'support_size':n,
        'capacity':int(contacts.max()),'mean_contacts_exact':str(Fraction(int(contacts.sum()),n)),
        'contacts_by_route':contacts.tolist(),'categorical_moments_exact':True}


def main():
    reg=json.loads((BASE/'COMPACT_SAMPLER_PROTOCOL.registered.json').read_text(encoding='utf-8'))
    for rel,sha in reg['files_sha256'].items():assert digest(ROOT/rel)==sha,rel
    tables,geometry=templates();out=BASE/'compact_structure';out.mkdir(exist_ok=True)
    with (out/'geometry.json').open('x',encoding='utf-8') as f:json.dump(geometry,f,indent=2)
    manifest=json.loads((ROOT/'round11/inputs/training_manifest.json').read_text(encoding='utf-8'))['rows']
    records=[json.loads(l) for l in (OLD/'median_routing_cases.jsonl').open(encoding='utf-8')]
    all_cases=[];started=time.perf_counter()
    with (out/'cases.jsonl').open('x',encoding='utf-8') as stream:
        for bi,row in enumerate(records):
            panels=[manifest[i]['pairs']['expert']+manifest[i]['pairs']['normal'] for i in row['indices']]
            people=sorted({p for panel in panels for p in panel});positions={p:i for i,p in enumerate(people)}
            ids=np.array([[positions[p] for p in panel] for panel in panels])
            laws=[]
            for fi,(family,table) in enumerate(tables.items()):
                laws.append({'family':family,'method':'canonical','seed':None,**certify(table,ids,np.arange(32),np.tile(np.arange(4),(32,1)))})
                for seed in [20261201,20261202]:
                    rng=np.random.default_rng(np.random.SeedSequence([seed,bi,20261212,fi]))
                    columns=rng.choice(np.arange(table.shape[1]),32,replace=False)
                    perms=PERMUTATIONS[rng.integers(len(PERMUTATIONS),size=32)]
                    before=certify(table,ids,columns,perms)
                    cc,pp,accepted=improve(table,ids,columns,perms,rng);after=certify(table,ids,cc,pp)
                    assert (after['capacity'],Fraction(after['mean_contacts_exact']))<=(before['capacity'],Fraction(before['mean_contacts_exact']))
                    laws.extend([{'family':family,'method':'random','seed':seed,**before},
                                 {'family':family,'method':'graph_aware','seed':seed,'accepted_proposals':accepted,**after}])
            case={'batch_id':row['batch_id'],'indices':row['indices'],'task_ids':row['task_ids'],
                'independent_cap':row['independent_three_capacity'],'original_GF4_laws':row['laws'],'laws':laws}
            all_cases.append(case);stream.write(json.dumps(case)+'\n');stream.flush()
            if (bi+1)%8==0:print(json.dumps({'compact_batches_completed':bi+1}),flush=True)
    summary=[]
    for family in tables:
        for method in ['random','graph_aware']:
            for seed in [20261201,20261202]:
                laws=[next(l for l in c['laws'] if (l['family'],l['method'],l['seed'])==(family,method,seed)) for c in all_cases]
                summary.append({'family':family,'method':method,'seed':seed,'capacity_sum':sum(l['capacity'] for l in laws),
                    'peak':max(l['capacity'] for l in laws),'mean_contact_event_sum_exact':str(sum((Fraction(l['mean_contacts_exact']) for l in laws),Fraction())),
                    'support_size':len(tables[family])})
    result={'completed_utc':datetime.now(timezone.utc).isoformat(),'protocol_sha256':digest(BASE/'COMPACT_SAMPLER_PROTOCOL.md'),
        'source_code_sha256':{p:digest(BASE/p) for p in ['categorical_arrays.py','run_compact_experiment.py']},
        'cases':32,'laws':320,'summary':summary,'binary_template_columns':tables['binary'].shape[1],
        'Rao_support_lower':97,'minimum_uniform_binary_linear_support':128,
        'globally_minimum_orthogonal_array_support_claimed':False,'labels_or_model_scores_used':False,
        'cases_sha256':digest(out/'cases.jsonl'),'geometry_sha256':digest(out/'geometry.json'),'seconds':time.perf_counter()-started}
    with (out/'result.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
