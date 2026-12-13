"""Data-independent maximum41-column binary template construction and fixed graph benchmark."""
from datetime import datetime,timezone
from fractions import Fraction
from itertools import combinations
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from categorical_arrays import choices,loads,improve,PERMUTATIONS
from run_compact_experiment import certify

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def geometry():
    triples=sorted({tuple(sorted((a,b,a^b))) for a,b in combinations(range(1,32),2)})
    assert len(triples)==155
    incidence=np.array([[int(v in t) for t in triples] for v in range(1,32)],dtype=float)
    result=milp(np.arange(1,156,dtype=float),integrality=np.ones(155),bounds=Bounds(0,1),
        constraints=[LinearConstraint(incidence,0,1),LinearConstraint(np.ones((1,155)),9,9)],
        options={'time_limit':60.,'mip_rel_gap':0.})
    assert result.x is not None
    selected=[t for t,x in zip(triples,result.x) if x>.5]
    assert len(selected)==9 and len({v for t in selected for v in t})==27
    alpha=lambda x:((x<<1)^(37 if x&16 else 0))&31
    bases=[(64+x,96+alpha(x)) for x in range(32)]+[(a,b) for a,b,c in selected]
    assert len(bases)==41 and len({v for a,b in bases for v in [a,b,a^b]})==123
    parity=np.array([i.bit_count()%2 for i in range(128)],dtype=np.int8)
    table=np.array([parity[np.arange(128)&a]+2*parity[np.arange(128)&b] for a,b in bases]).T
    for i in range(41):
        for j in range(i):assert np.array_equal(np.bincount(4*table[:,i]+table[:,j],minlength=16),np.full(16,8))
    return table,{'bases':[list(v) for v in bases],'internal_triples':[list(t) for t in selected],
        'verified_maximum_internal_columns':9,'verified_maximum_binary_columns':41,
        'solver_status':int(result.status),'secondary_index_sum_objective':float(result.fun),
        'support_rows':128,'independent_of_review_graph_and_votes':True}


def main():
    reg=json.loads((BASE/'MAXIMUM_PARTIAL_SPREAD_PROTOCOL.registered.json').read_text(encoding='utf-8'))
    for rel,sha in reg['files_sha256'].items():assert digest(ROOT/rel)==sha,rel
    out=BASE/'maximum41';out.mkdir(exist_ok=True);table,geo=geometry()
    with (out/'geometry.json').open('x',encoding='utf-8') as f:json.dump(geo,f,indent=2)
    rows=[json.loads(l) for l in (BASE.parent/'deeper_20261201/median_routing_cases.jsonl').open(encoding='utf-8')]
    manifest=json.loads((ROOT/'round11/inputs/training_manifest.json').read_text(encoding='utf-8'))['rows'];cases=[]
    with (out/'cases.jsonl').open('x',encoding='utf-8') as stream:
        for bi,row in enumerate(rows):
            panels=[manifest[i]['pairs']['expert']+manifest[i]['pairs']['normal'] for i in row['indices']]
            people=sorted({p for panel in panels for p in panel});pos={p:i for i,p in enumerate(people)}
            ids=np.array([[pos[p] for p in panel] for panel in panels])
            laws=[{'method':'canonical','seed':None,**certify(table,ids,np.arange(32),np.tile(np.arange(4),(32,1)))}]
            for seed in [20261201,20261202]:
                rng=np.random.default_rng(np.random.SeedSequence([seed,bi,20261212,1]))
                cols=rng.choice(np.arange(41),32,replace=False);perms=PERMUTATIONS[rng.integers(24,size=32)]
                first=certify(table,ids,cols,perms);cc,pp,accepted=improve(table,ids,cols,perms,rng);last=certify(table,ids,cc,pp)
                assert (last['capacity'],Fraction(last['mean_contacts_exact']))<=(first['capacity'],Fraction(first['mean_contacts_exact']))
                laws.extend([{'method':'random','seed':seed,**first},{'method':'graph_aware','seed':seed,'accepted_proposals':accepted,**last}])
            case={'batch_id':row['batch_id'],'indices':row['indices'],'task_ids':row['task_ids'],'laws':laws}
            cases.append(case);stream.write(json.dumps(case)+'\n');stream.flush()
    summaries=[]
    for seed in [20261201,20261202]:
        for method in ['random','graph_aware']:
            laws=[next(l for l in r['laws'] if l['method']==method and l['seed']==seed) for r in cases]
            summaries.append({'seed':seed,'method':method,'capacity_sum':sum(l['capacity'] for l in laws),'peak':max(l['capacity'] for l in laws),
                'mean_contact_event_sum_exact':str(sum((Fraction(l['mean_contacts_exact']) for l in laws),Fraction())),'support_size':128})
    result={'completed_utc':datetime.now(timezone.utc).isoformat(),'cases':32,'laws':160,'summary':summaries,
        'geometry_sha256':digest(out/'geometry.json'),'cases_sha256':digest(out/'cases.jsonl'),
        'protocol_sha256':digest(BASE/'MAXIMUM_PARTIAL_SPREAD_PROTOCOL.md'),'maximum_compatible_binary_columns':41,
        'array_novelty_claimed':False,'scores_or_votes_used_for_selection':False,'code_sha256':digest(Path(__file__))}
    with (out/'result.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
