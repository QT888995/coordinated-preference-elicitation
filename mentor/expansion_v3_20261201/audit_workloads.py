"""Exhaustively inspect individual workload support of every existing categorical law."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import numpy as np
from categorical_arrays import templates,choices,loads

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    destination=BASE/'workloads';destination.mkdir(exist_ok=True)
    assert not (destination/'result.json').exists()
    source_paths=[BASE.parent/'deeper_20261201/median_routing_cases.jsonl',BASE/'compact_structure/cases.jsonl',BASE/'maximum41/cases.jsonl']
    manifest=json.loads((ROOT/'round11/inputs/training_manifest.json').read_text())['rows']
    array,_=templates();bases=json.loads((BASE/'maximum41/geometry.json').read_text())['bases']
    maximum=np.array([[(s&a).bit_count()%2+2*((s&b).bit_count()%2) for a,b in bases] for s in range(128)])
    results=[];paths=0
    with (destination/'laws.jsonl').open('x',encoding='utf-8') as stream:
        for source in source_paths:
            for case in map(json.loads,source.open()):
                panels=[manifest[i]['pairs']['expert']+manifest[i]['pairs']['normal'] for i in case['indices']]
                people=sorted({p for panel in panels for p in panel});lookup={p:i for i,p in enumerate(people)}
                ids=np.array([[lookup[p] for p in panel] for panel in panels]);degree=np.bincount(ids.ravel())
                necessary=(3*degree+4)//4
                for law in case['laws']:
                    if source==source_paths[0]:
                        family='gf4_xor';omitted=array['gf4'][:,law['code_indices']]^np.array(law['offsets'])
                    else:
                        family=law.get('family','binary41');table=maximum if family=='binary41' else array[family]
                        omitted=choices(table,np.array(law['columns']),np.array(law['permutations']))
                    workload=loads(omitted,ids);n=len(workload)
                    assert np.array_equal(workload.sum(0)*4,n*3*degree)
                    assert np.array_equal((workload**2).sum(0)*16,n*(9*degree**2+3*degree))
                    assert np.all(workload.max(0)>=necessary)
                    capacity=int(np.count_nonzero(workload,axis=1).max());assert capacity==law['capacity']
                    record={'batch_id':case['batch_id'],'family':family,'method':law['method'],'seed':law['seed'],
                        'capacity':capacity,'support_size':n,'maximum_individual_workload':int(workload.max()),
                        'independent_maximum_workload':int(degree.max()),'necessary_maximum_workload':int(necessary.max()),
                        'mean_route_maximum_workload':float(workload.max(1).mean()),
                        'person_degree':degree.tolist(),'person_support_maximum':workload.max(0).tolist(),
                        'source_law_file_sha256':sha(source)}
                    results.append(record);stream.write(json.dumps(record)+'\n');paths+=n
    summary=[]
    for family in ['gf4_xor','gf4','binary','binary41']:
        for seed in [20261201,20261202]:
            rows=[r for r in results if r['family']==family and r['method']=='graph_aware' and r['seed']==seed]
            assert len(rows)==32
            summary.append({'family':family,'seed':seed,'support_peak':max(r['capacity'] for r in rows),
                'global_maximum_individual_workload':max(r['maximum_individual_workload'] for r in rows),
                'sum_batch_maximum_individual_workloads':sum(r['maximum_individual_workload'] for r in rows),
                'sum_batch_necessary_maximum_workloads':sum(r['necessary_maximum_workload'] for r in rows),
                'sum_batch_independent_maximum_workloads':sum(r['independent_maximum_workload'] for r in rows)})
    result={'passed':True,'completed_utc':datetime.now(timezone.utc).isoformat(),'laws':len(results),'complete_paths':paths,
        'individual_first_and_second_workload_moments_exact':True,'degree_moment_bound':'ceil((3d+1)/4)',
        'summary':summary,'source_opinions_read':False,'new_optimization_or_training':False,
        'code_sha256':sha(Path(__file__)),'laws_sha256':sha(destination/'laws.jsonl'),
        'source_files_sha256':{str(p.relative_to(ROOT)):sha(p) for p in source_paths}}
    with (destination/'result.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k in ['passed','laws','complete_paths','summary']},indent=2))


if __name__=='__main__':main()
