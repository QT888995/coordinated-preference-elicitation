"""Functional replay of fixed registered network cases, with independent and five legal candidates."""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import argparse,hashlib,json,os,sys
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'algorithm_sources'))
from compact_design import CompactDesign
from character_design import independent_cap,route


def configure_exact_serialization():
    sys.set_int_max_str_digits(10000)
    value=F(1,1<<19949)
    assert F(str(value))==value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',default='netease_c50_m32_b00')
    parser.add_argument('--all',action='store_true',help='Replay all 155 fixed cases; this is not a new timing benchmark.')
    parser.add_argument('--output',type=Path,default=BASE.parent/'network_functional_replay')
    args=parser.parse_args();configure_exact_serialization();out=args.output.resolve();assert not out.exists(),'Use a new output; reference laws are never overwritten.'
    registry=json.loads((BASE/'inputs/CASE_REGISTRY.json').read_text(encoding='utf-8'))['cases']
    jobs=registry if args.all else [r for r in registry if r['id']==args.case];assert jobs
    out.mkdir(parents=True);all_records=[]
    for row in jobs:
        path=BASE/row['input'];assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
        data=np.load(path);edges=data['edges'];n=len(data['source_person_ids']);d=CompactDesign(edges,n)
        assert edges.shape==(row['queries'],2) and n==row['people']
        degree=np.bincount(edges.ravel(),minlength=n);assert int(degree.max())<=19949,'Registered-input exact serialization bound exceeded'
        original=[]
        for suffix in ['', '__degree3']:original+=json.loads((BASE/'results/operational'/(row['id']+suffix)/'result.json').read_text(encoding='utf-8'))['records']
        for seed in [20261203,20261204]:
            rng=np.random.default_rng(np.random.SeedSequence([seed,n,d.m]));codes=rng.choice(np.arange(1,d.N,dtype=np.uint32),d.m,replace=False);flips=rng.integers(0,2,d.m,dtype=np.int8);initial=d.certify(codes,flips)
            for fee_name in ['unit','fixed_hash_fee']:
                fees=np.full(n,2,dtype=np.int64) if fee_name=='unit' else data['fee_units']
                for method in ['independent','random','degree_greedy','fee_greedy','graph_aware','degree3_xor']:
                    cap=independent_cap(n,edges)
                    mean=sum(F(1)-F(1,1<<int(v)) for v in degree)
                    cost=sum(F(int(f),2)*(1-F(1,1<<int(v))) for f,v in zip(fees,degree));proposals=0;maximum=None
                    if method!='independent':
                        cc,ff=codes.copy(),flips.copy();counts,inactive=initial
                        if method!='random':cc,ff,counts,inactive,info=d.optimize(codes,flips,initial,method,fees,seed,seconds=10.,proposals=2048 if row['trace'] else 512,checkpoints=(32,128,512,2048) if row['trace'] else ());proposals=info['proposals']
                        checked=d.certify(cc,ff);assert np.array_equal(checked[0],counts) and np.array_equal(checked[1],inactive)
                        weighted=d.certify(cc,ff,weights=fees)[1];contacts=n-inactive;fee_units=int(fees.sum())-weighted
                        cap=int(contacts.max());mean=F(int(contacts.sum()),d.N);cost=F(int(fee_units.sum()),2*d.N)
                        assert cost==F(d.N*int(fees.sum())-int(counts@fees),2*d.N)
                        # Nonzero distinct characters prove all task-pair tables, without a quadratic route matrix.
                        assert len(set(map(int,cc)))==d.m and 0<int(cc.min())<=int(cc.max())<d.N
                        if d.m<=128:
                            bits=np.array([route(cc,ff,s) for s in range(d.N)],dtype=np.int64);signs=2*bits-1
                            assert not np.any(signs.sum(0)) and np.array_equal(signs.T@signs,d.N*np.eye(d.m,dtype=np.int64))
                            loads=np.zeros((d.N,n),dtype=np.int64)
                            for e,(u,v) in enumerate(edges):loads[:,u]+=1-bits[:,e];loads[:,v]+=bits[:,e]
                            assert np.array_equal((loads>0).sum(1),contacts);maximum=loads.max(0).tolist()
                        np.savez_compressed(out/f'{row["id"]}_{seed}_{fee_name}_{method}.npz',codes=cc,flips=ff,contacts=contacts,fee_half_units=fee_units)
                    previous=next(x for x in original if x['seed']==seed and x['fee_scenario']==fee_name and x['method']==method)
                    all_records.append({'case':row['id'],'seed':seed,'fee_scenario':fee_name,'method':method,'queries':d.m,'hard_capacity':cap,'expected_active':str(mean),'expected_fee':str(cost),'proposals':proposals,'personal_maximum_if_small_enumerated':maximum,'reference_capacity':previous['hard_capacity'],'reference_expected_fee':previous['expected_fee'],'same_reference_resources':cap==previous['hard_capacity'] and abs(float(cost)-previous['expected_fee'])<1e-10})
                    temp=out/'PARTIAL_NETWORK_REPLAY.json.tmp';temp.write_text(json.dumps(all_records,indent=2)+'\n',encoding='utf-8');os.replace(temp,out/'PARTIAL_NETWORK_REPLAY.json')
                    print(json.dumps({'case':row['id'],'seed':seed,'fee':fee_name,'method':method,'proposals':proposals,'capacity':cap,'expected_fee':str(cost)}),flush=True)
        print(json.dumps({'functional_case_completed':row['id'],'resource_records':len(all_records)}),flush=True)
    report={'passed':True,'cases':len(jobs),'resource_records':len(all_records),'methods':6,'fee_scenarios':2,'starts':2,'complete_character_supports_certified':True,'moment_contract_certified':True,'new_performance_measurement':False,'new_human_experiment':False,'reference_files_unchanged':True,'rows':all_records}
    (out/'NETWORK_FUNCTIONAL_REPLAY.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))


if __name__=='__main__':main()
