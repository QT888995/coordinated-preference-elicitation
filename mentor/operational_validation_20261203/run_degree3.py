"""One registered structural candidate on every original large and small graph."""
from pathlib import Path
from datetime import datetime, timezone
from itertools import combinations
import hashlib,json,subprocess,sys
import numpy as np
from compact_design import CompactDesign,selfcheck
from character_design import BASE,write,route

ROOT=BASE.parents[1]

def verify_moves():
    baseline=selfcheck();rng=np.random.default_rng(2026120307);checked=0;with_vertex=0
    graphs=[(4,list(combinations(range(4),2))),(8,[(i,(i+1)%8) for i in range(8)]+[(i,i+4) for i in range(4)]),(4,[(0,1),(1,2),(2,3),(3,0)])]
    for n,edges in graphs:
        d=CompactDesign(np.array(edges),n)
        for extra in range(8):
            codes=rng.choice(np.arange(1,d.N,dtype=np.uint32),d.m,replace=False);flips=rng.integers(0,2,d.m,dtype=np.int8);initial=d.certify(codes,flips);fees=rng.choice(np.array([1,2,4],dtype=np.int64),n)
            c,f,counts,inactive,info=d.optimize(codes,flips,initial,'degree3_xor',fees,extra,seconds=60,proposals=96,checkpoints=(1,2,8,32,96));other=d.certify(c,f);assert np.array_equal(other[0],counts) and np.array_equal(other[1],inactive)
            bits=np.array([route(c,f,s) for s in range(d.N)],dtype=np.int64);signs=2*bits-1;assert not np.any(signs.sum(0)) and np.array_equal(signs.T@signs,d.N*np.eye(d.m,dtype=int))
            actual=np.array([len(set(d.edges[np.arange(d.m),b])) for b in bits]);assert np.array_equal(actual,d.n-inactive)
            before=(n-int(initial[1].min()),d.N*int(fees.sum())-int(initial[0]@fees));after=(n-int(inactive.min()),d.N*int(fees.sum())-int(counts@fees));assert after<=before
            if np.any(d.degree==3):assert info['structured_proposals']==96;with_vertex+=1
            else:
                a=d.optimize(codes,flips,initial,'graph_aware',fees,extra,seconds=60,proposals=96,checkpoints=(1,2,8,32,96));assert np.array_equal(a[0],c) and np.array_equal(a[1],f) and info['original_graph_aware_fallback']
            checked+=1
    write(BASE/'results/DEGREE3_MOVE_SELFCHECK.json',{'passed':True,'baseline_prefix_regression':baseline,'complete_support_new_move_cases':checked,'degree3_cases':with_vertex,'proposal_target_probability_exact':'1/4','all_accept_and_rollback_reconstructions_passed':True})

def main():
    if len(sys.argv)>1:
        from run_operational import worker
        rows=json.loads((BASE/'inputs/DEGREE3_CASE_REGISTRY.json').read_text(encoding='utf-8'))
        worker(next(r for r in rows if r['id']==sys.argv[1]));return
    assert json.loads((BASE/'results/SMALL_VALIDATION_COMPLETE.json').read_text(encoding='utf-8'))['passed']
    reg=json.loads((BASE/'DEGREE3_XOR_DEVELOPMENT_ADDENDUM.registered.json').read_text(encoding='utf-8'));assert reg['sha256']==hashlib.sha256((BASE/'DEGREE3_XOR_DEVELOPMENT_ADDENDUM.md').read_bytes()).hexdigest()
    verify_moves();large=json.loads((BASE/'inputs/CASE_REGISTRY.json').read_text(encoding='utf-8'))['cases'];small=json.loads((BASE/'inputs/SMALL_CASE_REGISTRY.json').read_text(encoding='utf-8'));jobs=[]
    for r in large:
        jobs.append({**r,'id':r['id']+'__degree3','original_case_id':r['id'],'methods':['degree3_xor']})
    for r in small:
        z=np.load(BASE/r['input']);n=r['people'];fees=np.array([2**(int(hashlib.sha256(f'fee:20261203:small_reference:{v}'.encode()).hexdigest(),16)%3) for v in range(n)],dtype=np.int64);p=BASE/'inputs/cases'/(r['id']+'_development_fees.npz');assert not p.exists();np.savez_compressed(p,edges=z['edges'],source_person_ids=z['source_person_ids'],fee_units=fees)
        common={**r,'input':str(p.relative_to(BASE)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'original_case_id':r['id']}
        jobs.append({**common,'id':r['id']+'__degree3','methods':['degree3_xor'],'fee_scenarios':['unit','fixed_hash_fee']})
        jobs.append({**common,'id':r['id']+'__hash_baselines','fee_scenarios':['fixed_hash_fee']})
    write(BASE/'inputs/DEGREE3_CASE_REGISTRY.json',jobs);rows=[]
    for r in jobs:
        started=datetime.now(timezone.utc).isoformat()
        with (BASE/'logs'/(r['id']+'.log')).open('wb') as log:
            proc=subprocess.Popen([sys.executable,'-X','utf8','-B',str(Path(__file__).resolve()),r['id']],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            try:code=proc.wait(timeout=600)
            except subprocess.TimeoutExpired:
                subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True,check=False);proc.wait();code=-600
        row={'id':r['id'],'status':'complete' if code==0 else 'timeout' if code==-600 else 'failed','started_utc':started,'ended_utc':datetime.now(timezone.utc).isoformat()};rows.append(row);write(BASE/'results/DEGREE3_PROGRESS.json',rows);print(json.dumps({'completed':len(rows),'total':len(jobs),**row}),flush=True)
    write(BASE/'results/DEGREE3_SUMMARY.json',{'complete':all(r['status']=='complete' for r in rows),'original_graphs':len(large)+len(small),'new_method_cases':len(large)+len(small),'additional_small_heterogeneous_baselines':len(small),'jobs':rows,'protocol_sha256':reg['sha256']})
    assert all(r['status']=='complete' for r in rows)

if __name__=='__main__':main()
