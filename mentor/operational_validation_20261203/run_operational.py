"""Fresh-process, same-contract resource/time traces on every fixed case."""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import json,time,sys,subprocess,hashlib
import numpy as np
from compact_design import CompactDesign
from character_design import BASE,write,q2,independent_cap,memory,route
def worker(row):
 total=time.perf_counter();z=np.load(BASE/row['input']);edges=z['edges'];n=len(z['source_person_ids']);d=CompactDesign(edges,n);build=time.perf_counter()-total;t=time.perf_counter();indcap=independent_cap(n,edges);degree_hist=Counter(map(int,d.degree));lower=sum(count*q2(deg) for deg,count in degree_hist.items());screen=time.perf_counter()-t;out=BASE/'results/operational'/row['id'];out.mkdir(parents=True,exist_ok=True);records=[]
 for seed in [20261203,20261204]:
  t=time.perf_counter();rng=np.random.default_rng(np.random.SeedSequence([seed,n,d.m]));codes=rng.choice(np.arange(1,d.N,dtype=np.uint32),d.m,replace=False);flips=rng.integers(0,2,d.m,dtype=np.int8);seed_init=time.perf_counter()-t;t=time.perf_counter();initial=d.certify(codes,flips);initial_cert=time.perf_counter()-t
  for fee_scenario in row.get('fee_scenarios',['unit','fixed_hash_fee']):
   fees=np.full(n,2,dtype=np.int64) if fee_scenario=='unit' else z['fee_units'];t=time.perf_counter();by_degree=Counter()
   for degree,fee in zip(d.degree,fees):by_degree[int(degree)]+=int(fee)
   indfee=sum(F(w,2)*(1-F(1,1<<degree)) for degree,w in by_degree.items());qfee=sum(F(w,2)*q2(degree) for degree,w in by_degree.items());feetime=time.perf_counter()-t
   for method in row.get('methods',['independent','random','degree_greedy','fee_greedy','graph_aware']):
    t=time.perf_counter();opt={'optimization_wall_seconds':0.,'proposals':0,'trace':[],'time_limit_reached':False};cap=indcap;mean=float(sum(F(count)*(1-F(1,1<<deg)) for deg,count in degree_hist.items()));cost=float(indfee);hist=None;cc=ff=None;certificate=0.
    if method!='independent':
     cc,ff=codes,flips;counts,inactive=initial
     if method!='random':cc,ff,counts,inactive,opt=d.optimize(codes,flips,initial,method,fees,seed,proposals=row.get('proposal_maximum',2048 if row['trace'] else 512),checkpoints=(32,128,512,2048) if row['trace'] else ())
     check_start=time.perf_counter();rebuilt=d.certify(cc,ff);assert np.array_equal(rebuilt[0],counts) and np.array_equal(rebuilt[1],inactive);certificate=time.perf_counter()-check_start;cap=n-int(inactive.min());mean=n-float(counts.sum())/d.N;cost=(d.N*int(fees.sum())-int(counts@fees))/(2*d.N);hist=dict(Counter(map(int,n-inactive)))
     np.savez_compressed(out/f'{seed}_{fee_scenario}_{method}.npz',codes=cc,flips=ff,inactive_counts=counts,contacts=n-inactive)
    method_seconds=time.perf_counter()-t;preprocess=build+screen+feetime+(seed_init+initial_cert if method!='independent' else 0.);trace=[{'proposals':0,'hard_capacity':indcap if method=='independent' else n-int(initial[1].min()),'expected_fee':float(indfee) if method=='independent' else (d.N*int(fees.sum())-int(initial[0]@fees))/(2*d.N),'expected_contacts':float(sum(F(count)*(1-F(1,1<<deg)) for deg,count in degree_hist.items())) if method=='independent' else n-float(initial[0].sum())/d.N,'cumulative_end_to_end_seconds':preprocess}]
    for checkpoint in opt['trace']:trace.append({**checkpoint,'cumulative_end_to_end_seconds':preprocess+checkpoint['cumulative_optimization_and_verification_seconds']})
    draw=[];draw_rng=np.random.default_rng(np.random.SeedSequence([seed,n,d.m,44]))
    for _ in range(32):
     draw_start=time.perf_counter();bits=draw_rng.integers(0,2,d.m,dtype=np.int8) if method=='independent' else route(cc,ff,int(draw_rng.integers(d.N)));draw.append(time.perf_counter()-draw_start);assert bits.shape==(d.m,)
    record={'seed':seed,'fee_scenario':fee_scenario,'method':method,'people':n,'queries':d.m,'hard_capacity':cap,'expected_contacts':mean,'expected_fee':cost,'complete_support_contact_histogram':hist,'support':None if method=='independent' else d.N,'moment_certificate':'independent fair' if method=='independent' else 'all codes nonzero/distinct; complete exact affine-character support accumulation','preprocessing_seconds':preprocess,'policy_and_final_verification_seconds':method_seconds,'end_to_end_policy_seconds':preprocess+method_seconds,'initial_full_support_verification_seconds':initial_cert if method!='independent' else 0.,'final_full_support_verification_seconds':certificate,'optimization':opt,'trajectory':trace,'route_generation_seconds':draw,'weighted_screen_seconds':feetime,'weighted_lower_bound':float(qfee),'prospective_fee_opportunity_upper':float(indfee-qfee),'screen_decisions':[]}
    if method=='independent':
     for tolerance in [F(0),F(1,1000),F(1,200),F(1,100)]:record['screen_decisions'].append({'relative_tolerance':str(tolerance),'independent_feasible_budget':indcap,'skip_search_certified':indfee-qfee<=tolerance*indfee,'opportunity_bound_fee_units':float(indfee-qfee),'relative_opportunity_bound':float((indfee-qfee)/indfee)})
    records.append(record);write(out/'result.json',{'status':'running','case':row,'records':records});print(json.dumps({'case':row['id'],'seed':seed,'fee':fee_scenario,'method':method,'cap':cap,'fee_mean':cost}),flush=True)
 result={'status':'complete','case':row,'build_seconds':build,'unweighted_screen_and_component_seconds':screen,'degree_mean_lower':float(lower),'records':records,'whole_worker_seconds':time.perf_counter()-total,'process_memory':memory(),'route_samples_define_capacity':False};write(out/'result.json',result)
def main():
 cases=json.loads((BASE/'inputs/CASE_REGISTRY.json').read_text(encoding='utf-8'))['cases']
 if len(sys.argv)>1:worker(next(r for r in cases if r['id']==sys.argv[1]));return
 summary=[]
 for row in cases:
  dest=BASE/'results/operational'/row['id']/'result.json'
  if dest.exists() and json.loads(dest.read_text(encoding='utf-8'))['status']=='complete':summary.append({'id':row['id'],'status':'complete','reused_own_registered_run':True});continue
  with (BASE/'logs'/(row['id']+'.log')).open('wb') as f:
   try:r=subprocess.run([sys.executable,'-X','utf8','-B',str(Path(__file__).resolve()),row['id']],stdout=f,stderr=subprocess.STDOUT,timeout=240);status='complete' if r.returncode==0 else 'failed'
   except subprocess.TimeoutExpired:status='timeout'
  summary.append({'id':row['id'],'status':status});write(BASE/'results/OPERATIONAL_PROGRESS.json',summary);print(json.dumps({'completed':len(summary),'total':len(cases),'last':summary[-1]}),flush=True)
 write(BASE/'results/OPERATIONAL_SUMMARY.json',{'cases':summary,'complete':sum(r['status']=='complete' for r in summary),'failed':sum(r['status']=='failed' for r in summary),'timeout':sum(r['status']=='timeout' for r in summary)})
if __name__=='__main__':main()
