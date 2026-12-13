"""Exact all-budget subset-query outcomes; route chunks bound memory use."""
from pathlib import Path
from itertools import combinations,product
from collections import defaultdict,Counter
from fractions import Fraction as F
import os,json,hashlib,shutil,math
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1]
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 protocol=BASE/'QUERY_BUDGET_ADDENDUM.md';reg=json.loads(protocol.with_suffix('.registered.json').read_text());assert reg['sha256']==sha(protocol)
 out=BASE/'results/query_budget';out.mkdir(exist_ok=True);assert not (out/'SUMMARY.json').exists()
 source=ROOT/'mentor/empirical_supervision_20261203';all_laws={};checks=[];resources=[]
 for r in range(1,6):
  path=source/f'FIVE_TASK_BUDGET_{r}_LAW.json';shutil.copy2(path,BASE/'inputs'/path.name);d=json.loads(path.read_text());subsets=list(combinations(range(5),r));lookup={s:i for i,s in enumerate(subsets)};routes=np.array([[lookup[tuple(sorted(s))] for s in row['route']] for row in d['routes']],dtype=np.int16);w=np.array([row['integer_weight'] for row in d['routes']],dtype=np.int64);den=d['denominator'];q=len(subsets);assert w.sum()==den
  for j in range(5):
   assert np.array_equal(np.bincount(routes[:,j],weights=w,minlength=q),np.full(q,den//q))
   for k in range(j):assert np.array_equal(np.bincount(q*routes[:,j]+routes[:,k],weights=w,minlength=q*q),np.full(q*q,den//(q*q)))
  all_laws[r]=(subsets,routes,w/den);checks.append({'r':r,'source_sha256':sha(path),'routes':len(routes),'integer_denominator':den,'subset_categories':q,'exact_first_pair_margins':True})
 tasks=json.loads((BASE/'inputs/TASTE_VALID_TASKS.json').read_text(encoding='utf-8'));groups=defaultdict(list)
 for row in tasks:groups[row['canonical']].append(row)
 baseline=json.loads((BASE/'results/taste/MCDM_ALL_BRIEF_WEIGHT_RESULTS.json').read_text(encoding='utf-8'));by=defaultdict(list)
 for row in baseline:
  if row['method']=='independent':by[row['canonical']].append(row)
 outcomes=[];cov_error=0.
 for track,j in [('aesthetics',5),('descriptions',4)]:
  briefs=[sorted(v,key=lambda d:d['dimension']) for v in groups.values() if v[0]['track']==track and len(v)==j];people=briefs[0][0]['people']
  for r in range(1,6):
   subsets,cr,cp=all_laws[r];cr=cr[:,:j];ind=np.array(list(product(range(len(subsets)),repeat=j)),dtype=np.int16);ip=np.full(len(ind),1/len(ind));subsetarr=np.array(subsets)
   for method,routes,p in [('independent',ind,ip),('budget_moment',cr,cp)]:
    load=np.zeros((len(routes),5),dtype=int)
    for t in range(j):
     for u in range(r):load[np.arange(len(routes)),subsetarr[routes[:,t],u]]+=1
    active=load>0;a=active.sum(1);maximum=load.max(1);fee=[np.ones(5)]+[np.array([2.**(int(hashlib.sha256(f'fee:{s}:{person}'.encode()).hexdigest(),16)%3-1) for person in people]) for s in [20261203,20261204,20261205]]
    resources.append({'track':track,'criteria':j,'r':r,'method':method,'query_budget':r*j,'encoded_states':len(routes),'distinct_routes':len(np.unique(routes,axis=0)),'expected_activations':float(p@a),'capacity':int(a.max()),'maximum_personal_load':int(maximum.max()),
    'overflow_at_budgets_1_to_5':[float(p@(a>B)) for B in range(1,6)],'personal_limit_feasibility_1_to_5':[float(p@(maximum<=L)) for L in range(1,6)],'expected_activation_fees':[float(p@(active@f)) for f in fee],
    'total_cost_query1_fixed0_1_5':[float(r*j+c*(p@a)) for c in [0,1,5]]})
    for brief in briefs:
     canonical=brief[0]['canonical'];v=np.array([d['borda3'] for d in brief]);old=by[canonical];nums=np.array([d['weight_numerators'] for d in old]);den=np.array([d['weight_denominator'] for d in old]);reference=nums@v.sum(1);refmax=reference.max(1);sum_by_subset=np.stack([v[:,s,:].sum(1) for s in subsets],axis=1);loss=np.zeros(len(nums));optimal=np.zeros(len(nums));linear_mse=(5-r)/(4*r)*np.array([d['linear_score_mse'] for d in old]);mu=np.zeros(j*4);second=np.zeros((j*4,j*4))
     for start in range(0,len(routes),2048):
      route=routes[start:start+2048];weight=p[start:start+2048];observed=sum_by_subset[np.arange(j)[None,:],route];score=np.einsum('sjk,wj->swk',observed,nums,optimize=True);selected=np.argmax(score,axis=2);picked=reference[np.arange(len(nums))[None,:],selected]
      loss+=weight@((refmax[None,:]-picked)/(15*den[None,:]));optimal+=weight@(picked==refmax[None,:]);flat=observed.reshape(len(route),-1)/(3*r);mu+=weight@flat;second+=(flat.T*weight)@flat
     expected=v.mean(1)/3;cov=np.zeros((j*4,j*4))
     for t in range(j):
      d=v[t]/3;cov[4*t:4*t+4,4*t:4*t+4]=(5-r)/(4*r)*(d.T@d/5-np.outer(d.mean(0),d.mean(0)))
     error=max(float(abs(mu-expected.ravel()).max()),float(abs(second-np.outer(mu,mu)-cov).max()));cov_error=max(cov_error,error);assert error<3e-12
     for k,row in enumerate(old):outcomes.append({'track':track,'canonical':canonical,'split':row['split'],'weight_id':row['weight_id'],'r':r,'method':method,'query_budget':r*j,'expected_regret':float(loss[k]),'probability_full_panel_optimal':float(optimal[k]),'linear_score_mse':float(linear_mse[k])})
   print(json.dumps({'track':track,'r':r,'complete_briefs':len(briefs),'outcomes_so_far':len(outcomes)}),flush=True)
 (out/'ALL_BRIEF_WEIGHT_BUDGET_RESULTS.json').write_text(json.dumps(outcomes,indent=2)+'\n',encoding='utf-8');(out/'ALL_RESOURCE_BUDGET_RESULTS.json').write_text(json.dumps(resources,indent=2)+'\n',encoding='utf-8');(out/'INTEGER_LAW_CHECKS.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf-8')
 summary=[]
 for track in ['aesthetics','descriptions']:
  for r in range(1,6):
   for method in ['independent','budget_moment']:
    rr=[d for d in outcomes if d['track']==track and d['r']==r and d['method']==method];summary.append({'track':track,'r':r,'method':method,'rows':len(rr),'mean_regret':float(np.mean([d['expected_regret'] for d in rr])),'mean_score_mse':float(np.mean([d['linear_score_mse'] for d in rr])),'mean_probability_optimal':float(np.mean([d['probability_full_panel_optimal'] for d in rr]))})
 result={'passed':True,'outcome_rows':len(outcomes),'resource_rows':len(resources),'maximum_full_mean_covariance_error':cov_error,'summary':summary,'protocol_sha256':reg['sha256'],'source_code_sha256':sha(Path(__file__))};(out/'SUMMARY.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:v for k,v in result.items() if k!='summary'}))
if __name__=='__main__':main()
