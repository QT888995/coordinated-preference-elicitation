"""Exact native-cohort operating and same-brief MCDM replay, with all fixed weights."""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import product,permutations
from math import factorial,comb
import os,json,hashlib,csv
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1]
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
import pandas as pd
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def partitions(n,slots=5,low=0):
 if slots==1:
  if n>=low:yield (n,)
 else:
  for v in range(low,n//slots+1):
   for rest in partitions(n-v,slots-1,v):yield (v,)+rest
def collision(v):return sum(comb(x,2) for x in v)
def solve(n,L,B):
 states=[v for v in partitions(n) if max(v)<=L and sum(x>0 for x in v)<=B];target=F(comb(n,2),5)
 if not states or not min(map(collision,states))<=target<=max(map(collision,states)):return None
 choices=[];best={}
 for v in states:
  c=collision(v);cost=sum(x>0 for x in v)
  if c not in best or (cost,v)<(sum(x>0 for x in best[c]),best[c]):best[c]=v
 for c,v in best.items():
  if c==target:choices.append((F(sum(x>0 for x in v)),[v],[F(1)]))
  for d,u in best.items():
   if c<target<d:
    p=(d-target)/(d-c);choices.append((p*sum(x>0 for x in v)+(1-p)*sum(x>0 for x in u),[v,u],[p,1-p]))
 value,vs,ps=min(choices,key=lambda x:(x[0],x[1]));assert sum(ps)==1 and sum(p*collision(v) for p,v in zip(ps,vs))==target
 return {'tasks':n,'load_limit':L,'capacity_limit':B,'exact_mean':str(value),'optimal_mean':float(value),'attaining_occupancies':[list(v) for v in vs],'attaining_probabilities':list(map(str,ps))}
def representative(n):
 candidates=[r for L in range(1,n+1) for B in range(1,min(n,5)+1) if (r:=solve(n,L,B))]
 return min(candidates,key=lambda r:(F(r['exact_mean']),r['capacity_limit'],r['load_limit'],r['attaining_occupancies']))
def class_probability(v):
 n=sum(v);person=F(factorial(5),np.prod([factorial(c) for c in Counter(v).values()]).item());task=F(factorial(n),np.prod([factorial(x) for x in v],dtype=object))
 return person*task/F(5**n)
def assignment_probabilities(assign,witness):
 hist=np.sort(np.stack([(assign==j).sum(1) for j in range(5)],axis=1),axis=1);p=np.zeros(len(assign))
 for v,w in zip(witness['attaining_occupancies'],witness['attaining_probabilities']):
  mask=np.all(hist==v,axis=1);assert mask.any();p[mask]=float(F(w))/int(mask.sum())
 assert abs(p.sum()-1)<1e-12;return p
def compositions(n,slots):
 if slots==1:yield (n,)
 else:
  for v in range(n+1):
   for rest in compositions(n-v,slots-1):yield (v,)+rest
def main():
 protocol=BASE/'STAGE2_TASTE_PROTOCOL.md';registration=json.loads(protocol.with_suffix('.registered.json').read_text(encoding='utf-8'));assert registration['sha256']==sha(protocol)
 out=BASE/'results/taste';out.mkdir(exist_ok=True);assert not (out/'SUMMARY.json').exists()
 source=BASE/'data/taste';ranks=pd.read_parquet(source/'rankings.parquet');assets=pd.read_parquet(source/'assets.parquet');prompts=pd.read_parquet(source/'prompts.parquet');models=sorted(assets['model'].unique());assert len(models)==4
 model_by_asset=assets.set_index('asset_id')['model'].to_dict();tasks=[];excluded=[]
 for key,rows in ranks.groupby(['track','dimension','prompt_id','eval_round_stage_id'],dropna=False):
  people=sorted(rows['evaluator_id'].unique());aset=sorted(map(int,rows['asset_id'].unique()));valid=len(people)==5 and len(aset)==4 and len(rows)==20 and not rows.duplicated(['evaluator_id','asset_id']).any()
  valid=valid and len({model_by_asset[a] for a in aset})==4 and all(sorted(g['rank'].tolist())==[1,2,3,4] for _,g in rows.groupby('evaluator_id'))
  if not valid:excluded.append({'track':key[0],'dimension':key[1],'prompt_id':int(key[2]),'session':int(key[3]),'rows':len(rows),'assets':aset,'people':people});continue
  values=np.zeros((5,4),dtype=int)
  for row in rows.itertuples():values[people.index(row.evaluator_id),models.index(model_by_asset[int(row.asset_id)])]=4-int(row.rank)
  canonical=key[0]+':'+','.join(map(str,aset));split=int(hashlib.sha256(('taste-split:'+canonical).encode()).hexdigest(),16)%5
  tasks.append({'track':key[0],'dimension':key[1],'prompt_id':int(key[2]),'session':int(key[3]),'people':people,'assets':aset,'canonical':canonical,'split':['training-design','training-design','development','external-replay','external-replay'][split],'borda3':values.tolist()})
 assert len(tasks)==719 and {r['prompt_id'] for r in excluded}=={213,217}
 grouped=defaultdict(list)
 for task in tasks:grouped[task['canonical']].append(task)
 complete={track:[rr for rr in grouped.values() if rr[0]['track']==track and len(rr)==d and len({r['dimension'] for r in rr})==d] for track,d in [('aesthetics',5),('descriptions',4)]}
 assert [len(complete[t]) for t in ['aesthetics','descriptions']]==[79,80]
 write(BASE/'inputs/TASTE_VALID_TASKS.json',tasks);write(BASE/'inputs/TASTE_EXCLUDED_TASKS.json',excluded)
 write(BASE/'inputs/TASTE_GROUP_AND_SPLIT_FREEZE.json',{'protocol_sha256':registration['sha256'],'tasks_sha256':sha(BASE/'inputs/TASTE_VALID_TASKS.json'),'canonical_groups':[{'canonical':k,'criterion_tasks':len(v),'split':v[0]['split']} for k,v in grouped.items()],'no_learned_parameters_or_outcome_selection':True})
 supplied=json.loads((ROOT/'mentor/empirical_supervision_20261203/COMPLETE_PANEL_FRONTIERS.json').read_text(encoding='utf-8'));checked=0
 for row in supplied:
  n,L,B=row['tasks'],row['load_limit'],row['capacity_limit'];r=solve(n,L,B);assert (r is not None)==row['feasible']
  if r:
   assert F(r['exact_mean'])==F(row['exact_mean']);a,b=map(F,row['dual']);assert all(sum(x>0 for x in v)>=a+b*collision(v) for v in partitions(n) if max(v)<=L and sum(x>0 for x in v)<=B);checked+=1
 assert checked==90
 sizes=[2,3,4,5,6,8,10,16];witnesses={n:representative(n) for n in set(sizes)|{len(rr)%m for rr in [tasks[:399],tasks[399:]] for m in sizes if len(rr)%m}}
 write(out/'REPRESENTATIVE_LAWS.json',witnesses);write(out/'FRONTIER_INDEPENDENT_CHECK.json',{'passed':True,'cells':len(supplied),'exact_primal_dual_cells':checked,'registered_sizes':sizes})
 # Exact resource distributions over occupancy and reviewer permutations; no 5^16 route materialization.
 perms=list(permutations(range(5)));resource=[];sessions=[]
 for track in ['aesthetics','descriptions']:
  rr=[r for r in tasks if r['track']==track];people=rr[0]['people'];assert all(r['people']==people for r in rr)
  for m in sizes:
   for order in ['dimension','20261203','20261204']:
    ordered=sorted(rr,key=lambda r:(r['dimension'],r['prompt_id'],r['session'])) if order=='dimension' else sorted(rr,key=lambda r:hashlib.sha256((order+':'+r['canonical']+':'+r['dimension']).encode()).hexdigest())
    for start in range(0,len(ordered),m):sessions.append({'track':track,'m':m,'order':order,'session':start//m,'tasks':[r['prompt_id'] for r in ordered[start:start+m]],'actual_tasks':len(ordered[start:start+m])})
   for n in sorted({s['actual_tasks'] for s in sessions if s['track']==track and s['m']==m}):
    if n not in witnesses:witnesses[n]=representative(n)
    q=witnesses[n];laws={'independent':[(v,class_probability(v)) for v in partitions(n)],'moment':[(tuple(v),F(p)) for v,p in zip(q['attaining_occupancies'],q['attaining_probabilities'])],
    'one_reviewer_roster':[((0,0,0,0,n),F(1))],'census':[((n,n,n,n,n),F(1))]}
    for method,law in laws.items():
     assert sum(p for v,p in law)==1
     activation=Counter();maxload=Counter();costs=[F(0)]*4;work=[]
     fees=[[F(1)]*5]+[[F(2)**(int(hashlib.sha256(f'fee:{seed}:{p}'.encode()).hexdigest(),16)%3-1) for p in people] for seed in [20261203,20261204,20261205]]
     for v,p in law:
      activation[sum(x>0 for x in v)]+=p;maxload[max(v)]+=p
      for perm in perms:
       for j,fee in enumerate(fees):costs[j]+=p/F(120)*sum(fee[perm[i]] for i,x in enumerate(v) if x)
     mean=sum(F(k)*p for k,p in activation.items());queries=5*n if method=='census' else n
     resource.append({'track':track,'registered_m':m,'actual_m':n,'method':method,'queries':queries,'expected_activations':float(mean),'exact_mean':str(mean),'capacity':max(activation),'max_personal_load':max(maxload),
     'activation_distribution':{str(k):str(p) for k,p in activation.items()},'maxload_distribution':{str(k):str(p) for k,p in maxload.items()},
     'overflow_at_budgets_1_to_5':[float(sum(p for k,p in activation.items() if k>B)) for B in range(1,6)],
     'personal_limit_feasibility':[float(sum(p for k,p in maxload.items() if k<=L)) for L in range(1,n+1)],'expected_activation_fee_scenarios':list(map(float,costs)),
     'total_cost_query1_fixed0_1_5':[float(queries+f*mean) for f in [0,1,5]],'fee_unit':'illustrative prespecified activation units, not observed money'})
 write(out/'ALL_RESOURCE_DISTRIBUTIONS.json',resource);write(out/'SESSION_ASSIGNMENTS.json',sessions)
 # Independent sampler checks draw component, then independent uniform reviewer/task permutations.
 rng=np.random.default_rng(20261203)
 for n,w in witnesses.items():
  for _ in range(100):
   k=int(rng.choice(len(w['attaining_probabilities']),p=list(map(lambda p:float(F(p)),w['attaining_probabilities']))));v=w['attaining_occupancies'][k];route=rng.permutation(np.repeat(rng.permutation(5),v))
   assert len(route)==n and max(Counter(route).values())<=w['load_limit'] and len(set(route))<=w['capacity_limit']
 mc=[];diagnostics=[];moment_errors=[]
 for track,briefs in complete.items():
  j=5 if track=='aesthetics' else 4;nums=list(compositions(4,j));den=[4]*len(nums)
  if j==5:nums.append((1,)*j);den.append(j)
  nums=np.array(nums,dtype=int);den=np.array(den);assert len(nums)==(71 if j==5 else 35)
  assignments=np.array(list(product(range(5),repeat=j)),dtype=np.int8);p0=np.full(len(assignments),1/len(assignments));p1=assignment_probabilities(assignments,witnesses[j]);p2=np.array([1/5 if len(set(v))==1 else 0 for v in assignments]);assert abs(p2.sum()-1)<1e-12
  for bi,brief in enumerate(briefs):
   brief=sorted(brief,key=lambda r:r['dimension']);values=np.array([r['borda3'] for r in brief]);observed=values[np.arange(j)[None,:],assignments];sums=values.sum(1);center=sums/5;flat=observed.reshape(len(assignments),-1)/3
   mean0=p0@flat;cov0=(flat.T*p0)@flat-np.outer(mean0,mean0)
   means=p1@flat;cov1=(flat.T*p1)@flat-np.outer(means,means);err=max(float(abs(means-mean0).max()),float(abs(cov1-cov0).max()));assert err<2e-13;moment_errors.append(err)
   ref=nums@sums;refmax=ref.max(1);sample_scores=np.einsum('sjk,wj->swk',observed,nums,optimize=True);chosen=np.argmax(sample_scores,axis=2);selected=ref[np.arange(len(nums))[None,:],chosen]
   regret=(refmax[None,:]-selected)/(15*den[None,:]);optimal=selected==refmax[None,:];squared=((sample_scores/(3*den[None,:,None])-ref[None,:,:]/(15*den[None,:,None]))**2).mean(2)
   for method,p in [('independent',p0),('moment',p1),('one_reviewer_roster',p2)]:
    for wi,num in enumerate(nums):mc.append({'track':track,'canonical':brief[0]['canonical'],'split':brief[0]['split'],'dimensions':[r['dimension'] for r in brief],'weight_numerators':num.tolist(),'weight_denominator':int(den[wi]),'weight_id':wi,'method':method,
     'expected_regret':float(p@regret[:,wi]),'probability_full_panel_optimal':float(p@optimal[:,wi]),'linear_score_mse':float(p@squared[:,wi]),'queries':j,'expected_activations':5*(1-(4/5)**j) if method=='independent' else float(F(witnesses[j]['exact_mean'])) if method=='moment' else 1.})
   median=np.sort(values,axis=1)[:,2,:]/3
   target_max=float(center[:,0].max()/3);adaptive=observed[:,:,0].max(1)/3
   diagnostics.append({'track':track,'canonical':brief[0]['canonical'],'median_plugin_bias_mean_abs':float(abs(center/3-median).mean()),'median_plugin_bias_max_abs':float(abs(center/3-median).max()),'max_criterion_complete_target_first_generator':target_max,
   'max_criterion_plugin_bias_independent':float(p0@adaptive-target_max),'max_criterion_plugin_bias_moment':float(p1@adaptive-target_max),'fixed_generator':models[0]})
  print(json.dumps({'track':track,'complete_briefs':len(briefs),'weights':len(nums),'mcdm_rows':len(mc)}),flush=True)
 write(out/'MCDM_ALL_BRIEF_WEIGHT_RESULTS.json',mc);write(out/'NONLINEAR_TARGET_DIAGNOSTICS.json',diagnostics)
 summary=[]
 for track in complete:
  for method in ['independent','moment','one_reviewer_roster']:
   rr=[r for r in mc if r['track']==track and r['method']==method];summary.append({'track':track,'method':method,'briefs':len(complete[track]),'weight_count':71 if track=='aesthetics' else 35,'mean_regret':float(np.mean([r['expected_regret'] for r in rr])),'mean_mse':float(np.mean([r['linear_score_mse'] for r in rr])),'mean_probability_optimal':float(np.mean([r['probability_full_panel_optimal'] for r in rr]))})
 paired=[]
 for a,b in zip(mc[0:0],mc[0:0]):pass
 by=defaultdict(dict)
 for r in mc:by[r['canonical'],r['weight_id']][r['method']]=r
 for key,r in by.items():
  diff=r['moment']['expected_regret']-r['independent']['expected_regret'];assert abs(r['moment']['linear_score_mse']-r['independent']['linear_score_mse'])<2e-13
  paired.append(diff)
 result={'passed':True,'valid_criterion_tasks':len(tasks),'excluded_prompt_ids':[r['prompt_id'] for r in excluded],'ranking_query_responses':len(tasks)*5,'complete_briefs':{k:len(v) for k,v in complete.items()},'model_order':models,
 'resource_rows':len(resource),'session_rows':len(sessions),'exact_mcdm_rows':len(mc),'maximum_full_covariance_error':max(moment_errors),'summary':summary,
 'regret_moment_lower_equal_higher':[sum(x< -1e-13 for x in paired),sum(abs(x)<=1e-13 for x in paired),sum(x>1e-13 for x in paired)],
 'protocol_sha256':registration['sha256'],'source_code_sha256':sha(Path(__file__)),'scope':'exact fixed finite-panel external replay, no new people and no predictive generalization claim'}
 write(out/'SUMMARY.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
