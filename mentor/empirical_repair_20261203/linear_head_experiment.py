"""Fixed-feature ridge learning from actually collected finite-panel rankings."""
from pathlib import Path
from itertools import combinations
from collections import defaultdict
import os,hashlib,json
BASE=Path(__file__).resolve().parent
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8')
def main():
 protocol=BASE/'LINEAR_HEAD_ADDENDUM.md';reg=json.loads(protocol.with_suffix('.registered.json').read_text());assert reg['sha256']==sha(protocol)
 tasks=json.loads((BASE/'inputs/TASTE_VALID_TASKS.json').read_text(encoding='utf-8'));groups=defaultdict(list)
 for row in tasks:groups[row['canonical']].append(row)
 complete={k:v for k,v in groups.items() if len(v)==(5 if v[0]['track']=='aesthetics' else 4)};tasks=sorted([r for rr in complete.values() for r in rr],key=lambda r:(r['track'],r['canonical'],r['dimension']))
 categories=sorted({(r['track'],r['dimension']) for r in tasks});x=np.array([[1]+[int((r['track'],r['dimension'])==c) for c in categories] for r in tasks],dtype=float)
 values=np.array([r['borda3'] for r in tasks])/3;target=values.mean(1);train=np.array([i for i,r in enumerate(tasks) if r['split']=='training-design']);assert len(train)>10
 partitions={name:np.array([i for i,r in enumerate(tasks) if r['split']==name]) for name in ['training-design','development','external-replay']};models={'criterion_head':x,'generator_only':np.ones((len(tasks),1))};maprows={index:t for t,index in enumerate(train)};order={}
 for track in ['aesthetics','descriptions']:order[track]=sorted([i for i in train if tasks[i]['track']==track],key=lambda i:hashlib.sha256(('head-order:'+tasks[i]['canonical']+':'+tasks[i]['dimension']).encode()).hexdigest())
 maps={};expectation=[]
 for name,features in models.items():
  xt=features[train];penalty=np.eye(xt.shape[1]);penalty[0,0]=0;linear=np.linalg.solve(xt.T@xt+penalty,xt.T);theta=linear@target[train];maps[name]=(features,linear)
  for split,indices in partitions.items():
   counts=CounterLike(tasks,indices);weights=np.array([1/(len(counts)*counts[tasks[i]['canonical']]) for i in indices]);hat=features[indices]@theta;bias=float(weights@((hat-target[indices])**2).mean(1));influence=features[indices]@linear
   for r in range(1,6):
    variance=((values[train]-target[train,None,:])**2).mean(1).mean(1)*(5-r)/(4*r);noise=float(weights@((influence*influence)@variance))
    expectation.append({'head':name,'split':split,'r':r,'complete_census_head_mse':bias,'exact_sampling_mse':noise,'exact_expected_total_mse':bias+noise,'independent_and_moment_equal':True})
 def metric(pred,indices):
  count=CounterLike(tasks,indices);return float(np.mean([np.mean([((pred[i]-target[i])**2).mean() for i in indices if tasks[i]['canonical']==key]) for key in count]))
 baseline=[{'split':split,'constant_half_mse':metric(np.full_like(target,.5),indices),'briefs':len(CounterLike(tasks,indices)),'criterion_tasks':len(indices)} for split,indices in partitions.items()]
 laws={r:json.loads((BASE/'inputs'/f'FIVE_TASK_BUDGET_{r}_LAW.json').read_text()) for r in range(1,6)};out=BASE/'results/linear_head';out.mkdir(exist_ok=True);assert not (out/'SUMMARY.json').exists();runs=[]
 for r in range(1,6):
  subsets=np.array(list(combinations(range(5),r)))
  for seed in range(20261203,20261223):
   for mi,method in enumerate(['independent','moment']):
    yhat=np.zeros((len(train),4));observed=[];contacts=[];maxload=0;ids=set()
    for ti,(track,indices) in enumerate(order.items()):
     for start in range(0,len(indices),5):
      selected=indices[start:start+5];rng=np.random.default_rng(np.random.SeedSequence([seed,r,ti,start//5,mi,177]))
      if method=='independent':route=subsets[rng.integers(len(subsets),size=len(selected))]
      else:
       law=laws[r];u=int(rng.integers(law['denominator']));cum=0
       for row in law['routes']:
        cum+=row['integer_weight']
        if u<cum:route=np.array(row['route'][:len(selected)]);break
      active=set();load=defaultdict(int)
      for index,people in zip(selected,route):
       yhat[maprows[index]]=values[index,people].mean(0);who=[tasks[index]['people'][int(p)] for p in people];observed.append({'task_index':int(index),'reviewer_indices':list(map(int,people))});active.update(who);ids.update(who)
       for person in who:load[person]+=1
      contacts.append(len(active));maxload=max(maxload,max(load.values()))
    fitted={}
    for name,(features,linear) in maps.items():
     theta=linear@yhat;pred=features@theta;fitted[name]={split:metric(pred,indices) for split,indices in partitions.items()}
    name=f'r{r}_seed{seed}_{method}';np.savez_compressed(out/(name+'.npz'),collected_targets=yhat)
    runs.append({'name':name,'r':r,'seed':seed,'method':method,'query_budget':r*len(train),'session_contact_events':sum(contacts),'sequence_realized_peak':max(contacts),'maximum_personal_session_load':maxload,'different_ids':len(ids),'fits':fitted,'observed':observed})
  print(json.dumps({'r':r,'collected_design_runs':len(runs),'linear_fits':2*len(runs)}),flush=True)
 write(out/'ALL_COLLECT_AND_FIT_RUNS.json',runs);write(out/'EXACT_RISK_PROPAGATION.json',expectation);np.savez_compressed(out/'DESIGN_AND_FULL_TARGETS.npz',features=x,full_targets=target,train_indices=train,**{k+'_indices':v for k,v in partitions.items()})
 result={'passed':True,'registered_seeds':20,'collection_runs':len(runs),'actual_linear_fits':2*len(runs),'training_criterion_tasks':len(train),'complete_briefs':len(complete),'feature_categories':categories,'lambda_nonintercept':1,'baseline':baseline,'exact_external_risks':[r for r in expectation if r['split']=='external-replay'],'protocol_sha256':reg['sha256'],'source_code_sha256':sha(Path(__file__))};write(out/'SUMMARY.json',result);print(json.dumps({k:v for k,v in result.items() if k!='exact_external_risks'},indent=2))
def CounterLike(tasks,indices):
 result=defaultdict(int)
 for i in indices:result[tasks[i]['canonical']]+=1
 return result
if __name__=='__main__':main()
