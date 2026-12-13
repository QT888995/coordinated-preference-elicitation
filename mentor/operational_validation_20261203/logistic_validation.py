"""Fixed public soft-preference prediction using the already collected ranking bundles."""
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import os,json,hashlib,time
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
from scipy.special import expit
BASE=Path(__file__).resolve().parent;OLD=BASE.parents[1]/'mentor/empirical_repair_20261203';PAIRS=list(combinations(range(4),2))
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fit(x,y):
 p=x.shape[1];beta=np.zeros((p,6));penalty=np.r_[0.,np.ones(p-1)];objective=lambda b:float(np.sum(np.logaddexp(0,x@b)-y*(x@b))+.5*np.sum(penalty[:,None]*b*b))
 for iteration in range(100):
  probability=expit(x@beta);grad=x.T@(probability-y)+penalty[:,None]*beta
  if np.max(abs(grad))<1e-10:return beta,{'iterations':iteration,'gradient_max':float(np.max(abs(grad))),'objective':objective(beta)}
  direction=np.column_stack([np.linalg.solve(x.T@((probability[:,j]*(1-probability[:,j]))[:,None]*x)+np.diag(penalty),grad[:,j]) for j in range(6)]);old=objective(beta);scale=1.
  for step in range(40):
   candidate=beta-scale*direction
   if objective(candidate)<=old-1e-4*scale*float(np.sum(grad*direction))+1e-12:beta=candidate;break
   scale*=.5
  else:raise AssertionError('fixed Newton line search failed')
 raise AssertionError('fixed Newton convergence limit reached')
def main():
 started=time.perf_counter();reg=json.loads((BASE/'PROTOCOL.registered.json').read_text(encoding='utf-8'));assert reg['sha256']==sha(BASE/'PROTOCOL.md');alltasks=json.loads((OLD/'inputs/TASTE_VALID_TASKS.json').read_text(encoding='utf-8'));groups=defaultdict(list)
 for t in alltasks:groups[t['canonical']].append(t)
 tasks=sorted([t for g in groups.values() if len(g)==(5 if g[0]['track']=='aesthetics' else 4) for t in g],key=lambda t:(t['track'],t['canonical'],t['dimension']));ranks=np.array([r['borda3'] for r in tasks]);assert ranks.shape==(715,5,4) and np.all(np.sort(ranks,axis=2)==np.arange(4))
 labels=np.stack([ranks[:,:,a]>ranks[:,:,b] for a,b in PAIRS],axis=2).astype(float);full=labels.mean(1)
 with np.load(OLD/'results/linear_head/DESIGN_AND_FULL_TARGETS.npz') as z:x=z['features'].copy();train=z['train_indices'].copy();splits={k[:-8]:z[k].copy() for k in z.files if k.endswith('_indices') and k!='train_indices'};assert np.array_equal((ranks/3).mean(1),z['full_targets'])
 maprows={int(t):j for j,t in enumerate(train)};splitbriefs={k:sorted({tasks[i]['canonical'] for i in indices}) for k,indices in splits.items()};brief_indices={k:[[int(i) for i in indices if tasks[i]['canonical']==brief] for brief in splitbriefs[k]] for k,indices in splits.items()};assert len(splitbriefs['external-replay'])==60
 oldruns=json.loads((OLD/'results/linear_head/ALL_COLLECT_AND_FIT_RUNS.json').read_text(encoding='utf-8'));assert len(oldruns)==200;rows=[];saved={};out=BASE/'results/logistic';out.mkdir(exist_ok=True);full_reference={}
 for run in oldruns:
  yhat=np.zeros((len(train),6));borda=np.zeros((len(train),4))
  for obs in run['observed']:
   i=obs['task_index'];people=obs['reviewer_indices'];assert len(people)==run['r'] and len(set(people))==len(people);yhat[maprows[i]]=labels[i,people].mean(0);borda[maprows[i]]=(ranks[i,people]/3).mean(0)
  with np.load(OLD/'results/linear_head'/(run['name']+'.npz')) as z:assert np.array_equal(borda,z['collected_targets'])
  for model,features in [('criterion',x),('generator_pair_only',np.ones((len(tasks),1)))]:
   beta,optimization=fit(features[train],yhat);z=features@beta;probability=expit(z);ce=np.mean(np.logaddexp(0,z)-full*z,axis=1);mse=np.mean((probability-full)**2,axis=1);losses={}
   for split,indices in brief_indices.items():
    brief_ce=np.array([ce[ix].mean() for ix in indices]);brief_mse=np.array([mse[ix].mean() for ix in indices]);losses[split]={'ce':float(brief_ce.mean()),'mse':float(brief_mse.mean())}
    if split=='external-replay':saved[run['name']+'_'+model]=np.stack((brief_ce,brief_mse))
   np.savez_compressed(out/(run['name']+'_'+model+'.npz'),beta=beta,collected_pair_targets=yhat)
   row={k:run[k] for k in ['name','r','seed','method','query_budget','session_contact_events','sequence_realized_peak']};row.update(model=model,losses=losses,optimization=optimization);rows.append(row)
   if run['r']==5:full_reference[model]=losses
  if len(rows)%40==0:print(json.dumps({'actual_CPU_fits':len(rows)}),flush=True)
 aggregate=[];external='external-replay';delta=[]
 for r in range(1,6):
  for model in ['criterion','generator_pair_only']:
   for method in ['independent','moment']:
    rr=[z for z in rows if z['r']==r and z['model']==model and z['method']==method];assert len(rr)==20;aggregate.append({'r':r,'model':model,'method':method,'CE':float(np.mean([z['losses'][external]['ce'] for z in rr])),'MSE':float(np.mean([z['losses'][external]['mse'] for z in rr])),'design_seed_CE_range':[float(min(z['losses'][external]['ce'] for z in rr)),float(max(z['losses'][external]['ce'] for z in rr))],'query_budget':rr[0]['query_budget']})
  delta.append(np.mean([saved[f'r{r}_seed{seed}_moment_criterion']-saved[f'r{r}_seed{seed}_independent_criterion'] for seed in range(20261203,20261223)],axis=0))
 delta=np.stack(delta,axis=-1);assert delta.shape==(2,60,5);rng=np.random.default_rng(2026120329);bootstrap=np.empty((5000,2,5))
 for start in range(0,5000,100):ix=rng.integers(60,size=(100,60));bootstrap[start:start+100]=np.mean(delta[:,ix,:],axis=2).transpose(1,0,2)
 contrasts=[]
 for i,r in enumerate(range(1,6)):
  contrasts.append({'r':r,'CE_difference_coord_minus_independent':float(delta[0,:,i].mean()),'descriptive_simultaneous_95_CE_interval':np.quantile(bootstrap[:,0,i],[.005,.995]).tolist(),'MSE_difference_coord_minus_independent':float(delta[1,:,i].mean()),'descriptive_95_MSE_interval':np.quantile(bootstrap[:,1,i],[.025,.975]).tolist()})
 constant={'ce':float(np.log(2)),'mse':float(np.mean([np.mean((full[ix]-.5)**2) for ix in brief_indices[external]]))};np.savez_compressed(out/'EXTERNAL_BRIEF_LOSSES.npz',brief_ids=np.array(splitbriefs[external]),paired_differences=delta,**saved)
 report={'passed':True,'actual_fits':len(rows),'collection_records_reused':len(oldruns),'training_tasks':len(train),'external_briefs':60,'complete_panel_reference':full_reference,'constant_reference':constant,'aggregate':aggregate,'primary_contrasts':contrasts,'rows':rows,'objective':'sum of soft Bernoulli cross-entropies plus one half squared nonintercept coefficients; lambda1','six_pairs_count_as_six_queries':False,'data_status':'fixed public grouped replay; no new sealed confirmation','bootstrap_unit':'canonical brief; fixed twenty-fit average; descriptive intervals conditional on the public panel','final_risk_identity_claimed':False,'protocol_sha256':reg['sha256'],'wall_seconds':time.perf_counter()-started,'sources':{str(p.relative_to(BASE.parents[1])):sha(p) for p in [OLD/'inputs/TASTE_VALID_TASKS.json',OLD/'results/linear_head/ALL_COLLECT_AND_FIT_RUNS.json',OLD/'results/linear_head/DESIGN_AND_FULL_TARGETS.npz']}}
 (BASE/'results/LOGISTIC_VALIDATION.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k not in ['rows','sources']},indent=2))
if __name__=='__main__':main()
