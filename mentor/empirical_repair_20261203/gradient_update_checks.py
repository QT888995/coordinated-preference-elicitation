"""Exact finite-law raw-gradient and nonlinear-update checks on actual theta0 features."""
from pathlib import Path
from itertools import product
import os,json,hashlib
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1]
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def compress(coeff,p):
 unique,inverse=np.unique(coeff,axis=0,return_inverse=True);weight=np.bincount(inverse,weights=p,minlength=len(unique));keep=weight>0
 return unique[keep],weight[keep]/weight[keep].sum()
def main():
 registration=read(BASE/'STAGE1_PROTOCOL.registered.json');assert registration['protocol_sha256']==sha(BASE/'STAGE1_PROTOCOL.md')
 old=ROOT/'mentor/training_research';receipt=read(old/'features/reference_receipt.json');assert receipt['passed']
 batch=read(ROOT/'round12/results/training_batches.json')['batches'][0];ix=batch['indices'];assert batch['batch_id']=='b000'
 rows=[json.loads(l) for l in (old/'tokens/train.jsonl').open(encoding='utf-8')];votes=np.array([[rows[i]['votes_by_role'][r] for r in ['expert','normal']] for i in ix]);delta=np.diff(votes,axis=2)[:,:,0].T.astype(int)
 h=np.load(old/'features/train_logit_gradients.f32.npy',mmap_mode='r')[ix].astype(np.float64);assert h.shape==(8,540672)
 complete=(.5-votes.mean((1,2)))@h/8;basis=-h/32;gram=basis@basis.T
 independent=np.array(list(product([-1,1],repeat=8)),dtype=np.int8);weights={};laws={};moments={}
 with np.load(ROOT/'round12/results/training_laws.npz') as archive:
  for role,j in [('expert',0),('normal',1)]:
   a=archive[f'b000_{role}__signs'];p=archive[f'b000_{role}__p__covariance_preserving'];keep=p>1e-14;a=a[keep];p=p[keep];p=p/p.sum()
   assert np.max(abs(p@a))<1e-9 and np.max(abs((a.T*p)@a-np.eye(8)))<1e-9
   laws[role]=(a,p);moments[role]={'first_max_abs':float(np.max(abs(p@a))),'second_max_abs':float(np.max(abs((a.T*p)@a-np.eye(8))))}
 for name,(ae,pe),(an,pn) in [('independent',(independent,np.full(256,1/256)),(independent,np.full(256,1/256))),('covariance_preserving',laws['expert'],laws['normal'])]:
  coeff=(ae[:,None,:]*delta[0]+an[None,:,:]*delta[1]).reshape(-1,8);p=(pe[:,None]*pn[None,:]).reshape(-1);weights[name]=compress(coeff,p)
 del h
 results=[];mean_vectors={};columns=np.linspace(0,540671,32,dtype=int)
 for name,(coeff,p) in weights.items():
  models=[('sgd_unclipped',None),('sgd_clip1',1.),('sgd_clip0.1',.1),('sgd_clip0.01',.01),('adam_clip1',1.),('adam_clip0.1',.1),('adam_clip0.01',.01)]
  accum={key:{'mean':np.zeros(540672),'second':0.,'projected_second':np.zeros((32,32)),'clipped_probability':0.} for key,_ in models};normmin=float('inf');normmax=0
  for start in range(0,len(p),16):
   g=complete[None,:]+coeff[start:start+16]@basis;w=p[start:start+16];norm=np.linalg.norm(g,axis=1);normmin=min(normmin,float(norm.min()));normmax=max(normmax,float(norm.max()))
   for key,clip in models:
    u=g if clip is None else g*np.minimum(1,clip/np.maximum(norm,1e-300))[:,None]
    if key.startswith('adam'):u=u/(np.abs(u)+1e-8)
    u=-1e-4*u;row=accum[key];row['mean']+=w@u;row['second']+=float(w@(u*u).sum(1));projected=u[:,columns];row['projected_second']+=(projected.T*w)@projected
    if clip is not None:row['clipped_probability']+=float(w@(norm>clip))
  for key,_ in models:
   row=accum[key];mu=row['mean'];mean_vectors[name+'__'+key]=mu
   results.append({'law':name,'update':key,'distinct_label_coefficient_routes':len(p),'original_joint_routes':65536 if name=='independent' else len(laws['expert'][1])*len(laws['normal'][1]),
    'mean_update_norm':float(np.linalg.norm(mu)),'update_covariance_trace':row['second']-float(mu@mu),'projected_covariance':(row['projected_second']-np.outer(mu[columns],mu[columns])).tolist(),
    'probability_clipping_active':row['clipped_probability'],'raw_gradient_norm_range':[normmin,normmax],
    'mean_update_difference_from_independent':float(np.linalg.norm(mu-mean_vectors['independent__'+key])) if name!='independent' else 0})
  print(json.dumps({'law':name,'unique_gradient_routes':len(p),'gradient_norm_min':normmin,'gradient_norm_max':normmax}),flush=True)
 a=next(r for r in results if r['law']=='independent' and r['update']=='sgd_unclipped');b=next(r for r in results if r['law']=='covariance_preserving' and r['update']=='sgd_unclipped')
 assert b['mean_update_difference_from_independent']<1e-10 and abs(a['update_covariance_trace']-b['update_covariance_trace'])<1e-10
 # Minimal synthetic fixture: equal first/second scalar moments, unequal clipped means.
 fixture={'independent_like':{'g':[-2,0,2],'p':[.25,.5,.25]},'moment_match':{'g':[-1,2],'p':[2/3,1/3]}}
 for r in fixture.values():
  x=np.array(r['g']);p=np.array(r['p']);r.update(mean=float(p@x),second=float(p@(x*x)),clip1_mean=float(p@np.clip(x,-1,1)),first_adam_mean=float(p@(x/(abs(x)+1e-8))))
 assert abs(fixture['independent_like']['mean']-fixture['moment_match']['mean'])<1e-12 and fixture['independent_like']['second']==fixture['moment_match']['second']
 np.savez_compressed(BASE/'results/gradient_update_mean_vectors.npz',**mean_vectors)
 result={'passed':True,'batch':batch,'theta0_receipt_sha256':sha(old/'features/reference_receipt.json'),'features_mmap_rows':ix,'gradient_dimension':540672,
 'role_laws_independently_drawn':True,'role_direction_moments':moments,'raw_covariance_operator_certificate':'Both role sign matrices have first moment zero and second moment I8; their independent product has I16. The fixed 16-column actual-gradient factor therefore gives identical full covariance operators.',
 'raw_sgd_mean_difference':b['mean_update_difference_from_independent'],'raw_sgd_covariance_trace_difference':b['update_covariance_trace']-a['update_covariance_trace'],
 'nonlinear_updates':results,'synthetic_moment_fixture':fixture,'synthetic_scope':'mathematical example, not measured human data','source_sha256':sha(Path(__file__))}
 (BASE/'results/GRADIENT_UPDATE_CHECKS.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
 print(json.dumps({'passed':True,'updates':[{k:v for k,v in r.items() if k not in ['projected_covariance']} for r in results]},indent=2))
if __name__=='__main__':main()
