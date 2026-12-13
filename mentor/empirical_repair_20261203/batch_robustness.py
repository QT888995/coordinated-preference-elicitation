"""Fixed input-only permutations and sizes, using the unchanged graph-only search."""
from pathlib import Path
from collections import Counter,defaultdict
import os,sys,json,hashlib
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1]
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
sys.path.insert(0,str(ROOT/'mentor/deeper_20261201'));from median_routing import CODES,omissions,loads,improve
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 protocol=BASE/'BATCH_ROBUSTNESS_PROTOCOL.md';reg=json.loads(protocol.with_suffix('.registered.json').read_text());assert reg['sha256']==sha(protocol)
 result=BASE/'results/BATCH_ROBUSTNESS_CASES.jsonl';assert not result.exists()
 mp=json.loads((ROOT/'round11/inputs/training_manifest.json').read_text(encoding='utf-8'))['rows'];ca=[json.loads(l) for l in (ROOT/'mentor/expansion_v3_20261201/theory_and_broader_data/results/community_cases.jsonl').open(encoding='utf-8')]
 scopes={'MultiPref':[(r['id'],r['pairs']['expert']+r['pairs']['normal']) for r in mp],'Community':[(t,p) for r in ca for t,p in zip(r['task_ids'],r['panels'])]};summary=defaultdict(list);count=0
 with result.open('x',encoding='utf-8') as f:
  for si,(scope,tasks) in enumerate(scopes.items()):
   assert len({t for t,p in tasks})==len(tasks)
   for order in [20261203,20261204]:
    ordered=sorted(tasks,key=lambda x:hashlib.sha256(f'{order}:{x[0]}'.encode()).hexdigest())
    for m in [16,32,64]:
     for start in range(0,len(ordered),m):
      batch=ordered[start:start+m];people=sorted({p for t,panel in batch for p in panel});index={p:i for i,p in enumerate(people)};ids=np.array([[index[p] for p in panel] for t,panel in batch]);degree=np.bincount(ids.ravel(),minlength=len(people));bi=start//m
      rr=[];cc=[]
      for t,panel in enumerate(ids):
       for p in panel:
        for slot in range(3):rr.append(p);cc.append(3*t+slot)
      matrix=csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(people),3*m));indcap=int(np.sum(maximum_bipartite_matching(matrix,perm_type='column')>=0));indmean=sum(1-4.**(-int(d)) for d in degree)
      laws=[]
      for method,seed in [('canonical',None),('random',20261203),('graph',20261203),('random',20261204),('graph',20261204)]:
       if method=='canonical':columns=np.arange(m);offset=np.zeros(m,dtype=int)
       else:
        rng=np.random.default_rng(np.random.SeedSequence([seed,order,si,m,bi]));columns=rng.choice(85,size=m,replace=False);offset=rng.integers(0,4,size=m)
        if method=='graph':columns,offset,_=improve(ids,columns,offset,rng)
       omit=omissions(CODES[columns],offset);onehot=np.eye(4,dtype=np.int64)[omit].reshape(256,-1);gram=onehot.T@onehot;expected=np.full(gram.shape,16,dtype=np.int64)
       for t in range(m):expected[4*t:4*t+4,4*t:4*t+4]=64*np.eye(4,dtype=np.int64)
       assert np.array_equal(onehot.sum(0),np.full(4*m,64)) and np.array_equal(gram,expected)
       w=loads(omit,ids);contacts=np.count_nonzero(w,axis=1);law={'method':method,'seed':seed,'columns':columns.tolist(),'offsets':offset.tolist(),'capacity':int(contacts.max()),'expected_contacts':float(contacts.mean()),'contacts_by_route':contacts.tolist()};laws.append(law)
       summary[(scope,order,m,method,seed)].append({'capacity':law['capacity'],'mean':law['expected_contacts'],'indcap':indcap,'indmean':indmean})
      f.write(json.dumps({'scope':scope,'order_seed':order,'size':m,'batch':bi,'task_ids':[t for t,p in batch],'panels':[p for t,p in batch],'people':len(people),'degree_histogram':dict(Counter(map(int,degree))),'independent_cap':indcap,'independent_mean':indmean,'laws':laws})+'\n');count+=1
     print(json.dumps({'scope':scope,'order':order,'size':m,'batches_so_far':count}),flush=True)
 rows=[]
 for (scope,order,m,method,seed),rr in summary.items():rows.append({'scope':scope,'order_seed':order,'size':m,'method':method,'seed':seed,'batches':len(rr),'sum_capacity':sum(r['capacity'] for r in rr),'sequence_peak':max(r['capacity'] for r in rr),'sum_mean_contacts':sum(r['mean'] for r in rr),'independent_sum_capacity':sum(r['indcap'] for r in rr),'independent_peak':max(r['indcap'] for r in rr),'independent_sum_mean':sum(r['indmean'] for r in rr),'batch_mean_lower_equal_higher':[sum(r['mean']<r['indmean']-1e-10 for r in rr),sum(abs(r['mean']-r['indmean'])<=1e-10 for r in rr),sum(r['mean']>r['indmean']+1e-10 for r in rr)]})
 (BASE/'results/BATCH_ROBUSTNESS_SUMMARY.json').write_text(json.dumps({'passed':True,'cases':count,'laws':count*5,'summary':rows,'protocol_sha256':reg['sha256'],'source_sha256':sha(Path(__file__))},indent=2)+'\n',encoding='utf-8');print(json.dumps({'complete':True,'batches':count,'laws':count*5}))
if __name__=='__main__':main()
