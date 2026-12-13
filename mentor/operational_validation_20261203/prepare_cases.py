"""Outcome-free fixed native batches, complete graphs and one fitted topology family."""
from pathlib import Path
from collections import defaultdict,deque
import json,hashlib
import numpy as np
BASE=Path(__file__).resolve().parent
def key(task):return hashlib.sha256(f'task-order:{int(task)}'.encode()).digest()
def main():
 reg=json.loads((BASE/'PROTOCOL.registered.json').read_text(encoding='utf-8'));assert hashlib.sha256((BASE/'PROTOCOL.md').read_bytes()).hexdigest()==reg['sha256'];z=np.load(BASE/'inputs/NetEase_fixed_pairs.npz');tasks,pairs,caps,times=(z[x] for x in ['taskId','pairs','capability','first_completion_ms']);rows=[];signatures=set()
 def save(name,edges,source,trace=False,taskids=None):
  people=np.unique(edges);compact=np.searchsorted(people,edges).astype(np.int32);digest=hashlib.sha256(compact.tobytes()+(b'' if taskids is None else taskids.tobytes())).hexdigest()
  if digest in signatures:return
  signatures.add(digest);fees=np.array([2**(int(hashlib.sha256(f'fee:20261203:{source}:{int(v)}'.encode()).hexdigest(),16)%3) for v in people],dtype=np.int64);dest=BASE/'inputs/cases'/(name+'.npz');dest.parent.mkdir(exist_ok=True);np.savez_compressed(dest,edges=compact,source_person_ids=people,fee_units=fees,**({} if taskids is None else {'task_ids':taskids}));rows.append({'id':name,'input':str(dest.relative_to(BASE)),'source':source,'people':len(people),'queries':len(edges),'trace':trace,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()})
 for cap in sorted(set(caps)):
  indices=np.flatnonzero(caps==cap);indices=indices[np.argsort(np.array([key(t) for t in tasks[indices]],dtype='S32'),kind='stable')]
  for m in [32,128,512]:
   for bi in range(min(8,len(indices)//m)):
    chosen=indices[bi*m:(bi+1)*m];save(f'netease_c{cap}_m{m}_b{bi:02d}',pairs[chosen],'netease',trace=(m==512 and bi==0),taskids=tasks[chosen])
  if cap==69:
   months=times[indices].astype('datetime64[ms]').astype('datetime64[M]').astype(str)
   for month in sorted(set(months)):
    subset=indices[months==month]
    for bi in range(min(2,len(subset)//128)):
     chosen=subset[bi*128:(bi+1)*128];save(f'netease_c69_{month}_m128_b{bi:02d}',pairs[chosen],'netease',taskids=tasks[chosen])
   save('netease_cap69_full',pairs[indices],'netease',True,tasks[indices])
 indices=np.argsort(np.array([key(t) for t in tasks],dtype='S32'),kind='stable');save('netease_all_full',pairs[indices],'netease',True,tasks[indices])
 if len(indices)>=100000:chosen=indices[:100000];save('netease_hash100000',pairs[chosen],'netease',True,tasks[chosen])
 p=np.load(BASE/'inputs/Enron_topology_proxy.npz');edges=p['edges'];n=len(p['source_node_ids']);save('enron_proxy_full',edges,'enron_proxy',True)
 adjacency=[[] for _ in range(n)]
 for u,v in edges:adjacency[u].append(int(v));adjacency[v].append(int(u))
 order=[];seen=set()
 for root in range(n):
  if root in seen:continue
  seen.add(root);queue=deque([root])
  while queue:
   u=queue.popleft();order.append(u)
   for v in sorted(adjacency[u]):
    if v not in seen:seen.add(v);queue.append(v)
 block=np.empty(n,dtype=np.int32);block[order]=np.arange(n)//256;groups=defaultdict(list)
 for u,v in edges:
  a,b=int(block[u]),int(block[v]);u,v=int(u),int(v)
  if a>b:a,b=b,a;u,v=v,u
  groups[a,b].append((u,v))
 degree=np.bincount(edges.ravel(),minlength=n)
 for seed in [20261203,20261204,20261205]:
  rng=np.random.default_rng(seed);expanded=[];repairs=0
  for (a,b),ee in sorted(groups.items()):
   array=np.array(ee,dtype=np.int32)
   if a!=b:left=np.r_[array[:,0],array[:,0]+n];right=np.r_[array[:,1],array[:,1]+n];rng.shuffle(left);rng.shuffle(right);part=np.column_stack((left,right))
   else:
    stubs=np.r_[array.ravel(),array.ravel()+n];rng.shuffle(stubs);part=stubs.reshape(-1,2)
    for index in np.flatnonzero(part[:,0]==part[:,1]):
     if part[index,0]!=part[index,1]:continue
     u=part[index,0]
     for attempt in range(10000):
      j=int(rng.integers(len(part)))
      if j!=index and u not in part[j]:v,w=part[j];part[index]=(u,v);part[j]=(u,w);repairs+=1;break
     else:raise AssertionError('fixed block self-loop repair limit reached')
   assert not np.any(part[:,0]==part[:,1]);assert len(part)==2*len(ee);expanded.append(part)
  fitted=np.sort(np.vstack(expanded),axis=1);assert len(fitted)==2*len(edges) and np.array_equal(np.bincount(fitted.ravel(),minlength=2*n),np.tile(degree,2));expanded_blocks=block[fitted%n];actual=defaultdict(int)
  for a,b in np.sort(expanded_blocks,axis=1):actual[int(a),int(b)]+=1
  assert dict(actual)=={k:2*len(v) for k,v in groups.items()};save(f'enron_fitted2x_s{seed}',fitted,'synthetic_enron_fitted',True);rows[-1]['loop_repairs']=repairs
 (BASE/'inputs/CASE_REGISTRY.json').write_text(json.dumps({'registered_protocol_sha256':reg['sha256'],'cases':rows,'fee_rule':'SHA256 fee:20261203:source:person gives integer half-units1/2/4; stable within each source','fitted_graphs_are_observed_data':False},indent=2)+'\n',encoding='utf-8');print(json.dumps({'fixed_cases':len(rows),'trace_cases':sum(r['trace'] for r in rows),'sources':sorted({r['source'] for r in rows})}))
if __name__=='__main__':main()
