"""Certified endpoint characters with sparse affine-inactivity evaluation."""
from pathlib import Path
from fractions import Fraction as F
import os,time,hashlib,ctypes,json
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
BASE=Path(__file__).resolve().parent
def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
def q2(d):return F(d,d+1) if d%2 else F(d+1,d+2) if d else F(0)
def memory():
 class M(ctypes.Structure):_fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ['peak_ws','ws','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile']]
 current=ctypes.windll.kernel32.GetCurrentProcess;current.restype=ctypes.c_void_p;get=ctypes.windll.psapi.GetProcessMemoryInfo;get.argtypes=[ctypes.c_void_p,ctypes.POINTER(M),ctypes.c_ulong];get.restype=ctypes.c_int
 x=M();x.cb=ctypes.sizeof(x);assert get(current(),ctypes.byref(x),x.cb)
 return {'peak_working_set_bytes':x.peak_ws,'working_set_bytes':x.ws,'peak_commit_bytes':x.peak_pagefile}
def seed_solutions(rows,k):
 basis={}
 for c,b in rows:
  c=int(c);b=int(b)
  while c:
   p=c.bit_length()-1
   if p in basis:c^=basis[p][0];b^=basis[p][1]
   else:basis[p]=(c,b);break
  if not c and b:return np.empty(0,dtype=np.uint32)
 order=sorted(basis);part=0
 for p in order:
  c,b=basis[p]
  if ((c&part).bit_count()&1)^b:part^=1<<p
 seeds=np.array([part],dtype=np.uint32)
 for f in range(k):
  if f in basis:continue
  v=1<<f
  for p in order:
   if (basis[p][0]&v).bit_count()&1:v^=1<<p
  seeds=np.concatenate((seeds,seeds^v))
 return seeds
class Design:
 def __init__(self,edges,n):
  self.edges=np.asarray(edges,dtype=np.int32);self.n=n;self.m=len(edges);self.k=self.m.bit_length();self.N=1<<self.k;self.inc=[[] for _ in range(n)]
  for t,(u,v) in enumerate(self.edges):self.inc[int(u)].append((t,1));self.inc[int(v)].append((t,0))
  self.degree=np.array([len(x) for x in self.inc]);assert self.degree.min()>0 and np.all(self.edges[:,0]!=self.edges[:,1])
 def inactive(self,v,codes,flips):return seed_solutions(((codes[e],b^int(flips[e])) for e,b in self.inc[v]),self.k)
 def certify(self,codes,flips):
  assert len(set(map(int,codes)))==self.m and int(np.min(codes))>0 and int(np.max(codes))<self.N
  sets=[self.inactive(v,codes,flips) for v in range(self.n)];inactive=np.zeros(self.N,dtype=np.int32)
  for s in sets:inactive[s]+=1
  return sets,inactive
 def optimize(self,codes,flips,initial,method,fees,seed,seconds=10.,proposals=1000):
  assert np.issubdtype(fees.dtype,np.integer) and fees.min()>0,'Fees are positive integer half-units, not currency floats.'
  started=time.perf_counter();cpu=time.process_time();rng=np.random.default_rng(seed);codes=codes.copy();flips=flips.copy();sets=initial[0].copy();inactive=initial[1].copy();used=set(map(int,codes));fee_num=self.N*int(sum(fees))-sum(int(f)*len(s) for f,s in zip(fees,sets));score=(self.n-int(inactive.min()),fee_num)
  priority=self.degree[self.edges].sum(1) if method=='degree_greedy' else fees[self.edges].sum(1);order=np.argsort(-priority,kind='stable');accepted=0;tried=0
  for step in range(proposals):
   if time.perf_counter()-started>=seconds:break
   i=int(order[step%self.m]) if method!='graph_aware' else int(rng.integers(self.m));changed=[i];oldcode={i:int(codes[i])};oldflip=int(flips[i]);op=rng.random() if method=='graph_aware' else 0.
   if op<.5:flips[i]^=1
   elif op<.75 or self.m==self.N-1:
    j=int(rng.integers(self.m-1));j+=j>=i;changed.append(j);oldcode[j]=int(codes[j]);codes[i],codes[j]=codes[j],codes[i]
   else:
    c=int(rng.integers(1,self.N))
    while c in used:c=int(rng.integers(1,self.N))
    codes[i]=c
   affected=np.unique(self.edges[changed]);newsets={int(v):self.inactive(int(v),codes,flips) for v in affected};new_num=fee_num
   for v,s in newsets.items():inactive[sets[v]]-=1;inactive[s]+=1;new_num+=int(fees[v])*(len(sets[v])-len(s))
   candidate=(self.n-int(inactive.min()),new_num);tried+=1
   if candidate<=score:
    for v,s in newsets.items():sets[v]=s
    if op>=.75 and len(changed)==1:used.remove(oldcode[i]);used.add(int(codes[i]))
    score=candidate;fee_num=new_num;accepted+=1
   else:
    for v,s in newsets.items():inactive[s]-=1;inactive[sets[v]]+=1
    for e,c in oldcode.items():codes[e]=c
    flips[i]=oldflip
  return codes,flips,sets,inactive,{'optimization_wall_seconds':time.perf_counter()-started,'optimization_cpu_seconds':time.process_time()-cpu,'proposals':tried,'accepted':accepted,'time_budget_seconds':seconds,'time_limit_reached':tried<proposals}
def route(codes,flips,seed):
 z=codes&np.uint32(seed);z^=z>>16;z^=z>>8;z^=z>>4;z^=z>>2;z^=z>>1
 return ((z&1)^flips).astype(np.int8)
def independent_cap(n,edges):
 parent=list(range(n));size=[1]*n;counts=[0]*n
 def find(v):
  while parent[v]!=v:parent[v]=parent[parent[v]];v=parent[v]
  return v
 for u,v in edges:
  a,b=find(int(u)),find(int(v))
  if a!=b:parent[b]=a;size[a]+=size[b];counts[a]+=counts[b]
  counts[a]+=1
 return sum(min(size[v],counts[v]) for v in range(n) if parent[v]==v)
def make_graph(family,n,m,seed):
 rng=np.random.default_rng(seed);edges=[(i,(i+1)%n) for i in range(n)]
 if family=='regular':
  assert 2*m%n==0
  for _ in range(2*m//n-2):p=rng.permutation(n);edges.extend(zip(p[::2].tolist(),p[1::2].tolist()))
 else:
  weights=(rng.pareto(1.5,n)+1) if family=='heavy_tail' else np.ones(n);weights/=sum(weights)
  while len(edges)<m:
   u=int(rng.choice(n,p=weights)) if family=='heavy_tail' else int(rng.integers(n))
   if family=='modular' and rng.random()>=.05:
    lo=(u//64)*64;v=int(rng.integers(lo,min(lo+64,n)))
   else:v=int(rng.choice(n,p=weights)) if family=='heavy_tail' else int(rng.integers(n))
   if u!=v:edges.append((u,v))
 edges=np.sort(np.array(edges,dtype=np.int32),axis=1);assert len(edges)==m
 return edges
def selfcheck():
 for k in range(1,7):
  rng=np.random.default_rng(200+k)
  for _ in range(20):
   rows=[(int(rng.integers(1,1<<k)),int(rng.integers(2))) for j in range(5)];actual=sorted(map(int,seed_solutions(rows,k)));expected=[s for s in range(1<<k) if all(((s&c).bit_count()&1)==b for c,b in rows)];assert actual==expected
 edges=np.array([[0,1],[0,2],[1,2],[2,3]],dtype=np.int32);d=Design(edges,4);c=np.array([1,2,3,4],dtype=np.uint32);f=np.array([0,1,0,1],dtype=np.int8);sets,counts=d.certify(c,f);bits=np.array([route(c,f,s) for s in range(d.N)]);a=2*bits-1;assert np.array_equal(a.sum(0),np.zeros(4)) and np.array_equal(a.T@a,d.N*np.eye(4))
 active=np.array([len(set(edges[np.arange(4),r])) for r in bits]);assert np.array_equal(4-counts,active)
 c2,f2,sets2,inactive2,_=d.optimize(c,f,(sets,counts),'graph_aware',np.ones(4,dtype=int),3,proposals=100);other=d.certify(c2,f2);assert np.array_equal(other[1],inactive2)
 assert independent_cap(4,edges)==4
 fees=np.array([1,2,4,1]);c2,f2,sets2,inactive2,_=d.optimize(c,f,(sets,counts),'fee_greedy',fees,3,proposals=100);actual=np.array([sum(fees[list(set(edges[np.arange(4),route(c2,f2,s)]))])/2 for s in range(d.N)]);expected=sum(int(v)*(1-len(ss)/d.N)/2 for v,ss in zip(fees,sets2));assert actual.mean()==expected
 assert memory()['peak_working_set_bytes']>0
 return {'passed':True,'affine_systems_exhaustively_checked':120,'complete_small_seed_distribution_checked':True,'incremental_updates_match_rebuild':True,'half_unit_fee_enumeration_matches':True,'Windows_memory_API_passed':True}
if __name__=='__main__':write(BASE/'results/CHARACTER_SELFCHECK.json',selfcheck());print('selfcheck passed')
