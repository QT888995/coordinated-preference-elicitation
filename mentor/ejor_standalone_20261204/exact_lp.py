"""Rational reconstruction of small finite-law LPs using the existing Fraction solver."""
from pathlib import Path
from fractions import Fraction as F
import os,sys,time,math,warnings,json
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
from scipy.optimize import linprog,OptimizeWarning
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1]
from fraction_solver import solve_fraction
def rational(v):return F(float(v)).limit_denominator(10**8)
def recover_dual(ae,au,c,result):
 matrix=np.vstack((ae,au));guess=[rational(v) for v in np.r_[result.eqlin.marginals,result.ineqlin.marginals]];basis={};order=list(np.flatnonzero(result.x>1e-10))+list(np.flatnonzero(abs(result.lower.marginals)<1e-7));equations=[([F(int(v)) for v in matrix[:,j]],c[j]) for j in dict.fromkeys(order)]
 for i,v in enumerate(result.ineqlin.marginals):
  if abs(v)<1e-9:row=[F(0)]*len(guess);row[len(ae)+i]=F(1);equations.append((row,F(0)))
 for row,target in equations:
  for p in sorted(basis):
   if row[p]:scale=row[p];old,oldrhs=basis[p];row=[v-scale*w for v,w in zip(row,old)];target-=scale*oldrhs
  pivot=next((i for i,v in enumerate(row) if v),None)
  if pivot is None:assert target==0;continue
  scale=row[pivot];basis[pivot]=([v/scale for v in row],target/scale)
  if len(basis)==len(guess):break
 for p in sorted(basis,reverse=True):row,target=basis[p];guess[p]=target-sum(v*x for i,(v,x) in enumerate(zip(row,guess)) if i!=p)
 return guess[:len(ae)],guess[len(ae):]
def run(c,ae,b,au=None,bu=None):
 ae=np.array(ae,dtype=float);bb=np.array(b,dtype=float);se=np.maximum(1,np.maximum(np.max(abs(ae),axis=1),abs(bb)))
 if au is not None:
  au=np.array(au,dtype=float);ub=np.array(bu,dtype=float);su=np.maximum(1,np.maximum(np.max(abs(au),axis=1),abs(ub)))
 with warnings.catch_warnings():
  warnings.filterwarnings('ignore',message='Unrecognized options.*',category=OptimizeWarning)
  args=dict(c=np.array(c,dtype=float),A_eq=ae/se[:,None],b_eq=bb/se,A_ub=None if au is None else au/su[:,None],b_ub=None if au is None else ub/su,bounds=(0,None),method='highs',options={'time_limit':60,'threads':1,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
  result=linprog(**args)
  if result.status==4:
   original=result.message;args['options']['presolve']=False;result=linprog(**args)
   path=BASE/'logs/SOLVER_RETRIES.json';history=json.loads(path.read_text(encoding='utf-8')) if path.exists() else [];history.append({'columns':len(c),'initial_message':original,'retry_status':result.status,'retry_message':result.message,'change':'same scaled model without presolve; tolerances unchanged'});path.write_text(json.dumps(history,indent=2)+'\n',encoding='utf-8')
 if result.success:
  result.eqlin.marginals/=se
  if au is not None:result.ineqlin.marginals/=su
 return result
def certify(c,ae,b,au=None,bu=None):
 start=time.perf_counter();ae=np.array(ae,dtype=int);b=list(map(F,b));au=np.array(au if au is not None else np.empty((0,len(c))),dtype=int);bu=list(map(F,bu or []));c=list(map(F,c))
 if not c:
  assert b[0]==1
  return {'status':'infeasible','seconds':0.,'farkas':['-1']+['0']*(len(b)+len(bu)-1),'negative_rhs':'-1','all_column_slacks_nonnegative':True,'reason':'empty allowed support cannot normalize to one'}
 result=run(c,ae,b,au if len(au) else None,bu if bu else None);seconds=time.perf_counter()-start
 if not result.success:
  assert result.status==2,{'status':result.status,'message':result.message}
  # Farkas: Aeq' y + Aub' z >= 0, z >= 0, b'y + bub'z <= -1.
  matrix=np.hstack((ae.T,au.T));rhs=np.array(b+bu,dtype=float);rr=linprog(np.zeros(len(rhs)),A_ub=np.vstack((-matrix,rhs)),b_ub=np.r_[np.zeros(len(c)),-1],bounds=[(None,None)]*len(b)+[(0,None)]*len(bu),method='highs')
  assert rr.success;y=[rational(v) for v in rr.x];assert all(v>=0 for v in y[len(b):]);slack=[sum(F(int(matrix[j,i]))*v for i,v in enumerate(y)) for j in range(len(c))]
  repair=max(F(0),-min(slack));assert all(v==1 for v in ae[0])
  if repair:
   before=sum(v*w for v,w in zip(b+bu,y));y[0]+=repair;slack=[v+repair for v in slack]
   path=BASE/'logs/FARKAS_RECONSTRUCTION_REPAIRS.json';history=json.loads(path.read_text(encoding='utf-8')) if path.exists() else [];history.append({'columns':len(c),'normalization_shift':str(repair),'rhs_before':str(before),'rhs_after':str(sum(v*w for v,w in zip(b+bu,y))),'repair':'exact normalization-row shift; no feasibility tolerance changed'});path.write_text(json.dumps(history,indent=2)+'\n',encoding='utf-8')
  value=sum(v*w for v,w in zip(b+bu,y));assert min(slack)>=0 and value<0
  return {'status':'infeasible','seconds':seconds,'farkas':list(map(str,y)),'negative_rhs':str(value),'all_column_slacks_nonnegative':True}
 support=np.flatnonzero(result.x>1e-10);tight=[i for i in range(len(bu)) if abs(float(bu[i])-au[i]@result.x)<1e-7];matrix=ae[:,support].tolist()+au[tight][:,support].tolist();values=b+[bu[i] for i in tight];p=solve_fraction(matrix,values);assert all(v>0 for v in p)
 for row,target in zip(ae,b):assert sum(F(int(row[j]))*v for j,v in zip(support,p))==target
 for row,target in zip(au,bu):assert sum(F(int(row[j]))*v for j,v in zip(support,p))<=target
 dual=[rational(v) for v in result.eqlin.marginals];lam=[rational(v) for v in result.ineqlin.marginals];assert all(v<=0 for v in lam)
 den=math.lcm(*(v.denominator for v in c+dual+lam));cy=np.array([int(v*den) for v in c],dtype=object);y=np.array([int(v*den) for v in dual],dtype=object);z=np.array([int(v*den) for v in lam],dtype=object);slack=cy-ae.T.astype(object)@y
 if len(au):slack-=au.T.astype(object)@z
 primal=sum(c[j]*v for j,v in zip(support,p));bound=sum(v*w for v,w in zip(b,dual))+sum(v*w for v,w in zip(bu,lam));repaired=not all(v>=0 for v in slack) or primal!=bound
 if repaired:
  failure={'objective_sha256':__import__('hashlib').sha256(str(c).encode()).hexdigest(),'columns':len(c),'equality_rhs':list(map(str,b)),'inequality_rhs':list(map(str,bu)),'naive_dual':list(map(str,dual+lam)),'naive_objective':str(bound),'exact_primal':str(primal),'repair':'exact Gaussian reconstruction from complementary tight columns; all original inequalities rechecked'};path=BASE/'logs/DUAL_RECONSTRUCTION_REPAIRS.json';history=json.loads(path.read_text(encoding='utf-8')) if path.exists() else [];history.append(failure);path.write_text(json.dumps(history,indent=2)+'\n',encoding='utf-8')
  dual,lam=recover_dual(ae,au,c,result);assert all(v<=0 for v in lam);den=math.lcm(*(v.denominator for v in c+dual+lam));slack=np.array([int(v*den) for v in c],dtype=object)-ae.T.astype(object)@np.array([int(v*den) for v in dual],dtype=object)
  if len(au):slack-=au.T.astype(object)@np.array([int(v*den) for v in lam],dtype=object)
  bound=sum(v*w for v,w in zip(b,dual))+sum(v*w for v,w in zip(bu,lam))
 assert all(v>=0 for v in slack) and primal==bound
 return {'status':'optimal','seconds':seconds,'value':str(primal),'support':list(map(int,support)),'probabilities':list(map(str,p)),'equality_dual':list(map(str,dual)),'inequality_dual':list(map(str,lam)),'all_column_dual_slacks_nonnegative':True,'exact_primal_dual_equality':True,'dual_reconstruction_repaired':repaired}
if __name__=='__main__':
 assert certify([0,1],[[1,1]],[1])['value']=='0';assert certify([0],[[1],[1]],[1,0])['status']=='infeasible';assert certify([],np.empty((1,0),dtype=int),[1])['status']=='infeasible';print('LP rational selfcheck passed')
