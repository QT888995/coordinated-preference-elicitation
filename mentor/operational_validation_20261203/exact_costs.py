"""One fee-arithmetic convention for independent and finite-support laws."""
from collections import Counter
from fractions import Fraction as F
import numpy as np
from character_design import q2

def fee_moments(degree,fees):
    by_degree=Counter()
    for d,w in zip(degree,fees):by_degree[int(d)]+=int(w)
    independent=sum(F(w,2)*(1-F(1,1<<d)) for d,w in by_degree.items())
    lower=sum(F(w,2)*q2(d) for d,w in by_degree.items())
    return independent,lower

def catalog_cost(record,independent):
    # Complete character costs have integer half-unit numerators below 2**53.
    return independent if record['method']=='independent' else F(record['expected_fee'])

def input_costs(path,n,scenario):
    with np.load(path) as z:
        degree=np.bincount(z['edges'].ravel(),minlength=n);fees=np.full(n,2,dtype=np.int64) if scenario=='unit' else z['fee_units']
        return fee_moments(degree,fees)

if __name__=='__main__':
    ind,lower=fee_moments(np.array([1,2]),np.array([1,4]))
    assert ind==F(7,4) and lower==ind
    ind,_=fee_moments(np.array([200]),np.array([2]))
    assert float(ind)==1 and ind<F(1)
    assert catalog_cost({'method':'independent','expected_fee':1.},ind)<catalog_cost({'method':'random','expected_fee':1.},ind)
