"""Known strength-two arrays and one graph-only assignment search for both template families."""
from itertools import combinations,permutations,product
import numpy as np

PERMUTATIONS=np.array(list(permutations(range(4))),dtype=np.int8)


def templates():
    mult=np.array([[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]],dtype=np.int8)
    codes=np.array([v for v in product(range(4),repeat=4) if any(v) and next(x for x in v if x)==1])
    points=np.array(list(product(range(4),repeat=4)));gf4=np.zeros((256,len(codes)),dtype=np.int8)
    for j in range(4):gf4^=mult[points[:,j,None],codes[None,:,j]]
    alpha=lambda x:((x<<1)^(37 if x&16 else 0))&31
    assert len({alpha(x) for x in range(32)})==len({x^alpha(x) for x in range(32)})==32
    bases=[(64+x,96+alpha(x)) for x in range(32)];remaining=set(range(1,32))
    while True:
        pair=next(((a,b) for a,b in combinations(sorted(remaining),2) if a^b in remaining),None)
        if pair is None:break
        a,b=pair;bases.append((a,b));remaining.difference_update([a,b,a^b])
    assert len({v for a,b in bases for v in [a,b,a^b]})==3*len(bases)
    parity=np.array([x.bit_count()%2 for x in range(128)],dtype=np.int8)
    compact=np.array([parity[np.arange(128)&a]+2*parity[np.arange(128)&b] for a,b in bases]).T
    for table in [gf4,compact]:
        n,p=table.shape
        for i in range(p):
            assert np.array_equal(np.bincount(table[:,i],minlength=4),np.full(4,n//4))
            for j in range(i):assert np.array_equal(np.bincount(4*table[:,i]+table[:,j],minlength=16),np.full(16,n//16))
    return {'gf4':gf4,'binary':compact},{'gf4_codes':codes.tolist(),'binary_bases':[list(v) for v in bases]}


def choices(table,columns,permutations):
    return permutations[np.arange(len(columns))[None,:],table[:,columns]]


def loads(omitted,ids):
    n=len(omitted);degrees=np.bincount(ids.ravel(),minlength=int(ids.max())+1)
    result=np.broadcast_to(degrees,(n,len(degrees))).copy()
    for t in range(len(ids)):result[np.arange(n),ids[t,omitted[:,t]]]-=1
    assert result.min()>=0 and np.all(result.sum(1)==3*len(ids))
    return result


def improve(table,ids,columns,permutations,rng):
    columns=columns.copy();permutations=permutations.copy();omitted=choices(table,columns,permutations)
    current=loads(omitted,ids);contacts=np.count_nonzero(current,axis=1);n=len(table);accepted=0
    for _ in range(500):
        cc=columns.copy();pp=permutations.copy();t=int(rng.integers(len(ids)));changed=[t];move=rng.random()
        if move<.5:
            options=PERMUTATIONS[np.any(PERMUTATIONS!=pp[t],axis=1)];pp[t]=options[int(rng.integers(len(options)))]
        elif move<.75:
            u=int(rng.integers(len(ids)-1));u+=u>=t;cc[t],cc[u]=cc[u],cc[t];changed.append(u)
        else:cc[t]=rng.choice(np.setdiff1d(np.arange(table.shape[1]),columns))
        proposed=choices(table,cc[changed],pp[changed]);affected=np.unique(ids[changed]);block=current[:,affected].copy()
        for j,t in enumerate(changed):
            block[np.arange(n),np.searchsorted(affected,ids[t,omitted[:,t]])]+=1
            block[np.arange(n),np.searchsorted(affected,ids[t,proposed[:,j]])]-=1
        updated=contacts+np.count_nonzero(block,axis=1)-np.count_nonzero(current[:,affected],axis=1)
        if (int(updated.max()),int(updated.sum()))<=(int(contacts.max()),int(contacts.sum())):
            columns,permutations=cc,pp;omitted[:,changed]=proposed;current[:,affected]=block;contacts=updated;accepted+=1
    assert np.array_equal(current,loads(choices(table,columns,permutations),ids))
    return columns,permutations,accepted
