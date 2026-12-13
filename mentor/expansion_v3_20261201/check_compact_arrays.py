"""Independent bit/field reconstruction of all480 compact-ablation laws and actual unions."""
from fractions import Fraction as F
from itertools import product
import hashlib,json
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def multiply(a,b):
    value=0
    for bit in range(2):
        if b&(1<<bit):value^=a<<bit
    return value^7 if value&4 else value


def binary_table(bases):
    used=[v for a,b in bases for v in [a,b,a^b]]
    assert len(used)==len(set(used)) and all(0<v<128 for v in used)
    return np.array([[((state&a).bit_count()%2)+2*((state&b).bit_count()%2) for a,b in bases] for state in range(128)],dtype=np.int64)


def main():
    manifest=json.loads((ROOT/'round11/inputs/training_manifest.json').read_text(encoding='utf-8'))['rows']
    results=[];checked=0;route_count=0
    for directory in ['compact_structure','maximum41']:
        folder=BASE/directory;result=json.loads((folder/'result.json').read_text(encoding='utf-8'))
        assert digest(folder/'cases.jsonl')==result['cases_sha256'] and digest(folder/'geometry.json')==result['geometry_sha256']
        geo=json.loads((folder/'geometry.json').read_text(encoding='utf-8'))
        if directory=='maximum41':
            table=binary_table(geo['bases']);assert table.shape==(128,41)
            assert len(geo['internal_triples'])==9 and len({v for t in geo['internal_triples'] for v in t})==27
        else:
            compact=binary_table(geo['binary_bases']);points=list(product(range(4),repeat=4));codes=geo['gf4_codes']
            gf4=[]
            for point in points:
                row=[]
                for code in codes:
                    value=0
                    for a,b in zip(point,code):value^=multiply(a,b)
                    row.append(value)
                gf4.append(row)
            tables={'binary':compact,'gf4':np.array(gf4,dtype=np.int64)}
        cases=[json.loads(l) for l in (folder/'cases.jsonl').open(encoding='utf-8')]
        for case in cases:
            panels=[manifest[i]['pairs']['expert']+manifest[i]['pairs']['normal'] for i in case['indices']]
            assert all(len(set(p))==4 for p in panels)
            for law in case['laws']:
                source=table if directory=='maximum41' else tables[law['family']]
                selected=source[:,law['columns']]
                perms=np.array(law['permutations']);assert all(sorted(p)==[0,1,2,3] for p in perms.tolist())
                omit=perms[np.arange(32)[None,:],selected];n=len(omit)
                onehot=np.eye(4,dtype=np.int64)[omit].reshape(n,128)
                expected=np.full((128,128),n//16,dtype=np.int64)
                for t in range(32):expected[4*t:4*t+4,4*t:4*t+4]=(n//4)*np.eye(4,dtype=np.int64)
                assert np.array_equal(onehot.T@onehot,expected)
                contacts=[]
                for omitted in omit:
                    people={p for panel,j in zip(panels,omitted) for k,p in enumerate(panel) if k!=j}
                    contacts.append(len(people))
                assert contacts==law['contacts_by_route'] and max(contacts)==law['capacity']
                assert F(sum(contacts),n)==F(law['mean_contacts_exact'])
                checked+=1;route_count+=n
        results.append({'directory':directory,'result_sha256':digest(folder/'result.json'),'cases':len(cases)})
    assert checked==480 and route_count==81920
    result={'passed':True,'laws':checked,'complete_paths':route_count,'all_categorical_moments_and_unions_exact':True,
        'maximum_binary_template_pool_verified':41,'minimum_uniform_binary_seed_rows_for_32_questions':128,
        'arbitrary_orthogonal_array_minimum_claimed':False,'source_results':results,'checker_sha256':digest(Path(__file__)),
        'actual_votes_or_scores_used':False}
    with (BASE/'COMPACT_INDEPENDENT_CHECK.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
