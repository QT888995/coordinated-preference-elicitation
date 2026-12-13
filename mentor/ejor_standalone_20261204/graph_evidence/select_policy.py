"""Select an entire certified law at a stated staffing budget before drawing its route seed."""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import argparse,json,hashlib
import numpy as np
from reproduce_network import configure_exact_serialization
BASE=Path(__file__).resolve().parent


def menu(case,start,fee_profile,budget,include_xor=True):
    configure_exact_serialization()
    registry=json.loads((BASE/'inputs/CASE_REGISTRY.json').read_text(encoding='utf-8'))['cases']
    assert start in [20261203,20261204] and fee_profile in ['unit','fixed_hash_fee'] and budget>=0
    row=next(r for r in registry if r['id']==case);path=BASE/row['input'];assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256'];data=np.load(path)
    degree=np.bincount(data['edges'].ravel(),minlength=row['people']);assert int(degree.max())<=19949,'Registered-input exact serialization bound exceeded'
    fees=np.full(row['people'],2,dtype=np.int64) if fee_profile=='unit' else data['fee_units']
    grouped=Counter()
    for d,c in zip(degree,fees):grouped[int(d)]+=int(c)
    independent=sum(F(c,2)*(1-F(1,1<<d)) for d,c in grouped.items())
    lower=sum(F(c,2)*(F(d,d+1) if d%2 else F(d+1,d+2) if d else F(0)) for d,c in grouped.items())
    activation_lower=sum(F(1)*(F(int(d),int(d)+1) if int(d)%2 else F(int(d)+1,int(d)+2) if d else F(0)) for d in degree)
    capacity_lower=-(-activation_lower.numerator//activation_lower.denominator)
    rows=[]
    for suffix in ['', '__degree3'] if include_xor else ['']:
        result=json.loads((BASE/'results/operational'/(case+suffix)/'result.json').read_text(encoding='utf-8'))
        for record in result['records']:
            if record['seed']!=start or record['fee_scenario']!=fee_profile or record['hard_capacity']>budget:continue
            value=independent if record['method']=='independent' else F(record['expected_fee'])
            rows.append({'method':record['method'],'design_start':start,'hard_capacity':record['hard_capacity'],'expected_fee_exact':str(value),
                         'law_file':None if record['method']=='independent' else 'results/operational/'+case+suffix+'/'+str(start)+'_'+fee_profile+'_'+record['method']+'.npz'})
    chosen=min(rows,key=lambda r:(F(r['expected_fee_exact']),r['hard_capacity'],r['method'])) if rows else None
    return {'status':'feasible_catalog_policy' if chosen else 'certified_capacity_infeasible' if capacity_lower>budget else 'catalog_empty','case':case,'staffing_budget':budget,'fee_profile':fee_profile,
            'chosen':chosen,'all_feasible_candidates':rows,'activation_lower_bound':str(activation_lower),'capacity_lower_bound':capacity_lower,'fee_lower_bound':str(lower),'independent_expected_fee':str(independent),
            'selection_uses_opinions':False,'draw_route_seed_after_selection':True,'catalog_empty_is_not_global_infeasibility':True}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--case',default='netease_c50_m32_b00')
    parser.add_argument('--start',type=int,choices=[20261203,20261204],default=20261203)
    parser.add_argument('--fees',choices=['unit','fixed_hash_fee'],default='unit');parser.add_argument('--budget',type=int,required=True)
    args=parser.parse_args();assert args.budget>=0
    result=menu(args.case,args.start,args.fees,args.budget);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
