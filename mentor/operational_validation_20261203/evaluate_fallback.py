"""Input-only primary fallback and registered development earliest-stop replay."""
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
import hashlib, json, math, time
import numpy as np
from character_design import BASE, q2, independent_cap, write
from exact_costs import fee_moments,catalog_cost

ROOT = BASE.parents[1]
OLD = ROOT/'mentor/scalability_tail_revision_20261203'
ORDER = ['independent', 'random', 'degree_greedy', 'fee_greedy', 'graph_aware']
TOLERANCES = [F(0), F(1,1000), F(1,200), F(1,100)]

def decide(lower_capacity, budget, lower_cost, ind_cost, candidates, tolerance, earliest=False):
    if lower_capacity > budget:
        return 'infeasible', None
    for p in candidates if earliest else candidates[:1]:
        if p['hard_capacity'] <= budget and p['cost_exact']-lower_cost <= tolerance*ind_cost:
            return 'certified_stop', p
    return 'search_required', None

def main():
    assert decide(4,3,F(3),F(4),[],F(0))[0] == 'infeasible'
    fixture = [{'method':'independent','hard_capacity':4,'cost_exact':F(7,2)}, {'method':'random','hard_capacity':3,'cost_exact':F(3)}]
    assert decide(3,3,F(3),F(7,2),fixture,F(0))[0] == 'search_required'
    assert decide(3,3,F(3),F(7,2),fixture,F(0),True)[1]['method'] == 'random'
    cases = []
    for row in json.loads((BASE/'inputs/CASE_REGISTRY.json').read_text(encoding='utf-8'))['cases']:
        p=BASE/'results/operational'/row['id']/'result.json'
        r=json.loads(p.read_text(encoding='utf-8')); assert r['status']=='complete'
        cases.append((row, r, False))
    for p in sorted((OLD/'results/scale').glob('*/case.json')):
        r=json.loads(p.read_text(encoding='utf-8')); assert r['status']=='complete'
        c=r['common']; row={'id':c['case']['id'],'input':str(OLD/'inputs'/(c['case']['id']+'_edges.npz')),'people':c['people'],'source':'prior '+c['case']['family']}
        cases.append((row,r,True))
    decisions=[]; summaries=[]; totals=Counter()
    for row,r,prior in cases:
        started=time.perf_counter(); z=np.load(OLD/'inputs'/(row['id']+'_edges.npz') if prior else BASE/row['input']);edges=z['edges'];n=row['people'];degree=np.bincount(edges.ravel(),minlength=n);indcap=independent_cap(n,edges);dh=Counter(map(int,degree));lower=sum(v*q2(d) for d,v in dh.items());base_time=time.perf_counter()-started
        seeds=[r['common']['case']['seed']] if prior else [20261203,20261204]
        for scenario in ['unit','fixed_hash_fee']:
            started=time.perf_counter()
            fees=np.full(n,2,dtype=np.int64) if scenario=='unit' else np.array([2**(int(hashlib.sha256(f'fee:20261203:{v}'.encode()).hexdigest(),16)%3) for v in range(n)],dtype=np.int64) if prior else z['fee_units']
            ic,lb=fee_moments(degree,fees);screen_time=base_time+time.perf_counter()-started
            for seed in seeds:
                candidates=[]
                for method in ORDER:
                    p=next(x for x in r['records'] if x['method']==method and x['fee_scenario']==scenario and (prior or x['seed']==seed)); cost=catalog_cost(p,ic)
                    if prior and method!='independent':assert cost==sum(int(k)*v for k,v in p['fee_units_histogram_counts'].items())*F(1,2*p['support'])
                    assert abs(float(cost)-p['expected_fee'])<1e-8 and cost>=lb
                    seconds=(p['optimization_wall_seconds']+p['complete_support_certification_wall_seconds']) if prior else p['policy_and_final_verification_seconds']
                    candidates.append({'method':method,'hard_capacity':p['hard_capacity'],'cost_exact':cost,'seconds':seconds,'original':p})
                if prior:
                    common=r['common']; prep=common['construction_wall_seconds']+common['preprocessing_wall_seconds']; init=common['initial_full_support_certificate_seconds']
                else:
                    prep=candidates[0]['original']['preprocessing_seconds']; init=candidates[1]['original']['preprocessing_seconds']-prep
                catalog_seconds=prep+init+sum(x['seconds'] for x in candidates)
                budgets=sorted({math.ceil(lower),indcap} | {p['hard_capacity'] for p in candidates})
                for budget in budgets:
                    feasible=[p for p in candidates if p['hard_capacity']<=budget];best=min(feasible,key=lambda p:(p['cost_exact'],p['hard_capacity'],ORDER.index(p['method']))) if feasible else None
                    for tolerance in TOLERANCES:
                        for strategy,early in [('independent_primary',False),('earliest_stop_development',True)]:
                            status,selected=decide(math.ceil(lower),budget,lb,ic,candidates,tolerance,early);totals[strategy+'__'+str(tolerance)+'__'+status]+=1
                            used=catalog_seconds if selected is None and status!='infeasible' else prep if selected is None or selected['method']=='independent' else prep+init+sum(p['seconds'] for p in candidates[:ORDER.index(selected['method'])+1])
                            gap=None if selected is None or best is None else selected['cost_exact']-best['cost_exact']; bound=None if selected is None else selected['cost_exact']-lb
                            if selected is not None: assert best is not None and 0<=gap<=bound<=tolerance*ic
                            decisions.append({'case_id':row['id'],'source':row['source'],'prior_catalog':prior,'seed':seed,'fee_scenario':scenario,'capacity_budget':budget,'relative_tolerance':str(tolerance),'strategy':strategy,'status':status,'selected_method':None if selected is None else selected['method'],'selected_expected_fee':None if selected is None else float(selected['cost_exact']),'best_feasible_catalog_method':None if best is None else best['method'],'best_feasible_catalog_expected_fee':None if best is None else float(best['cost_exact']),'observed_catalog_cost_gap':None if gap is None else float(gap),'certified_global_cost_gap_bound':None if bound is None else float(bound),'independent_opportunity_bound':float(ic-lb),'screen_seconds_fresh':screen_time,'shared_phase_accounting_seconds_used':used,'complete_shared_phase_accounting_seconds':catalog_seconds,'avoided_recorded_work_seconds':max(0,catalog_seconds-used),'timing_scope':'sum of recorded shared phases; not a newly measured paired acceleration'})
                summaries.append({'case_id':row['id'],'source':row['source'],'prior_catalog':prior,'seed':seed,'fee_scenario':scenario,'people':n,'queries':len(edges),'mean_lower':float(lower),'capacity_lower':math.ceil(lower),'independent_capacity':indcap,'independent_expected_fee':float(ic),'weighted_lower':float(lb),'screen_seconds_fresh':screen_time,'catalog_shared_phase_sum_seconds':catalog_seconds,'complete_worker_seconds':r['wall_seconds'] if prior else r['whole_worker_seconds'],'catalog':[{'method':p['method'],'hard_capacity':p['hard_capacity'],'expected_fee':float(p['cost_exact']),'phase_seconds':p['seconds']} for p in candidates]})
    write(BASE/'results/FALLBACK_DECISIONS.json',{'passed':True,'fixed_graph_runs':len(cases),'new_cases':155,'prior_cases':60,'all_cost_gaps_certified':True,'strategy_order':ORDER,'counts':dict(totals),'rows':decisions})
    write(BASE/'results/DEPLOYMENT_CASES.json',{'rows':summaries,'time_scope':'fresh screen time and separately recorded shared-phase accounting; prior catalogs are replay references'})
    print(json.dumps({'fixed_runs':len(cases),'decisions':len(decisions),'counts':dict(totals)}),flush=True)

if __name__=='__main__':main()
