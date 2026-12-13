"""Keep the structural candidate separate from the registered five-law analysis."""
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
import json,csv
from character_design import BASE,write
from exact_costs import input_costs,catalog_cost

def main():
    summary=json.loads((BASE/'results/DEGREE3_SUMMARY.json').read_text(encoding='utf-8'));assert summary['complete']
    jobs=json.loads((BASE/'inputs/DEGREE3_CASE_REGISTRY.json').read_text(encoding='utf-8'));rows=[];counts=Counter();fallbacks=[];frontier=Counter()
    for job in jobs:
        if job['id'].endswith('__hash_baselines'):continue
        new=json.loads((BASE/'results/operational'/job['id']/'result.json').read_text(encoding='utf-8'));old=json.loads((BASE/'results/operational'/job['original_case_id']/'result.json').read_text(encoding='utf-8'));assert new['status']=='complete' and len(new['records'])==4
        exact_ind={fee:input_costs(BASE/job['input'],job['people'],fee)[0] for fee in ['unit','fixed_hash_fee']}
        for p in new['records']:
            base=old
            if job['original_case_id'].startswith('small_') and p['fee_scenario']=='fixed_hash_fee':base=json.loads((BASE/'results/operational'/(job['original_case_id']+'__hash_baselines')/'result.json').read_text(encoding='utf-8'))
            refs=[z for z in base['records'] if z['seed']==p['seed'] and z['fee_scenario']==p['fee_scenario']];assert len(refs)==5
            row={'case_id':job['original_case_id'],'source':job['source'],'seed':p['seed'],'fee_scenario':p['fee_scenario'],'queries':p['queries'],'people':p['people'],'hard_capacity':p['hard_capacity'],'expected_fee':p['expected_fee'],'expected_contacts':p['expected_contacts'],'proposals':p['optimization']['proposals'],'degree3_vertices':p['optimization']['degree3_vertices'],'structured_proposals':p['optimization']['structured_proposals'],'original_graph_aware_fallback':p['optimization']['original_graph_aware_fallback'],'end_to_end_policy_seconds':p['end_to_end_policy_seconds']}
            for q in refs:
                a=(p['hard_capacity'],catalog_cost(p,exact_ind[p['fee_scenario']]));b=(q['hard_capacity'],catalog_cost(q,exact_ind[p['fee_scenario']]));outcome='better' if a<b else 'worse' if a>b else 'equal';counts[('small' if job['original_case_id'].startswith('small_') else 'large')+'__'+p['fee_scenario']+'__vs_'+q['method']+'__'+outcome]+=1;row[q['method']+'_capacity_difference']=p['hard_capacity']-q['hard_capacity'];difference=a[1]-b[1];row[q['method']+'_fee_difference']=float(difference);row[q['method']+'_exact_fee_difference_sign']=(difference>0)-(difference<0)
            nc=catalog_cost(p,exact_ind[p['fee_scenario']]);feasible=[q for q in refs if q['hard_capacity']<=p['hard_capacity']];best=min(feasible,key=lambda q:catalog_cost(q,exact_ind[p['fee_scenario']])) if feasible else None;bc=None if best is None else catalog_cost(best,exact_ind[p['fee_scenario']]);strict=bc is not None and nc<bc;duplicate=any(q['hard_capacity']==p['hard_capacity'] and catalog_cost(q,exact_ind[p['fee_scenario']])==nc for q in refs);dominated=any(q['hard_capacity']<=p['hard_capacity'] and catalog_cost(q,exact_ind[p['fee_scenario']])<=nc for q in refs)
            row.update(same_hard_budget=p['hard_capacity'],best_original_feasible_method=None if best is None else best['method'],best_original_feasible_fee=None if bc is None else float(bc),strict_same_budget_fee_improvement=strict,newly_certified_budget=not feasible,new_nondominated_resource_point=not dominated,duplicates_old_resource_point=duplicate,same_budget_fee_difference=None if bc is None else float(nc-bc),same_budget_comparison_scope='original five finite candidates and analytic independent reference; not a global graph frontier')
            if bc is not None:
                delta=nc-bc;row['exact_same_budget_difference']={'numerator_hex':hex(delta.numerator),'denominator_power':delta.denominator.bit_length()-1}
            prefix=('small' if job['original_case_id'].startswith('small_') else 'large')+'__'+p['fee_scenario'];frontier[prefix+'__scenarios']+=1;frontier[prefix+'__strict_same_budget_fee_improvement']+=strict;frontier[prefix+'__newly_certified_budget']+=not feasible;frontier[prefix+'__new_nondominated_resource_point']+=not dominated;frontier[prefix+'__duplicate_resource_point']+=duplicate
            rows.append(row)
            if row['original_graph_aware_fallback']:fallbacks.append({k:row[k] for k in ['case_id','seed','fee_scenario','proposals']})
    assert len(rows)==174*4
    out=BASE/'supplement_data';out.mkdir(exist_ok=True)
    with (out/'DEGREE3_ALL_SAME_INPUT_COMPARISONS.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write(BASE/'results/DEGREE3_AGGREGATE.json',{'passed':True,'post_hoc_development':True,'same_graphs':174,'new_method_records':len(rows),'comparisons':dict(counts),'same_budget_frontier_counts':dict(frontier),'fee_arithmetic':'exact independent degree fractions and exact finite-support dyadics; shared with fallback analysis','no_degree3_fallback_records':fallbacks,'rows':rows,'original_results_unchanged':True})
    print(json.dumps({'same_graphs':174,'records':len(rows),'comparisons':dict(counts)},indent=2))

if __name__=='__main__':main()
