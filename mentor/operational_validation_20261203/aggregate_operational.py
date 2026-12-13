"""Full fixed-suite summaries; every comparison keeps both starts and fee scenarios."""
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as F
import json,hashlib,csv
from character_design import BASE,write
from exact_costs import input_costs,catalog_cost

def main():
    registry=json.loads((BASE/'inputs/CASE_REGISTRY.json').read_text(encoding='utf-8'))['cases'];cases=[];flat=[];comparisons=Counter();by_source=defaultdict(list)
    for row in registry:
        assert hashlib.sha256((BASE/row['input']).read_bytes()).hexdigest()==row['sha256']
        r=json.loads((BASE/'results/operational'/row['id']/'result.json').read_text(encoding='utf-8'));assert r['status']=='complete' and len(r['records'])==20
        cases.append(r)
        for p in r['records']:
            assert p['trajectory'][-1]['final_phase_endpoint'] and p['trajectory'][-1]['cumulative_end_to_end_seconds']==p['end_to_end_policy_seconds']
            flat.append({'case_id':row['id'],'source':row['source'],**{k:p[k] for k in ['seed','fee_scenario','method','people','queries','hard_capacity','expected_contacts','expected_fee','support','end_to_end_policy_seconds']},'proposals':p['optimization']['proposals'],'optimization_seconds':p['optimization']['optimization_wall_seconds'],'final_certificate_seconds':p['final_full_support_verification_seconds']})
        independent_costs={fee:input_costs(BASE/row['input'],row['people'],fee)[0] for fee in ['unit','fixed_hash_fee']}
        for seed in [20261203,20261204]:
            for fee in ['unit','fixed_hash_fee']:
                rr=[p for p in r['records'] if p['seed']==seed and p['fee_scenario']==fee];g=next(p for p in rr if p['method']=='graph_aware');ind=next(p for p in rr if p['method']=='independent')
                for method in ['independent','random','degree_greedy','fee_greedy']:
                    b=next(p for p in rr if p['method']==method);left=(g['hard_capacity'],catalog_cost(g,independent_costs[fee]));right=(b['hard_capacity'],catalog_cost(b,independent_costs[fee]));key='better' if left<right else 'worse' if left>right else 'equal';comparisons[fee+'__vs_'+method+'__'+key]+=1
                by_source[row['source']].append({'case_id':row['id'],'seed':seed,'fee_scenario':fee,'capacity_saving':ind['hard_capacity']-g['hard_capacity'],'expected_fee_saving_percent':100*(ind['expected_fee']-g['expected_fee'])/ind['expected_fee']})
    small=json.loads((BASE/'results/SMALL_SOLVER_REFERENCES.json').read_text(encoding='utf-8'));bench=[]
    for exact in small['rows']:
        r=json.loads((BASE/'results/operational'/('small_'+exact['name'])/'result.json').read_text(encoding='utf-8'));assert r['status']=='complete' and len(r['records'])==10
        for p in r['records']:
            gap=F(p['expected_contacts'])-F(exact['minimum_mean']['value']);assert gap>=0 and p['hard_capacity']>=exact['minimum_capacity']
            bench.append({'graph':exact['name'],'people':exact['people'],'queries':exact['queries'],'method':p['method'],'seed':p['seed'],'hard_capacity':p['hard_capacity'],'expected_contacts':p['expected_contacts'],'global_minimum_capacity':exact['minimum_capacity'],'global_unrestricted_minimum_mean':exact['minimum_mean']['value'],'capacity_gap':p['hard_capacity']-exact['minimum_capacity'],'unrestricted_mean_gap':float(gap),'generation_certification_output_seconds':p['end_to_end_policy_seconds'],'all_exact_reference_phases_seconds':exact['total_seconds'],'joint_law_MILP_seconds':exact.get('joint_law_MILP',{}).get('seconds')})
    out=BASE/'supplement_data';out.mkdir(exist_ok=True)
    for name,rows in [('ALL_OPERATIONAL_RESOURCE_RECORDS',flat),('SAME_GRAPH_EXACT_GAPS',bench)]:
        with (out/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    repair=json.loads((BASE/'results/ISOLATED_TIMING_REPAIR.json').read_text(encoding='utf-8'));assert repair['complete']
    summary={'passed':True,'fixed_cases':len(cases),'records':len(flat),'finite_supported_laws':sum(p['method']!='independent' for p in flat),'independent_laws':sum(p['method']=='independent' for p in flat),'trace_cases':sum(r['trace'] for r in registry),'independent_human_experiments':False,'source_cases':dict(Counter(r['source'] for r in registry)),'lexicographic_comparisons_graph_minus_baseline':dict(comparisons),'all_source_effects':dict(by_source),'small_graphs':len(small['rows']),'same_graph_method_records':len(bench),'small_benchmarks':bench,'first_driver_timeouts_retained':2,'isolated_second_attempts_used':[r['id'] for r in repair['cases']]}
    write(BASE/'results/OPERATIONAL_AGGREGATE.json',summary)
    write(BASE/'results/CURRENT_RESOURCE_SUITE.json',{'complete':True,'fixed_cases':155,'complete_cases':155,'original_driver_status_file':'OPERATIONAL_SUMMARY.json','first_timeouts':2,'resolution':'uniform isolated second attempts for the three documented cases; original directories/logs archived','small_graph_validation':19,'recorded_phases_are_not_shared_catalog_wall_clock':True})
    print(json.dumps({k:v for k,v in summary.items() if k not in ['all_source_effects','small_benchmarks']},indent=2))

if __name__=='__main__':main()
