"""Recompute the EJOR panel study in a new, empty workspace without replacing references."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys

BASE=Path(__file__).resolve().parent
NUMERIC=['check_panel_design.py','run_panel_frontiers.py','run_panel_pricing.py',
         'derive_panel_certificates.py','run_public_panel_replay.py','summarize_evidence.py']
CODE=NUMERIC+['panel_design.py','fraction_solver.py','exact_lp.py']
REGISTRATIONS=['PROTOCOL','PRICING_SLA_ADDENDUM','M4_COMPLEMENT_AMENDMENT','IMPLEMENTATION_CLARIFICATION']


def verify_registrations(base):
    verified={}
    for name in REGISTRATIONS:
        text=base/(name+'.md');record=base/(name+'.registered.json')
        digest=hashlib.sha256(text.read_bytes()).hexdigest()
        assert json.loads(record.read_text(encoding='utf-8'))['sha256']==digest,name
        verified[name]=digest
    return verified


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--numeric-python',default=sys.executable)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--smoke',action='store_true',help='Check registration and execute the first fixed numerical task only.')
    args=parser.parse_args();out=args.output.resolve()
    assert not out.exists(),'Use a new output directory; reference results are never removed.'
    out.mkdir(parents=True)
    for name in CODE:shutil.copy2(BASE/name,out/name)
    registrations=verify_registrations(BASE)
    for name in REGISTRATIONS:
        for suffix in ['.md','.registered.json']:
            p=BASE/(name+suffix)
            shutil.copy2(p,out/p.name)
    for folder in ['inputs','data','independent_checks']:shutil.copytree(BASE/folder,out/folder)
    for folder in ['results','logs','figures','supplement_data']:(out/folder).mkdir()
    env=os.environ.copy();env.update(TEMP=str(out/'tmp'),TMP=str(out/'tmp'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    (out/'tmp').mkdir()
    receipt={'passed':False,'fresh_results_started_empty':not any((out/'results').iterdir()),'commands':[],
             'registrations':registrations,'mode':'first_fixed_task_smoke' if args.smoke else 'full_recomputation',
             'frozen_neural_models_retrained':False,'new_formal_performance_measurement':False}
    stages=[(args.numeric_python,s) for s in NUMERIC+['independent_checks/check_ejor_certificates.py']]
    if args.smoke:stages=stages[:1]
    for interpreter,name in stages:
        cmd=[interpreter,'-X','utf8','-B',name]
        with (out/'logs'/(name.replace('/','_')+'.log')).open('wb') as handle:
            result=subprocess.run(cmd,cwd=out,env=env,stdout=handle,stderr=subprocess.STDOUT)
        receipt['commands'].append({'command':cmd,'exit_code':result.returncode})
        (out/'FRESH_RECOMPUTATION_CHECK.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
        assert result.returncode==0,(name,'see the retained stage log')
        print(json.dumps({'completed':name}),flush=True)
    if args.smoke:
        check=json.loads((out/'results/PANEL_DESIGN_MINIMAL_CHECK.json').read_text(encoding='utf-8'))
        assert check['passed'] and check['full_route_cells']==48 and check['single_task_boundaries_checked']==2
        receipt.update(passed=True,actual_full_route_fixtures=48,single_task_boundaries=2,new_resource_grid_solves=0,new_pricing_grid_solves=0)
        (out/'FRESH_RECOMPUTATION_CHECK.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(receipt,indent=2));return
    resource=json.loads((out/'results/PANEL_FRONTIER_SUMMARY.json').read_text(encoding='utf-8'))
    price=json.loads((out/'results/PANEL_PRICING_SUMMARY.json').read_text(encoding='utf-8'))
    outcomes=json.loads((out/'results/PUBLIC_PANEL_OUTCOMES.json').read_text(encoding='utf-8'))
    assert resource['cells']==855 and price['cells']==1400 and len(outcomes)==42045
    assert len(list((out/'results/panel_frontiers').glob('*.json')))==855
    assert len(list((out/'results/panel_pricing').glob('*.json')))==1400
    receipt.update(passed=True,new_resource_solves=855,new_pricing_solves=1400,new_panel_weight_budget_outcomes=len(outcomes))
    (out/'FRESH_RECOMPUTATION_CHECK.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
