"""Append the measured final phase endpoint; retain every original JSON."""
from pathlib import Path
import hashlib,json,shutil
from character_design import BASE,write

def main():
    original=BASE/'archived_runs/trajectory_before_annotation';original.mkdir(parents=True,exist_ok=True);checked=[]
    for p in sorted((BASE/'results/operational').glob('*/result.json')):
        r=json.loads(p.read_text(encoding='utf-8'));assert r['status']=='complete',p
        if all(z['trajectory'][-1].get('final_phase_endpoint') for z in r['records']):continue
        copy=original/(p.parent.name+'.json');assert not copy.exists();shutil.copy2(p,copy)
        for z in r['records']:
            trajectory=z['trajectory'];end=z['end_to_end_policy_seconds'];assert end+1e-8>=max(v['cumulative_end_to_end_seconds'] for v in trajectory)
            trajectory.append({'proposals':z['optimization']['proposals'],'hard_capacity':z['hard_capacity'],'expected_fee':z['expected_fee'],'expected_contacts':z['expected_contacts'],'cumulative_end_to_end_seconds':end,'final_phase_endpoint':True})
        write(p,r);checked.append({'case':p.parent.name,'original_sha256':hashlib.sha256(copy.read_bytes()).hexdigest(),'annotated_sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    history=BASE/'results/TRAJECTORY_ANNOTATION.json';old=json.loads(history.read_text(encoding='utf-8'))['cases'] if history.exists() else [];write(history,{'passed':True,'cases':old+checked,'no_runtime_recomputed':True,'scope':'phase endpoints include final support verification and deployment-law NPZ output; route draw benchmark and JSON reporting separately recorded'})
    print(json.dumps({'annotated_cases':len(checked)}))

if __name__=='__main__':main()
