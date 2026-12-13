"""Freeze eight T7 adapters and common-median development calibration, without evaluation labels."""
from collections import Counter
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
OLD=BASE.parent/'training_research'
sys.path.insert(0,str(OLD))
from calibrate_development import digest,fit


def calibrate(score,target,weight):
    result=fit(score,target,weight)
    result.pop('development_expected_binary_brier')
    standardized=(score-result['center'])/result['scale'] if result['scale']>1e-10 else np.zeros_like(score)
    p=expit(result['intercept']+result['slope']*standardized)
    result['development_consensus_mse']=float(weight@((p-target)**2))
    return result


def main():
    assert not (BASE/'MODEL_FREEZE.json').exists()
    recipe=json.loads((BASE/'RECIPE_FREEZE.json').read_text(encoding='utf-8'))
    for rel,sha in recipe['files_sha256'].items():assert digest(BASE/rel)==sha,rel
    for rel,sha in recipe['original_sources_sha256'].items():assert digest(ROOT/rel)==sha,rel
    code=json.loads((BASE/'ANALYSIS_CODE_FREEZE.json').read_text(encoding='utf-8'))
    for rel,sha in code['files_sha256'].items():assert digest(BASE/rel)==sha,rel
    rows=[json.loads(l) for l in (BASE/'tokens/development.jsonl').open(encoding='utf-8')]
    count=Counter(r['prompt_hash'] for r in rows)
    weight=np.array([1/(len(count)*count[r['prompt_hash']]) for r in rows]);target=np.array([r['target_soft'] for r in rows])
    with np.load(BASE/'features/references.npz') as z:
        lp=z['development_logps'].astype(float)
        assert z['development_ids'].tolist()==[r['id'] for r in rows]
    lengths=np.array([[len(v)-r['prefix_length'] for v in r['input_ids']] for r in rows])
    base_scores={'constant':np.zeros(len(rows)),'base_lm_sum':lp[:,0]-lp[:,1],
                 'base_lm_mean':lp[:,0]/lengths[:,0]-lp[:,1]/lengths[:,1]}
    baselines={name:calibrate(score,target,weight) for name,score in base_scores.items()}
    audit=json.loads((BASE/'T7_PRETRAIN_AUDIT.json').read_text(encoding='utf-8'));models={}
    for design in audit['runs']:
        name=f"{design['method']}_seed{design['seed']}";path=BASE/'runs'/name/'result.json'
        run=json.loads(path.read_text(encoding='utf-8'))
        assert run['batch_size']==32 and run['optimizer_steps']==32
        assert run['design_manifest_sha256']==design['sha256'] and run['training_protocol_sha256']==digest(BASE/'T7_NONLINEAR_TRAINING_PROTOCOL.md')
        assert [r['step'] for r in run['history']]==[0,8,16,24,32]
        loss=min(r['development_soft_ce'] for r in run['history'])
        step=min(r['step'] for r in run['history'] if r['development_soft_ce']<=loss+1e-10)
        assert step==run['selected_step']
        folder=BASE/run['selected_adapter_path']
        assert digest(folder/'adapter_model.safetensors')==run['selected_adapter_sha256']
        with np.load(folder/'development_predictions.npz') as z:
            assert z['ids'].tolist()==[r['id'] for r in rows] and np.array_equal(z['targets'],target)
            calibration=calibrate(z['scores'].astype(float),target,weight)
        models[name]={'method':design['method'],'seed':design['seed'],'selected_step':step,
            'adapter_path':run['selected_adapter_path'],'adapter_sha256':run['selected_adapter_sha256'],
            'adapter_config_sha256':digest(folder/'adapter_config.json'),'run_result_sha256':digest(path),
            'development_predictions_sha256':digest(folder/'development_predictions.npz'),
            'calibration':calibration,'resources':design['resources']}
    assert len(models)==8
    evaluation=json.loads((BASE/'EVALUATION_INPUT_FREEZE.json').read_text(encoding='utf-8'))
    files=['freeze_models.py','predict_t7.py','evaluate_t7.py','check_evaluation.py','RECIPE_FREEZE.json','ANALYSIS_CODE_FREEZE.json',
           'INDEPENDENT_PRETRAIN_CHECK.json','tokens/development.jsonl','evaluation_inputs/multipref.jsonl','evaluation_inputs/helpsteer.jsonl']
    result={'frozen_utc':datetime.now(timezone.utc).isoformat(),'models':models,'baselines':baselines,
        'files_sha256':{p:digest(BASE/p) for p in files},'sealed_sha256':{s:v['sealed_sha256'] for s,v in evaluation['selected'].items()},
        'reference_helpers_sha256':{str(p.relative_to(ROOT)):digest(p) for p in [OLD/'training_core.py',OLD/'text_inputs.py',OLD/'calibrate_development.py']},
        'development_only_selection_and_calibration':True,'evaluation_scores_compared':False,'new_fits':8}
    with (BASE/'MODEL_FREEZE.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps({'frozen_new_fits':8,'evaluation_labels_opened':False,'model_freeze_sha256':digest(BASE/'MODEL_FREEZE.json')}))


if __name__=='__main__':main()
