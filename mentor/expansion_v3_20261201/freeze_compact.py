"""Freeze the two supplementary adapters and median development calibration."""
from collections import Counter
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
from freeze_models import calibrate,digest

BASE=Path(__file__).resolve().parent


def main():
    assert not (BASE/'T8_MODEL_FREEZE.json').exists()
    assert not (BASE/'evaluation_results/FIRST_EVALUATION.json').exists()
    original=json.loads((BASE/'MODEL_FREEZE.json').read_text())
    for filename in ['T8_RECIPE_FREEZE.json','T8_ANALYSIS_CODE_FREEZE.json']:
        for rel,value in json.loads((BASE/filename).read_text())['files_sha256'].items():assert digest(BASE/rel)==value,rel
    assert json.loads((BASE/'T8_INDEPENDENT_PRETRAIN_CHECK.json').read_text())['passed']
    rows=list(map(json.loads,(BASE/'tokens/development.jsonl').open()))
    counts=Counter(r['prompt_hash'] for r in rows)
    weights=np.array([1/(len(counts)*counts[r['prompt_hash']]) for r in rows]);targets=np.array([r['target_soft'] for r in rows])
    models={}
    audit=json.loads((BASE/'T8_PRETRAIN_AUDIT.json').read_text())
    for record in audit['runs']:
        name=f"{record['method']}_seed{record['seed']}";path=BASE/f'runs/{name}/result.json'
        run=json.loads(path.read_text());history=run['history']
        assert run['optimizer_steps']==32 and [r['step'] for r in history]==[0,8,16,24,32]
        minimum=min(r['development_soft_ce'] for r in history)
        step=min(r['step'] for r in history if r['development_soft_ce']<=minimum+1e-10)
        assert step==run['selected_step'] and run['design_manifest_sha256']==record['sha256']
        assert run['training_protocol_sha256']==digest(BASE/'T8_COMPACT_TRAINING_PROTOCOL.md')
        folder=BASE/run['selected_adapter_path']
        assert digest(folder/'adapter_model.safetensors')==run['selected_adapter_sha256']
        with np.load(folder/'development_predictions.npz') as z:
            assert z['ids'].tolist()==[r['id'] for r in rows] and np.array_equal(z['targets'],targets)
            calibration=calibrate(z['scores'],targets,weights)
        models[name]={'method':record['method'],'seed':record['seed'],'selected_step':step,'adapter_path':run['selected_adapter_path'],
            'adapter_sha256':run['selected_adapter_sha256'],'adapter_config_sha256':digest(folder/'adapter_config.json'),
            'run_result_sha256':digest(path),'development_predictions_sha256':digest(folder/'development_predictions.npz'),
            'calibration':calibration,'resources':record['resources']}
    result={'frozen_utc':datetime.now(timezone.utc).isoformat(),'models':models,'new_fits':2,
        'files_sha256':{p:digest(BASE/p) for p in ['predict_compact.py','evaluate_compact.py','check_compact_evaluation.py',
            'prepare_compact_base.py','freeze_compact.py','T8_RECIPE_FREEZE.json','T8_ANALYSIS_CODE_FREEZE.json',
            'evaluation_inputs/multipref.jsonl','evaluation_inputs/helpsteer.jsonl']},
        'reference_helpers_sha256':original['reference_helpers_sha256'],'sealed_sha256':original['sealed_sha256'],
        'parent_model_freeze_sha256':digest(BASE/'MODEL_FREEZE.json'),'evaluation_scores_compared':False}
    with (BASE/'T8_MODEL_FREEZE.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps({'supplementary_models_frozen':2,'evaluation_outcomes_opened':False}))


if __name__=='__main__':main()
