"""Frozen proper soft-consensus evaluation, with all seeds and calibration states retained."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.special import expit

BASE=Path(__file__).resolve().parent
METHODS=['ordinal_mean_full4','ordinal_median_full4','ordinal_median_ind3','ordinal_median_graph3']


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def transformed(score,c):
    x=(score-c['center'])/c['scale'] if c['scale']>1e-10 else np.zeros_like(score)
    return c['intercept']+c['slope']*x


def losses(score,target):
    return np.logaddexp(0.,score)-target*score,(expit(score)-target)**2


def main():
    assert not (BASE/'evaluation_results/result.json').exists()
    freeze=json.loads((BASE/'MODEL_FREEZE.json').read_text(encoding='utf-8'))
    for rel,sha in freeze['files_sha256'].items():assert digest(BASE/rel)==sha,rel
    predictions={};files={};model_sha=digest(BASE/'MODEL_FREEZE.json')
    for name in ['base',*freeze['models']]:
        path=BASE/'evaluation_predictions'/(name+'.npz');receipt_path=path.with_suffix('.json')
        receipt=json.loads(receipt_path.read_text(encoding='utf-8'));assert receipt['predictions_sha256']==digest(path)
        assert receipt['model_freeze_sha256']==model_sha and receipt['labels_opened'] is False
        with np.load(path) as z:
            assert int(z['done'])==681 and str(z['model_freeze_sha256'])==model_sha
            predictions[name]={k:z[k] for k in z.files}
        files[name]={'archive_sha256':digest(path),'receipt_sha256':digest(receipt_path)}
    assert all(np.array_equal(p['ids'],predictions['base']['ids']) for p in predictions.values())
    prediction_freeze={'frozen_utc':datetime.now(timezone.utc).isoformat(),'model_freeze_sha256':model_sha,'files':files}
    pred_path=BASE/'PREDICTION_FREEZE.json'
    if pred_path.exists():assert json.loads(pred_path.read_text(encoding='utf-8'))['files']==files
    else:
        with pred_path.open('x',encoding='utf-8') as f:json.dump(prediction_freeze,f,indent=2)
    first=BASE/'evaluation_results/FIRST_EVALUATION.json'
    if not first.exists():
        with first.open('x',encoding='utf-8') as f:json.dump({'first_comparison_utc':datetime.now(timezone.utc).isoformat(),
            'model_freeze_sha256':model_sha,'prediction_freeze_sha256':digest(pred_path),'evaluator_sha256':digest(Path(__file__))},f,indent=2)
    individuals=[];aggregates=[];contrasts=[];split_data={}
    for split,n,seed in [('multipref',505,20261210),('helpsteer',176,20261211)]:
        path=BASE/f'sealed/{split}.jsonl';assert digest(path)==freeze['sealed_sha256'][split]
        rows=[json.loads(l) for l in path.open(encoding='utf-8')];target=np.array([r['target'] for r in rows]);ids=[r['id'] for r in rows]
        assert len(rows)==len(set(r['prompt_hash'] for r in rows))==n
        assert all(r['target']==float(np.median(r['complete_values'])) for r in rows)
        ix=np.flatnonzero(predictions['base']['splits']==split)
        assert predictions['base']['ids'][ix].tolist()==ids
        items=[json.loads(l) for l in (BASE/f'evaluation_inputs/{split}.jsonl').open(encoding='utf-8')]
        lengths=np.array([[len(v)-r['prefix_length'] for v in r['input_ids']] for r in items])
        base_lp=predictions['base']['logps'][ix].astype(float)
        baseline_scores={'constant':np.zeros(n),'base_lm_sum':base_lp[:,0]-base_lp[:,1],
                         'base_lm_mean':base_lp[:,0]/lengths[:,0]-base_lp[:,1]/lengths[:,1]}
        panel_losses={}
        for name,record in freeze['models'].items():
            for cal in [0,1]:
                score=predictions[name]['scores'][ix].astype(float)
                if cal:score=transformed(score,record['calibration'])
                ce,mse=losses(score,target);panel_losses[name,cal]=(ce,mse)
                individuals.append({'split':split,'name':name,'method':record['method'],'seed':record['seed'],
                    'calibrated':cal,'soft_consensus_ce':float(ce.mean()),'consensus_mse':float(mse.mean()),
                    'selected_step':record['selected_step'],'resources':record['resources']})
        for name,score in baseline_scores.items():
            ce,mse=losses(transformed(score,freeze['baselines'][name]),target);panel_losses[name,1]=(ce,mse)
            individuals.append({'split':split,'name':name,'method':name,'seed':None,'calibrated':1,
                'soft_consensus_ce':float(ce.mean()),'consensus_mse':float(mse.mean()),'selected_step':None})
            aggregates.append(individuals[-1])
        averaged={}
        for method in METHODS:
            for cal in [0,1]:
                ce,mse=[np.mean([panel_losses[f'{method}_seed{s}',cal][j] for s in [20261201,20261202]],axis=0) for j in range(2)]
                averaged[method,cal]=(ce,mse)
                aggregates.append({'split':split,'method':method,'calibrated':cal,'soft_consensus_ce':float(ce.mean()),'consensus_mse':float(mse.mean())})
        bootstrap=np.random.default_rng(seed).integers(0,n,size=(10000,n))
        for baseline in METHODS[:3]:
            ce=averaged[baseline,1][0]-averaged[METHODS[3],1][0]
            mse=averaged[baseline,1][1]-averaged[METHODS[3],1][1]
            tail=.05/6 if split=='multipref' else .025
            ce_ci=np.quantile(ce[bootstrap].mean(1),[tail,1-tail]);mse_ci=np.quantile(mse[bootstrap].mean(1),[.025,.975])
            contrasts.append({'split':split,'baseline':baseline,'candidate':METHODS[3],'calibrated':1,
                'ce_gain':float(ce.mean()),'ce_interval':ce_ci.tolist(),'mse_gain':float(mse.mean()),'mse_interval':mse_ci.tolist(),
                'ce_interval_scope':'primary family3 nominal simultaneous95%' if split=='multipref' else 'external descriptive95%',
                'bootstrap_draws':10000,'bootstrap_seed':seed})
        split_data[split]={'pairs':n,'prompts':n,'mean_consensus_target':float(target.mean()),
            'target_min':float(target.min()),'target_max':float(target.max()),'sealed_sha256':digest(path)}
        payload={'ids':np.array(ids),'targets':target}
        for (name,cal),(ce,mse) in panel_losses.items():payload[f'{name}__cal{cal}__ce']=ce;payload[f'{name}__cal{cal}__mse']=mse
        np.savez_compressed(BASE/f'evaluation_results/{split}_losses.npz',**payload)
    result={'completed_utc':datetime.now(timezone.utc).isoformat(),'model_freeze_sha256':model_sha,
        'prediction_freeze_sha256':digest(pred_path),'evaluator_sha256':digest(Path(__file__)),
        'splits':split_data,'individuals':individuals,'aggregates':aggregates,'contrasts':contrasts,
        'individual_rows':len(individuals),'aggregate_rows':len(aggregates),
        'new_fits':8,'ground_truth_accuracy_claimed':False,'old_confirmation_waves_reused':False,
        'loss_files_sha256':{s:digest(BASE/f'evaluation_results/{s}_losses.npz') for s in ['multipref','helpsteer']}}
    assert len(individuals)==38 and len(aggregates)==22 and len(contrasts)==6
    with (BASE/'evaluation_results/result.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps({'completed':True,'individuals':38,'aggregates':22,'contrasts':contrasts},indent=2))


if __name__=='__main__':main()
