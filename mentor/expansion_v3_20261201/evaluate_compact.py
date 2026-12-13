"""Descriptive compact versus original graph-three comparison; fixed two seeds."""
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
from evaluate_t7 import digest,losses,transformed

BASE=Path(__file__).resolve().parent


def main():
    out=BASE/'compact_results';out.mkdir(exist_ok=True);assert not (out/'result.json').exists()
    freeze=json.loads((BASE/'T8_MODEL_FREEZE.json').read_text());parent=json.loads((BASE/'MODEL_FREEZE.json').read_text())
    assert freeze['parent_model_freeze_sha256']==digest(BASE/'MODEL_FREEZE.json')
    for rel,value in freeze['files_sha256'].items():assert digest(BASE/rel)==value,rel
    assert freeze['frozen_utc']<json.loads((BASE/'evaluation_results/FIRST_EVALUATION.json').read_text())['first_comparison_utc']
    predictions={};files={}
    for method,directory,source in [('ordinal_median_compact3','compact_predictions',freeze),('ordinal_median_graph3','evaluation_predictions',parent)]:
        for seed in [20261201,20261202]:
            name=f'{method}_seed{seed}';path=BASE/directory/(name+'.npz');receipt_path=path.with_suffix('.json')
            receipt=json.loads(receipt_path.read_text());sha=digest(BASE/('T8_MODEL_FREEZE.json' if directory=='compact_predictions' else 'MODEL_FREEZE.json'))
            assert receipt['predictions_sha256']==digest(path) and receipt['model_freeze_sha256']==sha
            with np.load(path) as z:
                assert str(z['model_freeze_sha256'])==sha and int(z['done'])==681
                predictions[name]={k:z[k] for k in z.files}
            files[name]={'archive_sha256':digest(path),'receipt_sha256':digest(receipt_path)}
    with (out/'PREDICTION_FREEZE.json').open('x',encoding='utf-8') as f:json.dump({'frozen_utc':datetime.now(timezone.utc).isoformat(),'files':files},f,indent=2)
    individuals=[];aggregates=[];contrasts=[]
    for split,n,bootstrap_seed in [('multipref',505,20261213),('helpsteer',176,20261214)]:
        path=BASE/f'sealed/{split}.jsonl';assert digest(path)==freeze['sealed_sha256'][split]
        rows=list(map(json.loads,path.open()));target=np.array([r['target'] for r in rows]);ids=[r['id'] for r in rows]
        assert n==len(rows)==len(set(r['prompt_hash'] for r in rows))
        arrays={};payload={'ids':np.array(ids),'targets':target}
        for name,pred in predictions.items():
            record=(freeze if name.startswith('ordinal_median_compact3') else parent)['models'][name]
            ix=np.flatnonzero(pred['splits']==split);assert pred['ids'][ix].tolist()==ids
            for cal in [0,1]:
                score=pred['scores'][ix].astype(float)
                if cal:score=transformed(score,record['calibration'])
                ce,mse=losses(score,target);arrays[name,cal]=(ce,mse)
                for key,value in [('ce',ce),('mse',mse)]:payload[f'{name}__cal{cal}__{key}']=value
                individuals.append({'split':split,'name':name,'method':record['method'],'seed':record['seed'],'calibrated':cal,
                    'soft_consensus_ce':float(ce.mean()),'consensus_mse':float(mse.mean()),'selected_step':record['selected_step']})
        averaged={}
        for method in ['ordinal_median_compact3','ordinal_median_graph3']:
            for cal in [0,1]:
                ce,mse=[np.mean([arrays[f'{method}_seed{s}',cal][j] for s in [20261201,20261202]],axis=0) for j in range(2)]
                averaged[method,cal]=(ce,mse)
                aggregates.append({'split':split,'method':method,'calibrated':cal,'soft_consensus_ce':float(ce.mean()),'consensus_mse':float(mse.mean())})
        index=np.random.default_rng(bootstrap_seed).integers(0,n,size=(10000,n));gains=[];intervals=[]
        for j in range(2):
            difference=averaged['ordinal_median_graph3',1][j]-averaged['ordinal_median_compact3',1][j]
            gains.append(float(difference.mean()));intervals.append(np.quantile(difference[index].mean(1),[.025,.975]).tolist())
        contrasts.append({'split':split,'baseline':'ordinal_median_graph3','candidate':'ordinal_median_compact3','calibrated':1,
            'ce_gain':gains[0],'ce_interval':intervals[0],'mse_gain':gains[1],'mse_interval':intervals[1],
            'interval_scope':'supplementary descriptive95%','bootstrap_draws':10000,'bootstrap_seed':bootstrap_seed})
        np.savez_compressed(out/(split+'_losses.npz'),**payload)
    result={'completed_utc':datetime.now(timezone.utc).isoformat(),'individuals':individuals,'aggregates':aggregates,'contrasts':contrasts,
        'new_fits':2,'T7_primary_family_unchanged':True,'evaluation_model_freeze_sha256':digest(BASE/'T8_MODEL_FREEZE.json'),
        'prediction_freeze_sha256':digest(out/'PREDICTION_FREEZE.json'),'evaluator_sha256':digest(Path(__file__)),
        'loss_files_sha256':{s:digest(out/(s+'_losses.npz')) for s in ['multipref','helpsteer']}}
    assert len(individuals)==16 and len(aggregates)==8 and len(contrasts)==2
    with (out/'result.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps({'completed':True,'supplementary_contrasts':contrasts},indent=2))


if __name__=='__main__':main()
