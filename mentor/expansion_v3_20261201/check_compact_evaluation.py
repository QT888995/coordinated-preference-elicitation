"""Replay supplementary metrics from raw log probabilities and scalar loss arithmetic."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import numpy as np
from check_evaluation import digest,affine,scalar_scores

BASE=Path(__file__).resolve().parent


def main():
    check=json.loads((BASE/'INDEPENDENT_EVALUATION_CHECK.json').read_text());assert check['passed']
    assert check['result_sha256']==digest(BASE/'evaluation_results/result.json')
    result=json.loads((BASE/'compact_results/result.json').read_text())
    compact=json.loads((BASE/'T8_MODEL_FREEZE.json').read_text());parent=json.loads((BASE/'MODEL_FREEZE.json').read_text())
    for rel,value in compact['files_sha256'].items():assert digest(BASE/rel)==value,rel
    assert digest(BASE/'T8_MODEL_FREEZE.json')==result['evaluation_model_freeze_sha256']
    first=json.loads((BASE/'evaluation_results/FIRST_EVALUATION.json').read_text())
    code=json.loads((BASE/'T8_ANALYSIS_CODE_FREEZE.json').read_text())
    assert datetime.fromisoformat(code['frozen_utc'])<datetime.fromisoformat(compact['frozen_utc'])<datetime.fromisoformat(first['first_comparison_utc'])
    for rel,value in code['files_sha256'].items():assert digest(BASE/rel)==value
    dev=list(map(json.loads,(BASE/'tokens/development.jsonl').open()));target=np.array([r['target_soft'] for r in dev])
    counts=Counter(r['prompt_hash'] for r in dev);weight=np.array([1/(len(counts)*counts[r['prompt_hash']]) for r in dev])
    for name,r in compact['models'].items():
        folder=BASE/r['adapter_path'];run=json.loads((BASE/f'runs/{name}/result.json').read_text())
        assert digest(folder/'adapter_model.safetensors')==r['adapter_sha256']
        lowest=min(v['development_soft_ce'] for v in run['history'])
        assert r['selected_step']==min(v['step'] for v in run['history'] if v['development_soft_ce']<=lowest+1e-10)
        with np.load(folder/'development_predictions.npz') as z:
            score=z['scores'];assert z['ids'].tolist()==[r['id'] for r in dev]
        c=r['calibration'];x=(score-c['center'])/c['scale'] if c['scale']>1e-10 else np.zeros_like(score)
        p=1/(1+np.exp(-affine(score,c)));residual=weight*(p-target)
        assert max(abs(residual.sum()),abs(residual@x+.001*c['slope']))<2e-6
    pred_freeze=json.loads((BASE/'compact_results/PREDICTION_FREEZE.json').read_text())
    assert digest(BASE/'compact_results/PREDICTION_FREEZE.json')==result['prediction_freeze_sha256']
    archives={}
    with np.load(BASE/'evaluation_predictions/base.npz') as z:base=z['logps']
    with np.load(BASE/'compact_predictions/base.npz') as z:assert np.array_equal(z['logps'],base)
    max_logit=0.
    for name,r in pred_freeze['files'].items():
        directory='compact_predictions' if name.startswith('ordinal_median_compact3') else 'evaluation_predictions'
        path=BASE/directory/(name+'.npz');assert digest(path)==r['archive_sha256'] and digest(path.with_suffix('.json'))==r['receipt_sha256']
        with np.load(path) as z:archives[name]={k:z[k] for k in z.files}
        a=archives[name];lp=a['logps'];score=np.float32(.1)*((lp[:,0]-lp[:,1])-(base[:,0]-base[:,1]))
        error=float(np.max(abs(score.astype(float)-a['scores'])));max_logit=max(max_logit,error);assert error<1e-7
    for split,n,seed in [('multipref',505,20261213),('helpsteer',176,20261214)]:
        rows=list(map(json.loads,(BASE/f'sealed/{split}.jsonl').open()));y=np.array([r['target'] for r in rows]);ids=[r['id'] for r in rows]
        assert len(rows)==n;scored={}
        for name,a in archives.items():
            ix=np.flatnonzero(a['splits']==split);assert a['ids'][ix].tolist()==ids
            c=(compact if name.startswith('ordinal_median_compact3') else parent)['models'][name]['calibration']
            for cal in [0,1]:scored[name,cal]=scalar_scores(affine(a['scores'][ix],c) if cal else a['scores'][ix],y)
        path=BASE/f'compact_results/{split}_losses.npz';assert digest(path)==result['loss_files_sha256'][split]
        with np.load(path) as z:
            for (name,cal),(ce,mse) in scored.items():
                assert np.max(abs(ce-z[f'{name}__cal{cal}__ce']))<1e-12 and np.max(abs(mse-z[f'{name}__cal{cal}__mse']))<1e-12
        for r in [v for v in result['individuals'] if v['split']==split]:
            ce,mse=scored[r['name'],r['calibrated']]
            assert abs(ce.mean()-r['soft_consensus_ce'])<1e-12 and abs(mse.mean()-r['consensus_mse'])<1e-12
        for r in [v for v in result['aggregates'] if v['split']==split]:
            ce,mse=[np.mean([scored[f"{r['method']}_seed{s}",r['calibrated']][j] for s in [20261201,20261202]],axis=0) for j in range(2)]
            assert abs(ce.mean()-r['soft_consensus_ce'])<1e-12 and abs(mse.mean()-r['consensus_mse'])<1e-12
        r=next(v for v in result['contrasts'] if v['split']==split);samples=np.random.default_rng(seed).integers(0,n,size=(10000,n))
        for j,metric in enumerate(['ce','mse']):
            difference=np.mean([scored[f'ordinal_median_graph3_seed{s}',1][j]-scored[f'ordinal_median_compact3_seed{s}',1][j] for s in [20261201,20261202]],axis=0)
            assert abs(difference.mean()-r[metric+'_gain'])<1e-12
            assert np.max(abs(np.quantile(difference[samples].mean(1),[.025,.975])-r[metric+'_interval']))<1e-12
    receipt={'passed':True,'new_models':2,'individual_rows':16,'aggregate_rows':8,'contrasts':2,'max_FP32_logit_error':max_logit,
        'result_sha256':digest(BASE/'compact_results/result.json'),'parent_check_sha256':digest(BASE/'INDEPENDENT_EVALUATION_CHECK.json'),
        'checker_sha256':digest(Path(__file__)),'descriptive_intervals_only':True}
    with (BASE/'T8_INDEPENDENT_EVALUATION_CHECK.json').open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2)
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
