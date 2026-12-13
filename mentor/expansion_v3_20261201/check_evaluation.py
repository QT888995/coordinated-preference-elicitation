"""Independently rebuild T7 scores, consensus targets, calibration optima and all contrasts."""
from collections import Counter
from datetime import datetime
import hashlib,json,math
from pathlib import Path
from statistics import median
import numpy as np

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
METHODS=['ordinal_mean_full4','ordinal_median_full4','ordinal_median_ind3','ordinal_median_graph3']


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def affine(score,c):
    x=(score-c['center'])/c['scale'] if c['scale']>1e-10 else np.zeros_like(score)
    return c['intercept']+c['slope']*x


def scalar_scores(scores,targets):
    ce=[];mse=[]
    for z,y in zip(scores,targets):
        value=float(z);ex=math.exp(-abs(value))
        probability=1/(1+ex) if value>=0 else ex/(1+ex)
        ce.append(max(value,0)+math.log1p(ex)-float(y)*value)
        mse.append((probability-float(y))**2)
    return np.array(ce),np.array(mse)


def main():
    result=json.loads((BASE/'evaluation_results/result.json').read_text(encoding='utf-8'))
    freeze=json.loads((BASE/'MODEL_FREEZE.json').read_text(encoding='utf-8'));model_sha=digest(BASE/'MODEL_FREEZE.json')
    assert model_sha==result['model_freeze_sha256'] and len(freeze['models'])==8
    for rel,sha in freeze['files_sha256'].items():assert digest(BASE/rel)==sha,rel
    code=json.loads((BASE/'ANALYSIS_CODE_FREEZE.json').read_text(encoding='utf-8'))
    for rel,sha in code['files_sha256'].items():assert digest(BASE/rel)==sha,rel
    first=json.loads((BASE/'evaluation_results/FIRST_EVALUATION.json').read_text(encoding='utf-8'))
    assert datetime.fromisoformat(code['frozen_utc'])<datetime.fromisoformat(freeze['frozen_utc'])<datetime.fromisoformat(first['first_comparison_utc'])
    assert first['evaluator_sha256']==digest(BASE/'evaluate_t7.py')
    dev=[json.loads(l) for l in (BASE/'tokens/development.jsonl').open(encoding='utf-8')]
    target=np.array([r['target_soft'] for r in dev]);counts=Counter(r['prompt_hash'] for r in dev)
    weight=np.array([1/(len(counts)*counts[r['prompt_hash']]) for r in dev])
    with np.load(BASE/'features/references.npz') as z:dlp=z['development_logps'].astype(float)
    lengths=np.array([[len(v)-r['prefix_length'] for v in r['input_ids']] for r in dev])
    dev_scores={'constant':np.zeros(len(dev)),'base_lm_sum':dlp[:,0]-dlp[:,1],
                'base_lm_mean':dlp[:,0]/lengths[:,0]-dlp[:,1]/lengths[:,1]}
    for name,r in freeze['models'].items():
        folder=BASE/r['adapter_path'];run_path=BASE/'runs'/name/'result.json'
        run=json.loads(run_path.read_text(encoding='utf-8'))
        assert digest(folder/'adapter_model.safetensors')==r['adapter_sha256']
        assert digest(folder/'adapter_config.json')==r['adapter_config_sha256'] and digest(run_path)==r['run_result_sha256']
        assert [v['step'] for v in run['history']]==[0,8,16,24,32]
        lowest=min(v['development_soft_ce'] for v in run['history'])
        assert r['selected_step']==min(v['step'] for v in run['history'] if v['development_soft_ce']<=lowest+1e-10)
        with np.load(folder/'development_predictions.npz') as z:
            assert z['ids'].tolist()==[v['id'] for v in dev] and np.array_equal(z['targets'],target)
            dev_scores[name]=z['scores'].astype(float)
    for name,score in dev_scores.items():
        c=freeze['models'][name]['calibration'] if name in freeze['models'] else freeze['baselines'][name]
        x=(score-c['center'])/c['scale'] if c['scale']>1e-10 else np.zeros_like(score)
        zz=c['intercept']+c['slope']*x
        pp=1/(1+np.exp(-zz));residual=weight*(pp-target)
        assert max(abs(residual.sum()),abs(residual@x+.001*c['slope']))<2e-6
    pred_freeze=json.loads((BASE/'PREDICTION_FREEZE.json').read_text(encoding='utf-8'))
    assert digest(BASE/'PREDICTION_FREEZE.json')==result['prediction_freeze_sha256']
    archives={}
    for name,r in pred_freeze['files'].items():
        path=BASE/'evaluation_predictions'/(name+'.npz')
        assert digest(path)==r['archive_sha256'] and digest(path.with_suffix('.json'))==r['receipt_sha256']
        with np.load(path) as z:archives[name]={k:z[k] for k in z.files}
        assert int(archives[name]['done'])==681 and str(archives[name]['model_freeze_sha256'])==model_sha
    max_logit_error=0.
    for name,z in archives.items():
        if name=='base':continue
        lp=z['logps'];ref=archives['base']['logps']
        rebuilt=np.float32(.1)*((lp[:,0]-lp[:,1])-(ref[:,0]-ref[:,1]))
        error=float(np.max(abs(rebuilt.astype(float)-z['scores'])))
        assert error<1e-7;max_logit_error=max(max_logit_error,error)
    rawmp={r['id']:r for r in map(json.loads,(ROOT/'data/derived/multipref.jsonl').open(encoding='utf-8'))}
    rawhs={r['id']:r['raw_strengths'] for r in map(json.loads,(BASE.parent/'training_research/data/confirmation_labels.jsonl').open(encoding='utf-8'))}
    labels={'B-is-clearly-better':0.,'B-is-slightly-better':.25,'Tie':.5,'A-is-slightly-better':.75,'A-is-clearly-better':1.}
    max_score_error=0.;all_losses={}
    for split,n,seed in [('multipref',505,20261210),('helpsteer',176,20261211)]:
        sealed=BASE/f'sealed/{split}.jsonl';assert digest(sealed)==freeze['sealed_sha256'][split]
        rows=[json.loads(l) for l in sealed.open(encoding='utf-8')]
        for row in rows:
            values=[labels[v['overall_pref']] for g in ['expert','normal'] for v in rawmp[row['id']]['groups'][g]] if split=='multipref' else [(3-v)/6 for v in rawhs[row['id']]]
            assert len(values)==4 and values==row['complete_values'] and median(values)==row['target']
        y=np.array([r['target'] for r in rows]);ids=[r['id'] for r in rows];ix=np.flatnonzero(archives['base']['splits']==split)
        assert len(rows)==n and archives['base']['ids'][ix].tolist()==ids
        inputs=[json.loads(l) for l in (BASE/f'evaluation_inputs/{split}.jsonl').open(encoding='utf-8')]
        sizes=np.array([[len(v)-r['prefix_length'] for v in r['input_ids']] for r in inputs])
        lp=archives['base']['logps'][ix].astype(float)
        refs={'constant':np.zeros(n),'base_lm_sum':lp[:,0]-lp[:,1],
              'base_lm_mean':lp[:,0]/sizes[:,0]-lp[:,1]/sizes[:,1]}
        scored={}
        for name,r in freeze['models'].items():
            for cal in [0,1]:
                zz=archives[name]['scores'][ix].astype(float)
                if cal:zz=affine(zz,r['calibration'])
                scored[name,cal]=scalar_scores(zz,y)
        for name,score in refs.items():scored[name,1]=scalar_scores(affine(score,freeze['baselines'][name]),y)
        for row in [r for r in result['individuals'] if r['split']==split]:
            ce,mse=scored[row['name'],row['calibrated']]
            error=max(abs(float(ce.mean())-row['soft_consensus_ce']),abs(float(mse.mean())-row['consensus_mse']))
            assert error<1e-12;max_score_error=max(max_score_error,error)
        for row in [r for r in result['aggregates'] if r['split']==split]:
            name,cal=row['method'],row['calibrated']
            if name in refs:ce,mse=scored[name,1]
            else:ce,mse=[np.mean([scored[f'{name}_seed{s}',cal][j] for s in [20261201,20261202]],axis=0) for j in range(2)]
            assert abs(ce.mean()-row['soft_consensus_ce'])<1e-12 and abs(mse.mean()-row['consensus_mse'])<1e-12
        samples=np.random.default_rng(seed).integers(0,n,size=(10000,n))
        for row in [r for r in result['contrasts'] if r['split']==split]:
            baseline,candidate=row['baseline'],row['candidate']
            differences=[np.mean([scored[f'{baseline}_seed{s}',1][j]-scored[f'{candidate}_seed{s}',1][j] for s in [20261201,20261202]],axis=0) for j in range(2)]
            for j,(metric,tail) in enumerate([('ce',.05/6 if split=='multipref' else .025),('mse',.025)]):
                delta=differences[j];interval=np.quantile(delta[samples].mean(1),[tail,1-tail])
                assert abs(float(delta.mean())-row[metric+'_gain'])<1e-12
                assert np.max(abs(interval-row[metric+'_interval']))<1e-12
        loss_path=BASE/f'evaluation_results/{split}_losses.npz';assert digest(loss_path)==result['loss_files_sha256'][split]
        with np.load(loss_path) as z:
            assert z['ids'].tolist()==ids and np.array_equal(z['targets'],y)
            for (name,cal),(ce,mse) in scored.items():
                assert np.max(abs(z[f'{name}__cal{cal}__ce']-ce))<1e-12
                assert np.max(abs(z[f'{name}__cal{cal}__mse']-mse))<1e-12
        all_losses[split]=n
    receipt={'passed':True,'models':8,'prediction_archives':9,'individual_rows':38,'aggregate_rows':22,'contrasts':6,
        'split_sizes':all_losses,'max_score_error':max_score_error,'max_FP32_logit_error':max_logit_error,
        'checker_sha256':digest(Path(__file__)),'result_sha256':digest(BASE/'evaluation_results/result.json'),
        'model_freeze_sha256':model_sha,'primary_family3_and_external_descriptive_intervals_verified':True,
        'new_evaluation_scores_not_used_for_selection':True,'ground_truth_accuracy_claimed':False}
    with (BASE/'INDEPENDENT_EVALUATION_CHECK.json').open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2)
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
