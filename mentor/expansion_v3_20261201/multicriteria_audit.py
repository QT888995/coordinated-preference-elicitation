"""Stream exact leave-one-out vector consensus checks on all public MultiPref panels."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent
SOURCE=BASE.parents[1]/'data/derived/multipref.jsonl'
FIELDS=['helpful_pref','truthful_pref','harmless_pref','overall_pref']
LEVELS={'B-is-clearly-better':0.,'B-is-slightly-better':.25,'Tie':.5,'A-is-slightly-better':.75,'A-is-clearly-better':1.}
WEIGHTS=np.array([[1/3,1/3,1/3],[.5,.25,.25],[.25,.5,.25],[.25,.25,.5]])


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    out=BASE/'multicriteria';out.mkdir(exist_ok=True);assert not (out/'result.json').exists()
    count=0;covariance=np.zeros((4,4));first=np.zeros(4);second=np.zeros((4,4));max_error=0.;nonzero=0;bias_sum=0.;max_bias=0.
    with (out/'panels.jsonl').open('x',encoding='utf-8') as log:
        for row in map(json.loads,SOURCE.open(encoding='utf-8')):
            people=[v for role in ['expert','normal'] for v in row['groups'][role]];assert len(people)==4
            values=np.array([[LEVELS[v[f]] for f in FIELDS] for v in people])
            full=np.sort(values,axis=0)[1:3].mean(0)
            partial=np.array([np.sort(np.delete(values,j,axis=0),axis=0)[1] for j in range(4)])
            error=float(np.max(abs(partial.mean(0)-full)));assert error<1e-15;max_error=max(max_error,error)
            centered=partial-full;cov=centered.T@centered/4;assert np.linalg.eigvalsh(cov).min()>-1e-14
            scalar=partial[:,:3]@WEIGHTS.T;targets=WEIGHTS@full[:3]
            variances=((scalar-targets)**2).mean(0)
            assert np.max(abs(variances-np.diag(WEIGHTS@cov[:3,:3]@WEIGHTS.T)))<1e-14
            adaptive_bias=float(partial[:,:3].max(1).mean()-full[:3].max());assert adaptive_bias>=-1e-15
            count+=1;covariance+=cov;first+=full;second+=np.outer(full,full)
            nonzero+=adaptive_bias>1e-15;bias_sum+=adaptive_bias;max_bias=max(max_bias,adaptive_bias)
            log.write(json.dumps({'id':row['id'],'full_consensus':full.tolist(),'partial_consensus':partial.tolist(),
                'covariance':cov.tolist(),'fixed_weight_variances':variances.tolist(),'postquery_max_bias':adaptive_bias})+'\n')
    assert count==10461
    witness=np.array([[0,1,0],[0,1,0],[1,0,0],[1,0,0]],dtype=float)
    full=np.median(witness,axis=0);observed=np.array([np.median(np.delete(witness,j,0),axis=0) for j in range(4)])
    assert full.max()==.5 and np.all(observed.max(1)==1)
    average=covariance/count
    result={'completed_utc':datetime.now(timezone.utc).isoformat(),'panels':count,'criterion_panels':4*count,'fields':FIELDS,
        'fixed_weights':WEIGHTS.tolist(),'fixed_weight_names':['equal','helpfulness','truthfulness','harmlessness'],
        'mean_query_covariance':average.tolist(),'fixed_weight_mean_variances':np.diag(WEIGHTS@average[:3,:3]@WEIGHTS.T).tolist(),
        'complete_target_mean':(first/count).tolist(),'complete_target_covariance':(second/count-np.outer(first/count,first/count)).tolist(),
        'max_vector_unbiasedness_error':max_error,'postquery_max_bias_panels':nonzero,
        'mean_postquery_max_bias':bias_sum/count,'max_postquery_max_bias':max_bias,
        'constructed_selection_witness':witness.tolist(),'witness_bias':.5,
        'weights_are_specified_scenarios':True,'new_training_fits':0,'ground_truth_accuracy_claimed':False,
        'source_sha256':sha(SOURCE),'panel_output_sha256':sha(out/'panels.jsonl'),'code_sha256':sha(Path(__file__))}
    with (out/'result.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ['constructed_selection_witness','mean_query_covariance','complete_target_covariance']},indent=2))


if __name__=='__main__':main()
