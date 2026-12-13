"""Full-input inference from frozen T7 adapters; evaluation labels are never opened."""
import argparse,gc,json,time
from pathlib import Path
import hashlib,sys
import numpy as np
import torch
from peft import get_peft_model_state_dict,set_peft_model_state_dict
from safetensors.torch import load_file

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(BASE.parent/'training_research'))
from training_core import load_policy,pair_logp,tokenizer


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--name',required=True);args=parser.parse_args()
    path=BASE/'T8_MODEL_FREEZE.json';freeze=json.loads(path.read_text(encoding='utf-8'));freeze_sha=digest(path)
    assert args.name=='base' or args.name in freeze['models']
    for rel in ['predict_compact.py','evaluation_inputs/multipref.jsonl','evaluation_inputs/helpsteer.jsonl']:
        assert digest(BASE/rel)==freeze['files_sha256'][rel]
    for rel,sha in freeze['reference_helpers_sha256'].items():assert digest(ROOT/rel)==sha,rel
    items=[];splits=[]
    for split in ['multipref','helpsteer']:
        rows=[json.loads(l) for l in (BASE/f'evaluation_inputs/{split}.jsonl').open(encoding='utf-8')]
        assert all('target' not in r and 'target_soft' not in r and 'complete_values' not in r for r in rows)
        items.extend(rows);splits.extend([split]*len(rows))
    assert len(items)==681
    out=BASE/'compact_predictions';destination=out/(args.name+'.npz');receipt_path=out/(args.name+'.json')
    if receipt_path.exists():
        receipt=json.loads(receipt_path.read_text(encoding='utf-8'))
        assert receipt['model_freeze_sha256']==freeze_sha and digest(destination)==receipt['predictions_sha256']
        print(json.dumps({'already_complete':args.name}));return
    partial=out/(args.name+'.partial.npz');logps=np.zeros((len(items),2),dtype=np.float32);scores=np.zeros(len(items));start=0
    if partial.exists():
        with np.load(partial) as z:
            assert str(z['model_freeze_sha256'])==freeze_sha and z['ids'].tolist()==[r['id'] for r in items]
            logps,scores,start=z['logps'],z['scores'],int(z['done'])
    reference=None
    if args.name!='base':
        with np.load(out/'base.npz') as z:
            assert int(z['done'])==len(items) and str(z['model_freeze_sha256'])==freeze_sha
            reference=z['logps']
    model,_=load_policy(freeze['models'][args.name]['seed'] if args.name!='base' else 20261201)
    if args.name!='base':
        record=freeze['models'][args.name];folder=BASE/record['adapter_path']
        assert digest(folder/'adapter_model.safetensors')==record['adapter_sha256']
        state=load_file(str(folder/'adapter_model.safetensors'),device='cuda:0')
        assert set(state)==set(get_peft_model_state_dict(model));set_peft_model_state_dict(model,state)
        assert all(torch.equal(v,state[k]) for k,v in get_peft_model_state_dict(model).items())
    tok=tokenizer();model.eval();started=time.perf_counter()
    def save(done):
        tmp=out/(args.name+'.checkpoint.npz')
        np.savez_compressed(tmp,logps=logps,scores=scores,done=np.array(done),ids=np.array([r['id'] for r in items]),
            splits=np.array(splits),model_freeze_sha256=np.array(freeze_sha))
        tmp.replace(partial)
    with torch.no_grad():
        for i in range(start,len(items)):
            lp=pair_logp(model,items[i],tok.pad_token_id);assert torch.isfinite(lp).all()
            logps[i]=lp.cpu().numpy()
            if reference is not None:scores[i]=float(.1*((lp[0]-lp[1])-float(reference[i,0]-reference[i,1])))
            if (i+1)%16==0:gc.collect();torch.cuda.empty_cache()
            if (i+1)%128==0:
                save(i+1);print(json.dumps({'name':args.name,'done':i+1,'total':len(items)}),flush=True)
    save(len(items));partial.replace(destination)
    receipt={'name':args.name,'model_freeze_sha256':freeze_sha,'predictions_sha256':digest(destination),'pairs':len(items),
        'labels_opened':False,'elapsed_seconds':time.perf_counter()-started,'peak_cuda_mb':torch.cuda.max_memory_allocated()/2**20}
    with receipt_path.open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2)
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
