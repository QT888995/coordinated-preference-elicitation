"""Generate wave1 predictions from frozen adapters, without any human labels."""
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from safetensors.torch import load_file
import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from training_core import BASE, load_policy, pair_logp, tokenizer

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    freeze_path = BASE / 'MODEL_FREEZE.json'
    freeze = json.loads(freeze_path.read_text())
    assert args.name == 'base' or args.name in freeze['models']
    for relative in ['predict_confirmation.py', 'training_core.py', 'text_inputs.py', 'tokens/confirmation_wave1.jsonl']:
        assert digest(BASE / relative) == freeze['files_sha256'][relative]
    out = BASE / 'confirmation_predictions'
    out.mkdir(exist_ok=True)
    destination = out / (args.name+'.npz')
    receipt_path = out / (args.name+'.json')
    freeze_sha = digest(freeze_path)
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        assert receipt['model_freeze_sha256'] == freeze_sha and digest(destination) == receipt['predictions_sha256']
        print(json.dumps({'already_complete': args.name})); return
    items = [json.loads(line) for line in (BASE / 'tokens/confirmation_wave1.jsonl').open(encoding='utf-8')]
    assert len(items) == 1025 and all('target_soft' not in r and 'raw_strengths' not in r for r in items)
    partial = out / (args.name+'.partial.npz')
    logps, scores, start = np.zeros((len(items), 2), dtype=np.float32), np.zeros(len(items)), 0
    if partial.exists():
        with np.load(partial) as archive:
            assert str(archive['model_freeze_sha256']) == freeze_sha
            logps, scores, start = archive['logps'], archive['scores'], int(archive['done'])
    reference = None
    if args.name != 'base':
        with np.load(out / 'base.npz') as archive:
            assert archive['ids'].tolist() == [r['id'] for r in items] and int(archive['done']) == len(items)
            reference = archive['logps']
    model, dtype = load_policy(freeze['models'][args.name]['seed'] if args.name != 'base' else 20261201)
    if args.name != 'base':
        record = freeze['models'][args.name]
        folder = BASE / record['adapter_path']
        assert digest(folder / 'adapter_model.safetensors') == record['adapter_sha256']
        assert digest(folder / 'adapter_config.json') == record['adapter_config_sha256']
        state = load_file(str(folder / 'adapter_model.safetensors'), device='cuda:0')
        assert set(state) == set(get_peft_model_state_dict(model))
        set_peft_model_state_dict(model, state)
        assert all(torch.equal(value, state[name]) for name, value in get_peft_model_state_dict(model).items())
    model.eval()
    tok = tokenizer()
    started = time.perf_counter()
    def save(done):
        temporary = out / (args.name+'.checkpoint.npz')
        np.savez_compressed(temporary, logps=logps, scores=scores, done=np.array(done),
                            ids=np.array([r['id'] for r in items]),
                            model_freeze_sha256=np.array(freeze_sha))
        temporary.replace(partial)
    with torch.no_grad():
        for i in range(start, len(items)):
            lp = pair_logp(model, items[i], tok.pad_token_id)
            assert torch.isfinite(lp).all()
            logps[i] = lp.cpu().numpy()
            if reference is not None:
                scores[i] = float(.1*((lp[0]-lp[1])-float(reference[i, 0]-reference[i, 1])))
            if (i+1) % 16 == 0:
                del lp
                gc.collect(); torch.cuda.empty_cache()
            if (i+1) % 128 == 0:
                save(i+1)
                print(json.dumps({'model': args.name, 'completed': i+1, 'total': len(items)}), flush=True)
    save(len(items)); partial.replace(destination)
    receipt = {'name': args.name, 'model_freeze_sha256': freeze_sha,
               'predictions_sha256': digest(destination), 'pairs': len(items),
               'peak_cuda_mb_this_process': torch.cuda.max_memory_allocated()/2**20,
               'elapsed_seconds_this_process': time.perf_counter()-started,
               'scope': 'Wave1 inputs only; no confirmation label file opened.'}
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps(receipt, indent=2), flush=True)

if __name__ == '__main__':
    main()
