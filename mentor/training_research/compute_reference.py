"""Cache actual frozen-model scores and FP32 initial LoRA log-ratio gradients."""
from datetime import datetime, timezone
import hashlib
import json
import time
import gc
import numpy as np
import torch
from training_core import BASE, load_policy, pair_logp, tokenizer, check_packing_math

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def main():
    out = BASE / 'features'
    out.mkdir(exist_ok=True)
    assert not (out / 'reference_receipt.json').exists(), 'Reference export already completed.'
    protocol = BASE / 'T1_BASELINE_PROTOCOL.md'
    sha = digest(protocol)
    registration = protocol.with_suffix('.registered.json')
    if not registration.exists():
        registration.write_text(json.dumps({'registered_utc': datetime.now(timezone.utc).isoformat(), 'sha256': sha}, indent=2), encoding='utf-8')
    assert json.loads(registration.read_text())['sha256'] == sha
    check_packing_math()
    tok = tokenizer()
    data = {name: [json.loads(x) for x in (BASE / 'tokens' / (name + '.jsonl')).read_text().splitlines()]
            for name in ['train', 'development']}
    model, dtype = load_policy(20261201)
    model.eval()
    parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    assert all(torch.count_nonzero(p) == 0 for name, p in parameters if 'lora_B' in name)
    size = sum(p.numel() for _, p in parameters)
    matrix_path = out / 'train_logit_gradients.f32.npy'
    progress_path = out / 'export_progress.npz'
    if progress_path.exists():
        with np.load(progress_path) as saved:
            arrays = {k: saved[k] for k in saved.files}
        assert str(arrays['token_manifest_sha256']) == digest(BASE / 'tokens/manifest.json')
        matrix = np.load(matrix_path, mmap_mode='r+')
    else:
        arrays = {'train_logps': np.zeros((len(data['train']), 2), dtype=np.float32),
                  'development_logps': np.zeros((len(data['development']), 2), dtype=np.float32),
                  'train_gradient_norms': np.zeros(len(data['train'])),
                  'train_done': np.array(0), 'development_done': np.array(0),
                  'token_manifest_sha256': np.array(digest(BASE / 'tokens/manifest.json'))}
        matrix = np.lib.format.open_memmap(matrix_path, mode='w+', dtype=np.float32,
                                        shape=(len(data['train']), size))
    assert matrix.shape == (len(data['train']), size)
    started = time.perf_counter()
    name = 'train' if int(arrays['train_done']) < len(data['train']) else 'development'
    records = data[name]
    start = int(arrays[name + '_done'])
    stop = min(start + 32, len(records))
    for i in range(start, stop):
            item = records[i]
            (out / 'last_attempt.json').write_text(json.dumps({'phase': name, 'index': i, 'id': item['id']}), encoding='utf-8')
            if name == 'train':
                lp = pair_logp(model, item, tok.pad_token_id)
                scalar = .1 * (lp[0] - lp[1])
                gradients = torch.autograd.grad(scalar, [p for _, p in parameters])
                flat = torch.cat([g.detach().reshape(-1).float() for g in gradients])
                norm = float(flat.norm())
                assert np.isfinite(norm)
                matrix[i] = flat.cpu().numpy()
                arrays['train_gradient_norms'][i] = norm
                if i == 0:
                    with torch.no_grad(), model.disable_adapter():
                        explicit = pair_logp(model, item, tok.pad_token_id)
                    assert torch.allclose(lp.detach(), explicit, atol=1e-4, rtol=0)
                del scalar, gradients, flat
            else:
                with torch.no_grad():
                    lp = pair_logp(model, item, tok.pad_token_id)
            assert torch.isfinite(lp).all()
            arrays[name + '_logps'][i] = lp.detach().cpu().numpy()
            del lp
            if (i + 1) % 16 == 0:
                matrix.flush()
                gc.collect()
                torch.cuda.empty_cache()
            if (i + 1) % 64 == 0:
                print(json.dumps({'phase': name, 'completed': i + 1, 'cuda_reserved_mb': torch.cuda.memory_reserved()/2**20,
                                  'elapsed_seconds': round(time.perf_counter() - started, 2)}), flush=True)
    arrays[name + '_done'] = np.array(stop)
    matrix.flush()
    np.savez_compressed(progress_path, **arrays)
    if int(arrays['train_done']) < len(data['train']) or int(arrays['development_done']) < len(data['development']):
        print(json.dumps({'block_completed': name, 'train_done': int(arrays['train_done']),
                          'development_done': int(arrays['development_done'])}), flush=True)
        return
    for name, records in data.items():
        arrays[name + '_ids'] = np.array([r['id'] for r in records])
    matrix.flush()
    assert np.allclose(np.linalg.norm(matrix[[0, 31, 1023]], axis=1), arrays['train_gradient_norms'][[0, 31, 1023]], rtol=2e-5)
    np.savez_compressed(out / 'references.npz', **arrays)
    receipt = {'created_utc': datetime.now(timezone.utc).isoformat(), 'passed': True,
               'theta0_seed': 20261201, 'beta': .1, 'gradient_dtype': 'float32',
               'gradient_shape': list(matrix.shape), 'parameters': [{'name': n, 'shape': list(p.shape)} for n, p in parameters],
               'protocol_sha256': sha, 'token_manifest_sha256': digest(BASE / 'tokens/manifest.json'),
               'matrix_sha256': digest(matrix_path), 'references_sha256': digest(out / 'references.npz'),
               'peak_cuda_mb_last_process': torch.cuda.max_memory_allocated() / 2**20,
               'elapsed_seconds_last_process': time.perf_counter() - started,
               'scope': 'Actual initial DPO log-ratio gradients from inputs only; human votes not used for features, no confirmation labels accessed.'}
    (out / 'reference_receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in receipt.items() if k != 'parameters'}, indent=2), flush=True)

if __name__ == '__main__':
    main()
