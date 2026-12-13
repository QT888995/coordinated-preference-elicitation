"""Actual fixed-budget LoRA preference training; development-only checkpoint selection."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from transformers import get_cosine_schedule_with_warmup
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'training_research'))
from training_core import load_policy, pair_logp, tokenizer
BASE=Path(__file__).resolve().parent

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def read(name):
    return [json.loads(line) for line in (BASE / 'tokens' / (name + '.jsonl')).read_text().splitlines()]

def evaluate(model, items, references, pad_id):
    model.eval()
    scores = []
    with torch.no_grad():
        for item, ref in zip(items, references):
            lp = pair_logp(model, item, pad_id)
            scores.append(float(.1 * ((lp[0] - lp[1]) - float(ref[0] - ref[1]))))
            if len(scores) % 32 == 0:
                torch.cuda.empty_cache()
    score = np.array(scores)
    target = np.array([r['target_soft'] for r in items])
    probability = torch.sigmoid(torch.tensor(score)).numpy()
    ce = np.logaddexp(0., score) - target * score
    brier = (probability-target)**2
    groups = defaultdict(list)
    for i, item in enumerate(items):
        groups[item['prompt_hash']].append(i)
    metrics = {'development_soft_ce': float(np.mean([ce[ix].mean() for ix in groups.values()])),
               'development_consensus_mse': float(np.mean([brier[ix].mean() for ix in groups.values()])),
               'development_pairs': len(items), 'development_prompts': len(groups)}
    return metrics, score, probability

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', required=True, choices=['ordinal_mean_full4', 'ordinal_median_full4', 'ordinal_median_ind3', 'ordinal_median_graph3'])
    parser.add_argument('--seed', type=int, choices=[20261201, 20261202], required=True)
    parser.add_argument('--design-manifest', type=Path, required=True)
    args = parser.parse_args()
    assert args.method.replace('_', '').isalnum()
    out = BASE / 'runs' / f'{args.method}_seed{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / 'result.json').exists(), 'Completed run already frozen.'
    source = json.loads((BASE / 'tokens/manifest.json').read_text())
    receipt = json.loads((BASE / 'features/reference_receipt.json').read_text())
    assert receipt['passed'] and digest(BASE / 'tokens/manifest.json') == receipt['token_manifest_sha256']
    assert digest(BASE / 'REFERENCE_SOURCE_PROTOCOL.md') == receipt['protocol_sha256']
    for name in ['train', 'development']:
        assert digest(BASE / 'tokens' / (name + '.jsonl')) == source['files_sha256'][name]
    train, development = read('train'), read('development')
    with np.load(BASE / 'features/references.npz') as archive:
        reference = {k: archive[k] for k in archive.files}
    assert [r['id'] for r in train] == reference['train_ids'].tolist()
    assert [r['id'] for r in development] == reference['development_ids'].tolist()
    assert len(train) == 1024 and len(development) == 256
    design = None
    design_sha = None
    if args.design_manifest:
        design = json.loads(args.design_manifest.read_text(encoding='utf-8'))
        design_sha = digest(args.design_manifest)
        audit_file = design.get('audit_file', 'T7_PRETRAIN_AUDIT.json')
        assert audit_file in ['T7_PRETRAIN_AUDIT.json']
        audit = json.loads((BASE / audit_file).read_text())
        assert audit['passed'] and any(r['method'] == args.method and r['seed'] == args.seed and r['sha256'] == design_sha
                                      for r in audit['runs'])
        assert design['method'] == args.method and design['seed'] == args.seed and design['batch_size'] == 32
        assert len(design['order']) == len(design['targets']) == 1024
        assert set(design['order']) == set(reference['train_ids'].tolist())
        assert all(0 <= y <= 1 for y in design['targets'])
        assert design['token_manifest_sha256'] == receipt['token_manifest_sha256']
        protocol_file = design.get('training_protocol_file', 'T7_NONLINEAR_TRAINING_PROTOCOL.md')
        assert protocol_file in ['T7_NONLINEAR_TRAINING_PROTOCOL.md']
        assert digest(BASE / protocol_file) == design['protocol_sha256']
    else:
        assert args.method in ['hard', 'soft']
    tok = tokenizer()
    model, dtype = load_policy(args.seed, checkpointing=True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    frozen = next(p for p in model.parameters() if not p.requires_grad)
    sentinel = frozen.detach().reshape(-1)[:32].clone()
    optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=0., foreach=False)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=3, num_training_steps=32)
    order = np.random.default_rng(args.seed).permutation(len(train))
    if design:
        positions = {r['id']: i for i, r in enumerate(train)}
        order = np.array([positions[key] for key in design['order']])
        design_targets = dict(zip(design['order'], design['targets']))
    checkpoints = {0, 8, 16, 24, 32}
    history, next_step, gradient_clips = [], 0, 0
    resume = out / 'resume.pt'
    if resume.exists():
        saved = torch.load(resume, map_location='cpu', weights_only=True)
        assert saved['token_manifest_sha256'] == receipt['token_manifest_sha256']
        assert saved.get('design_manifest_sha256') == design_sha
        set_peft_model_state_dict(model, saved['adapter'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        history, next_step = saved['history'], saved['next_step']
        gradient_clips = saved.get('gradient_clip_steps', 0)
    started = time.perf_counter()

    def save_resume(step):
        state = {'adapter': get_peft_model_state_dict(model), 'optimizer': optimizer.state_dict(),
                 'scheduler': scheduler.state_dict(), 'next_step': step, 'history': history,
                 'gradient_clip_steps': gradient_clips,
                 'design_manifest_sha256': design_sha,
                 'token_manifest_sha256': receipt['token_manifest_sha256']}
        temporary = out / 'resume.pt.part'
        torch.save(state, temporary)
        temporary.replace(resume)

    def checkpoint_at(step):
        metrics, scores, probability = evaluate(model, development, reference['development_logps'], tok.pad_token_id)
        row = {'step': step, **metrics}
        history.append(row)
        folder = out / f'step_{step:03d}'
        model.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False)
        np.savez_compressed(folder / 'development_predictions.npz', scores=scores, probabilities=probability,
                            targets=np.array([r['target_soft'] for r in development]),
                            ids=np.array([r['id'] for r in development]),
                            prompt_hashes=np.array([r['prompt_hash'] for r in development]))
        assert torch.equal(sentinel, frozen.detach().reshape(-1)[:32])
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        save_resume(step)
        print(json.dumps({'event': 'development_checkpoint', 'method': args.method, 'seed': args.seed,
                          **row, 'elapsed_seconds': round(time.perf_counter() - started, 2)}), flush=True)

    if next_step == 0 and not history:
        checkpoint_at(0)
    block_stop = min(next_step + 8, 32)
    for step in range(next_step, block_stop):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for index in order[step*32:(step+1)*32]:
            item = train[int(index)]
            lp = pair_logp(model, item, tok.pad_token_id)
            ref = reference['train_logps'][index]
            logit = .1 * ((lp[0] - lp[1]) - float(ref[0] - ref[1]))
            y = design_targets[item['id']] if design else item['target_hard' if args.method == 'hard' else 'target_soft']
            loss = F.binary_cross_entropy_with_logits(logit, torch.tensor(y, device='cuda:0'))
            assert torch.isfinite(loss)
            (loss / 32).backward()
            total += float(loss.detach()) / 32
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.)
        assert torch.isfinite(norm)
        gradient_clips += int(norm > 1)
        optimizer.step(); scheduler.step()
        torch.cuda.empty_cache()
        if (step + 1) % 2 == 0:
            event = {'step': step + 1, 'method': args.method, 'seed': args.seed, 'microbatch_mean_loss': total,
                     'gradient_norm_before_clip': float(norm), 'elapsed_seconds': time.perf_counter() - started}
            with (out / 'training_log.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(event) + '\n')
            print(json.dumps(event), flush=True)
            save_resume(step + 1)
        if step + 1 in checkpoints:
            checkpoint_at(step + 1)
    save_resume(block_stop)
    if block_stop < 32:
        print(json.dumps({'block_completed': block_stop, 'method': args.method, 'seed': args.seed}), flush=True)
        return
    best_loss = min(r['development_soft_ce'] for r in history)
    best = min((r for r in history if r['development_soft_ce'] <= best_loss + 1e-10), key=lambda r: r['step'])
    selected = out / f"step_{best['step']:03d}"
    assert torch.equal(sentinel, frozen.detach().reshape(-1)[:32])
    result = {'completed_utc': datetime.now(timezone.utc).isoformat(), 'method': args.method, 'seed': args.seed,
              'optimizer_steps': 32, 'batch_size': 32, 'training_pairs': 1024, 'training_tokens': source['packed_tokens']['train'],
              'beta': .1, 'dtype': str(dtype), 'gradient_clip_steps': gradient_clips,
              'history': history, 'selected_step': best['step'], 'selected_metrics': best,
              'selected_adapter_path': str(selected.relative_to(BASE)),
              'selected_adapter_sha256': digest(selected / 'adapter_model.safetensors'),
              'token_manifest_sha256': receipt['token_manifest_sha256'], 'protocol_sha256': receipt['protocol_sha256'],
              'training_protocol_sha256': design['protocol_sha256'] if design else receipt['protocol_sha256'],
              'design_manifest_sha256': design_sha,
              'design': {k: v for k, v in design.items() if k not in ['order', 'targets', 'source_indices']} if design else None,
              'peak_cuda_mb_last_process': torch.cuda.max_memory_allocated() / 2**20,
              'elapsed_seconds_this_process': time.perf_counter() - started,
              'scope': 'T7 ordinal consensus training; common median development target; no evaluation outcome selection.'}
    (out / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k not in ['history', 'design']}, indent=2), flush=True)

if __name__ == '__main__':
    main()
