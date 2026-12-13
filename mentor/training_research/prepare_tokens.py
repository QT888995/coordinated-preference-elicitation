"""Select full-input training/development and two label-blind confirmation waves."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from text_inputs import BASE, tokenizer, pack

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def rows(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]

def main():
    out = BASE / 'tokens'
    out.mkdir(exist_ok=True)
    assert not (out / 'manifest.json').exists(), 'Token selection already frozen.'
    probe = json.loads((BASE / 'resource_probe.json').read_text())
    assert probe['passed'] and probe['sequence_length'] == 512
    tok, counts, selected = tokenizer(), Counter(), {}
    old = rows(BASE / 'data/multipref_pairs.jsonl')
    for row in old:
        content = [row['prompt'], row['response_a'], row['response_b']]
        row['selection_hash'] = hashlib.sha256(json.dumps(content, ensure_ascii=False).encode()).hexdigest()
    old.sort(key=lambda r: (r['selection_hash'], r['id']))
    for split, cap in [('train', 1024), ('development', 256)]:
        chosen = []
        for row in old:
            if row['split'] != split:
                continue
            counts['old_' + split + '_total'] += 1
            item = pack(row, tok)
            if max(map(len, item['input_ids'])) > 512:
                counts['old_' + split + '_over_length'] += 1
                continue
            counts['old_' + split + '_eligible'] += 1
            if len(chosen) < cap:
                votes = row['votes_by_role']['expert'] + row['votes_by_role']['normal']
                item['target_soft'] = sum(votes) / len(votes)
                item['target_hard'] = float(item['target_soft'] > .5) if item['target_soft'] != .5 else .5
                item['votes_by_role'] = row['votes_by_role']
                chosen.append(item)
        assert chosen
        selected[split] = chosen
    del old
    groups = defaultdict(list)
    for row in rows(BASE / 'data/confirmation_inputs.jsonl'):
        groups[(row['wave'], row['prompt_hash'])].append(row)
    for wave in [1, 2]:
        chosen, chosen_prompts = [], set()
        for (w, key), group in sorted(groups.items()):
            if w != wave:
                continue
            counts[f'confirmation_wave{wave}_total_prompts'] += 1
            eligible = []
            for row in sorted(group, key=lambda r: r['id']):
                item = pack(row, tok)
                counts[f'confirmation_wave{wave}_total_pairs'] += 1
                if max(map(len, item['input_ids'])) <= 512:
                    eligible.append(item)
                    counts[f'confirmation_wave{wave}_eligible_pairs'] += 1
                else:
                    counts[f'confirmation_wave{wave}_over_length'] += 1
            if eligible:
                counts[f'confirmation_wave{wave}_eligible_prompts'] += 1
                if len(chosen_prompts) < 1024:
                    chosen.extend(eligible)
                    chosen_prompts.add(key)
        assert chosen
        selected[f'confirmation_wave{wave}'] = chosen
    assert not {r['prompt_hash'] for r in selected['train']} & {r['prompt_hash'] for r in selected['development']}
    assert not {r['prompt_hash'] for r in selected['confirmation_wave1']} & {r['prompt_hash'] for r in selected['confirmation_wave2']}
    for name, records in selected.items():
        assert len({r['id'] for r in records}) == len(records)
        assert all(max(map(len, r['input_ids'])) <= 512 for r in records)
        if name.startswith('confirmation'):
            assert all(not any(k in r for k in ['target_soft', 'target_hard', 'raw_strengths', 'votes_by_role']) for r in records)
        path = out / (name + '.jsonl')
        with path.open('w', encoding='utf-8') as stream:
            for r in records:
                stream.write(json.dumps(r, separators=(',', ':')) + '\n')
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'max_full_sequence_tokens': 512,
                'truncated_examples': 0, 'resource_probe_sha256': sha(BASE / 'resource_probe.json'),
                'source_inputs_sha256': {n: sha(BASE / 'data' / n) for n in ['multipref_pairs.jsonl', 'confirmation_inputs.jsonl']},
                'tokenizer_sha256': {n: sha(BASE / 'assets/model' / n) for n in ['tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt']},
                'counts': dict(counts), 'selected_pairs': {n: len(r) for n, r in selected.items()},
                'selected_prompts': {n: len({r['prompt_hash'] for r in rr}) for n, rr in selected.items()},
                'packed_tokens': {n: sum(sum(map(len, r['input_ids'])) for r in rr) for n, rr in selected.items()},
                'files_sha256': {n: sha(out / (n + '.jsonl')) for n in selected},
                'label_boundary': 'Confirmation input IDs fixed without reading confirmation_labels.jsonl.'}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in manifest.items() if k not in ['tokenizer_sha256', 'source_inputs_sha256', 'files_sha256']}, indent=2))

if __name__ == '__main__':
    main()
