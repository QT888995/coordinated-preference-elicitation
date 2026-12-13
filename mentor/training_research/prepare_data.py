"""Stream old training data and isolate new confirmation inputs without outcome summaries."""
from collections import Counter
from datetime import datetime, timezone
import csv
import gzip
import hashlib
import json
from pathlib import Path
import unicodedata
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parent
OUT = BASE / 'data'
OUT.mkdir(exist_ok=True)

def prompt_key(text):
    normalized = ' '.join(unicodedata.normalize('NFKC', text).split())
    return hashlib.sha256(normalized.encode('utf-8')).hexdigest()

def pair_key(row):
    parts = [prompt_key(row['prompt']), sorted([prompt_key(row['response_1']), prompt_key(row['response_2'])])]
    return hashlib.sha256(json.dumps(parts, separators=(',', ':')).encode()).hexdigest()

def write(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n')

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def main():
    assert prompt_key('Ａ\r\n B') == prompt_key('A B')
    assert prompt_key('answer A') != prompt_key('answer B')
    assert not (OUT / 'input_audit.json').exists(), 'Prepared data already exists; use a review copy.'
    receipts = {}
    for filename in ['T0_TRAINING_AND_CONFIRMATION.md', 'T0B_INPUT_ISOLATION.md']:
        protocol = BASE / filename
        registration = protocol.with_suffix('.registered.json')
        sha = digest(protocol)
        if not registration.exists():
            registration.write_text(json.dumps({'registered_utc': datetime.now(timezone.utc).isoformat(),
                                                 'sha256': sha}, indent=2), encoding='utf-8')
        assert json.loads(registration.read_text())['sha256'] == sha
        receipts[filename] = sha
    sources = {'multipref': ROOT / 'data/raw/multipref/data/train-00000-of-00001.parquet',
               'community': ROOT / 'data/raw/community/community_alignment.csv',
               'coval': ROOT / 'data/raw/coval/comparisons.jsonl',
               'confirmation': BASE / 'assets/confirmation/preference/preference.jsonl.gz'}
    seen, counts, split_prompts = set(), Counter(), {'train': set(), 'development': set()}
    label = {'A-is-clearly-better': 1., 'A-is-slightly-better': 1., 'Tie': .5,
             'B-is-slightly-better': 0., 'B-is-clearly-better': 0.}
    with (OUT / 'multipref_pairs.jsonl.part').open('w', encoding='utf-8') as target:
        for batch in pq.ParquetFile(sources['multipref']).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                key = prompt_key(row['text'])
                seen.add(key)
                split = 'train' if int(key[:8], 16) % 10 < 8 else 'development'
                split_prompts[split].add(key)
                groups = {role: row[role + '_worker_annotations'] for role in ['expert', 'normal']}
                assert all(len(v) == 2 for v in groups.values())
                votes = {role: [label[a['overall_pref']] for a in aa] for role, aa in groups.items()}
                assert row['completion_a'] != row['completion_b']
                write(target, {'id': str(row['comparison_id']), 'prompt': row['text'],
                               'response_a': row['completion_a'], 'response_b': row['completion_b'],
                               'prompt_hash': key, 'split': split, 'votes_by_role': votes,
                               'annotators_by_role': {role: [a['evaluator'] for a in aa] for role, aa in groups.items()},
                               'category': row['category']})
                counts['multipref_' + split] += 1
    assert not split_prompts['train'] & split_prompts['development']
    print('MultiPref exported; fingerprinting prior input panels.', flush=True)
    csv.field_size_limit(10_000_000)
    with sources['community'].open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['first_turn_prompt']:
                seen.add(prompt_key(row['first_turn_prompt']))
            counts['community_source_rows'] += 1
    with sources['coval'].open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            texts = []
            for message in row['prompt']['messages']:
                value = message['content']
                if isinstance(value, str):
                    texts.append(value)
                else:
                    assert isinstance(value, list)
                    texts.extend(x['text'] for x in value if x.get('type') == 'text')
            for value in texts + ['\n'.join(texts)]:
                if value:
                    seen.add(prompt_key(value))
            counts['coval_source_rows'] += 1
    for example in ['c#', 'Define Signal Discuss its various properties with the help of diagram']:
        seen.add(prompt_key(example))
    keys = Counter()
    with gzip.open(sources['confirmation'], 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            keys[pair_key(row)] += 1
            counts['confirmation_source_rows'] += 1
    with gzip.open(sources['confirmation'], 'rt', encoding='utf-8') as stream, \
         (OUT / 'confirmation_inputs.jsonl.part').open('w', encoding='utf-8') as inputs, \
         (OUT / 'confirmation_labels.jsonl.part').open('w', encoding='utf-8') as labels:
        for line in stream:
            row = json.loads(line)
            key, pk = pair_key(row), prompt_key(row['prompt'])
            if keys[key] != 1:
                counts['confirmation_duplicate_key_rows'] += 1
                continue
            if not all(row[k].strip() for k in ['prompt', 'response_1', 'response_2']) or prompt_key(row['response_1']) == prompt_key(row['response_2']):
                counts['confirmation_empty_or_identical'] += 1
                continue
            if pk in seen:
                counts['confirmation_prior_prompt_overlap'] += 1
                continue
            raw = row['all_preferences_unprocessed']
            strengths = [x['strength'] for x in raw]
            assert all(isinstance(x, int) and -3 <= x <= 3 for x in strengths)
            if not strengths:
                counts['confirmation_missing_raw_votes'] += 1
                continue
            wave = 1 + int(pk[-8:], 16) % 2
            write(inputs, {'id': key, 'prompt_hash': pk, 'wave': wave, 'prompt': row['prompt'],
                           'response_a': row['response_1'], 'response_b': row['response_2'],
                           'original_split': row['split']})
            write(labels, {'id': key, 'raw_strengths': strengths})
            counts['confirmation_input_wave_' + str(wave)] += 1
    filenames = ['multipref_pairs.jsonl', 'confirmation_inputs.jsonl', 'confirmation_labels.jsonl']
    for filename in filenames:
        (OUT / (filename + '.part')).replace(OUT / filename)
    audit = {'prepared_utc': datetime.now(timezone.utc).isoformat(), 'protocol_sha256': receipts,
             'counts': dict(counts), 'training_unique_prompts': {k: len(v) for k, v in split_prompts.items()},
             'prior_input_hashes': len(seen), 'sources_sha256': {k: digest(p) for k, p in sources.items()},
             'outputs_sha256': {k: digest(OUT / k) for k in filenames},
             'label_boundary': 'No confirmation direction counts, target means, predictions or outcome metrics produced.'}
    (OUT / 'input_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in audit.items() if k not in ['sources_sha256', 'outputs_sha256']}, indent=2))

if __name__ == '__main__':
    main()
