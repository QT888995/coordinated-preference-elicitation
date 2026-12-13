"""Export the frozen real-training graph without preference values."""
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def main():
    source = BASE / 'data/multipref_pairs.jsonl'
    train = list(map(json.loads, (BASE / 'tokens/train.jsonl').read_text(encoding='utf-8').splitlines()))
    wanted = {r['id'] for r in train}
    with source.open(encoding='utf-8') as stream:
        raw = {r['id']: r for r in map(json.loads, stream) if r['id'] in wanted}
    rows = []
    for index, token in enumerate(train):
        item = raw[token['id']]
        assert item['split'] == 'train' and token['prompt_hash'] == item['prompt_hash']
        pairs = item['annotators_by_role']
        assert all(len(v) == len(set(v)) == 2 for v in pairs.values())
        rows.append({'index': index, 'id': item['id'], 'prompt_hash': item['prompt_hash'],
                     'pairs': pairs, 'input_sha256': {k: hashlib.sha256(item[k].encode()).hexdigest()
                                                    for k in ['prompt', 'response_a', 'response_b']},
                     'full_sequence_lengths': list(map(len, token['input_ids']))})
    assert len(rows) == len({r['id'] for r in rows}) == 1024
    out = BASE.parents[1] / 'round11/inputs/training_manifest.json'
    out.parent.mkdir(exist_ok=True)
    result = {'token_manifest_sha256': digest(BASE / 'tokens/manifest.json'),
              'source_sha256': digest(source), 'model_commit': '7ae557604adf67be50417f59c2c2f167def9a775',
              'group_conditioning': False, 'rows': rows,
              'scope': 'All fixed T1 inputs in actual token/gradient row order; original within-role endpoint order. No vote values.'}
    if out.exists():
        assert json.loads(out.read_text(encoding='utf-8')) == result
    else:
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'rows': len(rows), 'sha256': digest(out), 'output': str(out)}))

if __name__ == '__main__':
    main()
