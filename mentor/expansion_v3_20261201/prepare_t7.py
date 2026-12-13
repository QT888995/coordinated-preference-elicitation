"""Prepare eight fixed ordinal-consensus fits and input-selected evaluation panels."""
import ast
from collections import Counter
from datetime import datetime,timezone
from fractions import Fraction
from itertools import product
import hashlib,json
from pathlib import Path
import shutil,sys
import numpy as np

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
OLD=BASE.parent/'training_research'
PREVIOUS=BASE.parent/'deeper_20261201'
sys.path[:0]=[str(OLD),str(PREVIOUS)]
from text_inputs import tokenizer,pack

METHODS=['ordinal_mean_full4','ordinal_median_full4','ordinal_median_ind3','ordinal_median_graph3']
LEVELS={'B-is-clearly-better':0.,'B-is-slightly-better':.25,'Tie':.5,
        'A-is-slightly-better':.75,'A-is-clearly-better':1.}


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def key(value):return hashlib.sha256(value.encode()).hexdigest()


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:json.dump(value,stream,indent=2)


def write_rows(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:
        for row in rows:stream.write(json.dumps(row)+'\n')


def complete_votes(raw,people=None):
    records=[r for role in ['expert','normal'] for r in raw['groups'][role]]
    if people is None:people=[r['evaluator'] for r in records]
    by_id={r['evaluator']:r for r in records}
    assert len(by_id)==len(people)==4 and set(by_id)==set(people)
    return [LEVELS[by_id[p]['overall_pref']] for p in people]


def select(rows,prefix):
    per_prompt={}
    for row in rows:
        ph=row['prompt_hash']
        if ph not in per_prompt or key('T7:pair:'+row['id'])<key('T7:pair:'+per_prompt[ph]['id']):per_prompt[ph]=row
    return [per_prompt[p] for p in sorted(per_prompt,key=lambda p:key('T7:'+prefix+':'+p))[:512]]


def main():
    assert not (BASE/'RECIPE_FREEZE.json').exists()
    registration=json.loads((BASE/'T7_NONLINEAR_TRAINING_PROTOCOL.registered.json').read_text(encoding='utf-8'))
    protocol=BASE/'T7_NONLINEAR_TRAINING_PROTOCOL.md'
    assert registration['sha256']==digest(protocol)
    for directory in ['tokens','features','designs','runs','logs','evaluation_inputs','sealed','evaluation_predictions','evaluation_results']:
        (BASE/directory).mkdir(exist_ok=True)
    raw={r['id']:r for r in map(json.loads,(ROOT/'data/derived/multipref.jsonl').open(encoding='utf-8'))}
    manifest=json.loads((ROOT/'round11/inputs/training_manifest.json').read_text(encoding='utf-8'))['rows']
    token_manifest=json.loads((OLD/'tokens/manifest.json').read_text(encoding='utf-8'))
    tokens={}
    for split in ['train','development']:
        original=[json.loads(line) for line in (OLD/f'tokens/{split}.jsonl').open(encoding='utf-8')]
        assert len(original)=={'train':1024,'development':256}[split]
        adapted=[]
        for row in original:
            values=complete_votes(raw[row['id']]);median=float(np.median(values))
            adapted.append({**row,'target_soft':median,'target_hard':1. if median>.5 else 0. if median<.5 else .5,
                            'complete_ordinal_values':values,'ordinal_mean_target':float(np.mean(values)),
                            'consensus':'complete_four_person_midpoint_median'})
        tokens[split]=adapted;write_rows(BASE/f'tokens/{split}.jsonl',adapted)
    new_manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'old_manifest_sha256':digest(OLD/'tokens/manifest.json'),
        'files_sha256':{s:digest(BASE/f'tokens/{s}.jsonl') for s in tokens},
        'packed_tokens':token_manifest['packed_tokens'],'selected_pairs':{'train':1024,'development':256},
        'full_inputs_unchanged':True,'max_full_sequence_tokens':512,'truncated_examples':0,
        'common_development_target':'ordinal four-person midpoint median'}
    write_json(BASE/'tokens/manifest.json',new_manifest)
    shutil.copyfile(OLD/'features/references.npz',BASE/'features/references.npz')
    shutil.copyfile(OLD/'T1_BASELINE_PROTOCOL.md',BASE/'REFERENCE_SOURCE_PROTOCOL.md')
    with np.load(BASE/'features/references.npz') as z:
        for split in tokens:assert z[split+'_ids'].tolist()==[r['id'] for r in tokens[split]]
    write_json(BASE/'features/reference_receipt.json',{'passed':True,'token_manifest_sha256':digest(BASE/'tokens/manifest.json'),
        'protocol_sha256':digest(BASE/'REFERENCE_SOURCE_PROTOCOL.md'),'original_receipt_sha256':digest(OLD/'features/reference_receipt.json'),
        'references_sha256':digest(BASE/'features/references.npz'),
        'scope':'Identical label-free base log probabilities reused with unchanged inputs; target metadata rebound only.'})
    rows=[json.loads(l) for l in (PREVIOUS/'median_routing_cases.jsonl').open(encoding='utf-8')]
    lookup={r['id']:r for r in tokens['train']};audits=[]
    for method in METHODS:
        for seed in [20261201,20261202]:
            order=[];targets=[];draws=[];contacts=[];all_people=set()
            for bi,case in enumerate(rows):
                panels=[manifest[i]['pairs']['expert']+manifest[i]['pairs']['normal'] for i in case['indices']]
                ids=[manifest[i]['id'] for i in case['indices']]
                assert ids==case['task_ids']
                if method=='ordinal_median_ind3':
                    omit=np.random.default_rng(np.random.SeedSequence([seed,bi,20261208])).integers(0,4,size=32)
                elif method=='ordinal_median_graph3':
                    law=next(v for v in case['laws'] if v['method']=='graph_aware' and v['seed']==seed)
                    state=int(np.random.default_rng(np.random.SeedSequence([seed,bi,20261209])).integers(256))
                    codes=np.array([v for v in product(range(4),repeat=4) if any(v) and next(x for x in v if x)==1])[law['code_indices']]
                    point=list(product(range(4),repeat=4))[state]
                    mult=np.array([[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]])
                    omit=np.array(law['offsets'])
                    for j in range(4):omit^=mult[point[j],codes[:,j]]
                else:omit=np.full(32,-1)
                active=set()
                for i,(cid,people) in enumerate(zip(ids,panels)):
                    values=complete_votes(raw[cid],people)
                    indices=[j for j in range(4) if j!=int(omit[i])]
                    observed=[{'person':people[j],'value':values[j]} for j in indices]
                    target=float(np.mean(values)) if method=='ordinal_mean_full4' else float(np.median([r['value'] for r in observed]))
                    assert cid in lookup and 0<=target<=1
                    active.update(r['person'] for r in observed);all_people.update(active)
                    order.append(cid);targets.append(target)
                    draws.append({'id':cid,'batch_id':case['batch_id'],'omitted_index':int(omit[i]),'observed':observed})
                contacts.append(len(active))
            assert len(order)==len(set(order))==1024 and set(order)==set(lookup)
            if method.endswith('full4'):
                capacities=[r['full_four_capacity'] for r in rows];expected=sum(capacities);labels=4096
            elif method.endswith('ind3'):
                capacities=[r['independent_three_capacity'] for r in rows]
                expected=float(sum(Fraction(r['independent_three_mean']) for r in rows));labels=3072
            else:
                laws=[next(v for v in r['laws'] if v['method']=='graph_aware' and v['seed']==seed) for r in rows]
                capacities=[l['capacity'] for l in laws];expected=float(sum(Fraction(l['expected_contacts']) for l in laws));labels=3072
            assert sum(len(d['observed']) for d in draws)==labels and all(c<=b for c,b in zip(contacts,capacities))
            resources={'labels':labels,'comparisons':1024,'contact_events':sum(contacts),'realized_peak':max(contacts),
                'support_peak':max(capacities),'support_capacity_sum':sum(capacities),'expected_contact_events':expected,
                'different_IDs':len(all_people),'contacts_by_batch':contacts,'capacities_by_batch':capacities}
            design={'method':method,'seed':seed,'batch_size':32,'order':order,'targets':targets,'draws':draws,'resources':resources,
                'protocol_sha256':digest(protocol),'token_manifest_sha256':digest(BASE/'tokens/manifest.json'),
                'audit_file':'T7_PRETRAIN_AUDIT.json','training_protocol_file':protocol.name,
                'structural_source_sha256':digest(PREVIOUS/'median_routing_cases.jsonl')}
            path=BASE/f'designs/{method}_seed{seed}.json';write_json(path,design)
            for cid,target,draw in zip(order,targets,draws):
                assert cid==draw['id']
                expected_target=float(np.mean([r['value'] for r in draw['observed']])) if method=='ordinal_mean_full4' else float(np.median([r['value'] for r in draw['observed']]))
                assert target==expected_target
            audits.append({'method':method,'seed':seed,'path':str(path.resolve()),'sha256':digest(path),'resources':resources})
    write_json(BASE/'T7_PRETRAIN_AUDIT.json',{'passed':True,'runs':audits,'run_vote_records_checked':sum(r['resources']['labels'] for r in audits),
        'development_target_common':True,'all_complete_inputs_unchanged':True,'preparer_sha256':digest(Path(__file__))})
    old_train=(BASE.parent/'batch32_extension/train_batch32.py').read_text(encoding='utf-8')
    replacements=[("choices=['independent_one_per_role','random_characters','graph_aware_characters']",'choices='+repr(METHODS),1),
        ('T5_PRETRAIN_AUDIT.json','T7_PRETRAIN_AUDIT.json',2),('T5_BATCH32_PROTOCOL.md',protocol.name,2),
        ('T1_BASELINE_PROTOCOL.md','REFERENCE_SOURCE_PROTOCOL.md',1),
        ('brier = probability**2 - 2 * target * probability + target','brier = (probability-target)**2',1),
        ('development_expected_binary_brier','development_consensus_mse',1),
        ('T5 batch32 real LoRA training; development-only selection before wave2.','T7 ordinal consensus training; common median development target; no evaluation outcome selection.',1)]
    for old,new,n in replacements:
        assert old_train.count(old)==n,(old,old_train.count(old));old_train=old_train.replace(old,new)
    ast.parse(old_train);(BASE/'train_t7.py').write_text(old_train,encoding='utf-8')
    # Evaluation selection only uses input hashes, lengths and panel size, never values or model scores.
    excluded={r['prompt_hash'] for values in tokens.values() for r in values}
    used_external=set()
    for wave in [1,2]:
        used_external.update(json.loads(l)['prompt_hash'] for l in (OLD/f'tokens/confirmation_wave{wave}.jsonl').open(encoding='utf-8'))
    tok=tokenizer();mp_candidates=[]
    for row in map(json.loads,(OLD/'data/multipref_pairs.jsonl').open(encoding='utf-8')):
        if row['split']!='development' or row['prompt_hash'] in excluded:continue
        packed=pack(row,tok)
        if all(len(v)<=512 for v in packed['input_ids']):mp_candidates.append(packed)
    mp=select(mp_candidates,'mp')
    strength={r['id']:r['raw_strengths'] for r in map(json.loads,(OLD/'data/confirmation_labels.jsonl').open(encoding='utf-8'))}
    hs_candidates=[]
    for row in map(json.loads,(OLD/'data/confirmation_inputs.jsonl').open(encoding='utf-8')):
        if row['prompt_hash'] in excluded|used_external or len(strength[row['id']])!=4:continue
        packed=pack(row,tok)
        if all(len(v)<=512 for v in packed['input_ids']):hs_candidates.append(packed)
    hs=select(hs_candidates,'hs')
    assert mp and hs and not ({r['prompt_hash'] for r in mp}&{r['prompt_hash'] for r in hs})
    for split,items in [('multipref',mp),('helpsteer',hs)]:
        write_rows(BASE/f'evaluation_inputs/{split}.jsonl',items)
        labels=[]
        for r in items:
            values=complete_votes(raw[r['id']]) if split=='multipref' else [(3-v)/6 for v in strength[r['id']]]
            assert len(values)==4 and all(0<=v<=1 for v in values)
            labels.append({'id':r['id'],'prompt_hash':r['prompt_hash'],'complete_values':values,'target':float(np.median(values))})
        write_rows(BASE/f'sealed/{split}.jsonl',labels)
    evaluation={'fixed_utc':datetime.now(timezone.utc).isoformat(),'selection_uses_outcomes':False,'old_external_prompts_excluded':len(used_external),
        'multipref_eligible_pairs':len(mp_candidates),'helpsteer_eligible_pairs':len(hs_candidates),
        'selected':{s:{'pairs':len(v),'prompts':len({r['prompt_hash'] for r in v}),
            'inputs_sha256':digest(BASE/f'evaluation_inputs/{s}.jsonl'),'sealed_sha256':digest(BASE/f'sealed/{s}.jsonl')} for s,v in [('multipref',mp),('helpsteer',hs)]},
        'labels_previously_publicly_audited':True,'evaluation_model_outcomes_compared':False,'full_inputs_within_512':True}
    write_json(BASE/'EVALUATION_INPUT_FREEZE.json',evaluation)
    source_files=['T7_NONLINEAR_TRAINING_PROTOCOL.md','T7_NONLINEAR_TRAINING_PROTOCOL.registered.json','prepare_t7.py','train_t7.py',
        'tokens/train.jsonl','tokens/development.jsonl','tokens/manifest.json','features/references.npz','features/reference_receipt.json',
        'REFERENCE_SOURCE_PROTOCOL.md','T7_PRETRAIN_AUDIT.json','EVALUATION_INPUT_FREEZE.json',
        *[str(Path(r['path']).relative_to(BASE)) for r in audits]]
    write_json(BASE/'RECIPE_FREEZE.json',{'frozen_utc':datetime.now(timezone.utc).isoformat(),'fits':8,
        'files_sha256':{p:digest(BASE/p) for p in source_files},
        'original_sources_sha256':{str(p.relative_to(ROOT)):digest(p) for p in [ROOT/'data/derived/multipref.jsonl',
            OLD/'training_core.py',OLD/'text_inputs.py',OLD/'assets/model/model.safetensors',PREVIOUS/'RELEASE_MANIFEST.json',PREVIOUS/'median_routing_cases.jsonl']},
        'evaluation_outcomes_compared':False})
    print(json.dumps({'passed':True,'new_fits':8,'evaluation_counts':evaluation['selected'],
        'training_run_vote_records':sum(r['resources']['labels'] for r in audits)},indent=2))


if __name__=='__main__':main()
