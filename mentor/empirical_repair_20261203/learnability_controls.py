"""Fixed eight-example real-LoRA overfit/direction controls; historical inputs only."""
from pathlib import Path
from datetime import datetime,timezone
import os,hashlib,json,sys,time,faulthandler
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1];OLD=ROOT/'mentor/training_research';T7=ROOT/'mentor/expansion_v3_20261201'
for key in ['HF_HOME','TORCH_HOME','MPLCONFIGDIR','TEMP','TMP']:
 p=BASE/'cache'/key;p.mkdir(parents=True,exist_ok=True);os.environ[key]=str(p)
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
import torch
import torch.nn.functional as F
from peft import get_peft_model_state_dict,set_peft_model_state_dict
from transformers import get_cosine_schedule_with_warmup
sys.path[:0]=[str(T7),str(OLD)]
import eager_loader,training_core

def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
def main():
 registration=json.loads((BASE/'STAGE1_PROTOCOL.registered.json').read_text(encoding='utf-8'));assert registration['protocol_sha256']==sha(BASE/'STAGE1_PROTOCOL.md')
 attempt=1
 while (BASE/f'runs/learnability_attempt{attempt:02d}').exists():attempt+=1
 out=BASE/f'runs/learnability_attempt{attempt:02d}';out.mkdir();fault=(out/'faulthandler.log').open('w',encoding='utf-8');faulthandler.enable(fault)
 items=[json.loads(l) for l in (OLD/'tokens/train.jsonl').open(encoding='utf-8')]
 with np.load(OLD/'features/references.npz') as z:
  assert z['train_ids'].tolist()==[r['id'] for r in items];refs=z['train_logps'].copy()
 ix=sorted(range(len(items)),key=lambda i:hashlib.sha256(items[i]['id'].encode()).hexdigest())[:8]
 chosen=[items[i] for i in ix];refs=refs[ix]
 assert len({r['id'] for r in chosen})==8 and max(len(v) for r in chosen for v in r['input_ids'])<=512
 targets=np.array([r['target_soft'] for r in chosen]);random=np.random.default_rng(20261203).integers(0,2,8).astype(float)
 manifest={'selected_indices':ix,'ids':[r['id'] for r in chosen],'real_targets':targets.tolist(),'flipped_targets':(1-targets).tolist(),'random_targets':random.tolist(),
 'protocol_sha256':registration['protocol_sha256'],'input_sha256':sha(OLD/'tokens/train.jsonl'),'reference_sha256':sha(OLD/'features/references.npz'),'selection':'ascending SHA256(id), first eight; no label/score selection'}
 write(out/'INPUT_MANIFEST.json',manifest);training_core.check_packing_math()
 eager_loader.modeling.safe_open=eager_loader.safe_open
 model,dtype=training_core.load_policy(20261203,checkpointing=True);tok=training_core.tokenizer()
 # Verify the streamed backbone once; each control resets only the same initial adapter.
 backbone=model.get_base_model();source=eager_loader.state();verified=0
 with eager_loader.MODEL.open('rb') as f:
  for key,record in source['header'].items():
   if key=='__metadata__':continue
   low,high=record['data_offsets'];actual=backbone.get_parameter(key).detach().view(torch.uint8).reshape(-1);f.seek(source['start']+low)
   for start in range(0,high-low,8*1024*1024):assert actual[start:start+min(8*1024*1024,high-low-start)].cpu().numpy().tobytes()==f.read(min(8*1024*1024,high-low-start)),key
   verified+=1
 write(out/'LOADER_CHECK.json',{'backbone_tensors_byte_equal':verified,'base_sha256':source['sha256'],'dtype':str(dtype),'full_answers_unchanged':True})
 parameters=[p for p in model.parameters() if p.requires_grad];initial={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model).items()}
 frozen=next(p for p in model.parameters() if not p.requires_grad);sentinel=frozen.detach().reshape(-1)[:64].clone();started=time.perf_counter()
 def score(item,ref):
  lp=training_core.pair_logp(model,item,tok.pad_token_id)
  return .1*((lp[0]-lp[1])-float(ref[0]-ref[1]))
 def evaluate(y):
  model.eval()
  with torch.no_grad():
   z=np.array([float(score(r,ref)) for r,ref in zip(chosen,refs)]);swap={**chosen[0],'input_ids':list(reversed(chosen[0]['input_ids']))}
   reversed_score=float(score(swap,refs[0][::-1]))
  assert abs(z[0]+reversed_score)<2e-4,(z[0],reversed_score)
  entropy=lambda t:float(np.mean(-np.where(t>0,t*np.log(np.maximum(t,1e-30)),0)-np.where(t<1,(1-t)*np.log(np.maximum(1-t,1e-30)),0)))
  own=float(np.mean(np.logaddexp(0,z)-y*z));real=float(np.mean(np.logaddexp(0,z)-targets*z))
  return {'own_target_ce':own,'original_real_target_ce':real,'own_entropy':entropy(y),'own_excess_ce':own-entropy(y),'scores':z.tolist(),'probabilities':(1/(1+np.exp(-z))).tolist(),'response_swap_abs_error':abs(z[0]+reversed_score)}
 # At the initial reference logit, flipping all labels must reverse the raw gradient.
 initial_scores=evaluate(targets)['scores'];assert max(map(abs,initial_scores))<2e-4,initial_scores
 initial_gradients=[]
 for y in [targets,1-targets]:
  model.train();model.zero_grad(set_to_none=True)
  for r,ref,target in zip(chosen,refs,y):(F.binary_cross_entropy_with_logits(score(r,ref),torch.tensor(target,dtype=torch.float32,device='cuda:0'))/8).backward()
  initial_gradients.append(torch.cat([p.grad.detach().float().reshape(-1).cpu() for p in parameters]))
 flip_error=float((initial_gradients[0]+initial_gradients[1]).norm());scale=float(initial_gradients[0].norm());assert flip_error<2e-4*max(1,scale),(flip_error,scale)
 write(out/'INITIAL_DIRECTION_CHECK.json',{'initial_scores':initial_scores,'real_gradient_norm':scale,'real_plus_flipped_gradient_norm':flip_error,'passed':True})
 del initial_gradients
 summary=[]
 for name,y in [('real',targets),('flipped',1-targets),('random',random)]:
  directory=out/name;directory.mkdir();set_peft_model_state_dict(model,initial);model.zero_grad(set_to_none=True)
  optimizer=torch.optim.AdamW(parameters,lr=1e-4,weight_decay=0.,foreach=False);scheduler=get_cosine_schedule_with_warmup(optimizer,3,32);history=[];norms=[]
  for step in range(33):
   if step in [0,8,16,24,32]:
    metrics=evaluate(y);history.append({'step':step,**metrics});model.save_pretrained(directory/f'step_{step:03d}',safe_serialization=True,save_embedding_layers=False)
    print(json.dumps({'condition':name,'step':step,**{k:v for k,v in metrics.items() if not isinstance(v,list)},'elapsed_seconds':time.perf_counter()-started}),flush=True)
    write(directory/'history.json',history)
   if step==32:break
   model.train();optimizer.zero_grad(set_to_none=True)
   for r,ref,target in zip(chosen,refs,y):
    loss=F.binary_cross_entropy_with_logits(score(r,ref),torch.tensor(target,dtype=torch.float32,device='cuda:0'));assert torch.isfinite(loss);(loss/8).backward()
   norm=torch.nn.utils.clip_grad_norm_(parameters,1.);assert torch.isfinite(norm);norms.append(float(norm));optimizer.step();scheduler.step()
   assert torch.equal(sentinel,frozen.detach().reshape(-1)[:64]) and all(p.grad is None for p in model.parameters() if not p.requires_grad)
  final={k:v.detach().cpu() for k,v in get_peft_model_state_dict(model).items()};changed=sum(not torch.equal(initial[k],v) for k,v in final.items())
  record={'condition':name,'seed':20261203,'history':history,'own_ce_reduction':history[0]['own_target_ce']-history[-1]['own_target_ce'],
   'original_real_ce_change':history[-1]['original_real_target_ce']-history[0]['original_real_target_ce'],'gradient_norms':norms,'clipped_updates':sum(n>1 for n in norms),
   'changed_adapter_tensors':changed,'optimizer_steps':32,'train_comparisons':8,'protocol_sha256':registration['protocol_sha256'],'source_code_sha256':sha(Path(__file__)),
   'no_external_evaluation':True,'peak_cuda_mb':torch.cuda.max_memory_allocated()/2**20}
  assert changed>0;write(directory/'result.json',record);summary.append({k:v for k,v in record.items() if k not in ['history','gradient_norms']});del optimizer,scheduler,final;torch.cuda.empty_cache()
 write(out/'RESULTS.json',{'completed_utc':datetime.now(timezone.utc).isoformat(),'runs':summary,'positive_control_passed':summary[0]['own_ce_reduction']>=.01,'scope':'training fit on fixed historical examples; random targets may also be memorized; no generalization evidence'})
 print(json.dumps({'complete':True,'out':str(out),'runs':summary}),flush=True)
if __name__=='__main__':main()
