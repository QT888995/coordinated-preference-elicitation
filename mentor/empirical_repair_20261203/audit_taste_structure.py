"""Audit native public ranking panels and input graph; no method outcome comparison."""
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import hashlib,json,shutil
import pandas as pd
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1];SOURCE=ROOT/'mentor/empirical_supervision_20261203/new_data/taste'
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 manifest=json.loads((SOURCE/'MANIFEST.json').read_text(encoding='utf-8'));target=BASE/'data/taste';target.mkdir(exist_ok=True)
 for row in manifest['files']:
  src=SOURCE/row['file'];assert sha(src)==row['sha256']
  dst=target/src.name
  if not dst.exists():shutil.copy2(src,dst)
  assert sha(dst)==row['sha256']
 shutil.copy2(SOURCE/'MANIFEST.json',target/'SOURCE_MANIFEST.json')
 tables={name:pd.read_parquet(target/(name+'.parquet')) for name in ['rankings','prompts','assets','evaluators']}
 ranks,prompts,assets,people=[tables[k] for k in ['rankings','prompts','assets','evaluators']]
 result={'completed_utc':datetime.now(timezone.utc).isoformat(),'revision':manifest['revision'],'license_file_sha256':sha(target/'LICENSE'),
 'tables':{name:{'rows':len(df),'columns':list(df),'dtypes':{str(k):str(v) for k,v in df.dtypes.items()}} for name,df in tables.items()},
 'rank_domain_counts':{str(k):int(v) for k,v in ranks['rank'].value_counts(dropna=False).items()},'dimensions':ranks['dimension'].value_counts().to_dict(),
 'tracks':ranks['track'].value_counts().to_dict(),'evaluator_counts':ranks['evaluator_id'].value_counts().to_dict(),'prompt_text_count':prompts['prompt_text'].nunique(),
 'prompt_ids':prompts['prompt_id'].nunique(),'asset_ids':assets['asset_id'].nunique(),'models':assets['model'].value_counts().to_dict()}
 keys=['track','dimension','prompt_id','eval_round_stage_id'];panel=ranks.groupby(keys,dropna=False)
 counts=[];cohorts=Counter();records=[]
 for key,rows in panel:
  evaluators=tuple(sorted(map(str,rows['evaluator_id'].unique())));cohorts[evaluators]+=1
  by=rows.groupby('evaluator_id');sizes=by['asset_id'].nunique();aset=tuple(sorted(map(int,rows['asset_id'].unique())))
  records.append({'track':str(key[0]),'dimension':str(key[1]),'prompt_id':int(key[2]),'session_id':int(key[3]),'people':list(evaluators),'assets':list(aset),'row_count':len(rows),
  'per_person_asset_counts':{str(k):int(v) for k,v in sizes.items()},'complete_five_by_four':len(evaluators)==5 and len(aset)==4 and len(rows)==20 and bool((sizes==4).all()),
  'duplicate_person_asset_rows':int(rows.duplicated(['evaluator_id','asset_id']).sum())})
 result['session_panel_count']=len(records);result['complete_five_by_four_count']=sum(r['complete_five_by_four'] for r in records);result['cohorts']=[{'people':list(k),'sessions':v} for k,v in cohorts.items()]
 joined=ranks.merge(prompts[['prompt_id','prompt_text']],on='prompt_id',how='left',validate='many_to_one');assert joined['prompt_text'].notna().all()
 result['same_text_dimension_overlap_counts']=dict(Counter(map(str,joined.groupby('prompt_text')['dimension'].nunique().tolist())))
 result['same_assetset_dimension_overlaps']=dict(Counter(map(str,pd.DataFrame(records).assign(assetkey=lambda d:d.assets.map(tuple)).groupby('assetkey')['dimension'].nunique().tolist())))
 result['independent_unit_note']='Four ranks from one person-session form one paid ranking vector. Repeated prompt text and asset sets require grouped analysis. Different dimension panels are not assumed to describe the same scene.'
 (BASE/'inputs/TASTE_PANEL_STRUCTURE.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 (BASE/'results/TASTE_STRUCTURE_AUDIT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
