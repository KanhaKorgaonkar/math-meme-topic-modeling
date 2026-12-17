from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json,time,os
from collections import Counter
from pathlib import Path
from transformers import pipeline
s=open('work/run_math_segment.py').read().split('results=[]')[0];g={};exec(s,g)
texts=g['docs'];files=g['files'];labels=['mathematical proofs and theorems','set theory and abstract algebra','calculus and real analysis','number theory and integer sequences']
t=time.time();clf=pipeline('zero-shot-classification',model='MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33',device=-1,model_kwargs={'local_files_only':True});print('loaded',round(time.time()-t,2),flush=True)
out=[]
for start in range(0,len(texts),32):
 batch=texts[start:start+32];t0=time.time();pred=clf(batch,candidate_labels=labels,hypothesis_template='This meme discusses {}.',multi_label=True,batch_size=16,truncation=True,max_length=256)
 for file,text,p in zip(files[start:start+32],batch,pred):
  scores={k:float(v) for k,v in zip(p['labels'],p['scores'])};out.append({'file':file,'scores':scores,'top_label':max(scores,key=scores.get),'top_score':max(scores.values()),'labels_over_0_5':[k for k,v in scores.items() if v>=.5]})
 print('processed',len(out),'of',len(texts),'seconds',round(time.time()-t0,2),flush=True)
counts=Counter(x['top_label'] for x in out);high=sum(x['top_score']>=.8 for x in out);multi=sum(len(x['labels_over_0_5'])>=2 for x in out)
Path('outputs/milestone5_zsc_rephrased_results.json').write_text(json.dumps({'n_documents':len(out),'model':'MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33','candidate_labels':labels,'hypothesis_template':'This meme discusses {}.','multi_label':True,'top_label_counts':dict(counts),'top_score_at_least_0_8':high,'two_or_more_labels_at_least_0_5':multi,'runtime_seconds':round(time.time()-t,2),'records':out},indent=2))
print('done',dict(counts),'high',high,'multi',multi,'seconds',round(time.time()-t,2),flush=True)
