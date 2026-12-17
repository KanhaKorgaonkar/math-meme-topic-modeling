from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json,re,time,sys,random,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation,NMF
from sklearn.metrics import silhouette_score
ROOT=Path('work/plan_analysis')
rows=[json.loads(x) for x in (ROOT/'pix2text_ocr_sample.jsonl').read_text().splitlines()]
rows=[r for r in rows if r['status']=='ok' and r['ocr_raw'].strip()]
rows.sort(key=lambda r:r['file'])
limit=int(sys.argv[1]) if len(sys.argv)>1 else len(rows)
rows=rows[:limit]
stop=set('the and for are but not you your with that this from have has was were what when why how who can all its one two three math meme memes mathematics mathematical they them our out get got just like would could should about into than then there where which their here will now use using used his her him she he we my me im i am is it on of at to in a an as be by or if so do did does no yes up down over under more most very much even only some such each other others same different'.split())
pat=re.compile(r'\\[A-Za-z]+|[A-Za-z]{2,}|[A-Za-z]|\d+(?:\.\d+)?|[α-ωΑ-Ω∫∑√π∞]|[=+\-*/^_{}()\[\]]')
def tokenize(s):
 out=[]
 for t in pat.findall(s):
  if t.startswith('\\'):out.append('cmd_'+t[1:].lower())
  elif t.isalpha() and len(t)>1:
   w=t.lower()
   if w not in stop:out.append(w)
  elif t.isalpha():out.append('var_'+t.lower())
  elif t.replace('.','',1).isdigit():out.append('num_'+t)
  else:out.append('sym_'+{'=':'eq','+':'plus','-':'minus','*':'times','/':'divide','^':'power','_':'subscript','{':'lbrace','}':'rbrace','(':'lparen',')':'rparen','[':'lbrack',']':'rbrack'}.get(t,t))
 return out
rows=[r for r in rows if len(tokenize(r['ocr_raw']))>=5]
texts=[r['ocr_raw'] for r in rows];files=[r['file'] for r in rows]
print('documents',len(rows),flush=True)
common=dict(tokenizer=tokenize,token_pattern=None,lowercase=False,min_df=3,max_df=.65,max_features=3000)
tfv=TfidfVectorizer(**common,sublinear_tf=True);X=tfv.fit_transform(texts)
cv=CountVectorizer(**common);C=cv.fit_transform(texts)
results=[]
for k in [5,10,15,20]:
 t=time.time();km=KMeans(n_clusters=k,random_state=42,n_init=10,max_iter=300).fit(X)
 sil=float(silhouette_score(X,km.labels_,sample_size=min(300,len(texts)),random_state=42))
 terms=tfv.get_feature_names_out()
 reps=[]
 for j in range(k):
  idx=np.where(km.labels_==j)[0]
  if not len(idx):continue
  sim=(X[idx]@km.cluster_centers_[j]).ravel();best=idx[np.argsort(sim)[-3:][::-1]]
  reps.append({'topic':j,'size':len(idx),'terms':terms[km.cluster_centers_[j].argsort()[-10:][::-1]].tolist(),'files':[files[i] for i in best]})
 results.append({'model':'kmeans','k':k,'seed':42,'n_init':10,'max_iter':300,'seconds':round(time.time()-t,2),'silhouette':sil,'topics':reps})
 print('KMeans',k,round(sil,4),flush=True)
 for modelname,model,matrix,vec in [('lda',LatentDirichletAllocation(n_components=k,random_state=42,max_iter=20,learning_method='batch'),C,cv),('nmf',NMF(n_components=k,random_state=42,init='nndsvda',max_iter=400),X,tfv)]:
  t=time.time();W=model.fit_transform(matrix);feat=vec.get_feature_names_out();labs=W.argmax(axis=1)
  topics=[]
  for j in range(k):
   idx=np.where(labs==j)[0];order=idx[np.argsort(W[idx,j])[-3:][::-1]] if len(idx) else []
   topics.append({'topic':j,'size':len(idx),'terms':feat[model.components_[j].argsort()[-10:][::-1]].tolist(),'files':[files[i] for i in order]})
  d={'model':modelname,'k':k,'seed':42,'seconds':round(time.time()-t,2),'topics':topics}
  if modelname=='lda':d['perplexity_train']=float(model.perplexity(C))
  else:d['reconstruction_err']=float(model.reconstruction_err_)
  results.append(d);print(modelname,k,flush=True)
(ROOT/f'model_results_{len(rows)}.json').write_text(json.dumps(results,indent=2))
print('Starting BERTopic',flush=True)
try:
 from bertopic import BERTopic
 from sentence_transformers import SentenceTransformer
 from umap import UMAP
 emb=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu')
 embeddings=emb.encode(texts,show_progress_bar=False,batch_size=32)
 for min_size in [15,30,50]:
  t=time.time();bt=BERTopic(min_topic_size=min_size,calculate_probabilities=False,verbose=False,embedding_model=emb,umap_model=UMAP(n_neighbors=15,n_components=5,min_dist=0.0,metric='cosine',random_state=42))
  labels,_=bt.fit_transform(texts,embeddings)
  info=bt.get_topic_info();topics=[]
  for label in sorted(set(labels)):
   idx=[i for i,x in enumerate(labels) if x==label]
   topics.append({'topic':int(label),'size':len(idx),'terms':[x[0] for x in (bt.get_topic(label) or [])[:10]],'files':[files[i] for i in idx[:3]]})
  results.append({'model':'bertopic','min_topic_size':min_size,'seconds':round(time.time()-t,2),'outlier_rate':labels.count(-1)/len(labels),'topics':topics})
  print('BERTopic',min_size,'topics',len(topics),'outliers',labels.count(-1),flush=True)
  (ROOT/f'model_results_{len(rows)}.json').write_text(json.dumps(results,indent=2))
except Exception as e:
 print('BERTopic failed',repr(e),flush=True)
 (ROOT/f'model_error_{len(rows)}.txt').write_text(repr(e))
print('Saved',len(results),'runs',flush=True)
