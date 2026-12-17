from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json,time,os
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
from umap import UMAP
from hdbscan import HDBSCAN
s=open('work/run_math_segment.py').read().split('results=[]')[0];g={};exec(s,g)
texts=g['docs'];files=g['files'];P=Path('outputs')
model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu')
t=time.time();emb=model.encode(texts,batch_size=32,show_progress_bar=False,normalize_embeddings=True);print('embeddings',emb.shape,'seconds',round(time.time()-t,2),flush=True)
results=[]
for min_size in [8,15,25,40]:
 t=time.time();umap=UMAP(n_neighbors=15,n_components=5,min_dist=0.0,metric='cosine',random_state=42);hdb=HDBSCAN(min_cluster_size=min_size,min_samples=3,metric='euclidean',prediction_data=True);vec=CountVectorizer(stop_words='english',min_df=2,ngram_range=(1,2))
 bt=BERTopic(umap_model=umap,hdbscan_model=hdb,vectorizer_model=vec,calculate_probabilities=True,verbose=False)
 labels,probs=bt.fit_transform(texts,embeddings=emb);freq=Counter(labels);topics=[]
 for topic_id in sorted(x for x in freq if x>=0):
  terms=[w for w,weight in bt.get_topic(topic_id)[:10]];mem=np.where(np.asarray(labels)==topic_id)[0];confidence=[]
  for i in mem:
   p=probs[i] if probs is not None else 0
   confidence.append(float(np.max(p)) if np.ndim(p)>0 else float(p))
  reps=mem[np.argsort(confidence)[-5:][::-1]]
  topics.append({'id':int(topic_id),'size':int(freq[topic_id]),'terms':terms,'representative_files':[files[i] for i in reps]})
 d={'min_cluster_size':min_size,'min_samples':3,'seed':42,'n_topics':len(topics),'outliers':int(freq[-1]),'outlier_rate':float(freq[-1]/len(texts)),'topic_sizes':[x['size'] for x in topics],'topics':topics,'runtime_seconds':round(time.time()-t,2),'assignments':[{'file':files[i],'topic':int(labels[i]),'confidence':float(np.max(probs[i])) if probs is not None and np.ndim(probs[i])>0 else float(probs[i]) if probs is not None else None} for i in range(len(files))] if min_size==15 else None};results.append(d)
 print('min_size',min_size,'topics',len(topics),'outliers',freq[-1],'secs',d['runtime_seconds'],flush=True)
P.joinpath('milestone5_bertopic_results.json').write_text(json.dumps({'n_documents':len(texts),'embedding_model':'sentence-transformers/all-MiniLM-L6-v2','umap':{'n_neighbors':15,'n_components':5,'min_dist':0,'metric':'cosine','seed':42},'runs':results},indent=2))
