from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import os,json,math,re
from pathlib import Path
import numpy as np
from scipy.sparse import diags
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.decomposition import NMF,TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,adjusted_mutual_info_score
SRC=Path(str(PROJECT_ROOT))
os.chdir(SRC)
code=(SRC/'work/run_classical_topics.py').read_text().split('results=[]')[0]
g={};exec(code,g)
records=g['records'];print('original records',len(records))
OUT=Path(str(PROJECT_ROOT / 'output/png/m4_topic_sweep.json'))
allruns=[]
for config in ['original','short_text_math_emphasis']:
 rows=records if config=='original' else [r for r in records if len(r[1])<=120]
 files=[r[0]['file'] for r in rows];docs=[' '.join(r[1]) for r in rows]
 weight=.45 if config=='original' else 1.5
 tv=TfidfVectorizer(token_pattern=r'(?u)\b[a-z_]{3,}\b',min_df=3,max_df=.55,max_features=2500,sublinear_tf=True)
 X=tv.fit_transform(docs);v=tv.get_feature_names_out();X=normalize(X@diags([weight if w.startswith('math_') else 1 for w in v]))
 cv=CountVectorizer(vocabulary=v,token_pattern=r'(?u)\b[a-z_]{3,}\b',binary=True);B=(cv.fit_transform(docs)>0).astype(np.int32);N=len(docs);df=np.asarray(B.sum(axis=0)).ravel();co=(B.T@B).toarray().astype(float)
 def npmi(ids):
  vals=[]
  for n,i in enumerate(ids):
   for j in ids[n+1:]:
    p=co[i,j]/N;vals.append(-1 if p<=0 else math.log(p/((df[i]/N)*(df[j]/N)))/(-math.log(p)))
  return float(np.mean(vals))
 svd=TruncatedSVD(n_components=min(50,X.shape[1]-1),random_state=42,n_iter=15).fit(X);Y=normalize(svd.transform(X))
 for k in range(2,13):
  nmf=NMF(n_components=k,init='nndsvda',random_state=42,max_iter=800).fit(X);W=nmf.transform(X);labels=W.argmax(axis=1)
  topics=[]
  for j in range(k):
   ids=nmf.components_[j].argsort()[-8:][::-1];mem=np.where(labels==j)[0];reps=mem[np.argsort(W[mem,j])[-5:][::-1]] if len(mem) else []
   topics.append({'topic':j,'size':len(mem),'terms':v[ids].tolist(),'npmi':npmi(ids),'math_top8':sum(v[i].startswith('math_') for i in ids),'reps':[files[i] for i in reps]})
  km=KMeans(n_clusters=k,n_init=20,random_state=42).fit(Y)
  r={'config':config,'docs':N,'math_weight':weight,'k':k,'nmf_npmi':float(np.mean([t['npmi'] for t in topics])),'nmf_reconstruction':float(nmf.reconstruction_err_),'nmf_topic_diversity':len(set(w for t in topics for w in t['terms']))/(8*k),'lsa_silhouette':float(silhouette_score(Y,km.labels_,metric='cosine')),'nmf_lsa_ami':float(adjusted_mutual_info_score(labels,km.labels_)),'topics':topics}
  allruns.append(r);print(config,k,'npmi',round(r['nmf_npmi'],3),'error',round(r['nmf_reconstruction'],2),'sil',round(r['lsa_silhouette'],3),'ami',round(r['nmf_lsa_ami'],3),flush=True)
OUT.write_text(json.dumps({'source':'Pix2Text OCR pilot; run_classical_topics tokenizer; seed 42','runs':allruns},indent=2));print(OUT)
