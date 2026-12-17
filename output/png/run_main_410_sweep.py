from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import os,json,math
from pathlib import Path
import numpy as np
from scipy.sparse import diags
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.decomposition import NMF,TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,adjusted_mutual_info_score
SRC=Path(str(PROJECT_ROOT));os.chdir(SRC);g={};exec((SRC/'work/run_math_segment.py').read_text().split('results=[]')[0],g)
files=g['files'];docs=g['docs'];subject=g['subject'];noise=g['noise'];out=[]
for variant,sw,nw in [('baseline',1,1),('math_2x',2,.5),('math_3x',3,.35)]:
 tf=TfidfVectorizer(token_pattern=r'(?u)\b[a-z_]{3,}\b',min_df=3,max_df=.5,max_features=3000,sublinear_tf=True);X=tf.fit_transform(docs);v=tf.get_feature_names_out();X=normalize(X@diags([sw if t in subject or '_' in t else nw if t in noise else 1 for t in v]))
 cv=CountVectorizer(vocabulary=v,token_pattern=r'(?u)\b[a-z_]{3,}\b',binary=True);B=(cv.fit_transform(docs)>0).astype(np.int32);N=len(docs);df=np.asarray(B.sum(axis=0)).ravel();co=(B.T@B).toarray().astype(float)
 def npmi(ix):
  vals=[]
  for n,i in enumerate(ix):
   for j in ix[n+1:]:
    p=co[i,j]/N;vals.append(-1 if p<=0 else math.log(p/((df[i]/N)*(df[j]/N)))/(-math.log(p)))
  return float(np.mean(vals))
 svd=TruncatedSVD(n_components=50,random_state=42,n_iter=15).fit(X);Y=normalize(svd.transform(X))
 for k in range(2,13):
  nmf=NMF(n_components=k,init='nndsvda',random_state=42,max_iter=800).fit(X);W=nmf.transform(X);nl=W.argmax(axis=1)
  topics=[]
  for j in range(k):
   ix=nmf.components_[j].argsort()[-8:][::-1];mem=np.where(nl==j)[0];reps=mem[np.argsort(W[mem,j])[-4:][::-1]] if len(mem) else []
   topics.append({'topic':j,'size':len(mem),'terms':v[ix].tolist(),'npmi':npmi(ix),'reps':[files[i] for i in reps]})
  km=KMeans(n_clusters=k,random_state=42,n_init=20).fit(Y)
  r={'variant':variant,'k':k,'docs':N,'mean_npmi':float(np.mean([t['npmi'] for t in topics])),'reconstruction_error':float(nmf.reconstruction_err_),'lsa_silhouette':float(silhouette_score(Y,km.labels_,metric='cosine')),'nmf_lsa_ami':float(adjusted_mutual_info_score(nl,km.labels_)),'topics':topics}
  out.append(r);print(variant,k,'npmi',round(r['mean_npmi'],3),'error',round(r['reconstruction_error'],2),'sil',round(r['lsa_silhouette'],3),'ami',round(r['nmf_lsa_ami'],3),flush=True)
Path(str(PROJECT_ROOT / 'output/png/main_410_k2_to_k12.json')).write_text(json.dumps({'source':'Tesseract 2000 sample; 410 math-rich subset; run_math_segment preprocessing','runs':out},indent=2))
