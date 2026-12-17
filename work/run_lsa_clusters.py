from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json,math,time
from pathlib import Path
import numpy as np
from scipy.sparse import diags
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sklearn.metrics import silhouette_score
s=open('work/run_math_segment.py').read().split('results=[]')[0];g={};exec(s,g)
files=g['files'];docs=g['docs'];subject=g['subject'];noise=g['noise'];results=[]
for variant,subj_weight,noise_weight in [('baseline',1,1),('math_3x',3,.35)]:
 tfv=TfidfVectorizer(token_pattern=r'(?u)\b[a-z_]{3,}\b',min_df=3,max_df=.5,max_features=3000,sublinear_tf=True);X=tfv.fit_transform(docs);tv=tfv.get_feature_names_out();X=normalize(X@diags([subj_weight if t in subject or '_' in t else noise_weight if t in noise else 1 for t in tv]))
 cv=CountVectorizer(vocabulary=tv,token_pattern=r'(?u)\b[a-z_]{3,}\b',binary=True);C=cv.fit_transform(docs);B=(C>0).astype(np.int32);N=B.shape[0];df=np.asarray(B.sum(axis=0)).ravel();co=(B.T@B).toarray().astype(float)
 def npmi(ids):
  vv=[]
  for ai,i in enumerate(ids):
   for j in ids[ai+1:]:
    p=co[i,j]/N;vv.append(-1 if p==0 else math.log(p/((df[i]/N)*(df[j]/N)))/(-math.log(p)))
  return float(np.mean(vv))
 svd=TruncatedSVD(n_components=50,random_state=42,n_iter=15).fit(X);Y=normalize(svd.transform(X))
 for k in [3,4,5,6,8]:
  t=time.time();km=KMeans(n_clusters=k,random_state=42,n_init=20).fit(Y);lab=km.labels_;sil=silhouette_score(Y,lab,metric='cosine');topics=[]
  for j in range(k):
   mem=np.where(lab==j)[0];cent=np.asarray(X[mem].mean(axis=0)).ravel();ids=cent.argsort()[-8:][::-1];dist=np.linalg.norm(Y[mem]-km.cluster_centers_[j],axis=1);rep=mem[np.argsort(dist)[:5]]
   topics.append({'id':j,'size':len(mem),'terms':tv[ids].tolist(),'npmi':npmi(ids),'reps':[files[i] for i in rep]})
  results.append({'model':'LSA+KMeans','variant':variant,'k':k,'latent_dims':50,'explained_variance':float(svd.explained_variance_ratio_.sum()),'silhouette_cosine':float(sil),'mean_npmi':float(np.mean([x['npmi'] for x in topics])),'seconds':round(time.time()-t,2),'topics':topics})
  print(variant,k,'sil',round(sil,3),'npmi',round(results[-1]['mean_npmi'],3),[(x['size'],x['terms'][:3]) for x in topics],flush=True)
Path('outputs/lsa_cluster_results.json').write_text(json.dumps({'documents':len(files),'files':files,'params':{'seed':42,'latent_dims':50,'k_grid':[3,4,5,6,8],'n_init':20,'corpus':'same 410 math-rich Tesseract documents as LDA/NMF'},'runs':results},indent=2))
