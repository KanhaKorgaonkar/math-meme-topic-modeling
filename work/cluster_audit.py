from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json,numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples
s=open('work/run_plan_models.py').read().split('results=[]')[0].replace("ROOT=Path('work/plan_analysis')","ROOT=Path('outputs')")
ns={};exec(s,ns)
X=ns['X'];rows=ns['rows'];files=ns['files'];terms=ns['tfv'].get_feature_names_out()
km=KMeans(n_clusters=5,random_state=42,n_init=10,max_iter=300).fit(X)
v=silhouette_samples(X,km.labels_)
for j in range(5):
 idx=np.where(km.labels_==j)[0]
 print(j,len(idx),round(float(v[idx].mean()),4),round(float((v[idx]<0).mean()),3),terms[km.cluster_centers_[j].argsort()[-8:][::-1]].tolist())
 print('best',[(files[i],round(float(v[i]),3)) for i in idx[np.argsort(v[idx])[-3:][::-1]]])
 print('worst',[(files[i],round(float(v[i]),3)) for i in idx[np.argsort(v[idx])[:3]]])
