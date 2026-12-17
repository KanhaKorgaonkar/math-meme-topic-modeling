from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import numpy as np
from scipy.sparse import diags
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.decomposition import NMF,TruncatedSVD,LatentDirichletAllocation
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sklearn.metrics import adjusted_mutual_info_score
s=open('work/run_math_segment.py').read().split('results=[]')[0];g={};exec(s,g)
docs=g['docs'];subject=g['subject'];noise=g['noise'];tfv=TfidfVectorizer(token_pattern=r'(?u)\b[a-z_]{3,}\b',min_df=3,max_df=.5,max_features=3000,sublinear_tf=True);X=tfv.fit_transform(docs);tv=tfv.get_feature_names_out();X=normalize(X@diags([3 if t in subject or '_' in t else .35 if t in noise else 1 for t in tv]));cv=CountVectorizer(vocabulary=tv,token_pattern=r'(?u)\b[a-z_]{3,}\b',binary=True);C=cv.fit_transform(docs);C2=C@diags([3 if t in subject or '_' in t else 1 for t in tv]);Y=normalize(TruncatedSVD(n_components=50,random_state=42,n_iter=15).fit_transform(X))
labels={'NMF':[],'LSA+KMeans':[],'LDA':[]}
for seed in [42,1,7,11,23]:
 labels['NMF'].append(NMF(n_components=4,init='nndsvda',random_state=seed,max_iter=800).fit_transform(X).argmax(axis=1))
 labels['LSA+KMeans'].append(KMeans(n_clusters=4,random_state=seed,n_init=20).fit_predict(Y))
 labels['LDA'].append(LatentDirichletAllocation(n_components=4,random_state=seed,max_iter=40,learning_method='batch').fit_transform(C2).argmax(axis=1))
for model,sets in labels.items():
 vals=[adjusted_mutual_info_score(sets[0],x) for x in sets[1:]]
 print(model,'seed AMI to seed42',list(np.round(vals,3)),'mean',round(float(np.mean(vals)),3))
