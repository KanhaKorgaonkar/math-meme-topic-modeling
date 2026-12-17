from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import numpy as np,json
from scipy.sparse import diags
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.decomposition import NMF,TruncatedSVD,LatentDirichletAllocation
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sklearn.metrics import adjusted_mutual_info_score,adjusted_rand_score
from scipy.optimize import linear_sum_assignment
s=open('work/run_math_segment.py').read().split('results=[]')[0];g={};exec(s,g)
docs=g['docs'];files=g['files'];subject=g['subject'];noise=g['noise'];tfv=TfidfVectorizer(token_pattern=r'(?u)\b[a-z_]{3,}\b',min_df=3,max_df=.5,max_features=3000,sublinear_tf=True);X=tfv.fit_transform(docs);tv=tfv.get_feature_names_out();ww=[3 if t in subject or '_' in t else .35 if t in noise else 1 for t in tv];X=normalize(X@diags(ww));cv=CountVectorizer(vocabulary=tv,token_pattern=r'(?u)\b[a-z_]{3,}\b',binary=True);C=cv.fit_transform(docs);C2=C@diags([3 if t in subject or '_' in t else 1 for t in tv]);nmf=NMF(n_components=4,init='nndsvda',random_state=42,max_iter=800).fit(X);nl=nmf.transform(X).argmax(axis=1);svd=TruncatedSVD(n_components=50,random_state=42,n_iter=15).fit(X);Y=normalize(svd.transform(X));km=KMeans(n_clusters=4,random_state=42,n_init=20).fit(Y);sl=km.labels_;lda=LatentDirichletAllocation(n_components=4,random_state=42,max_iter=40,learning_method='batch').fit(C2);ll=lda.transform(C2).argmax(axis=1)
for a,b,x,y in [('NMF','LSA',nl,sl),('NMF','LDA',nl,ll),('LSA','LDA',sl,ll)]:
 mat=np.array([[int(np.sum((x==i)&(y==j))) for j in range(4)] for i in range(4)]);row,col=linear_sum_assignment(-mat)
 print(a,b,'AMI',round(adjusted_mutual_info_score(x,y),3),'ARI',round(adjusted_rand_score(x,y),3),'overlap',mat.tolist(),'match',[(int(i),int(j),int(mat[i,j]),int(sum(x==i)),int(sum(y==j))) for i,j in zip(row,col)])
for j in range(4):
 ids=np.where(nl==j)[0];W=nmf.transform(X);conf=W[ids,j]/(W[ids].sum(axis=1)+1e-12)
 for thresh in [.5,.7,.85]:print('NMF topic',j,'share>=',thresh,int((conf>=thresh).sum()))
