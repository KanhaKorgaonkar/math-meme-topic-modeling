from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import os,json,math,time
from pathlib import Path
import numpy as np
from scipy.sparse import diags
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.model_selection import train_test_split
SRC=Path(str(PROJECT_ROOT));os.chdir(SRC);g={};exec((SRC/'work/run_math_segment.py').read_text().split('results=[]')[0],g)
files=g['files'];docs=g['docs'];subject=g['subject']
tfv=TfidfVectorizer(token_pattern=r'(?u)\b[a-z_]{3,}\b',min_df=3,max_df=.5,max_features=3000,sublinear_tf=True)
tfv.fit(docs);tv=tfv.get_feature_names_out();cv=CountVectorizer(vocabulary=tv,token_pattern=r'(?u)\b[a-z_]{3,}\b',binary=True);C=cv.fit_transform(docs);C2=C@diags([3 if t in subject or '_' in t else 1 for t in tv]);B=(C>0).astype(np.int32);N=len(docs);df=np.asarray(B.sum(axis=0)).ravel();co=(B.T@B).toarray().astype(float)
def npmi(ids):
 vals=[]
 for n,i in enumerate(ids):
  for j in ids[n+1:]:
   p=co[i,j]/N;vals.append(-1 if p<=0 else math.log(p/((df[i]/N)*(df[j]/N)))/(-math.log(p)))
 return float(np.mean(vals))
tr,te=train_test_split(np.arange(N),test_size=.2,random_state=42)
rs=[]
for k in range(2,13):
 tic=time.time();h=LatentDirichletAllocation(n_components=k,random_state=42,max_iter=40,learning_method='batch').fit(C2[tr]);perplex=float(h.perplexity(C2[te]))
 m=LatentDirichletAllocation(n_components=k,random_state=42,max_iter=40,learning_method='batch').fit(C2);W=m.transform(C2);labs=W.argmax(axis=1)
 topics=[]
 for j in range(k):
  ids=m.components_[j].argsort()[-8:][::-1];members=np.where(labs==j)[0];reps=members[np.argsort(W[members,j])[-4:][::-1]] if len(members) else []
  topics.append({'topic':j,'size':int(len(members)),'terms':tv[ids].tolist(),'npmi':npmi(ids),'reps':[files[i] for i in reps]})
 r={'k':k,'heldout_perplexity':perplex,'mean_npmi':float(np.mean([t['npmi'] for t in topics])),'topics':topics,'seconds':round(time.time()-tic,1)};rs.append(r)
 print(k,'perplexity',round(perplex,1),'npmi',round(r['mean_npmi'],3),'sec',r['seconds'],flush=True)
Path(str(PROJECT_ROOT / 'output/png/lda_k2_to_k12.json')).write_text(json.dumps({'source':'Same 410 math-rich Tesseract OCR texts and LDA settings as math_segment_results.json','runs':rs},indent=2))
