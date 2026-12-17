from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import os,json,re,math
from pathlib import Path
import numpy as np
from scipy.sparse import diags
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.decomposition import NMF
from sklearn.preprocessing import normalize
S=Path(str(PROJECT_ROOT));os.chdir(S);g={};exec((S/'work/run_math_segment.py').read_text().split('results=[]')[0],g)
raw={r['file']:len(re.findall(r'\b\w+\b',r['ocr_raw'])) for r in g['R']};subject=g['subject'];noise=g['noise'];out=[]
for threshold in [None,120,80]:
 records=[r for r in g['records'] if threshold is None or raw[r['file']]<=threshold];docs=[' '.join(r['tokens']) for r in records];files=[r['file'] for r in records]
 tf=TfidfVectorizer(token_pattern=r'(?u)\b[a-z_]{3,}\b',min_df=3,max_df=.5,max_features=3000,sublinear_tf=True);X=tf.fit_transform(docs);v=tf.get_feature_names_out();X=normalize(X@diags([3 if t in subject or '_' in t else .35 if t in noise else 1 for t in v]))
 cv=CountVectorizer(vocabulary=v,token_pattern=r'(?u)\b[a-z_]{3,}\b',binary=True);B=(cv.fit_transform(docs)>0).astype(np.int32);N=len(docs);df=np.asarray(B.sum(axis=0)).ravel();co=(B.T@B).toarray().astype(float)
 def npmi(ix):
  z=[]
  for n,i in enumerate(ix):
   for j in ix[n+1:]:
    p=co[i,j]/N;z.append(-1 if p<=0 else math.log(p/((df[i]/N)*(df[j]/N)))/(-math.log(p)))
  return float(np.mean(z))
 for k in [2,4,12]:
  a=NMF(n_components=k,init='nndsvda',random_state=42,max_iter=800).fit(X);W=a.transform(X);topics=[]
  for j in range(k):
   ix=a.components_[j].argsort()[-8:][::-1];mem=np.where(W.argmax(axis=1)==j)[0];topics.append({'n':len(mem),'terms':v[ix].tolist(),'npmi':npmi(ix),'reps':[files[i] for i in mem[np.argsort(W[mem,j])[-2:][::-1]]]})
  r={'threshold':threshold,'N':N,'k':k,'mean_npmi':float(np.mean([t['npmi'] for t in topics])),'topics':topics};out.append(r);print(threshold,N,k,round(r['mean_npmi'],3),[(t['n'],t['terms'][:3]) for t in topics],flush=True)
Path(str(PROJECT_ROOT / 'output/png/ocr_length_filter_experiment.json')).write_text(json.dumps(out,indent=2))
