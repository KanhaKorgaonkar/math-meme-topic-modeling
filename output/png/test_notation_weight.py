from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import os,json
from pathlib import Path
import numpy as np
from scipy.sparse import diags
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from sklearn.preprocessing import normalize
S=Path(str(PROJECT_ROOT));os.chdir(S);g={};exec((S/'work/run_classical_topics.py').read_text().split('results=[]')[0],g)
records=g['records'];docs=[' '.join(r[1]) for r in records];files=[r[0]['file'] for r in records];vct=TfidfVectorizer(token_pattern=r'(?u)\b[a-z_]{3,}\b',min_df=3,max_df=.55,max_features=2500,sublinear_tf=True);X=vct.fit_transform(docs);v=vct.get_feature_names_out();out=[]
for weight in [.05,.1,.2,.3,.45,.7,1,1.5,2]:
 Y=normalize(X@diags([weight if t.startswith('math_') else 1 for t in v]));m=NMF(n_components=2,init='nndsvda',random_state=42,max_iter=800).fit(Y);W=m.transform(Y)
 topics=[]
 for j in range(2):
  ix=m.components_[j].argsort()[-10:][::-1];mem=np.where(W.argmax(axis=1)==j)[0];topics.append({'n':len(mem),'terms':v[ix].tolist(),'math_top10':sum(v[i].startswith('math_') for i in ix),'reps':[files[i] for i in mem[np.argsort(W[mem,j])[-3:][::-1]]]})
 out.append({'weight':weight,'topics':topics});print(weight,[(t['n'],t['math_top10'],t['terms'][:6]) for t in topics],flush=True)
Path(str(PROJECT_ROOT / 'output/png/notation_weight_sweep.json')).write_text(json.dumps(out,indent=2))
