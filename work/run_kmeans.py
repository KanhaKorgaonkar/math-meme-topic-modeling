from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json,re,math,random
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np

ROOT=Path('work/analysis')
rows=[json.loads(x) for x in (ROOT/'ocr_rows.jsonl').read_text().splitlines()]
rows=[r for r in rows if r['status']=='ok' and not r['exact_duplicate']]
stop=set('the and for are but not you your with that this from have has was were what when why how who can all its one two three math meme memes mathematics mathematical they them our out get got just like would could should about into than then there where which their here will now use using used his her him she he we my me im i am is it on of at to in a an as be by or if so do did does no yes up down over under more most very much even only some such each other others same different number numbers'.split())
def tokens(s):
 t=[x for x in re.findall(r'[a-z]{3,}|[α-ω∫∑√π∞]',s) if x not in stop]
 return t+[t[i]+'_'+t[i+1] for i in range(len(t)-1) if len(t[i])>2 and len(t[i+1])>2]
rows=[r for r in rows if len(tokens(r['ocr_clean']))>=4]
docs=[tokens(r['ocr_clean']) for r in rows]
df=Counter()
for d in docs:df.update(set(d))
vocab=[t for t,n in df.most_common() if 3<=n<=len(docs)*.5][:3000]
idx={t:i for i,t in enumerate(vocab)}
X=np.zeros((len(docs),len(vocab)),dtype=np.float32)
for i,d in enumerate(docs):
 c=Counter(d)
 for t,n in c.items():
  if t in idx:X[i,idx[t]]=1+math.log(n)
idf=np.array([math.log((len(docs)+1)/(df[t]+1))+1 for t in vocab],dtype=np.float32)
X*=idf
norm=np.linalg.norm(X,axis=1);nonzero=norm>0
X=X[nonzero]/norm[nonzero,None]
rows=[r for r,keep in zip(rows,nonzero) if keep]
print('documents',len(rows),'features',len(vocab),flush=True)

def fit(k,seed):
 rng=np.random.default_rng(seed)
 picks=[int(rng.integers(len(X)))]
 best=1-X@X[picks[0]]
 for _ in range(1,k):
  p=np.maximum(best,0)**2;p/=p.sum()
  j=int(rng.choice(len(X),p=p));picks.append(j)
  best=np.minimum(best,1-X@X[j])
 C=X[picks].copy()
 for it in range(60):
  sim=X@C.T;labels=sim.argmax(axis=1)
  new=np.zeros_like(C)
  for j in range(k):
   if (labels==j).sum():new[j]=X[labels==j].mean(axis=0)
   else:new[j]=X[int(rng.integers(len(X)))]
  norms=np.linalg.norm(new,axis=1);new/=np.maximum(norms[:,None],1e-12)
  if np.allclose(new,C,atol=1e-4):C=new;break
  C=new
 sim=X@C.T;labels=sim.argmax(axis=1)
 inertia=float(np.sum(2-2*np.max(sim,axis=1)))
 return C,labels,inertia

def silhouette(labels,n=400):
 rng=np.random.default_rng(42);sample=rng.choice(len(X),min(n,len(X)),replace=False)
 S=X[sample]@X.T;D=np.maximum(0,2-2*S)
 vals=[]
 for ix,i in enumerate(sample):
  own=labels==labels[i]
  if own.sum()<2:continue
  a=D[ix,own].sum()/(own.sum()-1)
  b=min(D[ix,labels==j].mean() for j in set(labels) if j!=labels[i] and (labels==j).any())
  vals.append((b-a)/max(a,b,1e-12))
 return float(np.mean(vals))

runs=[];models={}
for k in [3,4,5,6,7,8,9,10]:
 best=None
 for seed in [42,43,44]:
  model=fit(k,seed)
  if best is None or model[2]<best[2]:best=model
 C,labels,inertia=best
 score=silhouette(labels)
 runs.append({'k':k,'inertia':inertia,'silhouette':score,'sizes':np.bincount(labels,minlength=k).tolist()})
 models[k]=(C,labels)
 print(k,score,inertia,flush=True)

chosen=max(runs,key=lambda x:x['silhouette'])['k']
C,labels=models[chosen]
clusters=[]
for j in range(chosen):
 members=np.where(labels==j)[0]
 top=[vocab[i] for i in C[j].argsort()[-20:][::-1]]
 sim=X[members]@C[j]
 reps=members[sim.argsort()[-12:][::-1]]
 clusters.append({'cluster':j,'size':len(members),'top_terms':top,'representatives':[{'file':rows[i]['file'],'ocr':rows[i]['ocr_clean'][:300],'similarity':float(X[i]@C[j])} for i in reps]})
for r,label in zip(rows,labels):r['cluster']=int(label)
(ROOT/'kmeans_rows.jsonl').write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in rows)+'\n')
summary={'sample_usable_with_features':len(rows),'vocabulary_size':len(vocab),'runs':runs,'chosen_k_by_sampled_silhouette':chosen,'clusters':clusters}
(ROOT/'kmeans_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
print(json.dumps(summary,indent=2,ensure_ascii=False))
