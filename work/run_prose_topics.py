from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json,re,math,time
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.sparse import diags
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer,ENGLISH_STOP_WORDS
from sklearn.decomposition import LatentDirichletAllocation,NMF,TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize
P=Path('outputs');raw=[json.loads(s) for s in (P/'pix2text_ocr_sample.jsonl').read_text().splitlines() if s.strip()];raw=[r for r in raw if r['status']=='ok' and r['ocr_raw'].strip()];raw.sort(key=lambda r:r['file'])
stop=set(ENGLISH_STOP_WORDS)|set('math meme memes mathematics mathematical com www http https jpg png img image copyright reddit twitter instagram follow subscribe video photo pic images page answer question think know like really thing things time people use using used say said just yes got get can will dont isn didnt wasnt hes its im youre thats youre'.split())
layout=set('matrix array aligned align begin end left right text textcircled mathrm mathbf mathsf mathcal mathfrak operatorname hspace vspace big bigg bigskip boxed overbrace underbrace substack underset overset ref label quad qquad cdots ldots dots prime bf sf it rm'.split())
mathspan=re.compile(r'\$\$.*?\$\$|\$.*?\$',re.S)
mathmap={'frac':'fraction','sqrt':'root','sum':'sum','int':'integral','lim':'limit','sin':'sine','cos':'cosine','pi':'pi','theta':'theta','infty':'infinity','partial':'derivative','nabla':'gradient','approx':'approximation','cup':'union','cap':'intersection','forall':'forall','exists':'exists','subset':'subset'}
records=[]
for r in raw:
 s=r['ocr_raw'].lower();prose=mathspan.sub(' ',s);prose=re.sub(r'\\[a-z]+',' ',prose)
 words=[w for w in re.findall(r'[a-z]{3,20}',prose) if w not in stop and w not in layout]
 if len(words)<5:continue
 
 maths=['math_'+mathmap[c] for c in re.findall(r'\\([a-z]+)',s) if c in mathmap]
 records.append((r,words,maths))
files=[r['file'] for r,_,_ in records];texts=[' '.join(w+['math_'+m for m in []]) for _,w,_ in records]

texts=[' '.join(w+m) for _,w,m in records]
print('docs',len(texts),flush=True)
cv=CountVectorizer(token_pattern=r'(?u)\b[a-z_]{3,}\b',min_df=2,max_df=.5,max_features=1500);C=cv.fit_transform(texts);vocab=cv.get_feature_names_out()
tfv=TfidfVectorizer(token_pattern=r'(?u)\b[a-z_]{3,}\b',min_df=2,max_df=.5,max_features=1500,sublinear_tf=True);X=tfv.fit_transform(texts);tv=tfv.get_feature_names_out();X=normalize(X@diags([.25 if t.startswith('math_') else 1 for t in tv]))
B=(C>0).astype(np.int16);N=B.shape[0];df=np.asarray(B.sum(axis=0)).ravel();co=(B.T@B).toarray().astype(float)
def npmi(ids):
 vals=[]
 for ai,i in enumerate(ids):
  for j in ids[ai+1:]:
   p=co[i,j]/N;vals.append(-1 if p==0 else math.log(p/((df[i]/N)*(df[j]/N)))/(-math.log(p)))
 return float(np.mean(vals))
results=[]
for k in [3,4,5,6,8]:
 tr,te=train_test_split(np.arange(N),test_size=.2,random_state=42)
 t=time.time();a=LatentDirichletAllocation(n_components=k,random_state=42,max_iter=50,learning_method='batch').fit(C[tr]);perp=float(a.perplexity(C[te]));a=LatentDirichletAllocation(n_components=k,random_state=42,max_iter=50,learning_method='batch').fit(C);W=a.transform(C)
 topics=[]
 for j in range(k):
  ids=a.components_[j].argsort()[-10:][::-1];mem=np.where(W.argmax(axis=1)==j)[0];reps=mem[np.argsort(W[mem,j])[-4:][::-1]] if len(mem) else []
  topics.append({'topic':j,'size':len(mem),'terms':vocab[ids].tolist(),'npmi':npmi(ids[:8]),'files':[files[i] for i in reps]})
 results.append({'model':'LDA','k':k,'heldout_perplexity':perp,'mean_npmi':float(np.mean([q['npmi'] for q in topics])),'seconds':round(time.time()-t,2),'topics':topics})
 t=time.time();a=NMF(n_components=k,init='nndsvda',random_state=42,max_iter=600).fit(X);W=a.transform(X);topics=[];idx={t:i for i,t in enumerate(vocab)}
 for j in range(k):
  ids=a.components_[j].argsort()[-10:][::-1];terms=tv[ids].tolist();ci=[idx[t] for t in terms if t in idx][:8];mem=np.where(W.argmax(axis=1)==j)[0];reps=mem[np.argsort(W[mem,j])[-4:][::-1]] if len(mem) else []
  topics.append({'topic':j,'size':len(mem),'terms':terms,'npmi':npmi(ci),'files':[files[i] for i in reps]})
 results.append({'model':'NMF','k':k,'reconstruction_error':float(a.reconstruction_err_),'mean_npmi':float(np.mean([q['npmi'] for q in topics])),'seconds':round(time.time()-t,2),'topics':topics})
 t=time.time();a=TruncatedSVD(n_components=k,random_state=42,n_iter=10).fit(X);W=a.transform(X);topics=[]
 for j in range(k):
  ids=a.components_[j].argsort()[-10:][::-1];terms=tv[ids].tolist();ci=[idx[t] for t in terms if t in idx][:8];mem=np.where(W.argmax(axis=1)==j)[0];reps=mem[np.argsort(W[mem,j])[-4:][::-1]] if len(mem) else []
  topics.append({'topic':j,'size':len(mem),'terms':terms,'npmi':npmi(ci),'files':[files[i] for i in reps]})
 results.append({'model':'LSA','k':k,'explained_variance':float(a.explained_variance_ratio_.sum()),'mean_npmi':float(np.mean([q['npmi'] for q in topics])),'seconds':round(time.time()-t,2),'topics':topics})
 print('k',k,'LDA',round(results[-3]['mean_npmi'],3),'NMF',round(results[-2]['mean_npmi'],3),'LSA',round(results[-1]['mean_npmi'],3),flush=True)
P.joinpath('prose_topic_results.json').write_text(json.dumps({'documents':N,'vocab':len(vocab),'params':{'seed':42,'min_df':2,'max_df':.5,'math_tfidf_weight':.25,'k_grid':[3,4,5,6,8]},'runs':results},indent=2))
