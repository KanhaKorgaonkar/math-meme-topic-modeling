from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json,re,time,math,random
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.sparse import diags
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer,ENGLISH_STOP_WORDS
from sklearn.decomposition import LatentDirichletAllocation,NMF,TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize
P=Path('outputs');raw=[json.loads(s) for s in (P/'pix2text_ocr_sample.jsonl').read_text().splitlines()]
raw=[r for r in raw if r['status']=='ok' and r['ocr_raw'].strip()]
raw.sort(key=lambda r:r['file'])
stop=set(ENGLISH_STOP_WORDS)|set('math meme memes mathematics mathematical com www http https jpg png img image copyright reddit twitter instagram follow subscribe video photo photo pic images page answer question think know like really thing things time people use using used say said just yes got get can will dont isn didnt wasnt hes its im youre thats youre'.split())
layout=set('matrix array aligned align begin end left right text textcircled mathrm mathbf mathsf mathcal mathfrak operatorname hspace vspace big bigg bigskip boxed overbrace underbrace substack underset overset ref label quad qquad cdots ldots dots prime bf sf it rm'.split())
mathmap={'frac':'fraction','sqrt':'square_root','sum':'summation','int':'integral','oint':'contour_integral','lim':'limit','sin':'sine','cos':'cosine','tan':'tangent','pi':'pi','theta':'theta','alpha':'alpha','beta':'beta','sigma':'sigma','rho':'rho','log':'logarithm','ln':'logarithm','infty':'infinity','partial':'partial_derivative','nabla':'gradient','approx':'approximation','in':'set_membership','times':'multiplication','cap':'intersection','cup':'union','forall':'for_all','exists':'exists','subset':'subset','rightarrow':'mapping','mapsto':'mapping','cdot':'multiplication'}
phrases=['set theory','number theory','category theory','linear algebra','real analysis','riemann hypothesis','continuous function','prime number','fourier transform','complex analysis','group theory','probability theory','calculus','topology','geometry','derivative','integral','proof','theorem']
mathspan=re.compile(r'\$\$.*?\$\$|\$.*?\$',re.S)
def tokenize(s):
 low=s.lower();prose=mathspan.sub(' ',low);prose=re.sub(r'\\[a-z]+',' ',prose)
 words=[w for w in re.findall(r'[a-z]{3,20}',prose) if w not in stop and w not in layout]
 
 ph=[p.replace(' ','_') for p in phrases if p in prose]
 cmds=['math_'+mathmap[x.lower()] for x in re.findall(r'\\([a-zA-Z]+)',s) if x.lower() in mathmap]
 
 symbols=[]
 if '∫' in s:symbols.append('math_integral')
 if '∑' in s:symbols.append('math_summation')
 if 'π' in s:symbols.append('math_pi')
 return words+ph+cmds+symbols
records=[]
for r in raw:
 toks=tokenize(r['ocr_raw']);prose_n=sum(not x.startswith('math_') for x in toks);math_n=len(toks)-prose_n
 if prose_n>=5 or math_n>=2:records.append((r,toks,prose_n,math_n))
texts=[' '.join(t) for _,t,_,_ in records];files=[r['file'] for r,_,_,_ in records]
print('OCR nonempty',len(raw),'model docs',len(records),'prose-rich',sum(n>=5 for _,_,n,_ in records),'math-rich',sum(n>=2 for _,_,_,n in records),flush=True)
countvec=CountVectorizer(token_pattern=r'(?u)\b[a-z_]{3,}\b',min_df=3,max_df=.55,max_features=2500,binary=False)
C=countvec.fit_transform(texts);vocab=countvec.get_feature_names_out();print('vocab',len(vocab),flush=True)

C=C.tocsr();word_weights=np.array([2 if not t.startswith('math_') else 1 for t in vocab]);C=C@diags(word_weights)
tfv=TfidfVectorizer(token_pattern=r'(?u)\b[a-z_]{3,}\b',min_df=3,max_df=.55,max_features=2500,sublinear_tf=True)
X=tfv.fit_transform(texts);tv=tfv.get_feature_names_out();weights=np.array([.45 if t.startswith('math_') else 1 for t in tv]);X=normalize(X@diags(weights))

B=(C>0).astype(np.int8);N=B.shape[0];df=np.asarray(B.sum(axis=0)).ravel();co=(B.T@B).toarray().astype(float)
def npmi(top):
 vals=[]
 for a in range(len(top)):
  for b in range(a+1,len(top)):
   i,j=top[a],top[b];pij=co[i,j]/N
   vals.append(-1 if pij<=0 else math.log(pij/((df[i]/N)*(df[j]/N)))/(-math.log(pij)))
 return float(np.mean(vals))
results=[];best_models={}
for k in [4,6,8,10,12]:
 
 tr,te=train_test_split(np.arange(N),test_size=.2,random_state=42)
 t=time.time();lda_cv=LatentDirichletAllocation(n_components=k,random_state=42,max_iter=30,learning_method='batch').fit(C[tr]);held=float(lda_cv.perplexity(C[te]))
 lda=LatentDirichletAllocation(n_components=k,random_state=42,max_iter=30,learning_method='batch').fit(C)
 W=lda.transform(C);tops=[]
 for j in range(k):
  ids=lda.components_[j].argsort()[-10:][::-1];members=np.where(W.argmax(axis=1)==j)[0];reps=members[np.argsort(W[members,j])[-3:][::-1]] if len(members) else []
  tops.append({'topic':j,'size':len(members),'terms':vocab[ids].tolist(),'npmi':npmi(ids[:8]),'files':[files[i] for i in reps]})
 results.append({'model':'LDA','k':k,'heldout_perplexity':held,'mean_npmi':float(np.mean([z['npmi'] for z in tops])),'topic_diversity':len(set(t for z in tops for t in z['terms']))/(k*10),'seconds':round(time.time()-t,2),'topics':tops})
 print('LDA',k,'perplexity',round(held,1),'npmi',round(results[-1]['mean_npmi'],3),flush=True)
 t=time.time();nmf=NMF(n_components=k,init='nndsvda',random_state=42,max_iter=600).fit(X);W=nmf.transform(X);tops=[]
 
 idx={t:i for i,t in enumerate(vocab)}
 for j in range(k):
  ids=nmf.components_[j].argsort()[-10:][::-1];terms=tv[ids].tolist();members=np.where(W.argmax(axis=1)==j)[0];reps=members[np.argsort(W[members,j])[-3:][::-1]] if len(members) else []
  ci=[idx[t] for t in terms if t in idx][:8]
  tops.append({'topic':j,'size':len(members),'terms':terms,'npmi':npmi(ci) if len(ci)>1 else None,'files':[files[i] for i in reps]})
 results.append({'model':'NMF','k':k,'reconstruction_error':float(nmf.reconstruction_err_),'mean_npmi':float(np.mean([z['npmi'] for z in tops if z['npmi'] is not None])),'topic_diversity':len(set(t for z in tops for t in z['terms']))/(k*10),'seconds':round(time.time()-t,2),'topics':tops})
 print('NMF',k,'error',round(nmf.reconstruction_err_,2),'npmi',round(results[-1]['mean_npmi'],3),flush=True)
 t=time.time();lsa=TruncatedSVD(n_components=k,random_state=42,n_iter=10).fit(X);W=lsa.transform(X);tops=[]
 for j in range(k):
  ids=lsa.components_[j].argsort()[-10:][::-1];terms=tv[ids].tolist();members=np.where(W.argmax(axis=1)==j)[0];reps=members[np.argsort(W[members,j])[-3:][::-1]] if len(members) else []
  ci=[idx[t] for t in terms if t in idx][:8]
  tops.append({'topic':j,'size':len(members),'terms':terms,'npmi':npmi(ci) if len(ci)>1 else None,'files':[files[i] for i in reps]})
 results.append({'model':'LSA','k':k,'explained_variance':float(lsa.explained_variance_ratio_.sum()),'mean_npmi':float(np.mean([z['npmi'] for z in tops if z['npmi'] is not None])),'topic_diversity':len(set(t for z in tops for t in z['terms']))/(k*10),'seconds':round(time.time()-t,2),'topics':tops})
 print('LSA',k,'variance',round(results[-1]['explained_variance'],3),'npmi',round(results[-1]['mean_npmi'],3),flush=True)
Path('outputs/classical_topic_results.json').write_text(json.dumps({'documents':N,'vocab':len(vocab),'params':{'k_grid':[4,6,8,10,12],'seed':42,'min_df':3,'max_df':.55,'prose_weight_lda':2,'math_weight_tfidf':.45},'runs':results},indent=2))
print('done',flush=True)
