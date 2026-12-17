from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json,re,math,time
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.sparse import diags
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer,ENGLISH_STOP_WORDS
from sklearn.decomposition import NMF,LatentDirichletAllocation,TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize
P=Path('outputs');R=[json.loads(x) for x in (P/'tesseract_ocr_2000.jsonl').read_text().splitlines() if x.strip()];R=sorted([r for r in R if r['status']=='ok' and r['ocr_raw'].strip()],key=lambda r:r['file'])
stop=set(ENGLISH_STOP_WORDS)|set('math meme memes mathematics mathematical com www http https jpg png img image copyright reddit twitter instagram follow subscribe video photo pic images page answer question think know like really thing things time people use using used say said just yes got get can will dont isn didnt wasnt hes its im youre thats youre'.split())
noise=set('mathematician mathematicians professor student students teacher class course school college university friend friends mom dad person people guy girl when then me you we them they us him her that these those actually literally somehow suddenly moment moment knows wants see says said memes math'.split())
normal={'numbers':'number','proofs':'proof','theorems':'theorem','functions':'function','sets':'set','equations':'equation','integrals':'integral','derivatives':'derivative','matrices':'matrix','vectors':'vector','groups':'group','rings':'ring','fields':'field','limits':'limit','summations':'summation','primes':'prime','naturals':'natural','integers':'integer','polynomials':'polynomial','solutions':'solution','axioms':'axiom','graphs':'graph','digits':'digit','points':'point','lines':'line','proves':'prove','proved':'prove','differentiation':'derivative','integration':'integral','continuous':'continuity','convergence':'converge','topological':'topology','algebraic':'algebra','geometric':'geometry','probabilities':'probability','infinitely':'infinite','differentials':'differential','riemannian':'riemann'}
subject=set('number natural integer prime digit real rational irrational complex infinity finite infinite set subset element axiom proof theorem lemma logic topology space open closed category functor forcing cantor algebra group ring field polynomial matrix vector linear eigenvalue commutative multiplication calculus integral derivative limit series sum summation function continuity differential equation gradient partial sine cosine trigonometry pi riemann converge probability statistics geometry graph point line circle measure metric discrete combinatorics induction modulo mod polynomial homology manifold dimension infinity formal hypothesis analysis'.split())
phrases={'set theory':'set_theory','category theory':'category_theory','number theory':'number_theory','group theory':'group_theory','type theory':'type_theory','linear algebra':'linear_algebra','real analysis':'real_analysis','complex analysis':'complex_analysis','abstract algebra':'abstract_algebra','differential equation':'differential_equation','mean value theorem':'mean_value_theorem','intermediate value theorem':'intermediate_value_theorem','fundamental theorem':'fundamental_theorem','green theorem':'greens_theorem','rolle theorem':'rolles_theorem','prime number':'prime_number','natural number':'natural_number','real number':'real_number','integration by parts':'integration_by_parts','riemann hypothesis':'riemann_hypothesis','riemann sum':'riemann_sum','power series':'power_series','open set':'open_set','metric space':'metric_space'}
records=[]
for r in R:
 s=re.sub(r'[^a-z]+',' ',r['ocr_raw'].lower());tokens=[normal.get(w,w) for w in s.split() if 3<=len(w)<=20 and w not in stop]
 
 p=' '.join(tokens)
 for phrase,token in sorted(phrases.items(),key=lambda x:-len(x[0])):
  a=' '.join(normal.get(w,w) for w in phrase.split())
  p=re.sub(r'\b'+re.escape(a)+r'\b',token,p)
 words=p.split()
 if len(words)<5:continue
 records.append({'file':r['file'],'tokens':words,'domain':sum(w in subject or '_' in w for w in words)})
print('OCR',len(R),'prose docs',len(records),'math docs',sum(r['domain']>=2 for r in records),flush=True)
records=[r for r in records if r['domain']>=2]
files=[r['file'] for r in records];docs=[' '.join(r['tokens']) for r in records]

results=[]
for variant,subj_weight,noise_weight in [('baseline',1,1),('math_2x',2,.5),('math_3x',3,.35)]:
 tfv=TfidfVectorizer(token_pattern=r'(?u)\b[a-z_]{3,}\b',min_df=3,max_df=.5,max_features=3000,sublinear_tf=True)
 X=tfv.fit_transform(docs);tv=tfv.get_feature_names_out();weights=[subj_weight if t in subject or '_' in t else noise_weight if t in noise else 1 for t in tv];X=normalize(X@diags(weights))
 cv=CountVectorizer(vocabulary=tv,token_pattern=r'(?u)\b[a-z_]{3,}\b',binary=True);C=cv.fit_transform(docs);V=cv.get_feature_names_out();C2=C@diags([subj_weight if t in subject or '_' in t else 1 for t in V]);B=(C>0).astype(np.int32);N=B.shape[0];df=np.asarray(B.sum(axis=0)).ravel();co=(B.T@B).toarray().astype(float);ix={t:i for i,t in enumerate(V)}
 def npmi(ts):
  ids=[ix[t] for t in ts if t in ix];vv=[]
  for ai,i in enumerate(ids):
   for j in ids[ai+1:]:
    p=co[i,j]/N;vv.append(-1 if p==0 else math.log(p/((df[i]/N)*(df[j]/N)))/(-math.log(p)))
  return float(np.mean(vv))
 for k in [3,4,5,6,8]:
  tr,te=train_test_split(np.arange(N),test_size=.2,random_state=42)
  for model in ['LDA','NMF','LSA']:
   tic=time.time()
   if model=='LDA':
    h=LatentDirichletAllocation(n_components=k,random_state=42,max_iter=40,learning_method='batch').fit(C2[tr]);metric={'heldout_perplexity':float(h.perplexity(C2[te]))};a=LatentDirichletAllocation(n_components=k,random_state=42,max_iter=40,learning_method='batch').fit(C2);W=a.transform(C2)
   elif model=='NMF':
    a=NMF(n_components=k,init='nndsvda',random_state=42,max_iter=800).fit(X);W=a.transform(X);metric={'reconstruction_error':float(a.reconstruction_err_)}
   else:
    a=TruncatedSVD(n_components=k,random_state=42,n_iter=15).fit(X);W=a.transform(X);metric={'explained_variance':float(a.explained_variance_ratio_.sum())}
   topics=[]
   for j in range(k):
    ids=a.components_[j].argsort()[-8:][::-1];top=tv[ids].tolist();m=np.where(W.argmax(axis=1)==j)[0];rep=m[np.argsort(W[m,j])[-5:][::-1]] if len(m) else []
    topics.append({'id':j,'size':int(len(m)),'terms':top,'npmi':npmi(top),'reps':[files[i] for i in rep]})
   results.append({'variant':variant,'model':model,'k':k,'metric':metric,'mean_npmi':float(np.mean([t['npmi'] for t in topics])),'seconds':round(time.time()-tic,2),'topics':topics})
  print(variant,k,[(r['model'],round(r['mean_npmi'],3)) for r in results[-3:]],flush=True)
P.joinpath('math_segment_results.json').write_text(json.dumps({'sample_size':2000,'nonempty_ocr':len(R),'model_documents':len(records),'math_docs':sum(r['domain']>=2 for r in records),'files':files,'params':{'seed':42,'sample':'same deterministic 2000-image sample','tesseract_psm':11,'min_df':3,'max_df':.5,'max_features':3000,'k_grid':[3,4,5,6,8],'variants':{'baseline':[1,1],'math_2x':[2,.5],'math_3x':[3,.35]}},'runs':results},indent=2))
