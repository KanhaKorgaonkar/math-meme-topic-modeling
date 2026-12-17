from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json,re,math,time
from pathlib import Path
import numpy as np
from scipy.sparse import diags
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer,ENGLISH_STOP_WORDS
from sklearn.decomposition import NMF,LatentDirichletAllocation,TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize
R=[json.loads(x) for x in open('outputs/pix2text_ocr_sample.jsonl') if x.strip()]
R=sorted([r for r in R if r['status']=='ok' and r['ocr_raw'].strip()],key=lambda r:r['file'])
stop=set(ENGLISH_STOP_WORDS)|set('math meme memes mathematics mathematical com www http https jpg png img image copyright reddit twitter instagram follow subscribe video photo pic images page answer question think know like really thing things time people use using used say said just yes got get can will dont isn didnt wasnt hes its im youre thats youre'.split())
layout=set('matrix array aligned align begin end left right text textcircled mathrm mathbf mathsf mathcal mathfrak operatorname hspace vspace big bigg bigskip boxed overbrace underbrace substack underset overset ref label quad qquad cdots ldots dots prime bf sf it rm'.split())
spans=re.compile(r'\$\$.*?\$\$|\$.*?\$',re.S)
normal={'numbers':'number','proofs':'proof','theorems':'theorem','functions':'function','sets':'set','equations':'equation','integrals':'integral','derivatives':'derivative','matrices':'matrix','vectors':'vector','groups':'group','rings':'ring','fields':'field','limits':'limit','series':'series','summations':'summation','primes':'prime','naturals':'natural','integers':'integer','polynomials':'polynomial','solutions':'solution','axioms':'axiom','graphs':'graph','digits':'digit','points':'point','lines':'line','mathematicians':'mathematician','proves':'prove','proved':'prove','differentiation':'derivative','integration':'integral','continuous':'continuity','convergence':'converge','topological':'topology','algebraic':'algebra','geometric':'geometry','probabilities':'probability'}
math_terms=set('number natural integer prime digit real rational irrational complex infinity finite infinite set subset element axiom proof theorem lemma logic topology topological space open closed category functor forcing cantor algebra group ring field polynomial matrix vector linear eigenvalue commutative multiplication calculus integral derivative limit series sum summation function continuity continuous differential equation gradient partial sine cosine trigonometry pi riemann convergence converge probability statistics geometry graph point line circle measure metric discrete combinatorics combinatorial induction modulo mod finite'.split())
phrases={'set theory':'set_theory','category theory':'category_theory','number theory':'number_theory','group theory':'group_theory','type theory':'type_theory','linear algebra':'linear_algebra','real analysis':'real_analysis','complex analysis':'complex_analysis','abstract algebra':'abstract_algebra','differential equation':'differential_equation','mean value theorem':'mean_value_theorem','intermediate value theorem':'intermediate_value_theorem','fundamental theorem':'fundamental_theorem','green theorem':'greens_theorem','rolle theorem':'rolles_theorem','prime number':'prime_number','natural number':'natural_number','real number':'real_number','integration by parts':'integration_by_parts','riemann hypothesis':'riemann_hypothesis','riemann sum':'riemann_sum','power series':'power_series','open set':'open_set','metric space':'metric_space'}
mathmap={'sum':'summation','int':'integral','lim':'limit','sin':'trigonometry','cos':'trigonometry','tan':'trigonometry','partial':'partial_derivative','nabla':'gradient','forall':'logic_quantifier','exists':'logic_quantifier','subset':'subset','cup':'set_union','cap':'set_intersection'}
records=[]
for r in R:
 s=r['ocr_raw'].lower();p=spans.sub(' ',s);p=re.sub(r'\\[a-z]+',' ',p);p=re.sub(r'[^a-z]+',' ',p)
 tokens=[normal.get(w,w) for w in p.split() if 3<=len(w)<=20 and w not in stop and w not in layout]
 pp=' '.join(tokens); phrase_tokens=[]
 for phrase,token in phrases.items():
  ppatt=' '.join(normal.get(w,w) for w in phrase.split())
  if ppatt in pp:phrase_tokens.append(token)
 maths=['math_'+mathmap[c] for c in re.findall(r'\\([a-z]+)',s) if c in mathmap]
 mterms=[w for w in tokens if w in math_terms]
 
 if len(set(mterms))<2 and not phrase_tokens:continue
 records.append({'file':r['file'],'prose':tokens,'domain':mterms+phrase_tokens,'maths':maths,'raw':r['ocr_raw']})
print('segment',len(records),'of',len(R),flush=True)

files=[r['file'] for r in records];docs=[' '.join(sorted(set(r['domain']))) for r in records]
vec=CountVectorizer(token_pattern=r'(?u)\b[a-z_]{3,}\b',min_df=2,binary=True);C=vec.fit_transform(docs);v=vec.get_feature_names_out();B=(C>0).astype(np.int32);N=B.shape[0];df=np.asarray(B.sum(axis=0)).ravel();co=(B.T@B).toarray().astype(float)
tfv=TfidfVectorizer(token_pattern=r'(?u)\b[a-z_]{3,}\b',min_df=2,sublinear_tf=True);X=tfv.fit_transform(docs);tv=tfv.get_feature_names_out();X=normalize(X)
idx={w:i for i,w in enumerate(v)}
def npmi(terms):
 ids=[idx[t] for t in terms if t in idx]
 vals=[]
 for a,i in enumerate(ids):
  for j in ids[a+1:]:
   p=co[i,j]/N;vals.append(-1 if p==0 else math.log(p/((df[i]/N)*(df[j]/N)))/(-math.log(p)))
 return float(np.mean(vals)) if vals else float('nan')
results=[]
for k in [3,4,5,6,8]:
 tr,te=train_test_split(np.arange(N),test_size=.2,random_state=42)
 for model in ['LDA','NMF','LSA']:
  t=time.time()
  if model=='LDA':
   hold=LatentDirichletAllocation(n_components=k,random_state=42,max_iter=100,learning_method='batch').fit(C[tr]);metric={'heldout_perplexity':float(hold.perplexity(C[te]))};a=LatentDirichletAllocation(n_components=k,random_state=42,max_iter=100,learning_method='batch').fit(C);W=a.transform(C);terms=v
  elif model=='NMF':
   a=NMF(n_components=k,init='nndsvda',random_state=42,max_iter=1000).fit(X);W=a.transform(X);terms=tv;metric={'reconstruction_error':float(a.reconstruction_err_)}
  else:
   a=TruncatedSVD(n_components=k,random_state=42,n_iter=15).fit(X);W=a.transform(X);terms=tv;metric={'explained_variance':float(a.explained_variance_ratio_.sum())}
  topics=[]
  for j in range(k):
   ids=a.components_[j].argsort()[-8:][::-1];top=terms[ids].tolist();m=np.where(W.argmax(axis=1)==j)[0];rep=m[np.argsort(W[m,j])[-5:][::-1]] if len(m) else []
   topics.append({'id':j,'size':int(len(m)),'terms':top,'npmi':npmi(top),'reps':[files[i] for i in rep]})
  results.append({'model':model,'k':k,'metric':metric,'mean_npmi':float(np.mean([q['npmi'] for q in topics])),'time':time.time()-t,'topics':topics})
 print('k',k,[(r['model'],round(r['mean_npmi'],3)) for r in results[-3:]],flush=True)
Path('outputs/msc_topic_results.json').write_text(json.dumps({'n_raw_ocr':len(R),'n_segment':N,'vocab':len(v),'files':files,'params':{'seed':42,'segment':'at least 2 distinct math lexicon terms or one named math phrase','min_df':2,'binary_math_terms':True,'topic_counts':[3,4,5,6,8]},'runs':results},indent=2))
for r in results:
 if r['k'] in [3,4,5]:
  print('\n',r['model'],r['k'],round(r['mean_npmi'],3),r['metric'])
  for t in r['topics']:print(t['id'],t['size'],round(t['npmi'],3),','.join(t['terms'][:6]),t['reps'][:2])
