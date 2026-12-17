from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json,re,time,math
from collections import Counter
import numpy as np
from scipy.sparse import diags
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer,ENGLISH_STOP_WORDS
from sklearn.decomposition import NMF,LatentDirichletAllocation,TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.model_selection import train_test_split
R=[json.loads(x) for x in open('outputs/pix2text_ocr_sample.jsonl') if x.strip()]
R=sorted([r for r in R if r['status']=='ok' and r['ocr_raw'].strip()],key=lambda r:r['file'])
stop=set(ENGLISH_STOP_WORDS)|set('math meme memes mathematics mathematical com www http https jpg png img image copyright reddit twitter instagram follow subscribe video photo pic images page answer question think know like really thing things time people use using used say said just yes got get can will dont isn didnt wasnt hes its im youre thats youre person way want need course mathematicians theorem proof prove number numbers function value real equal let'.split())

common=set('com www http https jpg png img image copyright reddit twitter instagram follow subscribe video photo pic images page person way want need course mathematicians'.split())
base_stop=set(ENGLISH_STOP_WORDS)|set('math meme memes mathematics mathematical com www http https jpg png img image copyright reddit twitter instagram follow subscribe video photo pic images page answer question think know like really thing things time people use using used say said just yes got get can will dont isn didnt wasnt hes its im youre thats youre'.split())
layout=set('matrix array aligned align begin end left right text textcircled mathrm mathbf mathsf mathcal mathfrak operatorname hspace vspace big bigg bigskip boxed overbrace underbrace substack underset overset ref label quad qquad cdots ldots dots prime bf sf it rm'.split())
mathspan=re.compile(r'\$\$.*?\$\$|\$.*?\$',re.S)

phrases={
 'set theory':'set_theory','category theory':'category_theory','number theory':'number_theory','group theory':'group_theory','game theory':'game_theory','type theory':'type_theory','linear algebra':'linear_algebra','real analysis':'real_analysis','complex analysis':'complex_analysis','abstract algebra':'abstract_algebra','differential equations':'differential_equations','mean value theorem':'mean_value_theorem','intermediate value theorem':'intermediate_value_theorem','fundamental theorem':'fundamental_theorem','green s theorem':'greens_theorem','green theorem':'greens_theorem','rolle s theorem':'rolles_theorem','prime number':'prime_number','prime numbers':'prime_number','real number':'real_number','real numbers':'real_number','natural number':'natural_number','natural numbers':'natural_number','calculus class':'calculus','integration by parts':'integration_by_parts','probability theory':'probability','mathematical induction':'induction','euler s':'euler','riemann hypothesis':'riemann_hypothesis','riemann sum':'riemann_sum',
}
mathmap={'sum':'summation','int':'integration','lim':'limit','sin':'trigonometry','cos':'trigonometry','tan':'trigonometry','partial':'partial_derivative','nabla':'gradient','forall':'quantifier','exists':'quantifier','subset':'set_relation','cup':'set_relation','cap':'set_relation','infty':'infinity'}
variants=[]
for min_words in [3,5]:
 for math_weight in [0,.15,.3]:
  for domain_weight in [1,1.7]:
   variants.append((min_words,math_weight,domain_weight))
rows=[]
for min_words,math_weight,domain_weight in variants:
 records=[]
 for r in R:
  s=r['ocr_raw'].lower(); p=mathspan.sub(' ',s);p=re.sub(r'\\[a-z]+',' ',p);p=re.sub(r'[^a-z]+',' ',p)
  phrase_tokens=[]
  for phrase,token in phrases.items():
   if phrase in p:phrase_tokens.append(token)
  words=[w for w in p.split() if 3<=len(w)<=20 and w not in base_stop and w not in layout]
  if len(words)<min_words:continue
  maths=['math_'+mathmap[c] for c in re.findall(r'\\([a-z]+)',s) if c in mathmap] if math_weight else []
  records.append((r['file'],words+phrase_tokens,maths))
 files=[x[0] for x in records];texts=[' '.join(w+m) for _,w,m in records]
 tv=TfidfVectorizer(token_pattern=r'(?u)\b[a-z_]{3,}\b',min_df=2,max_df=.5,max_features=1500,sublinear_tf=True,ngram_range=(1,2));X=tv.fit_transform(texts);terms=tv.get_feature_names_out()
 
 weights=[(math_weight if t.startswith('math_') else domain_weight if ('_' in t or t in ['calculus','topology','algebra','geometry','statistics','probability','integral','derivative','differentiation','integration','theorem','theory','proof','prime','matrix','vector','limit','series','set','function','group']) else .5 if t in common else 1) for t in terms]
 X=normalize(X@diags(weights))
 C=CountVectorizer(vocabulary=terms,token_pattern=r'(?u)\b[a-z_]{3,}\b',binary=True,ngram_range=(1,2)).fit_transform(texts);B=(C>0).astype(np.int32);N=B.shape[0];df=np.asarray(B.sum(axis=0)).ravel();co=(B.T@B).toarray().astype(float)
 def npmi(ids):
  vals=[]
  for a,i in enumerate(ids):
   for j in ids[a+1:]:
    p=co[i,j]/N; vals.append(-1 if p==0 else math.log(p/((df[i]/N)*(df[j]/N)))/(-math.log(p)))
  return float(np.mean(vals))
 for k in [3,4,5,6,8]:
  nmf=NMF(n_components=k,init='nndsvda',random_state=42,max_iter=500).fit(X);W=nmf.transform(X)
  ts=[]
  for j in range(k):
   ix=nmf.components_[j].argsort()[-8:][::-1];m=np.where(W.argmax(axis=1)==j)[0]; reps=m[np.argsort(W[m,j])[-4:][::-1]]
   ts.append({'size':int(len(m)),'terms':terms[ix].tolist(),'npmi':round(npmi(ix),3),'files':[files[i] for i in reps]})
  rows.append({'min_words':min_words,'math_weight':math_weight,'domain_weight':domain_weight,'docs':N,'k':k,'mean_npmi':round(float(np.mean([t['npmi'] for t in ts])),3),'positive_topics':sum(t['npmi']>0 for t in ts),'topics':ts})
 print('DONE',min_words,math_weight,domain_weight,N,flush=True)
open('work/optimized_grid.json','w').write(json.dumps(rows,indent=2))
for row in sorted(rows,key=lambda z:(-z['positive_topics'],-z['mean_npmi']))[:12]:
 print('BEST',row['min_words'],row['math_weight'],row['domain_weight'],row['k'],row['docs'],row['mean_npmi'],row['positive_topics'])
 for t in row['topics']:print(' ',t['size'],t['npmi'],','.join(t['terms'][:5]),t['files'][:2])
