from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json,re,numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
R=[json.loads(s) for s in open('work/plan_analysis/pix2text_ocr_sample.jsonl')]
R=[r for r in R if r['status']=='ok' and r['ocr_raw'].strip()]
R.sort(key=lambda r:r['file']);R=R[:495]
stop=set('the and for are but not you your with that this from have has was were what when why how who can all its one two three math meme memes mathematics mathematical they them our out get got just like would could should about into than then there where which their here will now use using used his her him she he we my me im i am is it on of at to in a an as be by or if so do did does no yes up down over under more most very much even only some such each other others same different'.split())
pat=re.compile(r'\\[A-Za-z]+|[A-Za-z]{2,}|[A-Za-z]|\d+(?:\.\d+)?|[α-ωΑ-Ω∫∑√π∞]|[=+\-*/^_{}()\[\]]')
layout={'begin','end','left','right','mathrm','mathbf','text','textcircled','substack','underset','overset','matrix','array'}
def tok(s):
 out=[]
 for t in pat.findall(s):
  if t.startswith('\\'):
   q=t[1:].lower()
   if q not in layout:out.append('cmd_'+q)
  elif t.isalpha() and len(t)>1:
   q=t.lower()
   if q not in stop and q not in layout:out.append(q)
  elif t.isalpha():
   if t.lower() in 'xyzfnpi':out.append('var_'+t.lower())
  elif t.replace('.','',1).isdigit():
   if t in {'0','1','2','3','4','5','10'}:out.append('num_'+t)
  elif t in '=+*/^∫∑√π∞':out.append('sym_'+t)
 return out
texts=[r['ocr_raw'] for r in R];files=[r['file'] for r in R]
v=TfidfVectorizer(tokenizer=tok,token_pattern=None,lowercase=False,min_df=3,max_df=.5,max_features=3000,sublinear_tf=True)
X=v.fit_transform(texts);terms=v.get_feature_names_out()
for k in [5,10,15,20]:
 m=KMeans(n_clusters=k,n_init=10,random_state=42,max_iter=300).fit(X)
 sil=silhouette_score(X,m.labels_,sample_size=300,random_state=42)
 print('K',k,'sil',round(sil,4))
 if k==10:
  for j in range(k):
   idx=np.where(m.labels_==j)[0]
   print(j,len(idx),terms[m.cluster_centers_[j].argsort()[-8:][::-1]].tolist(),[files[i] for i in idx[:3]])
