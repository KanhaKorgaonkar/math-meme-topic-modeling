from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import os,re,json
from pathlib import Path
import numpy as np
from scipy.sparse import diags
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from sklearn.preprocessing import normalize
SRC=Path(str(PROJECT_ROOT));os.chdir(SRC);g={};exec((SRC/'work/run_math_segment.py').read_text().split('results=[]')[0],g)
files=g['files'];docs=g['docs'];subject=g['subject'];noise=g['noise']
tf=TfidfVectorizer(token_pattern=r'(?u)\b[a-z_]{3,}\b',min_df=3,max_df=.5,max_features=3000,sublinear_tf=True);X=tf.fit_transform(docs);v=tf.get_feature_names_out();X=normalize(X@diags([3 if t in subject or '_' in t else .35 if t in noise else 1 for t in v]));nmf=NMF(n_components=4,init='nndsvda',random_state=42,max_iter=800).fit(X);W=nmf.transform(X);labels=W.argmax(axis=1)
ocr={r['file']:r['ocr_raw'] for r in (json.loads(x) for x in (SRC/'outputs/tesseract_ocr_2000.jsonl').read_text().splitlines() if x.strip())}
patterns={0:r'proof|theorem|lemma|page|line',1:r'open|closed|set|membership|element',2:r'continu|differenti|inverse|function',3:r'number|sum|infinity|infinite|billion|trillion'}
for j in range(4):
 print('\nTOPIC',j)
 ix=[i for i in range(len(files)) if labels[i]==j and re.search(patterns[j],ocr.get(files[i],''),re.I)]
 ix.sort(key=lambda i:-W[i,j])
 for i in ix[:50]:print(f'{W[i,j]:.3f} {files[i]} | {re.sub(chr(10)," ",ocr[files[i]])[:220]}')
