from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import os,json,zipfile,io,random
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
ROOT=Path(str(PROJECT_ROOT));OUT=ROOT/'output/png/lda_human_audit';OUT.mkdir(exist_ok=True)
SRC=Path(str(PROJECT_ROOT));os.chdir(SRC);g={};exec((SRC/'work/run_math_segment.py').read_text().split('results=[]')[0],g)
files,docs=g['files'],g['docs'];tf=TfidfVectorizer(token_pattern=r'(?u)\b[a-z_]{3,}\b',min_df=3,max_df=.5,max_features=3000,sublinear_tf=True);tf.fit(docs);terms=tf.get_feature_names_out();C=CountVectorizer(vocabulary=terms,token_pattern=r'(?u)\b[a-z_]{3,}\b',binary=True).fit_transform(docs)
Z=zipfile.ZipFile(str(DATASET_ZIP));ocr={r['file']:r['ocr_raw'] for r in (json.loads(x) for x in (SRC/'outputs/tesseract_ocr_2000.jsonl').read_text().splitlines() if x.strip())}
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',22);small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',17)
allrows=[]
for k in [2,3,12]:
 m=LatentDirichletAllocation(n_components=k,random_state=42,max_iter=40,learning_method='batch').fit(C);W=m.transform(C);labels=W.argmax(axis=1);rng=random.Random(4200+k)
 rows=[]
 for j in range(k):
  members=np.where(labels==j)[0].tolist();top=max(members,key=lambda i:W[i,j]);pool=[i for i in members if i!=top];rnd=rng.choice(pool)
  ids=m.components_[j].argsort()[-5:][::-1];topterms=[terms[i] for i in ids]
  for role,i in [('top_probability',top),('random',rnd)]:
   rows.append({'k':k,'topic':j,'role':role,'file':files[i],'ocr_words':len(ocr[files[i]].split()),'probability':round(float(W[i,j]),3),'top_terms':topterms})
 allrows+=rows
 parts=[rows] if k<12 else [rows[:12],rows[12:]]
 for part_index,part in enumerate(parts,1):
  canvas=Image.new('RGB',(1600,445*(len(part)//2)),'white');d=ImageDraw.Draw(canvas)
  for n,item in enumerate(part):
   row=n//2;col=n%2;x=col*800;y=row*445
   im=Image.open(io.BytesIO(Z.read(item['file']))).convert('RGB');im.thumbnail((755,325));canvas.paste(im,(x+20+(755-im.width)//2,y+50+(325-im.height)//2))
   d.text((x+18,y+5),f"k={k} topic {item['topic']} {item['role']} | "+', '.join(item['top_terms'][:3]),font=font,fill='#14283f')
   d.text((x+18,y+390),f"{item['file']} | {item['ocr_words']} OCR words | P={item['probability']}",font=small,fill='#14283f')
  canvas.save(OUT/f'k{k}_part{part_index}.png')
(OUT/'sample_manifest.json').write_text(json.dumps({'sampling':'Top posterior and one seeded random image per topic; seed=4200+k; same 410-image corpus','rows':allrows},indent=2))
print(OUT)
