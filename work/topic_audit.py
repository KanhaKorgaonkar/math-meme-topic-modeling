from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json,io,zipfile,numpy as np
from PIL import Image,ImageDraw,ImageFont
from sklearn.decomposition import NMF,TruncatedSVD
s=open('work/run_prose_topics.py').read().split('results=[]')[0]
g={};exec(s,g)
X,files=g['X'],g['files'];nmf=NMF(n_components=4,init='nndsvda',random_state=42,max_iter=600).fit(X);W=nmf.transform(X);nl=W.argmax(axis=1)
lsa=TruncatedSVD(n_components=4,random_state=42,n_iter=10).fit(X);V=lsa.transform(X);ll=V.argmax(axis=1)
print('NMF topic2',int((nl==2).sum()),'LSA topic2',int((ll==2).sum()),'overlap',int(((nl==2)&(ll==2)).sum()))
z=zipfile.ZipFile(str(DATASET_ZIP));out=Image.new('RGB',(1600,2*1200),'white');d=ImageDraw.Draw(out);f=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',26)
for row,j in enumerate([2,3]):
 mem=np.where(nl==j)[0];best=mem[np.argsort(W[mem,j])[-12:][::-1]]
 d.text((15,row*1200+10),f'NMF topic {j} 12 representative memes',font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',34),fill='black')
 for n,i in enumerate(best):
  name=files[i];im=Image.open(io.BytesIO(z.read(name))).convert('RGB');im.thumbnail((380,330));x=(n%4)*400+(380-im.width)//2;y=row*1200+50+(n//4)*380+(330-im.height)//2;out.paste(im,(x,y));d.text(((n%4)*400+6,row*1200+50+(n//4)*380+335),name,font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',17),fill='#333333')
out.save('work/topic_audit.png')
