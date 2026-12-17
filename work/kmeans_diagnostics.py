from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json,io,zipfile,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples
s=open('work/run_plan_models.py').read().split('results=[]')[0].replace("ROOT=Path('work/plan_analysis')","ROOT=Path('outputs')")
g={};exec(s,g)
X,files,tfv=g['X'],g['files'],g['tfv'];terms=tfv.get_feature_names_out()
km=KMeans(n_clusters=5,random_state=42,n_init=10,max_iter=300).fit(X)
v=silhouette_samples(X,km.labels_)
res=[]
for j in range(5):
 idx=np.where(km.labels_==j)[0];hi=idx[np.argmax(v[idx])];lo=idx[np.argmin(v[idx])]
 res.append({'cluster':j+1,'n':len(idx),'mean_silhouette':float(v[idx].mean()),'negative_fraction':float((v[idx]<0).mean()),'best_file':files[hi],'best_score':float(v[hi]),'worst_file':files[lo],'worst_score':float(v[lo]),'top_features':terms[km.cluster_centers_[j].argsort()[-8:][::-1]].tolist()})
Path('outputs/kmeans_cluster_diagnostics.json').write_text(json.dumps(res,indent=2))
font='/System/Library/Fonts/Supplemental/Arial.ttf';ft=ImageFont.truetype(font,30);fs=ImageFont.truetype(font,22);fb=ImageFont.truetype(font,42)
W,H=1500,700;im=Image.new('RGB',(W,H),'white');d=ImageDraw.Draw(im)
d.text((45,25),'Cluster separation varies by group',font=fb,fill='black')
d.text((45,85),'Mean silhouette by K-means cluster (k = 5, n = 450)',font=fs,fill='#333333')
for i,r in enumerate(res):
 y=155+i*100;d.text((50,y),f"Group {r['cluster']}  ({r['n']} memes)",font=ft,fill='black');x0=430;d.line((x0,y+27,1100,y+27),fill='#cccccc',width=2);d.line((x0+100,y-2,x0+100,y+57),fill='#999999',width=2)
 val=r['mean_silhouette'];x=x0+100+int(val*4200)
 if val>=0:d.rectangle((x0+100,y+10,x,y+45),fill='#222222')
 else:d.rectangle((x,y+10,x0+100,y+45),fill='#777777')
 d.text((1120,y),f"{val:+.3f}",font=ft,fill='black')
d.text((50,660),'Group 3 separates best, but its OCR features reflect LaTeX layout.',font=fs,fill='#555555')
im.save('outputs/kmeans_cluster_silhouette.png')
z=zipfile.ZipFile(str(DATASET_ZIP))
W,H=1500,5*450+90;im=Image.new('RGB',(W,H),'white');d=ImageDraw.Draw(im);d.text((40,20),'Best and worst examples within each cluster',font=fb,fill='black')
for i,r in enumerate(res):
 y=90+i*450;d.line((35,y,W-35,y),fill='#bbbbbb',width=2)
 d.text((40,y+12),f"Group {r['cluster']} | mean {r['mean_silhouette']:+.3f}",font=ft,fill='black')
 for col,key in enumerate(['best','worst']):
  name=r[key+'_file'];src=Image.open(io.BytesIO(z.read(name))).convert('RGB');src.thumbnail((570,330))
  x=270+col*610+(570-src.width)//2;yy=y+70+(330-src.height)//2;im.paste(src,(x,yy))
  d.text((280+col*610,y+405),f"{key}: {r[key+'_score']:+.3f} | {name}",font=fs,fill='#333333')
im.save('outputs/kmeans_best_worst_examples.png')
print(json.dumps(res,indent=2))
