from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json,re,io,zipfile,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
exec(open('work/compare_vectorizers.py').read().split('for k in [5,10,15,20]:')[0])
m=KMeans(n_clusters=10,n_init=10,random_state=42,max_iter=300).fit(X)
cluster=2;idx=np.where(m.labels_==cluster)[0];score=np.asarray(X[idx]@m.cluster_centers_[cluster]).ravel();best=idx[np.argsort(score)[-4:][::-1]]
print('trig',len(idx),[(files[i],round(score[list(idx).index(i)],3)) for i in best])
z=zipfile.ZipFile(str(DATASET_ZIP))
out=Path('outputs');out.mkdir(exist_ok=True)
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',28)
im=Image.new('RGB',(1200,650),'white');d=ImageDraw.Draw(im)
d.text((30,20),'Pix2Text + math-aware K-means: trigonometry candidate',font=font,fill='black')
d.text((30,58),'13 of 482 OCR-readable memes in this pilot group',font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',22),fill='black')
for j,i in enumerate(best):
 src=Image.open(io.BytesIO(z.read(files[i]))).convert('RGB');src.thumbnail((560,255));x=20+(j%2)*600+(560-src.width)//2;y=90+(j//2)*280+(255-src.height)//2;im.paste(src,(x,y));d.text((25+(j%2)*600,350+(j//2)*280),files[i],font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18),fill='black')
im.save(out/'pix2text_trig_cluster.png')

runs=json.load(open('work/plan_analysis/model_results_450.json'))
ks=[r['k'] for r in runs if r['model']=='kmeans'];ss=[r['silhouette'] for r in runs if r['model']=='kmeans']
im=Image.new('RGB',(1000,540),'white');d=ImageDraw.Draw(im);d.text((40,25),'K-means separation remains weak',font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',38),fill='black')
d.text((40,80),'Silhouette on 450 Pix2Text memes; higher is better',font=font,fill='black')
for j,(k,s) in enumerate(zip(ks,ss)):
 y=150+j*88;d.text((45,y),f'k = {k}',font=font,fill='black');w=int(s/.03*600);d.rectangle((220,y,220+w,y+40),fill='#222222');d.text((240+w,y),f'{s:.3f}',font=font,fill='black')
im.save(out/'pix2text_kmeans_scores.png')
