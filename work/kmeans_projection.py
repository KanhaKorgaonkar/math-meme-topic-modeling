from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json,zipfile,io
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from pathlib import Path
s=open('work/run_plan_models.py').read().split('results=[]')[0].replace("ROOT=Path('work/plan_analysis')","ROOT=Path('outputs')")
g={};exec(s,g)
X,files=g['X'],g['files'];km=KMeans(n_clusters=5,random_state=42,n_init=10,max_iter=300).fit(X)
svd=TruncatedSVD(n_components=2,random_state=42);Y=svd.fit_transform(X);C=svd.transform(km.cluster_centers_)
res=json.load(open('outputs/model_results_450.json'));r=next(x for x in res if x['model']=='kmeans' and x['k']==5)
colors=['#2474a6','#c05a28','#2e8b57','#8f59a6','#c0961d']
fig=plt.figure(figsize=(17,9.5),facecolor='white');gs=fig.add_gridspec(1,2,width_ratios=[1.35,1],wspace=.13)
ax=fig.add_subplot(gs[0,0])
for j in range(5):
 pts=Y[km.labels_==j];cx,cy=C[j];ax.scatter(pts[:,0],pts[:,1],s=34,alpha=.7,c=colors[j],edgecolors='none',label=f'Group {j+1} (n={len(pts)})')
 radius=float(np.quantile(np.linalg.norm(pts-C[j],axis=1),.60));ax.add_patch(Circle((cx,cy),radius,fill=False,ls='--',lw=2,ec=colors[j],alpha=.9))
 ax.scatter([cx],[cy],s=230,c=[colors[j]],marker='X',edgecolors='black',linewidths=.8,zorder=6)
 ax.annotate(str(j+1),(cx,cy),xytext=(8,7),textcoords='offset points',fontsize=14,fontweight='bold')
ax.set_title('K-means projection with centroids',fontsize=23,pad=18)
ax.set_xlabel('SVD component 1',fontsize=15);ax.set_ylabel('SVD component 2',fontsize=15)
ax.tick_params(labelsize=12);ax.grid(alpha=.18);ax.legend(loc='upper left',fontsize=12,framealpha=.95)
ax.text(.01,-.16,'Dashed circles enclose ~60% of each projected group; they are not model boundaries.\nThese two axes show only 9.4% of feature variation; K-means used the full vectors.',transform=ax.transAxes,fontsize=12,color='#444444',va='top')

z=zipfile.ZipFile(str(DATASET_ZIP));sg=gs[0,1].subgridspec(5,2,width_ratios=[.43,.57],hspace=.16,wspace=.08)
choices=['math_meme_2677.jpg','math_meme_2889.jpg','math_meme_2047.jpg','math_meme_2864.jpg','math_meme_1280.jpg']
for j,t in enumerate(r['topics']):
 a=fig.add_subplot(sg[j,0]);a.axis('off');a.text(0,0.76,f'GROUP {j+1}',fontsize=17,fontweight='bold',color=colors[j],transform=a.transAxes)
 a.text(0,.45,f"{t['size']} memes",fontsize=14,transform=a.transAxes)
 a.text(0,.15,'representative',fontsize=11,color='#555555',transform=a.transAxes)
 b=fig.add_subplot(sg[j,1]);b.axis('off');raw=z.read(choices[j]);im=Image.open(io.BytesIO(raw)).convert('RGB');b.imshow(im)
fig.savefig('outputs/kmeans_scatter_centroids_memes.png',dpi=170,bbox_inches='tight')
print('explained variance',svd.explained_variance_ratio_.tolist(),'sum',svd.explained_variance_ratio_.sum())
