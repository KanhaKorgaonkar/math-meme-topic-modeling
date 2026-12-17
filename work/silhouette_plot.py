from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples,silhouette_score
s=open('work/run_plan_models.py').read().split('results=[]')[0].replace("ROOT=Path('work/plan_analysis')","ROOT=Path('outputs')")
g={};exec(s,g)
X=g['X'];km=KMeans(n_clusters=5,random_state=42,n_init=10,max_iter=300).fit(X)
vals=silhouette_samples(X,km.labels_);overall=float(vals.mean())
colors=['#2474a6','#c05a28','#2e8b57','#8f59a6','#c0961d']
fig,ax=plt.subplots(figsize=(13.5,8),facecolor='white')
y_lower=12
for i in range(5):
 v=np.sort(vals[km.labels_==i]);n=len(v);y_upper=y_lower+n
 ax.fill_betweenx(np.arange(y_lower,y_upper),0,v,facecolor=colors[i],edgecolor=colors[i],alpha=.82)
 ax.text(-.082,y_lower+n/2,f'Group {i+1}\n{n} memes',va='center',ha='right',fontsize=13,fontweight='bold')
 y_lower=y_upper+15
ax.axvline(overall,color='#111111',ls='--',lw=2,label=f'Overall mean = {overall:.3f}')
ax.axvline(0,color='#777777',lw=1)
ax.set_xlim(-.10,.27);ax.set_ylim(0,y_lower+5);ax.set_yticks([])
ax.set_xlabel('Silhouette score for each meme',fontsize=16)
ax.set_title('K-means silhouette plot (k = 5, n = 450)',fontsize=24,pad=18)
ax.legend(loc='upper right',fontsize=13)
ax.grid(axis='x',alpha=.2)
ax.text(.01,-.14,'Negative scores mean a meme is closer to another cluster.\nGroup 3 separates best; Group 1 has many negative scores.',transform=ax.transAxes,fontsize=12,color='#444444',va='top')
fig.subplots_adjust(left=.19,right=.97,bottom=.20,top=.90)
fig.savefig('outputs/kmeans_silhouette_plot.png',dpi=180)
print('mean',overall,'min',vals.min(),'max',vals.max())
