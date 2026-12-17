from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json,zipfile,io
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
ROOT=Path(str(PROJECT_ROOT));OUT=ROOT/'output/png/lda_human_audit';ratings=json.loads((OUT/'ratings.json').read_text())['ratings'];Z=zipfile.ZipFile(str(DATASET_ZIP))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
ks=[2,3,12];n=[sum(r[0]==k for r in ratings) for k in ks];joke=[sum(r[0]==k and r[4]=='yes' for r in ratings) for k in ks];fit=[sum(r[0]==k and r[5]=='yes' for r in ratings) for k in ks]
x=np.arange(3);w=.34;fig,ax=plt.subplots(figsize=(11,5),layout='constrained');a=ax.bar(x-w/2,np.array(joke)/n,w,label='Clear joke',color='#2877a5');b=ax.bar(x+w/2,np.array(fit)/n,w,label='Clear topic fit',color='#d97839')
for bars,counts in [(a,joke),(b,fit)]:
 for rect,c,nn in zip(bars,counts,n):ax.text(rect.get_x()+rect.get_width()/2,rect.get_height()+.02,f'{c}/{nn}',ha='center',fontweight='bold')
ax.set_xticks(x,[f'k={k}\n(n={nn} images)' for k,nn in zip(ks,n)]);ax.set_ylim(0,1);ax.set_ylabel('Share of images reviewed');ax.set_title('LDA human image review | one top and one random image per topic',fontsize=18,fontweight='bold');ax.legend(frameon=False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.savefig(OUT/'human_audit_scores_matplotlib.png',dpi=180,bbox_inches='tight');plt.close(fig)

items=[(0,'math_meme_4760.jpg','Proof length'),(0,'math_meme_5868.jpg','Proof left as exercise'),(1,'math_meme_9030.jpg','Topology vs set theory'),(1,'math_meme_5483.jpg','Cantor set theory'),(2,'math_meme_2798.jpg','Open / closed set'),(2,'math_meme_4105.jpg','Sandwich theorem'),(2,'math_meme_9843.jpg','Integration methods')]
fig,axes=plt.subplots(2,4,figsize=(16,8),layout='constrained')
for ax in axes.flat:ax.axis('off')
for ax,(topic,name,caption) in zip(axes.flat,items):
 raw=Image.open(io.BytesIO(Z.read(name))).convert('RGB');raw.thumbnail((540,360),Image.Resampling.LANCZOS);canvas=Image.new('RGB',(580,390),'white');canvas.paste(raw,((580-raw.width)//2,(390-raw.height)//2));ax.imshow(canvas);ax.set_title(f'Topic {topic}: {caption}',fontsize=11,fontweight='bold');ax.text(.5,-.03,name,transform=ax.transAxes,ha='center',fontsize=9,color='#687787')
fig.suptitle('Actual memes assigned by the baseline LDA k=3 model',fontsize=18,fontweight='bold');fig.savefig(OUT/'three_topic_meme_examples_matplotlib.png',dpi=180,bbox_inches='tight');plt.close(fig)
print(OUT/'human_audit_scores_matplotlib.png');print(OUT/'three_topic_meme_examples_matplotlib.png')
