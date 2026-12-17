from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json,matplotlib.pyplot as plt
from pathlib import Path
p=Path(str(PROJECT_ROOT / 'output/png'));j=json.load(open(p/'main_410_k2_to_k12.json'));r=next(x for x in j['runs'] if x['variant']=='math_3x' and x['k']==12);ts=r['topics']
labels=[f'{t["topic"]:02d}  '+', '.join(t['terms'][:3]) for t in ts];sizes=[t['size'] for t in ts];coh=[t['npmi'] for t in ts];y=list(range(12))
fig,ax=plt.subplots(1,2,figsize=(18,8),gridspec_kw={'width_ratios':[1.15,1]},layout='constrained')
ax[0].barh(y,sizes,color='#2774a8');ax[0].set_yticks(y,labels);ax[0].invert_yaxis();ax[0].set_xlabel('Images assigned');ax[0].set_title('Topic sizes')
for i,v in enumerate(sizes):ax[0].text(v+.4,i,str(v),va='center',fontsize=11)
ax[0].set_xlim(0,max(sizes)+10)
ax[1].barh(y,coh,color=['#157e64' if v>=0 else '#b84d34' for v in coh]);ax[1].set_yticks(y,[f'Topic {i:02d}' for i in y]);ax[1].invert_yaxis();ax[1].axvline(0,color='#333',lw=.8);ax[1].set_xlabel('Topic NPMI (higher = better)');ax[1].set_title('Top-word co-occurrence quality');ax[1].set_xlim(min(coh)-.1,.17)
for i,v in enumerate(coh):ax[1].text(v+(.01 if v>=0 else -.01),i,f'{v:+.2f}',ha='left' if v>=0 else 'right',va='center',fontsize=10)
fig.suptitle('NMF with 12 topics | 410 math-rich OCR images',fontsize=20,fontweight='bold');fig.savefig(p/'NMF_k12_topic_sizes_and_quality.png',dpi=180);plt.close(fig)
