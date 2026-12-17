from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json,matplotlib.pyplot as plt
from pathlib import Path
p=Path(str(PROJECT_ROOT / 'output/png'));j=json.load(open(p/'m4_topic_sweep.json'))
plt.rcParams.update({'font.size':13,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,2,figsize=(15,5),layout='constrained')
for config,color,label in [('original','#2774a8','Original'),('short_text_math_emphasis','#b84d34','Short text + math emphasis')]:
 rs=[r for r in j['runs'] if r['config']==config];ks=[r['k'] for r in rs]
 ax[0].plot(ks,[r['nmf_npmi'] for r in rs],'-o',color=color,label=label);ax[1].plot(ks,[r['nmf_reconstruction'] for r in rs],'-o',color=color,label=label)
for a in ax:a.set_xticks(range(2,13));a.set_xlabel('NMF topic count (k)');a.grid(alpha=.2);a.legend(frameon=False)
ax[0].set_title('Topic quality: mean NPMI (higher is better)');ax[0].set_ylabel('NPMI');ax[1].set_title('Fit: reconstruction error (lower is better)');ax[1].set_ylabel('Reconstruction error')
fig.suptitle('Fresh NMF sweep on 346 usable Pix2Text OCR records',fontsize=17,fontweight='bold');fig.savefig(p/'NMF_fresh_k2_to_k12_experiment.png',dpi=180);plt.close(fig)
