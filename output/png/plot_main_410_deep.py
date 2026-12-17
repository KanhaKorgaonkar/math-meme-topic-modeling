from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json,matplotlib.pyplot as plt
from pathlib import Path
p=Path(str(PROJECT_ROOT / 'output/png'));j=json.load(open(p/'main_410_k2_to_k12.json'))
plt.rcParams.update({'font.size':13,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(2,2,figsize=(15,9),layout='constrained')
for v,col in [('baseline','#64748b'),('math_2x','#b84d34'),('math_3x','#157e64')]:
 r=[x for x in j['runs'] if x['variant']==v];ks=[x['k'] for x in r]
 for a,key in [(ax[0,0],'mean_npmi'),(ax[0,1],'reconstruction_error'),(ax[1,0],'lsa_silhouette'),(ax[1,1],'nmf_lsa_ami')]:a.plot(ks,[x[key] for x in r],'-o',label=v,color=col,markersize=4)
for a in ax.flat:a.set_xticks(range(2,13));a.set_xlabel('Topic count k');a.grid(alpha=.2)
ax[0,0].set_title('NMF mean NPMI ↑');ax[0,1].set_title('NMF reconstruction error ↓');ax[1,0].set_title('LSA + K-means cosine silhouette ↑');ax[1,1].set_title('NMF–LSA adjusted mutual information ↑');ax[0,0].legend(frameon=False)
fig.suptitle('Topic-count sweep on 410 math-rich meme OCR texts',fontsize=18,fontweight='bold');fig.savefig(p/'Main_410_NMF_LSA_k2_to_k12.png',dpi=180);plt.close(fig)

r=[x for x in j['runs'] if x['variant']=='math_3x' and x['k'] in [2,4,12]]
rows=[[str(x['k']),f'{x["mean_npmi"]:+.3f}',f'{x["reconstruction_error"]:.2f}',f'{x["lsa_silhouette"]:.3f}',f'{x["nmf_lsa_ami"]:.3f}',' / '.join(', '.join(t['terms'][:2]) for t in x['topics'][:4])] for x in r]
fig,ax=plt.subplots(figsize=(17,3.7));ax.axis('off');t=ax.table(cellText=rows,colLabels=['k','NMF NPMI ↑','NMF error ↓','LSA silhouette ↑','NMF–LSA AMI ↑','First topic-term pairs'],colWidths=[.04,.13,.13,.15,.16,.39],loc='center',cellLoc='left');t.auto_set_font_size(False);t.set_fontsize(12);t.scale(1,2.2)
for (i,jj),cell in t.get_celld().items():cell.set_edgecolor('#d4dce0');cell.set_facecolor('#102238' if i==0 else ('#eef4f5' if i%2 else 'white'));cell.get_text().set_color('white' if i==0 else '#102238')
fig.suptitle('Main-corpus comparison | math-weighted NMF + LSA',fontsize=17,fontweight='bold');fig.savefig(p/'Main_410_k2_k4_k12_comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)
