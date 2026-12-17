from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json, zipfile, io
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont
P=Path(str(PROJECT_ROOT / 'output/png'))
J=json.load(open(str(PROJECT_ROOT / 'outputs/math_segment_results.json')))
def runs(model,variant):return sorted([r for r in J['runs'] if r['model']==model and r['variant']==variant],key=lambda r:r['k'])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
for model,variant,metric,label,filename in [('LDA','baseline','heldout_perplexity','Held-out perplexity ↓','LDA_topic_count_metrics.png'),('NMF','math_3x','reconstruction_error','Reconstruction error ↓','NMF_topic_count_metrics.png')]:
 rs=runs(model,variant);ks=[r['k'] for r in rs];npmi=[r['mean_npmi'] for r in rs];other=[r['metric'][metric] for r in rs]
 fig,ax=plt.subplots(1,2,figsize=(14,5.2),layout='constrained')
 colors=['#157e64' if k==(3 if model=='LDA' else 4) else '#2774a8' for k in ks]
 ax[0].bar([str(k) for k in ks],npmi,color=colors);ax[0].axhline(0,color='#888',lw=.8);ax[0].set_title('Mean topic NPMI ↑');ax[0].set_xlabel('Number of topics (k)');ax[0].set_ylabel('NPMI');ax[0].set_ylim(min(npmi)-.065,max(.08,max(npmi)+.02))
 for x,y in enumerate(npmi):ax[0].annotate(f'{y:+.3f}',(x,y),xytext=(0,6 if y>=0 else -15),textcoords='offset points',ha='center',fontsize=11)
 ax[1].plot(ks,other,marker='o',lw=3,color='#b84d34');ax[1].set_xticks(ks);ax[1].set_title(label);ax[1].set_xlabel('Number of topics (k)');ax[1].set_ylabel(label.split(' ↓')[0])
 for x,y in zip(ks,other):ax[1].annotate(f'{y:,.0f}' if model=='LDA' else f'{y:.2f}',(x,y),xytext=(0,8),textcoords='offset points',ha='center',fontsize=10)
 fig.suptitle(f'{model} topic-count diagnostics | 410 math-rich OCR texts',fontsize=18,fontweight='bold')
 fig.savefig(P/filename,dpi=180);plt.close(fig)

for model,variant,k,filename in [('LDA','baseline',3,'LDA_topic_terms_table.png'),('NMF','math_3x',4,'NMF_topic_terms_table.png')]:
 r=next(r for r in runs(model,variant) if r['k']==k);rows=[[f'Topic {t["id"]}',str(t['size']),', '.join(t['terms'][:8]),f'{t["npmi"]:+.3f}'] for t in r['topics']]
 fig,ax=plt.subplots(figsize=(16,2+len(rows)*.7));ax.axis('off');tab=ax.table(cellText=rows,colLabels=['Model topic','Assigned images','Top eight terms','Topic NPMI'],colWidths=[.11,.13,.63,.13],loc='center',cellLoc='left');tab.auto_set_font_size(False);tab.set_fontsize(12);tab.scale(1,2)
 for (row,col),cell in tab.get_celld().items():
  cell.set_edgecolor('#d3d9dd');cell.set_facecolor('#102238' if row==0 else ('#f0f5f6' if row%2 else 'white'))
  if row==0:cell.get_text().set_color('white');cell.get_text().set_weight('bold')
 fig.suptitle(f'{model} k={k} | topic terms and assigned-image counts',fontsize=18,fontweight='bold');fig.savefig(P/filename,dpi=180,bbox_inches='tight',pad_inches=.15);plt.close(fig)

z=zipfile.ZipFile(str(DATASET_ZIP));font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',22);small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',17)
for model,variant,k,filename in [('LDA','baseline',3,'LDA_representative_images.png'),('NMF','math_3x',4,'NMF_representative_images.png')]:
 r=next(r for r in runs(model,variant) if r['k']==k);o=Image.new('RGB',(1500,410*len(r['topics'])),'white');d=ImageDraw.Draw(o)
 for row,t in enumerate(r['topics']):
  y=row*410;d.text((15,y+4),f'{model} topic {t["id"]} | top terms: '+', '.join(t['terms'][:5]),font=font,fill='#102238')
  for col,name in enumerate(t['reps'][:3]):
   im=Image.open(io.BytesIO(z.read(name))).convert('RGB');im.thumbnail((475,330));x=col*500+(475-im.width)//2;o.paste(im,(x,y+37+(330-im.height)//2));d.text((col*500+8,y+375),name,font=small,fill='#333')
 o.save(P/filename)
