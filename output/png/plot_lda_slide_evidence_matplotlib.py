from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))

import io,json,os,zipfile
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
ROOT=Path(str(PROJECT_ROOT));OUT=ROOT/'output/png/lda_matplotlib_evidence';OUT.mkdir(exist_ok=True)
SRC=Path(str(PROJECT_ROOT));J=json.loads((ROOT/'output/png/lda_baseline_k2_to_k12.json').read_text());R={r['k']:r for r in J['runs']}
os.chdir(SRC);g={};exec((SRC/'work/run_math_segment.py').read_text().split('results=[]')[0],g)
files,docs=g['files'],g['docs'];tf=TfidfVectorizer(token_pattern=r'(?u)\b[a-z_]{3,}\b',min_df=3,max_df=.5,max_features=3000,sublinear_tf=True);tf.fit(docs);terms=tf.get_feature_names_out();C=CountVectorizer(vocabulary=terms,token_pattern=r'(?u)\b[a-z_]{3,}\b',binary=True).fit_transform(docs)
models={};assign={}
for k in [2,3,12]:
 m=LatentDirichletAllocation(n_components=k,random_state=42,max_iter=40,learning_method='batch').fit(C);models[k]=m;assign[k]=m.transform(C).argmax(axis=1)
 assert [int((assign[k]==j).sum()) for j in range(k)]==[t['size'] for t in R[k]['topics']]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
blue='#2877a5';teal='#16836f';orange='#d97839';gray='#687787'
def save(fig,name):fig.savefig(OUT/name,dpi=180,bbox_inches='tight',pad_inches=.18);plt.close(fig)

m=models[3];fig,axes=plt.subplots(1,3,figsize=(16,5),layout='constrained')
labels=['Proof / theorem language','Groups / topology / sets','Mixed set / function / integral']
for j,ax in enumerate(axes):
 probs=m.components_[j]/m.components_[j].sum();ids=np.argsort(probs)[-8:][::-1]
 ax.barh([terms[i].replace('_',' ') for i in ids][::-1],probs[ids][::-1],color=[blue,teal,orange][j]);ax.set_title(f'Topic {j}: {labels[j]}\n{R[3]["topics"][j]["size"]} images',fontweight='bold');ax.set_xlabel('Word probability within topic');ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('Baseline LDA k=3 | top topic words',fontsize=20,fontweight='bold');save(fig,'01_k3_topic_word_probabilities.png')

m=models[2];fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
for j,ax in enumerate(axes):
 probs=m.components_[j]/m.components_[j].sum();ids=np.argsort(probs)[-8:][::-1]
 ax.barh([terms[i].replace('_',' ') for i in ids][::-1],probs[ids][::-1],color=blue if j==0 else teal);ax.set_title(f'Topic {j}: {R[2]["topics"][j]["size"]} images',fontweight='bold');ax.set_xlabel('Word probability within topic');ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('Baseline LDA k=2 | proof language versus mixed structures',fontsize=20,fontweight='bold');save(fig,'02_k2_actual_topic_words.png')

ks=np.arange(2,13);fig,ax=plt.subplots(figsize=(12,5),layout='constrained');vals=[R[int(k)]['heldout_perplexity'] for k in ks]
ax.plot(ks,vals,'-o',color=blue,lw=2.5,markersize=6)
for k in [2,3,12]:
 v=R[k]['heldout_perplexity'];ax.scatter(k,v,s=130,color=orange,zorder=3);ax.annotate(f'k={k}: {v:,.0f}',(k,v),xytext={2:(10,12),3:(10,-22),12:(-95,10)}[k],textcoords='offset points',fontsize=11,fontweight='bold')
ax.set_yscale('log');ax.set_xticks(ks);ax.set_xlabel('Number of topics (k)');ax.set_ylabel('Held-out perplexity, log scale (lower is better)');ax.set_title('LDA model fit | 20% held-out OCR texts',fontsize=20,fontweight='bold');ax.grid(alpha=.2);save(fig,'03_heldout_perplexity.png')

fig,ax=plt.subplots(figsize=(12,5),layout='constrained');vals=[R[int(k)]['mean_npmi'] for k in ks]
ax.plot(ks,vals,'-o',color=teal,lw=2.5,markersize=6)
for k in [2,3,12]:
 v=R[k]['mean_npmi'];ax.scatter(k,v,s=130,color=orange,zorder=3);ax.annotate(f'k={k}: {v:+.3f}',(k,v),xytext={2:(10,-24),3:(10,-24),12:(-100,10)}[k],textcoords='offset points',fontsize=11,fontweight='bold')
ax.set_xticks(ks);ax.set_xlabel('Number of topics (k)');ax.set_ylabel('Mean NPMI (higher is better)');ax.set_title('LDA topic coherence | top-eight word pairs',fontsize=20,fontweight='bold');ax.grid(alpha=.2);save(fig,'04_topic_quality_npmi.png')

Z=zipfile.ZipFile(str(DATASET_ZIP))
examples=[(3,'math_meme_4760.jpg','Proof joke'),(3,'math_meme_5753.jpg','Inverse-function joke'),(3,'math_meme_2798.jpg','Open/closed-set joke'),(12,'math_meme_9509.jpg','Textbook page'),(12,'math_meme_6343.jpg','Reference page'),(12,'math_meme_6397.jpg','Proof-method page')]
fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
for ax,(k,name,caption) in zip(axes.flat,examples):
 raw=Image.open(io.BytesIO(Z.read(name))).convert('RGB');raw.thumbnail((600,400),Image.Resampling.LANCZOS);canvas=Image.new('RGB',(640,420),'white');canvas.paste(raw,((640-raw.width)//2,(420-raw.height)//2))
 ax.imshow(canvas);ax.axis('off');ax.set_title(f'k={k}, assigned topic {assign[k][files.index(name)]}: {caption}',fontsize=12,fontweight='bold');ax.text(.5,-.03,name,transform=ax.transAxes,ha='center',va='top',fontsize=9,color=gray)
fig.suptitle('LDA image reading | selected assigned examples, not a scored human study',fontsize=18,fontweight='bold');save(fig,'05_human_review_examples.png')

fig,ax=plt.subplots(figsize=(11,6),layout='constrained')
for k in ks:
 x=R[int(k)]['heldout_perplexity'];y=R[int(k)]['mean_npmi'];c=orange if k==3 else teal if k==2 else blue
 ax.scatter(x,y,s=170 if k in [2,3,12] else 70,color=c,zorder=3);ax.annotate(str(k),(x,y),xytext=(8,7),textcoords='offset points',fontsize=12 if k in [2,3,12] else 9,fontweight='bold' if k in [2,3,12] else 'normal')
ax.set_xscale('log');ax.set_xlabel('Held-out perplexity, log scale (lower is better)');ax.set_ylabel('Mean NPMI (higher is better)');ax.set_title('LDA topic-count tradeoff | each point is k',fontsize=20,fontweight='bold');ax.grid(alpha=.2);save(fig,'06_final_choice_tradeoff.png')
print('\n'.join(str(p) for p in sorted(OUT.glob('*.png'))))
