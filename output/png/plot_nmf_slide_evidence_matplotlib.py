from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))





import io, json, os, zipfile
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.sparse import diags
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT=Path(str(PROJECT_ROOT))
OUT=ROOT/'output/png/nmf_matplotlib_evidence'; OUT.mkdir(parents=True,exist_ok=True)
SRC=Path(str(PROJECT_ROOT))
J=json.loads((ROOT/'output/png/main_410_k2_to_k12.json').read_text())
R={r['k']:r for r in J['runs'] if r['variant']=='math_3x'}
os.chdir(SRC)
g={};exec((SRC/'work/run_math_segment.py').read_text().split('results=[]')[0],g)
files,docs,subject,noise=g['files'],g['docs'],g['subject'],g['noise']
tf=TfidfVectorizer(token_pattern=r'(?u)\b[a-z_]{3,}\b',min_df=3,max_df=.5,max_features=3000,sublinear_tf=True)
X=tf.fit_transform(docs);terms=tf.get_feature_names_out()
X=normalize(X@diags([3 if t in subject or '_' in t else .35 if t in noise else 1 for t in terms]))
models={};assign={}
for k in [2,4,12]:
 m=NMF(n_components=k,init='nndsvda',random_state=42,max_iter=800).fit(X)
 models[k]=m;assign[k]=m.transform(X).argmax(axis=1)
 assert [int((assign[k]==j).sum()) for j in range(k)]==[t['size'] for t in R[k]['topics']]

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
navy='#19314a';blue='#2877a5';teal='#16836f';orange='#d97839';gray='#687787'

def save(fig,name):
 fig.savefig(OUT/name,dpi=180,bbox_inches='tight',pad_inches=.18);plt.close(fig)


m=models[4];fig,axes=plt.subplots(2,2,figsize=(14,8),layout='constrained')
labels=['Proofs and theorems','Sets and topology','Functions and continuity','Numbers and sums']
for j,ax in enumerate(axes.flat):
 ids=np.argsort(m.components_[j])[-8:][::-1]
 vals=m.components_[j,ids];names=[terms[i].replace('_',' ') for i in ids]
 ax.barh(names[::-1],vals[::-1],color=[blue,teal,orange,'#785daa'][j]);ax.set_title(f'Topic {j}: {labels[j]} ({R[4]["topics"][j]["size"]} images)',fontweight='bold',loc='left')
 ax.set_xlabel('NMF term weight');ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('NMF k=4 | words driving each topic',fontsize=21,fontweight='bold');save(fig,'01_k4_topic_word_weights.png')


m=models[2];fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
for j,ax in enumerate(axes):
 ids=np.argsort(m.components_[j])[-8:][::-1]
 ax.barh([terms[i].replace('_',' ') for i in ids][::-1],m.components_[j,ids][::-1],color=blue if j==0 else teal)
 ax.set_title(f'Topic {j}: {R[2]["topics"][j]["size"]} images',fontweight='bold');ax.set_xlabel('NMF term weight');ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('NMF k=2 | proofs versus broad mixed math language',fontsize=20,fontweight='bold');save(fig,'02_k2_actual_topic_weights.png')


ks=np.arange(2,13);fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
for ax,key,title,col in [(axes[0],'reconstruction_error','NMF reconstruction error ↓',blue),(axes[1],'nmf_lsa_ami','Agreement with LSA + K-means (AMI) ↑',teal)]:
 vals=[R[int(k)][key] for k in ks];ax.plot(ks,vals,'-o',color=col,lw=2.5,markersize=5)
 ax.scatter([2,4,12],[R[k][key] for k in [2,4,12]],s=100,color=orange,zorder=3)
 for k in [2,4,12]:
  offset={2:(15,-15),4:(0,-22),12:(-35,12)}[k]
  ax.annotate(f'k={k}: {R[k][key]:.3f}',(k,R[k][key]),xytext=offset,textcoords='offset points',ha='center',fontsize=10)
 ax.set_xticks(ks);ax.set_xlabel('Number of topics (k)');ax.set_title(title,fontweight='bold');ax.grid(alpha=.2)
fig.suptitle('Model diagnostics | 410 OCR texts, math-weighted NMF',fontsize=20,fontweight='bold');save(fig,'03_model_characteristics.png')


fig,ax=plt.subplots(figsize=(12,5),layout='constrained')
vals=[R[int(k)]['mean_npmi'] for k in ks]
ax.plot(ks,vals,'-o',color=blue,lw=2.5,markersize=6)
for k in [2,4,12]:
 v=R[k]['mean_npmi'];ax.scatter(k,v,s=130,color=orange,zorder=4)
 ax.annotate(f'k={k}: {v:.3f}',(k,v),xytext=(0,15 if k!=2 else -25),textcoords='offset points',ha='center',fontsize=12,fontweight='bold')
ax.set_xticks(ks);ax.set_xlabel('Number of topics (k)');ax.set_ylabel('Mean NPMI (higher is better)');ax.set_title('NMF topic coherence | math-weighted setting',fontsize=20,fontweight='bold');ax.grid(alpha=.2)
save(fig,'04_topic_quality_npmi.png')


Z=zipfile.ZipFile(str(DATASET_ZIP))
examples=[
 ('k=4: proof joke',4,0,'math_meme_4760.jpg'),('k=4: open/closed set',4,1,'math_meme_2798.jpg'),('k=4: continuity joke',4,2,'math_meme_5703.jpg'),('k=4: surprising sum',4,3,'math_meme_5836.jpg'),
 ('k=12: proof topic',12,0,'math_meme_5868.jpg'),('k=12: theorem article',12,4,'math_meme_7686.jpg'),('k=12: function graphs',12,2,'math_meme_8828.jpg'),('k=12: point worksheet',12,11,'math_meme_2671.jpg')]
fig,axes=plt.subplots(2,4,figsize=(16,8),layout='constrained')
for ax,(label,k,topic,name) in zip(axes.flat,examples):
 assert assign[k][files.index(name)]==topic,(k,topic,name)
 raw=Image.open(io.BytesIO(Z.read(name))).convert('RGB')
 raw.thumbnail((560,380),Image.Resampling.LANCZOS)
 canvas=Image.new('RGB',(600,400),'white')
 canvas.paste(raw,((600-raw.width)//2,(400-raw.height)//2))
 ax.imshow(canvas);ax.axis('off');ax.set_title(label,fontsize=12,fontweight='bold');ax.text(.5,-.04,name,transform=ax.transAxes,ha='center',va='top',fontsize=9,color=gray)
fig.suptitle('Human reading of assigned images | selected examples, not a scored audit',fontsize=19,fontweight='bold');save(fig,'05_human_review_examples.png')


fig,ax=plt.subplots(figsize=(11,6),layout='constrained')
for k in ks:
 x=R[int(k)]['reconstruction_error'];y=R[int(k)]['mean_npmi'];c=orange if k==4 else teal if k==2 else blue
 ax.scatter(x,y,s=170 if k in [2,4,12] else 70,color=c,zorder=3)
 ax.annotate(str(k),(x,y),xytext=(8,7),textcoords='offset points',fontsize=12 if k in [2,4,12] else 9,fontweight='bold' if k in [2,4,12] else 'normal')
ax.set_xlabel('NMF reconstruction error (lower is better)');ax.set_ylabel('Mean NPMI (higher is better)');ax.set_title('Topic-count tradeoff | each point is k',fontsize=20,fontweight='bold');ax.grid(alpha=.2)
save(fig,'06_final_choice_tradeoff.png')
print('\n'.join(str(p) for p in sorted(OUT.glob('*.png'))))
