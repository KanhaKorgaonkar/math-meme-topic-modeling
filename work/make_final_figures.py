from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import io,zipfile,json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image,ImageOps,ImageDraw,ImageFont
from pathlib import Path
OUT=Path('outputs');Z=zipfile.ZipFile(str(DATASET_ZIP))

W,H=2400,1350;bg='#f8f9fc';ink='#14233b';muted='#53637a';accent=['#2c5597','#9a476f','#217a72','#b26826']
im=Image.new('RGB',(W,H),bg);d=ImageDraw.Draw(im);font='/System/Library/Fonts/Supplemental/Arial.ttf';bold='/System/Library/Fonts/Supplemental/Arial Bold.ttf'
F=lambda n,b=False:ImageFont.truetype(bold if b else font,n)
d.text((80,48),'NMF reveals four mathematical content themes',font=F(58,True),fill=ink)
d.text((82,123),'NMF topics among 410 math-rich memes; images show representative content',font=F(33),fill=muted)
cards=[('Proofs & theorems','74 memes','math_meme_8931.jpg','MSC: proof methods / subject-specific theorems'),('Sets & structures','125 memes','math_meme_4122.jpg','MSC: 03 / 18 / 20 / 54'),('Functions & analysis','135 memes','math_meme_5703.jpg','MSC: 26 / 28'),('Numbers & sums','76 memes','math_meme_5836.jpg','MSC: 11 / 40')]
for n,(name,count,file,msc) in enumerate(cards):
 x=76+(n%2)*1160;y=210+(n//2)*530;d.rounded_rectangle((x,y,x+1105,y+485),radius=30,fill='white',outline='#dce3ec',width=3)
 d.rounded_rectangle((x+20,y+20,x+34,y+465),radius=7,fill=accent[n]);raw=Image.open(io.BytesIO(Z.read(file))).convert('RGB');raw.thumbnail((470,405));ix=x+70+(470-raw.width)//2;iy=y+42+(405-raw.height)//2;im.paste(raw,(ix,iy))
 tx=x+575;d.text((tx,y+70),name,font=F(45,True),fill=ink);d.text((tx,y+143),count,font=F(40,True),fill=accent[n]);d.text((tx,y+225),msc,font=F(26),fill=muted);d.text((tx,y+385),file.replace('.jpg',''),font=F(22),fill='#7d899b')
im.save(OUT/'math_topic_gallery.png')

mat=np.array([[66,1,7,0],[3,70,51,1],[4,2,129,0],[0,0,18,58]])
labels=['Proofs','Sets','Functions','Numbers']
plt.rcParams.update({'font.family':'DejaVu Sans'})
fig=plt.figure(figsize=(16,9),facecolor='white');ax=fig.add_axes([.17,.18,.53,.62]);heat=ax.imshow(mat,cmap='Blues',vmin=0,vmax=130)
ax.set_xticks(range(4),labels,fontsize=18);ax.set_yticks(range(4),labels,fontsize=18);ax.set_xlabel('LSA + K-means topic',fontsize=20,labelpad=20);ax.set_ylabel('NMF topic',fontsize=20,labelpad=18)
for i in range(4):
 for j in range(4):
  ax.text(j,i,str(mat[i,j]),ha='center',va='center',fontsize=25,fontweight='bold',color='white' if mat[i,j]>55 else '#122947')
for sp in ax.spines.values():sp.set_visible(False)
fig.text(.07,.91,'LSA clustering supports the topic structure',fontsize=31,fontweight='bold',color=ink)
fig.text(.07,.85,'Cross-model consistency check on 410 math-rich images',fontsize=18,color=muted)
fig.text(.75,.59,'323 / 410',fontsize=35,fontweight='bold',color='#215e9a');fig.text(.75,.52,'same matched topic',fontsize=17,color=muted)
fig.text(.75,.39,'AMI  0.576',fontsize=27,fontweight='bold',color=ink);fig.text(.75,.32,'chance-adjusted agreement',fontsize=16,color=muted)
fig.text(.07,.015,'Model agreement supports a shared structure; it is not a human accuracy score.',fontsize=15,color=muted)
fig.savefig(OUT/'model_agreement_heatmap.png',dpi=150,bbox_inches='tight',facecolor='white');plt.close(fig)

fig,axs=plt.subplots(1,2,figsize=(16,9),facecolor='white',gridspec_kw={'width_ratios':[1.15,1]});fig.subplots_adjust(left=.08,right=.95,top=.78,bottom=.17,wspace=.28)
ks=np.array([3,4,5,6,8]);ami=np.array([.436,.576,.486,.511,.547]);axs[0].plot(ks,ami,color='#255e9a',linewidth=4,marker='o',markersize=12);axs[0].scatter([4],[.576],s=260,color='#e18838',zorder=3);axs[0].set_xticks(ks);axs[0].set_ylim(0,.7);axs[0].set_xlabel('Number of topics (k)',fontsize=18);axs[0].set_ylabel('NMF–LSA adjusted mutual information',fontsize=17);axs[0].set_title('Why four topics?',fontsize=23,fontweight='bold',loc='left',pad=22);axs[0].grid(axis='y',alpha=.2);axs[0].annotate('Best agreement\nk = 4',xy=(4,.576),xytext=(4.7,.65),fontsize=17,color=ink,arrowprops={'arrowstyle':'->','color':ink,'lw':2})
models=['NMF*','LSA + cluster','LDA'];stab=[1.0,.696,.064];bars=axs[1].barh(models[::-1],stab[::-1],color=['#b35a5a','#308b86','#316fa9'][::-1],height=.62);axs[1].set_xlim(0,1.08);axs[1].set_xlabel('Mean AMI vs seed 42',fontsize=18);axs[1].set_title('Assignment stability across seeds',fontsize=23,fontweight='bold',loc='left',pad=22);axs[1].tick_params(axis='y',labelsize=17);axs[1].grid(axis='x',alpha=.2)
for bar,val in zip(bars,stab[::-1]):axs[1].text(val+.025,bar.get_y()+bar.get_height()/2,f'{val:.3f}',va='center',fontsize=17,fontweight='bold',color=ink)
for ax in axs:
 ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
fig.text(.07,.91,'Four topics balance agreement and interpretability',fontsize=31,fontweight='bold',color=ink)
fig.text(.07,.85,'Same 410 math-rich memes, five topic counts, five random seeds',fontsize=18,color=muted)
fig.text(.07,.07,'*NMF uses deterministic NNDSVD initialization, so its seed stability is expected. LDA assignments change sharply.',fontsize=15,color=muted)
fig.savefig(OUT/'model_selection_stability.png',dpi=150,bbox_inches='tight',facecolor='white');plt.close(fig)
print('created figures')
