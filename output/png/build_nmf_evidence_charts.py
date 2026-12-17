from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,zipfile,io
P=Path(str(PROJECT_ROOT / 'output/png/nmf_claim_charts'));P.mkdir(exist_ok=True)
J=json.load(open(str(PROJECT_ROOT / 'output/png/main_410_k2_to_k12.json')))
R={r['k']:r for r in J['runs'] if r['variant']=='math_3x'}
F='/System/Library/Fonts/Supplemental/Arial.ttf'
def font(n,b=False): return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf' if b else F,n)
navy='#14283f';blue='#2877a5';teal='#087f6e';orange='#d77436';muted='#637180';grid='#dce3e8';bg='#f7f9fb'
def base(title,subtitle,W=1800,H=900):
 im=Image.new('RGB',(W,H),bg);d=ImageDraw.Draw(im);d.text((55,35),title,font=font(50,True),fill=navy);d.text((55,105),subtitle,font=font(25),fill=muted);return im,d
def box(d,xy,fill='white'):
 d.rounded_rectangle(xy,radius=18,fill=fill,outline=grid,width=2)

im,d=base('Four NMF language patterns','410 OCR texts | math-weighted TF-IDF | k=4')
labels=['Proofs and theorems','Sets and topology','Functions and continuity','Numbers and sums']
colors=[blue,teal,orange,'#7759a8']
for i,t in enumerate(R[4]['topics']):
 y=195+i*165;box(d,(55,y,1745,y+145))
 d.text((85,y+22),labels[i],font=font(31,True),fill=navy)
 d.text((85,y+70),', '.join(t['terms'][:6]),font=font(24),fill=muted)
 x0=1050;barw=int(530*t['size']/135);d.rounded_rectangle((x0,y+45,x0+barw,y+93),radius=10,fill=colors[i]);d.text((x0+barw+15,y+49),str(t['size'])+' images',font=font(25,True),fill=navy)
im.save(P/'01_language_patterns.png')

im,d=base('Model characteristics did not give one best k','Reconstruction error falls with k; agreement with LSA is highest at k=2')
for i,(metric,title,lo,hi,up) in enumerate([('reconstruction_error','NMF reconstruction error ↓',16.5,19.5,False),('nmf_lsa_ami','NMF–LSA agreement (AMI) ↑',.35,.75,True)]):
 x0=90+i*850; y0=220; x1=x0+755; y1=665;box(d,(x0-30,180,x1+30,740));d.text((x0,y0-20),title,font=font(29,True),fill=navy)
 for z in range(5):
  yy=y0+50+z*95;d.line((x0,yy,x1,yy),fill=grid,width=2)
 pts=[]
 for k in range(2,13):
  v=R[k][metric];x=x0+(k-2)*(x1-x0)/10;y=y1-(v-lo)/(hi-lo)*(y1-(y0+50));pts.append((x,y))
 d.line(pts,fill=blue if i==0 else teal,width=6,joint='curve')
 for k,(x,y) in zip(range(2,13),pts):
  c=orange if k==2 else (blue if i==0 else teal);d.ellipse((x-7,y-7,x+7,y+7),fill=c)
  d.text((x-10,680),str(k),font=font(18),fill=navy)
 d.text((x0+20,750),('k=2: 19.27; k=12: 16.82' if i==0 else 'k=2: 0.697 (highest in this sweep)'),font=font(23,True),fill=navy)
im.save(P/'02_model_characteristics.png')

im,d=base('What the NMF k=2 split actually showed','Top words and assigned images; the second topic remains broad')
for i,t in enumerate(R[2]['topics']):
 y=220+i*270;box(d,(70,y,1730,y+230))
 d.text((105,y+30),f'Topic {i}: {t["size"]} images',font=font(36,True),fill=blue if i==0 else teal)
 d.text((105,y+95),', '.join(t['terms'][:8]),font=font(30),fill=navy)
 d.text((105,y+160),'Proof / theorem language' if i==0 else 'Mixed sets, numbers, functions, and other math',font=font(25),fill=muted)
im.save(P/'03_k2_actual_split.png')

im,d=base('Topic quality peaks at k=4 for this weighted NMF run','Mean NPMI of each topic’s top-eight word pairs across the 410 OCR texts')
x0=130;x1=1670;y0=250;y1=690;lo=-.29;hi=-.15
for z in range(5):
 v=lo+(hi-lo)*z/4;y=y1-z*(y1-y0)/4;d.line((x0,y,x1,y),fill=grid,width=2);d.text((52,y-12),f'{v:.3f}',font=font(20),fill=muted)
pts=[]
for k in range(2,13):
 v=R[k]['mean_npmi'];x=x0+(k-2)*(x1-x0)/10;y=y1-(v-lo)/(hi-lo)*(y1-y0);pts.append((x,y))
d.line(pts,fill=blue,width=6,joint='curve')
for k,(x,y) in zip(range(2,13),pts):
 c=orange if k==4 else blue;d.ellipse((x-10,y-10,x+10,y+10),fill=c);d.text((x-12,720),str(k),font=font(23),fill=navy)
 if k in [2,4,12]:d.text((x-42,y-45),f'{R[k]["mean_npmi"]:.3f}',font=font(23,True),fill=c)
d.text((1230,785),'Higher = more coherent word pairs',font=font(25),fill=navy)
im.save(P/'04_topic_quality.png')

Z=zipfile.ZipFile(str(DATASET_ZIP))
im,d=base('Human reading: inspect the assigned images','Selected examples from model assignments; this was a qualitative check, not a scored audit',W=1800,H=1270)
rows=[('k=4: interpretable joke patterns',[('math_meme_4760.jpg','Proof length'),('math_meme_2798.jpg','Open / closed sets'),('math_meme_5703.jpg','Continuous ≠ differentiable'),('math_meme_5836.jpg','Surprising sum')]),('k=12: finer groups, with overlap and non-meme pages',[('math_meme_5868.jpg','Proof topic'),('math_meme_7686.jpg','Theorem topic: article'),('math_meme_8828.jpg','Function topic: graphs'),('math_meme_2671.jpg','Point topic: worksheet')])]
for row,(label,items) in enumerate(rows):
 y=175+row*535;d.text((60,y),label,font=font(32,True),fill=navy);y+=55
 for col,(name,cap) in enumerate(items):
  x=55+col*438;box(d,(x,y,x+412,y+438));raw=Image.open(io.BytesIO(Z.read(name))).convert('RGB');raw.thumbnail((390,340));im.paste(raw,(x+(412-raw.width)//2,y+12+(340-raw.height)//2));d.text((x+16,y+360),cap,font=font(23,True),fill=navy);d.text((x+16,y+398),name,font=font(18),fill=muted)
im.save(P/'05_human_reading.png')

im,d=base('Why I selected four topics','A three-way decision: model metrics, topic coherence, and reading the memes')
cols=[(70, 'k=2', 'Broad split', 'Highest NMF–LSA AMI: 0.697', 'Proofs vs. mixed math'),(640,'k=4','Final choice','Best NPMI: −0.170','Four readable joke patterns'),(1210,'k=12','More detail','Lowest error: 16.82','Overlap + non-meme pages')]
for x,k,short,m1,m2 in cols:
 box(d,(x,220,x+520,700), '#eaf5f1' if k=='k=4' else 'white');d.text((x+35,260),k,font=font(58,True),fill=teal if k=='k=4' else navy);d.text((x+35,360),short,font=font(34,True),fill=navy);d.text((x+35,455),m1,font=font(24),fill=muted);d.text((x+35,525),m2,font=font(24),fill=muted)
d.text((70,765),'Reconstruction error alone kept improving; the selected topic count balances all three checks.',font=font(26,True),fill=navy)
im.save(P/'06_final_decision.png')
