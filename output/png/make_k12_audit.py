from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json,zipfile,io
from PIL import Image,ImageDraw,ImageFont
j=json.load(open(str(PROJECT_ROOT / 'output/png/m4_topic_sweep.json')))
r=next(x for x in j['runs'] if x['config']=='original' and x['k']==12)
z=zipfile.ZipFile(str(DATASET_ZIP));font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',21);small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',16)
o=Image.new('RGB',(1600,390*12),'white');d=ImageDraw.Draw(o)
for i,t in enumerate(r['topics']):
 y=i*390;d.text((10,y+3),f'Topic {i}  n={t["size"]}  NPMI={t["npmi"]:+.2f}  '+', '.join(t['terms'][:5]),font=font,fill='#111')
 for a,name in enumerate(t['reps'][:3]):
  im=Image.open(io.BytesIO(z.read(name))).convert('RGB');im.thumbnail((505,330));x=a*530+(505-im.width)//2;o.paste(im,(x,y+35+(330-im.height)//2));d.text((a*530+8,y+367),name,font=small,fill='#333')
o.save(str(PROJECT_ROOT / 'output/png/NMF_k12_human_review.png'))
