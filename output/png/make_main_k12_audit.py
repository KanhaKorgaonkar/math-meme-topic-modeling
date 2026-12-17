from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import json,zipfile,io
from PIL import Image,ImageDraw,ImageFont
j=json.load(open(str(PROJECT_ROOT / 'output/png/main_410_k2_to_k12.json')));r=next(x for x in j['runs'] if x['variant']=='math_3x' and x['k']==12)
z=zipfile.ZipFile(str(DATASET_ZIP));f=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',20);sf=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',16);o=Image.new('RGB',(1500,350*12),'white');d=ImageDraw.Draw(o)
for i,t in enumerate(r['topics']):
 y=i*350;d.text((8,y+3),f'Topic {i} n={t["size"]} NPMI={t["npmi"]:+.2f}: '+', '.join(t['terms'][:5]),font=f,fill='#111')
 for col,name in enumerate(t['reps'][:3]):
  im=Image.open(io.BytesIO(z.read(name))).convert('RGB');im.thumbnail((475,290));x=col*500+(475-im.width)//2;o.paste(im,(x,y+30+(290-im.height)//2));d.text((col*500+6,y+325),name,font=sf,fill='#333')
o.save(str(PROJECT_ROOT / 'output/png/Main_410_NMF_k12_representatives.png'))
for q in range(3):o.crop((0,q*1400,1500,(q+1)*1400)).save(f'/tmp/main_k12_part{q+1}.png')
