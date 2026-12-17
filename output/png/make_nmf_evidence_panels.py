from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageOps
import zipfile,io
P=Path(str(PROJECT_ROOT / 'output/png/nmf_meme_evidence'));Z=zipfile.ZipFile(str(DATASET_ZIP))
F='/System/Library/Fonts/Supplemental/Arial.ttf';titlefont=ImageFont.truetype(F,43);labelfont=ImageFont.truetype(F,28);small=ImageFont.truetype(F,22)
groups=[
 ('Proofs and theorems',[('math_meme_4760.jpg','Short proof vs. long lemmas'),('math_meme_5868.jpg','Proof left as an exercise')]),
 ('Sets and topology',[('math_meme_2798.jpg','Open vs. closed set'),('math_meme_4122.jpg','Set membership as a character')]),
 ('Functions and continuity',[('math_meme_5703.jpg','Continuous, not differentiable'),('math_meme_5753.jpg','Inverse function as an age joke')]),
 ('Numbers and sums',[('math_meme_8366.jpg','Graham’s number, then “Bob’s number”'),('math_meme_8372.jpg','Do numbers have an end?'),('math_meme_5836.jpg','Positive integers, negative sum')])]
for num,(title,items) in enumerate(groups,1):
 W=1800;H=800;pad=38;top=110;gap=25;n=len(items);cw=(W-2*pad-gap*(n-1))//n
 out=Image.new('RGB',(W,H),'#f5f7fa');d=ImageDraw.Draw(out);d.text((pad,25),title,font=titlefont,fill='#102238')
 for i,(name,label) in enumerate(items):
  x=pad+i*(cw+gap);im=Image.open(io.BytesIO(Z.read(name))).convert('RGB');im.thumbnail((cw-20,555),Image.Resampling.LANCZOS)
  ox=x+(cw-im.width)//2;oy=top+(555-im.height)//2;out.paste(im,(ox,oy))
  d.text((x,685),label,font=labelfont,fill='#102238');d.text((x,730),name,font=small,fill='#54616c')
 out.save(P/f'{num:02d}_{title.lower().replace(" ","_")}.png')
