from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw, ImageFont
import zipfile,io
Z=zipfile.ZipFile(str(DATASET_ZIP))
P=Path(str(PROJECT_ROOT / 'output/png/nmf_meme_evidence'));P.mkdir(exist_ok=True)
items=[('Proofs and theorems','math_meme_4760.jpg'),('Proofs and theorems','math_meme_5868.jpg'),('Sets and topology','math_meme_2798.jpg'),('Sets and topology','math_meme_4122.jpg'),('Functions and continuity','math_meme_5703.jpg'),('Functions and continuity','math_meme_5753.jpg'),('Numbers and sums','math_meme_8366.jpg'),('Numbers and sums','math_meme_5836.jpg'),('Numbers and sums','math_meme_6182.jpg')]
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',24)
for cat,name in items:
 b=Z.read(name);(P/name).write_bytes(b)
w,h=1440,1900; sheet=Image.new('RGB',(w,h),'#f4f7fa');d=ImageDraw.Draw(sheet)
for n,(cat,name) in enumerate(items):
 col=n%3;row=n//3;x=col*480;y=row*620
 im=Image.open(io.BytesIO(Z.read(name))).convert('RGB');im.thumbnail((440,510))
 sheet.paste(im,(x+20+(440-im.width)//2,y+50+(510-im.height)//2))
 d.text((x+20,y+8),cat,font=font,fill='#14283f')
 d.text((x+20,y+570),name,font=font,fill='#14283f')
sheet.save(P/'review_sheet.png')
