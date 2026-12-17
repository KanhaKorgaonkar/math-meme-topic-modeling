from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import io,zipfile
from PIL import Image,ImageDraw,ImageFont
W,H=2400,1350;im=Image.new('RGB',(W,H),'#f8f9fc');d=ImageDraw.Draw(im);f='/System/Library/Fonts/Supplemental/Arial.ttf';b='/System/Library/Fonts/Supplemental/Arial Bold.ttf';F=lambda n,bold=False:ImageFont.truetype(b if bold else f,n)
d.text((80,55),'LDA flags memes that may mix math ideas',font=F(60,True),fill='#14233b');d.text((80,130),'Example: classical vs constructive mathematics, continuity, and category theory',font=F(34),fill='#53637a')
d.rounded_rectangle((75,220,1280,1170),radius=30,fill='white',outline='#dce3ec',width=3)
z=zipfile.ZipFile(str(DATASET_ZIP));raw=Image.open(io.BytesIO(z.read('math_meme_6259.jpg'))).convert('RGB');scale=min(1150/raw.width,820/raw.height);raw=raw.resize((int(raw.width*scale),int(raw.height*scale)));im.paste(raw,(100+(1150-raw.width)//2,260+(820-raw.height)//2));d.text((100,1110),'math_meme_6259',font=F(25),fill='#7d899b')
d.rounded_rectangle((1330,220,2325,1170),radius=30,fill='white',outline='#dce3ec',width=3);d.text((1395,280),'Four LDA topic weights',font=F(42,True),fill='#14233b')
vals=[.249,.384,.360,.007];colors=['#4d7faf','#95648c','#338b7d','#c2cad5']
for i,(v,c) in enumerate(zip(vals,colors)):
 y=390+i*155;d.text((1395,y),f'Topic {i+1}',font=F(36,True),fill='#14233b');d.rounded_rectangle((1395,y+58,2110,y+102),radius=20,fill='#e7edf3');d.rounded_rectangle((1395,y+58,1395+int(715*v),y+102),radius=20,fill=c);d.text((2140,y+55),f'{v:.1%}',font=F(32,True),fill='#14233b')
d.text((1395,1040),'149 / 410 have 2+ topic',font=F(32,True),fill='#275f99');d.text((1395,1085),'weights of at least 20%',font=F(28),fill='#53637a')
d.text((80,1230),'Exploratory candidates for image review. LDA topic assignments changed substantially across seeds.',font=F(28),fill='#53637a')
im.save('outputs/lda_topic_mixture_example.png')
