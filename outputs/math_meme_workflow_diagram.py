from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))

from pathlib import Path
from reportlab.pdfgen import canvas
OUT = Path(__file__).with_suffix('.pdf')
W,H=1224,792
c=canvas.Canvas(str(OUT),pagesize=(W,H))
c.setTitle('Math Meme Project Workflow')
c.setFillColorRGB(1,1,1)
c.rect(0,0,W,H,stroke=0,fill=1)
def box(x,y,w,h,heading,lines=()):
 c.setStrokeColorRGB(0,0,0);c.setFillColorRGB(1,1,1);c.setLineWidth(1.8)
 c.roundRect(x,y,w,h,8,stroke=1,fill=1)
 c.setFillColorRGB(0,0,0);c.setFont('Helvetica-Bold',15)
 c.drawCentredString(x+w/2,y+h-31,heading)
 c.setFont('Helvetica',12)
 for i,line in enumerate(lines):c.drawCentredString(x+w/2,y+h-54-18*i,line)
def arrow(x1,y1,x2,y2):
 import math
 c.setStrokeColorRGB(0,0,0);c.setFillColorRGB(0,0,0);c.setLineWidth(1.7)
 c.line(x1,y1,x2,y2);a=math.atan2(y2-y1,x2-x1);p=c.beginPath()
 p.moveTo(x2,y2);p.lineTo(x2-8*math.cos(a-.48),y2-8*math.sin(a-.48))
 p.lineTo(x2-8*math.cos(a+.48),y2-8*math.sin(a+.48));p.close()
 c.drawPath(p,stroke=0,fill=1)
top=[(35,'Problem',['Group by math content']),(274,'Dataset',['10,000 meme images']),(513,'Cleaning',['Check 2,000 memes','Remove unusable files']),(752,'OCR',['Pix2Text','Text and equations']),(991,'Preprocess',['Preserve math symbols','Identify templates'])]
for x,head,lines in top:box(x,635,198,105,head,lines)
for i in range(4):arrow(top[i][0]+198,687,top[i+1][0]-5,687)
box(35,452,310,115,'Vectorize',['Counts for LDA','TF-IDF for K-means and NMF'])
box(386,452,430,115,'Train four topic models',['K-means  |  LDA  |  NMF  |  BERTopic'])
box(857,452,332,115,'Reference labels',['Human reviews original memes','Math topic or unclear'])
c.line(1090,635,1090,590);c.line(1090,590,190,590);arrow(190,590,190,572)
arrow(345,510,381,510)
box(35,258,310,125,'Evaluate models',['Silhouette and WCSS','Coherence and reconstruction','Topic sizes and outliers'])
box(386,258,430,125,'Compare with math labels',['Same math across different templates','Different math within one template'])
box(857,258,332,125,'Iterate',['Adjust topic counts and settings','Explain parameter choices'])
c.line(601,452,601,415);c.line(601,415,190,415);arrow(190,415,190,388)
arrow(345,320,381,320);arrow(816,320,852,320)
c.line(1023,452,1023,401);c.line(1023,401,601,401);arrow(601,401,601,388)
box(35,65,540,120,'Project synthesis',['Shifman: content, form, stance','Judge insights about math and templates'])
box(614,65,575,120,'Visualize results',['Charts, topic maps, word clouds','Interactive notebook widgets'])
arrow(1023,258,1023,217);c.line(1023,217,305,217);arrow(305,217,305,190);arrow(575,125,609,125)
c.save();print(OUT)
