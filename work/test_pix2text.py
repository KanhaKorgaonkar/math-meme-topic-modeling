from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
from pix2text import Pix2Text
from PIL import Image
import io,zipfile,time,json
p=Pix2Text.from_config(enable_table=False,device='cpu')
z=zipfile.ZipFile(str(DATASET_ZIP))
for name in ['math_meme_5948.jpg','math_meme_974.jpg','math_meme_5483.jpg','math_meme_8051.jpg']:
 t=time.time();im=Image.open(io.BytesIO(z.read(name))).convert('RGB')
 try:r=p.recognize(im,file_type='text_formula');print(json.dumps({'file':name,'seconds':round(time.time()-t,2),'type':type(r).__name__,'text':str(r)[:1000]},ensure_ascii=False),flush=True)
 except Exception as e:print(name,'ERROR',repr(e),flush=True)
