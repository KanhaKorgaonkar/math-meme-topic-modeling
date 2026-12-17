from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import concurrent.futures,io,json,random,re,subprocess,time,zipfile
from pathlib import Path
from PIL import Image,ImageOps,ImageEnhance
Z=str(DATASET_ZIP);OUT=Path('outputs/tesseract_ocr_2000.jsonl')
with zipfile.ZipFile(Z) as z:
 names=sorted(n for n in z.namelist() if re.fullmatch(r'math_meme_\d+\.jpg',n))
 selected=sorted(random.Random(42).sample(names,2000))
print('sample',len(selected),flush=True)
def do(name):
 try:
  with zipfile.ZipFile(Z) as z: b=z.read(name)
  im=ImageOps.exif_transpose(Image.open(io.BytesIO(b))).convert('RGB')
  if im.width<800:
   scale=800/im.width;im=im.resize((800,round(im.height*scale)))
  if im.width>2000:
   scale=2000/im.width;im=im.resize((2000,round(im.height*scale)))
  buf=io.BytesIO();im.save(buf,format='PNG')
  p=subprocess.run(['tesseract','stdin','stdout','--psm','11'],input=buf.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=30)
  return {'file':name,'status':'ok' if p.returncode==0 else 'error','ocr_raw':p.stdout.decode('utf8','replace')}
 except Exception as e:return {'file':name,'status':'error','error':repr(e)[:250]}
done={json.loads(x)['file'] for x in OUT.read_text().splitlines() if x.strip()} if OUT.exists() else set()
remaining=[n for n in selected if n not in done]
with OUT.open('a') as f,concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
 for i,row in enumerate(pool.map(do,remaining),1):
  f.write(json.dumps(row,ensure_ascii=False)+'\n')
  if i%50==0:f.flush();print('done',i,'of',len(remaining),flush=True)
print('complete',flush=True)
