from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import io,json,random,re,time,zipfile,contextlib,os,signal
from pathlib import Path
from PIL import Image,ImageOps
from pix2text import Pix2Text
zip_path=Path(str(DATASET_ZIP))
out=Path('work/plan_analysis/pix2text_ocr_sample.jsonl');out.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(zip_path) as z:
 names=sorted(n for n in z.namelist() if re.fullmatch(r'math_meme_\d+\.jpg',n))
 selected=sorted(random.Random(42).sample(names,2000))[:int(os.environ.get('PIX2TEXT_SAMPLE_SIZE','495'))]
 done={json.loads(s)['file'] for s in out.read_text().splitlines()} if out.exists() else set()
 print('Dataset',len(names),'sample',len(selected),'remaining',len(set(selected)-done),flush=True)
 if not set(selected)-done:raise SystemExit(0)
 model=Pix2Text.from_config(enable_table=False,device='cpu')
 with out.open('a') as f:
  for i,name in enumerate(selected,1):
   if name in done:continue
   t=time.time()
   signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('OCR exceeded 20 seconds')))
   signal.alarm(20)
   try:
    im=ImageOps.exif_transpose(Image.open(io.BytesIO(z.read(name)))).convert('RGB')
    with open(os.devnull,'w') as null,contextlib.redirect_stdout(null),contextlib.redirect_stderr(null):
     text=model.recognize(im,file_type='text_formula')
    row={'file':name,'status':'ok','ocr_raw':str(text),'seconds':round(time.time()-t,2)}
   except Exception as e:row={'file':name,'status':'error','error':repr(e)[:300]}
   signal.alarm(0)
   f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
   if i%100==0:print('processed',i,'of',len(selected),'free MB',round(os.statvfs('.').f_bavail*os.statvfs('.').f_frsize/1e6),flush=True)
print('done',flush=True)
