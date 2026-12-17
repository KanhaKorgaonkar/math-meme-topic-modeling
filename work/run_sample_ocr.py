from pathlib import Path
PROJECT_ROOT = Path.cwd()
DATASET_ZIP = Path(__import__('os').environ.get('MATH_MEME_DATASET_ZIP', str(PROJECT_ROOT / 'data/archive.zip')))
import concurrent.futures as cf
import hashlib, io, json, random, re, subprocess, unicodedata, zipfile
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps

ZIP=Path(str(DATASET_ZIP))
OUT=Path('work/analysis');OUT.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(ZIP) as z:
 names=sorted(n for n in z.namelist() if re.fullmatch(r'math_meme_\d+\.jpg',n))
 rng=random.Random(42);sample=sorted(rng.sample(names,min(2000,len(names))))
 payloads=[(n,z.read(n)) for n in sample]

def process(item):
 name,data=item
 result={'file':name,'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}
 try:
  im=Image.open(io.BytesIO(data));im.load()
  result['size']=list(im.size)
  if im.width<30 or im.height<30: result['status']='too_small';return result
  im=ImageOps.exif_transpose(im).convert('RGB')
  
  if im.width<900:
   scale=900/im.width
   im=im.resize((900,round(im.height*scale)))
  b=io.BytesIO();im.save(b,format='PNG')
  p=subprocess.run(['tesseract','stdin','stdout','--psm','11'],input=b.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=25)
  raw=p.stdout.decode('utf-8','replace').strip()
  result['ocr_raw']=raw
  text=unicodedata.normalize('NFKC',raw).lower()
  text=re.sub(r'\s+',' ',text).strip()
  result['ocr_clean']=text
  result['status']='ok' if re.search(r'[a-z0-9α-ω∫∑√π∞]',text) else 'no_text'
 except subprocess.TimeoutExpired:result['status']='ocr_timeout'
 except Exception as e:result['status']='unreadable';result['error']=str(e)[:100]
 return result

rows=[]
with cf.ThreadPoolExecutor(max_workers=8) as ex:
 for i,row in enumerate(ex.map(process,payloads),1):
  rows.append(row)
  if i%100==0:print(f'{i}/{len(payloads)}',flush=True)

hashes=Counter(r['sha256'] for r in rows)
seen=set()
for r in rows:
 r['exact_duplicate']=r['sha256'] in seen
 seen.add(r['sha256'])
tokens=[]
for r in rows:
 if r['status']=='ok' and not r['exact_duplicate']:
  tokens.extend(re.findall(r"[a-z]{3,}|[α-ω∫∑√π∞]",r['ocr_clean']))
stop=set('the and for are but not you your with that this from have has was were what when why how who can all its one two three math meme memes mathematics mathematical they them our out get got just like would could should about into than then there where which their there here will now use using used its his her him she he we my me im i am is it on of at to in a an as be by or if so do did does no yes up down over under more most very much even only some such each other others same different number numbers'.split())
freq=Counter(t for t in tokens if t not in stop and len(t)>2)
summary={'dataset_jpg_count':len(names),'sample_size':len(rows),'status_counts':dict(Counter(r['status'] for r in rows)),'exact_duplicate_count':sum(r['exact_duplicate'] for r in rows),'usable_count':sum(r['status']=='ok' and not r['exact_duplicate'] for r in rows),'top_terms':freq.most_common(40)}
(OUT/'ocr_rows.jsonl').write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in rows)+'\n')
(OUT/'ocr_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
print(json.dumps(summary,indent=2,ensure_ascii=False))
