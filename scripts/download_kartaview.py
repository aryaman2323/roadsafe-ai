"""Run with Python 3.10+ after installing requests and Pillow. No API key needed."""
import csv, hashlib, io, json, time, math
from pathlib import Path
from urllib.parse import urlparse
import requests
from PIL import Image
D=Path.home()/'Downloads/RoadSafe-data/KartaView-Bengaluru'
images=D/'images'
images.mkdir(parents=True,exist_ok=True)
query='https://api.kartaview.org/2.0/photo/?lat=12.976273&lng=77.602287&zoomLevel=15&join=sequence,user'
license_url='https://creativecommons.org/licenses/by-sa/4.0/'
ledger=D/'requests.json'
def fetch(url):
    # One serial pilot, including CDN requests, capped at 60 per rolling hour.
    times=json.loads(ledger.read_text()) if ledger.exists() else []
    times=[t for t in times if time.time()-t<3600]
    if len(times)>=60: raise SystemExit('Local limit reached. Retry after an hour.')
    if times: time.sleep(max(0,1.5+times[-1]-time.time()))
    ledger.write_text(json.dumps(times+[time.time()]))
    r=requests.get(url,timeout=(10,45),allow_redirects=False,headers={'User-Agent':'RoadSafe-Bengaluru-Pilot/1.0'})
    if r.status_code in (429,401,403):
        raise SystemExit(f'Stopped at HTTP {r.status_code}. Retry-After: {r.headers.get("Retry-After")}')
    if r.status_code!=200: raise ValueError(f'HTTP {r.status_code}')
    return r
cache=D/'records.json'
if not cache.exists():
    raw=fetch(query).json()['result']['data']
    records=[]
    for p in raw:
        if p['visibility']!='public' or p['autoImgProcessingResult']!='BLURRED': continue
        u=p.get('user') or {}
        if not u.get('username') or not p.get('shotDate'): continue
        if not str(p['id']).isdigit() or not p.get('imageProcUrl'): continue
        url=urlparse(p['imageProcUrl'])
        if url.scheme!='https' or url.netloc!='cdn.kartaview.org': continue
        if math.hypot(float(p['lat'])-12.976273,float(p['lng'])-77.602287)>.002: continue
        rec={k:p.get(k) for k in ('id','sequenceId','sequenceIndex','lat','lng','shotDate','heading','gpsAccuracy','autoImgProcessingResult','imageProcUrl')}
        rec.update(username=u['username'],userId=u['id'],platform='KartaView',source='https://api.kartaview.org/2.0/photo/'+str(p['id']),license='CC BY-SA 4.0',license_url=license_url)
        records.append(rec)
    cache.write_text(json.dumps(dict(query=query,records=records),indent=2),encoding='utf8')
rows=[]
seen=set()
for p in json.loads(cache.read_text(encoding='utf8'))['records']:
    path=images/(str(p['id'])+'.jpg')
    try:
        data=path.read_bytes() if path.exists() else fetch(p['imageProcUrl']).content
        with Image.open(io.BytesIO(data)) as im:
            if im.format!='JPEG': raise ValueError('Expected JPEG')
            im.load()
            width,height=im.size
        sha=hashlib.sha256(data).hexdigest()
        if sha in seen: continue
        seen.add(sha)
        if not path.exists(): path.write_bytes(data)
        rows.append(dict(p,file='images/'+path.name,width=width,height=height,sha256=sha))
        print(path.name,width,height,flush=True)
    except (requests.RequestException,OSError,ValueError) as exc:
        print('Skipped',path.name,exc)
if not rows: raise SystemExit('No verified photos')
with (D/'metadata.csv').open('w',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
notice='KartaView Bengaluru pilot | Unmodified public processed JPEGs.\nCC BY-SA 4.0 '+license_url+'\nRetain credits and license, indicate changes and share distributed adaptations under compatible terms.\nCamera coordinates and shotDate are from KartaView. Timezone unspecified. No EXIF added.\n'
for r in rows: notice+=f"{r['file']} by {r['username']} via KartaView {r['source']}\n"
(D/'ATTRIBUTION.txt').write_text(notice,encoding='utf8')
print(len(rows),'verified photos in',D)
