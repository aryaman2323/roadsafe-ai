"""Import the verified KartaView Bengaluru pilot into its own SQLite database."""
import csv, hashlib, json, os, tempfile
from pathlib import Path
from .db import ROOT, get_conn
from .pipeline import load_model, normalise_class, estimate_severity, save_detection

def run(folder, size):
    rows=list(csv.DictReader((folder/'metadata.csv').open(encoding='utf8')))
    records={str(x['id']):x for x in json.loads((folder/'records.json').read_text())['records']}
    if len(rows)!=17 or len(set(r['sha256'] for r in rows))!=17:
        raise ValueError('Expected 17 unique images')
    model=load_model()
    target=ROOT/f'data/kartaview{size}.db'
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        db=Path(tmp)/'new.db'
        conn=get_conn(db)
        try:
            conn.execute('CREATE TABLE photos(image_path TEXT PRIMARY KEY, photo_id TEXT UNIQUE, latitude REAL, longitude REAL, captured TEXT, author TEXT, source TEXT, sha256 TEXT, predictions TEXT)')
            for r in rows:
                p=folder/'images'/(r['id']+'.jpg')
                if any(str(records[r['id']][k])!=r[k] for k in ('lat','lng','shotDate','username','source')) or hashlib.sha256(p.read_bytes()).hexdigest()!=r['sha256']:
                    raise ValueError(p)
                lat,lng,when=float(r['lat']),float(r['lng']),r['shotDate']
                result=model(str(p),imgsz=size,conf=0.25,verbose=False)[0]
                h,w=result.orig_shape
                predictions=[]
                for b in result.boxes:
                    name=normalise_class(model.names[int(b.cls)])
                    x,y,u,v=b.xyxy[0].tolist()
                    area=(u-x)*(v-y)
                    severity=estimate_severity(area,w*h)
                    save_detection(conn,p.name,lat,lng,name,float(b.conf),severity,area,when)
                    predictions.append(dict(label=name,confidence=float(b.conf),bbox=[x,y,u,v]))
                conn.execute('INSERT INTO photos VALUES(?,?,?,?,?,?,?,?,?)',(p.name,r['id'],lat,lng,when,r['username'],r['source'],r['sha256'],json.dumps(predictions)))
                print(p.name,len(predictions),flush=True)
            conn.commit()
        finally:
            conn.close()
        os.replace(db,target)

if __name__=='__main__':
    for size in (320,640): run(Path.home()/'Downloads/RoadSafe-data/KartaView-Bengaluru',size)

