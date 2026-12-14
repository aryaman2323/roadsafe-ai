"""Bootstrap from the independently verified KartaView image manifest."""
import csv, json, sqlite3, hashlib
from pathlib import Path
from .map_store import connect,initialize,store,ROOT
from .pipeline import load_model,normalise_class,estimate_severity

def load(folder):
    model=load_model()
    records={str(x['id']):x for x in json.loads((folder/'records.json').read_text())['records']}
    with sqlite3.connect((ROOT/'data/kartaview640.db').as_uri()+'?mode=ro',uri=True) as old, connect() as c:
        initialize(c)
        for r in csv.DictReader((folder/'metadata.csv').open(encoding='utf8')):
            ident=r['id']
            p=folder/'images'/(ident+'.jpg')
            digest=hashlib.sha256(p.read_bytes()).hexdigest()
            prior=old.execute('SELECT predictions FROM photos WHERE photo_id=? AND sha256=? AND latitude=? AND longitude=? AND captured=?',
                              (ident,digest,r['lat'],r['lng'],r['shotDate'])).fetchone()
            if not prior or digest!=r['sha256'] or any(str(records[ident][k])!=r[k] for k in ('lat','lng','shotDate','username','source')):
                raise ValueError('Manifest mismatch: '+ident)
            result=model(str(p),conf=.25,imgsz=640,verbose=False)[0]
            h,w=result.orig_shape
            current=[dict(label=normalise_class(model.names[int(b.cls)]),confidence=float(b.conf),bbox=b.xyxy[0].tolist()) for b in result.boxes]
            for version,boxes in [('current',current),('legacy',json.loads(prior[0]))]:
                for b in boxes:
                    x,y,u,v=b['bbox']
                    b['class']=b['label']
                    b['severity']=estimate_severity((u-x)*(v-y),h*w)
                store(c,p,ident,float(r['lat']),float(r['lng']),r['shotDate'],r['username'],'kartaview',version,boxes)
        print(c.execute('SELECT count(*) AS photos FROM road_map.photos').fetchone())
        print(c.execute('SELECT model,count(*) FROM road_map.detections GROUP BY model').fetchall())

if __name__=='__main__':
    load(Path.home()/'Downloads/RoadSafe-data/KartaView-Bengaluru')
