"""PostgreSQL store for explicitly sourced Bengaluru observations."""
import os, io, hashlib
from pathlib import Path
import psycopg
from psycopg.rows import dict_row
from PIL import Image, ImageOps

ROOT=Path(__file__).resolve().parents[1]
TYPES=('pothole','longitudinal_crack','transverse_crack','alligator_crack')

def connect():
    dsn=os.getenv('ROADSAFE_DATABASE_URL') or (ROOT/'data/map.dsn').read_text().strip()
    return psycopg.connect(dsn,connect_timeout=4,row_factory=dict_row)

def initialize(c):
    c.execute("""
    
    CREATE TABLE IF NOT EXISTS road_map.photos(
        id text PRIMARY KEY, lat double precision, lng double precision,
        captured timestamp, photo bytea NOT NULL, author text NOT NULL,
        origin text NOT NULL, city text NOT NULL, simulated boolean NOT NULL DEFAULT true,
        verified boolean NOT NULL DEFAULT false, digest text NOT NULL);
    CREATE TABLE IF NOT EXISTS road_map.detections(
        photo_id text REFERENCES road_map.photos, model text NOT NULL,
        number integer NOT NULL, damage_class text NOT NULL CHECK (damage_class IN
        ('pothole','longitudinal_crack','transverse_crack','alligator_crack')),
        confidence real CHECK(confidence BETWEEN 0 AND 1),severity text,bbox real[],
        PRIMARY KEY(photo_id,model,number));
    """)

def in_area(lat,lng):
    return lat is not None and lng is not None and 12.73<=lat<=13.24 and 77.35<=lng<=77.85

def store(c,path,ident,lat,lng,captured,author,origin,model,dets):
    if not in_area(lat,lng) or origin not in ('kartaview','confirmed_exif'):
        raise ValueError('Requires a verified Bengaluru camera location')
    with Image.open(path) as original:
        image=ImageOps.exif_transpose(original).convert('RGB')
        image.thumbnail((640,480))
        buf=io.BytesIO()
        image.save(buf,'JPEG',quality=84,exif=b'')
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    c.execute("""INSERT INTO road_map.photos VALUES(%s,%s,%s,%s,%s,%s,%s,'Bengaluru',false,true,%s)
        ON CONFLICT(id) DO NOTHING""",(ident,lat,lng,captured,buf.getvalue(),author,origin,digest))
    if not c.execute("""SELECT 1 FROM road_map.photos WHERE id=%s AND digest=%s AND
        lat=%s AND lng=%s AND origin=%s AND verified AND NOT simulated""",(ident,digest,lat,lng,origin)).fetchone():
        raise ValueError('Unverified or conflicting photo')
    c.execute('DELETE FROM road_map.detections WHERE photo_id=%s AND model=%s',(ident,model))
    for i,d in enumerate(dets,1):
        c.execute('INSERT INTO road_map.detections VALUES(%s,%s,%s,%s,%s,%s,%s)',
                  (ident,model,i,d['class'],d['confidence'],d['severity'],d['bbox']))

def fetch(c,model,classes):
    return c.execute("""SELECT p.id,p.lat,p.lng,p.captured,p.photo,p.author,p.origin,
        d.number,d.damage_class,d.confidence,d.severity,d.bbox
        FROM road_map.photos p LEFT JOIN road_map.detections d
          ON d.photo_id=p.id AND d.model=%s AND d.damage_class=ANY(%s::text[])
        WHERE p.verified IS TRUE AND p.simulated IS FALSE AND p.city='Bengaluru'
        AND p.origin IN ('kartaview','confirmed_exif')
        AND p.lat BETWEEN 12.73 AND 13.24 AND p.lng BETWEEN 77.35 AND 77.85
        AND (%s='current' OR p.origin='kartaview')
        ORDER BY p.captured,p.id,d.number""",(model,list(classes),model)).fetchall()

