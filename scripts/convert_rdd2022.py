from pathlib import Path
import sys, hashlib, xml.etree.ElementTree as ET, collections, os
from PIL import Image
d=Path(sys.argv[1])
src=d/'raw/India/train'
out=d/'yolo4'
names=['longitudinal_crack','transverse_crack','alligator_crack','pothole']
ids=dict(zip(['D00','D10','D20','D40'],range(4)))
stats=collections.Counter()
for split in ['train','val']:
 for sub in ['images','labels']:
  (out/sub/split).mkdir(parents=True,exist_ok=True)
xmls=list(src.rglob('*.xml'))
assert len(xmls)==7706
for x in xmls:
 im=src/'images'/(x.stem+'.jpg')
 root=ET.parse(x).getroot()
 with Image.open(im) as image:
  w,h=image.size
  image.verify()
 if (w,h)!=tuple(int(root.findtext('size/'+k)) for k in ['width','height']):stats['size corrected']+=1
 split='val' if int(hashlib.md5(x.stem.encode()).hexdigest(),16)%100<15 else 'train'
 dst=out/'images'/split/im.name
 if not dst.exists():dst.write_bytes(im.read_bytes())
 rows=[]
 for obj in root.findall('object'):
  code=obj.findtext('name').strip().upper()
  if code not in ids:stats['ignored '+code]+=1;continue
  a,b,c,e=[float(obj.findtext('bndbox/'+k)) for k in ['xmin','ymin','xmax','ymax']]
  a,b,c,e=max(0,a),max(0,b),min(w,c),min(h,e)
  if c-a<2 or e-b<2:stats['degenerate']+=1;continue
  vals=((a+c)/(2*w),(b+e)/(2*h),(c-a)/w,(e-b)/h)
  assert all(0<v<=1 for v in vals)
  row=str(ids[code])+' '+ ' '.join(f'{v:.7f}' for v in vals)
  if row not in rows:rows.append(row);stats[split+' '+code]+=1
 (out/'labels'/split/(x.stem+'.txt')).write_text('\n'.join(rows))
 stats[split]+=1
 if not rows:stats[split+' empty']+=1
print(stats)
assert all(stats[s+' '+c] for s in ['train','val'] for c in ids)
(out/'data.yaml').write_text('path: '+out.as_posix()+'\ntrain: images/train\nval: images/val\nnames: '+str(names)+'\n')
(out/'NOTICE.txt').write_text((d/'RDD2022_India.attribution.txt').read_text(encoding='utf-8-sig')+'\nChanges: VOC to YOLO normalized boxes, four classes, deterministic train/validation split. Images copied from original JPGs.\n'+str(stats),encoding='utf8')

