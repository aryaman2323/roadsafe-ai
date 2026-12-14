from pathlib import Path
import sys,tempfile,threading,time,os,json,io,hashlib
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(root/'dashboard')]
from psycopg.conninfo import conninfo_to_dict
dsn=os.environ['ROADSAFE_TEST_DATABASE_URL']
if conninfo_to_dict(dsn).get('dbname')!='roadsafe_e2e':
 raise ValueError('Use a disposable roadsafe_e2e database')
os.environ['ROADSAFE_DATABASE_URL']=dsn
os.environ['ROADSAFE_API_URL']='http://127.0.0.1:18521'
from backend import main, db,map_store
import uvicorn
from streamlit.testing.v1 import AppTest
from PIL import Image
from pg_map import build_map
r={'id': '1219833581', 'lat': '12.971296', 'lng': '77.605866', 'shotDate': '2021-01-12 03:21:42.000', 'sha256': '644dbcdffb538718dedc003facdd40b82c710b9f8eca34b51dc96ffe873e5f8a'}
p=root/'tests/verified-frame.jpg'
with tempfile.TemporaryDirectory() as t:
 main.UPLOAD_DIR=Path(t)/'uploads'
 main.get_conn=lambda:db.get_conn(Path(t)/'test.db')
 server=uvicorn.Server(uvicorn.Config(main.app,host='127.0.0.1',port=18521,log_level='error'))
 thread=threading.Thread(target=server.run,daemon=True)
 thread.start()
 for _ in range(100):
  if server.started:break
  time.sleep(.1)
 assert server.started
 a=AppTest.from_file(str(root/'dashboard/app.py'),default_timeout=90).run()
 a.radio[0].set_value('Detect damage').run()
 a.file_uploader[0].upload(p.name,p.read_bytes(),'image/jpeg').run()
 a.checkbox[0].check().run()
 assert all(w.value is None for w in a.number_input)
 a.button[0].click().run()
 assert not a.exception and not a.error,(a.exception,a.error)
 result=a.session_state['analysis_result']
 Image.open(io.BytesIO(result['image'])).load()
 j=result['payload']
 print(j)
 assert j['map_saved'] and j['photo_id']==r['sha256']
 assert abs(j['lat']-float(r['lat']))<1e-7 and abs(j['lng']-float(r['lng']))<1e-7
 assert r['shotDate'].startswith(j['captured_at'])
 with map_store.connect() as c:
  rows=map_store.fetch(c,'current',map_store.TYPES)
  match=[q for q in rows if q['id']==r['sha256']]
  assert len(match)==max(1,len(j['detections']))
  assert match[0]['lat']==j['lat'] and match[0]['lng']==j['lng'] and str(match[0]['captured'])==j['captured_at']
  for q,d in zip(match,j['detections']):
   assert q['damage_class']==d['class'] and abs(q['confidence']-d['confidence'])<.001 and q['bbox']==d['bbox']
  Image.open(io.BytesIO(match[0]['photo'])).load()
 a.radio[0].set_value('Dashboard').run()
 assert not a.exception and not a.error and int(a.metric[0].value)==len({q['id'] for q in rows})
 page=build_map(rows,'current').get_root().render()
 assert r['sha256'][:12] in page and j['captured_at'] in page and 'data:image/jpeg' in page
 print('Map metrics:',[w.value for w in a.metric])
 import re
 page=page.replace('User-confirmed EXIF location<br>', '<a href="https://api.kartaview.org/2.0/photo/1219833581">KartaView 1219833581 by pradeep-b-v</a> / <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a> / GPS and time restored, resized<br>') if page.count('User-confirmed EXIF location<br>')==1 else page
 marker=re.search(r'(circle_marker_\w+)\.bindPopup',page.split(r['sha256'][:12],1)[1])[1]
 pos=page.rindex('</script>')
 out=Path('RoadSafe-test-map.html')
 out.write_text(page[:pos]+f'{marker}.openPopup();'+page[pos:],encoding='utf8')
 server.should_exit=True
 thread.join(5)
