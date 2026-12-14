"""Historical photo coverage and unverified model outputs, isolated from roadsafe.db."""
from pathlib import Path
import json, sqlite3, html
import folium
from folium.plugins import HeatMap

def build(size=640):
    path=Path(__file__).resolve().parents[1]/'data'/f'kartaview{size}.db'
    with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) as db:
        db.row_factory=sqlite3.Row
        rows=db.execute('SELECT * FROM photos ORDER BY captured').fetchall()
    m=folium.Map(location=[rows[0]['latitude'],rows[0]['longitude']],zoom_start=19,
                 max_zoom=22,tiles=None,control_scale=True)
    folium.TileLayer('OpenStreetMap',max_native_zoom=19,max_zoom=22).add_to(m)
    coverage=folium.FeatureGroup(name='Camera positions').add_to(m)
    heat=folium.FeatureGroup(name='Unverified predictions').add_to(m)
    points=[]
    for r in rows:
        loc=[r['latitude'],r['longitude']]
        boxes=json.loads(r['predictions'])
        lines=[f"<b>KartaView {r['photo_id']}</b>",r['captured'],f"{loc[0]}, {loc[1]}"]
        for i,b in enumerate(boxes):
            points.append(loc+[1])
            lines.append(f"#{i+1} {html.escape(b['label'])} {b['confidence']:.2%}")
        if not boxes: lines.append("No predictions above threshold")
        if r['photo_id']=='790439850' and size==640:
            lines.append("Box 1 is off-road. Box 2 is inconclusive.")
        lines.append(f"""<a href="{html.escape(r['source'])}" target="_blank">Source</a> &middot; {html.escape(r['author'])}""")
        folium.CircleMarker(loc,radius=9 if boxes else 5,color='white',weight=2,fill=True,
            fill_color='#c2410c' if boxes else '#175d86',fill_opacity=1,
            tooltip=f"{r['captured']} | {len(boxes)} predictions",
            popup=folium.Popup('<br>'.join(lines),max_width=315)).add_to(coverage)
    if points:
        HeatMap(points,radius=34,blur=22,max_zoom=19).add_to(heat)
    m.fit_bounds(coverage.get_bounds(),padding=(45,50),max_zoom=20)
    folium.LayerControl(collapsed=False).add_to(m)
    return m,len(rows),len(points)

if __name__=='__main__':
    import base64
    out=Path(__file__).resolve().parents[2]
    m,count,n=build()
    preview=base64.b64encode((out/'KartaView-review.jpg').read_bytes()).decode()
    page=f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>RoadSafe | Bengaluru</title>
    <style>body{{margin:auto;max-width:1300px;background:#f4f7fa;color:#142c40;font:16px/1.45 system-ui;padding:3%}}
    h1{{margin:8px 0}} section{{display:grid;grid-template-columns:2fr 1fr;gap:20px}}iframe,img{{width:100%;border:0;border-radius:12px}}iframe{{height:65vh}}a{{color:#156398}} small{{color:#16685d;font-weight:bold}}@media(max-width:780px){{section{{display:block}}}}</style>
    <small>ROADSAFE &nbsp; / &nbsp; BENGALURU &nbsp; / &nbsp; KARTAVIEW ONLY</small>
    <h1>{count} historical photos · {n} unverified predictions</h1>
    <p>March 2020 – January 2021 &nbsp; | &nbsp; Blue dots show camera positions. Heat shows prediction counts at the orange marker. Click for capture times.</p>
    <section><iframe title="KartaView camera map" srcdoc="{html.escape(m.get_root().render(),quote=True)}"></iframe>
    <div><img src="data:image/jpeg;base64,{preview}" alt="Model boxes on the flagged photo">
    <h3>9 June 2020 · 10:33:46</h3>12.976419, 77.602303 · Camera GPS
    <p>Both alligator-crack predictions came from this frame. Box 1 is off the road. Box 2 is inconclusive. Neither establishes current damage.</p>
    <p>YOLOv8n at 640 px, 25% threshold. At 320 px there were no detections. Capture timezone unspecified.</p>
    <a href="https://api.kartaview.org/2.0/photo/790439850">KartaView · pradeep-b-v</a> · <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a> · Resized and annotated.</div></section>"""
    (out/'RoadSafe-Bengaluru.html').write_text(page,encoding='utf8')
