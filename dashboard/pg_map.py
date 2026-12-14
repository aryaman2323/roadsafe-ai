"""Bengaluru photo map. No fallback to seeded SQLite data."""
import base64
from collections import defaultdict
import html
import sys
from pathlib import Path
import folium
from folium.plugins import HeatMap
import streamlit as st
from streamlit_folium import st_folium
import psycopg
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.map_store import connect,fetch,TYPES

STYLE=dict(zip(TYPES,[('#b42339','P'),('#1952ae','L'),('#8e359c','T'),('#00735b','A')]))

def label(k):
    return k.replace('_',' ').capitalize()

def photo_popup(records,version):
    parts=[]
    seen=set()
    for r in records:
        if r['id'] not in seen:
            seen.add(r['id'])
            image=base64.b64encode(r['photo']).decode()
            when=r['captured'].isoformat(' ') if r['captured'] else 'Capture time unavailable'
            parts.append(f'<img width="285" src="data:image/jpeg;base64,{image}"><br><b>{when}</b><br>{r["lat"]:.7f}, {r["lng"]:.7f}<br>')
            if r['origin']=='kartaview':
                parts.append(f'<a target="_blank" href="https://api.kartaview.org/2.0/photo/{int(r["id"])}">KartaView #{int(r["id"])}</a> · {html.escape(r["author"])} · <a href="https://creativecommons.org/licenses/by-sa/4.0/" target="_blank">CC BY-SA 4.0</a> · resized<br>')
            else:
                parts.append('User-confirmed EXIF location<br>')
                if r['author'] != 'User upload':
                    parts.append(html.escape(r['author']).replace(chr(96),'&#96;').replace('$','&#36;')+'<br>')
                parts.append('Photo ' + html.escape(r['id'][:12]) + '<br>')
        if r['damage_class']:
            k=r['damage_class']
            box=', '.join(str(round(v)) for v in r['bbox'])
            parts.append(f'<p><b style="color:{STYLE[k][0]}">{label(k)} · {r["confidence"]:.1%}</b><br>Estimated severity · {html.escape(r["severity"])}<br>Box (pixels) · {box}</p>')
        else:
            parts.append('<p>No matching detections</p>')
    model='50 epochs' if version=='current' else '5 epochs · unreliable historical predictions'
    return folium.Popup(f'<div style="width:285px;max-height:340px;overflow:auto;font:13px/1.45 Arial">YOLOv8n · {model}<br>'+''.join(parts)+'</div>',max_width=320)

def build_map(rows,version,coverage=True):
    groups=defaultdict(list)
    heat=[]
    for r in rows:
        pos=(r['lat'],r['lng'])
        if r['damage_class']:
            heat.append([*pos,1])
        if coverage or r['damage_class']:
            groups[pos].append(r)
    m=folium.Map(location=[12.976273,77.602287],zoom_start=11,tiles=None,max_zoom=22,control_scale=True)
    folium.TileLayer('OpenStreetMap',max_native_zoom=19,max_zoom=22).add_to(m)
    if heat:
        HeatMap(heat,name='Detection density',radius=28,blur=19,max_zoom=19).add_to(m)
    for pos,items in groups.items():
        kinds=sorted({r['damage_class'] for r in items if r['damage_class']})
        popup=photo_popup(items,version)
        if not kinds:
            folium.CircleMarker(pos,radius=5,color='white',weight=2,fill=True,fill_color='#52647c',
                                fill_opacity=1,popup=popup,tooltip='View camera photo').add_to(m)
        else:
            badges=''.join(f'<span style="display:inline-block;width:27px;height:27px;text-align:center;background:{STYLE[k][0]};color:white;border-radius:50%;border:2px solid white;font:bold 15px/23px Arial;box-shadow:0 1px 4px #333">{STYLE[k][1]}</span>' for k in kinds)
            w=27*len(kinds)
            icon=folium.DivIcon(html=badges,icon_size=(w,27),icon_anchor=(w//2,14),class_name='road-damage')
            folium.Marker(pos,icon=icon,popup=popup,tooltip=' · '.join(label(k) for k in kinds)).add_to(m)
    if groups:
        m.fit_bounds(list(groups),padding=(45,45),max_zoom=20)
    if heat:
        folium.LayerControl(collapsed=False).add_to(m)
    return m

def render():
    st.title("Bengaluru road damage")
    st.caption("PostgreSQL · Camera GPS · 25% confidence threshold · Predictions are unverified")
    version=st.sidebar.selectbox('Model',['current','legacy'],format_func=lambda v:'50 epochs · current' if v=='current' else '5 epochs · historical comparison')
    selected=st.sidebar.multiselect('Damage type',TYPES,default=TYPES,format_func=label)
    coverage=st.sidebar.checkbox('Show camera coverage',True)
    try:
        with connect() as c:
            rows=fetch(c,version,selected)
    except (OSError,psycopg.Error):
        st.error('RoadSafe PostgreSQL is unavailable. Check ROADSAFE_DATABASE_URL and the road_map schema.')
        return
    hits=[r for r in rows if r['damage_class']]
    a,b,c=st.columns(3)
    a.metric('GPS photos',len({r['id'] for r in rows}))
    b.metric('Matching predictions',len(hits))
    c.metric('Flagged camera positions',len({(r['lat'],r['lng']) for r in hits}))
    if version=='legacy':
        st.warning('Historical comparison only. Both crack predictions came from one frame. One is off the road and the other is inconclusive.')
    if not hits:
        st.info('No matching predictions. Camera coverage does not indicate damage.' if selected else 'Select a damage type to show predictions.')
    legend=' &nbsp; '.join(f'<b style="color:{color}">{code}</b> {label(k)}' for k,(color,code) in STYLE.items())
    st.markdown(legend+' &nbsp; ● Camera coverage',unsafe_allow_html=True)
    st_folium(build_map(rows,version,coverage),height=550,use_container_width=True,returned_objects=[],
              key=version+str(coverage)+'-'.join(selected))
    st.caption('Click a point for its photograph and details. Heat counts predictions at camera positions. KartaView photos date from 2020–2021, with unspecified time zone. They cannot establish current road conditions.')
