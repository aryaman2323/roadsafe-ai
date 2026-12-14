"""Phase 4: FastAPI backend.   Run:  uvicorn backend.main:app --reload"""
import io
import uuid
import hashlib
import psycopg
from . import map_store
from threading import Lock
from fastapi.responses import FileResponse
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image

from .db import ROOT, get_conn
from .geolocator import extract_gps, extract_datetime
from .pipeline import detect_image, load_model, require_weights, ModelUnavailable

app = FastAPI(title="RoadSafe AI", description="Pothole detection + map API")

UPLOAD_DIR = ROOT / "data" / "uploads"
MAX_BYTES = 10 * 1024 * 1024
EXT = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}

_model = None
_model_lock = Lock()


def get_model():
    global _model
    with _model_lock:
        require_weights()
        if _model is None:
            _model = load_model()
        return _model


@app.get("/annotations/{image_id}", response_class=FileResponse)
def annotation(image_id: uuid.UUID):
    path = UPLOAD_DIR / "annotations" / f"{image_id.hex}.jpg"
    if not path.is_file():
        raise HTTPException(404, "Annotated image not found.")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})


@app.post("/detect")
def detect(file: UploadFile = File(...),
           lat: Optional[float] = Form(None), lng: Optional[float] = Form(None),
           confirm_bengaluru: bool = Form(False)):
    """Upload a road photo -> detections (JSON). Stores them + updates clusters.

    Location is read from the photo's EXIF GPS. If the photo has none, pass the
    phone's position as the optional `lat` / `lng` form fields.
    Each bbox is [left, top, right, bottom] in annotated image pixels.
    GET annotated_image_url to retrieve the JPEG. Missing weights return 503.
    """
    fallback = None
    if (lat is None) != (lng is None):
        raise HTTPException(400, "Send both lat and lng, or neither.")
    if lat is not None:
        if not (-90 <= lat <= 90 and -180 <= lng <= 180):
            raise HTTPException(400, "lat/lng out of range.")
        fallback = (lat, lng)
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image larger than 10 MB.")
    try:
        img = Image.open(io.BytesIO(data))
        fmt = img.format
        img.verify()
    except Exception:
        raise HTTPException(400, "File is not a valid image.")
    if fmt not in EXT:
        raise HTTPException(400, "Only JPEG, PNG or WEBP images are supported.")

    try:
        model = get_model()
    except ModelUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / f"{uuid.uuid4().hex}{EXT[fmt]}"
    path.write_bytes(data)

    conn = get_conn()
    try:
        detections, gps_found = detect_image(
            model, path, conn, fallback_gps=fallback,
            annotation_path=UPLOAD_DIR / "annotations" / f"{path.stem}.jpg",
        )
    finally:
        conn.close()

    resp = {"image": path.name, "gps_found": gps_found, "detections": detections}
    # Keep the camera position available even when the detector returns no boxes.
    if detections:
        resp.update(lat=detections[0]["lat"], lng=detections[0]["lng"])
    else:
        lat, lng = (extract_gps(path) or fallback or (None, None)) if gps_found else (None, None)
        resp.update(lat=lat, lng=lng)
    resp["annotated_image_url"] = f"/annotations/{path.stem}"
    if not gps_found:
        resp["warning"] = ("No GPS data in image: detections returned but "
                           "not placed on the map.")
    if confirm_bengaluru:
        gps = extract_gps(path)
        with Image.open(path) as original:
            simulated = original.getexif().get(270) == "RoadSafe simulated GPS"
        resp["map_saved"] = False
        if not gps or not map_store.in_area(*gps) or simulated:
            resp["map_status"] = "Excluded from Bengaluru GPS. A genuine in-area EXIF location is required."
        else:
            try:
                photo_id = hashlib.sha256(data).hexdigest()
                captured = extract_datetime(path)
                with map_store.connect() as pg:
                    map_store.store(pg, path, photo_id, *gps,
                                    captured, "User upload", "confirmed_exif", "current", detections)
                resp.update(map_saved=True, photo_id=photo_id, captured_at=captured)
                resp["map_status"] = ("Saved to the Bengaluru GPS map." if detections else
                                      "Saved as camera coverage. No damage above the threshold.")
            except (OSError, psycopg.Error, ValueError):
                resp["map_status"] = "Detection complete. Could not save this photo to the Bengaluru GPS map."
    return resp


def _cluster_rows(conn, severity, damage_class, start_date, end_date,
                  min_lat, max_lat, min_lng, max_lng):
    where, args = [], []
    if severity:
        where.append("max_severity = ?"); args.append(severity)
    if damage_class:
        where.append("damage_class = ?"); args.append(damage_class)
    if start_date:
        where.append("last_seen >= ?"); args.append(start_date)
    if end_date:
        where.append("first_seen <= ?"); args.append(end_date + " 23:59:59")
    if None not in (min_lat, max_lat, min_lng, max_lng):  # map viewport
        where.append("latitude BETWEEN ? AND ? AND longitude BETWEEN ? AND ?")
        args += [min_lat, max_lat, min_lng, max_lng]
    sql = "SELECT * FROM pothole_clusters"
    if where:
        sql += " WHERE " + " AND ".join(where)
    return conn.execute(sql, args).fetchall()


@app.get("/potholes")
def potholes(severity: Optional[str] = None, damage_class: Optional[str] = None,
             start_date: Optional[str] = None, end_date: Optional[str] = None,
             min_lat: Optional[float] = None, max_lat: Optional[float] = None,
             min_lng: Optional[float] = None, max_lng: Optional[float] = None):
    """All pothole clusters as GeoJSON (optional severity/date/bbox filters)."""
    conn = get_conn()
    try:
        rows = _cluster_rows(conn, severity, damage_class, start_date, end_date,
                             min_lat, max_lat, min_lng, max_lng)
    finally:
        conn.close()
    return {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [r["longitude"], r["latitude"]]},
            "properties": {k: r[k] for k in (
                "cluster_id", "damage_class", "max_severity",
                "sighting_count", "first_seen", "last_seen")},
        } for r in rows],
    }


SEVERITY_WEIGHT = {"small": 0.3, "medium": 0.6, "large": 1.0}


@app.get("/heatmap")
def heatmap(severity: Optional[str] = None):
    """[[lat, lng, intensity], ...] - the format Leaflet.heat / Folium HeatMap take.

    Intensity = severity weight, scaled up a little for well-confirmed spots
    (more sightings = more trustworthy).
    """
    conn = get_conn()
    try:
        rows = _cluster_rows(conn, severity, None, None, None, None, None, None, None)
    finally:
        conn.close()
    return [[r["latitude"], r["longitude"],
             round(SEVERITY_WEIGHT[r["max_severity"]]
                   * (0.5 + 0.5 * min(r["sighting_count"] / 10, 1)), 3)]
            for r in rows]
