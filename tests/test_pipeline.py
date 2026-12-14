import io
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import backend.main as main
from backend.db import get_conn
from backend.pipeline import detect_image
from scripts.geotag_demo import write_exif


class _Box:
    cls, conf = 3.0, 0.9                       # class id 3 -> "D40" -> pothole
    class _XY:
        def tolist(self): return [10, 10, 60, 60]   # 2500 px^2 of 10000 -> 25% -> large
    xyxy = [_XY()]


class StubModel:
    names = {3: "D40"}
    def __call__(self, path, conf=0.25, verbose=False):
        class R:
            orig_shape = (100, 100)
            boxes = [_Box()]
        return [R()]


def _jpg(path):
    Image.new("RGB", (100, 100)).save(path)
    return path


def test_exif_gps_and_time_are_used(tmp_path):
    src = _jpg(tmp_path / "s.jpg")
    img = tmp_path / "g.jpg"
    write_exif(src, img, 12.9716, 77.5946, datetime(2026, 11, 3, 10, 0, 0))
    conn = get_conn(tmp_path / "t.db")
    dets, gps_found = detect_image(StubModel(), img, conn)
    assert gps_found and dets[0]["severity"] == "large"
    row = conn.execute("SELECT * FROM pothole_clusters").fetchone()
    assert row["first_seen"] == "2026-11-03 10:00:00"          # capture time, not "now"


def test_fallback_gps_when_exif_missing(tmp_path):
    img = _jpg(tmp_path / "plain.jpg")
    conn = get_conn(tmp_path / "t.db")
    _, found = detect_image(StubModel(), img, conn)
    assert not found and conn.execute("SELECT COUNT(*) FROM pothole_clusters").fetchone()[0] == 0
    _, found = detect_image(StubModel(), img, conn, fallback_gps=(12.97, 77.59))
    assert found and conn.execute("SELECT COUNT(*) FROM pothole_clusters").fetchone()[0] == 1


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "get_conn", lambda: get_conn(tmp_path / "api.db"))
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path / "up")
    monkeypatch.setattr(main, "get_model", lambda: StubModel())
    return TestClient(main.app)


def _png_bytes():
    buf = io.BytesIO(); Image.new("RGB", (100, 100)).save(buf, "JPEG"); return buf.getvalue()


def test_api_detect_with_lat_lng_form_fields(client):
    r = client.post("/detect", files={"file": ("a.jpg", _png_bytes(), "image/jpeg")},
                    data={"lat": "12.97", "lng": "77.59"})
    assert r.status_code == 200 and r.json()["gps_found"] is True
    assert len(client.get("/potholes").json()["features"]) == 1
    assert len(client.get("/heatmap").json()) == 1


def test_api_rejects_half_a_coordinate_and_bad_files(client):
    f = {"file": ("a.jpg", _png_bytes(), "image/jpeg")}
    assert client.post("/detect", files=f, data={"lat": "12.9"}).status_code == 400
    assert client.post("/detect", files=f, data={"lat": "95", "lng": "10"}).status_code == 400
    assert client.post("/detect", files={"file": ("x.txt", b"hello", "text/plain")}).status_code == 400


def test_annotated_response(client):
    r = client.post("/detect", files={"file": ("a.jpg", _png_bytes(), "image/jpeg")})
    data = r.json()
    det = data["detections"][0]
    assert det["class"] == "pothole" and det["confidence"] == 0.9
    assert det["bbox"] == [10, 10, 60, 60]
    assert "warning" in data
    result = client.get(data["annotated_image_url"])
    assert result.status_code == 200 and result.headers["content-type"] == "image/jpeg"
    im = Image.open(io.BytesIO(result.content))
    assert im.size == (100, 100) and im.getpixel((10, 45))[0] > 100
    assert client.get("/annotations/00000000000000000000000000000000").status_code == 404


def test_missing_weights(tmp_path, monkeypatch):
    import backend.pipeline as pipeline
    monkeypatch.setattr(pipeline, "MODEL_PATH", tmp_path / "missing.pt")
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(main, "_model", StubModel())
    r = TestClient(main.app).post("/detect", files={"file": ("a.jpg", _png_bytes())})
    assert r.status_code == 503 and "model/best.pt" in r.json()["detail"]
    assert not main.UPLOAD_DIR.exists()


def test_empty_annotations(client, monkeypatch):
    class Empty(StubModel):
        def __call__(self, *args, **kwargs):
            result = super().__call__(*args, **kwargs)
            result[0].boxes = []
            return result
    monkeypatch.setattr(main, "get_model", lambda: Empty())
    data = client.post("/detect", files={"file": ("a.jpg", _png_bytes())}).json()
    assert data["detections"] == []
    assert client.get(data["annotated_image_url"]).status_code == 200

def test_coordinates_without_boxes(client, monkeypatch):
    class Empty(StubModel):
        def __call__(self, *args, **kwargs):
            results = super().__call__(*args, **kwargs)
            results[0].boxes = []
            return results
    monkeypatch.setattr(main, "get_model", lambda: Empty())
    data = client.post("/detect", files={"file": ("a.jpg", _png_bytes())},
                       data={"lat": "0", "lng": "77.6"}).json()
    assert data["detections"] == []
    assert (data["lat"], data["lng"]) == (0, 77.6)


def test_map_rejects_manual_and_simulated_gps(client, tmp_path, monkeypatch):
    monkeypatch.setattr(main.map_store, "connect", lambda: pytest.fail("Unexpected map insert"))
    src = _jpg(tmp_path / "src.jpg")
    tagged = tmp_path / "demo.jpg"
    write_exif(src, tagged, 12.97, 77.59, datetime(2026, 1, 1))
    for path in (src, tagged):
        r = client.post("/detect", files={"file": ("test.jpg", path.read_bytes())},
                        data={"lat": "12.97", "lng": "77.59", "confirm_bengaluru": "true"})
        assert r.status_code == 200 and r.json()["map_saved"] is False
        assert "Excluded" in r.json()["map_status"]
