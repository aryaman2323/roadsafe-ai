import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

from backend.geolocator import extract_datetime, extract_gps
from scripts.geotag_demo import write_exif
from scripts.prepare_dataset import convert, is_val, to_yolo

from datetime import datetime

XML = """<annotation><size><width>{w}</width><height>{h}</height><depth>3</depth></size>{objs}</annotation>"""
OBJ = "<object><name>{n}</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin><xmax>{c}</xmax><ymax>{d}</ymax></bndbox></object>"


def make_fake_rdd(root):
    (root / "train" / "images").mkdir(parents=True)
    (root / "train" / "annotations" / "xmls").mkdir(parents=True)
    (root / "test" / "images").mkdir(parents=True)
    Image.new("RGB", (200, 100)).save(root / "train/images/a.jpg")
    Image.new("RGB", (200, 100)).save(root / "train/images/b.jpg")
    Image.new("RGB", (200, 100)).save(root / "test/images/t.jpg")   # test: no xml, must be ignored
    objs = (OBJ.format(n="D40", a=20, b=10, c=120, d=60)      # pothole
            + OBJ.format(n="D00", a=0, b=0, c=50, d=20)       # longitudinal crack
            + OBJ.format(n="D44", a=5, b=5, c=90, d=50)       # not a project class -> skipped
            + OBJ.format(n="D40", a=10, b=10, c=10.5, d=60))  # degenerate -> skipped
    (root / "train/annotations/xmls/a.xml").write_text(XML.format(w=200, h=100, objs=objs))
    (root / "train/annotations/xmls/b.xml").write_text(XML.format(w=200, h=100, objs=OBJ.format(n="D44", a=1, b=1, c=50, d=50)))


def test_to_yolo_normalises_and_clamps():
    assert to_yolo(20, 10, 120, 60, 200, 100) == (0.35, 0.35, 0.5, 0.5)
    cx, cy, bw, bh = to_yolo(-10, -10, 50, 20, 200, 100)       # clamped to the frame
    assert (cx, cy, bw, bh) == (0.125, 0.1, 0.25, 0.2)
    assert to_yolo(10, 10, 10.5, 60, 200, 100) is None


def test_split_is_deterministic():
    assert [is_val(f"img{i}", 15) for i in range(50)] == [is_val(f"img{i}", 15) for i in range(50)]
    assert any(is_val(f"img{i}", 15) for i in range(200)) and not all(is_val(f"img{i}", 15) for i in range(200))


def test_convert_full_dataset(tmp_path):
    make_fake_rdd(tmp_path / "India")
    out = tmp_path / "out"
    images_n, counts = convert(tmp_path / "India", out, val_pct=0)    # everything to train
    assert images_n["train"] == 2 and images_n["val"] == 0
    lines = (out / "labels/train/a.txt").read_text().strip().splitlines()
    assert len(lines) == 2                                            # D44 + degenerate dropped
    assert {ln.split()[0] for ln in lines} == {"3", "0"}              # pothole=3, long. crack=0
    assert (out / "labels/train/b.txt").read_text() == ""             # kept as background negative
    assert (out / "images/train/a.jpg").exists() and not (out / "images/train/t.jpg").exists()
    yaml = (out / "data.yaml").read_text()
    assert "3: pothole" in yaml and "train: images/train" in yaml
    assert counts["train"]["pothole"] == 1


def test_convert_only_potholes(tmp_path):
    make_fake_rdd(tmp_path / "India")
    out = tmp_path / "out"
    convert(tmp_path / "India", out, val_pct=0, only_potholes=True)
    lines = (out / "labels/train/a.txt").read_text().strip().splitlines()
    assert [ln.split()[0] for ln in lines] == ["0"]
    assert "0: pothole" in (out / "data.yaml").read_text() and "1:" not in (out / "data.yaml").read_text()


def test_geotag_roundtrip(tmp_path):
    src, dst = tmp_path / "s.jpg", tmp_path / "d.jpg"
    Image.new("RGB", (40, 40)).save(src)
    write_exif(src, dst, 12.9716, 77.5946, datetime(2026, 11, 3, 10, 15, 0))
    lat, lng = extract_gps(dst)
    assert abs(lat - 12.9716) < 1e-5 and abs(lng - 77.5946) < 1e-5
    assert extract_datetime(dst) == "2026-11-03 10:15:00"
    assert extract_datetime(src) is None
