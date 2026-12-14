"""Stamp SIMULATED GPS + capture time into photos so the whole pipeline can be demoed.

RDD2022 images have no GPS, so detections from them can't be placed on the map.
This copies images and writes fake EXIF along a route through Bengaluru; some photos
reuse an earlier spot (+-2 m) to imitate repeat sightings of the same pothole.

    python -m scripts.geotag_demo data/rdd2022_india/images/val --n 60
    python -m backend.batch_detect data/demo_photos

The locations are invented: say so in your report/demo. Real use = real phone photos.
"""
import argparse
import random
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
ROUTE = [(12.9756, 77.6068),   # MG Road
         (12.9784, 77.6408),   # Indiranagar
         (12.9352, 77.6245),   # Koramangala
         (12.9121, 77.6446)]   # HSR Layout


def point_on_route(t):
    """t in [0,1] -> (lat, lng) along the polyline (equal weight per leg)."""
    legs = len(ROUTE) - 1
    i = min(int(t * legs), legs - 1)
    f = t * legs - i
    (la0, lo0), (la1, lo1) = ROUTE[i], ROUTE[i + 1]
    return la0 + (la1 - la0) * f, lo0 + (lo1 - lo0) * f


def _dms(deg):
    deg = abs(deg)
    d = int(deg)
    m = int((deg - d) * 60)
    return float(d), float(m), (deg - d - m / 60) * 3600


def write_exif(src, dst, lat, lng, when):
    with Image.open(src) as img:
        img = img.convert("RGB")
        exif = img.getexif()
        exif[270] = "RoadSafe simulated GPS"
        gps = exif.get_ifd(0x8825)
        gps[1], gps[2] = ("N" if lat >= 0 else "S"), _dms(lat)
        gps[3], gps[4] = ("E" if lng >= 0 else "W"), _dms(lng)
        exif.get_ifd(0x8769)[36867] = when.strftime("%Y:%m:%d %H:%M:%S")  # DateTimeOriginal
        img.save(dst, exif=exif, quality=95)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--out", default=str(ROOT / "data" / "demo_photos"))
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--repeat-prob", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    imgs = sorted(p for p in Path(a.folder).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    rng.shuffle(imgs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    spots, now = [], datetime.now()
    for src in imgs[:a.n]:
        if spots and rng.random() < a.repeat_prob:
            lat, lng = rng.choice(spots)                      # another pass over a known spot
            lat += rng.gauss(0, 0.00002)                      # ~2 m GPS noise
            lng += rng.gauss(0, 0.00002)
        else:
            lat, lng = point_on_route(rng.random())
            spots.append((lat, lng))
        when = now - timedelta(days=rng.randint(0, 60), minutes=rng.randint(0, 900))
        write_exif(src, out / (src.stem + ".jpg"), lat, lng, when)
    print(f"Wrote {min(a.n, len(imgs))} geotagged copies to {out} ({len(spots)} distinct spots).")


if __name__ == "__main__":
    main()
