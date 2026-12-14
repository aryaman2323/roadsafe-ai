"""Download RDD2022 (India subset) and convert it to YOLO format for training.

    python -m scripts.prepare_dataset                       # download + convert
    python -m scripts.prepare_dataset --zip RDD2022_India.zip   # zip you already have
    python -m scripts.prepare_dataset --src path/to/India       # already extracted
    python -m scripts.prepare_dataset --only-potholes           # single-class model

RDD2022 annotations are Pascal VOC XML; YOLOv8 needs normalised .txt labels.
Output (git-ignored):  data/rdd2022_india/{images,labels}/{train,val}/ + data.yaml

Dataset: Arya et al., "RDD2022", Geoscience Data Journal 2024, CC BY-SA 4.0.
Please cite it in your report. Note: the images carry NO GPS data.
"""
import argparse
import hashlib
import shutil
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
URL = ("https://bigdatacup.s3.ap-northeast-1.amazonaws.com/2022/CRDDC2022/RDD2022/"
       "Country_Specific_Data_CRDDC2022/RDD2022_India.zip")
OUT_DIR = ROOT / "data" / "rdd2022_india"
IMG_EXT = {".jpg", ".jpeg", ".png"}

# RDD2022 code -> class name. Order = YOLO class id. Must match backend/pipeline.py CLASS_MAP.
CLASSES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]
CODE_TO_ID = {"D00": 0, "D10": 1, "D20": 2, "D40": 3}


def download(url, dest):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Using existing {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")

    def hook(blocks, size, total):
        if total > 0:
            pct = min(100, blocks * size * 100 // total)
            print(f"\r  downloading... {pct}%", end="", flush=True)

    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, part, hook)
    part.rename(dest)
    print()
    return dest


def parse_voc(xml_path):
    """-> (width, height, [(code, xmin, ymin, xmax, ymax), ...])"""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w, h = int(float(size.findtext("width"))), int(float(size.findtext("height")))
    boxes = []
    for obj in root.iter("object"):
        bb = obj.find("bndbox")
        boxes.append((obj.findtext("name", "").strip().upper(),
                      *(float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))))
    return w, h, boxes


def to_yolo(xmin, ymin, xmax, ymax, w, h):
    """Pixel box -> normalised (cx, cy, bw, bh), clamped to the image. None if degenerate."""
    xmin, xmax = max(0.0, xmin), min(float(w), xmax)
    ymin, ymax = max(0.0, ymin), min(float(h), ymax)
    if xmax - xmin < 2 or ymax - ymin < 2:
        return None
    return ((xmin + xmax) / 2 / w, (ymin + ymax) / 2 / h,
            (xmax - xmin) / w, (ymax - ymin) / h)


def is_val(stem, val_pct):
    """Deterministic split so re-running never reshuffles images between train/val."""
    return int(hashlib.md5(stem.encode()).hexdigest(), 16) % 100 < val_pct


def convert(src, out_dir=OUT_DIR, val_pct=15, only_potholes=False):
    src, out_dir = Path(src), Path(out_dir)
    images = {p.stem: p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT}
    xmls = sorted(src.rglob("*.xml"))
    if not xmls:
        raise SystemExit(f"No .xml annotations found under {src}. "
                         "Point --src at the extracted India folder.")

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    ids = {"pothole": 0} if only_potholes else None
    names = ["pothole"] if only_potholes else CLASSES
    counts = {"train": Counter(), "val": Counter()}
    images_n = Counter()
    skipped_labels, missing_img = Counter(), 0

    for xml in xmls:
        img = images.get(xml.stem)
        if img is None:
            missing_img += 1
            continue
        w, h, boxes = parse_voc(xml)
        lines = []
        for code, *px in boxes:
            cid = CODE_TO_ID.get(code)
            if cid is None:
                skipped_labels[code] += 1
                continue
            if only_potholes:
                if CLASSES[cid] != "pothole":
                    continue
                cid = 0
            yb = to_yolo(*px, w, h)
            if yb is None:
                continue
            lines.append(f"{cid} " + " ".join(f"{v:.6f}" for v in yb))

        split = "val" if is_val(xml.stem, val_pct) else "train"
        shutil.copy2(img, out_dir / "images" / split / img.name)
        # images with no usable boxes are kept with an empty label file = background negatives
        (out_dir / "labels" / split / f"{xml.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        images_n[split] += 1
        for ln in lines:
            counts[split][names[int(ln.split()[0])]] += 1

    yaml = [f"path: {out_dir.resolve().as_posix()}", "train: images/train", "val: images/val", "names:"]
    yaml += [f"  {i}: {n}" for i, n in enumerate(names)]
    (out_dir / "data.yaml").write_text("\n".join(yaml) + "\n")

    print(f"\nImages  train={images_n['train']}  val={images_n['val']}")
    for split in ("train", "val"):
        print(f"{split:5s} boxes:", dict(counts[split]))
    if skipped_labels:
        print("Skipped label codes (not in the 4 project classes):", dict(skipped_labels))
    if missing_img:
        print(f"Warning: {missing_img} xml files had no matching image.")
    print(f"\nWrote {out_dir / 'data.yaml'}")
    return images_n, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", help="path to an already-downloaded RDD2022_India.zip")
    ap.add_argument("--src", help="path to an already-extracted India folder")
    ap.add_argument("--val-pct", type=int, default=15)
    ap.add_argument("--only-potholes", action="store_true", help="train a single-class pothole model")
    a = ap.parse_args()

    if a.src:
        src = Path(a.src)
    else:
        zpath = Path(a.zip) if a.zip else download(URL, ROOT / "data" / "RDD2022_India.zip")
        src = ROOT / "data" / "_rdd_raw"
        print(f"Extracting {zpath} ...")
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(src)
    convert(src, val_pct=a.val_pct, only_potholes=a.only_potholes)


if __name__ == "__main__":
    sys.exit(main())
