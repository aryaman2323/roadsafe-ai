"""Shared detection logic used by the API and the batch script."""
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pathlib import Path

from .db import ROOT
from .geolocator import estimate_severity, extract_datetime, extract_gps, save_detection



MODEL_PATH = ROOT / "model" / "best.pt"

# RDD2022 codes and our own class names -> the four project classes
CLASS_MAP = {
    "d00": "longitudinal_crack", "longitudinal_crack": "longitudinal_crack",
    "d10": "transverse_crack",   "transverse_crack": "transverse_crack",
    "d20": "alligator_crack",    "alligator_crack": "alligator_crack",
    "d40": "pothole",            "pothole": "pothole",
}


def normalise_class(name):
    return CLASS_MAP.get(str(name).strip().lower())


class ModelUnavailable(RuntimeError):
    pass


def require_weights():
    if not MODEL_PATH.is_file():
        raise ModelUnavailable("Missing model/best.pt. Install the trained RoadSafe weights and retry.")


def load_model():
    require_weights()
    from ultralytics import YOLO

    try:
        model = YOLO(str(MODEL_PATH))
        names = list(model.names.values())
    except Exception as exc:
        raise ModelUnavailable("Cannot load model/best.pt. Check the checkpoint and Ultralytics version.") from exc
    if model.task != "detect" or not names or not all(normalise_class(n) for n in names):
        raise ModelUnavailable("model/best.pt must be a RoadSafe damage detector.")
    return model


def annotate(result, source, detections, destination):
    # Use the exact decoded frame from inference, including its orientation.
    frame = getattr(result, "orig_img", None)
    if frame is not None:
        image = Image.fromarray(frame[:, :, ::-1].copy())
    else:
        with Image.open(source) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
    draw = ImageDraw.Draw(image)
    stroke = max(2, round(min(image.size) / 300))
    font = ImageFont.load_default(size=min(36, max(12, stroke * 5)))
    for det in detections:
        draw.rectangle(det["bbox"], outline="#ff5228", width=stroke)
    for det in detections:
        box = det["bbox"]
        label = f"{det['class']} {det['confidence']:.1%}"
        _, _, w, h = draw.textbbox((0, 0), label, font=font)
        x = max(0, min(box[0], image.width - w - 6))
        y = max(0, box[1] - h - 6)
        draw.rectangle((x, y, x+w+6, y+h+6), fill="#172238")
        draw.text((x+3, y+2), label, fill="white", font=font)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, "JPEG", quality=92, exif=b"")


def detect_image(model, image_path, conn, min_conf=0.25, fallback_gps=None, annotation_path=None):
    """Run YOLO on one image, store detections, update clusters.

    GPS comes from the photo's EXIF; if that is missing (many apps strip EXIF
    on upload) `fallback_gps=(lat, lng)` from the client is used instead.
    Capture time comes from EXIF DateTimeOriginal, else "now".
    Returns (detections, gps_found).
    """
    gps = extract_gps(image_path) or fallback_gps
    when = extract_datetime(image_path)
    lat, lng = gps if gps else (None, None)

    result = model(str(image_path), conf=min_conf, verbose=False)[0]
    height, width = result.orig_shape

    detections = []
    for box in result.boxes:
        damage_class = normalise_class(model.names[int(box.cls)])
        if damage_class is None:
            continue
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        area = (x2 - x1) * (y2 - y1)
        severity = estimate_severity(area, width * height)
        conf = float(box.conf)
        save_detection(conn, Path(image_path).name, lat, lng,
                       damage_class, conf, severity, area, when)
        detections.append({
            "class": damage_class,
            "bbox": [x1, y1, x2, y2],
            "confidence": round(conf, 3),
            "severity": severity,
            "lat": lat,
            "lng": lng,
        })
    if annotation_path is not None:
        annotate(result, image_path, detections, annotation_path)
    return detections, gps is not None
