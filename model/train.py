"""Train YOLOv8 on the prepared RDD2022-India data and install the result as model/best.pt.

    python -m scripts.prepare_dataset
    python -m model.train                        # 50 epochs, yolov8n
    python -m model.train --fraction 0.1 --epochs 3   # quick smoke test on a CPU

A GPU is strongly recommended (Colab / Kaggle free tier works: upload the repo,
run the two commands above, download model/best.pt).
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "rdd2022_india" / "data.yaml"))
    ap.add_argument("--base", default="yolov8n.pt", help="start weights (yolov8s.pt = more accurate, slower)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--fraction", type=float, default=1.0, help="use only this share of the train set")
    ap.add_argument("--device", default=None, help="0 for first GPU, 'cpu' to force CPU")
    a = ap.parse_args()

    if not Path(a.data).exists():
        raise SystemExit(f"{a.data} not found. Run:  python -m scripts.prepare_dataset")

    from ultralytics import YOLO

    model = YOLO(a.base)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                fraction=a.fraction, device=a.device, patience=10,
                project=str(ROOT / "runs"), name="roadsafe", exist_ok=True)

    best = Path(model.trainer.best)
    dest = ROOT / "model" / "best.pt"
    shutil.copy2(best, dest)
    print(f"\nInstalled {dest}")

    metrics = YOLO(str(dest)).val(data=a.data, imgsz=a.imgsz, device=a.device)
    print(f"\nmAP@50 = {metrics.box.map50:.3f}   mAP@50-95 = {metrics.box.map:.3f}")
    for i, name in metrics.names.items():
        print(f"  {name:20s} mAP@50-95 = {metrics.box.maps[i]:.3f}")
    print("Put these numbers in your report; also note the per-class imbalance.")


if __name__ == "__main__":
    main()
