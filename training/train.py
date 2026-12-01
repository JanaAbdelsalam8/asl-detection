"""
Train YOLOv8 on the ASL dataset.
  Baseline model : python training/train.py --baseline
  Final model    : python training/train.py
Overfitting controls (Step 7): early stopping (patience), weight decay (L2),
augmentation, validation every epoch + learning curves (see evaluate.py).
"""
import argparse
import shutil
from ultralytics import YOLO
from utils import ROOT, make_local_yaml

MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", action="store_true", help="small/fast baseline run")
    ap.add_argument("--model", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    data_yaml = make_local_yaml()

    if args.baseline:
        name, model_name, epochs = "asl_baseline", args.model or "yolov8n.pt", args.epochs or 10
        extra = {}  # default settings, short training
    else:
        name, model_name, epochs = "asl_final", args.model or "yolov8s.pt", args.epochs or 50
        extra = dict(
            patience=15,          # early stopping -> fights overfitting
            weight_decay=0.001,   # L2 regularization
            fliplr=0.0,           # do NOT mirror signs (changes the letter's meaning)
            degrees=10, translate=0.1, scale=0.4,
            hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
            cos_lr=True,
        )

    model = YOLO(model_name)
    model.train(
        data=str(data_yaml), epochs=epochs, imgsz=args.imgsz, batch=args.batch,
        project=str(ROOT / "runs"), name=name, exist_ok=True, plots=True, **extra,
    )

    best = model.trainer.best
    target = MODELS / ("asl_baseline.pt" if args.baseline else "asl_best.pt")
    shutil.copy(best, target)
    print(f"Training finished successfully! Model saved to {target}")


if __name__ == "__main__":
    main()
