"""
Steps 7-8: learning curves, metrics on the TEST split, confusion matrix,
and baseline vs final comparison.
Run:  python training/evaluate.py
Outputs -> reports/eval/
"""
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO
from utils import ROOT, make_local_yaml

OUT = ROOT / "reports" / "eval"
OUT.mkdir(parents=True, exist_ok=True)


def learning_curves(run_name):
    csv = ROOT / "runs" / run_name / "results.csv"
    if not csv.exists():
        print(f"No results.csv for {run_name}, skipping curves")
        return
    d = pd.read_csv(csv)
    d.columns = [c.strip() for c in d.columns]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for a, k in zip(ax, ["box_loss", "cls_loss", "dfl_loss"]):
        a.plot(d["epoch"], d[f"train/{k}"], label="train")
        a.plot(d["epoch"], d[f"val/{k}"], label="val")
        a.set_title(f"{run_name}: {k}"); a.set_xlabel("epoch"); a.legend()
    plt.tight_layout(); plt.savefig(OUT / f"learning_curves_{run_name}.png", dpi=130); plt.close()

    gap = d["val/box_loss"].iloc[-1] - d["train/box_loss"].iloc[-1]
    print(f"[{run_name}] final val-train box-loss gap: {gap:.4f} "
          f"({'possible overfitting' if gap > 0.5 else 'healthy'})")


def evaluate(model_path, tag, data_yaml):
    m = YOLO(str(model_path))
    r = m.val(data=str(data_yaml), split="test", plots=True,
              project=str(OUT), name=f"test_{tag}", exist_ok=True)
    p, rec = float(r.box.mp), float(r.box.mr)
    return {
        "model": tag,
        "precision": p,
        "recall": rec,
        "f1": 2 * p * rec / (p + rec + 1e-9),
        "mAP50": float(r.box.map50),
        "mAP50-95": float(r.box.map),
    }


def main():
    data_yaml = make_local_yaml()
    for run in ["asl_baseline", "asl_final"]:
        learning_curves(run)

    rows = []
    for tag, path in [("baseline", ROOT / "models" / "asl_baseline.pt"),
                      ("final", ROOT / "models" / "asl_best.pt")]:
        if path.exists():
            rows.append(evaluate(path, tag, data_yaml))
        else:
            print(f"Missing {path}, skipped")

    res = pd.DataFrame(rows).set_index("model")
    print(res.round(4))
    res.round(4).to_csv(OUT / "baseline_vs_final.csv")

    res.T.plot(kind="bar", figsize=(8, 4), color=["#999", "#d32027"][: len(res)])
    plt.title("Baseline vs Final (test set)"); plt.ylim(0, 1.05); plt.xticks(rotation=0)
    plt.tight_layout(); plt.savefig(OUT / "baseline_vs_final.png", dpi=130); plt.close()
    print(f"\nConfusion matrices are in {OUT}/test_<model>/confusion_matrix.png")


if __name__ == "__main__":
    main()
