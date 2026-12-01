"""
Steps 1-6 of the graduation rules, adapted to an object-detection dataset:
  1 Load & explore      2 Duplicates        3 Missing (images w/o labels, corrupt)
  4 Outliers (IQR)      5 Visualizations    6 Class imbalance
Run:  python training/eda.py          (report only)
      python training/eda.py --fix    (also delete duplicate images + labels)
Outputs go to reports/eda/
"""
import argparse
import hashlib
from collections import defaultdict
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from utils import ROOT, DATASET, IMG_EXT, make_local_yaml, class_names

OUT = ROOT / "reports" / "eda"
OUT.mkdir(parents=True, exist_ok=True)
SPLITS = ["train", "valid", "test"]
log_lines = []


def log(msg=""):
    print(msg)
    log_lines.append(str(msg))


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(fix):
    yaml_path = make_local_yaml()
    names = class_names(yaml_path)
    log(f"Classes ({len(names)}): {names}")

    # ---------- Step 1: load & explore ----------
    images = {}
    for s in SPLITS:
        d = DATASET / s / "images"
        images[s] = sorted(p for p in d.glob("*") if p.suffix.lower() in IMG_EXT) if d.exists() else []
        log(f"[Step 1] {s}: {len(images[s])} images")

    boxes, sizes = [], []
    problems = defaultdict(lambda: defaultdict(int))
    hashes = defaultdict(list)

    for s in SPLITS:
        for img in images[s]:
            lbl = DATASET / s / "labels" / (img.stem + ".txt")
            try:
                with Image.open(img) as im:
                    w, h = im.size
                    im.verify()
                sizes.append((s, w, h))
            except Exception:
                problems[s]["corrupt"] += 1
                continue
            hashes[md5(img)].append((s, img, lbl))
            # Step 3: "missing values" = missing / empty label files
            if not lbl.exists():
                problems[s]["missing_label"] += 1
                continue
            lines = [l.split() for l in lbl.read_text().strip().splitlines() if l.strip()]
            if not lines:
                problems[s]["empty_label"] += 1
            for p in lines:
                if len(p) < 5:
                    problems[s]["bad_line"] += 1
                    continue
                c = int(float(p[0]))
                xc, yc, bw, bh = map(float, p[1:5])
                boxes.append((s, c, xc, yc, bw, bh, bw * bh))

    df = pd.DataFrame(boxes, columns=["split", "cls", "xc", "yc", "w", "h", "area"])
    df["name"] = df["cls"].map(lambda i: names[i] if i < len(names) else f"?{i}")
    sz = pd.DataFrame(sizes, columns=["split", "w", "h"])
    log(f"[Step 1] total boxes: {len(df)}")
    log(f"[Step 1] unique image sizes: {sz[['w', 'h']].drop_duplicates().shape[0]}")
    log(df.describe().round(4).to_string())

    # ---------- Step 2: duplicates ----------
    dup_groups = [g for g in hashes.values() if len(g) > 1]
    n_dup_files = sum(len(g) - 1 for g in dup_groups)
    total_imgs = sum(len(v) for v in images.values())
    leak = [g for g in dup_groups if len({x[0] for x in g}) > 1]
    log(f"[Step 2] duplicate images: {n_dup_files} ({100 * n_dup_files / max(total_imgs, 1):.2f}%)")
    log(f"[Step 2] duplicate groups crossing splits (data leakage): {len(leak)}")
    for g in dup_groups:
        for s, _, _ in g[1:]:
            problems[s]["duplicate"] += 1
    if fix and n_dup_files:
        removed = 0
        for g in dup_groups:
            for s, img, lbl in g[1:]:  # keep the first, drop the rest
                img.unlink(missing_ok=True)
                lbl.unlink(missing_ok=True)
                removed += 1
        log(f"[Step 2] removed {removed} duplicate image/label pairs")

    # ---------- Step 3: missing ----------
    for s in SPLITS:
        log(f"[Step 3] {s}: {dict(problems[s])}")
    log("[Step 3] Rule: if <5% bad files -> delete them; otherwise investigate the labelling.")

    # ---------- Step 4: outliers (IQR on box area) ----------
    q1, q3 = df["area"].quantile([.25, .75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    out_mask = (df["area"] < lo) | (df["area"] > hi)
    pct = 100 * out_mask.mean()
    log(f"[Step 4] box-area outliers (IQR): {int(out_mask.sum())} ({pct:.2f}%)")
    log("[Step 4] " + ("<5% -> retained (very close / far hand shots are valid)."
                       if pct < 5 else ">=5% -> inspect them visually before deciding."))

    # ---------- Step 6: imbalance ----------
    train_counts = df[df.split == "train"]["name"].value_counts()
    ratio = train_counts.max() / max(train_counts.min(), 1)
    share = 100 * train_counts.min() / train_counts.sum()
    log(f"[Step 6] max/min class ratio in train: {ratio:.2f} | rarest class share: {share:.2f}%")
    log("[Step 6] " + ("IMBALANCED -> oversample rare classes (duplicate their images) or add data."
                       if ratio > 3 else "Balanced enough -> no resampling needed; YOLO augmentation is enough."))

    # ---------- Step 5: visualizations (8 figures) ----------
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(12, 4))
    train_counts.sort_index().plot(kind="bar", color="#d32027")
    plt.title("1) Class distribution (train)"); plt.ylabel("boxes")
    plt.tight_layout(); plt.savefig(OUT / "01_class_balance.png", dpi=130); plt.close()

    plt.figure(figsize=(6, 4))
    pd.Series({s: len(images[s]) for s in SPLITS}).plot(kind="bar", color=["#d32027", "#444", "#999"])
    plt.title("2) Images per split"); plt.tight_layout()
    plt.savefig(OUT / "02_split_sizes.png", dpi=130); plt.close()

    plt.figure(figsize=(7, 4))
    sns.histplot(df["area"], bins=40, kde=True, color="#d32027")
    plt.title("3) Box area distribution (normalized)")
    plt.tight_layout(); plt.savefig(OUT / "03_box_area_hist.png", dpi=130); plt.close()

    plt.figure(figsize=(6, 6))
    plt.hist2d(df["xc"], df["yc"], bins=30, cmap="Reds")
    plt.gca().invert_yaxis(); plt.colorbar(label="count")
    plt.title("4) Box-center heatmap")
    plt.tight_layout(); plt.savefig(OUT / "04_center_heatmap.png", dpi=130); plt.close()

    plt.figure(figsize=(6, 5))
    plt.scatter(df["w"], df["h"], s=6, alpha=.3, color="#d32027")
    plt.xlabel("width"); plt.ylabel("height"); plt.title("5) Box width vs height")
    plt.tight_layout(); plt.savefig(OUT / "05_wh_scatter.png", dpi=130); plt.close()

    plt.figure(figsize=(6, 4))
    sns.boxplot(x=df["area"], color="#f0a0a3")
    plt.title(f"6) Box-area boxplot (outliers: {pct:.1f}%)")
    plt.tight_layout(); plt.savefig(OUT / "06_area_boxplot.png", dpi=130); plt.close()

    plt.figure(figsize=(6, 5))
    size_counts = sz.groupby(["split", "w", "h"]).size().reset_index(name="n")
    sns.scatterplot(data=size_counts, x="w", y="h", hue="split", size="n", sizes=(40, 400))
    plt.title("7) Image sizes"); plt.tight_layout()
    plt.savefig(OUT / "07_image_sizes.png", dpi=130); plt.close()

    cols = ["corrupt", "missing_label", "empty_label", "bad_line", "duplicate"]
    prob_df = pd.DataFrame({s: {c: problems[s].get(c, 0) for c in cols} for s in SPLITS}).T
    plt.figure(figsize=(7, 3.5))
    sns.heatmap(prob_df, annot=True, fmt="d", cmap="Reds")
    plt.title("8) Data problems per split")
    plt.tight_layout(); plt.savefig(OUT / "08_problems_heatmap.png", dpi=130); plt.close()

    (OUT / "summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nSaved figures + summary to {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix", action="store_true", help="delete duplicate images and their labels")
    main(ap.parse_args().fix)
