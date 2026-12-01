"""Shared helpers."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def make_local_yaml(dataset_dir: Path = DATASET) -> Path:
    """Roboflow's data.yaml uses relative paths that often break.
    This writes dataset/data_local.yaml with absolute, correct paths."""
    src = dataset_dir / "data.yaml"
    with open(src, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    split_dirs = {}
    for key, candidates in {"train": ["train"], "val": ["valid", "val"], "test": ["test"]}.items():
        for c in candidates:
            if (dataset_dir / c / "images").exists():
                split_dirs[key] = f"{c}/images"
                break

    cfg["path"] = str(dataset_dir.resolve())
    cfg.update(split_dirs)
    out = dataset_dir / "data_local.yaml"
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return out


def class_names(yaml_path: Path):
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    names = cfg["names"]
    if isinstance(names, dict):
        return [names[k] for k in sorted(names)]
    return list(names)
