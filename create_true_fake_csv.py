#!/usr/bin/env python3
"""
True/Fake Dataset CSV Generator

This script generates a CSV file for training deepfake detection models.
All image paths in the output CSV are relative to the ./datasets root directory.

Output format:
    image_path,class,split
    synthbuster/dalle3/xxx.png,1,train
    COCO/train2017/xxx.jpg,0,val

Where:
    - image_path: Relative path to image from ./datasets root
    - class: 0 for real images, 1 for fake/synthetic images
    - split: 'train' or 'val' based on train_ratio
"""

import csv
import math
from pathlib import Path
from typing import Sequence
import click
from tqdm import tqdm

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

# Key: All paths are relative to this root directory
DATASETS_ROOT = Path("./datasets").resolve()

def iter_images(root: Path):
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            yield p

def list_images(root: Path, desc: str):
    return sorted(list[Path](tqdm[Path](iter_images(root), desc=desc, unit="img")))

def make_relative_to_datasets(path: Path) -> str:
    """Convert path to a POSIX path relative to ./datasets"""
    try:
        return path.resolve().relative_to(DATASETS_ROOT).as_posix()
    except ValueError:
        # If path is not under datasets (rare case), raise error
        raise click.ClickException(
            f"Error: Image path is not under datasets root directory!\n"
            f"   Image path: {path}\n"
            f"   Datasets root: {DATASETS_ROOT}\n"
            f"   Please ensure all data is under ./datasets/"
        )

def split_paths(paths: Sequence[Path], ratio: float):
    n = len(paths)
    if n == 0: return [], []
    train_cnt = max(1, math.floor(n * ratio))
    if train_cnt == n and n > 1:
        train_cnt -= 1
    return paths[:train_cnt], paths[train_cnt:]

def build_entries(paths: Sequence[Path], label: int, ratio: float):
    train_p, val_p = split_paths(paths, ratio)
    entries = []
    for p in train_p:
        entries.append({"image": make_relative_to_datasets(p), "class": label, "split": "train"})
    for p in val_p:
        entries.append({"image": make_relative_to_datasets(p), "class": label, "split": "val"})
    return entries

def sample_coco(train_dir: Path, val_dir: Path, n: int):
    train_imgs = list_images(train_dir, "Scanning COCO train2017")
    val_imgs   = list_images(val_dir,   "Scanning COCO val2017")
    all_real = train_imgs + val_imgs
    if len(all_real) < n:
        raise click.ClickException(f"COCO images insufficient: need {n}, only {len(all_real)} available")
    return all_real[:n]

@click.command()
@click.option("--fake_dir",   required=True,  type=click.Path(exists=True, file_okay=False, path_type=Path), help="Fake data root directory (e.g., ./datasets/synthbuster/dalle3 or ./datasets/stable-diffusion-3)")
@click.option("--coco_train", default=Path("./datasets/COCO/train2017"), type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--coco_val",   default=Path("./datasets/COCO/val2017"),   type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--output",     default=Path("./data/train.csv"), type=click.Path(dir_okay=False, path_type=Path))
@click.option("--train_ratio", default=0.8, type=click.FloatRange(0.01, 0.99))
def main(fake_dir: Path, coco_train: Path, coco_val: Path, output: Path, train_ratio: float):
    output.parent.mkdir(parents=True, exist_ok=True)

    print("True/Fake CSV Generator (paths relative to datasets/)".center(70, "="))
    print(f"Fake directory  → {fake_dir}")
    print(f"Datasets root   → {DATASETS_ROOT}")
    print(f"Output CSV      → {output}")

    # 1. Scan fake images
    fake_images = list_images(fake_dir, "Scanning fake images (recursive)")
    print(f"Found fake images: {len(fake_images)}")

    # 2. Sample real images
    real_images = sample_coco(coco_train, coco_val, len(fake_images))
    print(f"Sampled real images: {len(real_images)}")

    # 3. Build entries (all paths relative to datasets/)
    entries = []
    entries += build_entries(fake_images, label=1, ratio=train_ratio)
    entries += build_entries(real_images,  label=0, ratio=train_ratio)

    # 4. Write CSV
    with output.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image", "class", "split"])
        w.writeheader()
        w.writerows(entries)

    print(f"\nSuccess! {len(entries)} records written to:")
    print(f"   {output}")
    print(f"   Example paths:")
    print(f"   {entries[0]['image']}")
    print(f"   {entries[-1]['image']}")
    print("CSV file is ready for training pipeline.")

if __name__ == "__main__":
    main()