import json
import os
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import imagehash
from PIL import Image, ImageFile
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT_DIR = Path(r"C:\Users\prana\agri-vision-ai")
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
CONFIG_DIR = ROOT_DIR / "config"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_SAMPLES = 50
MAX_SAMPLES = 500
VAL_RATIO = 0.15
RANDOM_SEED = 42

EXCLUDE_CROPS = {"raspberry", "blueberry", "squash"}

def is_valid_image(path: Path) -> Tuple[bool, str]:
    try:
        if path.stat().st_size == 0:
            return False, ""
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            if rgb.width < 32 or rgb.height < 32:
                return False, ""
            phash = str(imagehash.phash(rgb))
        return True, phash
    except Exception:
        return False, ""

def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        try:
            os.symlink(src, dst)
        except OSError:
            shutil.copy2(src, dst)

def main():
    random.seed(RANDOM_SEED)
    print("=== GATHERING DATASET FOR ALL INDIAN & CORE CROPS ===")
    
    class_to_files = defaultdict(list)
    seen_phashes = set()

    backup_dir = ROOT_DIR / "data" / "processed_backup"
    source_processed = backup_dir if backup_dir.exists() else PROCESSED_DIR

    # 1. Existing kept processed data (skip excluded crops)
    print(f"[1/3] Ingesting existing verified classes from {source_processed.name} (excluding Raspberry, Blueberry, Squash)...")
    for split in ["train", "val"]:
        split_dir = source_processed / split
        if not split_dir.exists():
            continue
        for cls_dir in split_dir.iterdir():
            if not cls_dir.is_dir():
                continue
            cls_name = cls_dir.name
            crop_name = cls_name.split("___")[0].lower()
            if crop_name in EXCLUDE_CROPS:
                print(f"  Excluding: {cls_name}")
                continue
            for img_p in cls_dir.iterdir():
                if img_p.is_file() and img_p.suffix.lower() in VALID_EXTENSIONS:
                    class_to_files[cls_name].append(img_p)

    print(f"  Loaded {sum(len(v) for v in class_to_files.values())} existing verified images across {len(class_to_files)} classes.")

    # 2. Ingest all new crops from data/raw
    print("\n[2/3] Ingesting newly downloaded Indian crops from data/raw...")
    for cls_dir in RAW_DIR.iterdir():
        if not cls_dir.is_dir() or cls_dir.name == "plantwild":
            continue
        cls_name = cls_dir.name
        crop_name = cls_name.split("___")[0].lower()
        if crop_name in EXCLUDE_CROPS:
            continue
        for img_p in tqdm(list(cls_dir.glob("*.*")), desc=f"Scanning {cls_name}"):
            if img_p.is_file() and img_p.suffix.lower() in VALID_EXTENSIONS:
                valid, phash = is_valid_image(img_p)
                if valid and phash not in seen_phashes:
                    seen_phashes.add(phash)
                    class_to_files[cls_name].append(img_p)

    # Retain classes with at least 15 images
    final_classes = sorted([c for c, files in class_to_files.items() if len(files) >= 15])
    print(f"\n[3/3] Total Retained Unified Classes: {len(final_classes)}")
    
    # Ensure fresh processed train and val directories
    train_dest = PROCESSED_DIR / "train"
    val_dest = PROCESSED_DIR / "val"
    train_dest.mkdir(parents=True, exist_ok=True)
    val_dest.mkdir(parents=True, exist_ok=True)

    total_train = 0
    total_val = 0

    for cls in tqdm(final_classes, desc="Balancing & Splitting 85/15"):
        files = class_to_files[cls]
        random.shuffle(files)
        val_count = max(2, int(len(files) * VAL_RATIO))
        val_files = files[:val_count]
        train_files = files[val_count:]

        if len(train_files) > MAX_SAMPLES:
            train_files = train_files[:MAX_SAMPLES]
        elif len(train_files) < MIN_SAMPLES and len(train_files) > 0:
            repeats = (MIN_SAMPLES // len(train_files)) + 1
            train_files = (train_files * repeats)[:MIN_SAMPLES]

        for idx, src in enumerate(train_files):
            dst = train_dest / cls / f"{idx:05d}_{src.name}"
            link_or_copy(src, dst)
            total_train += 1

        for idx, src in enumerate(val_files):
            dst = val_dest / cls / f"{idx:05d}_{src.name}"
            link_or_copy(src, dst)
            total_val += 1

    print(f"\nDataset Ready:")
    print(f"  • Train: {total_train} images")
    print(f"  • Val: {total_val} images")
    print(f"  • Classes: {len(final_classes)}")

    # Update labels.json
    labels_payload = {
        "num_classes": len(final_classes),
        "id2label": {str(i): c for i, c in enumerate(final_classes)},
        "label2id": {c: i for i, c in enumerate(final_classes)},
    }
    with open(CONFIG_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels_payload, f, indent=2)
    print(f"Saved updated config/labels.json with {len(final_classes)} classes.")

if __name__ == "__main__":
    main()
