import hashlib
import json
import os
import random
import re
import shutil
import tarfile
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageFile
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
CONFIG_DIR = ROOT_DIR / "config"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_SAMPLES_PER_CLASS = 80
MAX_SAMPLES_PER_CLASS = 1200
VAL_RATIO = 0.15
RANDOM_SEED = 42

SYNONYM_MAP = {
    "corn_(maize)": "Maize",
    "corn": "Maize",
    "maize": "Maize",
    "pepper,_bell": "Pepper",
    "bell_pepper": "Pepper",
    "cherry_(including_sour)": "Cherry",
    "rice": "Rice",
    "wheat": "Wheat",
    "tomato": "Tomato",
    "potato": "Potato",
    "cotton": "Cotton",
    "mango": "Mango",
    "apple": "Apple",
    "grape": "Grape",
    "peach": "Peach",
    "strawberry": "Strawberry",
    "soybean": "Soybean",
    "squash": "Squash",
    "orange": "Citrus",
    "citrus": "Citrus",
    "banana": "Banana",
    "sugarcane": "Sugarcane",
}

CONDITION_CLEANUPS = {
    "early_blight": "Early_Blight",
    "late_blight": "Late_Blight",
    "leaf_mold": "Leaf_Mold",
    "septoria_leaf_spot": "Septoria_Leaf_Spot",
    "bacterial_spot": "Bacterial_Spot",
    "bacterial_blight": "Bacterial_Blight",
    "yellow_leaf_curl_virus": "Yellow_Leaf_Curl_Virus",
    "leaf_curl_virus": "Leaf_Curl_Virus",
    "mosaic_virus": "Mosaic_Virus",
    "target_spot": "Target_Spot",
    "powdery_mildew": "Powdery_Mildew",
    "downy_mildew": "Downy_Mildew",
    "common_rust": "Common_Rust",
    "yellow_rust": "Yellow_Rust",
    "brown_rust": "Brown_Rust",
    "leaf_blast": "Blast",
    "blast": "Blast",
    "anthracnose": "Anthracnose",
    "nitrogen_deficiency": "Nitrogen_Deficiency",
    "potassium_deficiency": "Potassium_Deficiency",
    "phosphorus_deficiency": "Phosphorus_Deficiency",
    "iron_deficiency": "Iron_Deficiency",
    "healthy": "Healthy",
}


def standardize_class_name(raw_folder_name: str) -> str:
    name = raw_folder_name.strip().lower()
    if any(tok in name for tok in ["not_a_leaf", "background", "non_leaf", "negative"]):
        return "Not_A_Leaf"

    name = name.replace("___", "__SPLIT__").replace(" - ", "__SPLIT__").replace(" ", "_")
    name = re.sub(r"[^a-z0-9_()]+", "_", name)

    if "__SPLIT__" in name:
        crop_part, cond_part = name.split("__SPLIT__", 1)
    else:
        matched_crop = None
        for key in sorted(SYNONYM_MAP.keys(), key=len, reverse=True):
            if name.startswith(key + "_") or name == key:
                matched_crop = key
                break
        if matched_crop:
            crop_part = matched_crop
            cond_part = name[len(matched_crop):].lstrip("_") or "Healthy"
        else:
            parts = name.split("_", 1)
            crop_part = parts[0]
            cond_part = parts[1] if len(parts) > 1 else "Unknown_Condition"

    crop_clean = SYNONYM_MAP.get(crop_part.strip("_"), crop_part.strip("_").title())
    cond_key = cond_part.strip("_").lower()
    cond_clean = CONDITION_CLEANUPS.get(
        cond_key,
        "_".join(w.capitalize() for w in re.split(r"_+", cond_key) if w),
    )
    if not cond_clean:
        cond_clean = "Healthy"
    return f"{crop_clean}___{cond_clean}"


def download_kaggle_datasets() -> List[Path]:
    import kagglehub

    kaggle_slugs = [
        "abdallahalidev/plantvillage-dataset",
    ]
    downloaded_dirs = []
    for slug in kaggle_slugs:
        try:
            print(f"[INFO] Loading Kaggle dataset: {slug}")
            path = Path(kagglehub.dataset_download(slug))
            downloaded_dirs.append(path)
        except Exception as exc:
            print(f"[WARN] Could not download {slug} via kagglehub: {exc}")
    return downloaded_dirs


def download_hf_plantwild() -> Path:
    out_dir = RAW_DIR / "plantwild"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def build_not_a_leaf_subset(target_count: int = 800) -> Path:
    neg_dir = RAW_DIR / "Not_A_Leaf"
    neg_dir.mkdir(parents=True, exist_ok=True)
    existing = list(neg_dir.glob("*.jpg"))
    if len(existing) >= target_count:
        return neg_dir

    print(f"[INFO] Generating {target_count} diverse Not_A_Leaf negative samples...")
    rng = np.random.default_rng(RANDOM_SEED + 1)
    saved = len(existing)
    palettes = [
        np.array([120, 85, 55], dtype=np.int16),    # Soil brown
        np.array([80, 80, 80], dtype=np.int16),      # Concrete / rock gray
        np.array([180, 160, 130], dtype=np.int16),  # Sand / dry earth
        np.array([135, 206, 235], dtype=np.int16),  # Sky blue
        np.array([150, 110, 80], dtype=np.int16),   # Wood / bench
        np.array([210, 210, 210], dtype=np.int16),  # Paper / background sheet
        np.array([40, 40, 40], dtype=np.int16),      # Dark shadow / mulch
    ]

    while saved < target_count:
        mode = saved % 5
        if mode == 0:
            # Multi-frequency noise
            arr = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
        elif mode == 1:
            # Textured soil/background with natural variation
            base = palettes[saved % len(palettes)]
            noise = rng.integers(-35, 35, (256, 256, 3), dtype=np.int16)
            arr = np.clip(base + noise, 0, 255).astype(np.uint8)
        elif mode == 2:
            # Linear daylight gradient
            grad = np.linspace(rng.integers(50, 120), rng.integers(180, 255), 256, dtype=np.uint8)
            arr = np.stack([grad, grad, grad], axis=-1)
        elif mode == 3:
            # Smooth blur / cloth surface simulation
            base_color = rng.integers(60, 200, (1, 1, 3), dtype=np.int16)
            smooth = base_color + rng.integers(-15, 15, (256, 256, 3), dtype=np.int16)
            arr = np.clip(smooth, 0, 255).astype(np.uint8)
        else:
            # High-contrast edge texture (simulating ground debris)
            canvas = np.zeros((256, 256, 3), dtype=np.uint8)
            for _ in range(8):
                pt1 = (int(rng.integers(0, 256)), int(rng.integers(0, 256)))
                pt2 = (int(rng.integers(0, 256)), int(rng.integers(0, 256)))
                color = tuple(int(x) for x in rng.integers(50, 220, 3))
                cv2.line(canvas, pt1, pt2, color, thickness=int(rng.integers(2, 8)))
            arr = canvas

        Image.fromarray(arr).save(neg_dir / f"neg_{saved:05d}.jpg", "JPEG", quality=88)
        saved += 1
    return neg_dir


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


def generate_advisory_entry(label: str) -> Dict[str, str]:
    if label == "Not_A_Leaf":
        return {
            "crop": "Unknown",
            "condition": "Not a Leaf / Background",
            "symptoms": "No clear plant leaf detected in the frame.",
            "organic_remedy": "Retake the photograph focusing closely on a single affected leaf against a plain background.",
            "chemical_remedy": "Not applicable.",
            "prevention": "Ensure good daylight, avoid motion blur, and fill 60-80% of the camera frame with the leaf.",
        }

    crop, cond = label.split("___", 1)
    cond_readable = cond.replace("_", " ")
    lower_cond = cond.lower()

    if "healthy" in lower_cond:
        return {
            "crop": crop,
            "condition": "Healthy",
            "symptoms": "Uniform green foliage with no visible lesions, chlorosis, mold, or pest damage.",
            "organic_remedy": "No treatment required. Maintain balanced compost and soil moisture.",
            "chemical_remedy": "No chemical spray required.",
            "prevention": "Continue regular field scouting, balanced fertilization, and drip or base-level irrigation.",
        }
    if any(k in lower_cond for k in ["blight", "spot", "rust", "mildew", "blast", "anthracnose", "scab", "mold"]):
        return {
            "crop": crop,
            "condition": cond_readable,
            "symptoms": f"Typical {cond_readable.lower()} lesions, discoloration, or fungal sporulation on {crop} foliage.",
            "organic_remedy": "Remove heavily infected leaves immediately. Apply neem oil (3-5 ml/L) or copper oxychloride / Trichoderma bio-fungicide.",
            "chemical_remedy": "Apply label-recommended Mancozeb (2 g/L), Azoxystrobin, or Chlorothalonil on a 7-10 day preventive interval.",
            "prevention": "Avoid overhead watering, widen plant spacing for airflow, practice 2-3 year crop rotation, and burn/bury infected debris.",
        }
    if any(k in lower_cond for k in ["virus", "mosaic", "curl"]):
        return {
            "crop": crop,
            "condition": cond_readable,
            "symptoms": f"Mottling, vein clearing, puckering, or upward curling characteristic of {cond_readable.lower()} on {crop}.",
            "organic_remedy": "Uproot and destroy infected plants to halt spread. Control whiteflies/aphids using yellow sticky traps and neem oil.",
            "chemical_remedy": "No chemical cures viral infections; control insect vectors with Imidacloprid or Thiamethoxam per local guidelines.",
            "prevention": "Plant certified virus-resistant seeds, remove nearby weed hosts, and disinfect pruning tools.",
        }
    if "deficiency" in lower_cond:
        return {
            "crop": crop,
            "condition": cond_readable,
            "symptoms": f"Chlorosis, interveinal yellowing, or stunted growth indicating {cond_readable.lower()} in {crop}.",
            "organic_remedy": "Apply well-rotted compost, vermicompost, or seaweed/fish emulsion foliar feed.",
            "chemical_remedy": "Apply targeted NPK or chelated micronutrient foliar spray based on a soil test.",
            "prevention": "Conduct seasonal soil pH and nutrient testing and maintain consistent soil moisture.",
        }
    return {
        "crop": crop,
        "condition": cond_readable,
        "symptoms": f"Visible foliar stress or pest/pathogen damage consistent with {cond_readable.lower()} on {crop}.",
        "organic_remedy": "Prune affected leaves, apply neem oil or insecticidal soap, and improve canopy ventilation.",
        "chemical_remedy": "Consult a local agricultural extension officer for targeted crop-specific pesticide selection.",
        "prevention": "Maintain field sanitation, monitor weekly, and use resistant varieties.",
    }


def main():
    random.seed(RANDOM_SEED)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    source_roots = download_kaggle_datasets()
    source_roots.append(download_hf_plantwild())
    source_roots.append(build_not_a_leaf_subset(target_count=800))

    class_to_files: Dict[str, List[Path]] = defaultdict(list)
    seen_phashes = set()

    print("[INFO] Scanning, validating, and deduplicating images...")
    for root in source_roots:
        if not root.exists():
            continue
        all_imgs = [p for p in root.rglob("*") if p.suffix.lower() in VALID_EXTENSIONS]
        for img_path in tqdm(all_imgs, desc=f"Cleaning {root.name}"):
            parent_name = img_path.parent.name
            if parent_name.lower() in {"train", "val", "valid", "test", "color", "segmented", "grayscale"}:
                continue
            if any(p.lower() in {"segmented", "grayscale"} for p in img_path.parts):
                continue
            std_class = standardize_class_name(parent_name)
            valid, phash = is_valid_image(img_path)
            if not valid or phash in seen_phashes:
                continue
            seen_phashes.add(phash)
            class_to_files[std_class].append(img_path)

    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)
    (PROCESSED_DIR / "train").mkdir(parents=True, exist_ok=True)
    (PROCESSED_DIR / "val").mkdir(parents=True, exist_ok=True)

    final_classes = sorted([c for c, files in class_to_files.items() if len(files) >= 10])
    print(f"[INFO] Retained {len(final_classes)} unified classes after cleaning & deduplication.")

    for cls in tqdm(final_classes, desc="Balancing & Splitting 85/15"):
        files = class_to_files[cls]
        random.shuffle(files)
        val_count = max(1, int(len(files) * VAL_RATIO))
        val_files = files[:val_count]
        train_files = files[val_count:]

        if len(train_files) > MAX_SAMPLES_PER_CLASS:
            train_files = train_files[:MAX_SAMPLES_PER_CLASS]
        elif len(train_files) < MIN_SAMPLES_PER_CLASS:
            repeats = (MIN_SAMPLES_PER_CLASS // len(train_files)) + 1
            train_files = (train_files * repeats)[:MIN_SAMPLES_PER_CLASS]

        for idx, src in enumerate(train_files):
            dst = PROCESSED_DIR / "train" / cls / f"{idx:05d}_{src.name}"
            link_or_copy(src, dst)
        for idx, src in enumerate(val_files):
            dst = PROCESSED_DIR / "val" / cls / f"{idx:05d}_{src.name}"
            link_or_copy(src, dst)

    labels_payload = {
        "num_classes": len(final_classes),
        "id2label": {str(i): c for i, c in enumerate(final_classes)},
        "label2id": {c: i for i, c in enumerate(final_classes)},
    }
    with open(CONFIG_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels_payload, f, indent=2)

    advisory_db = {c: generate_advisory_entry(c) for c in final_classes}
    with open(CONFIG_DIR / "advisory_db.json", "w", encoding="utf-8") as f:
        json.dump(advisory_db, f, indent=2)

    print(f"[DONE] Saved {CONFIG_DIR / 'labels.json'} and {CONFIG_DIR / 'advisory_db.json'}")


if __name__ == "__main__":
    main()
