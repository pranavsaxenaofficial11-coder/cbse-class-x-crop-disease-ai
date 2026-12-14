import os
import time
from datetime import datetime, timedelta
from pathlib import Path
import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
USERS_DIR = ROOT_DIR / "data" / "users"
ACTIVE_DIR = ROOT_DIR / "data" / "active_learning"
LOG_FILE = ROOT_DIR / "data" / "cleanup_audit.log"

def compute_phash(img_path: Path) -> Optional[int]:
    try:
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        resized = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
        dct = cv2.dct(np.float32(resized))
        dct_low = dct[:8, :8]
        median = np.median(dct_low)
        binary = dct_low > median
        hash_val = 0
        for bit in binary.flatten():
            hash_val = (hash_val << 1) | int(bit)
        return hash_val
    except Exception:
        return None

def hamming_dist(h1: int, h2: int) -> int:
    return bin(h1 ^ h2).count("1")

def run_weekly_cleanup(days_to_keep: int = 7):
    cutoff_time = time.time() - (days_to_keep * 86400)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    
    removed_duplicates = 0
    removed_aged = 0

    log_entries = [f"\n=== WEEKLY CLEANUP RUN: {datetime.now().isoformat()} ==="]

    # 1. Deduplicate & Purge in data/users/*/images
    seen_hashes = {}
    if USERS_DIR.exists():
        for user_folder in USERS_DIR.iterdir():
            if not user_folder.is_dir():
                continue
            img_dir = user_folder / "images"
            if not img_dir.exists():
                continue

            for img_file in list(img_dir.glob("*.jpg")):
                mtime = img_file.stat().st_mtime
                # Remove files older than cutoff
                if mtime < cutoff_time:
                    img_file.unlink()
                    removed_aged += 1
                    log_entries.append(f"[AGED REMOVED] {img_file.relative_to(ROOT_DIR)} (age > {days_to_keep}d)")
                    continue

                # Check pHash duplicate
                h = compute_phash(img_file)
                if h is not None:
                    is_dup = False
                    for existing_hash, existing_path in seen_hashes.items():
                        if hamming_dist(h, existing_hash) <= 4:
                            is_dup = True
                            img_file.unlink()
                            removed_duplicates += 1
                            log_entries.append(f"[DUP REMOVED] {img_file.name} duplicate of {existing_path.name}")
                            break
                    if not is_dup:
                        seen_hashes[h] = img_file

    # 2. Clean temporary unverified staged files in data/active_learning/staged
    staged_dir = ACTIVE_DIR / "staged"
    if staged_dir.exists():
        for f in list(staged_dir.glob("*.jpg")):
            if f.stat().st_mtime < cutoff_time:
                f.unlink()
                removed_aged += 1
                log_entries.append(f"[STAGED EXPIRED] {f.name}")

    summary = (
        f"[COMPLETE] Weekly Maintenance Purged: {removed_aged} aged files (>7 days) "
        f"and {removed_duplicates} duplicate/copied photos."
    )
    log_entries.append(summary)
    print(summary)

    with open(LOG_FILE, "a", encoding="utf-8") as lf:
        lf.write("\n".join(log_entries) + "\n")

if __name__ == "__main__":
    from typing import Optional
    run_weekly_cleanup(days_to_keep=7)
