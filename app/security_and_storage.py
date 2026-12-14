import re
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from fastapi import HTTPException, Request

ROOT_DIR = Path(__file__).resolve().parent.parent
USERS_DIR = ROOT_DIR / "data" / "users"
USERS_DIR.mkdir(parents=True, exist_ok=True)

# === 1. PROMPT INJECTION & INPUT SANITIZATION ===
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|above|prior)\s+instructions?",
    r"system\s*prompt",
    r"you\s+are\s+now\s+a",
    r"as\s+an\s+ai\s+language\s+model",
    r"jailbreak",
    r"<script[\s\S]*?>[\s\S]*?<\/script>",
    r"javascript:",
    r"(\.\.[\/\\])+", # Path traversal
    r"exec\s*\(",
    r"eval\s*\(",
    r"union\s+select",
    r"drop\s+table",
]
INJECTION_REGEX = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)

def sanitize_text(text: Optional[str], field_name: str = "Input") -> str:
    if not text:
        return ""
    cleaned = text.strip()
    if INJECTION_REGEX.search(cleaned):
        raise HTTPException(
            status_code=400,
            detail=f"Security Alert: Malicious prompt injection or disallowed syntax detected in '{field_name}'."
        )
    # Strip HTML tags
    cleaned = re.sub(r"<[^>]*?>", "", cleaned)
    return cleaned[:500]

def sanitize_user_id(user_id: Optional[str], request: Optional[Request] = None) -> str:
    if not user_id:
        if request and request.client and request.client.host:
            ip_clean = re.sub(r"[^a-zA-Z0-9_]", "_", request.client.host)
            return f"guest_{ip_clean}"
        return "guest_default"
    # Ensure safe path name
    clean = re.sub(r"[^a-zA-Z0-9_\-]", "", user_id.strip())
    if not clean or clean.startswith(".") or ".." in clean:
        return "guest_sanitized"
    return clean[:40]


# === 2. DAILY & PER-LOGIN RATE LIMITING ===
DAILY_LIMIT = 50 # Max 50 diagnostic queries per user per 24 hours
RATE_LIMIT_CACHE: Dict[str, List[float]] = {}

def check_rate_limit(user_id: str) -> Tuple[bool, int, int]:
    now = time.time()
    day_ago = now - 86400

    # Prune old timestamps
    timestamps = RATE_LIMIT_CACHE.get(user_id, [])
    timestamps = [t for t in timestamps if t > day_ago]
    
    if len(timestamps) >= DAILY_LIMIT:
        oldest = timestamps[0]
        retry_after = int((oldest + 86400) - now)
        return False, len(timestamps), max(1, retry_after)
    
    timestamps.append(now)
    RATE_LIMIT_CACHE[user_id] = timestamps
    remaining = DAILY_LIMIT - len(timestamps)
    return True, remaining, 0


# === 3. PER-USER STORAGE & AUDIT LOGGING ===
def get_user_folder(user_id: str) -> Path:
    folder = USERS_DIR / user_id
    (folder / "images").mkdir(parents=True, exist_ok=True)
    return folder

def save_user_query(
    user_id: str,
    query_id: str,
    image_bytes: bytes,
    result_data: dict,
    user_notes: Optional[str] = None
) -> Path:
    user_dir = get_user_folder(user_id)
    img_path = user_dir / "images" / f"{query_id}.jpg"
    with open(img_path, "wb") as f:
        f.write(image_bytes)

    log_entry = {
        "query_id": query_id,
        "timestamp": datetime.now().isoformat(),
        "image_file": img_path.name,
        "auto_detected_crop": result_data.get("auto_detected_crop"),
        "crop_confidence": result_data.get("crop_confidence"),
        "primary_prediction": (result_data.get("top3") or [{}])[0].get("label"),
        "primary_confidence": (result_data.get("top3") or [{}])[0].get("confidence"),
        "warning": result_data.get("warning"),
        "notes": user_notes or "",
        "status": "STAGED",
        "user_feedback": None
    }

    history_file = user_dir / "history.jsonl"
    with open(history_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry) + "\n")

    return img_path

def handle_user_feedback(user_id: str, query_id: str, is_correct: bool, feedback_note: str = ""):
    user_dir = get_user_folder(user_id)
    img_path = user_dir / "images" / f"{query_id}.jpg"
    history_file = user_dir / "history.jsonl"

    if not is_correct:
        # User confirmed classification was wrong: IMMEDIATELY DISCARD AND DELETE IMAGE
        if img_path.exists():
            img_path.unlink()
        status = "DISCARDED_BY_USER"
    else:
        status = "VERIFIED_CORRECT"

    # Update history log
    if history_file.exists():
        entries = []
        with open(history_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    entry = json.loads(line)
                    if entry.get("query_id") == query_id:
                        entry["status"] = status
                        entry["user_feedback"] = is_correct
                        entry["feedback_note"] = feedback_note
                    entries.append(entry)
        with open(history_file, "w", encoding="utf-8") as f:
            for e in entries:
                f.write(json.dumps(e) + "\n")

    return status

def update_user_query_result(user_id: str, query_id: str, result_data: dict):
    user_dir = get_user_folder(user_id)
    history_file = user_dir / "history.jsonl"
    if history_file.exists():
        entries = []
        with open(history_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    entry = json.loads(line)
                    if entry.get("query_id") == query_id:
                        entry["auto_detected_crop"] = result_data.get("auto_detected_crop")
                        entry["crop_confidence"] = result_data.get("crop_confidence")
                        entry["primary_prediction"] = (result_data.get("top3") or [{}])[0].get("label")
                        entry["primary_confidence"] = (result_data.get("top3") or [{}])[0].get("confidence")
                        entry["warning"] = result_data.get("warning")
                        entry["status"] = "DIAGNOSED"
                    entries.append(entry)
        with open(history_file, "w", encoding="utf-8") as f:
            for e in entries:
                f.write(json.dumps(e) + "\n")

def update_recheck_history(user_id: str, query_id: str, new_label: str, new_confidence: float, rejected_label: str = None):
    user_dir = get_user_folder(user_id)
    history_file = user_dir / "history.jsonl"
    if history_file.exists():
        entries = []
        with open(history_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    entry = json.loads(line)
                    if entry.get("query_id") == query_id:
                        entry["status"] = "RECHECKED_DEEP_86M"
                        entry["previous_rejected_label"] = rejected_label
                        entry["primary_prediction"] = new_label
                        entry["primary_confidence"] = new_confidence
                        entry["deep_recheck"] = True
                    entries.append(entry)
        with open(history_file, "w", encoding="utf-8") as f:
            for e in entries:
                f.write(json.dumps(e) + "\n")
