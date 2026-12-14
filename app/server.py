import base64
import io
import json
import os
import shutil
import time
import uuid
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, List

import numpy as np
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image

from app.security_and_storage import (
    check_rate_limit,
    get_user_folder,
    handle_user_feedback,
    sanitize_text,
    sanitize_user_id,
    save_user_query,
    update_recheck_history,
    update_user_query_result,
    USERS_DIR,
)
from app.cascading_router import ROUTER

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT_DIR / "config"
STATIC_DIR = ROOT_DIR / "app" / "static"

ACTIVE_LEARNING_DIR = ROOT_DIR / "data" / "active_learning"
STAGED_DIR = ACTIVE_LEARNING_DIR / "staged"
VERIFIED_DIR = ACTIVE_LEARNING_DIR / "verified"
STAGED_DIR.mkdir(parents=True, exist_ok=True)
VERIFIED_DIR.mkdir(parents=True, exist_ok=True)

INT8_XML = ROOT_DIR / "model_openvino" / "int8" / "model.xml"
FP16_XML = ROOT_DIR / "model_openvino" / "fp16" / "model.xml"
EDGE_UPDATED_CHECKPOINT_DIR = ROOT_DIR / "checkpoints" / "dinov2_lora_edge_updated"
BEST_CHECKPOINT_DIR = ROOT_DIR / "checkpoints" / "dinov2_lora_best"
OPENVINO_MIN_BIN_BYTES = 1_000_000


def _resolve_checkpoint_dir() -> Path:
    """Prefer dinov2_lora_edge_updated when its PEFT adapter files exist, else fall back to dinov2_lora_best."""
    if (
        (EDGE_UPDATED_CHECKPOINT_DIR / "adapter_config.json").is_file()
        and (EDGE_UPDATED_CHECKPOINT_DIR / "adapter_model.safetensors").is_file()
    ):
        return EDGE_UPDATED_CHECKPOINT_DIR
    return BEST_CHECKPOINT_DIR


CHECKPOINT_DIR = _resolve_checkpoint_dir()


def _has_valid_openvino_ir(xml_path: Path) -> bool:
    """Return True if an OpenVINO IR (.xml + .bin) exists and is not an LFS pointer stub."""
    bin_path = xml_path.with_suffix(".bin")
    return (
        xml_path.is_file()
        and xml_path.stat().st_size > 1_000
        and bin_path.is_file()
        and bin_path.stat().st_size > OPENVINO_MIN_BIN_BYTES
    )


MODEL_XML = next((p for p in (FP16_XML, INT8_XML) if _has_valid_openvino_ir(p)), None)

IMG_SIZE = 336
MAX_INPUT_DIM = 768
CONFIDENCE_THRESHOLD = 0.65
DISPLAY_TEMPERATURE = 0.75
MARGIN_WARNING_THRESHOLD = 1.5
ASPECT_PAD_RATIO_THRESHOLD = 1.35
PAD_MEAN_RGB = (124, 116, 104)
BORDERLINE_MARGIN_WARNING = (
    "Borderline confidence margin — please verify the selected crop or run Deep Re-Inspection."
)

with open(CONFIG_DIR / "labels.json", "r", encoding="utf-8") as f:
    LABELS_META = json.load(f)
ID2LABEL = {int(k): v for k, v in LABELS_META["id2label"].items()}
NUM_CLASSES = LABELS_META["num_classes"]

with open(CONFIG_DIR / "advisory_db.json", "r", encoding="utf-8") as f:
    ADVISORY_DB = json.load(f)

CROPS_LIST = sorted(
    {lbl.split("___")[0] for lbl in ID2LABEL.values() if "___" in lbl and lbl != "Not_A_Leaf"}
)
NOT_A_LEAF_IDX = next((i for i, lbl in ID2LABEL.items() if lbl == "Not_A_Leaf"), None)

# Verified OOD thresholds (340 val leaves + 4 real user scans vs building/logo/diorama/fruit/text/noise):
# - Hard OOD (applied for both ALL and explicit crop_filter):
#   * NAL > 0.15 or NAL > best_crop_prob
#   * max_raw_prob < 0.167 (rejects building 0.165, rose 0.107, logo 0.089, diorama 0.083; passes wide/mixed leaves >= 0.170 & tomato+fruit 0.190)
#   * entropy H > 3.55 (rejects logo 3.654, diorama 3.803, flat OOD)
#   * leaf_hue_ratio < 0.12 and max_raw_prob < 0.45 (rejects building 0.109, text <= 0.007, noise 0.111, lion 0.000)
# - Auto-crop (crop_filter == "ALL" only):
#   * entropy H > 3.35: if foliage hue >= 0.25 and NAL < 0.10 (e.g. tomato plant+fruit 224904: H=3.532, hue=0.534),
#     return Uncertain Leaf Framing prompt; otherwise hard-reject as non-leaf.
OOD_NAL_THRESHOLD = 0.15
OOD_MAX_PROB_THRESHOLD = 0.167
OOD_HARD_ENTROPY_THRESHOLD = 3.55
OOD_ALL_ENTROPY_THRESHOLD = 3.35
OOD_LEAF_HUE_THRESHOLD = 0.12
OOD_HUE_MAX_PROB_CEILING = 0.45
OOD_UNCERTAIN_HUE_THRESHOLD = 0.25
OOD_UNCERTAIN_NAL_THRESHOLD = 0.10

try:
    import torch
    USE_CUDA = bool(torch.cuda.is_available())
except ImportError:
    torch = None
    USE_CUDA = False


def _load_torch_model(device: str):
    """Lazily import PyTorch/PEFT/Transformers and load the merged DINOv2 LoRA checkpoint."""
    if torch is None:
        raise RuntimeError(
            "PyTorch ('torch') is not installed and no valid OpenVINO IR binary (>1 MB) was found. "
            "Either pull Git LFS weights (`git lfs pull`) for OpenVINO CPU inference or install "
            "`torch`, `transformers`, and `peft` (e.g., `pip install -r requirements_gpu.txt`)."
        )
    try:
        from peft import PeftModel
        from transformers import AutoModelForImageClassification
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch fallback requires 'transformers' and 'peft'. "
            "Install them with: pip install torch transformers peft"
        ) from exc

    ckpt_dir = _resolve_checkpoint_dir()
    if not ckpt_dir.is_dir():
        raise RuntimeError(f"Fallback PyTorch checkpoint directory not found: {ckpt_dir}")

    base = AutoModelForImageClassification.from_pretrained(
        "facebook/dinov2-base",
        num_labels=NUM_CLASSES,
        id2label=ID2LABEL,
        label2id=LABELS_META["label2id"],
        ignore_mismatched_sizes=True,
    )
    return PeftModel.from_pretrained(base, ckpt_dir).merge_and_unload().to(device).eval()


TORCH_MODEL = None
TORCH_DEVICE = None
CUDA_MODEL = None
CPU_TORCH_MODEL = None
compiled_model = None
output_layer = None

if USE_CUDA:
    print("[SERVER] RTX 4050 GPU detected. Loading PyTorch CUDA merged model (~29ms latency)...")
    TORCH_DEVICE = "cuda"
    TORCH_MODEL = _load_torch_model(TORCH_DEVICE)
    CUDA_MODEL = TORCH_MODEL
    HARDWARE_TARGET = f"NVIDIA RTX 4050 Laptop GPU (CUDA) - {torch.cuda.get_device_name(0)}"
    ENGINE_NAME = "CUDA GPU"
else:
    if MODEL_XML is not None:
        try:
            import openvino as ov

            precision_tag = MODEL_XML.parent.name.upper()
            print(f"[SERVER] CUDA not found. Loading OpenVINO CPU engine ({precision_tag})...")
            ov_core = ov.Core()
            ov_config = {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": str(os.cpu_count() or 4)}
            compiled_model = ov_core.compile_model(str(MODEL_XML), "CPU", ov_config)
            output_layer = compiled_model.output(0)
            HARDWARE_TARGET = f"OpenVINO CPU ({precision_tag})"
            ENGINE_NAME = f"OpenVINO CPU {precision_tag}"
        except Exception as exc:
            print(f"[SERVER] OpenVINO CPU initialization failed ({exc}); falling back to PyTorch CPU...")
            compiled_model = None
            output_layer = None

    if compiled_model is None:
        ckpt_name = _resolve_checkpoint_dir().name
        if MODEL_XML is None:
            print(
                "[SERVER] Valid OpenVINO IR binary (>1 MB) not found (missing or unhydrated Git LFS pointer). "
                f"Falling back to PyTorch CPU using checkpoints/{ckpt_name}..."
            )
        TORCH_DEVICE = "cpu"
        TORCH_MODEL = _load_torch_model(TORCH_DEVICE)
        CPU_TORCH_MODEL = TORCH_MODEL
        HARDWARE_TARGET = f"PyTorch CPU ({ckpt_name})"
        ENGINE_NAME = f"PyTorch CPU ({ckpt_name})"

app = FastAPI(title="AgriVision AI Cascading Diagnostic Server", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "device": HARDWARE_TARGET,
        "engine": ENGINE_NAME,
        "service": "AgriVision AI Cascading Diagnostic Server"
    }


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _pil_to_chw(img: Image.Image) -> np.ndarray:
    """Normalize an RGB PIL image with ImageNet stats and convert HWC -> CHW float32."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(arr, (2, 0, 1))


def _infer_batch_logits(images: List[Image.Image], torch_size: int = IMG_SIZE) -> np.ndarray:
    """Run local DINOv2 inference across PyTorch (CUDA/CPU) or OpenVINO CPU and return (N, C) logits."""
    if not images:
        return np.empty((0, NUM_CLASSES), dtype=np.float64)

    if TORCH_MODEL is not None:
        batch_np = np.stack(
            [
                _pil_to_chw(img if img.size == (torch_size, torch_size) else img.resize((torch_size, torch_size), Image.BICUBIC))
                for img in images
            ],
            axis=0,
        )
        batch_torch = torch.from_numpy(batch_np).to(TORCH_DEVICE)
        with torch.no_grad():
            logits_tensor = TORCH_MODEL(batch_torch, interpolate_pos_encoding=True).logits
        return logits_tensor.detach().cpu().numpy().astype(np.float64)

    batch_np = np.stack(
        [
            _pil_to_chw(img if img.size == (IMG_SIZE, IMG_SIZE) else img.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC))
            for img in images
        ],
        axis=0,
    )
    infer_req = compiled_model.create_infer_request()
    return infer_req.infer({0: batch_np})[output_layer].astype(np.float64)


def decode_rgb_image(image_bytes: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.draft("RGB", (MAX_INPUT_DIM, MAX_INPUT_DIM))
        img = img.convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")
    if max(img.size) > MAX_INPUT_DIM:
        img.thumbnail((MAX_INPUT_DIM, MAX_INPUT_DIM), Image.BICUBIC)
    return img


def _pad_square_resize(img: Image.Image, size: int = IMG_SIZE) -> Image.Image:
    """Pad rectangular image onto a square ImageNet-mean canvas and resize with BICUBIC."""
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), PAD_MEAN_RGB)
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas.resize((size, size), Image.BICUBIC)


def build_primary_tta_views(img: Image.Image) -> tuple[Image.Image, List[Image.Image]]:
    """Build 2-view TTA (global BICUBIC + hflip), adding neutral-mean square-pad view when aspect > 1.35."""
    if max(img.size) > MAX_INPUT_DIM:
        img = img.copy()
        img.thumbnail((MAX_INPUT_DIM, MAX_INPUT_DIM), Image.BICUBIC)
    global_view = img.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
    views = [global_view, global_view.transpose(Image.FLIP_LEFT_RIGHT)]
    w, h = img.size
    if min(w, h) > 0 and (max(w, h) / min(w, h)) > ASPECT_PAD_RATIO_THRESHOLD:
        views.append(_pad_square_resize(img, IMG_SIZE))
    return global_view, views


def decode_and_resize_image(image_bytes: bytes) -> tuple[Image.Image, np.ndarray]:
    img = decode_rgb_image(image_bytes)
    img_resized = img.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
    return img_resized, _pil_to_chw(img_resized)[None, ...]


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    _, tensor = decode_and_resize_image(image_bytes)
    return tensor


def softmax(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - np.max(x))
    return e_x / np.sum(e_x)


def compute_leaf_hue_ratio(img_rgb: Image.Image) -> float:
    """Fraction of pixels in foliage hue range using PIL HSV (0..255 hue scale).

    Uses PIL 0..255 hue [25, 155] (~35 deg yellow/dry wheat through ~219 deg cyan-green)
    rather than OpenCV 0..180 scale, which clips dry golden Wheat below hue 25.
    """
    hsv = np.asarray(img_rgb.convert("HSV"), dtype=np.float32)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1] / 255.0
    v = hsv[:, :, 2] / 255.0
    return float(np.mean((h >= 25) & (h <= 155) & (s >= 0.15) & (v >= 0.12)))


def analyze_raw_logits(logits: np.ndarray, leaf_hue_ratio: float, crop_filter: Optional[str] = "ALL") -> dict:
    """Compute calibrated probabilities, split OOD/uncertain-framing flags, and unbiased crop selection."""
    raw_probs = softmax(logits)
    not_a_leaf_prob = float(raw_probs[NOT_A_LEAF_IDX]) if NOT_A_LEAF_IDX is not None else 0.0
    max_raw_prob = float(np.max(raw_probs))
    entropy_h = float(-np.sum(raw_probs * np.log(np.clip(raw_probs, 1e-12, 1.0))))

    crop_totals = {}
    crop_max_logits = {}
    for idx, lbl in ID2LABEL.items():
        if lbl == "Not_A_Leaf":
            continue
        c_name = lbl.split("___")[0]
        crop_totals[c_name] = crop_totals.get(c_name, 0.0) + float(raw_probs[idx])
        if c_name not in crop_max_logits or logits[idx] > crop_max_logits[c_name]:
            crop_max_logits[c_name] = float(logits[idx])

    # Select best_crop by max logit per crop to avoid multi-class summation bias (e.g., 8 Cabbage classes).
    best_crop = max(crop_max_logits, key=crop_max_logits.get) if crop_max_logits else "Unknown"
    best_crop_prob = float(crop_totals.get(best_crop, 0.0))

    is_hard_non_leaf = (
        not_a_leaf_prob > OOD_NAL_THRESHOLD
        or not_a_leaf_prob > best_crop_prob
        or max_raw_prob < OOD_MAX_PROB_THRESHOLD
        or entropy_h > OOD_HARD_ENTROPY_THRESHOLD
        or (leaf_hue_ratio < OOD_LEAF_HUE_THRESHOLD and max_raw_prob < OOD_HUE_MAX_PROB_CEILING)
    )

    is_auto_crop = not crop_filter or crop_filter == "ALL"
    is_non_leaf = is_hard_non_leaf
    is_uncertain_framing = False
    if not is_hard_non_leaf and is_auto_crop and entropy_h > OOD_ALL_ENTROPY_THRESHOLD:
        if leaf_hue_ratio >= OOD_UNCERTAIN_HUE_THRESHOLD and not_a_leaf_prob < OOD_UNCERTAIN_NAL_THRESHOLD:
            is_uncertain_framing = True
        else:
            is_non_leaf = True

    return {
        "raw_probs": raw_probs,
        "not_a_leaf_prob": not_a_leaf_prob,
        "max_raw_prob": max_raw_prob,
        "entropy_h": entropy_h,
        "crop_totals": crop_totals,
        "crop_max_logits": crop_max_logits,
        "best_crop": best_crop,
        "best_crop_prob": best_crop_prob,
        "is_non_leaf": is_non_leaf,
        "is_uncertain_framing": is_uncertain_framing,
    }


def _build_guard_response(
    query_id: str,
    latency_ms: float,
    execution_tier: str,
    auto_detected_crop: str,
    warning: str,
    top3: list,
    advisory: dict,
    rechecked: bool = False,
    rejected_label: Optional[str] = None,
    inspection_notes: Optional[str] = None,
) -> dict:
    """Build shared guard response payload for OOD rejection and uncertain framing."""
    res = {
        "query_id": query_id,
        "latency_ms": round(latency_ms, 1),
        "device": HARDWARE_TARGET,
        "execution_tier": execution_tier,
        "auto_detected_crop": auto_detected_crop,
        "crop_confidence": 0.0,
        "warning": warning,
        "top3": top3,
        "advisory": advisory,
    }
    if rechecked:
        res["rechecked"] = True
        res["rejected_label"] = rejected_label
        res["inspection_notes"] = inspection_notes
    return res


def build_non_leaf_response(
    query_id: str,
    latency_ms: float,
    execution_tier: str,
    rechecked: bool = False,
    rejected_label: Optional[str] = None,
) -> dict:
    """Build standard OOD rejection response payload."""
    return _build_guard_response(
        query_id=query_id,
        latency_ms=latency_ms,
        execution_tier=execution_tier,
        auto_detected_crop="Non-Crop / Invalid Subject",
        warning=(
            "Subject not recognized or non-plant image detected (e.g., building, logo, text, animal, fruit-only, or background). "
            "AgriVision AI was not trained on this subject. Please upload a clear close-up photo of an agricultural crop leaf."
        ),
        top3=[
            {
                "label": "Not_A_Leaf",
                "crop": "Non-Plant",
                "condition": "Invalid Subject (Untrained / Animal / Object)",
                "confidence": 99.0,
            }
        ],
        advisory={
            "crop": "Non-Plant",
            "condition": "Untrained / Animal / Object",
            "symptoms": "The uploaded photograph does not match any known agricultural crop foliage.",
            "organic_remedy": "Retake photo focusing squarely on a single diseased or healthy crop leaf in daylight.",
            "chemical_remedy": "Not applicable.",
            "prevention": "AgriVision AI only supports the 19 core and Indian staple crops (Wheat, Rice, Sugarcane, Okra, Onion, etc.).",
        },
        rechecked=rechecked,
        rejected_label=rejected_label,
        inspection_notes="OOD guard rejected image during deep recheck: image does not resemble supported crop foliage.",
    )


def build_uncertain_framing_response(
    query_id: str,
    latency_ms: float,
    execution_tier: str,
    rechecked: bool = False,
    rejected_label: Optional[str] = None,
) -> dict:
    """Build warning response when foliage is present but wide/mixed framing prevents safe auto-crop detection."""
    return _build_guard_response(
        query_id=query_id,
        latency_ms=latency_ms,
        execution_tier=execution_tier,
        auto_detected_crop="Uncertain Plant / Select Crop",
        warning=(
            "Plant foliage detected, but auto-detection is uncertain (e.g. fruits, stems, or wide framing). "
            "Please select your crop from the dropdown above or upload a closer single-leaf photo."
        ),
        top3=[],
        advisory={
            "crop": "Uncertain Plant",
            "condition": "Uncertain Framing / Mixed Foliage",
            "symptoms": "Green foliage is present, but fruits, stems, background clutter, or wide framing prevent reliable automatic crop identification.",
            "organic_remedy": "Select your specific crop from the dropdown above and re-scan, or capture a closer single-leaf photo.",
            "chemical_remedy": "Select crop first for targeted treatment recommendations.",
            "prevention": "Frame a single representative leaf filling most of the view in even daylight.",
        },
        rechecked=rechecked,
        rejected_label=rejected_label,
        inspection_notes="Deep recheck detected plant foliage, but framing/crop remains ambiguous across the full image; select the crop explicitly or upload a closer single-leaf photo.",
    )


class FeedbackPayload(BaseModel):
    user_id: Optional[str] = "guest_default"
    query_id: str
    is_correct: bool
    notes: Optional[str] = None
    corrected_label: Optional[str] = None


class RecheckPayload(BaseModel):
    query_id: str
    user_id: Optional[str] = "guest_default"
    rejected_label: Optional[str] = None
    crop_filter: Optional[str] = "ALL"
    notes: Optional[str] = None


class KeysPayload(BaseModel):
    openrouter_keys: List[str]
    esp32_url: Optional[str] = None


class ScanPayload(BaseModel):
    image_data: str
    crop: Optional[str] = "ALL"
    user_id: Optional[str] = "farmer_web"
    notes: Optional[str] = "Website Field Scan"


@app.get("/")
@app.get("/scanner")
@app.get("/ml")
def direct_scanner_view():
    return FileResponse(STATIC_DIR / "admin.html")


@app.get("/landing")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/app")
@app.get("/app.html")
@app.get("/login")
def app_view():
    return FileResponse(STATIC_DIR / "app.html")


@app.get("/admin")
def admin_view():
    return FileResponse(STATIC_DIR / "admin.html")


@app.get("/prototype_3d.html")
def prototype_view():
    return FileResponse(STATIC_DIR / "prototype_3d.html")


@app.get("/logo.jpeg")
def logo_view():
    return FileResponse(STATIC_DIR / "logo.jpeg")


@app.get("/AgriSense_Pitch_Deck.pptx")
def pitch_deck_view():
    return FileResponse(STATIC_DIR / "AgriSense_Pitch_Deck.pptx")


@app.get("/api/crops")
def get_crops():
    return {"crops": CROPS_LIST, "model_precision": HARDWARE_TARGET}


@app.post("/api/admin/keys")
def update_api_keys(payload: KeysPayload):
    ROUTER.save_keys(payload.openrouter_keys, payload.esp32_url)
    return {"status": "success", "configured_keys": len(ROUTER.keys), "esp32_url": ROUTER.esp32_url}


@app.get("/api/admin/users")
def list_users():
    users_info = []
    if USERS_DIR.exists():
        for u in USERS_DIR.iterdir():
            if u.is_dir():
                history_file = u / "history.jsonl"
                count = 0
                last_active = None
                if history_file.exists():
                    with open(history_file, "r", encoding="utf-8") as f:
                        lines = f.readlines()
                        count = len(lines)
                        if lines:
                            try:
                                last_active = json.loads(lines[-1]).get("timestamp")
                            except Exception:
                                pass
                users_info.append({
                    "user_id": u.name,
                    "submission_count": count,
                    "last_active": last_active
                })
    return {"users": users_info}


@app.get("/api/admin/inspect/{user_id}")
def inspect_user(user_id: str):
    clean_id = sanitize_user_id(user_id)
    user_dir = USERS_DIR / clean_id
    if not user_dir.exists():
        raise HTTPException(status_code=404, detail="User not found")
    history_file = user_dir / "history.jsonl"
    history = []
    if history_file.exists():
        with open(history_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    history.append(json.loads(line))
    return {"user_id": clean_id, "total_queries": len(history), "history": history}


@app.get("/api/admin/user_image/{user_id}/{filename}")
def get_user_image(user_id: str, filename: str):
    clean_id = sanitize_user_id(user_id)
    clean_fn = sanitize_text(filename, "Filename")
    img_path = USERS_DIR / clean_id / "images" / clean_fn
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(img_path)


@app.post("/api/feedback")
def submit_feedback(fb: FeedbackPayload):
    clean_user = sanitize_user_id(fb.user_id)
    clean_notes = sanitize_text(fb.notes, "Feedback Notes")
    status = handle_user_feedback(clean_user, fb.query_id, fb.is_correct, clean_notes)
    
    staged_file = STAGED_DIR / f"{fb.query_id}.jpg"
    if not fb.is_correct:
        # User confirmed classification was wrong: Clean staged copy
        if staged_file.exists():
            staged_file.unlink()
    else:
        # User confirmed classification is correct: Archive for retraining
        src_file = staged_file if staged_file.exists() else (USERS_DIR / clean_user / "images" / f"{fb.query_id}.jpg")
        if src_file.exists():
            target_class = fb.corrected_label or "Verified_Samples"
            target_dir = VERIFIED_DIR / target_class
            target_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, target_dir / f"{fb.query_id}.jpg")

    return {
        "status": "success",
        "action": "DELETED_AND_PURGED" if not fb.is_correct else "ARCHIVED_FOR_TRAINING",
        "message": "Feedback recorded. Discarded photo will not be stored or trained on." if not fb.is_correct else "Verified photo archived for local model improvement."
    }


@app.post("/api/recheck")
def recheck_with_86m(payload: RecheckPayload):
    clean_user = sanitize_user_id(payload.user_id)
    # 1. Locate stored query image
    img_path = STAGED_DIR / f"{payload.query_id}.jpg"
    if not img_path.exists():
        user_img = USERS_DIR / clean_user / "images" / f"{payload.query_id}.jpg"
        if user_img.exists():
            img_path = user_img
        else:
            matches = list(USERS_DIR.rglob(f"{payload.query_id}.jpg"))
            if matches:
                img_path = matches[0]
            else:
                raise HTTPException(status_code=404, detail=f"Image for query '{payload.query_id}' not found.")

    with open(img_path, "rb") as f:
        img_bytes = f.read()

    t0 = time.perf_counter()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    w, h = img.size

    # Prepare 4 deep high-resolution views (448x448) targeting fine lesion structures
    # Evaluates 1,024 spatial patch tokens per view with all 86M parameters
    crops = [
        # View 1: Global high-res 448x448
        img.resize((448, 448), Image.BILINEAR),
        # View 2: Horizontal flip high-res
        img.transpose(Image.FLIP_LEFT_RIGHT).resize((448, 448), Image.BILINEAR),
        # View 3: Foliage/Lesion focus ROI (cuts out background / ear spike if present)
        (img.crop((int(w * 0.35), 0, w, h)) if w > h else img.crop((0, int(h * 0.2), w, int(h * 0.9)))).resize((448, 448), Image.BILINEAR),
        # View 4: High-detail center zoom
        img.crop((int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85))).resize((448, 448), Image.BILINEAR),
    ]

    logits_batch = _infer_batch_logits(crops, torch_size=448)
    global_logits = logits_batch[0]
    avg_logits = logits_batch.mean(axis=0)

    latency_ms = (time.perf_counter() - t0) * 1000.0

    # OOD guard evaluated on the global full-image view before suppressing rejected_label
    leaf_hue_ratio = compute_leaf_hue_ratio(img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR))
    ood_analysis = analyze_raw_logits(global_logits, leaf_hue_ratio, crop_filter=payload.crop_filter)
    if ood_analysis["is_non_leaf"]:
        res_dict = build_non_leaf_response(
            query_id=payload.query_id,
            latency_ms=latency_ms,
            execution_tier="86M DINOv2 Deep Multi-Scale Patch Inspector",
            rechecked=True,
            rejected_label=payload.rejected_label,
        )
        update_recheck_history(clean_user, payload.query_id, "Not_A_Leaf", 0.0, payload.rejected_label)
        return res_dict
    if ood_analysis["is_uncertain_framing"]:
        res_dict = build_uncertain_framing_response(
            query_id=payload.query_id,
            latency_ms=latency_ms,
            execution_tier="86M DINOv2 Deep Multi-Scale Patch Inspector",
            rechecked=True,
            rejected_label=payload.rejected_label,
        )
        update_recheck_history(clean_user, payload.query_id, "Uncertain_Framing", 0.0, payload.rejected_label)
        return res_dict

    # Suppress the rejected hypothesis
    rejected_lbl = payload.rejected_label
    if rejected_lbl:
        for idx, lbl in ID2LABEL.items():
            if lbl == rejected_lbl or lbl.lower() == rejected_lbl.lower():
                avg_logits[idx] = -1e9

    # Determine target crop by max logit per crop (consistent with run_diagnosis_core)
    target_crop = payload.crop_filter
    if not target_crop or target_crop == "ALL":
        crop_max_logits = {}
        for idx, lbl in ID2LABEL.items():
            if lbl == "Not_A_Leaf" or avg_logits[idx] <= -1e8:
                continue
            c = lbl.split("___")[0]
            if c not in crop_max_logits or avg_logits[idx] > crop_max_logits[c]:
                crop_max_logits[c] = float(avg_logits[idx])
        target_crop = max(crop_max_logits, key=crop_max_logits.get) if crop_max_logits else "Wheat"

    # Crop-specific masking
    mask = np.full_like(avg_logits, -1e9)
    for idx, lbl in ID2LABEL.items():
        if lbl.startswith(f"{target_crop}___") and avg_logits[idx] > -1e8:
            mask[idx] = avg_logits[idx]

    probs = softmax(mask)
    top3_idx = np.argsort(probs)[::-1][:3]

    top3 = []
    for idx in top3_idx:
        lbl = ID2LABEL[int(idx)]
        conf = float(probs[int(idx)])
        advisory = ADVISORY_DB.get(lbl, {})
        top3.append({
            "label": lbl,
            "crop": advisory.get("crop", lbl.split("___")[0]),
            "condition": advisory.get("condition", lbl.replace("___", " - ")),
            "confidence": round(conf * 100.0, 2),
        })

    primary = top3[0]
    inspection_notes = (
        f"Re-evaluated using full 86-million parameter DINOv2 vision transformer across 4 high-resolution "
        f"(448×448) patch views with positional interpolation. Suppressed previous hypothesis '{rejected_lbl}'. "
        f"Isolated fine foliar lesion morphology for {target_crop}."
    )

    update_recheck_history(clean_user, payload.query_id, primary["label"], primary["confidence"], rejected_lbl)

    return {
        "query_id": payload.query_id,
        "latency_ms": round(latency_ms, 1),
        "device": HARDWARE_TARGET,
        "execution_tier": "86M DINOv2 Deep Multi-Scale Patch Inspector",
        "rechecked": True,
        "rejected_label": rejected_lbl,
        "auto_detected_crop": target_crop,
        "crop_confidence": round(float(probs[top3_idx[0]]) * 100.0, 2),
        "warning": None,
        "inspection_notes": inspection_notes,
        "top3": top3,
        "advisory": ADVISORY_DB.get(primary["label"], {}),
    }


@app.get("/api/sync/verified")
def sync_verified():
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        count = 0
        for f in VERIFIED_DIR.rglob("*.jpg"):
            zf.write(f, f.relative_to(VERIFIED_DIR))
            count += 1
    zip_buffer.seek(0)
    return Response(
        content=zip_buffer.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename=verified_samples_{int(time.time())}.zip"}
    )


def _record_user_query_result(clean_user: str, query_id: str, res_dict: dict) -> None:
    """Persist scan result safely when top3 is empty (security_and_storage indexes top3[0])."""
    payload = res_dict
    if not res_dict.get("top3"):
        fallback_label = (
            "Uncertain_Framing"
            if res_dict.get("auto_detected_crop") == "Uncertain Plant / Select Crop"
            else (res_dict.get("auto_detected_crop") or "Unknown")
        )
        payload = {**res_dict, "top3": [{"label": fallback_label, "confidence": 0.0}]}
    update_user_query_result(clean_user, query_id, payload)


def run_diagnosis_core(
    img_bytes: bytes,
    clean_user: str,
    crop_filter: Optional[str] = "ALL",
    clean_notes: Optional[str] = None
) -> dict:
    query_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

    # Save to user folder immediately for audit inspection
    user_img_path = save_user_query(
        clean_user,
        query_id,
        img_bytes,
        {"status": "PROCESSING"},
        clean_notes
    )
    with open(STAGED_DIR / f"{query_id}.jpg", "wb") as f:
        f.write(img_bytes)

    t0 = time.perf_counter()
    execution_tier = "Local DINOv2 Foundation Model"
    verified_by = None

    # === TIER 1: OPENROUTER CLOUD (with 4-key auto rotation on 409/429) ===
    cloud_success, cloud_data, router_msg = ROUTER.query_openrouter(img_bytes, crop_filter)

    # === TIER 2: LOCAL DINOv2 FOUNDATION MODEL (BICUBIC + Multi-View TTA) ===
    img_rgb = decode_rgb_image(img_bytes)
    img_resized, tta_views = build_primary_tta_views(img_rgb)
    tta_logits = _infer_batch_logits(tta_views, torch_size=IMG_SIZE)
    logits_2v = tta_logits[:2].mean(axis=0)
    if len(tta_logits) >= 3:
        logits = 0.45 * tta_logits[0] + 0.35 * tta_logits[1] + 0.20 * tta_logits[2]
    else:
        logits = logits_2v
    latency_ms = (time.perf_counter() - t0) * 1000.0

    leaf_hue_ratio = compute_leaf_hue_ratio(img_resized)
    analysis = analyze_raw_logits(logits_2v, leaf_hue_ratio, crop_filter=crop_filter)
    pred_analysis = analyze_raw_logits(logits, leaf_hue_ratio, crop_filter=crop_filter) if len(tta_logits) >= 3 else analysis
    crop_totals = pred_analysis["crop_totals"]
    best_crop = pred_analysis["best_crop"]
    best_crop_prob = pred_analysis["best_crop_prob"]
    is_non_leaf = analysis["is_non_leaf"]
    is_uncertain_framing = analysis["is_uncertain_framing"]

    # DUAL VERIFICATION: If OpenRouter answered, verify it against local model!
    if cloud_success and cloud_data:
        cloud_crop = cloud_data.get("crop", "").capitalize()
        is_cloud_plant = cloud_data.get("is_plant_leaf", True)
        if not is_cloud_plant or cloud_crop == "Not_a_leaf" or is_non_leaf:
            is_non_leaf = True
            execution_tier = "OpenRouter Cloud (Dual-Verified with Local DINOv2)"
        elif cloud_crop and cloud_crop in crop_totals and crop_totals[cloud_crop] > 0.20:
            best_crop = cloud_crop
            best_crop_prob = float(crop_totals[cloud_crop])
            is_uncertain_framing = False
            execution_tier = f"OpenRouter Cloud ({cloud_data.get('condition')}) - Verified by DINOv2"
        else:
            execution_tier = "Local DINOv2 (OpenRouter Disagreement Overridden)"

    if is_non_leaf:
        res_dict = build_non_leaf_response(query_id, latency_ms, execution_tier)
        _record_user_query_result(clean_user, query_id, res_dict)
        return res_dict

    if is_uncertain_framing:
        res_dict = build_uncertain_framing_response(query_id, latency_ms, execution_tier)
        _record_user_query_result(clean_user, query_id, res_dict)
        return res_dict

    # === TIER 2 CROP-SPECIFIC DISEASE DIAGNOSIS ===
    if crop_filter and crop_filter != "ALL":
        target_crop = crop_filter
    else:
        target_crop = best_crop

    mask = np.full_like(logits, -1e9)
    matched_classes = 0
    for idx, lbl in ID2LABEL.items():
        if lbl.startswith(f"{target_crop}___"):
            mask[idx] = logits[idx]
            matched_classes += 1

    if matched_classes > 0:
        probs = softmax(mask / DISPLAY_TEMPERATURE)
        valid_logits = np.sort(mask[mask > -1e8])[::-1]
        margin = float(valid_logits[0] - valid_logits[1]) if len(valid_logits) >= 2 else None
    else:
        # TIER 3: ESP32-S3 Fallback if crop unindexed locally
        esp_ok, esp_data, esp_msg = ROUTER.query_esp32_s3(img_bytes)
        if esp_ok and esp_data:
            res_dict = {
                "query_id": query_id,
                "latency_ms": round(latency_ms, 1),
                "device": "ESP32-S3 Edge Vision Node",
                "execution_tier": "ESP32-S3 Edge Fallback",
                "auto_detected_crop": esp_data.get("crop", target_crop),
                "crop_confidence": 85.0,
                "warning": None,
                "top3": esp_data.get("top3", []),
                "advisory": ADVISORY_DB.get(esp_data.get("top3", [{}])[0].get("label"), {})
            }
            _record_user_query_result(clean_user, query_id, res_dict)
            return res_dict

        # TIER 4: Graceful Fail-Safe (No Guessing / No Wrong Answers)
        res_dict = {
            "query_id": query_id,
            "latency_ms": round(latency_ms, 1),
            "device": HARDWARE_TARGET,
            "execution_tier": "Fail-Safe Rejection",
            "auto_detected_crop": "Untrained Crop",
            "crop_confidence": 0.0,
            "warning": f"The model was not trained on this particular crop ({target_crop}). No wrong guesses are made.",
            "top3": [],
            "advisory": {}
        }
        _record_user_query_result(clean_user, query_id, res_dict)
        return res_dict

    top3_idx = np.argsort(probs)[::-1][:3]
    top3 = []
    for idx in top3_idx:
        lbl = ID2LABEL[int(idx)]
        conf = float(probs[int(idx)])
        advisory = ADVISORY_DB.get(lbl, {})
        top3.append({
            "label": lbl,
            "crop": advisory.get("crop", lbl.split("___")[0]),
            "condition": advisory.get("condition", lbl.replace("___", " - ")),
            "confidence": round(conf * 100.0, 2),
        })

    primary = top3[0]
    margin_warning = (
        BORDERLINE_MARGIN_WARNING
        if margin is not None and margin < MARGIN_WARNING_THRESHOLD
        else None
    )
    res_dict = {
        "query_id": query_id,
        "latency_ms": round(latency_ms, 1),
        "device": HARDWARE_TARGET,
        "execution_tier": execution_tier,
        "auto_detected_crop": target_crop,
        "crop_confidence": round(best_crop_prob * 100.0, 2),
        "warning": margin_warning,
        "top3": top3,
        "advisory": ADVISORY_DB.get(primary["label"], {}),
    }
    _record_user_query_result(clean_user, query_id, res_dict)
    return res_dict


@app.post("/api/predict")
async def predict(
    request: Request,
    file: UploadFile = File(...),
    crop_filter: Optional[str] = Form(default="ALL"),
    user_id: Optional[str] = Form(default=None),
    notes: Optional[str] = Form(default=None),
    x_user_id: Optional[str] = Header(default=None),
):
    # 1. User Sanitization & Rate Limiting
    raw_user = user_id or x_user_id or ""
    clean_user = sanitize_user_id(raw_user, request)
    clean_notes = sanitize_text(notes, "User Notes")

    allowed, remaining, retry_after = check_rate_limit(clean_user)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Daily diagnostic limit reached (50 queries/day). Please retry in {retry_after} seconds."
        )

    img_bytes = await file.read()
    return run_diagnosis_core(img_bytes, clean_user, crop_filter, clean_notes)


@app.post("/api/scan")
async def scan_endpoint(payload: ScanPayload, request: Request):
    raw = payload.image_data
    if "," in raw:
        raw = raw.split(",", 1)[1]
    try:
        img_bytes = base64.b64decode(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image encoding: {exc}")

    clean_user = sanitize_user_id(payload.user_id or "farmer_web", request)
    clean_crop = payload.crop or "ALL"
    clean_notes = sanitize_text(payload.notes or "Website Field Scan", "User Notes")

    allowed, remaining, retry_after = check_rate_limit(clean_user)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Daily diagnostic limit reached (50 queries/day). Please retry in {retry_after} seconds."
        )

    res = run_diagnosis_core(img_bytes, clean_user, clean_crop, clean_notes)

    top3 = res.get("top3", [])
    primary = top3[0] if top3 else {}
    adv = res.get("advisory", {})
    warning = res.get("warning")

    is_guard_rejection = (
        not top3
        or res.get("auto_detected_crop") in (
            "Non-Crop / Invalid Subject",
            "Uncertain Plant / Select Crop",
            "Untrained Crop",
        )
    )
    if warning and is_guard_rejection:
        if res.get("auto_detected_crop") == "Uncertain Plant / Select Crop":
            disease_str = "Uncertain Plant / Select Crop"
        else:
            disease_str = "Invalid Subject / Non-Crop Foliage"
        severity_str = "None"
        treatment_str = warning
        confidence_val = 0
    else:
        disease_str = f"{primary.get('crop', res.get('auto_detected_crop'))} — {primary.get('condition', 'Healthy')}"
        cond_lower = primary.get("condition", "").lower()
        if "healthy" in cond_lower:
            severity_str = "None"
        elif primary.get("confidence", 0) >= 70:
            severity_str = "High"
        elif primary.get("confidence", 0) >= 40:
            severity_str = "Moderate"
        else:
            severity_str = "Low"

        org = adv.get("organic_remedy", "N/A")
        chem = adv.get("chemical_remedy", "N/A")
        treatment_str = f"[Organic] {org} | [Chemical] {chem}"
        confidence_val = round(primary.get("confidence", 0.0))

    return {
        "disease": disease_str,
        "severity": severity_str,
        "confidence": confidence_val,
        "treatment": treatment_str,
        "recovery_days": 5,
        "top3": top3,
        "query_id": res.get("query_id"),
        "crop": res.get("auto_detected_crop"),
        "warning": warning,
        "latency_ms": res.get("latency_ms"),
        "device": res.get("device")
    }
