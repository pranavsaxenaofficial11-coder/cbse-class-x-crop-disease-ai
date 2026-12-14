# AgriVision AI

## Overview

AgriVision AI is a FastAPI web app that identifies crop leaf diseases from a photo and pairs each result with treatment advice. It runs a fine-tuned DINOv2-Base vision model (336x336 input) across 70 classes covering 19 crops plus `Not_A_Leaf`, matched to 73 organic and chemical advisories. Out-of-distribution checks and multi-view rechecks help catch non-leaf photos, and inference runs on OpenVINO FP16 CPU or PyTorch CUDA/CPU.

To run it locally:

```bash
pip install -r requirements.txt
uvicorn app.server:app --port 8000
```

On Windows, you can also launch the server with an HTTPS tunnel using `run_online_server.bat`.

## AI Project Cycle

### 1. Problem Scoping
Farmers need a quick way to check a leaf symptom before buying sprays. I wanted a single tool covering 19 crops (such as wheat, rice, sugarcane, okra, onion, tomato, and potato) that still rejects off-topic photos like walls, animals, logos, or blurry framing.

### 2. Data Acquisition
The dataset merges PlantVillage and Indian crop leaf sources (`scripts/1_download_and_merge.py`, `scripts/1_merge_indian_dataset.py`) with `Not_A_Leaf` negative samples. In live use, user feedback and verified field photos flow back through `/api/feedback` and `/api/sync/verified`.

### 3. Data Exploration
Before training, I dropped images under 32px, removed near-duplicates with perceptual hashing (`imagehash.phash`), and excluded raspberry, blueberry, and squash. That gave an 85/15 split of 21,716 train and 6,709 validation images across 70 classes (50-500 training images per class).

### 4. Modelling
I fine-tuned `facebook/dinov2-base` with LoRA (`r=64`, `lora_alpha=128` on `q_proj`, `k_proj`, `v_proj`, `o_proj`, and the classifier head) into `checkpoints/dinov2_lora_best`. The repo also includes a full-unfrozen 20 GB RAM script (`scripts/2_train_dinov2_indian_20gb_ram.py`) and an edge sync trainer (`scripts/machine_b_sync_and_train.py`).

### 5. Evaluation
Validation accuracy reached 98.88% with 0.9691 macro-F1 (`checkpoints/dinov2_lora_best/eval_metrics.json`). I also ran 80px, JPEG, and blur stress tests (`scripts/2b_evaluate_model.py`), plus live OOD checks using entropy, foliage hue, and `Not_A_Leaf` gating.

### 6. Deployment
Weights export to OpenVINO FP16 and INT8 IR (`scripts/3_export_openvino.py`), defaulting to OpenVINO FP16 CPU with PyTorch CUDA/CPU fallback. `app/server.py` serves `/health`, `/api/predict`, `/api/scan`, and `/api/recheck`, with optional OpenRouter/ESP32-S3 cascading (`app/cascading_router.py`).
