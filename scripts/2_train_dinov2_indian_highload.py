import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Tuple

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn as nn
from albumentations.pytorch import ToTensorV2
from peft import LoraConfig, get_peft_model
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForImageClassification, get_cosine_schedule_with_warmup

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed"
CONFIG_DIR = ROOT_DIR / "config"
CKPT_DIR = ROOT_DIR / "checkpoints" / "dinov2_lora_best"
BACKUP_CKPT_DIR = ROOT_DIR / "checkpoints" / "dinov2_lora_western_backup"

MODEL_NAME = "facebook/dinov2-base"
IMG_SIZE = 384
BATCH_SIZE = 8            # Maximum throughput sweet-spot on RTX 4050 6GB GDDR6
GRAD_ACCUM_STEPS = 4      # Effective batch size = 32
EPOCHS = 4                # High-capacity convergence
LR = 3e-4
WEIGHT_DECAY = 0.01
NUM_WORKERS = 0           # In-process zero-IPC overhead
SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def random_extreme_downscale(image: np.ndarray, **kwargs) -> np.ndarray:
    """Simulates low-resolution phone / WhatsApp thumbnails (64-128px) upscaled to 384px."""
    if random.random() > 0.55:
        return image
    low_res = random.randint(64, 128)
    interp = random.choice([cv2.INTER_LINEAR, cv2.INTER_NEAREST])
    small = cv2.resize(image, (low_res, low_res), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (IMG_SIZE, IMG_SIZE), interpolation=interp)


def get_transforms() -> Tuple[A.Compose, A.Compose]:
    train_tf = A.Compose(
        [
            A.RandomResizedCrop(size=(IMG_SIZE, IMG_SIZE), scale=(0.7, 1.0), ratio=(0.85, 1.2)),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.25),
            A.Affine(rotate=(-30, 30), shear=(-8, 8), p=0.4),
            A.Perspective(scale=(0.02, 0.06), p=0.3),
            A.Lambda(image=random_extreme_downscale),
            A.ImageCompression(quality_range=(25, 75), p=0.5),
            A.OneOf(
                [
                    A.MotionBlur(blur_limit=(3, 7), p=1.0),
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                ],
                p=0.4,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.5),
            A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.2, hue=0.04, p=0.4),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )

    val_tf = A.Compose(
        [
            A.Resize(height=IMG_SIZE, width=IMG_SIZE),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )
    return train_tf, val_tf


class AgriFolderDataset(Dataset):
    def __init__(self, split_dir: Path, label2id: dict, transform: A.Compose):
        self.samples = []
        self.transform = transform
        self.class_counts = np.zeros(len(label2id), dtype=np.int64)

        for cls_name, cls_id in label2id.items():
            cls_dir = split_dir / cls_name
            if not cls_dir.exists():
                continue
            for img_path in cls_dir.iterdir():
                if img_path.is_file():
                    self.samples.append((img_path, cls_id))
                    self.class_counts[cls_id] += 1

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        img = cv2.imread(str(img_path))
        if img is None:
            img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensor = self.transform(image=img)["image"]
        return tensor, torch.tensor(label, dtype=torch.long)


def compute_class_weights(class_counts: np.ndarray) -> torch.Tensor:
    counts = np.maximum(class_counts, 1)
    weights = len(counts) * (1.0 / counts) / np.sum(1.0 / counts)
    weights = np.clip(weights, 0.25, 4.0)
    return torch.tensor(weights, dtype=torch.float32)


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== HIGH-LOAD TRAINING INITIALIZED ON: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) ===")

    # Maximum hardware compute acceleration settings
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    with open(CONFIG_DIR / "labels.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    label2id = meta["label2id"]
    id2label = {int(k): v for k, v in meta["id2label"].items()}
    num_classes = meta["num_classes"]
    print(f"[DATASET] Number of unified Indian + core crop classes: {num_classes}")

    train_tf, val_tf = get_transforms()
    train_ds = AgriFolderDataset(DATA_DIR / "train", label2id, train_tf)
    val_ds = AgriFolderDataset(DATA_DIR / "val", label2id, val_tf)

    print(f"[DATASET] Train Images: {len(train_ds)} | Val Images: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    print("[MODEL] Loading base vision transformer: facebook/dinov2-base...")
    base_model = AutoModelForImageClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_classes,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    # Gradient checkpointing disabled to leverage full 6GB VRAM and maximize GPU Tensor Core throughput

    # EXPANDED PARAMETER CAPACITY:
    # Adapt ALL 4 multi-head self-attention projection matrices across all 12 transformer encoder blocks:
    # q_proj, k_proj, v_proj, o_proj + classifier head with rank r=64 (4.83M trainable parameters)!
    print("[PEFT/LoRA] Injecting high-capacity rank-64 adapters across all Q, K, V, O attention layers...")
    lora_cfg = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        modules_to_save=["classifier"],
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg).to(device)
    model.print_trainable_parameters()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[CAPACITY BOOST] Trainable Parameters: {trainable_params:,} ({trainable_params / total_params * 100:.2f}% of {total_params:,})")

    class_weights = compute_class_weights(train_ds.class_counts).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.04)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = math.ceil(len(train_loader) / GRAD_ACCUM_STEPS) * EPOCHS
    warmup_steps = int(0.08 * total_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # Backup previous checkpoint
    if CKPT_DIR.exists() and not BACKUP_CKPT_DIR.exists():
        print(f"[BACKUP] Backing up previous western checkpoint to {BACKUP_CKPT_DIR}...")
        shutil.copytree(CKPT_DIR, BACKUP_CKPT_DIR)

    best_macro_f1 = 0.0
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        ep_start = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch}/{EPOCHS} [MAX LOAD]")
        for step, (images, labels) in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                outputs = model(pixel_values=images, interpolate_pos_encoding=True)
                loss = criterion(outputs.logits, labels) / GRAD_ACCUM_STEPS

            loss.backward()
            running_loss += loss.item() * GRAD_ACCUM_STEPS

            if (step + 1) % GRAD_ACCUM_STEPS == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            pbar.set_postfix(
                loss=f"{running_loss / (step + 1):.4f}",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
                vram=f"{torch.cuda.memory_allocated() / (1024**2):.0f}MB" if torch.cuda.is_available() else "N/A"
            )

        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Val Epoch {epoch}"):
                images = images.to(device, non_blocking=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                    logits = model(pixel_values=images, interpolate_pos_encoding=True).logits
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_targets.extend(labels.numpy())

        macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
        acc = float(np.mean(np.array(all_preds) == np.array(all_targets)))
        ep_duration = (time.time() - ep_start) / 60.0
        print(f"\n>>> [EPOCH {epoch}/{EPOCHS}] Time: {ep_duration:.1f}m | Val Accuracy: {acc*100:.2f}% | Val Macro-F1: {macro_f1*100:.2f}%")

        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(CKPT_DIR)
            base_model.config.save_pretrained(CKPT_DIR)
            print(f">>> [BEST SAVED] Checkpoint updated with Macro-F1: {best_macro_f1*100:.2f}% -> {CKPT_DIR}\n")

    total_duration = (time.time() - start_time) / 60.0
    print(f"=== TRAINING FINISHED in {total_duration:.1f} minutes | Peak Macro-F1: {best_macro_f1*100:.2f}% ===")


if __name__ == "__main__":
    main()
