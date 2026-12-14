import json
import math
import os
import random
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

MODEL_NAME = "facebook/dinov2-base"
IMG_SIZE = 384
BATCH_SIZE = 8
GRAD_ACCUM_STEPS = 8  # Effective batch size = 64
EPOCHS = 12
LR = 3e-4
WEIGHT_DECAY = 0.01
NUM_WORKERS = 0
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
            A.RandomResizedCrop(size=(IMG_SIZE, IMG_SIZE), scale=(0.65, 1.0), ratio=(0.8, 1.25)),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.25),
            A.Affine(rotate=(-35, 35), shear=(-10, 10), p=0.5),
            A.Perspective(scale=(0.03, 0.08), p=0.35),
            A.Lambda(image=random_extreme_downscale),
            A.ImageCompression(quality_range=(15, 55), p=0.65),
            A.OneOf(
                [
                    A.MotionBlur(blur_limit=(3, 9), p=1.0),
                    A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                    A.Defocus(radius=(2, 5), alias_blur=(0.1, 0.4), p=1.0),
                ],
                p=0.5,
            ),
            A.GaussNoise(std_range=(0.02, 0.08), p=0.4),
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.6),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.25, hue=0.05, p=0.5),
            A.RandomShadow(p=0.3),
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
    torch.backends.cuda.matmul.allow_tf32 = True

    with open(CONFIG_DIR / "labels.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    label2id = meta["label2id"]
    id2label = {int(k): v for k, v in meta["id2label"].items()}
    num_classes = meta["num_classes"]

    train_tf, val_tf = get_transforms()
    train_ds = AgriFolderDataset(DATA_DIR / "train", label2id, train_tf)
    val_ds = AgriFolderDataset(DATA_DIR / "val", label2id, val_tf)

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

    base_model = AutoModelForImageClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_classes,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    base_model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        modules_to_save=["classifier"],
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg).to(device)
    model.print_trainable_parameters()

    class_weights = compute_class_weights(train_ds.class_counts).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = math.ceil(len(train_loader) / GRAD_ACCUM_STEPS) * EPOCHS
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_macro_f1 = 0.0
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch}/{EPOCHS}")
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

            pbar.set_postfix(loss=f"{running_loss / (step + 1):.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc="Validating"):
                images = images.to(device, non_blocking=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                    logits = model(pixel_values=images, interpolate_pos_encoding=True).logits
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_targets.extend(labels.numpy())

        macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
        acc = float(np.mean(np.array(all_preds) == np.array(all_targets)))
        print(f"[EPOCH {epoch}] Val Accuracy: {acc:.4f} | Val Macro-F1: {macro_f1:.4f}")

        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            model.save_pretrained(CKPT_DIR)
            base_model.config.save_pretrained(CKPT_DIR)
            print(f"[SAVED] New best LoRA checkpoint (Macro-F1={best_macro_f1:.4f}) -> {CKPT_DIR}")


if __name__ == "__main__":
    main()
