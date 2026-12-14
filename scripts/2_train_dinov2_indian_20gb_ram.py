import argparse
import json
import math
import os
import psutil
import random
import shutil
import time
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForImageClassification, get_cosine_schedule_with_warmup

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed"
CONFIG_DIR = ROOT_DIR / "config"
CKPT_DIR = ROOT_DIR / "checkpoints" / "dinov2_full_unfrozen_20gb"

MODEL_NAME = "facebook/dinov2-base"
IMG_SIZE = 336            # Native 14-patch resolution
BATCH_SIZE = 16           # Balanced batch size for 6GB VRAM
GRAD_ACCUM_STEPS = 2      # Effective batch size = 32
EPOCHS = 3
LR_BACKBONE = 2.5e-5      # Gentle fine-tuning for 86M foundation backbone
LR_HEAD = 3e-4            # Higher rate for 70-class agricultural head
WEIGHT_DECAY = 0.01
SEED = 42

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_current_ram_usage_gb():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 ** 3)

def get_total_system_ram_gb():
    return psutil.virtual_memory().total / (1024 ** 3)

class RAMCachedAgriDataset(Dataset):
    """
    High-Performance RAM-Cached Dataset:
    Preloads and caches image tensors directly in Host System RAM (up to target 20 GB RAM).
    Eliminates all disk I/O bottlenecks during training epochs.
    """
    def __init__(self, split_dir: Path, label2id: dict, target_ram_gb: float = 20.0, is_train: bool = True):
        self.label2id = label2id
        self.is_train = is_train
        self.samples = []
        self.class_counts = np.zeros(len(label2id), dtype=np.int64)

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        file_list = []
        for cls_name, cls_id in label2id.items():
            cls_dir = split_dir / cls_name
            if not cls_dir.exists():
                continue
            for img_path in cls_dir.glob("*.jpg"):
                file_list.append((img_path, cls_id))
                self.class_counts[cls_id] += 1

        random.shuffle(file_list)
        total_files = len(file_list)
        
        # Calculate memory capacity: each float32 (3, 336, 336) tensor = 1.355 MB
        bytes_per_sample = 3 * IMG_SIZE * IMG_SIZE * 4
        mb_per_sample = bytes_per_sample / (1024 * 1024)
        
        # Determine how many samples to cache in RAM to hit target memory profile
        max_cache_samples = int((target_ram_gb * 1024 * 0.70) / mb_per_sample)
        cache_count = min(total_files, max_cache_samples)

        print(f"[{'TRAIN' if is_train else 'VAL'}] Initializing In-Memory RAM Cache for {cache_count}/{total_files} samples...")
        print(f"[{'TRAIN' if is_train else 'VAL'}] Pre-allocating pinned host RAM buffer targeting ~{target_ram_gb:.1f} GB RAM...")

        self.tensors = torch.zeros((cache_count, 3, IMG_SIZE, IMG_SIZE), dtype=torch.float32)
        self.labels = torch.zeros(cache_count, dtype=torch.long)
        self.disk_fallback = file_list[cache_count:]

        # Preload into Host RAM buffer
        pbar = tqdm(range(cache_count), desc="Preloading to 20GB RAM Cache", unit="img")
        for i in pbar:
            path, lbl = file_list[i]
            img = cv2.imread(str(path))
            if img is None:
                img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                if img.shape[0] != IMG_SIZE or img.shape[1] != IMG_SIZE:
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
            
            arr = (img.astype(np.float32) / 255.0 - mean) / std
            self.tensors[i] = torch.from_numpy(np.transpose(arr, (2, 0, 1)))
            self.labels[i] = lbl

            if i % 1000 == 0:
                pbar.set_postfix({"Process RAM": f"{get_current_ram_usage_gb():.2f} GB"})

        self.cache_count = cache_count
        print(f"[{'TRAIN' if is_train else 'VAL'}] Pinned RAM Buffer populated. Current Process RAM: {get_current_ram_usage_gb():.2f} GB.")

    def __len__(self):
        return self.cache_count + len(self.disk_fallback)

    def __getitem__(self, idx):
        if idx < self.cache_count:
            return self.tensors[idx], self.labels[idx]
        # Fallback for remaining files if any
        fallback_idx = idx - self.cache_count
        path, lbl = self.disk_fallback[fallback_idx]
        img = cv2.imread(str(path))
        if img is None:
            img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (img.astype(np.float32) / 255.0 - mean) / std
        return torch.from_numpy(np.transpose(arr, (2, 0, 1))), torch.tensor(lbl, dtype=torch.long)

def main():
    parser = argparse.ArgumentParser(description="AgriVision AI - 20GB RAM High-Capacity Full Unfrozen Training Engine")
    parser.add_argument("--target-ram-gb", type=float, default=20.0, help="Target system RAM usage in GB (e.g. 20.0)")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Per-device batch size")
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 75)
    print(" AGRIVISION AI: HIGH-CAPACITY FULL-UNFROZEN 20 GB RAM TRAINING RIG")
    print("=" * 75)
    print(f"Compute Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Total Host System RAM: {get_total_system_ram_gb():.1f} GB")
    print(f"Target Memory Allocation: {args.target_ram_gb:.1f} GB RAM")

    with open(CONFIG_DIR / "labels.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    num_classes = meta["num_classes"]
    id2label = {int(k): v for k, v in meta["id2label"].items()}
    label2id = meta["label2id"]

    # 1. Initialize High-RAM Dataset
    train_dataset = RAMCachedAgriDataset(
        DATA_DIR / "train",
        label2id,
        target_ram_gb=args.target_ram_gb,
        is_train=True
    )
    val_dataset = RAMCachedAgriDataset(
        DATA_DIR / "val",
        label2id,
        target_ram_gb=2.0,
        is_train=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=(device.type == "cuda"),
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size * 2,
        shuffle=False,
        pin_memory=(device.type == "cuda"),
        num_workers=0
    )

    print(f"\n[RAM STATUS] Process RAM after dataset allocation: {get_current_ram_usage_gb():.2f} GB")

    # 2. Load Model & UNFREEZE ALL 86.68 MILLION PARAMETERS
    print("\n[MODEL SETUP] Loading DINOv2-Base Foundation Model...")
    model = AutoModelForImageClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_classes,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    # UNFREEZE 100% OF PARAMETERS
    for param in model.parameters():
        param.requires_grad = True

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("=" * 75)
    print(f" TOTAL MODEL PARAMETERS:         {total_params:,}")
    print(f" UNFROZEN TRAINABLE PARAMETERS:  {trainable_params:,} (100.0% UNFROZEN)")
    print("=" * 75)
    print("Every layer active: 12 Transformer Blocks + Attention Projections + MLPs + Classifier Head")

    model = model.to(device)

    # 3. Layer-Wise Optimizer Setup
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if "classifier" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": LR_BACKBONE, "weight_decay": WEIGHT_DECAY},
        {"params": head_params, "lr": LR_HEAD, "weight_decay": WEIGHT_DECAY * 2},
    ])

    total_steps = (len(train_loader) // GRAD_ACCUM_STEPS) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.05),
        num_training_steps=total_steps
    )
    criterion = nn.CrossEntropyLoss()

    print(f"[OPTIMIZER] AdamW initialized. Full 86.6M parameter states allocated in memory.")
    print(f"[RAM STATUS] Total System RAM in Use: {get_current_ram_usage_gb():.2f} GB / Target: {args.target_ram_gb:.1f} GB")

    # 4. Training Loop
    best_val_f1 = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Full 86.6M Unfrozen]")
        for step, (tensors, targets) in enumerate(pbar):
            tensors, targets = tensors.to(device), targets.to(device)

            outputs = model(tensors, interpolate_pos_encoding=True)
            loss = criterion(outputs.logits, targets) / GRAD_ACCUM_STEPS
            loss.backward()

            if (step + 1) % GRAD_ACCUM_STEPS == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            running_loss += loss.item() * GRAD_ACCUM_STEPS * len(targets)
            preds = outputs.logits.argmax(dim=-1)
            correct += (preds == targets).sum().item()
            total += len(targets)

            if step % 20 == 0:
                pbar.set_postfix({
                    "Loss": f"{running_loss/total:.4f}",
                    "Acc": f"{correct/total*100:.1f}%",
                    "RAM": f"{get_current_ram_usage_gb():.1f}GB"
                })

        train_loss = running_loss / total
        train_acc = correct / total * 100.0

        # Evaluation Pass
        model.eval()
        val_preds = []
        val_targets = []
        with torch.no_grad():
            for tensors, targets in val_loader:
                tensors = tensors.to(device)
                outputs = model(tensors, interpolate_pos_encoding=True)
                val_preds.extend(outputs.logits.argmax(dim=-1).cpu().numpy())
                val_targets.extend(targets.numpy())

        val_acc = np.mean(np.array(val_preds) == np.array(val_targets)) * 100.0
        val_f1 = f1_score(val_targets, val_preds, average="macro") * 100.0

        print(f"\n[EPOCH {epoch} SUMMARY]")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Acc:    {val_acc:.2f}% | Val Macro-F1: {val_f1:.2f}%")
        print(f"Active RAM: {get_current_ram_usage_gb():.2f} GB")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(CKPT_DIR)
            print(f"--> Saved best fully-unfrozen model checkpoint to: {CKPT_DIR}")

    print("\n" + "=" * 75)
    print(" 20 GB RAM HIGH-CAPACITY TRAINING PASS COMPLETE")
    print(f" Best Validation Macro-F1: {best_val_f1:.2f}%")
    print("=" * 75)

if __name__ == "__main__":
    main()
