import io
import json
import os
import shutil
import time
import zipfile
from pathlib import Path
import urllib.request
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForImageClassification
from peft import PeftModel
import numpy as np

# Machine B Edge Continuous Training Engine
SERVER_URL = os.environ.get("AGRI_SERVER_URL", "http://127.0.0.1:8000")
EDGE_ROOT = Path(__file__).resolve().parent.parent
LOCAL_DATA = EDGE_ROOT / "data" / "edge_training"
LOCAL_DATA.mkdir(parents=True, exist_ok=True)
CONFIG_DIR = EDGE_ROOT / "config"
CKPT_DIR = EDGE_ROOT / "checkpoints" / "dinov2_lora_best"
UPDATED_CKPT_DIR = EDGE_ROOT / "checkpoints" / "dinov2_lora_edge_updated"

class EdgeVerifiedDataset(Dataset):
    def __init__(self, samples, label2id):
        self.samples = samples  # list of (img_path, label_str)
        self.label2id = label2id
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB").resize((336, 336), Image.BILINEAR)
        arr = (np.asarray(img, dtype=np.float32) / 255.0 - self.mean) / self.std
        tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1)))
        target = self.label2id.get(label, 0)
        return tensor, torch.tensor(target, dtype=torch.long)

def fetch_verified_from_server():
    sync_url = f"{SERVER_URL.rstrip('/')}/api/sync/verified"
    print(f"[MACHINE B] Fetching verified training bundle from: {sync_url}...")
    try:
        req = urllib.request.Request(sync_url, headers={"User-Agent": "AgriVision-Edge-Client/1.0"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            content = resp.read()
            if len(content) < 100:
                print("[MACHINE B] No new verified data available on server.")
                return False
            zip_buffer = io.BytesIO(content)
            with zipfile.ZipFile(zip_buffer) as zf:
                zf.extractall(LOCAL_DATA)
            print(f"[MACHINE B] Successfully synced verified samples to: {LOCAL_DATA}")
            return True
    except Exception as e:
        print(f"[MACHINE B] Sync error connecting to {sync_url}: {e}")
        return False

def run_edge_fine_tuning(epochs: int = 2, lr: float = 3e-5, batch_size: int = 4):
    target_ram_gb = float(os.environ.get("TARGET_RAM_GB", "20.0"))
    unfreeze_all = os.environ.get("UNFREEZE_ALL", "1") in ("1", "true", "True")

    print("[MACHINE B] Commencing Edge Incremental Fine-Tuning Pass...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[MACHINE B] Compute Device: {device}")
    print(f"[MACHINE B] Target RAM Configuration: {target_ram_gb:.1f} GB")
    print(f"[MACHINE B] Unfreeze All Parameters: {unfreeze_all}")

    with open(CONFIG_DIR / "labels.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    num_classes = meta["num_classes"]
    id2label = {int(k): v for k, v in meta["id2label"].items()}
    label2id = meta["label2id"]

    # Collect verified samples categorized by disease folder
    samples = []
    for class_folder in LOCAL_DATA.iterdir():
        if class_folder.is_dir() and class_folder.name in label2id:
            for img_file in class_folder.glob("*.jpg"):
                samples.append((img_file, class_folder.name))

    if not samples:
        print("[MACHINE B] No structured verified samples found in queue. System is current.")
        return

    print(f"[MACHINE B] Loaded {len(samples)} verified farmer samples for edge adaptation.")
    dataset = EdgeVerifiedDataset(samples, label2id)
    loader = DataLoader(dataset, batch_size=min(batch_size, len(samples)), shuffle=True, pin_memory=(device.type == "cuda"))

    print("[MACHINE B] Loading DINOv2-Base model for adaptation...")
    base_model = AutoModelForImageClassification.from_pretrained(
        "facebook/dinov2-base",
        num_labels=num_classes,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    
    if unfreeze_all:
        # UNFREEZE ALL 86.68 MILLION PARAMETERS
        model = PeftModel.from_pretrained(base_model, CKPT_DIR).merge_and_unload().to(device)
        for param in model.parameters():
            param.requires_grad = True
        total_p = sum(p.numel() for p in model.parameters())
        trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[MACHINE B] Model Unfrozen: {trainable_p:,}/{total_p:,} parameters (100.0% FULL UNFROZEN)")
    else:
        model = PeftModel.from_pretrained(base_model, CKPT_DIR, is_trainable=True).to(device)
        total_p = sum(p.numel() for p in model.parameters())
        trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[MACHINE B] LoRA Mode: {trainable_p:,}/{total_p:,} parameters trainable")

    model.train()
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0
        for tensors, targets in loader:
            tensors, targets = tensors.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(tensors, interpolate_pos_encoding=True)
            loss = criterion(outputs.logits, targets)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * len(targets)
            preds = outputs.logits.argmax(dim=-1)
            correct += (preds == targets).sum().item()
            total += len(targets)

        avg_loss = epoch_loss / max(1, total)
        acc = correct / max(1, total) * 100.0
        print(f"[MACHINE B] Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Training Accuracy: {acc:.1f}%")

    # Save updated LoRA adapter
    UPDATED_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(UPDATED_CKPT_DIR)
    print(f"[MACHINE B] Updated model weights saved to: {UPDATED_CKPT_DIR}")
    print("[MACHINE B] Edge adaptation finished. Next sync cycle scheduled.")

if __name__ == "__main__":
    fetch_verified_from_server()
    run_edge_fine_tuning()
