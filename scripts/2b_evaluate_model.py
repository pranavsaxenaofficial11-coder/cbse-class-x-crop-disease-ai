import json
from pathlib import Path

import albumentations as A
import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from albumentations.pytorch import ToTensorV2
from peft import PeftModel
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForImageClassification

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed" / "val"
CONFIG_DIR = ROOT_DIR / "config"
CKPT_DIR = ROOT_DIR / "checkpoints" / "dinov2_lora_best"
REPORT_DIR = ROOT_DIR / "checkpoints" / "eval_reports"

MODEL_NAME = "facebook/dinov2-base"
IMG_SIZE = 336


def extreme_degrade(image: np.ndarray, **kwargs) -> np.ndarray:
    small = cv2.resize(image, (80, 80), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)


class EvalDataset(Dataset):
    def __init__(self, split_dir: Path, label2id: dict, transform: A.Compose):
        self.samples = []
        self.transform = transform
        for cls_name, cls_id in label2id.items():
            cls_dir = split_dir / cls_name
            if cls_dir.exists():
                for p in cls_dir.iterdir():
                    if p.is_file():
                        self.samples.append((p, cls_id))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        p, label = self.samples[idx]
        raw = cv2.imread(str(p))
        if raw is None:
            img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        return self.transform(image=img)["image"], label


def run_eval(model, loader, device):
    preds, targets = [], []
    with torch.no_grad():
        for x, y in tqdm(loader):
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                logits = model(pixel_values=x, interpolate_pos_encoding=True).logits
            preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            targets.extend(y.numpy())
    return np.array(targets), np.array(preds)


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(CONFIG_DIR / "labels.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    label2id = meta["label2id"]
    id2label = {int(k): v for k, v in meta["id2label"].items()}
    class_names = [id2label[i] for i in range(meta["num_classes"])]

    base = AutoModelForImageClassification.from_pretrained(
        MODEL_NAME, num_labels=meta["num_classes"], id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True
    )
    model = PeftModel.from_pretrained(base, CKPT_DIR).to(device).eval()

    clean_tf = A.Compose(
        [
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )
    stress_tf = A.Compose(
        [
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.Lambda(image=extreme_degrade),
            A.ImageCompression(quality_range=(20, 30), p=1.0),
            A.GaussianBlur(blur_limit=(5, 5), p=1.0),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )

    clean_loader = DataLoader(EvalDataset(DATA_DIR, label2id, clean_tf), batch_size=16, num_workers=0)
    stress_loader = DataLoader(EvalDataset(DATA_DIR, label2id, stress_tf), batch_size=16, num_workers=0)

    print("[INFO] Evaluating on Clean Validation Set...")
    y_true, y_pred = run_eval(model, clean_loader, device)
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0)
    with open(REPORT_DIR / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)
    print(report)

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(max(12, len(class_names) * 0.35), max(10, len(class_names) * 0.35)))
    sns.heatmap(cm, cmap="Greens", xticklabels=class_names, yticklabels=class_names)
    plt.title("Agri-Vision Validation Confusion Matrix")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    print("[INFO] Running Low-Resolution + Heavy JPEG Stress Test (80px + Q25 + Blur)...")
    ys_true, ys_pred = run_eval(model, stress_loader, device)
    stress_acc = float(np.mean(ys_true == ys_pred))
    stress_f1 = f1_score(ys_true, ys_pred, average="macro", zero_division=0)
    print(f"[STRESS TEST] Accuracy: {stress_acc:.4f} | Macro-F1: {stress_f1:.4f}")


if __name__ == "__main__":
    main()
