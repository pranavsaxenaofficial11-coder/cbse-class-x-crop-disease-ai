import json
import os
import time
from pathlib import Path

import cv2
import nncf
import numpy as np
import openvino as ov
import psutil
import torch
import torch.nn as nn
from peft import PeftModel
from transformers import AutoModelForImageClassification

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT_DIR / "config"
CKPT_DIR = ROOT_DIR / "checkpoints" / "dinov2_lora_best"
VAL_DIR = ROOT_DIR / "data" / "processed" / "val"
OV_DIR = ROOT_DIR / "model_openvino"

MODEL_NAME = "facebook/dinov2-base"
IMG_SIZE = 336


class Dinov2ExportWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=pixel_values, interpolate_pos_encoding=True).logits


def preprocess_for_calibration(img_path: Path) -> np.ndarray:
    raw = cv2.imread(str(img_path))
    if raw is None:
        raw = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    img = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    return np.transpose(img, (2, 0, 1))[None, ...]


def benchmark_openvino(model_xml: Path, runs: int = 30) -> None:
    core = ov.Core()
    compiled = core.compile_model(str(model_xml), "CPU")
    infer_req = compiled.create_infer_request()
    dummy = np.random.randn(1, 3, IMG_SIZE, IMG_SIZE).astype(np.float32)

    for _ in range(5):
        infer_req.infer({0: dummy})

    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        infer_req.infer({0: dummy})
        latencies.append((time.perf_counter() - t0) * 1000.0)

    rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    size_mb = sum(f.stat().st_size for f in model_xml.parent.glob("*")) / (1024 * 1024)
    print(
        f"[BENCHMARK] {model_xml.parent.name.upper()} | "
        f"Mean Latency: {np.mean(latencies):.1f} ms | P95: {np.percentile(latencies, 95):.1f} ms | "
        f"Disk Size: {size_mb:.1f} MB | Process RAM: {rss_mb:.1f} MB"
    )


def main():
    with open(CONFIG_DIR / "labels.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    id2label = {int(k): v for k, v in meta["id2label"].items()}

    print("[INFO] Merging LoRA weights into DINOv2-Base...")
    base = AutoModelForImageClassification.from_pretrained(
        MODEL_NAME,
        num_labels=meta["num_classes"],
        id2label=id2label,
        label2id=meta["label2id"],
        ignore_mismatched_sizes=True,
    )
    merged = PeftModel.from_pretrained(base, CKPT_DIR).merge_and_unload().eval().cpu()
    wrapper = Dinov2ExportWrapper(merged).eval()

    onnx_path = OV_DIR / "agrivision_merged.onnx"
    OV_DIR.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)

    print(f"[INFO] Exporting merged model to ONNX: {onnx_path}")
    torch.onnx.export(
        wrapper,
        dummy_input,
        str(onnx_path),
        input_names=["pixel_values"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    print("[INFO] Converting ONNX to OpenVINO FP16 IR...")
    ov_model = ov.convert_model(str(onnx_path))
    fp16_dir = OV_DIR / "fp16"
    fp16_dir.mkdir(parents=True, exist_ok=True)
    fp16_xml = fp16_dir / "model.xml"
    ov.save_model(ov_model, str(fp16_xml), compress_to_fp16=True)

    print("[INFO] Running NNCF Post-Training INT8 Quantization (up to 150 calibration samples)...")
    calib_paths = [p for p in VAL_DIR.rglob("*") if p.is_file()][:150]
    calib_data = [preprocess_for_calibration(p) for p in calib_paths]
    if not calib_data:
        calib_data = [np.random.randn(1, 3, IMG_SIZE, IMG_SIZE).astype(np.float32) for _ in range(32)]

    calibration_dataset = nncf.Dataset(calib_data)
    quantized_model = nncf.quantize(
        ov_model,
        calibration_dataset,
        preset=nncf.QuantizationPreset.MIXED,
        subset_size=len(calib_data),
    )

    int8_dir = OV_DIR / "int8"
    int8_dir.mkdir(parents=True, exist_ok=True)
    int8_xml = int8_dir / "model.xml"
    ov.save_model(quantized_model, str(int8_xml))

    if onnx_path.exists():
        onnx_path.unlink()

    benchmark_openvino(fp16_xml)
    benchmark_openvino(int8_xml)


if __name__ == "__main__":
    main()
