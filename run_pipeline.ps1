# AgriVision AI Master Pipeline Runner (Idempotent & Restart-Resilient)
$ErrorActionPreference = "Continue"
$AppDir = "C:\agri-vision-ai"
if (-not (Test-Path $AppDir)) {
    $AppDir = "C:\Users\prana\agri-vision-ai"
}
Set-Location $AppDir

$LogFile = "$AppDir\pipeline_execution.log"
function Log-Msg($msg) {
    $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$timestamp] $msg"
    Write-Host $line
    Add-Content -Path $LogFile -Value $line -Encoding utf8
}

Log-Msg "=== STARTING / RESUMING AGRIVISION AI PIPELINE ==="
Log-Msg "Working directory: $AppDir"

# Step 1: Python Virtual Environment & CUDA Verification
$VenvPython = "$AppDir\venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Log-Msg "Creating virtual environment at $AppDir\venv..."
    python -m venv "$AppDir\venv"
}

$CudaCheck = & $VenvPython -c "import torch; print(torch.cuda.is_available())" 2>$null
if ($CudaCheck -eq "True") {
    Log-Msg "Virtual environment verified: PyTorch with CUDA acceleration is active on RTX 4050."
} else {
    Log-Msg "Installing/verifying requirements..."
    & $VenvPython -m pip install -r "$AppDir\requirements_gpu.txt" 2>&1 | Out-File -Append -FilePath $LogFile -Encoding utf8
}

# Step 2: Phase 1 (Data Ingestion & Merge)
if (-not (Test-Path "$AppDir\config\labels.json")) {
    Log-Msg "Starting Phase 1: scripts/1_download_and_merge.py..."
    & $VenvPython "$AppDir\scripts\1_download_and_merge.py" 2>&1 | Tee-Object -Append -FilePath $LogFile
} else {
    Log-Msg "Phase 1 already complete (config/labels.json exists). Skipping to next phase."
}

# Step 3: Phase 2 (DINOv2 LoRA Training)
$LoRaCkpt = "$AppDir\checkpoints\dinov2_lora_best\adapter_model.safetensors"
$LoRaCkptBin = "$AppDir\checkpoints\dinov2_lora_best\adapter_model.bin"
if ((-not (Test-Path $LoRaCkpt)) -and (-not (Test-Path $LoRaCkptBin))) {
    Log-Msg "Starting Phase 2: scripts/2_train_dinov2.py..."
    & $VenvPython "$AppDir\scripts\2_train_dinov2.py" 2>&1 | Tee-Object -Append -FilePath $LogFile
} else {
    Log-Msg "Phase 2 already complete (LoRA checkpoint exists). Skipping."
}

# Step 4: Phase 2b (Evaluation)
$EvalReport = "$AppDir\checkpoints\eval_reports\classification_report.txt"
if (-not (Test-Path $EvalReport)) {
    Log-Msg "Starting Phase 2b: scripts/2b_evaluate_model.py..."
    & $VenvPython "$AppDir\scripts\2b_evaluate_model.py" 2>&1 | Tee-Object -Append -FilePath $LogFile
} else {
    Log-Msg "Phase 2b already complete (classification_report.txt exists). Skipping."
}

# Step 5: Phase 3 (OpenVINO Export & Benchmark)
$OvModelXml = "$AppDir\model_openvino\int8\model.xml"
$OvFp16Xml = "$AppDir\model_openvino\fp16\model.xml"
if ((-not (Test-Path $OvModelXml)) -and (-not (Test-Path $OvFp16Xml))) {
    Log-Msg "Starting Phase 3: scripts/3_export_openvino.py..."
    & $VenvPython "$AppDir\scripts\3_export_openvino.py" 2>&1 | Tee-Object -Append -FilePath $LogFile
} else {
    Log-Msg "Phase 3 already complete (OpenVINO IR models exist). Skipping."
}

# Step 6: Phase 5 (Bundle Creation)
$BundleZip = "$AppDir\deploy\agrivision_cpu_bundle.zip"
if (-not (Test-Path $BundleZip)) {
    Log-Msg "Starting Phase 5: deploy/package_bundle.py..."
    & $VenvPython "$AppDir\deploy\package_bundle.py" 2>&1 | Tee-Object -Append -FilePath $LogFile
} else {
    Log-Msg "Phase 5 already complete (agrivision_cpu_bundle.zip exists). Skipping."
}

# Step 6b: Pre-flight Self Test Verification
Log-Msg "Running Pre-Flight Self-Test against sample validation inputs..."
$SelfTestScript = @"
import json
import numpy as np
import openvino as ov
from PIL import Image
from pathlib import Path

root = Path(r'$AppDir')
int8_xml = root / 'model_openvino' / 'int8' / 'model.xml'
fp16_xml = root / 'model_openvino' / 'fp16' / 'model.xml'
model_xml = int8_xml if int8_xml.exists() else fp16_xml

with open(root / 'config' / 'labels.json', 'r', encoding='utf-8') as f:
    meta = json.load(f)
id2label = {int(k): v for k, v in meta['id2label'].items()}

core = ov.Core()
compiled = core.compile_model(str(model_xml), 'CPU')
output_layer = compiled.output(0)

val_dir = root / 'data' / 'processed' / 'val'
test_samples = list(val_dir.rglob('*.jpg'))[:5]
print(f'[SELF-TEST] Testing {len(test_samples)} validation samples against {model_xml.parent.name.upper()} model...')

correct = 0
for p in test_samples:
    expected_class = p.parent.name
    img = Image.open(p).convert('RGB').resize((384, 384))
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    tensor = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)
    logits = compiled([tensor])[output_layer][0]
    pred_idx = int(np.argmax(logits))
    pred_class = id2label[pred_idx]
    match = (pred_class == expected_class)
    if match: correct += 1
    print(f'  Sample: {p.name} | Expected: {expected_class} | Predicted: {pred_class} | Match: {match}')

print(f'[SELF-TEST COMPLETE] Score: {correct}/{len(test_samples)} tested.')
"@
$SelfTestPath = "$AppDir\scripts\preflight_selftest.py"
Set-Content -Path $SelfTestPath -Value $SelfTestScript -Encoding utf8
& $VenvPython $SelfTestPath 2>&1 | Tee-Object -Append -FilePath $LogFile

# Step 6c: Generate Comprehensive Word Document Report
Log-Msg "Generating comprehensive Word report: AgriVision_AI_Execution_and_Verification_Report.docx..."
& $VenvPython "$AppDir\scripts\generate_report_docx.py" 2>&1 | Tee-Object -Append -FilePath $LogFile

# Step 7: Launch Server
Log-Msg "Pipeline execution complete! Launching Agri-Vision offline FastAPI server..."
& $VenvPython -m uvicorn app.server:app --host 0.0.0.0 --port 8000 2>&1 | Tee-Object -Append -FilePath $LogFile
