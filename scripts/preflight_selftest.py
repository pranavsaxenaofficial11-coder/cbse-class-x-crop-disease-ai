import json
import numpy as np
import openvino as ov
from PIL import Image
from pathlib import Path

root = Path(r'C:\Users\prana\agri-vision-ai')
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
