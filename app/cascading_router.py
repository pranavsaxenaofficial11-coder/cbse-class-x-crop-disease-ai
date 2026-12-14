import base64
import json
import os
import re
import time
import urllib.request
import urllib.error
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT_DIR / "config"
KEYS_FILE = CONFIG_DIR / "api_keys.json"

DEFAULT_KEYS = [
    os.environ.get("OPENROUTER_API_KEY_1", ""),
    os.environ.get("OPENROUTER_API_KEY_2", ""),
    os.environ.get("OPENROUTER_API_KEY_3", ""),
    os.environ.get("OPENROUTER_API_KEY_4", ""),
]
DEFAULT_KEYS = [k for k in DEFAULT_KEYS if k.strip()]

def _is_valid_api_key(key: str) -> bool:
    """Return True if key is non-empty and not an unconfigured placeholder."""
    cleaned = key.strip()
    if not cleaned:
        return False
    upper = cleaned.upper()
    if upper.startswith("YOUR_OPENROUTER_KEY") or upper.startswith("YOUR_API_KEY") or upper in {"PLACEHOLDER", "NONE", "NULL"}:
        return False
    return True


class CascadingModelRouter:
    def __init__(self):
        self.keys: List[str] = [k.strip() for k in DEFAULT_KEYS if _is_valid_api_key(k)]
        self.current_key_idx: int = 0
        self.esp32_url: str = os.environ.get("ESP32_MODEL_URL", "http://192.168.4.1/predict")
        self.load_keys()

    def load_keys(self):
        if KEYS_FILE.exists():
            try:
                with open(KEYS_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    file_keys = data.get("openrouter_keys", [])
                    if isinstance(file_keys, list):
                        self.keys = [k.strip() for k in file_keys if isinstance(k, str) and _is_valid_api_key(k)]
                    self.esp32_url = data.get("esp32_url", self.esp32_url)
            except Exception as e:
                print(f"[ROUTER] Error loading keys file: {e}")

    def save_keys(self, new_keys: List[str], esp32_url: Optional[str] = None):
        self.keys = [k.strip() for k in new_keys if isinstance(k, str) and _is_valid_api_key(k)]
        if esp32_url:
            self.esp32_url = esp32_url
        self.current_key_idx = 0
        with open(KEYS_FILE, "w", encoding="utf-8") as f:
            json.dump({
                "openrouter_keys": self.keys,
                "esp32_url": self.esp32_url,
                "updated_at": time.time()
            }, f, indent=2)

    def rotate_key(self) -> Optional[str]:
        if not self.keys:
            return None
        self.current_key_idx = (self.current_key_idx + 1) % len(self.keys)
        return self.keys[self.current_key_idx]

    def query_openrouter(self, img_bytes: bytes, crop_hint: str = "ALL") -> Tuple[bool, Optional[dict], str]:
        active_keys = [k.strip() for k in self.keys if isinstance(k, str) and _is_valid_api_key(k)]
        if not active_keys:
            return False, None, "No valid OpenRouter API keys configured."
        if active_keys != self.keys:
            self.keys = active_keys
            self.current_key_idx = 0

        base64_img = base64.b64encode(img_bytes).decode("utf-8")
        prompt = (
            "Analyze this agricultural foliage image carefully. "
            "Identify: 1. Crop species (e.g. Wheat, Rice, Tomato, etc.), or explicitly 'Not_A_Leaf' if non-plant/animal/object. "
            "2. Specific pathology or 'Healthy'. "
            "Respond strictly in JSON format: {\"is_plant_leaf\": bool, \"crop\": string, \"condition\": string, \"confidence\": float}."
        )

        attempts = 0
        max_attempts = len(self.keys)

        while attempts < max_attempts:
            key = self.keys[self.current_key_idx]
            attempts += 1
            headers = {
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "http://127.0.0.1:8000",
                "X-Title": "AgriVision AI",
            }
            payload = {
                "model": "google/gemini-2.0-flash-001",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}}
                        ]
                    }
                ],
                "temperature": 0.1,
                "max_tokens": 150
            }

            try:
                req = urllib.request.Request(
                    "https://openrouter.ai/api/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST"
                )
                with urllib.request.urlopen(req, timeout=8) as response:
                    res_body = json.loads(response.read().decode("utf-8"))
                    text = res_body["choices"][0]["message"]["content"]
                    # Extract JSON block
                    match = re.search(r"\{[\s\S]*?\}", text)
                    if match:
                        parsed = json.loads(match.group(0))
                        return True, parsed, f"OpenRouter Success (Key #{self.current_key_idx + 1})"
            except urllib.error.HTTPError as e:
                # 409 Conflict, 429 Rate Limit, 401/403 Invalid -> Auto Rotate
                print(f"[ROUTER] OpenRouter HTTP {e.code} on Key #{self.current_key_idx + 1}. Rotating key...")
                self.rotate_key()
            except Exception as ex:
                print(f"[ROUTER] OpenRouter network/timeout error on Key #{self.current_key_idx + 1}: {ex}. Rotating...")
                self.rotate_key()

        return False, None, "All OpenRouter keys exhausted (409/429/timeout). Falling back."

    def query_esp32_s3(self, img_bytes: bytes) -> Tuple[bool, Optional[dict], str]:
        try:
            req = urllib.request.Request(
                self.esp32_url,
                data=img_bytes,
                headers={"Content-Type": "image/jpeg"},
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                res = json.loads(resp.read().decode("utf-8"))
                return True, res, "ESP32-S3 Edge Node Success"
        except Exception as e:
            return False, None, f"ESP32-S3 Offline/Unreachable ({e})"

ROUTER = CascadingModelRouter()
