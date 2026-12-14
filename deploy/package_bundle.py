import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BUNDLE_ZIP = ROOT_DIR / "deploy" / "agrivision_cpu_bundle.zip"

INCLUDE_PATHS = [
    ROOT_DIR / "requirements_cpu.txt",
    ROOT_DIR / "config",
    ROOT_DIR / "app",
    ROOT_DIR / "model_openvino" / "fp16" if (ROOT_DIR / "model_openvino" / "fp16").exists() else ROOT_DIR / "model_openvino" / "int8",
    ROOT_DIR / "deploy" / "agrivision.service",
    ROOT_DIR / "deploy" / "install_windows_service.ps1",
]


def main():
    if BUNDLE_ZIP.exists():
        BUNDLE_ZIP.unlink()

    with zipfile.ZipFile(BUNDLE_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in INCLUDE_PATHS:
            if not path.exists():
                print(f"[WARN] Missing path skipped: {path}")
                continue
            if path.is_file():
                zf.write(path, path.relative_to(ROOT_DIR))
            else:
                for f in path.rglob("*"):
                    if f.is_file() and "__pycache__" not in f.parts:
                        zf.write(f, f.relative_to(ROOT_DIR))

    size_mb = BUNDLE_ZIP.stat().st_size / (1024 * 1024)
    print(f"[DONE] Created offline deployment bundle: {BUNDLE_ZIP} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
