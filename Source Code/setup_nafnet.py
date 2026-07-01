"""
setup_nafnet.py  –  One-shot setup script for NAFNet-GoPro deblurring demo
Run: python setup_nafnet.py
"""
import os, sys, subprocess, urllib.request, shutil
from pathlib import Path

ROOT = Path(__file__).parent

# ── 1. Clone NAFNet repo ──────────────────────────────────────────────────────
nafnet_dir = ROOT / "NAFNet"
if not nafnet_dir.exists():
    print("[1/4] Cloning NAFNet repository…")
    subprocess.run(
        ["git", "clone", "https://github.com/megvii-research/NAFNet", str(nafnet_dir)],
        check=True
    )
else:
    print("[1/4] NAFNet directory already exists, skipping clone.")

# ── 2. Install basicsr (NAFNet dependency) ────────────────────────────────────
print("[2/4] Installing basicsr & dependencies…")
subprocess.run([sys.executable, "-m", "pip", "install", "basicsr", "flask", "flask-cors", "Pillow", "numpy"], check=True)

# ── 3. Install NAFNet in development mode ────────────────────────────────────
print("[3/4] Installing NAFNet (setup.py develop --no_cuda_ext)…")
try:
    subprocess.run(
        [sys.executable, "setup.py", "develop", "--no_cuda_ext"],
        cwd=str(nafnet_dir), check=True
    )
except subprocess.CalledProcessError:
    print("  ⚠  setup.py failed — trying pip install -e instead")
    subprocess.run([sys.executable, "-m", "pip", "install", "-e", str(nafnet_dir)], check=True)

# ── 4. Download pretrained model ──────────────────────────────────────────────
models_dir = ROOT / "pretrained_models"
models_dir.mkdir(exist_ok=True)
model_path = models_dir / "NAFNet-GoPro-width32.pth"

GDRIVE_URL = (
    "https://huggingface.co/datasets/abhishek/NAFNet-GoPro/resolve/main/"
    "NAFNet-GoPro-width32.pth"
)

ALT_MSG = """
  ──────────────────────────────────────────────────────────────────
  Automatic model download may fail due to Google Drive restrictions.
  Please manually download NAFNet-GoPro-width32.pth from one of:

    • Google Drive (official):
      https://drive.google.com/file/d/1Fr2QadtDCEXg6iwWX8OzeZLbHOx2t5Bj

    • HuggingFace mirror:
      https://huggingface.co/datasets/abhishek/NAFNet-GoPro

  Place the .pth file at:
    {path}
  ──────────────────────────────────────────────────────────────────
""".format(path=model_path)

if model_path.exists():
    print(f"[4/4] Model already present at {model_path}, skipping download.")
else:
    print(f"[4/4] Downloading NAFNet-GoPro-width32.pth …")
    try:
        urllib.request.urlretrieve(GDRIVE_URL, str(model_path))
        print(f"  ✓ Saved to {model_path}")
    except Exception as exc:
        print(f"  ✗ Download failed: {exc}")
        print(ALT_MSG)

print("\n✅  Setup complete!")
print("   Run the server with:  python app.py")
print("   Then open:            http://localhost:5000")
