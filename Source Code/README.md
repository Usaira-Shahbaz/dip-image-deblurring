# NAFNet-GoPro · Random Motion Blur Deblurring Demo
### Web UI · Flask backend · NAFNet-GoPro-width32 checkpoint

---

## Quick Start

### Step 1 — Install dependencies
```powershell
pip install flask flask-cors Pillow numpy torch torchvision basicsr
```

### Step 2 — Clone NAFNet & install
```powershell
git clone https://github.com/megvii-research/NAFNet
cd NAFNet
python setup.py develop --no_cuda_ext
cd ..
```

### Step 3 — Download the pretrained model
Download **NAFNet-GoPro-width32.pth** from the official Google Drive:

> https://drive.google.com/file/d/1Fr2QadtDCEXg6iwWX8OzeZLbHOx2t5Bj

Place it at:
```
pretrained_models/NAFNet-GoPro-width32.pth
```

### Step 4 — Run the server
```powershell
python app.py
```

### Step 5 — Open the browser
```
http://localhost:5000
```

---

## Project Structure
```
dip(demo NAFNET)/
├── app.py                          # Flask backend + NAFNet inference
├── setup_nafnet.py                 # Automated setup helper
├── requirements.txt
├── templates/
│   └── index.html                  # Web UI (upload + compare slider)
├── pretrained_models/
│   └── NAFNet-GoPro-width32.pth    # ← Place downloaded model here
├── NAFNet/                         # ← Cloned from GitHub
├── uploads/                        # Auto-created
└── results/                        # Auto-created
```

---

## Alternative: One-shot automated setup
```powershell
python setup_nafnet.py
```

---

## Features
- Drag & drop or click to upload any blurry image
- Real-time progress bar during inference
- Interactive before/after comparison slider
- Inference time, device (GPU/CPU), and resolution stats
- One-click download of the deblurred result
