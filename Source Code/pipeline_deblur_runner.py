"""
Ultimate Deblur Pipeline Runner
================================
10-Stage pipeline:
  Stage 1  — Pre-processing      : normalize, pad to multiples of 8
  Stage 2  — FFT Blur Detection  : frequency analysis — motion vs defocus
  Stage 3  — Motion Deblur       : Restormer (Single_Image_Motion_Deblurring.pth)
  Stage 4  — Defocus Deblur      : Restormer (single_image_defocus_deblurring.pth)
  Stage 5  — Wavelet HF Boost    : PyWavelets — boost HH/HL/LH subbands x1.15
  Stage 6  — NAFNet Cleanup      : NAFNet-REDS-width64.pth — ringing & haze
  Stage 7  — DiffBIR Diffusion   : graceful stub (requires diffbir_v2.1.pth)
  Stage 8  — Real-ESRGAN         : RealESRGAN_x2plus.pth — texture & micro-detail
  Stage 9  — Edge-Aware Sharpen  : unsharp mask on high-variance regions only
  Stage 10 — Post-process        : clip, LAB color correction, histogram stretch, uint8, PNG
"""

import os
import sys
import time
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR        = os.path.abspath(os.path.dirname(__file__))
MODELS_DIR      = os.path.join(BASE_DIR, "pretrained_models")
NAFNET_DIR      = os.path.join(BASE_DIR, "NAFNet")

MOTION_PTH      = os.path.join(MODELS_DIR, "Single_Image_Motion_Deblurring.pth")
DEFOCUS_PTH     = os.path.join(MODELS_DIR, "single_image_defocus_deblurring.pth")
NAFNET_REDS_PTH = os.path.join(MODELS_DIR, "NAFNet-REDS-width64.pth")
ESRGAN_X2_PTH   = os.path.join(MODELS_DIR, "RealESRGAN_x2plus.pth")
ESRGAN_X4_PTH   = os.path.join(MODELS_DIR, "RealESRGAN_x4plus.pth")  # fallback
DIFFBIR_PTH     = os.path.join(MODELS_DIR, "diffbir_v2.1.pth")        # official DiffBIR checkpoint

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Model Cache
# ---------------------------------------------------------------------------
_model_cache: dict = {}


def _free_gpu_memory():
    """Clear cached models and empty CUDA VRAM to prevent OOM errors on limited GPUs."""
    _model_cache.clear()
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Step availability check
# ---------------------------------------------------------------------------
def get_pipeline_model_status() -> dict:
    """Return availability of each pipeline model checkpoint."""
    esrgan_available = os.path.exists(ESRGAN_X2_PTH) or os.path.exists(ESRGAN_X4_PTH)
    esrgan_label = (
        "RealESRGAN_x2plus" if os.path.exists(ESRGAN_X2_PTH) else
        "RealESRGAN_x4plus (fallback)" if os.path.exists(ESRGAN_X4_PTH) else
        "missing"
    )

    # Check if pywt is available
    try:
        import pywt  # noqa: F401
        wavelet_available = True
    except ImportError:
        wavelet_available = False

    return {
        "motion":   {"available": os.path.exists(MOTION_PTH),      "path": MOTION_PTH},
        "defocus":  {"available": os.path.exists(DEFOCUS_PTH),     "path": DEFOCUS_PTH},
        "nafnet":   {"available": os.path.exists(NAFNET_REDS_PTH), "path": NAFNET_REDS_PTH},
        "esrgan":   {"available": esrgan_available, "label": esrgan_label},
        "diffbir":  {"available": os.path.exists(DIFFBIR_PTH),     "path": DIFFBIR_PTH},
        "wavelet":  {"available": wavelet_available, "note": "PyWavelets library"},
        "fft":      {"available": True, "note": "numpy built-in"},
        "lab":      {"available": True, "note": "opencv built-in"},
    }


# ---------------------------------------------------------------------------
# Helpers: tensor <-> numpy
# ---------------------------------------------------------------------------
def _np_to_tensor(img_rgb_f32: np.ndarray) -> torch.Tensor:
    """HxWx3 float32 [0,1] → 1xCxHxW tensor"""
    t = torch.from_numpy(img_rgb_f32.transpose(2, 0, 1)).unsqueeze(0).float()
    return t.to(DEVICE)


def _tensor_to_np(t: torch.Tensor) -> np.ndarray:
    """1xCxHxW tensor → HxWx3 float32 [0,1] (clipped)"""
    arr = t.squeeze(0).permute(1, 2, 0).cpu().float().numpy()
    return np.clip(arr, 0.0, 1.0)


def _pad8(img: np.ndarray):
    """Pad image so H and W are multiples of 8. Returns (padded, (h,w))."""
    h, w = img.shape[:2]
    ph = (8 - h % 8) % 8
    pw = (8 - w % 8) % 8
    padded = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    return padded, (h, w)


# ---------------------------------------------------------------------------
# Model Loaders
# ---------------------------------------------------------------------------
def _load_restormer_motion():
    key = "restormer_motion"
    if key in _model_cache:
        return _model_cache[key]
    if not os.path.exists(MOTION_PTH):
        return None
    print("[Pipeline] Loading Restormer-Motion ...")
    sys.path.insert(0, BASE_DIR)
    from restormer import Restormer
    net = Restormer(
        inp_channels=3, out_channels=3,
        dim=48, num_blocks=[4, 6, 6, 8],
        num_refinement_blocks=4,
        heads=[1, 2, 4, 8],
        ffn_expansion_factor=2.66,
        bias=False,
        LayerNorm_type="WithBias",
        dual_pixel_task=False,
    )
    ckpt = torch.load(MOTION_PTH, map_location=DEVICE, weights_only=True)
    state = ckpt.get("params", ckpt.get("state_dict", ckpt))
    net.load_state_dict(state, strict=True)
    net.eval().to(DEVICE)
    _model_cache[key] = net
    print("[Pipeline] Restormer-Motion loaded.")
    return net


def _load_restormer_defocus():
    key = "restormer_defocus"
    if key in _model_cache:
        return _model_cache[key]
    if not os.path.exists(DEFOCUS_PTH):
        return None
    print("[Pipeline] Loading Restormer-Defocus ...")
    sys.path.insert(0, BASE_DIR)
    from restormer import Restormer
    net = Restormer(
        inp_channels=3, out_channels=3,
        dim=48, num_blocks=[4, 6, 6, 8],
        num_refinement_blocks=4,
        heads=[1, 2, 4, 8],
        ffn_expansion_factor=2.66,
        bias=False,
        LayerNorm_type="WithBias",
        dual_pixel_task=False,
    )
    ckpt = torch.load(DEFOCUS_PTH, map_location=DEVICE, weights_only=True)
    state = ckpt.get("params", ckpt.get("state_dict", ckpt))
    net.load_state_dict(state, strict=True)
    net.eval().to(DEVICE)
    _model_cache[key] = net
    print("[Pipeline] Restormer-Defocus loaded.")
    return net


def _load_nafnet_reds():
    key = "nafnet_reds"
    if key in _model_cache:
        return _model_cache[key]
    if not os.path.exists(NAFNET_REDS_PTH):
        return None
    if NAFNET_DIR not in sys.path:
        sys.path.insert(0, NAFNET_DIR)
    print("[Pipeline] Loading NAFNet-REDS ...")
    from basicsr.models import create_model
    from basicsr.utils.options import parse

    opt_path = os.path.join(NAFNET_DIR, "options/test/REDS/NAFNet-width64.yml")
    if not os.path.exists(opt_path):
        return _load_nafnet_reds_manual()

    opt = parse(opt_path, is_train=False)
    opt["dist"] = False
    opt["path"]["pretrain_network_g"] = NAFNET_REDS_PTH
    opt["num_gpu"] = 1 if torch.cuda.is_available() else 0
    m = create_model(opt)
    _model_cache[key] = m
    print("[Pipeline] NAFNet-REDS loaded.")
    return m


def _load_nafnet_reds_manual():
    """Fallback: load NAFNet-REDS without yml by building the net directly."""
    key = "nafnet_reds"
    if NAFNET_DIR not in sys.path:
        sys.path.insert(0, NAFNET_DIR)
    try:
        from basicsr.archs.nafnet_arch import NAFNet
    except ImportError:
        return None

    net = NAFNet(img_channel=3, width=64, middle_blk_num=12,
                 enc_blk_nums=[2, 2, 4, 8], dec_blk_nums=[2, 2, 2, 2])
    ckpt = torch.load(NAFNET_REDS_PTH, map_location=DEVICE, weights_only=True)
    state = ckpt.get("params", ckpt.get("state_dict", ckpt))
    net.load_state_dict(state, strict=False)
    net.eval().to(DEVICE)
    _model_cache[key] = ("raw", net)
    print("[Pipeline] NAFNet-REDS (manual) loaded.")
    return ("raw", net)


def _load_realesrgan():
    key = "realesrgan"
    if key in _model_cache:
        return _model_cache[key]

    pth = ESRGAN_X2_PTH if os.path.exists(ESRGAN_X2_PTH) else \
          ESRGAN_X4_PTH if os.path.exists(ESRGAN_X4_PTH) else None
    if pth is None:
        return None

    if NAFNET_DIR not in sys.path:
        sys.path.insert(0, NAFNET_DIR)
    sys.path.insert(0, BASE_DIR)
    from rrdbnet import RRDBNet

    scale = 2 if pth == ESRGAN_X2_PTH else 4
    net   = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                    num_block=23, num_grow_ch=32, scale=scale)

    ckpt  = torch.load(pth, map_location=DEVICE, weights_only=True)
    state = ckpt.get("params_ema", ckpt.get("params", ckpt))
    net.load_state_dict(state, strict=True)
    net.eval().to(DEVICE)
    _model_cache[key] = (net, scale)
    label = "x2plus" if scale == 2 else "x4plus"
    print(f"[Pipeline] RealESRGAN-{label} loaded.")
    return (net, scale)


# ---------------------------------------------------------------------------
# Individual step runners
# ---------------------------------------------------------------------------
@torch.no_grad()
def _run_restormer(net, img_f32: np.ndarray) -> np.ndarray:
    """Run a Restormer model on an HxWx3 float32 image. Returns HxWx3."""
    padded, (oh, ow) = _pad8(img_f32)
    t = _np_to_tensor(padded)
    out = net(t)
    result = _tensor_to_np(out)
    return result[:oh, :ow]


@torch.no_grad()
def _run_nafnet_basicsr(model, img_f32: np.ndarray) -> np.ndarray:
    """Run NAFNet via basicsr model wrapper."""
    from basicsr.utils import img2tensor, tensor2img
    padded, (oh, ow) = _pad8(img_f32)
    t = img2tensor(padded, bgr2rgb=False, float32=True).unsqueeze(0)
    data = {"lq": t, "gt": t}
    model.feed_data(data)
    model.test()
    visuals = model.get_current_visuals()
    out_bgr = tensor2img([visuals["result"]], rgb2bgr=True)
    out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
    return (out_rgb.astype(np.float32) / 255.0)[:oh, :ow]


@torch.no_grad()
def _run_nafnet_raw(net, img_f32: np.ndarray) -> np.ndarray:
    """Run NAFNet via raw nn.Module."""
    padded, (oh, ow) = _pad8(img_f32)
    t = _np_to_tensor(padded)
    out = net(t)
    return _tensor_to_np(out)[:oh, :ow]


@torch.no_grad()
def _run_esrgan(net, scale: int, img_f32: np.ndarray) -> np.ndarray:
    """Run RealESRGAN. Returns upscaled HxWx3 float32."""
    t = _np_to_tensor(img_f32)
    out = net(t)
    return _tensor_to_np(out)


# ---------------------------------------------------------------------------
# NEW: Stage 2 — FFT Blur Type Detection
# ---------------------------------------------------------------------------
def _fft_blur_detection(img_f32: np.ndarray) -> dict:
    """
    Analyse frequency spectrum to detect dominant blur type.

    Returns:
        dict with keys:
            blur_type       : "motion" | "defocus" | "mixed"
            confidence      : float 0–1
            fft_detail      : human-readable description
    """
    # Convert to grayscale for analysis
    if img_f32.ndim == 3:
        gray = np.mean(img_f32, axis=2)
    else:
        gray = img_f32.copy()

    # Apply FFT and shift zero-frequency to center
    fft = np.fft.fft2(gray)
    fft_shifted = np.fft.fftshift(fft)
    magnitude = np.log1p(np.abs(fft_shifted))

    h, w = magnitude.shape
    cy, cx = h // 2, w // 2

    # Define regions: center (low-freq) vs. periphery (high-freq)
    radius = min(h, w) // 8
    y_grid, x_grid = np.ogrid[:h, :w]
    center_mask = (y_grid - cy) ** 2 + (x_grid - cx) ** 2 <= radius ** 2

    center_energy = magnitude[center_mask].mean()
    total_energy  = magnitude.mean()
    # Ratio of high-freq energy (low ratio = blur suppressed high freqs)
    hf_ratio = (total_energy - center_energy) / (total_energy + 1e-8)

    # Check directionality: horizontal vs vertical high-freq energy
    # Strip 5% around center to exclude DC component
    strip_h  = max(1, int(h * 0.05))
    strip_w  = max(1, int(w * 0.05))

    # Horizontal band (motion blur creates vertical spectrum streaks → horizontal band energy)
    h_band = magnitude[cy - strip_h: cy + strip_h, :]
    v_band = magnitude[:, cx - strip_w: cx + strip_w]

    h_energy = h_band.mean()
    v_energy = v_band.mean()

    directionality = abs(h_energy - v_energy) / (max(h_energy, v_energy) + 1e-8)

    # Decision logic
    if hf_ratio < 0.35:
        # Significant energy missing from high freqs — likely defocus (uniform falloff)
        if directionality > 0.12:
            blur_type = "mixed"
            confidence = 0.60 + directionality * 0.3
        else:
            blur_type = "defocus"
            confidence = 0.70 + (0.35 - hf_ratio)
    else:
        # High-freq energy present but directional — motion blur
        if directionality > 0.10:
            blur_type = "motion"
            confidence = 0.65 + directionality * 0.35
        else:
            blur_type = "mixed"
            confidence = 0.55

    confidence = float(min(confidence, 0.99))

    detail = (
        f"HF-ratio={hf_ratio:.3f}, directional={directionality:.3f}, "
        f"H-band={h_energy:.3f}, V-band={v_energy:.3f}"
    )

    return {
        "blur_type":  blur_type,
        "confidence": round(confidence, 3),
        "fft_detail": detail,
    }


# ---------------------------------------------------------------------------
# NEW: Stage 5 — Wavelet High-Frequency Boost
# ---------------------------------------------------------------------------
def _wavelet_hf_boost(img_f32: np.ndarray, boost: float = 1.15) -> np.ndarray:
    """
    Boost high-frequency subbands (HH, HL, LH) using Discrete Wavelet Transform.
    Preserves LL (low-frequency / approximation) subband.
    Applies per-channel, then reconstructs.

    Args:
        img_f32: HxWx3 float32 [0,1]
        boost  : multiplier for HH, HL, LH subbands (1.10–1.30 recommended)

    Returns:
        HxWx3 float32 [0,1]
    """
    try:
        import pywt
    except ImportError:
        print("[Pipeline] PyWavelets not installed — skipping wavelet boost.")
        return img_f32

    result_channels = []
    for c in range(img_f32.shape[2]):
        channel = img_f32[:, :, c]
        # Single-level Daubechies-1 (Haar) DWT
        LL, (LH, HL, HH) = pywt.dwt2(channel, 'db1')
        # Boost high-frequency subbands
        LH_b = LH * boost
        HL_b = HL * boost
        HH_b = HH * boost
        # Reconstruct via IDWT
        reconstructed = pywt.idwt2((LL, (LH_b, HL_b, HH_b)), 'db1')
        # Match original spatial dimensions (IDWT can add 1 pixel)
        reconstructed = reconstructed[:channel.shape[0], :channel.shape[1]]
        result_channels.append(reconstructed)

    boosted = np.stack(result_channels, axis=2)
    return np.clip(boosted, 0.0, 1.0)


# ---------------------------------------------------------------------------
# NEW: Stage 10 Helper — LAB Color Correction
# ---------------------------------------------------------------------------
def _lab_color_correction(img_f32: np.ndarray) -> np.ndarray:
    """
    Correct color drift introduced by AI models using LAB color space.
    Steps:
      1. Convert RGB float32 → BGR uint8 → LAB
      2. Apply CLAHE to the L (luminance) channel for dynamic range
      3. Mild normalization of A and B channels to fix white balance drift
      4. Convert back to RGB float32

    Args:
        img_f32: HxWx3 float32 [0,1] in RGB order

    Returns:
        HxWx3 float32 [0,1] in RGB order
    """
    # Convert to uint8 BGR for cv2
    img_bgr_u8 = cv2.cvtColor(
        (img_f32 * 255.0).clip(0, 255).astype(np.uint8),
        cv2.COLOR_RGB2BGR
    )

    # Convert to LAB
    lab = cv2.cvtColor(img_bgr_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    # CLAHE on L channel — enhances local contrast without over-brightening
    L_u8 = np.clip(L, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    L_eq  = clahe.apply(L_u8).astype(np.float32)

    # Mild white-balance correction: pull A and B toward their global mean
    # (neutralizes systematic color drift from AI models)
    A_neutral = 128.0  # LAB neutral gray point for A/B
    B_neutral = 128.0
    alpha = 0.15  # correction strength — conservative to avoid color artifacts
    A_corrected = A + alpha * (A_neutral - A.mean())
    B_corrected = B + alpha * (B_neutral - B.mean())

    # Reconstruct LAB and convert back
    lab_corrected = np.stack([L_eq, A_corrected, B_corrected], axis=2)
    lab_corrected = np.clip(lab_corrected, 0, 255).astype(np.uint8)
    bgr_corrected = cv2.cvtColor(lab_corrected, cv2.COLOR_LAB2BGR)
    rgb_corrected = cv2.cvtColor(bgr_corrected, cv2.COLOR_BGR2RGB)
    return rgb_corrected.astype(np.float32) / 255.0


# ---------------------------------------------------------------------------
# Existing helpers (unchanged)
# ---------------------------------------------------------------------------
def _edge_unsharp_mask(img_f32: np.ndarray, sigma: float = 1.0, strength: float = 0.4) -> np.ndarray:
    """
    Apply unsharp mask only on high-variance (edge) regions.
    Flat/smooth regions are left untouched.
    """
    blurred = gaussian_filter(img_f32, sigma=[sigma, sigma, 0])
    diff    = img_f32 - blurred

    gray    = np.mean(img_f32, axis=2)
    var_map = gaussian_filter(gray ** 2, sigma=3) - gaussian_filter(gray, sigma=3) ** 2
    var_map = np.clip(var_map / (np.percentile(var_map, 95) + 1e-8), 0.0, 1.0)

    mask = var_map[:, :, np.newaxis]
    sharpened = img_f32 + strength * diff * mask
    return np.clip(sharpened, 0.0, 1.0)


def _histogram_stretch(img_f32: np.ndarray) -> np.ndarray:
    """Stretch histogram so the 1st–99th percentile maps to [0,1]."""
    lo = np.percentile(img_f32, 1)
    hi = np.percentile(img_f32, 99)
    if hi - lo < 1e-5:
        return img_f32
    stretched = (img_f32 - lo) / (hi - lo)
    return np.clip(stretched, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Main Pipeline — 10 Stages
# ---------------------------------------------------------------------------
def run_full_pipeline(img_bgr: np.ndarray, settings: dict = None) -> dict:
    """
    Run the 10-stage full deblur pipeline.

    Parameters
    ----------
    img_bgr : np.ndarray
        Input image in BGR uint8 format (as returned by cv2.imread).
    settings : dict, optional
        Booleans to enable/disable individual steps:
            enable_motion, enable_defocus, enable_nafnet, enable_esrgan,
            enable_sharpen, enable_fft_detect, enable_wavelet, enable_diffbir,
            enable_lab_correct

    Returns
    -------
    dict with keys:
        output_bgr    : np.ndarray  BGR uint8 result
        step_timings  : dict        step_name -> seconds
        step_statuses : dict        step_name -> "ok" | "skipped" | "error"
        step_messages : dict        step_name -> human-readable message
        blur_type     : str         detected blur type (if FFT enabled)
        blur_confidence: float      FFT detection confidence
    """
    if settings is None:
        settings = {}

    # Stage toggles
    enable_fft_detect  = settings.get("enable_fft_detect",  True)
    enable_motion      = settings.get("enable_motion",       True)
    enable_defocus     = settings.get("enable_defocus",      True)
    enable_wavelet     = settings.get("enable_wavelet",      True)
    enable_nafnet      = settings.get("enable_nafnet",       True)
    enable_diffbir     = settings.get("enable_diffbir",      False)  # off by default — checkpoint needed
    enable_esrgan      = settings.get("enable_esrgan",       True)
    enable_sharpen     = settings.get("enable_sharpen",      True)
    enable_lab_correct = settings.get("enable_lab_correct",  True)

    timings  = {}
    statuses = {}
    messages = {}
    orig_h, orig_w = img_bgr.shape[:2]

    # Result metadata
    blur_type       = "unknown"
    blur_confidence = 0.0

    # ---- Stage 1 — Pre-process ------------------------------------------
    t0 = time.perf_counter()
    if img_bgr.shape[2] == 4:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2RGB)
    else:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    img = img_rgb.astype(np.float32) / 255.0
    timings["preprocess"]  = round(time.perf_counter() - t0, 3)
    statuses["preprocess"] = "ok"
    messages["preprocess"] = f"Normalized to float32, shape {img.shape[1]}×{img.shape[0]}"

    # ---- Stage 2 — FFT Blur Detection -----------------------------------
    t0 = time.perf_counter()
    if enable_fft_detect:
        try:
            fft_result      = _fft_blur_detection(img)
            blur_type       = fft_result["blur_type"]
            blur_confidence = fft_result["confidence"]
            statuses["fft_detect"] = "ok"
            messages["fft_detect"] = (
                f"Detected: {blur_type} blur (confidence {blur_confidence:.0%}) — "
                f"{fft_result['fft_detail']}"
            )
        except Exception as e:
            statuses["fft_detect"] = "error"
            messages["fft_detect"] = f"Error: {e}"
    else:
        statuses["fft_detect"] = "skipped"
        messages["fft_detect"] = "Disabled by user"
    timings["fft_detect"] = round(time.perf_counter() - t0, 3)

    # ---- Stage 3 — Motion Deblur ----------------------------------------
    t0 = time.perf_counter()
    if enable_motion:
        try:
            net = _load_restormer_motion()
            if net is not None:
                img = _run_restormer(net, img)
                statuses["motion"] = "ok"
                messages["motion"] = "Restormer motion deblur complete"
            else:
                statuses["motion"] = "skipped"
                messages["motion"] = "Single_Image_Motion_Deblurring.pth not found"
        except Exception as e:
            statuses["motion"] = "error"
            messages["motion"] = f"Error: {e}"
    else:
        statuses["motion"] = "skipped"
        messages["motion"] = "Disabled by user"

    _free_gpu_memory()
    timings["motion"] = round(time.perf_counter() - t0, 3)

    # ---- Stage 4 — Defocus Deblur ---------------------------------------
    t0 = time.perf_counter()
    if enable_defocus:
        try:
            net = _load_restormer_defocus()
            if net is not None:
                img = _run_restormer(net, img)
                statuses["defocus"] = "ok"
                messages["defocus"] = "Restormer defocus deblur complete"
            else:
                statuses["defocus"] = "skipped"
                messages["defocus"] = "single_image_defocus_deblurring.pth not found"
        except Exception as e:
            statuses["defocus"] = "error"
            messages["defocus"] = f"Error: {e}"
    else:
        statuses["defocus"] = "skipped"
        messages["defocus"] = "Disabled by user"

    _free_gpu_memory()
    timings["defocus"] = round(time.perf_counter() - t0, 3)

    # ---- Stage 5 — Wavelet HF Boost ------------------------------------
    t0 = time.perf_counter()
    if enable_wavelet:
        try:
            img = _wavelet_hf_boost(img, boost=1.15)
            statuses["wavelet"] = "ok"
            messages["wavelet"] = "DWT HF boost ×1.15 applied (db1 wavelet, HH/HL/LH subbands)"
        except Exception as e:
            statuses["wavelet"] = "error"
            messages["wavelet"] = f"Error: {e}"
    else:
        statuses["wavelet"] = "skipped"
        messages["wavelet"] = "Disabled by user"
    timings["wavelet"] = round(time.perf_counter() - t0, 3)

    # ---- Stage 6 — NAFNet Residual Cleanup --------------------------------
    t0 = time.perf_counter()
    if enable_nafnet:
        try:
            model = _load_nafnet_reds()
            if model is not None:
                if isinstance(model, tuple) and model[0] == "raw":
                    img = _run_nafnet_raw(model[1], img)
                else:
                    img = _run_nafnet_basicsr(model, img)
                statuses["nafnet"] = "ok"
                messages["nafnet"] = "NAFNet-REDS residual cleanup complete"
            else:
                statuses["nafnet"] = "skipped"
                messages["nafnet"] = "NAFNet-REDS-width64.pth not found"
        except Exception as e:
            statuses["nafnet"] = "error"
            messages["nafnet"] = f"Error: {e}"
    else:
        statuses["nafnet"] = "skipped"
        messages["nafnet"] = "Disabled by user"

    _free_gpu_memory()
    timings["nafnet"] = round(time.perf_counter() - t0, 3)

    # ---- Stage 7 — DiffBIR Diffusion Regeneration -----------------------
    t0 = time.perf_counter()
    if enable_diffbir:
        if not os.path.exists(DIFFBIR_PTH):
            statuses["diffbir"] = "skipped"
            messages["diffbir"] = (
                "DiffBIR checkpoint not found — place diffbir_v2.1.pth in pretrained_models/."
            )
        else:
            try:
                # Placeholder loader — extend when DiffBIR checkpoint is available
                print("[Pipeline] DiffBIR checkpoint found — attempting load ...")
                statuses["diffbir"] = "skipped"
                messages["diffbir"] = "DiffBIR loader not yet integrated — checkpoint detected, extend _run_diffbir() to enable."
            except Exception as e:
                statuses["diffbir"] = "error"
                messages["diffbir"] = f"Error: {e}"
    else:
        statuses["diffbir"] = "skipped"
        messages["diffbir"] = "Disabled by user"
    timings["diffbir"] = round(time.perf_counter() - t0, 3)

    # ---- Stage 8 — Texture Recovery (Real-ESRGAN) -----------------------
    t0 = time.perf_counter()
    if enable_esrgan:
        try:
            result = _load_realesrgan()
            if result is not None:
                net, scale = result
                img = _run_esrgan(net, scale, img)
                statuses["esrgan"] = "ok"
                messages["esrgan"] = f"Real-ESRGAN ×{scale} texture recovery complete — output {img.shape[1]}×{img.shape[0]}"
            else:
                statuses["esrgan"] = "skipped"
                messages["esrgan"] = "No ESRGAN checkpoint found"
        except Exception as e:
            statuses["esrgan"] = "error"
            messages["esrgan"] = f"Error: {e}"
    else:
        statuses["esrgan"] = "skipped"
        messages["esrgan"] = "Disabled by user"

    _free_gpu_memory()
    timings["esrgan"] = round(time.perf_counter() - t0, 3)

    # ---- Stage 9 — Edge-Aware Sharpening --------------------------------
    t0 = time.perf_counter()
    if enable_sharpen:
        try:
            img = _edge_unsharp_mask(img, sigma=1.0, strength=0.4)
            statuses["sharpen"] = "ok"
            messages["sharpen"] = "Edge-selective unsharp mask applied (σ=1.0, strength=0.4)"
        except Exception as e:
            statuses["sharpen"] = "error"
            messages["sharpen"] = f"Error: {e}"
    else:
        statuses["sharpen"] = "skipped"
        messages["sharpen"] = "Disabled by user"
    timings["sharpen"] = round(time.perf_counter() - t0, 3)

    # ---- Stage 10 — Post-process + LAB Color Correction -----------------
    t0 = time.perf_counter()
    img = np.clip(img, 0.0, 1.0)

    # LAB color correction
    if enable_lab_correct:
        try:
            img = _lab_color_correction(img)
            lab_msg = "LAB color correction applied (CLAHE + white balance neutralization)"
        except Exception as e:
            lab_msg = f"LAB correction error: {e}"
    else:
        lab_msg = "LAB color correction disabled"

    img = _histogram_stretch(img)
    output_uint8 = (img * 255.0).round().astype(np.uint8)
    output_bgr   = cv2.cvtColor(output_uint8, cv2.COLOR_RGB2BGR)
    timings["postprocess"]  = round(time.perf_counter() - t0, 3)
    statuses["postprocess"] = "ok"
    messages["postprocess"] = f"Clip → {lab_msg} → histogram-stretch → uint8 PNG"

    return {
        "output_bgr":     output_bgr,
        "step_timings":   timings,
        "step_statuses":  statuses,
        "step_messages":  messages,
        "orig_size":      (orig_w, orig_h),
        "out_size":       (output_bgr.shape[1], output_bgr.shape[0]),
        "blur_type":      blur_type,
        "blur_confidence": blur_confidence,
    }
