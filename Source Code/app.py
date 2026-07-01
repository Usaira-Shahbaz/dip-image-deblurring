import os
import sys
import time
import shutil
import torch
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

# Full pipeline runner (imported lazily to avoid circular deps with NAFNet path)
import pipeline_deblur_runner as pipeline_runner

# ---------------------------------------------------------------------------
# Setup NAFNet module path
# ---------------------------------------------------------------------------
NAFNET_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "NAFNet"))
sys.path.insert(0, NAFNET_DIR)

from basicsr.models import create_model
from basicsr.utils import img2tensor, tensor2img, imwrite
from basicsr.utils.options import parse

# ---------------------------------------------------------------------------
# Flask App
# ---------------------------------------------------------------------------
app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)

UPLOAD_FOLDER      = os.path.abspath("uploads")
RESULT_FOLDER      = os.path.abspath("results")
TEST_IMAGES_FOLDER = os.path.abspath("test_images")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
MODEL_CONFIGS = {
    "64": {
        "ckpt": os.path.abspath("pretrained_models/NAFNet-GoPro-width64.pth"),
        "opt":  os.path.join(NAFNET_DIR, "options/test/GoPro/NAFNet-width64.yml"),
        "display": "NAFNet GoPro (width-64)"
    },
    "32": {
        "ckpt": os.path.abspath("pretrained_models/NAFNet-GoPro-width32.pth"),
        "opt":  os.path.join(NAFNET_DIR, "options/test/GoPro/NAFNet-width32.yml"),
        "display": "NAFNet GoPro (width-32)"
    }
}

loaded_models = {}
device_name   = "CPU"
is_cuda       = False

def init_device():
    global device_name, is_cuda
    if torch.cuda.is_available():
        is_cuda     = True
        device_name = torch.cuda.get_device_name(0)
    else:
        is_cuda     = False
        device_name = "CPU"
    print(f"[NAFNet GUI] Device: {device_name}")


def get_model(size_key: str):
    """Lazy load model by size ('64' or '32')."""
    if size_key in loaded_models:
        return loaded_models[size_key]

    cfg = MODEL_CONFIGS.get(size_key)
    if not cfg or not os.path.exists(cfg["ckpt"]):
        print(f"[NAFNet GUI] Checkpoint not found for width-{size_key}")
        return None

    print(f"[NAFNet GUI] Loading {cfg['display']} ...")
    opt = parse(cfg["opt"], is_train=False)
    opt["dist"] = False
    opt["path"]["pretrain_network_g"] = cfg["ckpt"]
    opt["num_gpu"] = 1 if is_cuda else 0
    m = create_model(opt)
    loaded_models[size_key] = m
    print(f"[NAFNet GUI] {cfg['display']} loaded successfully.")
    return m


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def run_inference(model, img_bgr, use_grids: bool, tile_size: int):
    h, w, c = img_bgr.shape

    if c == 4:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2RGB)
    elif c == 3:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    else:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2RGB)

    img_np     = img_rgb.astype(np.float32) / 255.0
    img_tensor = img2tensor(img_np, bgr2rgb=False, float32=True)

    data = {
        "lq": img_tensor.unsqueeze(0),
        "gt": img_tensor.unsqueeze(0),
    }

    model.opt["val"]["grids"] = use_grids
    if use_grids:
        model.opt["val"]["crop_size_h"] = tile_size
        model.opt["val"]["crop_size_w"] = tile_size

    start = time.perf_counter()
    model.feed_data(data)

    if use_grids:
        model.grids()

    model.test()

    if use_grids:
        model.outs = model.output
        model.grids_inverse()

    elapsed = time.perf_counter() - start

    visuals       = model.get_current_visuals()
    output_bgr    = tensor2img([visuals["result"]], rgb2bgr=True)

    return output_bgr, elapsed


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------
init_device()

# ---------------------------------------------------------------------------
# Routes — Pages
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/uploads/<filename>")
def serve_upload(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route("/results/<filename>")
def serve_result(filename):
    return send_from_directory(RESULT_FOLDER, filename)


@app.route("/test_images/<filename>")
def serve_test_image(filename):
    return send_from_directory(TEST_IMAGES_FOLDER, filename)


# ---------------------------------------------------------------------------
# Routes — API
# ---------------------------------------------------------------------------
@app.route("/api/test_images")
def get_test_images():
    images = []
    if os.path.exists(TEST_IMAGES_FOLDER):
        for f in os.listdir(TEST_IMAGES_FOLDER):
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                images.append(f)
    return jsonify(images)


@app.route("/api/status")
def api_status():
    status = {}
    for key, cfg in MODEL_CONFIGS.items():
        status[key] = {
            "available": os.path.exists(cfg["ckpt"]),
            "loaded": key in loaded_models,
            "display": cfg["display"]
        }
    return jsonify({
        "models":   status,
        "device":   device_name,
        "is_gpu":   is_cuda,
    })


@app.route("/api/deblur", methods=["POST"])
def deblur():
    model_size = request.form.get("model_size", "64")
    model = get_model(model_size)
    if model is None:
        return jsonify({"error": f"Model width-{model_size} not available."}), 500

    try:
        unique_filename = None
        file_path       = None

        if "image" in request.files:
            file = request.files["image"]
            if file.filename == "":
                return jsonify({"error": "No selected file"}), 400
            filename        = secure_filename(file.filename)
            name, ext       = os.path.splitext(filename)
            unique_filename = f"{name}_{int(time.time())}{ext}"
            file_path       = os.path.join(UPLOAD_FOLDER, unique_filename)
            file.save(file_path)

        elif "test_image" in request.form:
            test_name = request.form["test_image"]
            src       = os.path.join(TEST_IMAGES_FOLDER, test_name)
            if not os.path.exists(src):
                return jsonify({"error": "Test image not found"}), 404
            name, ext       = os.path.splitext(test_name)
            unique_filename = f"{name}_demo_{int(time.time())}{ext}"
            file_path       = os.path.join(UPLOAD_FOLDER, unique_filename)
            shutil.copy(src, file_path)

        else:
            return jsonify({"error": "No image provided"}), 400

        use_grids = request.form.get("use_grids", "false").lower() == "true"
        tile_size = int(request.form.get("tile_size", "256"))

        img_bgr = cv2.imread(file_path)
        if img_bgr is None:
            return jsonify({"error": "Failed to read image file"}), 400

        h, w      = img_bgr.shape[:2]
        orig_size = os.path.getsize(file_path)

        output_bgr, elapsed = run_inference(model, img_bgr, use_grids, tile_size)

        out_name  = f"deblurred_{unique_filename}"
        out_path  = os.path.join(RESULT_FOLDER, out_name)
        imwrite(output_bgr, out_path)

        out_size   = os.path.getsize(out_path)
        megapixels = (h * w) / 1_000_000
        speed      = megapixels / elapsed if elapsed > 0 else 0

        stats = {
            "inference_time": round(elapsed, 3),
            "device":         device_name,
            "is_gpu":         is_cuda,
            "width":          w,
            "height":         h,
            "megapixels":     round(megapixels, 2),
            "orig_size_kb":   round(orig_size / 1024, 1),
            "out_size_kb":    round(out_size / 1024, 1),
            "speed_mp_s":     round(speed, 2),
            "grids_used":     use_grids,
            "tile_size":      tile_size if use_grids else None,
            "model_display":  MODEL_CONFIGS[model_size]["display"],
        }

        return jsonify({
            "success":    True,
            "input_url":  f"/uploads/{unique_filename}",
            "output_url": f"/results/{out_name}",
            "stats":      stats,
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Routes — Full Pipeline
# ---------------------------------------------------------------------------
@app.route("/api/pipeline_status")
def pipeline_status():
    """Return availability of each pipeline model checkpoint."""
    status = pipeline_runner.get_pipeline_model_status()
    return jsonify({
        "models": status,
        "device": device_name,
        "is_gpu": is_cuda,
    })


@app.route("/api/pipeline_deblur", methods=["POST"])
def pipeline_deblur():
    """Run the full 10-stage deblur pipeline on the uploaded image."""
    try:
        unique_filename = None
        file_path       = None

        if "image" in request.files:
            file = request.files["image"]
            if file.filename == "":
                return jsonify({"error": "No selected file"}), 400
            filename        = secure_filename(file.filename)
            name, ext       = os.path.splitext(filename)
            unique_filename = f"{name}_{int(time.time())}{ext}"
            file_path       = os.path.join(UPLOAD_FOLDER, unique_filename)
            file.save(file_path)

        elif "test_image" in request.form:
            test_name = request.form["test_image"]
            src       = os.path.join(TEST_IMAGES_FOLDER, test_name)
            if not os.path.exists(src):
                return jsonify({"error": "Test image not found"}), 404
            name, ext       = os.path.splitext(test_name)
            unique_filename = f"{name}_pipeline_{int(time.time())}{ext}"
            file_path       = os.path.join(UPLOAD_FOLDER, unique_filename)
            shutil.copy(src, file_path)

        else:
            return jsonify({"error": "No image provided"}), 400

        img_bgr = cv2.imread(file_path)
        if img_bgr is None:
            return jsonify({"error": "Failed to read image file"}), 400

        orig_h, orig_w = img_bgr.shape[:2]
        orig_size_kb   = round(os.path.getsize(file_path) / 1024, 1)

        # Per-step enable toggles from form (10-stage pipeline)
        settings = {
            "enable_fft_detect":  request.form.get("enable_fft_detect",  "true").lower()  == "true",
            "enable_motion":      request.form.get("enable_motion",       "true").lower()  == "true",
            "enable_defocus":     request.form.get("enable_defocus",      "true").lower()  == "true",
            "enable_wavelet":     request.form.get("enable_wavelet",      "true").lower()  == "true",
            "enable_nafnet":      request.form.get("enable_nafnet",       "true").lower()  == "true",
            "enable_diffbir":     request.form.get("enable_diffbir",      "false").lower() == "true",
            "enable_esrgan":      request.form.get("enable_esrgan",       "true").lower()  == "true",
            "enable_sharpen":     request.form.get("enable_sharpen",      "true").lower()  == "true",
            "enable_lab_correct": request.form.get("enable_lab_correct",  "true").lower()  == "true",
        }

        pipeline_start = time.perf_counter()
        result = pipeline_runner.run_full_pipeline(img_bgr, settings)
        total_time = round(time.perf_counter() - pipeline_start, 3)

        output_bgr = result["output_bgr"]
        out_name   = f"pipeline_{unique_filename.rsplit('.', 1)[0]}.png"
        out_path   = os.path.join(RESULT_FOLDER, out_name)
        cv2.imwrite(out_path, output_bgr)

        out_size_kb  = round(os.path.getsize(out_path) / 1024, 1)
        out_w, out_h = result["out_size"]

        return jsonify({
            "success":        True,
            "input_url":      f"/uploads/{unique_filename}",
            "output_url":     f"/results/{out_name}",
            "total_time":     total_time,
            "step_timings":   result["step_timings"],
            "step_statuses":  result["step_statuses"],
            "step_messages":  result["step_messages"],
            "blur_type":      result.get("blur_type",       "unknown"),
            "blur_confidence": result.get("blur_confidence", 0.0),
            "stats": {
                "orig_w":       orig_w,
                "orig_h":       orig_h,
                "out_w":        out_w,
                "out_h":        out_h,
                "orig_size_kb": orig_size_kb,
                "out_size_kb":  out_size_kb,
                "device":       device_name,
                "is_gpu":       is_cuda,
                "total_time":   total_time,
            }
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
