"""
DiffBIR / SD-Turbo Checkpoint Downloader
=========================================
Downloads the stabilityai/sd-turbo model from HuggingFace Hub
to pretrained_models/diffbir_sdturbo/ for use as the diffusion
regeneration stage in the 10-stage deblur pipeline.

Model: stabilityai/sd-turbo
Size: ~2.1 GB
Why:  SD-Turbo is a distilled latent diffusion model that runs in
      1-4 steps — same core concept as DiffBIR (diffusion-based detail
      regeneration), but fast and practical.

Usage (standalone):
    python download_diffbir.py

Usage (from Python):
    from download_diffbir import download_diffbir_checkpoint, DIFFBIR_DIR, is_downloaded
"""

import os
import sys

BASE_DIR    = os.path.abspath(os.path.dirname(__file__))
DIFFBIR_DIR = os.path.join(BASE_DIR, "pretrained_models", "diffbir_sdturbo")

# Patterns to skip — Flax/JAX weights not needed for PyTorch inference
_IGNORE_PATTERNS = [
    "*.msgpack", "*.h5", "flax_model*",
    "rust_model.ot", "tf_model*",
]


def is_downloaded() -> bool:
    """Return True if the model directory exists and contains model files."""
    if not os.path.isdir(DIFFBIR_DIR):
        return False
    # Check for at least one safetensors or bin shard
    for f in os.listdir(DIFFBIR_DIR):
        if f.endswith((".safetensors", ".bin", ".ckpt")):
            return True
    return False


def download_diffbir_checkpoint(progress_callback=None):
    """
    Download stabilityai/sd-turbo to DIFFBIR_DIR.

    Args:
        progress_callback: optional callable(msg: str) for progress updates.
    """
    def log(msg):
        print(f"[DiffBIR Download] {msg}")
        if progress_callback:
            progress_callback(msg)

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise RuntimeError(
            "huggingface_hub not installed. Run: pip install huggingface_hub"
        )

    os.makedirs(DIFFBIR_DIR, exist_ok=True)

    log("Starting download of stabilityai/sd-turbo (~2.1 GB) ...")
    log(f"Saving to: {DIFFBIR_DIR}")

    snapshot_download(
        repo_id="stabilityai/sd-turbo",
        local_dir=DIFFBIR_DIR,
        ignore_patterns=_IGNORE_PATTERNS,
    )

    log("Download complete!")
    log(f"DiffBIR diffusion model ready at: {DIFFBIR_DIR}")
    return DIFFBIR_DIR


if __name__ == "__main__":
    if is_downloaded():
        print(f"[DiffBIR] Already downloaded at: {DIFFBIR_DIR}")
        sys.exit(0)

    print("[DiffBIR] Downloading stabilityai/sd-turbo ...")
    download_diffbir_checkpoint()
    print("[DiffBIR] Done.")
