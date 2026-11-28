"""
test_models.py — Unified test script for all three AI model servers.

Tests each model by:
  1. Pinging the server (health check)
  2. Processing all images from the model's inputs/ folder
  3. Saving results to the model's results/ folder

Usage:
    # Test all three models
    python test_models.py

    # Test a specific model only
    python test_models.py --model gfpgan
    python test_models.py --model sam
    python test_models.py --model pix2pix

    # Override ngrok URLs at runtime
    python test_models.py --gfpgan-url https://xxxx.ngrok-free.app
    python test_models.py --sam-url https://xxxx.ngrok-free.app --sam-age 35
    python test_models.py --pix2pix-url https://xxxx.ngrok-free.app

Requirements:
    pip install requests pillow
"""

import argparse
import base64
import io
import os
import sys
from pathlib import Path

import requests
from PIL import Image

# ── Load URL from central config ──────────────────────────────────────────────
try:
    from ngrok_urls import KAGGLE_SERVER_URL
    GFPGAN_URL  = KAGGLE_SERVER_URL
    SAM_URL     = KAGGLE_SERVER_URL
    PIX2PIX_URL = KAGGLE_SERVER_URL
except (ImportError, AttributeError):
    _url = os.environ.get('KAGGLE_SERVER_URL', 'https://your-ngrok-url.ngrok-free.app')
    GFPGAN_URL = SAM_URL = PIX2PIX_URL = _url

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TIMEOUT = 120

# ── Helpers ───────────────────────────────────────────────────────────────────

def collect_images(folder: Path) -> list:
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS])

def save_image_bytes(image_bytes: bytes, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.open(io.BytesIO(image_bytes)).save(str(output_path))
    print(f"    Saved → {output_path.name}")

def file_to_base64(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def separator(title: str):
    print()
    print("=" * 60)
    print(f"  {title}")
    print("=" * 60)

# ── GFPGAN ────────────────────────────────────────────────────────────────────

def test_gfpgan(url: str, weight: float = 0.0):
    separator("GFPGAN — Blurry Image Enhancer")
    url = url.rstrip("/")

    # Ping via /health
    print(f"[1] Checking health at {url}/health ...")
    try:
        r = requests.get(f"{url}/health", timeout=10)
        data = r.json()
        models = data.get('models', {})
        print(f"    ✓ Server alive — GFPGAN: {models.get('gfpgan','?')} | SAM: {models.get('sam','?')} | Pix2Pix: {models.get('pix2pix','?')} | ArcFace: {models.get('arcface','?')}")
    except Exception as e:
        print(f"    ✗ Health check failed: {e}")
        print("    → Make sure the combined Kaggle notebook is running.")
        return False

    # Process inputs
    input_dir  = Path("kaggle_services_IO\gfp_in")
    output_dir = Path("kaggle_services_IO\gfp_out")
    images = collect_images(input_dir)

    if not images:
        print(f"\n[!] No images found in {input_dir}")
        print("    → Add a blurry face image to 'GFPgan 1.4/inputs/' and re-run.")
        return False

    print(f"\n[2] Processing {len(images)} image(s) from {input_dir} ...")
    success = 0
    for img_path in images:
        print(f"    → {img_path.name} ...", end=" ", flush=True)
        try:
            with open(img_path, "rb") as f:
                response = requests.post(
                    f"{url}/gfp_restore",
                    files={"file": (img_path.name, f, "image/jpeg")},
                    data={"weight": weight},
                    timeout=TIMEOUT
                )
            if response.status_code != 200:
                print(f"FAILED (HTTP {response.status_code}): {response.text[:100]}")
                continue
            data = response.json()
            if data.get("status") != "ok":
                print(f"FAILED: {data.get('error', 'unknown error')}")
                continue
            img_bytes = base64.b64decode(data["image"])
            out_path = output_dir / f"{img_path.stem}_restored.jpg"
            save_image_bytes(img_bytes, out_path)
            success += 1
        except Exception as e:
            print(f"ERROR: {e}")

    print(f"\n[GFPGAN] {success}/{len(images)} image(s) processed successfully.")
    return success > 0

# ── SAM ───────────────────────────────────────────────────────────────────────

def test_sam(url: str, target_age: int = 40):
    separator(f"SAM — Age Progression (target age: {target_age})")
    url = url.rstrip("/")

    # Health check (shared server)
    print(f"[1] Checking health at {url}/health ...")
    try:
        r = requests.get(f"{url}/health", timeout=10)
        data = r.json()
        print(f"    ✓ Server alive — SAM: {data.get('models', {}).get('sam', '?')}")
    except Exception as e:
        print(f"    ✗ Health check failed: {e}")
        print("    → Make sure the combined Kaggle notebook is running.")
        return False

    # Process inputs
    input_dir  = Path("SAM/inputs")
    output_dir = Path("SAM/results")
    images = collect_images(input_dir)

    if not images:
        print(f"\n[!] No images found in {input_dir}")
        print("    → Add a face image to 'SAM/inputs/' and re-run.")
        return False

    print(f"\n[2] Processing {len(images)} image(s) from {input_dir} ...")
    success = 0
    for img_path in images:
        print(f"    → {img_path.name} (age → {target_age}) ...", end=" ", flush=True)
        try:
            image_b64 = file_to_base64(img_path)
            response = requests.post(
                f"{url}/sam_transform",
                json={"image_b64": image_b64, "target_age": target_age, "resize": False},
                timeout=TIMEOUT
            )
            if response.status_code != 200:
                print(f"FAILED (HTTP {response.status_code}): {response.text[:100]}")
                continue
            data = response.json()
            if "error" in data:
                print(f"FAILED: {data['error']}")
                continue
            img_bytes = base64.b64decode(data["result_b64"])
            out_path = output_dir / f"{img_path.stem}_age{target_age}.jpg"
            save_image_bytes(img_bytes, out_path)
            success += 1
        except Exception as e:
            print(f"ERROR: {e}")

    print(f"\n[SAM] {success}/{len(images)} image(s) processed successfully.")
    return success > 0

# ── Pix2Pix ───────────────────────────────────────────────────────────────────

def test_pix2pix(url: str):
    separator("Pix2Pix — Sketch to Face")
    url = url.rstrip("/")

    # Ping via /health
    print(f"[1] Checking health at {url}/health ...")
    try:
        r = requests.get(f"{url}/health", timeout=10)
        data = r.json()
        print(f"    ✓ Server alive — Pix2Pix: {data.get('models', {}).get('pix2pix', '?')}")
    except Exception as e:
        print(f"    ✗ Health check failed: {e}")
        print("    → Make sure the combined Kaggle notebook is running.")
        return False

    # Process inputs
    input_dir  = Path("PIXtoPIX/inputs")
    output_dir = Path("PIXtoPIX/results")
    images = collect_images(input_dir)

    if not images:
        print(f"\n[!] No images found in {input_dir}")
        print("    → Add a sketch image to 'PIXtoPIX/inputs/' and re-run.")
        return False

    print(f"\n[2] Processing {len(images)} image(s) from {input_dir} ...")
    success = 0
    for img_path in images:
        print(f"    → {img_path.name} ...", end=" ", flush=True)
        try:
            with open(img_path, "rb") as f:
                response = requests.post(
                    f"{url}/pix_generate",
                    files={"file": (img_path.name, f, "image/jpeg")},
                    timeout=TIMEOUT
                )
            if response.status_code != 200:
                print(f"FAILED (HTTP {response.status_code}): {response.text[:100]}")
                continue
            data = response.json()
            if data.get("status") != "ok":
                print(f"FAILED: {data.get('error', 'unknown error')}")
                continue
            img_bytes = base64.b64decode(data["image"])
            out_path = output_dir / f"{img_path.stem}_generated.jpg"
            save_image_bytes(img_bytes, out_path)
            success += 1
        except Exception as e:
            print(f"ERROR: {e}")

    print(f"\n[Pix2Pix] {success}/{len(images)} image(s) processed successfully.")
    return success > 0

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Test all AI model servers")
    parser.add_argument("--model", choices=["gfpgan", "sam", "pix2pix"],
                        help="Test only a specific model (default: all)")
    parser.add_argument("--url", default=KAGGLE_SERVER_URL if 'KAGGLE_SERVER_URL' in dir() else GFPGAN_URL,
                        help="Combined server ngrok URL (single URL for all models)")
    parser.add_argument("--sam-age",    type=int, default=40, help="Target age for SAM test (default: 40)")
    parser.add_argument("--weight",     type=float, default=0.0, help="GFPGAN restoration weight (default: 0.0)")
    args = parser.parse_args()

    results = {}

    if args.model in (None, "gfpgan"):
        results["GFPGAN"]  = test_gfpgan(args.url, args.weight)

    if args.model in (None, "sam"):
        results["SAM"]     = test_sam(args.url, args.sam_age)

    if args.model in (None, "pix2pix"):
        results["Pix2Pix"] = test_pix2pix(args.url)

    # Summary
    separator("SUMMARY")
    all_passed = True
    for model, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {status}  {model}")
        if not passed:
            all_passed = False

    print()
    if all_passed:
        print("All models working correctly.")
    else:
        print("Some models failed. Check the errors above.")
        print()
        print("Common fixes:")
        print("  1. Make sure the Kaggle notebook for the failing model is running")
        print("  2. Update the ngrok URL — it changes every Kaggle session")
        print("  3. Add a test image to the model's inputs/ folder")
        sys.exit(1)


if __name__ == "__main__":
    main()
