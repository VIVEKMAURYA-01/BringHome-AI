"""
testing.py — Runs all AI models and builds the fine-tuning dataset.

Input folders:
  gfp_in/     → face images for GFPGAN enhancement
  pix_in/     → sketch images for Pix2Pix  (s (1).jpg, s (2).jpg ...)
  pix_f/      → corresponding face photos  (f (1).jpg, f (2).jpg ...)
                  paired by number: s (1) ↔ f (1)
  sam_in/     → face images for SAM age progression

Output — dataset/ (training dataset for buffalo_l fine-tuning):
  dataset/
    face1/          ← GFPGAN image 1
      original.jpg
      enhanced.jpg
    face2/          ← GFPGAN image 2
      original.jpg
      enhanced.jpg
    face3/          ← Pix2Pix pair 1  (numbering continues from GFPGAN)
      s (1).jpg     ← sketch
      f (1).jpg     ← face photo
      output.jpg    ← generated face
    face4/          ← Pix2Pix pair 2
      ...
    face5/          ← SAM image 1  (numbering continues from Pix2Pix)
      original.jpg
      age_10.jpg
      age_20.jpg
      age_30.jpg
      age_40.jpg
      age_50.jpg
    face6/          ← SAM image 2
      ...

Each faceN folder = one person identity for training.
All image variants inside = same person, different representations.

Usage:
    python testing.py

Requirements:
    pip install requests pillow
"""

import sys
import os
import re
import shutil
from pathlib import Path

# ── Load server URL ───────────────────────────────────────────────────────────
try:
    from ngrok_urls import KAGGLE_SERVER_URL
except ImportError:
    KAGGLE_SERVER_URL = os.environ.get("KAGGLE_SERVER_URL", "https://uncrown-partridge-zigzagged.ngrok-free.dev")

sys.path.insert(0, str(Path(__file__).parent))
from KAGGLE_services.client_api import BringHomeClient

# ── Folder paths ──────────────────────────────────────────────────────────────
IO_ROOT  = Path("kaggle_services_IO")

GFP_IN   = IO_ROOT / "gfp_in"    # face images for GFPGAN
PIX_IN   = IO_ROOT / "pix_in"    # sketch images  s (1).jpg ...
PIX_F    = IO_ROOT / "pix_f"     # face photos    f (1).jpg ...
SAM_IN   = IO_ROOT / "sam_in"    # face images for SAM
DATASET  = IO_ROOT / "dataset"   # output training dataset

SUPPORTED     = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SAM_TARGET_AGES = [10, 20, 30, 40, 50]

# ── Helpers ───────────────────────────────────────────────────────────────────

def get_images(folder: Path) -> list:
    """Sorted list of supported image files in folder."""
    if not folder.exists():
        return []
    return sorted(
        [f for f in folder.iterdir() if f.suffix.lower() in SUPPORTED],
        key=lambda p: (extract_number(p.name) or p.stem)
    )

def extract_number(filename: str):
    """Extract number from 's (1).jpg' → 1, 'f (2).jpg' → 2, etc."""
    m = re.search(r'\((\d+)\)', filename)
    return int(m.group(1)) if m else None

def face_folder(n: int) -> Path:
    """Return dataset/faceN/ path."""
    return DATASET / f"face{n}"

def save(img, dst: Path):
    """Save PIL image to dst, creating parent dirs."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(dst))

def copy_to(src: Path, dst: Path):
    """Copy file to dst, creating parent dirs."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(src), str(dst))

def sep(title: str):
    print()
    print("=" * 65)
    print(f"  {title}")
    print("=" * 65)

# ── GFPGAN ────────────────────────────────────────────────────────────────────

def run_gfpgan(client: BringHomeClient, face_counter: int) -> int:
    """
    For each image in gfp_in/:
      dataset/faceN/original.jpg  ← copy of input
      dataset/faceN/enhanced.jpg  ← GFPGAN output
    Returns updated face_counter.
    """
    sep("GFPGAN — Building dataset entries")
    images = get_images(GFP_IN)

    if not images:
        print(f"  ⚠  No images in {GFP_IN} — skipping GFPGAN.")
        return face_counter

    success = 0
    for img_path in images:
        folder = face_folder(face_counter)
        print(f"  → {img_path.name}  →  face{face_counter}/")

        # Copy original
        copy_to(img_path, folder / "original.jpg")
        print(f"    ✓ original.jpg")

        # Run GFPGAN
        try:
            result = client.gfp_restore(str(img_path), weight=0.0)
            save(result, folder / "enhanced.jpg")
            print(f"    ✓ enhanced.jpg")
            success += 1
        except Exception as e:
            print(f"    ✗ GFPGAN failed: {e}")

        face_counter += 1

    print(f"\n  {success}/{len(images)} processed. Next face index: {face_counter}")
    return face_counter

# ── Pix2Pix ───────────────────────────────────────────────────────────────────

def run_pixtopix(client: BringHomeClient, face_counter: int) -> int:
    """
    Pairs s (N).jpg from pix_in/ with f (N).jpg from pix_f/ by number.
    For each pair:
      dataset/faceN/s (N).jpg   ← sketch
      dataset/faceN/f (N).jpg   ← face photo
      dataset/faceN/output.jpg  ← Pix2Pix generated face
    Returns updated face_counter.
    """
    sep("Pix2Pix — Building dataset entries")

    sketch_images = get_images(PIX_IN)
    face_images   = get_images(PIX_F)

    if not sketch_images:
        print(f"  ⚠  No sketch images in {PIX_IN} — skipping Pix2Pix.")
        return face_counter
    if not face_images:
        print(f"  ⚠  No face images in {PIX_F} — skipping Pix2Pix.")
        return face_counter

    # Build lookup by number
    sketch_by_num = {extract_number(f.name): f for f in sketch_images
                     if extract_number(f.name) is not None}
    face_by_num   = {extract_number(f.name): f for f in face_images
                     if extract_number(f.name) is not None}

    common_nums = sorted(set(sketch_by_num) & set(face_by_num))

    if not common_nums:
        print(f"  ✗ No matching pairs found.")
        print(f"    Sketch numbers : {sorted(sketch_by_num)[:5]}")
        print(f"    Face numbers   : {sorted(face_by_num)[:5]}")
        return face_counter

    unmatched_s = set(sketch_by_num) - set(face_by_num)
    unmatched_f = set(face_by_num)   - set(sketch_by_num)
    if unmatched_s:
        print(f"  ⚠  Sketches without matching face: {sorted(unmatched_s)}")
    if unmatched_f:
        print(f"  ⚠  Faces without matching sketch: {sorted(unmatched_f)}")

    print(f"  Found {len(common_nums)} pair(s): {common_nums}")

    success = 0
    for num in common_nums:
        sketch_path = sketch_by_num[num]
        face_path   = face_by_num[num]
        folder      = face_folder(face_counter)

        print(f"\n  → pair {num}  →  face{face_counter}/")

        # Copy sketch and face photo
        copy_to(sketch_path, folder / sketch_path.name)
        print(f"    ✓ {sketch_path.name}")

        copy_to(face_path, folder / face_path.name)
        print(f"    ✓ {face_path.name}")

        # Run Pix2Pix on sketch
        try:
            result = client.pix_generate(str(sketch_path))
            save(result, folder / "output.jpg")
            print(f"    ✓ output.jpg")
            success += 1
        except Exception as e:
            print(f"    ✗ Pix2Pix failed: {e}")

        face_counter += 1

    print(f"\n  {success}/{len(common_nums)} processed. Next face index: {face_counter}")
    return face_counter

# ── SAM ───────────────────────────────────────────────────────────────────────

def run_sam(client: BringHomeClient, face_counter: int) -> int:
    """
    For each image in sam_in/:
      dataset/faceN/original.jpg
      dataset/faceN/age_10.jpg ... age_50.jpg
    Returns updated face_counter.
    """
    sep(f"SAM — Building dataset entries (ages: {SAM_TARGET_AGES})")
    images = get_images(SAM_IN)

    if not images:
        print(f"  ⚠  No images in {SAM_IN} — skipping SAM.")
        return face_counter

    success = 0
    total   = len(images) * len(SAM_TARGET_AGES)

    for img_path in images:
        folder = face_folder(face_counter)
        print(f"\n  → {img_path.name}  →  face{face_counter}/")

        # Copy original
        copy_to(img_path, folder / "original.jpg")
        print(f"    ✓ original.jpg")

        # Run SAM for each age
        for age in SAM_TARGET_AGES:
            try:
                result = client.sam_transform(str(img_path), target_age=age)
                save(result, folder / f"age_{age}.jpg")
                print(f"    ✓ age_{age}.jpg")
                success += 1
            except Exception as e:
                print(f"    ✗ age_{age} failed: {e}")

        face_counter += 1

    print(f"\n  {success}/{total} age variants processed. Next face index: {face_counter}")
    return face_counter

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"\nServer URL: {KAGGLE_SERVER_URL}")
    client = BringHomeClient(KAGGLE_SERVER_URL)

    # ── Health check ──────────────────────────────────────────────────────────
    sep("HEALTH CHECK")
    try:
        data = client.health()
        print(f"  Status : {data.get('status')}")
        print(f"  Device : {data.get('device')}")
        print(f"  CUDA   : {data.get('cuda')}")
        print("  Models :")
        for model, status in data.get("models", {}).items():
            print(f"    {model:<10} {status}")
    except Exception as e:
        print(f"  ✗ Health check failed: {e}")
        print("  Make sure the Kaggle notebook is running and the URL is correct.")
        sys.exit(1)

    # ── Prepare dataset folder ────────────────────────────────────────────────
    sep("DATASET PREPARATION")

    # Find the highest existing faceN to continue numbering
    face_counter = 1
    if DATASET.exists():
        existing = [
            int(d.name[4:]) for d in DATASET.iterdir()
            if d.is_dir() and d.name.startswith("face")
            and d.name[4:].isdigit()
        ]
        if existing:
            face_counter = max(existing) + 1
            print(f"  Existing dataset found. Continuing from face{face_counter}.")
        else:
            print(f"  Dataset folder exists but empty. Starting from face1.")
    else:
        DATASET.mkdir(parents=True)
        print(f"  Created dataset/ folder. Starting from face1.")

    print(f"  Output: {DATASET.resolve()}")

    # ── Run models in order ───────────────────────────────────────────────────
    face_counter = run_gfpgan(client, face_counter)
    face_counter = run_pixtopix(client, face_counter)
    face_counter = run_sam(client, face_counter)

    # ── Final summary ─────────────────────────────────────────────────────────
    sep("DATASET SUMMARY")

    all_faces = sorted(
        [d for d in DATASET.iterdir() if d.is_dir() and d.name.startswith("face")],
        key=lambda d: int(d.name[4:]) if d.name[4:].isdigit() else 0
    )
    total_images = sum(
        len([f for f in d.iterdir() if f.suffix.lower() in SUPPORTED])
        for d in all_faces
    )

    print(f"  Total identities : {len(all_faces)}")
    print(f"  Total images     : {total_images}")
    print(f"  Avg per identity : {total_images / max(len(all_faces), 1):.1f}")
    print()
    print("  Breakdown:")
    for d in all_faces:
        imgs = [f for f in d.iterdir() if f.suffix.lower() in SUPPORTED]
        print(f"    {d.name:<10} {len(imgs)} images: "
              f"{', '.join(sorted(f.name for f in imgs))}")

    print()
    print(f"  Dataset ready at: {DATASET.resolve()}")
    print()
    print("  Next steps:")
    print("  1. Zip kaggle_services_IO/dataset/")
    print("  2. Upload to Kaggle → Datasets → New Dataset")
    print("  3. Set DATASET_PATH in buffalo_l_finetune_nb.py Cell 1")
    print("  4. Run the fine-tuning notebook")


if __name__ == "__main__":
    main()
