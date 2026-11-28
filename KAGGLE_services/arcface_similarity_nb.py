# arcface_similarity_nb.py
# Compares every image in Folder A against every image in Folder B.
# Outputs per-image tables: for each image in A, shows cosine similarity
# and accuracy % against all images in B.
# No charts, no previews — pure similarity tables + CSV.
#
# ── SETUP ────────────────────────────────────────────────────────────────────
# 1. Attach your ArcDataset as a Kaggle Dataset (Notebook → Add Data)
# 2. Attach your finetuned ONNX as a Kaggle Dataset (optional)
# 3. Set paths in Cell 1
# 4. Enable GPU T4 x2
# 5. Run All
# ─────────────────────────────────────────────────────────────────────────────


# %% Cell 1 — Configuration
# =============================================================================

# Folder A — query images (e.g. SAM_input / Normal)
FOLDER_A = "/kaggle/input/bringhome-arcdataset/ArcDataset/SAM_input"

# Folder B — target images to compare against (e.g. SAM_output / Aged)
FOLDER_B = "/kaggle/input/bringhome-arcdataset/ArcDataset/SAM_output"

# Human-readable labels for the report
LABEL_A = "SAM_input (Normal)"
LABEL_B = "SAM_output (Aged)"

# Fine-tuned ArcFace ONNX path
# Leave as "" to run original buffalo_l only
FINETUNED_ONNX = "/kaggle/input/arcface-finetuned/w600k_r50_v2_finetuned.onnx"

# Output directory
OUTPUT_DIR = "/kaggle/working/arcface_similarity_out"

# =============================================================================

import os

print("=" * 65)
print("  ARCFACE SIMILARITY SCORER")
print("=" * 65)
print(f"  Folder A  : {FOLDER_A}")
print(f"  Folder B  : {FOLDER_B}")
print(f"  Label A   : {LABEL_A}")
print(f"  Label B   : {LABEL_B}")
print(f"  Finetuned : {FINETUNED_ONNX or 'not provided — original only'}")

errors = []
if not os.path.isdir(FOLDER_A):
    errors.append(f"FOLDER_A not found: {FOLDER_A}")
if not os.path.isdir(FOLDER_B):
    errors.append(f"FOLDER_B not found: {FOLDER_B}")
if FINETUNED_ONNX and not os.path.isfile(FINETUNED_ONNX):
    errors.append(f"FINETUNED_ONNX not found: {FINETUNED_ONNX}")
if errors:
    for e in errors:
        print(f"  ERROR: {e}")
    raise SystemExit("Fix paths above then re-run.")
print("  All paths OK.")


# %% Cell 1b — Path finder (run only if unsure of dataset paths)
import os
for root, dirs, files in os.walk('/kaggle/input'):
    for f in sorted(files):
        print(os.path.join(root, f))


# %% Cell 2 — Install dependencies
get_ipython().system('pip install -q insightface onnxruntime-gpu pillow tqdm')
print("Done.")


# %% Cell 3 — Load ArcFace models

import os, sys, glob, shutil
import numpy as np
import cv2
import torch
from insightface.app import FaceAnalysis

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# Download / verify buffalo_l
print("[ArcFace] Verifying buffalo_l...")
_tmp = FaceAnalysis(name='buffalo_l',
                    providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
_tmp.prepare(ctx_id=0, det_size=(640, 640))
del _tmp

# Locate recognition ONNX
buffalo_src = os.path.expanduser('~/.insightface/models/buffalo_l')
_rec_onnx = os.path.join(buffalo_src, 'w600k_r50.onnx')
if not os.path.isfile(_rec_onnx):
    _cands = [f for f in glob.glob(os.path.join(buffalo_src, '*.onnx'))
              if 'det' not in f.lower() and 'scrfd' not in f.lower()]
    _rec_onnx = _cands[0] if _cands else None

# Create isolated model dirs
_orig_dir = os.path.expanduser('~/.insightface/models/buffalo_l_original')
_ft_dir   = os.path.expanduser('~/.insightface/models/buffalo_l_finetuned')
for _dst in [_orig_dir, _ft_dir]:
    if not os.path.exists(_dst):
        shutil.copytree(buffalo_src, _dst)

USE_FINETUNED = bool(FINETUNED_ONNX and os.path.isfile(FINETUNED_ONNX))
if USE_FINETUNED:
    shutil.copy(FINETUNED_ONNX, os.path.join(_ft_dir, os.path.basename(_rec_onnx)))
    print("[ArcFace] Fine-tuned ONNX installed.")

# Load original model
face_app_orig = FaceAnalysis(
    name='buffalo_l_original',
    root=os.path.expanduser('~/.insightface'),
    providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
)
face_app_orig.prepare(ctx_id=0, det_size=(640, 640))
print("[ArcFace] Original model loaded.")

# Load fine-tuned model
face_app_ft = None
if USE_FINETUNED:
    face_app_ft = FaceAnalysis(
        name='buffalo_l_finetuned',
        root=os.path.expanduser('~/.insightface'),
        providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
    )
    face_app_ft.prepare(ctx_id=0, det_size=(640, 640))
    print("[ArcFace] Fine-tuned model loaded.")


# ── Embedding extractor ───────────────────────────────────────────────────────
def extract_embedding(image_path: str, app: FaceAnalysis):
    """Return 512-d L2-normalised embedding or None if no face detected."""
    bgr = cv2.imread(image_path)
    if bgr is None:
        return None
    faces = app.get(bgr)
    if not faces:
        return None
    face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
    emb = face.normed_embedding
    return emb.astype(np.float32) if emb is not None else None


# ── Similarity metrics (same formula as /search_compare) ─────────────────────
def similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> tuple:
    """
    Returns (cosine_sim, accuracy_pct).
    Formula matches production server exactly:
      L2²      = sum((a - b)²)
      cosine   = 1 - L2² / 2
      accuracy = max(0, min(100, (cosine + 1) / 2 * 100))
    """
    l2_sq    = float(np.sum((emb_a - emb_b) ** 2))
    cosine   = round(1.0 - l2_sq / 2.0, 4)
    accuracy = round(max(0.0, min(100.0, (cosine + 1.0) / 2.0 * 100.0)), 2)
    return cosine, accuracy

print("[Models] Ready.")


# %% Cell 4 — Discover images in both folders

import re
from pathlib import Path

SUPPORTED = {'.jpg','.jpeg','.png','.bmp','.webp',
             '.JPG','.JPEG','.PNG','.BMP','.WEBP'}

def load_folder(folder: str) -> list:
    """Return list of (face_id, Path) sorted numerically."""
    items = []
    for f in Path(folder).iterdir():
        if f.is_file() and f.suffix in SUPPORTED:
            m = re.search(r'\((\d+)\)', f.name)
            fid = int(m.group(1)) if m else None
            items.append((fid, f))
    items.sort(key=lambda x: (x[0] is None, x[0], x[1].name))
    return items

images_a = load_folder(FOLDER_A)
images_b = load_folder(FOLDER_B)

print(f"Folder A ({LABEL_A}): {len(images_a)} images")
print(f"Folder B ({LABEL_B}): {len(images_b)} images")
print(f"Total comparisons  : {len(images_a) * len(images_b)}")

if not images_a:
    raise SystemExit(f"No images found in FOLDER_A: {FOLDER_A}")
if not images_b:
    raise SystemExit(f"No images found in FOLDER_B: {FOLDER_B}")


# %% Cell 5 — Pre-extract all embeddings (one pass per folder per model)

import time
from tqdm.notebook import tqdm

def extract_all(images: list, app: FaceAnalysis, label: str) -> dict:
    """
    Extract embeddings for all images in a folder.
    Returns {face_id_or_filename: embedding_or_None}
    """
    embs = {}
    no_face = []
    for fid, path in tqdm(images, desc=f"Extracting [{label}]", unit="img"):
        key = fid if fid is not None else path.name
        emb = extract_embedding(str(path), app)
        embs[key] = emb
        if emb is None:
            no_face.append(path.name)
    if no_face:
        print(f"  [{label}] No face detected in {len(no_face)} image(s): {no_face[:5]}")
    print(f"  [{label}] {sum(1 for v in embs.values() if v is not None)}"
          f"/{len(embs)} embeddings extracted.")
    return embs

print("\n--- Extracting embeddings (Original model) ---")
embs_a_orig = extract_all(images_a, face_app_orig, f"A-orig")
embs_b_orig = extract_all(images_b, face_app_orig, f"B-orig")

embs_a_ft = embs_b_ft = None
if USE_FINETUNED:
    print("\n--- Extracting embeddings (Fine-tuned model) ---")
    embs_a_ft = extract_all(images_a, face_app_ft, f"A-ft")
    embs_b_ft = extract_all(images_b, face_app_ft, f"B-ft")

print("\nAll embeddings ready.")


# %% Cell 6 — Build per-image tables and print + save to CSV
#
# For each image in Folder A, prints a table showing:
#   face_id_B | filename_B | cosine_sim | accuracy_%
#   (one row per image in Folder B)
# Paired match (same face_id) is highlighted with *** in the table.
# A summary row at the bottom shows the mean across all B images.

import csv
import os

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Keys used in embedding dicts
keys_a = [fid if fid is not None else path.name for fid, path in images_a]
keys_b = [fid if fid is not None else path.name for fid, path in images_b]
names_b = [path.name for _, path in images_b]

# ── Per-image A CSV files ─────────────────────────────────────────────────────
# One CSV per image in A: rows = all images in B

all_rows_orig = []  # for combined CSV
all_rows_ft   = []

def build_table_for_image_a(
    key_a, filename_a: str,
    embs_a: dict, embs_b: dict,
    model_label: str,
    save_dir: str,
) -> list:
    """
    Build comparison table for one image in A vs all images in B.
    Prints the table, saves individual CSV, returns rows for combined CSV.
    """
    emb_a = embs_a.get(key_a)
    rows  = []

    print(f"\n{'='*70}")
    print(f"  Image A : {filename_a}  (key={key_a})  [{model_label}]")
    print(f"  vs all {len(images_b)} images in Folder B ({LABEL_B})")
    print(f"{'='*70}")

    if emb_a is None:
        print("  [SKIP] No face detected in this image.")
        return rows

    # Header
    col_w = 30
    print(f"  {'face_id_B':<12} {'filename_B':<{col_w}} {'cosine_sim':>12} {'accuracy_%':>12}  note")
    print(f"  {'-'*12} {'-'*col_w} {'-'*12} {'-'*12}  {'-'*15}")

    cos_vals = []
    for key_b, (_, path_b) in zip(keys_b, images_b):
        emb_b = embs_b.get(key_b)
        if emb_b is None:
            cos_val = acc_val = None
            note = "no face"
        else:
            cos_val, acc_val = similarity(emb_a, emb_b)
            cos_vals.append(cos_val)
            # Mark the paired match (same face_id)
            note = "*** PAIRED" if key_a == key_b else ""

        cos_str = f"{cos_val:.4f}" if cos_val is not None else "N/A"
        acc_str = f"{acc_val:.2f}%" if acc_val is not None else "N/A"
        fname_b = path_b.name[:col_w]

        print(f"  {str(key_b):<12} {fname_b:<{col_w}} {cos_str:>12} {acc_str:>12}  {note}")

        rows.append({
            'face_id_a'   : key_a,
            'filename_a'  : filename_a,
            'face_id_b'   : key_b,
            'filename_b'  : path_b.name,
            'cosine_sim'  : cos_val,
            'accuracy_pct': acc_val,
            'paired_match': 'YES' if key_a == key_b else 'NO',
            'model'       : model_label,
        })

    # Summary line
    if cos_vals:
        mean_cos = round(float(np.mean(cos_vals)), 4)
        mean_acc = round(max(0.0, min(100.0, (mean_cos + 1.0) / 2.0 * 100.0)), 2)
        print(f"  {'─'*12} {'─'*col_w} {'─'*12} {'─'*12}")
        print(f"  {'MEAN':<12} {'':<{col_w}} {mean_cos:>12.4f} {mean_acc:>11.2f}%")

    # Save individual CSV for this image in A
    safe_name = str(key_a).replace(' ', '_').replace('(', '').replace(')', '')
    model_tag = model_label.replace(' ', '_').lower()
    csv_path  = os.path.join(save_dir, f"A_{safe_name}_{model_tag}.csv")
    fieldnames = ['face_id_a','filename_a','face_id_b','filename_b',
                  'cosine_sim','accuracy_pct','paired_match','model']
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    return rows


# ── Process every image in A ──────────────────────────────────────────────────
print(f"\nProcessing {len(images_a)} images in Folder A...\n")

for key_a, (fid_a, path_a) in zip(keys_a, images_a):

    # Original model
    rows = build_table_for_image_a(
        key_a, path_a.name,
        embs_a_orig, embs_b_orig,
        "Original buffalo_l",
        OUTPUT_DIR,
    )
    all_rows_orig.extend(rows)

    # Fine-tuned model
    if USE_FINETUNED:
        rows_ft = build_table_for_image_a(
            key_a, path_a.name,
            embs_a_ft, embs_b_ft,
            "Fine-Tuned ArcFace v2",
            OUTPUT_DIR,
        )
        all_rows_ft.extend(rows_ft)


# %% Cell 7 — Save combined CSVs and print overall summary

fieldnames = ['face_id_a','filename_a','face_id_b','filename_b',
              'cosine_sim','accuracy_pct','paired_match','model']

# Combined CSV — original model
combined_orig_path = os.path.join(OUTPUT_DIR, "all_pairs_original.csv")
with open(combined_orig_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(all_rows_orig)
print(f"\n[CSV] all_pairs_original.csv  — {len(all_rows_orig)} rows")

# Combined CSV — fine-tuned model
if USE_FINETUNED and all_rows_ft:
    combined_ft_path = os.path.join(OUTPUT_DIR, "all_pairs_finetuned.csv")
    with open(combined_ft_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows_ft)
    print(f"[CSV] all_pairs_finetuned.csv — {len(all_rows_ft)} rows")

# Combined CSV with both models side-by-side (paired rows only)
if USE_FINETUNED and all_rows_ft:
    paired_path = os.path.join(OUTPUT_DIR, "paired_comparison.csv")
    ft_lookup   = {(r['face_id_a'], r['face_id_b']): r for r in all_rows_ft}
    with open(paired_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['face_id_a','filename_a','face_id_b','filename_b','paired_match',
                    'orig_cosine','orig_accuracy_%',
                    'ft_cosine',  'ft_accuracy_%',
                    'cosine_delta','accuracy_delta'])
        for r in all_rows_orig:
            key = (r['face_id_a'], r['face_id_b'])
            rt  = ft_lookup.get(key, {})
            co  = r.get('cosine_sim')
            cf  = rt.get('cosine_sim')
            ao  = r.get('accuracy_pct')
            af  = rt.get('accuracy_pct')
            dc  = round(cf - co, 4) if co is not None and cf is not None else None
            da  = round(af - ao, 2) if ao is not None and af is not None else None
            w.writerow([r['face_id_a'], r['filename_a'], r['face_id_b'], r['filename_b'],
                        r['paired_match'], co, ao, cf, af, dc, da])
    print(f"[CSV] paired_comparison.csv   — side-by-side delta")


# ── Overall summary ───────────────────────────────────────────────────────────
def summarise(rows: list, label: str):
    valid = [r for r in rows if r.get('cosine_sim') is not None]
    if not valid:
        return
    cos  = [r['cosine_sim']    for r in valid]
    acc  = [r['accuracy_pct']  for r in valid]

    # Paired (same face_id A == face_id B) vs non-paired
    paired     = [r['cosine_sim'] for r in valid if r.get('paired_match') == 'YES']
    non_paired = [r['cosine_sim'] for r in valid if r.get('paired_match') == 'NO']

    print(f"\n{'='*65}")
    print(f"  OVERALL SUMMARY — {label}")
    print(f"{'='*65}")
    print(f"  Total pairs evaluated  : {len(valid)}")
    print(f"  Mean cosine (all)      : {np.mean(cos):.4f}")
    print(f"  Mean accuracy (all)    : {np.mean(acc):.2f}%")
    print(f"  Min cosine             : {np.min(cos):.4f}")
    print(f"  Max cosine             : {np.max(cos):.4f}")
    if paired:
        print(f"\n  --- Same-person pairs (A face_id == B face_id) ---")
        print(f"  Count                  : {len(paired)}")
        print(f"  Mean cosine            : {np.mean(paired):.4f}")
        mean_acc_p = max(0, min(100, (np.mean(paired)+1)/2*100))
        print(f"  Mean accuracy          : {mean_acc_p:.2f}%")
    if non_paired:
        print(f"\n  --- Different-person pairs (A face_id != B face_id) ---")
        print(f"  Count                  : {len(non_paired)}")
        print(f"  Mean cosine            : {np.mean(non_paired):.4f}")
        mean_acc_np = max(0, min(100, (np.mean(non_paired)+1)/2*100))
        print(f"  Mean accuracy          : {mean_acc_np:.2f}%")
    if paired and non_paired:
        gap = np.mean(paired) - np.mean(non_paired)
        print(f"\n  Separation gap         : {gap:.4f}"
              f"  (same_mean - diff_mean, higher = better discrimination)")
    print(f"{'='*65}")

summarise(all_rows_orig, "Original buffalo_l")
if USE_FINETUNED and all_rows_ft:
    summarise(all_rows_ft, "Fine-Tuned ArcFace v2")

    # Model delta
    valid_o = {(r['face_id_a'],r['face_id_b']): r['cosine_sim']
               for r in all_rows_orig if r.get('cosine_sim') is not None}
    valid_f = {(r['face_id_a'],r['face_id_b']): r['cosine_sim']
               for r in all_rows_ft  if r.get('cosine_sim') is not None}
    shared  = [k for k in valid_o if k in valid_f]
    if shared:
        deltas = [valid_f[k] - valid_o[k] for k in shared]
        print(f"\n  Fine-Tuned vs Original (on {len(shared)} shared pairs):")
        print(f"  Mean cosine delta      : {np.mean(deltas):+.4f}")
        print(f"  Pairs improved         : {sum(1 for d in deltas if d > 0)}"
              f"/{len(deltas)}"
              f"  ({sum(1 for d in deltas if d > 0)/len(deltas)*100:.1f}%)")


# %% Cell 8 — Zip output for download

import zipfile

ZIP_PATH  = "/kaggle/working/arcface_similarity_results.zip"
out_files = list(Path(OUTPUT_DIR).glob("*"))

print(f"\n[Zip] Packaging {len(out_files)} files...")
with zipfile.ZipFile(ZIP_PATH, 'w', zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(out_files):
        zf.write(f, arcname=f.name)

print(f"[Zip] Done → {ZIP_PATH}  ({os.path.getsize(ZIP_PATH)/1e6:.1f} MB)")
print()
print("Output files in zip:")
print("  A_<face_id>_original_buffalo_l.csv   — per image in A vs all B (original)")
print("  A_<face_id>_fine-tuned_arcface_v2.csv — same, fine-tuned model")
print("  all_pairs_original.csv               — all A×B pairs, original model")
print("  all_pairs_finetuned.csv              — all A×B pairs, fine-tuned model")
print("  paired_comparison.csv               — same pairs, both models + delta")
print()
print("Download: Kaggle Notebook → Output tab → arcface_similarity_results.zip")
