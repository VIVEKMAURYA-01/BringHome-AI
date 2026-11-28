# sam_standalone_nb.py
# Standalone SAM batch processor — NO server, NO Supabase, NO ngrok required.
# Upload this file to a Kaggle Notebook and run all cells top to bottom.
#
# ── WHAT THIS DOES ────────────────────────────────────────────────────────────
#   Reads every image from your uploaded dataset (sam_in folder),
#   runs SAM age progression on each one,
#   saves all outputs to /kaggle/working/sam_out/
#   then zips the folder so you can download it in one click.
#
# ── SETUP (do this before running) ───────────────────────────────────────────
#   1. Upload your sam_in images as a Kaggle Dataset:
#        kaggle.com → Datasets → New Dataset
#        Upload the entire sam_in folder (or a zip of it)
#        Name it e.g. "bringhome-sam-input"
#
#   2. Upload your sam_ffhq_aging.pt checkpoint as a Kaggle Dataset:
#        kaggle.com → Datasets → New Dataset
#        Upload sam_ffhq_aging.pt
#        Name it e.g. "sam-aging-checkpoint"
#
#   3. Attach both datasets to this notebook:
#        Notebook → Add Data → search your dataset names → Add
#
#   4. Set the two paths in Cell 1 below, then Run All.
#
#   5. After completion, download /kaggle/working/sam_out.zip from the
#        Output tab on the right side of the notebook.
# ─────────────────────────────────────────────────────────────────────────────

# %% Cell 1 — Configuration (SET THESE BEFORE RUNNING)
# ============================================================
# Path to your input images after attaching via Notebook → Add Data
# Kaggle mounts datasets at /kaggle/input/<dataset-slug>/
# Run the path finder cell below if you are not sure of the exact path.
INPUT_DIR = " "

# Path to sam_ffhq_aging.pt after attaching via Notebook → Add Data
SAM_CHECKPOINT = " "

# Target age for all images (integer 0-100)
TARGET_AGE = 60

# Output directory (inside /kaggle/working — always writable)
OUTPUT_DIR = " "

# Skip images that already have an output file (useful if you re-run after a crash)
SKIP_EXISTING = True
# ============================================================

import os
print("=" * 55)
print("  SAM STANDALONE BATCH PROCESSOR")
print("=" * 55)
print(f"  Input dir  : {INPUT_DIR}")
print(f"  Checkpoint : {SAM_CHECKPOINT}")
print(f"  Target age : {TARGET_AGE}")
print(f"  Output dir : {OUTPUT_DIR}")
print(f"  Skip done  : {SKIP_EXISTING}")

# Validate paths
errors = []
if not os.path.isdir(INPUT_DIR):
    errors.append(f"INPUT_DIR not found: {INPUT_DIR}")
if not os.path.isfile(SAM_CHECKPOINT):
    errors.append(f"SAM_CHECKPOINT not found: {SAM_CHECKPOINT}")

if errors:
    print("\n  PATH ERRORS — fix these before continuing:")
    for e in errors:
        print(f"    ✗ {e}")
    print("\n  Run the path finder cell below to list all attached files.")
else:
    print("\n  All paths OK. Proceed to Cell 2.")


# %% Cell 1b — Path finder (run this if you are unsure of your dataset paths)
# Lists every file under /kaggle/input so you can find exact paths.
# You can skip this cell once you have the correct paths in Cell 1.

import os
print("Files in /kaggle/input:")
print("-" * 55)
for root, dirs, files in os.walk('/kaggle/input'):
    for f in sorted(files):
        full = os.path.join(root, f)
        size_mb = os.path.getsize(full) / 1e6
        print(f"  {full}  ({size_mb:.1f} MB)")


# %% Cell 2 — Install dependencies
# Only installs what SAM actually needs.
# torch and torchvision are pre-installed on Kaggle GPU images.

get_ipython().system('pip install -q dlib scipy pillow tqdm ninja')
print("Dependencies installed.")


# %% Cell 3 — Compatibility shims (must run before any SAM imports)
import sys
import numpy as np
import numpy.testing._private.utils as _np_test_utils

# NumPy 2.x removed _no_nep50_warning — patch it back for SAM's deps
def _nep50_noop(*args, **kwargs):
    return lambda fn: fn

if not hasattr(np, '_no_nep50_warning'):
    np._no_nep50_warning = _nep50_noop

if not hasattr(_np_test_utils, '_no_nep50_warning'):
    _np_test_utils._no_nep50_warning = _nep50_noop

# torchvision >= 0.16 removed functional_tensor — patch back for older deps
try:
    import torchvision.transforms.functional_tensor
except ModuleNotFoundError:
    import torchvision.transforms.functional as _F
    sys.modules['torchvision.transforms.functional_tensor'] = _F

print("Compatibility shims applied.")


# %% Cell 4 — Clone SAM repository and copy checkpoint

import os, shutil

SAM_REPO = '/kaggle/working/SAM'

if not os.path.exists(SAM_REPO):
    print("[SAM] Cloning repository...")
    os.system(f'git clone https://github.com/yuval-alaluf/SAM.git {SAM_REPO}')
    print("[SAM] Clone complete.")
else:
    print(f"[SAM] Repository already exists at {SAM_REPO}")

# Copy checkpoint into the expected location inside the SAM repo
PRETRAINED_DIR = f'{SAM_REPO}/pretrained_models'
CHECKPOINT_DST = f'{PRETRAINED_DIR}/sam_ffhq_aging.pt'
os.makedirs(PRETRAINED_DIR, exist_ok=True)

if not os.path.isfile(CHECKPOINT_DST):
    print(f"[SAM] Copying checkpoint ({os.path.getsize(SAM_CHECKPOINT)/1e6:.0f} MB)...")
    shutil.copy(SAM_CHECKPOINT, CHECKPOINT_DST)
    print(f"[SAM] Checkpoint ready at {CHECKPOINT_DST}")
else:
    print(f"[SAM] Checkpoint already in place: {CHECKPOINT_DST}")


# %% Cell 5 — Patch StyleGAN2 CUDA ops (pure-Python fallback versions)
# The SAM repo ships CUDA C++ extensions that must be compiled on first use.
# These pure-Python replacements avoid compilation errors on some Kaggle images
# while still producing correct results on GPU via standard PyTorch ops.

fused_act_code = '''import torch
from torch import nn
import torch.nn.functional as F

class FusedLeakyReLU(nn.Module):
    def __init__(self, channel, negative_slope=0.2, scale=2**0.5):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(channel))
        self.negative_slope = negative_slope
        self.scale = scale

    def forward(self, x):
        return fused_leaky_relu(x, self.bias, self.negative_slope, self.scale)

def fused_leaky_relu(x, bias, negative_slope=0.2, scale=2**0.5):
    # Reshape bias to broadcast correctly for any input rank
    shape = [1, -1] + [1] * (x.dim() - 2)
    return F.leaky_relu(x + bias.view(shape), negative_slope) * scale
'''

upfirdn2d_code = '''import torch
import torch.nn.functional as F

def upfirdn2d(x, kernel, up=1, down=1, pad=(0, 0)):
    batch, channel, h, w = x.shape
    # Upsample
    if up > 1:
        x = x.view(batch, channel, h, 1, w, 1)
        x = F.pad(x, [0, up - 1, 0, 0, 0, up - 1, 0, 0])
        x = x.view(batch, channel, h * up, w * up)
    # Pad
    x = F.pad(x, [pad[0], pad[1], pad[0], pad[1]])
    # Convolve with kernel
    kernel = kernel.float().to(x.device)
    kernel = kernel.view(1, 1, *kernel.shape).repeat(channel, 1, 1, 1)
    x = F.conv2d(x, kernel, groups=channel)
    # Downsample
    if down > 1:
        x = x[:, :, ::down, ::down]
    return x
'''

op_dir = f'{SAM_REPO}/models/stylegan2/op'
os.makedirs(op_dir, exist_ok=True)

with open(f'{op_dir}/fused_act.py', 'w') as f:
    f.write(fused_act_code)
with open(f'{op_dir}/upfirdn2d.py', 'w') as f:
    f.write(upfirdn2d_code)

print("StyleGAN2 op patches written.")


# %% Cell 6 — Write SAM interface module

interface_code = '''
import os, sys
from argparse import Namespace

import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np

# Insert SAM repo into path so its internal imports work
_SAM_DIR = os.path.dirname(os.path.abspath(__file__))
if _SAM_DIR not in sys.path:
    sys.path.insert(0, _SAM_DIR)

from models.psp import pSp
from datasets.augmentations import AgeTransformer
from utils.common import tensor2im

_TRANSFORM = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])


class SAMInterface:
    """Thin wrapper around the SAM pSp model for age transformation."""

    def __init__(self, checkpoint: str, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[SAMInterface] Loading checkpoint: {checkpoint}")
        print(f"[SAMInterface] Device: {self.device}")

        ckpt = torch.load(checkpoint, map_location="cpu")
        opts = ckpt["opts"]
        opts["checkpoint_path"] = checkpoint
        opts["device"] = self.device
        opts["resize_outputs"] = False

        self.opts = Namespace(**opts)
        self.net = pSp(self.opts)
        self.net.eval().to(self.device)
        print("[SAMInterface] Model loaded and ready.")

    def transform(self, image_input, target_age: int) -> Image.Image:
        """
        Age-transform a face image.

        Args:
            image_input : file path (str), PIL Image, or numpy RGB array
            target_age  : integer 0-100 — the desired output age

        Returns:
            PIL Image (1024x1024 RGB)
        """
        assert 0 <= target_age <= 100, f"target_age must be 0-100, got {target_age}"

        # Load image
        if isinstance(image_input, str):
            img = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, np.ndarray):
            img = Image.fromarray(image_input).convert("RGB")
        else:
            img = image_input.convert("RGB")

        # Preprocess
        img_tensor = _TRANSFORM(img)
        age_transformer = AgeTransformer(target_age=str(target_age))
        inp = age_transformer(img_tensor).unsqueeze(0).float().to(self.device)

        # Inference
        with torch.no_grad():
            result_tensors = self.net(inp, randomize_noise=False, resize=False)

        out_img = tensor2im(result_tensors[0])

        # Resize to 1024x1024 output
        return out_img.resize((1024, 1024), Image.LANCZOS)
'''

with open(f'{SAM_REPO}/interface.py', 'w') as f:
    f.write(interface_code)
print("SAM interface.py written.")


# %% Cell 7 — Load SAM model
import sys
import torch

sys.path.insert(0, SAM_REPO)
os.chdir(SAM_REPO)

from interface import SAMInterface

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[SAM] Loading model on {DEVICE}...")
print(f"[SAM] Checkpoint size: {os.path.getsize(CHECKPOINT_DST)/1e6:.0f} MB")

sam = SAMInterface(checkpoint=CHECKPOINT_DST, device=DEVICE)


# %% Cell 8 — Batch process all images

import re
import time
from pathlib import Path
from PIL import Image as PILImage
from tqdm.notebook import tqdm

SUPPORTED_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.JPG', '.JPEG', '.PNG'}

def sort_key(p: Path):
    """Sort face (N).jpg numerically by N."""
    m = re.search(r'\((\d+)\)', p.name)
    return int(m.group(1)) if m else 0

# Collect input images
input_path = Path(INPUT_DIR)
output_path = Path(OUTPUT_DIR)
output_path.mkdir(parents=True, exist_ok=True)

images = sorted(
    [f for f in input_path.iterdir()
     if f.is_file() and f.suffix in SUPPORTED_EXT],
    key=sort_key
)

if not images:
    raise FileNotFoundError(
        f"No images found in {INPUT_DIR}\n"
        f"Supported formats: {SUPPORTED_EXT}\n"
        f"Check that INPUT_DIR is correct in Cell 1."
    )

print(f"\n[Batch] Found {len(images)} images in {INPUT_DIR}")
print(f"[Batch] Output → {OUTPUT_DIR}")
print(f"[Batch] Target age: {TARGET_AGE}")
print(f"[Batch] Skip existing: {SKIP_EXISTING}")
print("-" * 55)

done = failed = skipped = 0
failures = []
t_start = time.time()

for img_path in tqdm(images, desc=f"SAM age→{TARGET_AGE}", unit="img"):
    out_file = output_path / f"{img_path.stem}.jpg"

    # Skip already processed
    if SKIP_EXISTING and out_file.exists():
        skipped += 1
        continue

    try:
        result = sam.transform(str(img_path), target_age=TARGET_AGE)
        result.save(str(out_file), quality=95)
        done += 1
    except Exception as e:
        failed += 1
        failures.append((img_path.name, str(e)))
        tqdm.write(f"  [FAIL] {img_path.name}: {e}")

elapsed = time.time() - t_start
avg = elapsed / max(done + failed, 1)

print("\n" + "=" * 55)
print("  BATCH COMPLETE")
print("=" * 55)
print(f"  Processed : {done}")
print(f"  Skipped   : {skipped}")
print(f"  Failed    : {failed}")
print(f"  Total time: {elapsed:.1f}s  ({avg:.1f}s/image)")
print(f"  Output    : {OUTPUT_DIR}")

if failures:
    fail_log = output_path / "_failures.txt"
    with open(fail_log, 'w') as f:
        for name, err in failures:
            f.write(f"{name}\t{err}\n")
    print(f"\n  Failure log: {fail_log}")
    print(f"  Failed images:")
    for name, err in failures[:10]:
        print(f"    {name}: {err}")
    if len(failures) > 10:
        print(f"    ... and {len(failures)-10} more (see _failures.txt)")


# %% Cell 9 — Preview first 6 results (visual check)

import matplotlib.pyplot as plt
import matplotlib.image as mpimg

result_files = sorted(output_path.glob("*.jpg"), key=sort_key)[:6]

if not result_files:
    print("No output files found — check for errors above.")
else:
    n = len(result_files)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8))
    fig.suptitle(f"SAM Age Transformation — Target Age {TARGET_AGE}", fontsize=14)

    for i, out_file in enumerate(result_files):
        stem = out_file.stem

        # Find matching input (case-insensitive extension search)
        inp_file = None
        for ext in SUPPORTED_EXT:
            candidate = input_path / f"{stem}{ext}"
            if candidate.exists():
                inp_file = candidate
                break

        # Top row: input
        if inp_file:
            axes[0][i].imshow(mpimg.imread(str(inp_file)))
            axes[0][i].set_title(f"Input\n{stem}", fontsize=8)
        else:
            axes[0][i].set_title(f"Input not found\n{stem}", fontsize=8)
            axes[0][i].axis('off')

        # Bottom row: output
        axes[1][i].imshow(mpimg.imread(str(out_file)))
        axes[1][i].set_title(f"Age {TARGET_AGE}", fontsize=8)

        axes[0][i].axis('off')
        axes[1][i].axis('off')

    plt.tight_layout()
    plt.savefig(str(output_path / "_preview.png"), dpi=120, bbox_inches='tight')
    plt.show()
    print(f"Preview saved → {output_path / '_preview.png'}")


# %% Cell 10 — Zip output folder for download
# Creates /kaggle/working/sam_out.zip
# Download it from the Output tab (right side panel) in the Kaggle notebook UI.

import zipfile
from pathlib import Path

ZIP_PATH = "/kaggle/working/sam_out.zip"
out_files = list(output_path.glob("*"))

print(f"[Zip] Packaging {len(out_files)} files from {OUTPUT_DIR}...")

with zipfile.ZipFile(ZIP_PATH, 'w', zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(out_files):
        zf.write(f, arcname=f.name)

zip_size = os.path.getsize(ZIP_PATH) / 1e6
print(f"[Zip] Done → {ZIP_PATH}  ({zip_size:.1f} MB)")
print()
print("To download:")
print("  Kaggle Notebook → Output tab (right panel) → sam_out.zip → Download")
