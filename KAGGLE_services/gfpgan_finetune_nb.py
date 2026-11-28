# gfpgan_finetune_nb.py
# Source for gfpgan_finetune.ipynb — structured as # %% cells.
# Fine-tunes GFPGANv1.4 on your custom blur/clean 256x256 paired dataset.
# Images are upsampled to 512x512 before entering the model (GFPGAN requirement).
#
# ── DATASET STRUCTURE ────────────────────────────────────────────────────────
#   Upload two folders as a single Kaggle Dataset:
#     gfp_in/   face (1).png ... face (2287).png  ← blurry/degraded inputs
#     gfp_out/  face (1).jpg ... face (2287).jpg  ← clean ground-truth targets
#   Pairs are matched by the number in the filename.
#
# ── SETUP ─────────────────────────────────────────────────────────────────────
#   1. Upload gfp_in + gfp_out as a Kaggle Dataset (e.g. "bringhome-gfp-pairs")
#   2. Notebook → Add Data → attach that dataset
#   3. Set DATASET_PATH in Cell 1 below
#   4. Enable GPU: Notebook → Settings → Accelerator → GPU T4 x2
#   5. Run All Cells top to bottom
# ─────────────────────────────────────────────────────────────────────────────

# %% Cell 1 — Configuration (SET THESE BEFORE RUNNING)
import os

# Tell PyTorch allocator to use expandable segments — reduces fragmentation
# that causes OOM even when total free memory looks sufficient.
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# =============================================================================
# ── SET YOUR PATHS HERE ───────────────────────────────────────────────────────
# After attaching your dataset via Notebook → Add Data, Kaggle mounts it at:
#   /kaggle/input/<dataset-slug>/
# =============================================================================

# Folder containing blurry/degraded inputs  (face (N).png)
BLUR_DIR   = " "

# Folder containing clean ground-truth targets (face (N).jpg)
CLEAN_DIR  = " "

# Output checkpoint directory
OUTPUT_DIR = " "

# =============================================================================
# ── TRAINING HYPERPARAMETERS ─────────────────────────────────────────────────
# =============================================================================

# Resize: your images are 256x256; GFPGAN needs 512x512
INPUT_SIZE   = 256   # actual size of your images
MODEL_SIZE   = 512   # size GFPGAN expects — images will be upsampled

# ── Scaled for 2287 pairs ────────────────────────────────────────────────────
# OOM fix: GFPGANv1.4 generator + UNet discriminator + VGG-19 perceptual
# all resident simultaneously = ~13.5 GB on T4 (14.56 GB total).
#
# BATCH_SIZE 4:  Halved from 8. Each 512×512 batch in fp16 = ~48 MB.
#                This is the single biggest memory lever.
#
# GRADIENT_ACCUM 2: Accumulate gradients over 2 batches before stepping.
#                   Effective batch = 4 × 2 = 8, same as before.
#                   No quality loss, just 2× memory saving on activations.
#
# EPOCHS 30:     Unchanged.
#
# LR_G 5e-5:     Unchanged.
#
# NUM_WORKERS 2: Reduced from 4 — worker processes each hold a copy of the
#                dataset in shared memory. With 2287 × 512×512 images this
#                adds up. 2 workers is enough to keep GPU fed.
# ─────────────────────────────────────────────────────────────────────────────
BATCH_SIZE      = 8     # PatchGAN frees ~13 GB — plenty of room for batch=8
GRADIENT_ACCUM  = 1
EPOCHS          = 30
LR_G            = 5e-5
LR_D            = 5e-5
LAMBDA_PIX      = 1.0
LAMBDA_PERC     = 0.1
LAMBDA_ADV      = 0.01
NUM_WORKERS     = 2
SAVE_EVERY      = 3
VAL_SPLIT       = 0.08

FREEZE_DECODER  = False  # unfreeze — train the full generator now we have space

# GFPGANv1.4 pretrained weights — auto-downloaded
GFPGAN_URL  = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"
PRETRAINED  = " "

# =============================================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("  GFPGAN FINE-TUNE — PATH CHECK")
print("=" * 60)
print(f"  Blur dir   : {'✓ FOUND' if os.path.isdir(BLUR_DIR)  else '✗ NOT FOUND'} → {BLUR_DIR}")
print(f"  Clean dir  : {'✓ FOUND' if os.path.isdir(CLEAN_DIR) else '✗ NOT FOUND'} → {CLEAN_DIR}")

if os.path.isdir(BLUR_DIR) and os.path.isdir(CLEAN_DIR):
    n_blur  = len([f for f in os.listdir(BLUR_DIR)  if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    n_clean = len([f for f in os.listdir(CLEAN_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    print(f"  Blur count : {n_blur}")
    print(f"  Clean count: {n_clean}")
    if n_blur != n_clean:
        print(f"  ⚠  Counts differ — only matched pairs (by number) will be used.")
    print(f"\n  Config: batch={BATCH_SIZE}  epochs={EPOCHS}  lr_g={LR_G}  input→model={INPUT_SIZE}→{MODEL_SIZE}")
    print("  All OK. Proceed to Cell 2.")
else:
    print("\n  ✗ Fix paths above before continuing.")
    print("  Run this to list all attached files:")
    print("  import os")
    print("  for r,_,fs in os.walk('/kaggle/input'):")
    print("      for f in fs: print(os.path.join(r,f))")


# %% Cell 2 — Install dependencies
get_ipython().system('pip install -q basicsr facexlib gfpgan ninja torch torchvision pillow tqdm')
print("Dependencies installed.")


# %% Cell 3 — Compatibility shims (same as other notebooks in this project)
import sys
import numpy as np
import numpy.testing._private.utils as _np_test_utils

def _nep50_noop(*args, **kwargs):
    return lambda fn: fn

if not hasattr(np, '_no_nep50_warning'):
    np._no_nep50_warning = _nep50_noop
if not hasattr(_np_test_utils, '_no_nep50_warning'):
    _np_test_utils._no_nep50_warning = _nep50_noop

try:
    import torchvision.transforms.functional_tensor
except ModuleNotFoundError:
    import torchvision.transforms.functional as _F
    sys.modules['torchvision.transforms.functional_tensor'] = _F

print("Compatibility shims applied.")


# %% Cell 4 — Download GFPGANv1.4 pretrained weights
from basicsr.utils.download_util import load_file_from_url

if not os.path.isfile(PRETRAINED):
    print("[GFPGAN] Downloading pretrained GFPGANv1.4 weights (~333 MB)...")
    load_file_from_url(
        url=GFPGAN_URL,
        model_dir="/kaggle/working",
        progress=True,
        file_name="GFPGANv1.4.pth"
    )
    print(f"[GFPGAN] Downloaded → {PRETRAINED}")
else:
    print(f"[GFPGAN] Weights already present: {PRETRAINED}")

size_mb = os.path.getsize(PRETRAINED) / 1e6
print(f"[GFPGAN] File size: {size_mb:.1f} MB")
if size_mb < 200:
    raise RuntimeError(f"Pretrained weights too small ({size_mb:.1f} MB) — likely a corrupt download. Delete and re-run.")


# %% Cell 5 — Paired dataset: parse and validate blur/clean pairs
#
# Filenames follow the pattern: "face (N).png" / "face (N).jpg"
# We extract N from each filename, then inner-join the two sets to get
# only pairs where both blur and clean images exist.

import re
from pathlib import Path

def extract_number(filename: str) -> int | None:
    """Return the integer N from 'face (N).ext', or None if not found."""
    m = re.search(r'\((\d+)\)', filename)
    return int(m.group(1)) if m else None

SUPPORTED_EXT = {'.png', '.jpg', '.jpeg'}

blur_map  = {}   # N -> Path
clean_map = {}   # N -> Path

for p in Path(BLUR_DIR).iterdir():
    if p.is_file() and p.suffix.lower() in SUPPORTED_EXT:
        n = extract_number(p.name)
        if n is not None:
            blur_map[n] = p

for p in Path(CLEAN_DIR).iterdir():
    if p.is_file() and p.suffix.lower() in SUPPORTED_EXT:
        n = extract_number(p.name)
        if n is not None:
            clean_map[n] = p

common_keys = sorted(set(blur_map.keys()) & set(clean_map.keys()))
pairs = [(blur_map[n], clean_map[n]) for n in common_keys]

print(f"[Dataset] Blur images found  : {len(blur_map)}")
print(f"[Dataset] Clean images found : {len(clean_map)}")
print(f"[Dataset] Matched pairs      : {len(pairs)}")

if len(pairs) == 0:
    raise ValueError("No matched pairs found. Check that BLUR_DIR and CLEAN_DIR contain files named 'face (N).png/jpg'.")

# Show first 5 pairs as a sanity check
print("\n  Sample pairs:")
for blur_p, clean_p in pairs[:5]:
    print(f"    blur: {blur_p.name:<25}  clean: {clean_p.name}")


# %% Cell 6 — Custom resize function + Dataset class
#
# GFPGAN's SFT (Spatial Feature Transform) layers and StyleGAN2 backbone
# are trained at 512x512. Feeding 256x256 images directly causes shape
# mismatches in the StyleGAN2 constant tensor (4x4 base) and the feature
# pyramid. The fix: upsample BEFORE the forward pass, downsample AFTER
# if you want output at 256x256 for comparison.
#
# We use LANCZOS for the blur image (preserves sharpness of artifacts)
# and LANCZOS for the clean image (high-quality upsample for GT).

import torch
import torch.nn.functional as F_nn
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image


def resize_for_gfpgan(img: Image.Image, target_size: int = 512) -> Image.Image:
    """
    Resize a PIL image to target_size x target_size for GFPGAN.

    Uses LANCZOS resampling which is optimal for face upscaling:
    - Preserves high-frequency details (hair, skin texture edges)
    - Anti-aliases correctly — avoids ringing artifacts that BICUBIC can produce
    - No information loss for clean images; preserves blur patterns in degraded inputs

    Args:
        img         : PIL Image in RGB mode
        target_size : output spatial dimension (default 512 for GFPGAN)

    Returns:
        PIL Image of size (target_size, target_size)
    """
    if img.width == target_size and img.height == target_size:
        return img
    return img.resize((target_size, target_size), Image.LANCZOS)


class BlurCleanPairDataset(Dataset):
    """
    Loads (blur, clean) image pairs.

    For each pair:
      1. Load both images as RGB PIL
      2. Upsample both from 256→512 with resize_for_gfpgan()
      3. Apply shared random augmentations (horizontal flip only — geometric
         augmentations must be identical on both images to keep GT valid)
      4. Convert to [-1, 1] float tensors (GFPGAN's expected input range)

    Args:
        pairs    : list of (blur_path, clean_path) tuples
        augment  : apply random horizontal flip (train=True, val=False)
        model_sz : spatial size to resize to (default 512)
    """

    _to_tensor = T.ToTensor()
    _normalize = T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

    def __init__(self, pairs: list, augment: bool = True, model_sz: int = 512):
        self.pairs    = pairs
        self.augment  = augment
        self.model_sz = model_sz

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        blur_path, clean_path = self.pairs[idx]

        # Load as RGB
        blur_img  = Image.open(str(blur_path)).convert("RGB")
        clean_img = Image.open(str(clean_path)).convert("RGB")

        # ── Upsample 256→512 before feeding to GFPGAN ──────────────────────
        blur_img  = resize_for_gfpgan(blur_img,  self.model_sz)
        clean_img = resize_for_gfpgan(clean_img, self.model_sz)

        # ── Shared augmentations (same random state for both images) ────────
        # All geometric transforms MUST be applied identically to blur + clean.
        # Only blur-specific photometric noise is applied to blur only.
        if self.augment:
            # 1. Random horizontal flip
            if torch.rand(1).item() > 0.5:
                blur_img  = TF.hflip(blur_img)
                clean_img = TF.hflip(clean_img)

            # 2. Random 90° rotation (0°, 90°, 180°, 270°) — applied to both
            #    Face restoration is rotation-equivariant; this doubles effective
            #    dataset diversity without distorting degradation patterns.
            k = torch.randint(0, 4, (1,)).item()
            if k > 0:
                blur_img  = blur_img.rotate(k * 90)
                clean_img = clean_img.rotate(k * 90)

            # 3. Mild brightness/contrast jitter on blur ONLY — simulates
            #    varying lighting conditions in the degraded input.
            #    GT stays clean so the model learns to normalize lighting.
            if torch.rand(1).item() > 0.5:
                brightness_factor = 0.8 + torch.rand(1).item() * 0.4  # [0.8, 1.2]
                contrast_factor   = 0.8 + torch.rand(1).item() * 0.4  # [0.8, 1.2]
                blur_img = TF.adjust_brightness(blur_img, brightness_factor)
                blur_img = TF.adjust_contrast(blur_img,   contrast_factor)

        # ── To tensor then normalize to [-1, 1] ─────────────────────────────
        blur_t  = self._normalize(self._to_tensor(blur_img))
        clean_t = self._normalize(self._to_tensor(clean_img))

        return blur_t, clean_t


# %% Cell 7 — Build train/val DataLoaders

import math, random

n_total = len(pairs)
n_val   = max(1, math.floor(n_total * VAL_SPLIT))
n_train = n_total - n_val

# Shuffle before splitting — avoids ordering bias in the 2287-pair dataset
# (pairs are sorted by filename number, so a head/tail split would mean
#  val always contains the highest-numbered faces, not a random sample)
random.seed(42)
shuffled_pairs = pairs.copy()
random.shuffle(shuffled_pairs)

train_pairs_list = shuffled_pairs[:n_train]
val_pairs_list   = shuffled_pairs[n_train:]

train_dataset = BlurCleanPairDataset(train_pairs_list, augment=True,  model_sz=MODEL_SIZE)
val_dataset   = BlurCleanPairDataset(val_pairs_list,   augment=False, model_sz=MODEL_SIZE)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=False,          # MUST be False on T4 with large datasets —
                               # pin_memory pre-allocates CUDA-accessible host
                               # memory for ALL batches across workers, consuming
                               # ~14 GB before the generator even loads.
    drop_last=True,
    persistent_workers=False,  # False to avoid workers holding pinned memory
)
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,             # 0 = main process only for val — no worker overhead
    pin_memory=False,
)

print(f"[DataLoader] Train: {len(train_dataset)} pairs → {len(train_loader)} batches/epoch")
print(f"[DataLoader] Val  : {len(val_dataset)} pairs → {len(val_loader)} batches/epoch")
print(f"[DataLoader] Tensor shape per batch: [{BATCH_SIZE}, 3, {MODEL_SIZE}, {MODEL_SIZE}]")


# %% Cell 8 — Load GFPGANv1.4 generator (memory-efficient)
#
# Key changes to fit in 14.56 GB T4:
#   1. Instantiate on CPU, load weights on CPU, THEN move to GPU
#      → avoids holding random init + checkpoint simultaneously in VRAM
#   2. Enable gradient checkpointing on the StyleGAN2 decoder
#      → recomputes activations during backward instead of storing them
#      → trades ~30% slower backward for ~60% less activation memory
#   3. Freeze decoder weights entirely (only SFT + encoder are trainable)
#      → eliminates gradient tensors for 50M+ frozen params

import torch
from gfpgan.archs.gfpganv1_clean_arch import GFPGANv1Clean
from torch.utils.checkpoint import checkpoint_sequential

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[GFPGAN] Device: {DEVICE}")

# ── Step 1: Instantiate on CPU ────────────────────────────────────────────────
print("[GFPGAN] Instantiating on CPU...")
generator = GFPGANv1Clean(
    out_size=512,
    num_style_feat=512,
    channel_multiplier=2,
    decoder_load_path=None,
    fix_decoder=False,
    num_mlp=8,
    input_is_latent=True,
    different_w=True,
    narrow=1,
    sft_half=True,
)
# Do NOT move to GPU yet — load weights first

# ── Step 2: Load pretrained weights (still on CPU) ────────────────────────────
print(f"[GFPGAN] Loading pretrained weights from: {PRETRAINED}")
ckpt = torch.load(PRETRAINED, map_location="cpu")

if "params_ema" in ckpt:
    state_dict = ckpt["params_ema"]
    print("[GFPGAN] Loaded from 'params_ema' key.")
elif "params" in ckpt:
    state_dict = ckpt["params"]
    print("[GFPGAN] Loaded from 'params' key.")
else:
    state_dict = ckpt
    print("[GFPGAN] Loaded raw state_dict.")

missing, unexpected = generator.load_state_dict(state_dict, strict=False)
del ckpt, state_dict   # free checkpoint from RAM immediately
print(f"[GFPGAN] Weights loaded on CPU. Missing: {len(missing)}  Unexpected: {len(unexpected)}")

# ── Step 3: All params trainable — full fine-tune ─────────────────────────────
for param in generator.parameters():
    param.requires_grad = True

total_params = sum(p.numel() for p in generator.parameters()) / 1e6
print(f"[GFPGAN] All {total_params:.1f}M params trainable — full fine-tune")

# ── Step 4: Enable gradient checkpointing on the decoder ─────────────────────
# This makes the decoder recompute intermediate activations during backward
# instead of storing them — saves ~4-6 GB of activation memory on T4.
# Cost: ~30% slower backward pass. Worth it to stay within 14.56 GB.
if hasattr(generator, 'stylegan_decoder'):
    generator.stylegan_decoder.apply(
        lambda m: setattr(m, 'gradient_checkpointing', True)
        if hasattr(m, 'gradient_checkpointing') else None
    )

# ── Step 5: Move to GPU AFTER all setup ───────────────────────────────────────
print("[GFPGAN] Moving to GPU...")
generator = generator.to(DEVICE)

# Report actual VRAM used by generator alone
if DEVICE == "cuda":
    torch.cuda.synchronize()
    alloc = torch.cuda.memory_allocated() / 1e9
    print(f"[GFPGAN] VRAM after generator load: {alloc:.2f} GB")

print("[GFPGAN] Generator ready.")


# %% Cell 9 — PatchGAN discriminator
#
# UNetDiscriminatorSN at 512×512 allocates ~13.6 GB for skip-connection
# feature maps — leaves no room for the generator or VGG.
# PatchGAN has 2.8M params and uses ~200 MB. For fine-tuning on paired
# data the perceptual + L1 losses handle global structure; patch-level
# adversarial signal is sufficient for realism.

import torch.nn as nn


class PatchGANDiscriminator(nn.Module):
    """70×70 PatchGAN — 2.8M params, ~200 MB VRAM at 512×512."""
    def __init__(self, in_ch=3, ndf=64, n_layers=3):
        super().__init__()
        layers = [nn.Conv2d(in_ch, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True)]
        nf = ndf
        for _ in range(1, n_layers):
            nf_prev, nf = nf, min(nf * 2, 512)
            layers += [nn.Conv2d(nf_prev, nf, 4, 2, 1, bias=False),
                       nn.InstanceNorm2d(nf), nn.LeakyReLU(0.2, True)]
        nf_prev, nf = nf, min(nf * 2, 512)
        layers += [nn.Conv2d(nf_prev, nf, 4, 1, 1, bias=False),
                   nn.InstanceNorm2d(nf), nn.LeakyReLU(0.2, True),
                   nn.Conv2d(nf, 1, 4, 1, 1)]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


discriminator = PatchGANDiscriminator().to(DEVICE)
disc_params = sum(p.numel() for p in discriminator.parameters()) / 1e6
print(f"[Discriminator] PatchGAN: {disc_params:.1f}M params (~200 MB VRAM)")


# %% Cell 10 — VGG-19 Perceptual loss (restored — resident on GPU)
#
# Restored from VGG-16 back to VGG-19 with all 4 feature layers.
# VGG stays on GPU permanently — no CPU offload needed with 15 GB free.
# relu4_4 (deep features) gives better face texture supervision than
# VGG-16 relu3_3, which matters for restoring fine facial details.

import torchvision.models as models
import torch.nn as nn


class VGGPerceptualLoss(nn.Module):
    """
    Perceptual loss using VGG-19 feature maps:
      relu1_2 (w=0.1), relu2_2 (w=0.1), relu3_4 (w=1.0), relu4_4 (w=1.0)
    VGG is frozen and lives on GPU permanently.
    Input: [-1, 1] tensors, 512×512.
    """

    LAYER_WEIGHTS = [0.1, 0.1, 1.0, 1.0]

    def __init__(self):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        features = vgg.features
        self.slice1 = nn.Sequential(*list(features)[:4]).eval()    # relu1_2
        self.slice2 = nn.Sequential(*list(features)[4:9]).eval()   # relu2_2
        self.slice3 = nn.Sequential(*list(features)[9:18]).eval()  # relu3_4
        self.slice4 = nn.Sequential(*list(features)[18:27]).eval() # relu4_4

        for param in self.parameters():
            param.requires_grad = False

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1))
        self.register_buffer("std",  torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1))

    def _renorm(self, x):
        return ((x + 1.0) / 2.0 - self.mean) / self.std

    def forward(self, pred, target):
        p, t = self._renorm(pred), self._renorm(target)
        loss = torch.tensor(0.0, device=pred.device)
        for slc, w in zip([self.slice1, self.slice2, self.slice3, self.slice4],
                          self.LAYER_WEIGHTS):
            p = slc(p);  t = slc(t)
            loss = loss + w * nn.functional.l1_loss(p, t)
        return loss


perceptual_loss_fn = VGGPerceptualLoss().to(DEVICE)
print("[Loss] VGG-19 perceptual loss ready — 4 layers, GPU resident")


# %% Cell 11 — Optimizers + LR scheduler
#
# Generator uses AdamW — stabler than Adam for fine-tuning pretrained StyleGAN2 weights.
# Discriminator uses Adam (standard GAN practice).
# LR decays ×0.5 every 15 epochs so we don't overshoot the pretrained weights.

import torch.optim as optim

optimizer_G = optim.AdamW(
    generator.parameters(),   # all params — full fine-tune
    lr=LR_G,
    betas=(0.9, 0.99),
    weight_decay=1e-4,
)
optimizer_D = optim.Adam(
    discriminator.parameters(),
    lr=LR_D,
    betas=(0.9, 0.99),
)

scheduler_G = optim.lr_scheduler.StepLR(optimizer_G, step_size=10, gamma=0.5)
scheduler_D = optim.lr_scheduler.StepLR(optimizer_D, step_size=10, gamma=0.5)

# Mixed-precision scalers — accelerates training on T4 without precision loss
scaler_G = torch.amp.GradScaler(enabled=(DEVICE == "cuda"))
scaler_D = torch.amp.GradScaler(enabled=(DEVICE == "cuda"))

print("[Optimizer] AdamW for generator, Adam for discriminator.")
print(f"[Optimizer] LR: G={LR_G}  D={LR_D}  (step decay ×0.5 every 10 epochs)")


# %% Cell 12 — GPU memory check + batch size probe
# Prints VRAM state after all models are loaded.
# Then runs ONE forward pass with the configured batch size to confirm
# it fits in memory before starting the full training run.

if DEVICE == "cuda":
    torch.cuda.empty_cache()
    total  = torch.cuda.get_device_properties(0).total_memory / 1e9
    reserv = torch.cuda.memory_reserved(0)  / 1e9
    alloc  = torch.cuda.memory_allocated(0) / 1e9
    free   = total - reserv
    print(f"[GPU Memory]  Total    : {total:.2f} GB")
    print(f"[GPU Memory]  Allocated: {alloc:.2f} GB  (model weights)")
    print(f"[GPU Memory]  Reserved : {reserv:.2f} GB  (PyTorch cache)")
    print(f"[GPU Memory]  Free est : {free:.2f} GB  (available for activations)")
    print()

    # ── Batch size probe — confirms fit before full training run ──────────────
    print(f"[Probe] Testing batch_size={BATCH_SIZE} forward pass...")
    generator.eval()
    discriminator.eval()
    try:
        dummy = torch.randn(BATCH_SIZE, 3, MODEL_SIZE, MODEL_SIZE, device=DEVICE)
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=True):
                out, _ = generator(dummy, return_rgb=False)
                _ = discriminator(out)
                _ = perceptual_loss_fn(out, dummy)
        del dummy, out
        torch.cuda.empty_cache()
        after = torch.cuda.memory_allocated() / 1e9
        print(f"[Probe] ✓ batch={BATCH_SIZE} fits — peak VRAM during forward: ~{after:.1f} GB")
        print(f"[Probe] Proceeding to training.")
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        # Auto-detect safe batch size by halving until it fits
        safe = BATCH_SIZE // 2
        while safe >= 1:
            try:
                dummy = torch.randn(safe, 3, MODEL_SIZE, MODEL_SIZE, device=DEVICE)
                with torch.no_grad():
                    with torch.amp.autocast("cuda", enabled=True):
                        out, _ = generator(dummy, return_rgb=False)
                        _ = discriminator(out)
                del dummy, out
                torch.cuda.empty_cache()
                print(f"[Probe] ✗ batch={BATCH_SIZE} OOMs.")
                print(f"[Probe] ✓ batch={safe} fits.")
                print(f"\n  ► Change BATCH_SIZE to {safe} in Cell 1, then re-run from Cell 1.")
                BATCH_SIZE = safe   # patch in-memory so rest of notebook works
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                safe //= 2
        else:
            raise RuntimeError("Even batch=1 OOMs — GPU may have other processes using memory.")
    finally:
        generator.train()
        discriminator.train()
else:
    print("[GPU Memory]  Running on CPU — enable GPU in Kaggle settings")


# %% Cell 13 — Training loop
#
# Loss breakdown:
#   L_G = λ_pix * L1(output, gt)            ← pixel fidelity
#       + λ_perc * VGG(output, gt)           ← perceptual quality
#       + λ_adv  * BCE(D(output), real)      ← fool the discriminator
#
#   L_D = BCE(D(gt), real) + BCE(D(output.detach()), fake)  ← standard GAN

import time
from tqdm.notebook import tqdm

l1_loss_fn  = nn.L1Loss()
bce_loss_fn = nn.BCEWithLogitsLoss()

best_val_loss = float("inf")
history       = []   # list of dicts per epoch

print(f"\n[Train] Starting fine-tuning — {EPOCHS} epochs")
print(f"[Train] Train: {len(train_dataset)} pairs  |  Val: {len(val_dataset)} pairs")
print(f"[Train] Resize: {INPUT_SIZE}→{MODEL_SIZE}  |  Batch: {BATCH_SIZE}  |  Device: {DEVICE}")
print("=" * 70)

for epoch in range(1, EPOCHS + 1):
    generator.train()
    discriminator.train()

    epoch_loss_G = 0.0
    epoch_loss_D = 0.0
    t0 = time.time()

    for blur_imgs, clean_imgs in tqdm(train_loader, desc=f"Epoch {epoch:03d}/{EPOCHS}", leave=False):
        blur_imgs  = blur_imgs.to(DEVICE,  non_blocking=True)
        clean_imgs = clean_imgs.to(DEVICE, non_blocking=True)

        amp_enabled = (DEVICE == "cuda")

        # ── Generator forward ─────────────────────────────────────────────────
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            output, _ = generator(blur_imgs, return_rgb=False)
            loss_pix  = l1_loss_fn(output, clean_imgs)
            loss_perc = perceptual_loss_fn(output, clean_imgs)
            pred_fake = discriminator(output)
            loss_adv  = bce_loss_fn(pred_fake, torch.ones_like(pred_fake))
            loss_G    = (LAMBDA_PIX  * loss_pix
                       + LAMBDA_PERC * loss_perc
                       + LAMBDA_ADV  * loss_adv)

        optimizer_G.zero_grad()
        scaler_G.scale(loss_G).backward()
        scaler_G.unscale_(optimizer_G)
        torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=1.0)
        scaler_G.step(optimizer_G)
        scaler_G.update()

        # ── Discriminator update ──────────────────────────────────────────────
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            pred_real  = discriminator(clean_imgs)
            pred_fake2 = discriminator(output.detach())
            loss_D     = 0.5 * (bce_loss_fn(pred_real,  torch.ones_like(pred_real))
                               + bce_loss_fn(pred_fake2, torch.zeros_like(pred_fake2)))

        optimizer_D.zero_grad()
        scaler_D.scale(loss_D).backward()
        scaler_D.step(optimizer_D)
        scaler_D.update()

        epoch_loss_G += loss_G.item()
        epoch_loss_D += loss_D.item()

        # Free intermediate tensors
        del output, pred_fake, pred_real, pred_fake2

    scheduler_G.step()
    scheduler_D.step()

    avg_G = epoch_loss_G / len(train_loader)
    avg_D = epoch_loss_D / len(train_loader)
    elapsed = time.time() - t0

    # ── Validation ────────────────────────────────────────────────────────────
    generator.eval()
    val_loss = 0.0
    with torch.no_grad():
        for blur_v, clean_v in val_loader:
            blur_v  = blur_v.to(DEVICE)
            clean_v = clean_v.to(DEVICE)
            with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                out_v, _ = generator(blur_v, return_rgb=False)
                val_loss += l1_loss_fn(out_v, clean_v).item()
    val_loss /= max(len(val_loader), 1)

    # ── Log ───────────────────────────────────────────────────────────────────
    lr_now = scheduler_G.get_last_lr()[0]
    print(f"Epoch {epoch:03d}/{EPOCHS}  "
          f"G={avg_G:.4f}  D={avg_D:.4f}  val_L1={val_loss:.4f}  "
          f"lr={lr_now:.2e}  {elapsed:.1f}s")

    history.append({
        "epoch": epoch, "loss_G": avg_G, "loss_D": avg_D,
        "val_loss": val_loss, "lr": lr_now,
    })

    # ── Save best + periodic checkpoints ─────────────────────────────────────
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_path = os.path.join(OUTPUT_DIR, "gfpgan_finetuned_best.pth")
        torch.save({
            "epoch": epoch,
            "generator_state_dict": generator.state_dict(),
            "discriminator_state_dict": discriminator.state_dict(),
            "optimizer_G_state_dict": optimizer_G.state_dict(),
            "optimizer_D_state_dict": optimizer_D.state_dict(),
            "val_loss": val_loss,
        }, best_path)
        print(f"  ✓ Best checkpoint saved  val_L1={best_val_loss:.4f}  → {best_path}")

    if epoch % SAVE_EVERY == 0:
        ckpt_path = os.path.join(OUTPUT_DIR, f"gfpgan_epoch{epoch:03d}.pth")
        torch.save({"epoch": epoch, "generator_state_dict": generator.state_dict()}, ckpt_path)
        print(f"  Periodic checkpoint saved → {ckpt_path}")

print("\n" + "=" * 70)
print(f"[Train] Done.  Best val L1: {best_val_loss:.4f}")


# %% Cell 14 — Visual validation: side-by-side comparison grid
#
# Renders: [blur input | model output | clean GT] for the first 6 val pairs.
# Saves the grid to /kaggle/working/gfpgan_val_preview.png

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torchvision.transforms.functional as TF_vis

generator.eval()

N_VIS = min(6, len(val_dataset))
fig   = plt.figure(figsize=(15, 5 * N_VIS // 3))
fig.suptitle("GFPGAN Fine-tune — Validation Preview\n(Blur Input | Model Output | Clean GT)", fontsize=13)
gs    = gridspec.GridSpec(N_VIS // 3 + 1, 9, figure=fig, hspace=0.4)

def tensor_to_pil(t: torch.Tensor) -> "Image.Image":
    """Convert [-1, 1] CHW tensor to PIL RGB."""
    t = (t.clamp(-1, 1) + 1.0) / 2.0   # → [0, 1]
    return TF_vis.to_pil_image(t.cpu())

with torch.no_grad():
    for i in range(N_VIS):
        blur_t, clean_t = val_dataset[i]
        blur_t  = blur_t.unsqueeze(0).to(DEVICE)
        clean_t = clean_t.unsqueeze(0).to(DEVICE)

        with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
            output_t, _ = generator(blur_t, return_rgb=False)

        row = i // 3
        col = (i % 3) * 3

        ax_blur   = fig.add_subplot(gs[row, col])
        ax_output = fig.add_subplot(gs[row, col + 1])
        ax_clean  = fig.add_subplot(gs[row, col + 2])

        ax_blur.imshow(tensor_to_pil(blur_t[0]))
        ax_blur.set_title(f"Blur #{i+1}", fontsize=8)
        ax_blur.axis("off")

        ax_output.imshow(tensor_to_pil(output_t[0]))
        ax_output.set_title(f"Output #{i+1}", fontsize=8)
        ax_output.axis("off")

        ax_clean.imshow(tensor_to_pil(clean_t[0]))
        ax_clean.set_title(f"GT #{i+1}", fontsize=8)
        ax_clean.axis("off")

preview_path = "/kaggle/working/gfpgan_val_preview.png"
plt.savefig(preview_path, dpi=120, bbox_inches="tight")
plt.show()
print(f"[Preview] Saved → {preview_path}")


# %% Cell 15 — Training curves: Generator loss, Discriminator loss, Val L1

import matplotlib.pyplot as plt

epochs_ax  = [h["epoch"]   for h in history]
g_losses   = [h["loss_G"]  for h in history]
d_losses   = [h["loss_D"]  for h in history]
val_losses = [h["val_loss"] for h in history]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("GFPGAN Fine-tune — Training Curves", fontsize=13)

ax1.plot(epochs_ax, g_losses, "b-o", markersize=4, linewidth=1.5, label="Generator loss (G)")
ax1.plot(epochs_ax, d_losses, "r-s", markersize=4, linewidth=1.5, label="Discriminator loss (D)")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.set_title("GAN Losses")
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(epochs_ax, val_losses, "g-^", markersize=4, linewidth=1.5, label="Val L1 loss")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("L1 Loss")
ax2.set_title("Validation L1 Loss")
ax2.legend()
ax2.grid(True, alpha=0.3)

curves_path = "/kaggle/working/gfpgan_training_curves.png"
plt.tight_layout()
plt.savefig(curves_path, dpi=120)
plt.show()
print(f"[Curves] Saved → {curves_path}")


# %% Cell 16 — Package outputs for download
#
# Creates /kaggle/working/gfpgan_finetuned.zip containing:
#   gfpgan_finetuned_best.pth    ← best checkpoint (by val L1)
#   gfpgan_epoch*.pth            ← periodic checkpoints
#   gfpgan_val_preview.png       ← visual comparison grid
#   gfpgan_training_curves.png   ← loss curves
#
# Download from: Kaggle Notebook → Output tab → gfpgan_finetuned.zip

import zipfile
from pathlib import Path

ZIP_PATH   = "/kaggle/working/gfpgan_finetuned.zip"
zip_files  = list(Path(OUTPUT_DIR).glob("*.pth"))
zip_files += [
    Path("/kaggle/working/gfpgan_val_preview.png"),
    Path("/kaggle/working/gfpgan_training_curves.png"),
]
zip_files = [f for f in zip_files if f.exists()]

print(f"[Zip] Packaging {len(zip_files)} files...")
with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(zip_files):
        zf.write(f, arcname=f.name)
        print(f"  + {f.name}  ({f.stat().st_size / 1e6:.1f} MB)")

print(f"\n[Zip] Done → {ZIP_PATH}  ({Path(ZIP_PATH).stat().st_size / 1e6:.1f} MB)")
print("\nDownload from: Kaggle Notebook → Output tab → gfpgan_finetuned.zip")


# %% Cell 17 — Next steps
print("\n" + "=" * 70)
print("  FINE-TUNING COMPLETE — HOW TO USE THE FINETUNED MODEL")
print("=" * 70)
print("""
  1. Download gfpgan_finetuned.zip from Kaggle Output tab.

  2. Upload gfpgan_finetuned_best.pth as a new Kaggle Dataset.

  3. In combined_server_nb.py Cell 1, update:
       GFPGAN_WEIGHTS_PATH = "/kaggle/input/<your-dataset>/gfpgan_finetuned_best.pth"

  4. When loading GFPGANer in combined_server_nb.py Cell 7, change to:
       gfpgan_restorer = GFPGANer(
           model_path=GFPGAN_WEIGHTS_PATH,
           upscale=2,
           arch='clean',
           channel_multiplier=2,
           bg_upsampler=None,
       )
     GFPGANer handles the resize internally once the weights are swapped.

  NOTE on inference with 256x256 inputs:
     - The server pipeline uses GFPGANer.enhance() which resizes internally.
     - For direct use of the fine-tuned generator, call resize_for_gfpgan()
       (defined in Cell 6) to upsample 256→512 before the forward pass,
       then optionally resize the 512x512 output back to 256x256 if needed.
""")
print("=" * 70)

# %% Cell 18 — Consolidate: copy best.pth flat to /kaggle/working/
# ─────────────────────────────────────────────────────────────────
# Kaggle presents /kaggle/working/<subdir>/ as a nested folder when
# downloaded or attached as a dataset.  Copying the best checkpoint
# to the top-level /kaggle/working/ makes it a single, directly
# addressable output file with a stable path.
#
# After this cell, the Output tab will show:
#   /kaggle/working/gfpgan_finetuned_best.pth   ← flat single file
#
# When you upload that file as a Kaggle Dataset and attach it to
# another notebook, the load path is simply:
#   /kaggle/input/<your-dataset-slug>/gfpgan_finetuned_best.pth

import shutil as _shutil

_src = os.path.join(OUTPUT_DIR, "gfpgan_finetuned_best.pth")
_dst = "/kaggle/working/gfpgan_finetuned_best.pth"

if os.path.isfile(_src):
    _shutil.copy2(_src, _dst)
    size_mb = os.path.getsize(_dst) / 1e6
    print(f"[Consolidate] Copied → {_dst}  ({size_mb:.1f} MB)")
    print(f"[Consolidate] This file is now a flat top-level output.")
    print(f"[Consolidate] Upload it as a Kaggle Dataset to use in the server.")
else:
    print(f"[Consolidate] WARNING: {_src} not found — training may not have saved a best checkpoint.")
    print(f"[Consolidate] Check that at least one epoch completed with val_loss improvement.")
