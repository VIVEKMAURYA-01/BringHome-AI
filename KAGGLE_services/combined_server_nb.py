# This file is the source for combined_server.ipynb
# It is structured as cells separated by # %% markers

# %% [markdown]
# # BringHome AI — Combined Model Server
# Runs GFPGAN + SAM + Pix2Pix + ArcFace on ONE Kaggle GPU.
# Exposes a single Flask REST API via ngrok.
#
# ── REQUIRED SETUP BEFORE RUNNING ────────────────────────────────────────────
#
# 1. UPLOAD YOUR FINETUNED MODELS AS KAGGLE DATASETS:
#    Go to kaggle.com → Datasets → New Dataset → upload your model files
#
#    a) SAM finetuned model:
#       File to upload : sam_ffhq_aging.pt
#       After upload, attach it to this notebook via Notebook → Add Data
#       Then set SAM_CHECKPOINT_PATH in Cell 1
#
#    b) Pix2Pix finetuned model:
#       File to upload : pix2pix_generator_finetuned_best.keras
#       After upload, attach it to this notebook via Notebook → Add Data
#       Then set PIX2PIX_MODEL_PATH in Cell 1
#
#    c) GFPGAN — downloaded automatically from GitHub, no upload needed
#
#    d) ArcFace (buffalo_l) — downloaded automatically, no upload needed
#
# 2. ADD KAGGLE SECRET:
#    Notebook → Add-ons → Secrets → Add new secret
#    Name : NGROK_TOKEN
#    Value: your token from https://dashboard.ngrok.com/get-started/your-authtoken
#
# 3. ENABLE GPU:
#    Notebook → Settings → Accelerator → GPU T4 x2
#
# 4. UPDATE PATHS IN CELL 1 BELOW, THEN RUN ALL CELLS TOP TO BOTTOM
# ─────────────────────────────────────────────────────────────────────────────

# %% Cell 1 — Install dependencies + MODEL PATH CONFIGURATION
# !! RUN THIS CELL FIRST — set your model paths here before running anything else !!

# Install all required packages
!pip install -q flask flask-cors pyngrok pillow basicsr facexlib gfpgan ninja tensorflow insightface onnxruntime-gpu torch torchvision supabase dlib scipy

# =============================================================================
# ── SET YOUR MODEL PATHS HERE ────────────────────────────────────────────────
# After attaching your datasets (Notebook → Add Data), Kaggle mounts them at:
#   /kaggle/input/<dataset-slug>/<filename>
#
# To find your exact path:
#   import os
#   for root, dirs, files in os.walk('/kaggle/input'):
#       for f in files: print(os.path.join(root, f))
# =============================================================================

# SAM finetuned checkpoint
# File: sam_ffhq_aging.pt
# Replace YOUR_SAM_DATASET with your Kaggle dataset slug
SAM_CHECKPOINT_PATH = "/kaggle/input/datasets/vivek24pcs5149/sam-aging/sam_ffhq_aging.pt"

# Pix2Pix finetuned generator
# File: pix2pix_generator_finetuned_best.keras
# Replace YOUR_PIX2PIX_DATASET with your Kaggle dataset slug
PIX2PIX_MODEL_PATH = ""

# GFPGAN — fine-tuned weights
GFPGAN_WEIGHTS_PATH    = " "
GFPGAN_STOCK_PATH      = " "
GFPGAN_DOWNLOAD_URL    = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"

# ArcFace — fine-tuned ONNX model
# Upload your w600k_r50_finetuned.onnx as a Kaggle Dataset, then set the path below
# Leave empty to use the default pretrained buffalo_l model
ARCFACE_MODEL_PATH = " "
# =============================================================================

# Quick path check — prints what was found so you can verify before proceeding
import os
print("=" * 55)
print("  MODEL PATH CHECK")
print("=" * 55)
print(f"  SAM      : {'✓ FOUND' if os.path.isfile(SAM_CHECKPOINT_PATH) else '✗ NOT FOUND — update SAM_CHECKPOINT_PATH'}")
print(f"  Pix2Pix  : {'✓ FOUND' if os.path.isfile(PIX2PIX_MODEL_PATH) else '✗ NOT FOUND — update PIX2PIX_MODEL_PATH'}")
print(f"  GFPGAN   : {'✓ FOUND' if os.path.isfile(GFPGAN_WEIGHTS_PATH) else '  will auto-download'}")
print(f"  ArcFace  : {'✓ FOUND (fine-tuned)' if os.path.isfile(ARCFACE_MODEL_PATH) else 'using pretrained buffalo_l'}")
print("=" * 55)

missing = []
if not os.path.isfile(SAM_CHECKPOINT_PATH):  missing.append('SAM_CHECKPOINT_PATH')
if not os.path.isfile(PIX2PIX_MODEL_PATH):   missing.append('PIX2PIX_MODEL_PATH')

if missing:
    print(f"\n  ⚠  Fix these paths before running the next cells: {', '.join(missing)}")
    print("  To list all files in /kaggle/input run:")
    print("  import os")
    print("  for r,d,f in os.walk('/kaggle/input'):")
    print("      for x in f: print(os.path.join(r,x))")
else:
    print("\n  All model paths OK. Proceed to Cell 2.")

# %% Cell 2 — Compatibility shims
import sys

# NumPy 2.x removed _no_nep50_warning; patch it back for libraries built against NumPy 1.x
# Must patch BEFORE scipy/gfpgan/basicsr import numpy.testing, so we force-load
# numpy.testing now and install the shim before any lazy import chain triggers it.
import numpy as np
import numpy.testing._private.utils as _np_test_utils

def _nep50_noop(*args, **kwargs):
    return lambda fn: fn

if not hasattr(np, '_no_nep50_warning'):
    np._no_nep50_warning = _nep50_noop

# Also patch it directly on the already-loaded testing utils module in case
# the decorator was already evaluated (Python caches module-level decorators)
if not hasattr(_np_test_utils, '_no_nep50_warning'):
    _np_test_utils._no_nep50_warning = _nep50_noop  # type: ignore[attr-defined]

print('NumPy compat shim applied.')

# Torchvision >= 0.16 removed functional_tensor; patch it back for older deps
try:
    import torchvision.transforms.functional_tensor
except ModuleNotFoundError:
    import torchvision.transforms.functional as _F
    sys.modules['torchvision.transforms.functional_tensor'] = _F
print('Torchvision shim applied.')

# %% Cell 3 — Clone SAM repo and copy checkpoint
import os, shutil

SAM_DIR = '/kaggle/working/SAM'
if not os.path.exists(SAM_DIR):
    os.system(f'git clone https://github.com/yuval-alaluf/SAM.git {SAM_DIR}')
else:
    print('SAM already cloned.')

# Copy your uploaded SAM checkpoint into the SAM working directory
CHECKPOINT_DST = f'{SAM_DIR}/pretrained_models/sam_ffhq_aging.pt'
os.makedirs(f'{SAM_DIR}/pretrained_models', exist_ok=True)

if os.path.isfile(SAM_CHECKPOINT_PATH):
    shutil.copy(SAM_CHECKPOINT_PATH, CHECKPOINT_DST)
    print(f'[SAM] Checkpoint copied from {SAM_CHECKPOINT_PATH}')
    print(f'      Size: {os.path.getsize(CHECKPOINT_DST)/1e6:.1f} MB')
else:
    raise FileNotFoundError(
        f'SAM checkpoint not found at: {SAM_CHECKPOINT_PATH}\n'
        f'Please:\n'
        f'  1. Attach your SAM dataset in Notebook → Add Data\n'
        f'  2. Update SAM_CHECKPOINT_PATH in Cell 1 with the correct path'
    )

# %% Cell 4 — Patch SAM StyleGAN2 CUDA ops
fused_act_code = '''import os
import torch
from torch import nn
from torch.autograd import Function
from torch.utils.cpp_extension import load

module_path = os.path.dirname(__file__)
fused = load("fused", sources=[os.path.join(module_path, "fused_bias_act.cpp"), os.path.join(module_path, "fused_bias_act_kernel.cu")], verbose=False)

class FusedLeakyReLUFunctionBackward(Function):
    @staticmethod
    def forward(ctx, grad_output, out, negative_slope, scale):
        ctx.save_for_backward(out); ctx.negative_slope = negative_slope; ctx.scale = scale
        empty = grad_output.new_empty(0)
        grad_input = fused.fused_bias_act(grad_output, empty, out, 3, 1, negative_slope, scale)
        dim = [0]
        if grad_input.ndim > 2: dim += list(range(2, grad_input.ndim))
        return grad_input, grad_input.sum(dim).detach()
    @staticmethod
    def backward(ctx, gradgrad_input, gradgrad_bias):
        out, = ctx.saved_tensors
        return fused.fused_bias_act(gradgrad_input, gradgrad_bias, out, 3, 1, ctx.negative_slope, ctx.scale), None, None, None

class FusedLeakyReLUFunction(Function):
    @staticmethod
    def forward(ctx, input, bias, negative_slope, scale):
        empty = input.new_empty(0)
        out = fused.fused_bias_act(input, bias, empty, 3, 0, negative_slope, scale)
        ctx.save_for_backward(out); ctx.negative_slope = negative_slope; ctx.scale = scale
        return out
    @staticmethod
    def backward(ctx, grad_output):
        out, = ctx.saved_tensors
        return FusedLeakyReLUFunctionBackward.apply(grad_output, out, ctx.negative_slope, ctx.scale) + (None, None)

class FusedLeakyReLU(nn.Module):
    def __init__(self, channel, negative_slope=0.2, scale=2**0.5):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(channel))
        self.negative_slope = negative_slope; self.scale = scale
    def forward(self, input):
        return fused_leaky_relu(input, self.bias, self.negative_slope, self.scale)

def fused_leaky_relu(input, bias, negative_slope=0.2, scale=2**0.5):
    return FusedLeakyReLUFunction.apply(input, bias, negative_slope, scale)
'''

upfirdn2d_code = '''import os
import torch
from torch.autograd import Function
from torch.utils.cpp_extension import load

module_path = os.path.dirname(__file__)
upfirdn2d_op = load("upfirdn2d", sources=[os.path.join(module_path, "upfirdn2d.cpp"), os.path.join(module_path, "upfirdn2d_kernel.cu")], verbose=False)

class UpFirDn2d(Function):
    @staticmethod
    def forward(ctx, input, kernel, up, down, pad):
        up_x, up_y = up; down_x, down_y = down; pad_x0, pad_x1, pad_y0, pad_y1 = pad
        kernel_h, kernel_w = kernel.shape; batch, channel, in_h, in_w = input.shape
        ctx.in_size = input.shape
        input = input.reshape(-1, in_h, in_w, 1)
        ctx.save_for_backward(kernel, torch.flip(kernel, [0, 1]))
        out_h = (in_h * up_y + pad_y0 + pad_y1 - kernel_h) // down_y + 1
        out_w = (in_w * up_x + pad_x0 + pad_x1 - kernel_w) // down_x + 1
        ctx.out_size = (out_h, out_w); ctx.up = (up_x, up_y); ctx.down = (down_x, down_y)
        ctx.pad = (pad_x0, pad_x1, pad_y0, pad_y1)
        g_pad_x0 = kernel_w - pad_x0 - 1; g_pad_y0 = kernel_h - pad_y0 - 1
        g_pad_x1 = in_w * up_x - out_w * down_x + pad_x0 - up_x + 1
        g_pad_y1 = in_h * up_y - out_h * down_y + pad_y0 - up_y + 1
        ctx.g_pad = (g_pad_x0, g_pad_x1, g_pad_y0, g_pad_y1)
        out = upfirdn2d_op.upfirdn2d(input, kernel, up_x, up_y, down_x, down_y, pad_x0, pad_x1, pad_y0, pad_y1)
        return out.view(-1, channel, out_h, out_w)
    @staticmethod
    def backward(ctx, grad_output):
        kernel, grad_kernel = ctx.saved_tensors
        from upfirdn2d import UpFirDn2dBackward
        return UpFirDn2dBackward.apply(grad_output, kernel, grad_kernel, ctx.up, ctx.down, ctx.pad, ctx.g_pad, ctx.in_size, ctx.out_size), None, None, None, None

def upfirdn2d(input, kernel, up=1, down=1, pad=(0, 0)):
    return UpFirDn2d.apply(input, kernel, (up, up), (down, down), (pad[0], pad[1], pad[0], pad[1]))
'''

with open(f'{SAM_DIR}/models/stylegan2/op/fused_act.py', 'w') as f:
    f.write(fused_act_code)
with open(f'{SAM_DIR}/models/stylegan2/op/upfirdn2d.py', 'w') as f:
    f.write(upfirdn2d_code)
print('StyleGAN2 op files patched.')

# %% Cell 5 — Pre-compile SAM CUDA ops
import subprocess, shutil

cache_dir = '/root/.cache/torch_extensions'
if os.path.exists(cache_dir):
    shutil.rmtree(cache_dir)
    print('Torch extension cache cleared.')

result = subprocess.run(['python', '-c', f'''
import os, sys
sys.path.insert(0, "{SAM_DIR}")
os.chdir("{SAM_DIR}")
from torch.utils.cpp_extension import load
load("upfirdn2d", sources=["models/stylegan2/op/upfirdn2d.cpp","models/stylegan2/op/upfirdn2d_kernel.cu"], verbose=False)
print("upfirdn2d OK")
load("fused", sources=["models/stylegan2/op/fused_bias_act.cpp","models/stylegan2/op/fused_bias_act_kernel.cu"], verbose=False)
print("fused OK")
'''], capture_output=True, text=True)
print(result.stdout)
if result.returncode != 0:
    print('COMPILE ERROR:', result.stderr[-2000:])
    raise RuntimeError('CUDA op compilation failed')
print('SAM CUDA ops compiled successfully.')

# %% Cell 6 — Write SAM interface.py
interface_code = '''
import os, sys
from argparse import Namespace
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.psp import pSp
from datasets.augmentations import AgeTransformer
from utils.common import tensor2im

INFERENCE_TRANSFORM = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

class SAMInterface:
    def __init__(self, checkpoint="pretrained_models/sam_ffhq_aging.pt", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[SAM] Loading from {checkpoint} on {self.device}")
        ckpt = torch.load(checkpoint, map_location="cpu")
        opts = ckpt["opts"]
        opts["checkpoint_path"] = checkpoint
        opts["device"] = self.device
        opts["resize_outputs"] = False
        self.opts = Namespace(**opts)
        self.net = pSp(self.opts)
        self.net.eval().to(self.device)
        print("[SAM] Ready.")

    def transform(self, image_input, target_age: int) -> Image.Image:
        assert 0 <= target_age <= 100
        if isinstance(image_input, str):
            img = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, np.ndarray):
            img = Image.fromarray(image_input)
        else:
            img = image_input.convert("RGB")
        img_tensor = INFERENCE_TRANSFORM(img)
        age_transformer = AgeTransformer(target_age=str(target_age))
        inp = age_transformer(img_tensor).unsqueeze(0).float().to(self.device)
        with torch.no_grad():
            result = self.net(inp, randomize_noise=False, resize=False)
        out = tensor2im(result[0])
        return out.resize((1024, 1024), Image.LANCZOS)
'''
with open(f'{SAM_DIR}/interface.py', 'w') as f:
    f.write(interface_code)
print('SAM interface.py written.')

# %% Cell 7 — Load GFPGAN model
import sys, torch
sys.path.insert(0, SAM_DIR)
os.chdir(SAM_DIR)

from basicsr.utils.download_util import load_file_from_url
from gfpgan import GFPGANer
from gfpgan.archs.gfpganv1_clean_arch import GFPGANv1Clean
import cv2, numpy as np

# Ensure stock GFPGANv1.4 weights are present (used only to init the wrapper)
os.makedirs(os.path.dirname(GFPGAN_STOCK_PATH), exist_ok=True)
if not os.path.isfile(GFPGAN_STOCK_PATH):
    print('[GFPGAN] Downloading stock GFPGANv1.4 weights...')
    load_file_from_url(
        url=GFPGAN_DOWNLOAD_URL,
        model_dir=os.path.dirname(GFPGAN_STOCK_PATH),
        progress=True,
        file_name=os.path.basename(GFPGAN_STOCK_PATH),
    )
    print(f'[GFPGAN] Downloaded to {GFPGAN_STOCK_PATH}')
else:
    print(f'[GFPGAN] Stock weights present: {GFPGAN_STOCK_PATH}')

# Load fine-tuned generator weights
print(f'[GFPGAN] Loading fine-tuned weights from {GFPGAN_WEIGHTS_PATH}')
_ckpt = torch.load(GFPGAN_WEIGHTS_PATH, map_location='cpu')
_state = _ckpt.get('generator_state_dict', _ckpt)

_gfpgan_model = GFPGANv1Clean(
    out_size=512, num_style_feat=512, channel_multiplier=2,
    decoder_load_path=None, fix_decoder=False,
    num_mlp=8, input_is_latent=True, different_w=True,
    narrow=1, sft_half=True,
)
_missing, _unexpected = _gfpgan_model.load_state_dict(_state, strict=True)
assert len(_missing) == 0,    f'[GFPGAN] Missing keys: {_missing}'
assert len(_unexpected) == 0, f'[GFPGAN] Unexpected keys: {_unexpected}'
_gfpgan_model.eval().to(DEVICE)
print(f'[GFPGAN] Fine-tuned weights loaded — missing={len(_missing)} unexpected={len(_unexpected)}')

# Init GFPGANer with stock weights, then swap the generator
gfpgan_restorer = GFPGANer(
    model_path=GFPGAN_STOCK_PATH,
    upscale=2, arch='clean', channel_multiplier=2, bg_upsampler=None,
)
gfpgan_restorer.gfpgan = _gfpgan_model   # replace with fine-tuned generator
del _ckpt, _state                         # free memory
print('[GFPGAN] Fine-tuned model active.')

# %% Cell 8 — Load SAM model + FFHQ alignment setup
from interface import SAMInterface
sam_model = SAMInterface(checkpoint=CHECKPOINT_DST)
print('[SAM] Model loaded.')

# ── Download dlib landmark model for FFHQ alignment ──────────────────────────
import dlib

LANDMARK_PATH = '/kaggle/working/shape_predictor_68_face_landmarks.dat'
if not os.path.isfile(LANDMARK_PATH):
    print('[SAM] Downloading dlib 68 face landmarks model...')
    os.system(
        'wget -q "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2" '
        '-O /kaggle/working/shape_predictor_68_face_landmarks.dat.bz2'
    )
    os.system('bzip2 -dk /kaggle/working/shape_predictor_68_face_landmarks.dat.bz2')
    print(f'[SAM] Landmark model saved to {LANDMARK_PATH}')
else:
    print(f'[SAM] Landmark model already present: {LANDMARK_PATH}')

# Load dlib predictor
dlib_predictor = dlib.shape_predictor(LANDMARK_PATH)
print('[SAM] dlib face landmark predictor loaded.')

# ── FFHQ alignment function ───────────────────────────────────────────────────
# Taken from SAM repo: scripts/align_all_parallel.py
# Aligns face to FFHQ format: centered, eyes horizontal, 1024x1024

import numpy as np
from PIL import Image as PILImageAlign

def get_landmark(img_pil, predictor):
    """Get 68 facial landmarks from a PIL image."""
    import dlib
    detector = dlib.get_frontal_face_detector()
    img_np = np.array(img_pil.convert('RGB'))
    dets = detector(img_np, 1)
    if len(dets) == 0:
        return None
    # Use the largest detected face
    det = max(dets, key=lambda d: (d.right()-d.left()) * (d.bottom()-d.top()))
    shape = predictor(img_np, det)
    lm = np.array([[shape.part(i).x, shape.part(i).y] for i in range(68)])
    return lm

def align_face_ffhq(img_pil, predictor, output_size=1024, transform_size=4096):
    """
    Align a face image to FFHQ format using dlib landmarks.
    Returns aligned PIL Image or original image if no face detected.
    """
    lm = get_landmark(img_pil, predictor)
    if lm is None:
        print('[SAM Align] No face detected — using original image.')
        return img_pil

    # Facial landmark indices
    lm_eye_left  = lm[36:42]   # left eye
    lm_eye_right = lm[42:48]   # right eye
    lm_mouth_outer = lm[48:60] # mouth

    # Eye centers
    eye_left  = np.mean(lm_eye_left,  axis=0)
    eye_right = np.mean(lm_eye_right, axis=0)
    eye_avg   = (eye_left + eye_right) * 0.5
    eye_to_eye = eye_right - eye_left
    mouth_avg = np.mean(lm_mouth_outer, axis=0)
    eye_to_mouth = mouth_avg - eye_avg

    # Compute rotation and scale
    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x)
    x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    y = np.flipud(x) * [-1, 1]
    c = eye_avg + eye_to_mouth * 0.1
    quad = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])
    qsize = np.hypot(*x) * 2

    # Crop and transform
    img = img_pil.convert('RGBA')
    shrink = int(np.floor(qsize / output_size * 0.5))
    if shrink > 1:
        rsize = (int(np.rint(float(img.size[0]) / shrink)),
                 int(np.rint(float(img.size[1]) / shrink)))
        img = img.resize(rsize, PILImageAlign.LANCZOS)
        quad /= shrink
        qsize /= shrink

    # Crop
    border = max(int(np.rint(qsize * 0.1)), 3)
    crop = (int(np.floor(min(quad[:,0]))), int(np.floor(min(quad[:,1]))),
            int(np.ceil(max(quad[:,0]))),  int(np.ceil(max(quad[:,1]))))
    crop = (max(crop[0] - border, 0),
            max(crop[1] - border, 0),
            min(crop[2] + border, img.size[0]),
            min(crop[3] + border, img.size[1]))
    if crop[2] - crop[0] < img.size[0] or crop[3] - crop[1] < img.size[1]:
        img = img.crop(crop)
        quad -= crop[:2]

    # Pad
    pad = (int(np.floor(min(quad[:,0]))), int(np.floor(min(quad[:,1]))),
           int(np.ceil(max(quad[:,0]))),  int(np.ceil(max(quad[:,1]))))
    pad = (max(-pad[0] + border, 0),
           max(-pad[1] + border, 0),
           max(pad[2] - img.size[0] + border, 0),
           max(pad[3] - img.size[1] + border, 0))
    if max(pad) > border - 4:
        pad = np.maximum(pad, int(np.rint(qsize * 0.3)))
        img = np.pad(np.float32(img),
                     ((pad[1], pad[3]), (pad[0], pad[2]), (0, 0)), 'reflect')
        h, w, _ = img.shape
        y, x, _ = np.ogrid[:h, :w, :1]
        mask = np.maximum(
            1.0 - np.minimum(np.float32(x) / pad[0],
                             np.float32(w-1-x) / pad[2]),
            1.0 - np.minimum(np.float32(y) / pad[1],
                             np.float32(h-1-y) / pad[3]))
        blur = qsize * 0.02
        img  += (scipy.ndimage.gaussian_filter(img, [blur, blur, 0]) - img) * np.clip(mask * 3.0 + 1.0, 0.0, 1.0)
        img  += (np.median(img, axis=(0,1)) - img) * np.clip(mask, 0.0, 1.0)
        img   = PILImageAlign.fromarray(np.uint8(np.clip(np.rint(img), 0, 255)), 'RGBA')
        quad += pad[:2]

    # Transform
    img = img.transform(
        (transform_size, transform_size),
        PILImageAlign.QUAD,
        (quad + 0.5).flatten(),
        PILImageAlign.BILINEAR
    )
    if output_size < transform_size:
        img = img.resize((output_size, output_size), PILImageAlign.LANCZOS)

    return img.convert('RGB')

# Import scipy for gaussian_filter used in alignment
import scipy.ndimage
print('[SAM] FFHQ alignment function ready.')

# %% Cell 9 — Load Pix2Pix model
import tensorflow as tf

gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# PIX2PIX_MODEL_PATH is set in Cell 1
if not os.path.isfile(PIX2PIX_MODEL_PATH):
    import glob
    found = glob.glob('/kaggle/input/**/*.keras', recursive=True)
    if found:
        print(f'[Pix2Pix] PIX2PIX_MODEL_PATH not found at: {PIX2PIX_MODEL_PATH}')
        print(f'[Pix2Pix] Found these .keras files in /kaggle/input:')
        for f in found:
            print(f'    {f}')
        print(f'[Pix2Pix] Update PIX2PIX_MODEL_PATH in Cell 1 to one of the paths above.')
        PIX2PIX_MODEL_PATH = found[0]
        print(f'[Pix2Pix] Auto-selected: {PIX2PIX_MODEL_PATH}')
    else:
        raise FileNotFoundError(
            f'Pix2Pix model not found at: {PIX2PIX_MODEL_PATH}\n'
            f'Please:\n'
            f'  1. Attach your Pix2Pix dataset in Notebook → Add Data\n'
            f'  2. Update PIX2PIX_MODEL_PATH in Cell 1 with the correct path'
        )

print(f'[Pix2Pix] Loading: {PIX2PIX_MODEL_PATH}')
pix2pix_generator = tf.keras.models.load_model(PIX2PIX_MODEL_PATH)
print(f'[Pix2Pix] Model loaded: {pix2pix_generator.input_shape} -> {pix2pix_generator.output_shape}')

# %% Cell 10 — Load ArcFace (buffalo_l — direct, no fine-tuned model needed)
#
# buffalo_l auto-downloads (~326MB) on first run and caches at:
#   ~/.insightface/models/buffalo_l/
#
# It provides a complete pipeline in one call:
#   SCRFD-10GF detection → 5-point landmark alignment
#   → 112×112 aligned chip → w600k_r50.onnx recognition
#   → face.normed_embedding  (512-d, L2-normalised, float32)
#
# Required Kaggle Secrets: SUPABASE_URL, SUPABASE_KEY

import logging, threading
import numpy as np
import cv2
import requests as http_requests
from supabase import create_client
from kaggle_secrets import UserSecretsClient
from insightface.app import FaceAnalysis
import shutil
import glob

# Thread lock — FaceAnalysis is not thread-safe
inference_lock = threading.Lock()

# ── Load both ArcFace models: original buffalo_l + fine-tuned ────────────────
#
# Strategy:
#   1. Download buffalo_l (auto-downloads on first run, cached at ~/.insightface)
#   2. Copy buffalo_l into two isolated dirs: buffalo_l_original / buffalo_l_finetuned
#   3. Install fine-tuned ONNX into the finetuned dir
#   4. Load each FaceAnalysis from its own dir — sessions never collide
#
buffalo_src = os.path.expanduser('~/.insightface/models/buffalo_l')

# ── Step 1: trigger auto-download of buffalo_l ────────────────────────────────
print('[ArcFace] Downloading/verifying buffalo_l (~326MB on first run)...')
_tmp_app = FaceAnalysis(
    name='buffalo_l',
    providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
)
_tmp_app.prepare(ctx_id=0, det_size=(640, 640))
del _tmp_app   # discard — we'll reload from separate dirs below
print('[ArcFace] buffalo_l download verified.')

# ── Step 2: locate the recognition ONNX ──────────────────────────────────────
_rec_onnx = os.path.join(buffalo_src, 'w600k_r50.onnx')
if not os.path.exists(_rec_onnx):
    _candidates = [f for f in glob.glob(os.path.join(buffalo_src, '*.onnx'))
                   if 'det' not in f.lower() and 'scrfd' not in f.lower()]
    if _candidates:
        _rec_onnx = _candidates[0]
    else:
        raise FileNotFoundError(f'Cannot find recognition ONNX in {buffalo_src}')

print(f'[ArcFace] Recognition ONNX: {_rec_onnx}')

# ── Step 3: create isolated model dirs so sessions never collide ──────────────
_orig_dir = os.path.expanduser('~/.insightface/models/buffalo_l_original')
_ft_dir   = os.path.expanduser('~/.insightface/models/buffalo_l_finetuned')

for _dst_dir in [_orig_dir, _ft_dir]:
    if not os.path.exists(_dst_dir):
        shutil.copytree(buffalo_src, _dst_dir)
        print(f'[ArcFace] Copied buffalo_l → {_dst_dir}')
    else:
        print(f'[ArcFace] Dir already exists: {_dst_dir}')

# Overwrite the recognition ONNX in the finetuned dir with our custom model
FINETUNED_ONNX_PATH = None
if ARCFACE_MODEL_PATH and os.path.isfile(ARCFACE_MODEL_PATH):
    FINETUNED_ONNX_PATH = ARCFACE_MODEL_PATH
    _ft_rec_onnx = os.path.join(_ft_dir, os.path.basename(_rec_onnx))
    shutil.copy(FINETUNED_ONNX_PATH, _ft_rec_onnx)
    print(f'[ArcFace] Fine-tuned ONNX installed → {_ft_rec_onnx}')
else:
    print('[ArcFace] No fine-tuned ONNX found — both models will use pretrained weights.')

# ── Step 4: load original model ───────────────────────────────────────────────
face_app_original = FaceAnalysis(
    name='buffalo_l_original',
    root=os.path.expanduser('~/.insightface'),
    providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
)
face_app_original.prepare(ctx_id=0, det_size=(640, 640))
print('[ArcFace] ✓ face_app_original loaded (pretrained buffalo_l).')

# ── Step 5: load fine-tuned model ─────────────────────────────────────────────
face_app = FaceAnalysis(
    name='buffalo_l_finetuned',
    root=os.path.expanduser('~/.insightface'),
    providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
)
face_app.prepare(ctx_id=0, det_size=(640, 640))
if FINETUNED_ONNX_PATH:
    print('[ArcFace] ✓ face_app loaded (fine-tuned model).')
else:
    print('[ArcFace] ✓ face_app loaded (pretrained — no fine-tuned ONNX provided).')

# ── extract_face_embedding ────────────────────────────────────────────────────

def extract_face_embedding(image_bgr: np.ndarray, model=None):
    """
    Detect face and return 512-d L2-normalised embedding.

    Args:
        image_bgr : BGR numpy array, any resolution
        model     : FaceAnalysis instance to use (defaults to fine-tuned face_app)
    Returns:
        np.ndarray shape (512,) float32, or None if no face detected
    """
    app_to_use = model if model is not None else face_app
    with inference_lock:
        faces = app_to_use.get(image_bgr)
        if not faces:
            return None
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        emb = face.normed_embedding
        return emb.astype(np.float32) if emb is not None else None

print('[ArcFace] extract_face_embedding() ready.')

# ── Separate in-memory embedding matrices for each model ─────────────────────
# embedding_matrix / candidate_metadata  → fine-tuned model
# embedding_matrix_orig / candidate_metadata_orig → original buffalo_l

# ── Load Supabase secrets ─────────────────────────────────────────────────────

_secrets = UserSecretsClient()
_supabase_url = _secrets.get_secret('SUPABASE_URL')
_supabase_key = _secrets.get_secret('SUPABASE_KEY')

if not _supabase_url or not _supabase_key:
    raise ValueError('Kaggle Secrets SUPABASE_URL and SUPABASE_KEY must be set.')

# Use service role key if available — bypasses RLS so the server can read/write all rows.
# Add SUPABASE_SERVICE_KEY in Notebook → Add-ons → Secrets (value: your service_role key
# from Supabase Dashboard → Project Settings → API → service_role)
_service_key = _secrets.get_secret('SUPABASE_SERVICE_KEY')
_client_key   = _service_key if _service_key else _supabase_key
if _service_key:
    print('[Supabase] Using service role key — RLS bypassed.')
else:
    print('[Supabase] ⚠ No SUPABASE_SERVICE_KEY found — using anon key. RLS may block reads.')

supabase_client = create_client(_supabase_url, _client_key)

# ── Load precomputed embeddings from DB (fast — no image fetching) ────────────
# Embeddings are stored in processed_images at report time — TWO columns:
#   face_embedding_original  → computed by original buffalo_l
#   face_embedding_finetuned → computed by fine-tuned model
# Server startup reads both columns from DB — no GPU work, no image downloads.

def load_embeddings_from_db():
    """
    Load BOTH precomputed embedding columns from processed_images.
    Returns:
        (matrix_orig, meta_orig, matrix_ft, meta_ft)
    Only loads rows where at least one embedding column is NOT NULL.
    """
    print('[ArcFace] Loading precomputed embeddings from Supabase...')
    response = supabase_client.table('processed_images') \
        .select('id, missing_person_id, processed_image_url, face_embedding_original, face_embedding_finetuned') \
        .execute()

    orig_emb_list, orig_meta_list = [], []
    ft_emb_list,   ft_meta_list   = [], []

    for row in response.data:
        rid  = row['id']
        mpid = row['missing_person_id']
        url  = row.get('processed_image_url', '')

        # Original embedding
        emb_o = row.get('face_embedding_original')
        if emb_o:
            try:
                arr = np.array(emb_o, dtype=np.float32)
                if arr.shape == (512,):
                    orig_emb_list.append(arr)
                    orig_meta_list.append({'id': rid, 'missing_person_id': mpid, 'photo_url': url})
            except Exception as e:
                logging.warning(f'[orig] Skipping {rid}: {e}')

        # Fine-tuned embedding
        emb_f = row.get('face_embedding_finetuned')
        if emb_f:
            try:
                arr = np.array(emb_f, dtype=np.float32)
                if arr.shape == (512,):
                    ft_emb_list.append(arr)
                    ft_meta_list.append({'id': rid, 'missing_person_id': mpid, 'photo_url': url})
            except Exception as e:
                logging.warning(f'[ft] Skipping {rid}: {e}')

    def to_matrix(lst):
        return np.stack(lst, axis=0).astype(np.float32) if lst else np.empty((0, 512), dtype=np.float32)

    print(f'[ArcFace] Loaded {len(orig_meta_list)} original embeddings, {len(ft_meta_list)} finetuned embeddings from DB.')
    return to_matrix(orig_emb_list), orig_meta_list, to_matrix(ft_emb_list), ft_meta_list

# Load on startup — both models, both matrices, all from DB (fast)
embedding_matrix_orig, candidate_metadata_orig, embedding_matrix, candidate_metadata = load_embeddings_from_db()

# Log how many completed records are missing one or both embeddings
_all_completed = supabase_client.table('processed_images') \
    .select('id', count='exact') \
    .eq('processing_status', 'completed') \
    .execute()
_total_completed = _all_completed.count or 0
_missing_orig = _total_completed - len(candidate_metadata_orig)
_missing_ft   = _total_completed - len(candidate_metadata)
if _missing_orig > 0 or _missing_ft > 0:
    print(f'[ArcFace] ⚠  {_missing_orig} record(s) missing original embedding, {_missing_ft} missing finetuned.')
    print(f'[ArcFace]    Call POST /backfill_embeddings to compute them now.')

# %% Cell 10b — Backfill embeddings for pre-existing records (run once)
# Computes BOTH original and finetuned embeddings for any completed
# processed_images rows that are missing either column.
# Safe to run multiple times — skips rows that already have both.

_backfill_resp = supabase_client.table('processed_images') \
    .select('id, missing_person_id, processed_image_url, face_embedding_original, face_embedding_finetuned') \
    .execute()

# Only process rows that have a URL and are missing at least one embedding
_backfill_rows = [
    r for r in _backfill_resp.data
    if r.get('processed_image_url')
    and (not r.get('face_embedding_original') or not r.get('face_embedding_finetuned'))
]
print(f'[Backfill] Records needing embeddings: {len(_backfill_rows)}')

if len(_backfill_rows) == 0:
    print('[Backfill] Nothing to do — all records already have both embeddings.')
else:
    _b_processed, _b_failed, _b_skipped = 0, 0, 0

    for _row in _backfill_rows:
        _rid = _row['id']
        _url = _row.get('processed_image_url')

        if not _url:
            print(f'  [skip] {_rid[:8]}... — no processed_image_url')
            _b_skipped += 1
            continue

        try:
            _img_resp = http_requests.get(_url, timeout=15)
            _img_resp.raise_for_status()
            _img_arr = np.frombuffer(_img_resp.content, dtype=np.uint8)
            _img_bgr = cv2.imdecode(_img_arr, cv2.IMREAD_COLOR)

            if _img_bgr is None:
                print(f'  [skip] {_rid[:8]}... — image decode failed')
                _b_skipped += 1
                continue

            _update = {}

            if not _row.get('face_embedding_original'):
                _emb_o = extract_face_embedding(_img_bgr, model=face_app_original)
                if _emb_o is not None:
                    _update['face_embedding_original'] = _emb_o.tolist()

            if not _row.get('face_embedding_finetuned'):
                _emb_f = extract_face_embedding(_img_bgr, model=face_app)
                if _emb_f is not None:
                    _update['face_embedding_finetuned'] = _emb_f.tolist()

            if not _update:
                print(f'  [skip] {_rid[:8]}... — no face detected')
                _b_skipped += 1
                continue

            supabase_client.table('processed_images') \
                .update(_update) \
                .eq('id', _rid) \
                .execute()

            # Add to in-memory matrices
            with inference_lock:
                if 'face_embedding_original' in _update:
                    _arr_o = np.array(_update['face_embedding_original'], dtype=np.float32)
                    embedding_matrix_orig = _arr_o.reshape(1, 512) if embedding_matrix_orig.shape[0] == 0 \
                        else np.vstack([embedding_matrix_orig, _arr_o.reshape(1, 512)])
                    candidate_metadata_orig.append({
                        'id': _rid, 'missing_person_id': _row['missing_person_id'], 'photo_url': _url
                    })
                if 'face_embedding_finetuned' in _update:
                    _arr_f = np.array(_update['face_embedding_finetuned'], dtype=np.float32)
                    embedding_matrix = _arr_f.reshape(1, 512) if embedding_matrix.shape[0] == 0 \
                        else np.vstack([embedding_matrix, _arr_f.reshape(1, 512)])
                    candidate_metadata.append({
                        'id': _rid, 'missing_person_id': _row['missing_person_id'], 'photo_url': _url
                    })

            _b_processed += 1
            print(f'  [ok]   {_rid[:8]}... ({_b_processed}/{len(_backfill_rows)})')

        except Exception as _e:
            print(f'  [fail] {_rid[:8]}... — {_e}')
            _b_failed += 1

    print(f'\n[Backfill] Done. processed={_b_processed} skipped={_b_skipped} failed={_b_failed}')
    print(f'  Original embeddings in memory : {len(candidate_metadata_orig)}')
    print(f'  Finetuned embeddings in memory: {len(candidate_metadata)}')

# %% Cell 11 — Flask server with all endpoints
import io, base64, traceback, threading, time
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image as PILImage
import numpy as np

app = Flask(__name__)
CORS(app)

# ── /health ───────────────────────────────────────────────────────────────────
@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'models': {
            'gfpgan':   'loaded',
            'sam':      'loaded',
            'pix2pix':  'loaded',
            'arcface':  'loaded',
        },
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'cuda':   torch.cuda.is_available(),
    })

# ── /model_info ───────────────────────────────────────────────────────────────
@app.route('/model_info', methods=['GET'])
def model_info():
    return jsonify({
        'gfpgan': {
            'name':        'GFPGANv1.4',
            'task':        'Blind face restoration',
            'input':       'Blurry / CCTV face image',
            'output':      'Enhanced clear face image',
            'upscale':     2,
            'weight_range': '0.0 (full restore) to 1.0 (original)',
        },
        'sam': {
            'name':        'SAM (Style-based Age Manipulation)',
            'task':        'Age progression / regression',
            'input':       'Face image + target age (0-100)',
            'output':      'Age-transformed face (1024x1024)',
            'checkpoint':  'sam_ffhq_aging.pt',
        },
        'pix2pix': {
            'name':        'Pix2Pix Generator',
            'task':        'Sketch to realistic face',
            'input':       'Face sketch / drawing (256x256)',
            'output':      'Realistic face photo (256x256)',
            'model_file':  PIX2PIX_MODEL_PATH.split('/')[-1],
        },
        'arcface': {
            'name':               'ArcFace (IR-SE50 finetuned)',
            'task':               'Face recognition / matching',
            'input':              'Query image (multipart photo field)',
            'output':             'Top 5 matches with L2 distance scores',
            'candidates_indexed': len(candidate_metadata),
            'note':               'Embeddings precomputed and stored in DB — server restart safe',
        },
    })

# ── /gfp_restore ──────────────────────────────────────────────────────────────
@app.route('/gfp_restore', methods=['POST'])
def gfp_restore():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided. Send image as multipart file.'}), 400

        weight = float(request.form.get('weight', 0.0))
        image_bytes = request.files['file'].read()

        # Decode image
        nparr = np.frombuffer(image_bytes, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return jsonify({'error': 'Could not decode image.'}), 400

        # Run GFPGAN
        _, _, restored = gfpgan_restorer.enhance(
            img_bgr,
            has_aligned=False,
            only_center_face=False,
            paste_back=True,
            weight=weight,
        )
        if restored is None:
            return jsonify({'error': 'No face detected in image.'}), 422

        # Encode result
        _, buf = cv2.imencode('.jpg', restored, [cv2.IMWRITE_JPEG_QUALITY, 95])
        encoded = base64.b64encode(buf.tobytes()).decode('utf-8')

        return jsonify({'status': 'ok', 'image': encoded, 'format': 'jpg'})

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

# ── /sam_transform ────────────────────────────────────────────────────────────
@app.route('/sam_transform', methods=['POST'])
def sam_transform():
    try:
        data = request.get_json(force=True)
        if 'image_b64' not in data:
            return jsonify({'error': 'Missing image_b64'}), 400
        if 'target_age' not in data:
            return jsonify({'error': 'Missing target_age'}), 400

        target_age = int(data['target_age'])
        if not (0 <= target_age <= 100):
            return jsonify({'error': 'target_age must be between 0 and 100'}), 400

        # Decode input image
        img = PILImage.open(io.BytesIO(base64.b64decode(data['image_b64']))).convert('RGB')

        # Step 1: FFHQ alignment — align face to match SAM training distribution
        try:
            aligned_img = align_face_ffhq(img, dlib_predictor, output_size=1024)
            print(f'[SAM] Aligned image size: {aligned_img.size}')
        except Exception as align_err:
            print(f'[SAM] Alignment failed ({align_err}), using original image.')
            aligned_img = img

        # Step 2: Run SAM age transformation on aligned image
        result = sam_model.transform(aligned_img, target_age=target_age)

        buf = io.BytesIO()
        result.save(buf, format='JPEG', quality=95)
        encoded = base64.b64encode(buf.getvalue()).decode('utf-8')

        return jsonify({'status': 'ok', 'result_b64': encoded, 'target_age': target_age})

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

# ── /pix_generate ─────────────────────────────────────────────────────────────
@app.route('/pix_generate', methods=['POST'])
def pix_generate():
    try:
        if 'file' in request.files:
            image_bytes = request.files['file'].read()
        elif request.json and 'image' in request.json:
            image_bytes = base64.b64decode(request.json['image'])
        else:
            return jsonify({'error': 'No image provided. Send file (multipart) or image (base64 JSON).'}), 400

        # Preprocess
        img = PILImage.open(io.BytesIO(image_bytes)).convert('RGB').resize((256, 256))
        arr = (np.array(img, dtype=np.float32) / 127.5) - 1.0
        tensor = tf.expand_dims(arr, axis=0)

        # Run inference
        device = '/GPU:0' if gpus else '/CPU:0'
        with tf.device(device):
            generated = pix2pix_generator(tensor, training=False)

        # Postprocess
        output = np.clip((generated[0].numpy() + 1.0) * 127.5, 0, 255).astype(np.uint8)
        pil_out = PILImage.fromarray(output)
        buf = io.BytesIO()
        pil_out.save(buf, format='PNG')
        encoded = base64.b64encode(buf.getvalue()).decode('utf-8')

        return jsonify({'status': 'ok', 'image': encoded, 'format': 'png'})

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

# ── /store_embedding ──────────────────────────────────────────────────────────
# Called by ReportMissing.tsx after the processed image is uploaded to Supabase.
# Downloads the processed image, computes BOTH embeddings (original + finetuned),
# stores them in processed_images, and adds to both in-memory matrices.
#
# POST body (JSON): { "processed_image_id": "<uuid>", "processed_image_url": "<url>", "missing_person_id": "<uuid>" }

@app.route('/store_embedding', methods=['POST'])
def store_embedding():
    global embedding_matrix, candidate_metadata, embedding_matrix_orig, candidate_metadata_orig
    try:
        data = request.get_json(force=True)
        pid  = data.get('processed_image_id')
        url  = data.get('processed_image_url')
        missing_person_id = data.get('missing_person_id')

        if not pid or not url or not missing_person_id:
            return jsonify({'error': 'processed_image_id, processed_image_url and missing_person_id are required'}), 400

        def download_and_decode(image_url):
            img_resp = http_requests.get(image_url, timeout=15)
            img_resp.raise_for_status()
            img_arr = np.frombuffer(img_resp.content, dtype=np.uint8)
            return cv2.imdecode(img_arr, cv2.IMREAD_COLOR)

        # Try processed image first, fall back to original if no face detected
        img_bgr = download_and_decode(url)
        if img_bgr is None:
            return jsonify({'error': 'Could not decode image from URL'}), 400

        # Check if face is detectable — if not, try original_image_url from DB
        test_emb = extract_face_embedding(img_bgr, model=face_app_original)
        if test_emb is None:
            print(f'[store_embedding] No face in processed image, trying original...')
            db_row = supabase_client.table('processed_images') \
                .select('original_image_url') \
                .eq('id', pid) \
                .single() \
                .execute()
            original_url = db_row.data.get('original_image_url') if db_row.data else None
            if original_url and original_url != url:
                fallback_bgr = download_and_decode(original_url)
                if fallback_bgr is not None:
                    img_bgr = fallback_bgr
                    print(f'[store_embedding] Using original image as fallback.')
                else:
                    return jsonify({'error': 'No face detected in processed or original image'}), 422
            else:
                return jsonify({'error': 'No face detected in the processed image'}), 422

        # Compute BOTH embeddings from whichever image had a detectable face
        emb_orig = extract_face_embedding(img_bgr, model=face_app_original)
        emb_ft   = extract_face_embedding(img_bgr, model=face_app)

        if emb_orig is None and emb_ft is None:
            return jsonify({'error': 'No face detected in any available image'}), 422

        # Store both in Supabase
        update_payload = {}
        if emb_orig is not None:
            update_payload['face_embedding_original']  = emb_orig.tolist()
        if emb_ft is not None:
            update_payload['face_embedding_finetuned'] = emb_ft.tolist()

        supabase_client.table('processed_images') \
            .update(update_payload) \
            .eq('id', pid) \
            .execute()

        # Add to both in-memory matrices immediately
        meta_entry = {'id': pid, 'missing_person_id': missing_person_id, 'photo_url': url}
        with inference_lock:
            if emb_orig is not None:
                embedding_matrix_orig = emb_orig.reshape(1, 512) if embedding_matrix_orig.shape[0] == 0 \
                    else np.vstack([embedding_matrix_orig, emb_orig.reshape(1, 512)])
                candidate_metadata_orig.append(meta_entry.copy())

            if emb_ft is not None:
                embedding_matrix = emb_ft.reshape(1, 512) if embedding_matrix.shape[0] == 0 \
                    else np.vstack([embedding_matrix, emb_ft.reshape(1, 512)])
                candidate_metadata.append(meta_entry.copy())

        print(f'[store_embedding] Stored for {pid}. orig={len(candidate_metadata_orig)} ft={len(candidate_metadata)}')
        return jsonify({
            'status':             'ok',
            'processed_image_id': pid,
            'total_candidates':   len(candidate_metadata),
        }), 200

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


# ── /backfill_embeddings ──────────────────────────────────────────────────────
# Computes BOTH embeddings for any completed records missing either column.
# POST (no body required)

@app.route('/backfill_embeddings', methods=['POST'])
def backfill_embeddings():
    global embedding_matrix, candidate_metadata, embedding_matrix_orig, candidate_metadata_orig
    try:
        response = supabase_client.table('processed_images') \
            .select('id, missing_person_id, original_image_url, processed_image_url, face_embedding_original, face_embedding_finetuned') \
            .execute()

        # Process any row that has a usable image URL and is missing at least one embedding
        rows = [r for r in response.data
                if r.get('processed_image_url')
                and (not r.get('face_embedding_original') or not r.get('face_embedding_finetuned'))]
        print(f'[backfill] Found {len(rows)} records needing embeddings.')

        processed, failed, skipped = 0, 0, 0

        for row in rows:
            rid = row['id']
            url = row.get('processed_image_url')
            if not url:
                skipped += 1
                continue
            try:
                img_resp = http_requests.get(url, timeout=15)
                img_resp.raise_for_status()
                img_arr = np.frombuffer(img_resp.content, dtype=np.uint8)
                img_bgr = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
                if img_bgr is None:
                    skipped += 1
                    continue

                # If no face in processed image, try original_image_url
                if extract_face_embedding(img_bgr, model=face_app_original) is None:
                    orig_url = row.get('original_image_url') or row.get('processed_image_url')
                    if orig_url and orig_url != url:
                        fallback = cv2.imdecode(
                            np.frombuffer(http_requests.get(orig_url, timeout=15).content, np.uint8),
                            cv2.IMREAD_COLOR
                        )
                        if fallback is not None:
                            img_bgr = fallback
                            print(f'  [fallback] {rid[:8]}... using original image')

                update_payload = {}
                meta_entry = {'id': rid, 'missing_person_id': row['missing_person_id'], 'photo_url': url}

                if not row.get('face_embedding_original'):
                    emb_o = extract_face_embedding(img_bgr, model=face_app_original)
                    if emb_o is not None:
                        update_payload['face_embedding_original'] = emb_o.tolist()

                if not row.get('face_embedding_finetuned'):
                    emb_f = extract_face_embedding(img_bgr, model=face_app)
                    if emb_f is not None:
                        update_payload['face_embedding_finetuned'] = emb_f.tolist()

                if not update_payload:
                    skipped += 1
                    continue

                supabase_client.table('processed_images') \
                    .update(update_payload) \
                    .eq('id', rid) \
                    .execute()

                with inference_lock:
                    if 'face_embedding_original' in update_payload:
                        arr = np.array(update_payload['face_embedding_original'], dtype=np.float32)
                        embedding_matrix_orig = arr.reshape(1, 512) if embedding_matrix_orig.shape[0] == 0 \
                            else np.vstack([embedding_matrix_orig, arr.reshape(1, 512)])
                        candidate_metadata_orig.append(meta_entry.copy())
                    if 'face_embedding_finetuned' in update_payload:
                        arr = np.array(update_payload['face_embedding_finetuned'], dtype=np.float32)
                        embedding_matrix = arr.reshape(1, 512) if embedding_matrix.shape[0] == 0 \
                            else np.vstack([embedding_matrix, arr.reshape(1, 512)])
                        candidate_metadata.append(meta_entry.copy())

                processed += 1
                print(f'[backfill] ✓ {rid} ({processed}/{len(rows)})')

            except Exception as e:
                logging.warning(f'[backfill] Failed {rid}: {e}')
                failed += 1

        print(f'[backfill] Done. processed={processed} failed={failed} skipped={skipped}')
        return jsonify({
            'status':    'ok',
            'processed': processed,
            'failed':    failed,
            'skipped':   skipped,
            'total_orig': len(candidate_metadata_orig),
            'total_ft':   len(candidate_metadata),
        }), 200

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


# ── /debug_embeddings ─────────────────────────────────────────────────────────
# GET — shows what's in DB vs what's loaded in memory, for each row.

@app.route('/debug_embeddings', methods=['GET'])
def debug_embeddings():
    try:
        resp = supabase_client.table('processed_images') \
            .select('id, missing_person_id, processing_status, processed_image_url, face_embedding_original, face_embedding_finetuned') \
            .execute()

        rows = []
        for r in resp.data:
            rows.append({
                'id':               r['id'],
                'status':           r.get('processing_status'),
                'has_url':          bool(r.get('processed_image_url')),
                'has_orig_in_db':   bool(r.get('face_embedding_original')),
                'has_ft_in_db':     bool(r.get('face_embedding_finetuned')),
            })

        return jsonify({
            'db_rows':          rows,
            'db_total':         len(rows),
            'memory_orig':      len(candidate_metadata_orig),
            'memory_ft':        len(candidate_metadata),
            'matrix_orig_shape': list(embedding_matrix_orig.shape),
            'matrix_ft_shape':   list(embedding_matrix.shape),
        }), 200
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


# ── /search ───────────────────────────────────────────────────────────────────
# Accepts: multipart POST with field "photo" (image file)
# Returns: top-5 matches by L2 distance (lower = more similar)
# Reads embeddings from in-memory matrix (loaded from DB at startup,
# updated live by /store_embedding — no server restart needed).

@app.route('/search', methods=['POST'])
def search():
    try:
        if 'photo' not in request.files:
            return jsonify({'error': 'Missing required field: photo'}), 400

        if embedding_matrix is None or embedding_matrix.shape[0] == 0:
            return jsonify({'error': 'No embeddings available. Submit missing person reports first.'}), 503

        # Decode query image
        file_bytes = request.files['photo'].read()
        img_arr    = np.frombuffer(file_bytes, np.uint8)
        image_bgr  = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
        if image_bgr is None:
            return jsonify({'error': 'Could not decode uploaded image.'}), 400

        # Extract embedding from query image
        query_emb = extract_face_embedding(image_bgr)
        if query_emb is None:
            return jsonify({'error': 'No face detected in the submitted photo.'}), 422

        # Compute L2 squared distances against all precomputed embeddings
        with inference_lock:
            mat  = embedding_matrix.copy()
            meta = list(candidate_metadata)

        distances  = np.sum((mat - query_emb) ** 2, axis=1)
        top_k      = min(5, len(distances))
        top_indices = np.argsort(distances)[:top_k]

        results = []
        for idx in top_indices:
            m    = meta[idx]
            dist = float(distances[idx])
            dist = round(dist, 4) if np.isfinite(dist) else None
            results.append({
                'id':                m['id'],
                'missing_person_id': m['missing_person_id'],
                'distance':          dist,
                'photo_url':         m['photo_url'],
            })

        return jsonify({'results': results, 'candidates_searched': len(meta)}), 200

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


# ── /search_compare ───────────────────────────────────────────────────────────
# Returns top-5 results from BOTH the original buffalo_l AND the fine-tuned
# model side-by-side so the UI can show a comparison.
#
# Accepts: multipart POST with field "photo" (image file)
# Returns:
#   {
#     "original":  [ {id, missing_person_id, distance, accuracy, photo_url}, ... ],
#     "finetuned": [ {id, missing_person_id, distance, accuracy, photo_url}, ... ],
#     "candidates_searched": N
#   }

@app.route('/search_compare', methods=['POST'])
def search_compare():
    try:
        if 'photo' not in request.files:
            return jsonify({'error': 'Missing required field: photo'}), 400

        file_bytes = request.files['photo'].read()
        img_arr    = np.frombuffer(file_bytes, np.uint8)
        image_bgr  = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
        if image_bgr is None:
            return jsonify({'error': 'Could not decode uploaded image.'}), 400

        def top5(matrix, meta, model, label=''):
            """Run query against a given embedding matrix and return top-5."""
            if matrix is None or matrix.shape[0] == 0:
                print(f'[search_compare] {label} matrix is empty — no candidates loaded. '
                      f'Run POST /backfill_embeddings to populate.')
                return []
            query_emb = extract_face_embedding(image_bgr, model=model)
            if query_emb is None:
                print(f'[search_compare] {label} — no face detected in query image.')
                return []
            distances  = np.sum((matrix - query_emb) ** 2, axis=1)
            top_k      = min(5, len(distances))
            top_indices = np.argsort(distances)[:top_k]

            top_dists = [float(distances[i]) for i in top_indices]
            min_d = min(top_dists)
            max_d = max(top_dists)
            print(f'[search_compare] {label} raw distances: {[round(d,4) for d in top_dists]}')

            out = []
            for rank, idx in enumerate(top_indices):
                m    = meta[idx]
                dist = round(float(distances[idx]), 4)

                # Cosine similarity from L2² on unit vectors:
                # L2²(a,b) = 2 - 2*cos(a,b)  →  cos = 1 - dist/2
                # Map cosine similarity [-1,1] → probability [0,100]
                cosine_sim = 1 - dist / 2          # range [-1, 1]
                accuracy   = round(max(0.0, min(100.0, (cosine_sim + 1) / 2 * 100)), 1)

                out.append({
                    'id':                m['id'],
                    'missing_person_id': m['missing_person_id'],
                    'distance':          dist,
                    'accuracy':          accuracy,
                    'photo_url':         m['photo_url'],
                })
            print(f'[search_compare] {label} top-1 dist={out[0]["distance"]} accuracy={out[0]["accuracy"]}%')
            return out

        with inference_lock:
            mat_ft   = embedding_matrix.copy()
            meta_ft  = list(candidate_metadata)
            mat_orig = embedding_matrix_orig.copy()
            meta_orig = list(candidate_metadata_orig)

        results_original  = top5(mat_orig,  meta_orig,  face_app_original, 'original')
        results_finetuned = top5(mat_ft,    meta_ft,    face_app,           'finetuned')

        return jsonify({
            'original':           results_original,
            'finetuned':          results_finetuned,
            'candidates_searched': len(meta_ft),
        }), 200

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

# %% Cell 12 — Start Flask + ngrok tunnel
from pyngrok import ngrok, conf

# Start Flask in background thread
flask_thread = threading.Thread(
    target=lambda: app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False),
    daemon=True
)
flask_thread.start()
time.sleep(3)
print('Flask server started on port 5000.')

# Start ngrok tunnel — reuse secrets already loaded in Cell 10
conf.get_default().auth_token = _secrets.get_secret('NGROK_TOKEN')
tunnel = ngrok.connect(5000, 'http')
PUBLIC_URL = tunnel.public_url

print('\n' + '='*65)
print('  BringHome AI — Combined Model Server is LIVE!')
print('='*65)
print(f'  Public URL : {PUBLIC_URL}')
print('='*65)
print(f'  GET  {PUBLIC_URL}/health')
print(f'  GET  {PUBLIC_URL}/model_info')
print(f'  POST {PUBLIC_URL}/gfp_restore      (GFPGAN)')
print(f'  POST {PUBLIC_URL}/sam_transform     (SAM)')
print(f'  POST {PUBLIC_URL}/pix_generate      (Pix2Pix)')
print(f'  POST {PUBLIC_URL}/search            (ArcFace — WanderingAI)')
print(f'  POST {PUBLIC_URL}/search_compare    (ArcFace — original vs finetuned)')
print('='*65)
print(f'\n  Paste this into ngrok_urls.py:')
print(f'  KAGGLE_SERVER_URL = "{PUBLIC_URL}"')
print('='*65)

# %% Cell 13 — Keep alive
print('Server running. Keeping notebook alive...')
while True:
    time.sleep(60)
    print(f'[alive] {time.strftime("%H:%M:%S")} — {PUBLIC_URL}')
