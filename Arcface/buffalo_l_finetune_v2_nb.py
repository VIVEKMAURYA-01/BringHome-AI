# This file is the source for buffalo_l_finetune_v2.ipynb
# Structured as cells separated by # %% markers
# Upload this as a Kaggle Notebook and run on GPU T4 x2
#
# Dataset structure:
#   ArcDataset/
#     GFPGAN_input/    face (1).png  ... face (318).png   ← Blur (degraded)
#     GFPGAN_output/   face (1).jpg  ... face (318).jpg   ← Unblurred (GFPGAN restored)
#     Pix2Pix_input/   face (1).jpg  ... face (318).jpg   ← Sketch
#     Pix2Pix_output/  face (1).jpg  ... face (318).jpg   ← SketchToPortrait (Pix2Pix)
#     SAM_input/       face (1).jpg  ... face (318).jpg   ← Normal (original photo)
#     SAM_output/      face (1).jpg  ... face (318).jpg   ← Aged (SAM transformed)
#
# face (N) is the SAME person across ALL 6 folders → 6 images per identity.
# Model learns: Blur + Unblurred + Sketch + SketchToPortrait + Normal + Aged
#               of face(N) = same person identity.
#
# 318 identities × 6 images = 1908 total images.

# %% [markdown]
# # BringHome AI — ArcFace Fine-tuning v2
# Fine-tunes buffalo_l on 6-variant face dataset (318 identities × 6 types).
# Learns cross-domain identity: blur↔restored, sketch↔portrait, normal↔aged.

# %% Cell 1 — Install + Configuration
!pip install -q insightface onnxruntime-gpu onnx onnxscript torch torchvision pillow tqdm scikit-learn matplotlib seaborn

import os, re as _re

# =============================================================================
# ── CONFIGURE THESE ───────────────────────────────────────────────────────────
# =============================================================================

# Root path after attaching via Notebook → Add Data
# Must contain 6 subfolders: GFPGAN_input, GFPGAN_output, pix_in, pix_out, sam_in, sam_out
DATASET_ROOT = "    "

# Training hyperparameters
BATCH_SIZE   = 32
EPOCHS       = 200
LR           = 0.01
LR_STEPS     = [50, 90, 125]    # epochs where LR drops ×0.1
WEIGHT_DECAY = 5e-4
ARCFACE_S    = 64.0
ARCFACE_M    = 0.5
NUM_WORKERS  = 4
VAL_SPLIT    = 0.15            # 15% identities held out for validation

OUTPUT_PATH      = "   "
ONNX_OUTPUT_PATH = "   "
CHARTS_DIR       = "    "

# 6 source folders with human-readable labels
SOURCE_FOLDERS = {
    'GFPGAN_input' : 'Blur',
    'GFPGAN_output': 'Unblurred',
    'Pix2Pix_input' : 'Sketch',
    'Pix2Pix_output': 'SketchToPortrait',
    'SAM_input' : 'Normal',
    'SAM_output': 'Aged',
}
# Grouped by model pipeline for charts
PIPELINE_GROUPS = {
    'GFPGAN' : ['GFPGAN_input',  'GFPGAN_output'],
    'Pix2Pix': ['Pix2Pix_input',  'Pix2Pix_output'],
    'SAM'    : ['SAM_input',  'SAM_output'],
}
FOLDER_COLORS = {
    'GFPGAN_input' : '#A8C4E0', 'GFPGAN_output': '#2171B5',
    'Pix2Pix_input' : '#A8DDB5', 'Pix2Pix_output': '#238B45',
    'SAM_input' : '#FCAE91', 'SAM_output': '#CB181D',
}
# =============================================================================

os.makedirs(CHARTS_DIR, exist_ok=True)

# Validate all 6 folders exist
for folder in SOURCE_FOLDERS:
    p = os.path.join(DATASET_ROOT, folder)
    if not os.path.isdir(p):
        raise FileNotFoundError(f"Missing folder: {p}")

# Discover face IDs and image counts per folder
folder_stats   = {}   # folder → {identities, total_images, img_counts}
folder_face_map = {}  # folder → {face_id: filepath}
shared_face_ids = None

for folder in SOURCE_FOLDERS:
    folder_dir = os.path.join(DATASET_ROOT, folder)
    files = [f for f in os.listdir(folder_dir)
             if os.path.isfile(os.path.join(folder_dir, f))
             and f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    face_map = {}
    for fname in files:
        m = _re.search(r'face\s*\((\d+)\)', fname, _re.IGNORECASE)
        if m:
            fid = int(m.group(1))
            face_map[fid] = os.path.join(folder_dir, fname)

    folder_face_map[folder] = face_map
    folder_stats[folder] = {
        'identities'  : len(face_map),
        'total_images': len(face_map),
    }
    fids = set(face_map.keys())
    shared_face_ids = fids if shared_face_ids is None else shared_face_ids & fids

shared_face_ids = sorted(shared_face_ids)   # e.g. [1, 2, 3, ..., 318]

print('=' * 65)
print('  DATASET OVERVIEW')
print('=' * 65)
for folder, label in SOURCE_FOLDERS.items():
    n = folder_stats[folder]['identities']
    print(f'  {folder:<12} [{label:<18}] : {n} images')
print(f'\n  Shared identities (face N present in all 6): {len(shared_face_ids)}')
print(f'  Images per identity : 6  (one per folder)')
print(f'  Total usable images : {len(shared_face_ids) * 6}')
print(f'\n  Config: batch={BATCH_SIZE}  epochs={EPOCHS}  lr={LR}  s/m={ARCFACE_S}/{ARCFACE_M}')
print('=' * 65)

# %% Cell 2 — Chart 1: Dataset structure — images per folder + pipeline grouping
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── Global chart style — light theme, white background with grey hints ────────
plt.rcParams.update({
    'figure.facecolor'    : '#d9d9d9',   # white background
    'axes.facecolor'      : '#f5f5f5',   # very light grey axes area
    'axes.edgecolor'      : '#aaaaaa',   # medium grey axis border
    'axes.labelcolor'     : '#222222',   # near-black labels
    'axes.titlecolor'     : '#111111',   # near-black title
    'axes.titlesize'      : 15,
    'axes.labelsize'      : 13,
    'axes.grid'           : True,
    'grid.color'          : '#cccccc',   # soft grey grid
    'grid.linewidth'      : 0.8,
    'xtick.color'         : '#444444',
    'ytick.color'         : '#444444',
    'xtick.labelsize'     : 11,
    'ytick.labelsize'     : 11,
    'legend.facecolor'    : '#ffffff',   # white legend box
    'legend.edgecolor'    : '#bbbbbb',   # grey legend border
    'legend.labelcolor'   : '#222222',
    'legend.fontsize'     : 11,
    'legend.title_fontsize': 12,
    'text.color'          : '#222222',
    'figure.titlesize'    : 16,
    'figure.titleweight'  : 'bold',
    'lines.linewidth'     : 2.2,
    'lines.markersize'    : 7,
    'font.size'           : 12,
    'savefig.facecolor'   : '#ffffff',
    'savefig.edgecolor'   : '#aaaaaa',
})

# Folder color palette — muted, print-safe, light-theme friendly
FOLDER_COLORS = {
    'GFPGAN_input'  : '#4C8EE8',   # medium blue
    'GFPGAN_output' : '#1A5FB4',   # deep blue
    'Pix2Pix_input' : '#33A65C',   # medium green
    'Pix2Pix_output': '#1D6B36',   # deep green
    'SAM_input'     : '#E8603C',   # medium orange-red
    'SAM_output'    : '#C0392B',   # deep red
}
# Pipeline group colors
PIPE_COLORS = {
    'GFPGAN' : '#4C8EE8',
    'Pix2Pix': '#33A65C',
    'SAM'    : '#E8603C',
}
# Line colors for training curves (distinguishable on white background)
LINE_COLORS = ['#1A5FB4','#C0392B','#1D6B36','#7B4FBF','#D07A20','#17809A']


fig, axes = plt.subplots(1, 3, figsize=(17, 5))
fig.suptitle('Dataset Structure — 318 Identities × 6 Image Types', fontsize=14, fontweight='bold')

folders = list(SOURCE_FOLDERS.keys())
labels  = [SOURCE_FOLDERS[f] for f in folders]
counts  = [folder_stats[f]['identities'] for f in folders]
colors  = [FOLDER_COLORS[f] for f in folders]

# Bar: images per folder
ax = axes[0]
bars = ax.bar(labels, counts, color=colors, edgecolor='#aaaaaa', width=0.6)
ax.set_title('Images per Folder (= Identities per Type)')
ax.set_ylabel('Count'); ax.set_xticklabels(labels, rotation=30, ha='right')
for bar, val in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            str(val), ha='center', va='bottom', fontweight='bold')

# Bar: images per pipeline group
ax = axes[1]
grp_names  = list(PIPELINE_GROUPS.keys())
grp_counts = [sum(folder_stats[f]['identities'] for f in flist)
              for flist in PIPELINE_GROUPS.values()]
grp_colors = ['#1A5FB4', '#1D6B36', '#C0392B']
bars2 = ax.bar(grp_names, grp_counts, color=grp_colors, edgecolor='#aaaaaa', width=0.5)
ax.set_title('Total Images per Pipeline\n(input + output combined)')
ax.set_ylabel('Count')
for bar, val in zip(bars2, grp_counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            str(val), ha='center', va='bottom', fontweight='bold')

# Pie: proportion by folder type
ax = axes[2]
ax.pie(counts, labels=labels, colors=colors, autopct='%1.1f%%',
       startangle=90, textprops={'fontsize': 9})
ax.set_title('Image Type Proportion\n(each = 16.7% since 6 balanced types)')

fig.tight_layout()
plt.savefig(f'{CHARTS_DIR}/01_dataset_structure.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'[Chart 1] Saved → {CHARTS_DIR}/01_dataset_structure.png')

# ── Data table for Chart 1
print('\n[Chart 1] DATA TABLE — Dataset Structure')
print(f'  {"Folder":<18} {"Label":<22} {"Images":>8}  {"% of Total":>10}')
print('  ' + '-'*62)
total_all = sum(folder_stats[f]['identities'] for f in SOURCE_FOLDERS)
for folder, label in SOURCE_FOLDERS.items():
    n = folder_stats[folder]['identities']
    print(f'  {folder:<18} {label:<22} {n:>8}  {n/total_all*100:>9.1f}%')
print(f'  {"TOTAL":<18} {"":<22} {total_all:>8}  {"100.0%":>10}')
print(f'\n  Explanation: Each folder contains one image type for all 318 identities.')
print(f'  The 6 types form 3 input→output pipeline pairs.')
print(f'  All images are balanced (318 each = 16.7% of total 1908 images).')

# %% Cell 3 — Chart 2: Input vs Output pair illustration per pipeline
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
fig.suptitle('Input → Output Pairs per Pipeline', fontsize=13, fontweight='bold')

pipeline_descs = {
    'GFPGAN' : ('GFPGAN_input\n(Blur)',           'GFPGAN_output\n(Unblurred)',        '#9EC8F5', '#1A5FB4'),
    'Pix2Pix': ('Pix2Pix_input\n(Sketch)',        'Pix2Pix_output\n(SketchToPortrait)', '#A8DDB5', '#1D6B36'),
    'SAM'    : ('SAM_input\n(Normal)',             'SAM_output\n(Aged)',                 '#F5B09E', '#C0392B'),
}
for ax, (pipe, (in_lbl, out_lbl, c_in, c_out)) in zip(axes, pipeline_descs.items()):
    ax.barh([1, 0], [1, 1], color=[c_in, c_out], edgecolor='#aaaaaa', height=0.5)
    ax.set_yticks([1, 0]); ax.set_yticklabels([in_lbl, out_lbl])
    ax.set_xticks([]); ax.set_title(f'{pipe}\n318 pairs', fontweight='bold')
    ax.axvline(0.5, color='#aaaaaa', linestyle='--', alpha=0.6)
    ax.text(0.5, 1, '→', ha='center', va='center', fontsize=18)

fig.tight_layout()
plt.savefig(f'{CHARTS_DIR}/02_pipeline_pairs.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'[Chart 2] Saved → {CHARTS_DIR}/02_pipeline_pairs.png')

# %% Cell 3b — Chart 2b: Stage 1 — Identity Relationship Web (before training)
# Shows all 15 cross-type pair relationships for a single identity as a hexagon
# graph — each node is a folder type, each edge is a "same person" pair that the
# model must learn to link.

import matplotlib.patches as mpatches

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle('Stage 1 — Identity Relationship Web\n'
             'All 15 cross-type pairs the model must learn per identity',
             fontsize=13, fontweight='bold')

folder_keys_web = list(SOURCE_FOLDERS.keys())
folder_labels_web = [SOURCE_FOLDERS[f] for f in folder_keys_web]
n = len(folder_keys_web)

# Hexagon node positions
angles = [2 * np.pi * i / n - np.pi / 2 for i in range(n)]
pos = {f: (np.cos(a), np.sin(a)) for f, a in zip(folder_keys_web, angles)}

# Pipeline pair sets
pipeline_pairs_set = {
    ('GFPGAN_input',  'GFPGAN_output'),
    ('Pix2Pix_input', 'Pix2Pix_output'),
    ('SAM_input',     'SAM_output'),
}

for ax_idx, (ax, show_cross) in enumerate(zip(axes, [False, True])):
    ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6); ax.set_aspect('equal')
    ax.axis('off')
    title = 'Same-pipeline pairs only\n(3 direct input→output links)' if not show_cross \
            else 'All 15 cross-type pairs\n(full training objective)'
    ax.set_title(title, fontsize=10)

    from itertools import combinations as _comb2
    drawn = set()
    for fa, fb in _comb2(folder_keys_web, 2):
        if (fa, fb) in drawn or (fb, fa) in drawn:
            continue
        drawn.add((fa, fb))
        is_pipeline = (fa, fb) in pipeline_pairs_set or (fb, fa) in pipeline_pairs_set
        if not show_cross and not is_pipeline:
            continue
        x0, y0 = pos[fa]; x1, y1 = pos[fb]
        color = '#4C8EE8' if is_pipeline else '#999999'
        lw    = 2.5 if is_pipeline else 0.8
        ls    = '-'  if is_pipeline else '--'
        ax.plot([x0, x1], [y0, y1], color=color, linewidth=lw, linestyle=ls, alpha=0.7, zorder=1)

    for f, label in zip(folder_keys_web, folder_labels_web):
        x, y = pos[f]
        c = FOLDER_COLORS[f]
        ax.scatter(x, y, s=500, c=c, zorder=3, edgecolors='white', linewidths=1.5)
        offset_x = x * 0.35; offset_y = y * 0.35
        ax.text(x + offset_x, y + offset_y, label, ha='center', va='center',
                fontsize=8, fontweight='bold', color='#111111',
                bbox=dict(boxstyle='round,pad=0.3', facecolor=c, alpha=0.85, edgecolor='#888888'))

    n_edges = 3 if not show_cross else 15
    ax.text(0, -1.5, f'{n_edges} pairs shown', ha='center', fontsize=9, style='italic', alpha=0.7)

pipeline_patch = mpatches.Patch(color='#4C8EE8', label='Same-pipeline pair (input→output)')
cross_patch    = mpatches.Patch(color='#888888', label='Cross-pipeline pair')
fig.legend(handles=[pipeline_patch, cross_patch], loc='lower center', ncol=2, fontsize=9)
fig.tight_layout(rect=[0, 0.05, 1, 1])
plt.savefig(f'{CHARTS_DIR}/02b_identity_relationship_web.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'[Chart 2b] Saved → {CHARTS_DIR}/02b_identity_relationship_web.png')

print('\n[Chart 2b] DATA TABLE — Cross-type Pair Count per Folder')
print(f'  {"Folder":<22} {"Same-pipeline pairs":>20}  {"Cross-pipeline pairs":>21}  {"Total pairs":>12}')
print('  ' + '-'*80)
from itertools import combinations as _comb3
for f in folder_keys_web:
    label = SOURCE_FOLDERS[f]
    same_pipe = sum(1 for fa, fb in pipeline_pairs_set if f in (fa, fb))
    total_p   = n - 1   # C(6,2) distributed: each folder in 5 pairs
    cross_p   = total_p - same_pipe
    print(f'  {label:<22} {same_pipe:>20}  {cross_p:>21}  {total_p:>12}')
print(f'\n  Total unique pairs across all folders: {n*(n-1)//2} (C(6,2))')
print(f'  Same-pipeline: 3   Cross-pipeline: 12')
print(f'  Explanation: Each node (folder type) participates in 5 pairs.')
print(f'  Output-only types (SketchToPortrait, Aged) have only 1 same-pipeline pair each')
print(f'  but 4 cross-pipeline pairs — explaining why they need more training signal.')

# %% Cell 4 — Build ImageFolder-compatible train/val split
# All 6 images of face(N) share class label "face_N".
# Train/val split at identity level — all 6 variants move together.

import random, shutil
from pathlib import Path

SPLIT_ROOT = Path('/kaggle/working/split_v2')
TRAIN_DIR  = SPLIT_ROOT / 'train'
VAL_DIR    = SPLIT_ROOT / 'val'

if SPLIT_ROOT.exists():
    shutil.rmtree(SPLIT_ROOT)
TRAIN_DIR.mkdir(parents=True)
VAL_DIR.mkdir(parents=True)

random.seed(42)
ids_shuffled = shared_face_ids.copy()
random.shuffle(ids_shuffled)

n_val     = max(1, int(len(ids_shuffled) * VAL_SPLIT))
val_ids   = set(ids_shuffled[:n_val])
train_ids = set(ids_shuffled[n_val:])

train_count_by_folder = {f: 0 for f in SOURCE_FOLDERS}
val_count_by_folder   = {f: 0 for f in SOURCE_FOLDERS}
val_face_ids_list     = sorted(val_ids)
train_face_ids_list   = sorted(train_ids)

for fid in shared_face_ids:
    class_name = f'face_{fid}'
    split      = 'val' if fid in val_ids else 'train'
    dst_dir    = (VAL_DIR if split == 'val' else TRAIN_DIR) / class_name
    dst_dir.mkdir(parents=True, exist_ok=True)

    for folder in SOURCE_FOLDERS:
        if fid not in folder_face_map[folder]:
            continue
        src_path = Path(folder_face_map[folder][fid])
        # Prefix with folder name to avoid filename collision
        dst_name = f'{folder}_{src_path.name}'
        link = dst_dir / dst_name
        if not link.exists():
            link.symlink_to(src_path.resolve())
        if split == 'train':
            train_count_by_folder[folder] += 1
        else:
            val_count_by_folder[folder] += 1

total_train = sum(train_count_by_folder.values())
total_val   = sum(val_count_by_folder.values())

print(f'[Split] {len(shared_face_ids)} identities → train={len(train_ids)}, val={len(val_ids)}')
for folder, label in SOURCE_FOLDERS.items():
    print(f'  {folder:<12} [{label:<18}]: '
          f'train={train_count_by_folder[folder]}  val={val_count_by_folder[folder]}')
print(f'\n[Split] Total train={total_train}  val={total_val}  '
      f'val%={total_val/(total_train+total_val)*100:.1f}%')
print(f'[Split] Each train identity has {len(SOURCE_FOLDERS)} images (one per type)')

# %% Cell 5 — Chart 3: Train/Val split visualization
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Train / Validation Split', fontsize=13, fontweight='bold')

folder_list  = list(SOURCE_FOLDERS.keys())
type_labels  = [SOURCE_FOLDERS[f] for f in folder_list]
fold_colors  = [FOLDER_COLORS[f]  for f in folder_list]
x = np.arange(len(folder_list)); width = 0.35

tr_img = [train_count_by_folder[f] for f in folder_list]
vl_img = [val_count_by_folder[f]   for f in folder_list]

ax = axes[0]
b1 = ax.bar(x - width/2, tr_img, width, label='Train', color=fold_colors, edgecolor='#aaaaaa', alpha=0.9)
b2 = ax.bar(x + width/2, vl_img, width, label='Val',   color=fold_colors, edgecolor='#aaaaaa', alpha=0.4)
ax.set_xticks(x); ax.set_xticklabels(type_labels, rotation=30, ha='right')
ax.set_title('Images per Type: Train vs Val'); ax.set_ylabel('Images')
ax.legend(['Train (solid)', 'Val (faded)'])
for bar, val in zip(list(b1)+list(b2), tr_img+vl_img):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
            str(val), ha='center', va='bottom', fontsize=8)

ax = axes[1]
ax.pie([len(train_ids), len(val_ids)],
       labels=[f'Train\n{len(train_ids)} identities',
               f'Val\n{len(val_ids)} identities'],
       colors=['#4C8EE8', '#E8603C'], autopct='%1.1f%%',
       startangle=90, textprops={'fontsize': 11})
ax.set_title('Identity Split')

fig.tight_layout()
plt.savefig(f'{CHARTS_DIR}/03_train_val_split.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'[Chart 3] Saved → {CHARTS_DIR}/03_train_val_split.png')

# ── Data table for Chart 3
print('\n[Chart 3] DATA TABLE — Train/Val Split')
print(f'  {"Folder":<18} {"Label":<22} {"Train":>7}  {"Val":>7}  {"Val%":>7}')
print('  ' + '-'*65)
for folder, label in SOURCE_FOLDERS.items():
    tr = train_count_by_folder[folder]; vl = val_count_by_folder[folder]
    print(f'  {folder:<18} {label:<22} {tr:>7}  {vl:>7}  {vl/(tr+vl)*100:>6.1f}%')
print(f'  {"TOTAL":<18} {"":<22} {total_train:>7}  {total_val:>7}  {total_val/(total_train+total_val)*100:>6.1f}%')
print(f'  Identities: train={len(train_ids)}, val={len(val_ids)} ({len(val_ids)/len(shared_face_ids)*100:.1f}%)')
print(f'\n  Explanation: Split is done at identity level — all 6 images of face(N)')
print(f'  move together to train or val. This prevents data leakage where the model')
print(f'  could see the same person in training via a different image type.')

# %% Cell 6 — Define ResNet50-IR-SE backbone (matches buffalo_l architecture)
import torch
import torch.nn as nn
import torch.nn.functional as F

class Flatten(nn.Module):
    def forward(self, x): return x.view(x.size(0), -1)

def l2_norm(x, axis=1):
    return torch.div(x, torch.norm(x, 2, axis, True))

class SEModule(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, channels//reduction, 1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(channels//reduction, channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        m = self.sigmoid(self.fc2(self.relu(self.fc1(self.avg_pool(x)))))
        return x * m

class bottleneck_IR_SE(nn.Module):
    def __init__(self, in_channel, depth, stride):
        super().__init__()
        self.shortcut_layer = (
            nn.Sequential(nn.Conv2d(in_channel, depth, 1, stride, bias=False), nn.BatchNorm2d(depth))
            if in_channel != depth or stride != 1 else nn.Identity())
        self.res_layer = nn.Sequential(
            nn.BatchNorm2d(in_channel),
            nn.Conv2d(in_channel, depth, 3, 1, 1, bias=False), nn.PReLU(depth),
            nn.Conv2d(depth, depth, 3, stride, 1, bias=False),
            nn.BatchNorm2d(depth), SEModule(depth, 16))
    def forward(self, x): return self.res_layer(x) + self.shortcut_layer(x)

def get_blocks():
    return [
        [bottleneck_IR_SE(64,  64,  1)] * 3,
        [bottleneck_IR_SE(64,  128, 2)] + [bottleneck_IR_SE(128, 128, 1)] * 3,
        [bottleneck_IR_SE(128, 256, 2)] + [bottleneck_IR_SE(256, 256, 1)] * 13,
        [bottleneck_IR_SE(256, 512, 2)] + [bottleneck_IR_SE(512, 512, 1)] * 3,
    ]

class Backbone(nn.Module):
    def __init__(self, drop_ratio=0.4):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.PReLU(64))
        self.body = nn.Sequential(*[b for block in get_blocks() for b in block])
        self.output_layer = nn.Sequential(
            nn.BatchNorm2d(512), nn.AdaptiveAvgPool2d((7, 7)),
            nn.Dropout(drop_ratio), Flatten(),
            nn.Linear(512*7*7, 512), nn.BatchNorm1d(512))
    def forward(self, x):
        return l2_norm(self.output_layer(self.body(self.input_layer(x))))

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
_b = Backbone().to(DEVICE)
with torch.no_grad():
    _o = _b(torch.randn(2, 3, 112, 112).to(DEVICE))
print(f'[Backbone] ResNet50-IR-SE ready. Device={DEVICE}. Output: {_o.shape}')
del _b; torch.cuda.empty_cache()

# %% Cell 7 — Load buffalo_l pretrained weights into backbone
import glob, numpy as np, onnx, onnxruntime as ort
from insightface.app import FaceAnalysis

print('[buffalo_l] Downloading buffalo_l (auto-caches ~326MB)...')
_app = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider','CPUExecutionProvider'])
_app.prepare(ctx_id=0, det_size=(640, 640))
del _app
print('[buffalo_l] Verified.')

buffalo_dir = os.path.expanduser('~/.insightface/models/buffalo_l')
BUFFALO_REC_ONNX = os.path.join(buffalo_dir, 'w600k_r50.onnx')
if not os.path.exists(BUFFALO_REC_ONNX):
    cands = [f for f in glob.glob(os.path.join(buffalo_dir,'*.onnx'))
             if 'det' not in f.lower() and 'scrfd' not in f.lower()]
    BUFFALO_REC_ONNX = cands[0]
print(f'[buffalo_l] ONNX: {BUFFALO_REC_ONNX}')

backbone = Backbone(drop_ratio=0.4).to(DEVICE)
backbone_state = backbone.state_dict()
onnx_model = onnx.load(BUFFALO_REC_ONNX)
shape_to_onnx = {}
for init in onnx_model.graph.initializer:
    shape_to_onnx.setdefault(tuple(init.dims), []).append(init)

shape_usage, new_state, matched, skipped = {}, {}, 0, 0
for key, param in backbone_state.items():
    shape = tuple(param.shape)
    used  = shape_usage.get(shape, 0)
    cands = shape_to_onnx.get(shape, [])
    if used < len(cands):
        init = cands[used]
        tensor = torch.from_numpy(
            np.array(init.float_data).reshape(shape) if init.float_data
            else np.frombuffer(init.raw_data, dtype=np.float32).reshape(shape))
        new_state[key] = tensor; shape_usage[shape] = used+1; matched += 1
    else:
        new_state[key] = param; skipped += 1

backbone.load_state_dict(new_state, strict=True)
print(f'[Weights] Loaded {matched} tensors from buffalo_l. {skipped} kept random (normal).')

# %% Cell 8 — ArcFace loss + DataLoaders
import math
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler

class ArcFaceLoss(nn.Module):
    def __init__(self, emb_size, num_classes, s=64.0, m=0.5):
        super().__init__()
        self.s=s; self.m=m; self.cos_m=math.cos(m); self.sin_m=math.sin(m)
        self.th=math.cos(math.pi-m); self.mm=math.sin(math.pi-m)*m
        self.weight=nn.Parameter(torch.FloatTensor(num_classes, emb_size))
        nn.init.xavier_uniform_(self.weight)
    def forward(self, emb, labels):
        cos = F.linear(F.normalize(emb), F.normalize(self.weight)).clamp(-1+1e-7, 1-1e-7)
        sin = torch.sqrt(1.0 - cos**2)
        phi = torch.where(cos > self.th, cos*self.cos_m - sin*self.sin_m, cos - self.mm)
        oh  = torch.zeros_like(cos).scatter_(1, labels.view(-1,1).long(), 1)
        return nn.CrossEntropyLoss()((oh*phi + (1-oh)*cos)*self.s, labels)

train_transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    transforms.RandomGrayscale(p=0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5]),
])
val_transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5]),
])

train_dataset = datasets.ImageFolder(str(TRAIN_DIR), transform=train_transform)
val_dataset   = datasets.ImageFolder(str(VAL_DIR),   transform=val_transform)
num_classes   = len(train_dataset.classes)

print(f'[Dataset] Train: {len(train_dataset)} images, {num_classes} identities')
print(f'[Dataset] Val  : {len(val_dataset)} images,   {len(val_dataset.classes)} identities')

# Weighted sampler — equal identity representation
class_counts   = np.bincount([s[1] for s in train_dataset.samples])
class_weights  = 1.0 / np.maximum(class_counts, 1)
sample_weights = [class_weights[s[1]] for s in train_dataset.samples]
sampler        = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler,
                          num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS)
print(f'[Dataset] Train batches: {len(train_loader)}')

# Per-folder sample index lookup for per-type val accuracy
# filenames in val are like: "GFPGAN_input_face (5).png" → prefix = "GFPGAN_input"
folder_val_sample_indices = {f: [] for f in SOURCE_FOLDERS}
for idx, (fpath, _) in enumerate(val_dataset.samples):
    fname = os.path.basename(fpath)
    for folder in SOURCE_FOLDERS:
        if fname.startswith(folder + '_'):
            folder_val_sample_indices[folder].append(idx)

# CRITICAL: val class indices are different from train class indices.
# Build a remap: val_label → train_label using shared class name.
# If a val class doesn't exist in train (held-out identity), map to -1.
train_cls_to_idx = train_dataset.class_to_idx   # {"face_1": 0, "face_2": 1, ...}
val_idx_to_train_idx = {}
for val_cls_name, val_idx in val_dataset.class_to_idx.items():
    train_idx = train_cls_to_idx.get(val_cls_name, -1)
    val_idx_to_train_idx[val_idx] = train_idx

print(f'[Val remap] {len(val_idx_to_train_idx)} val classes, '
      f'{sum(1 for v in val_idx_to_train_idx.values() if v == -1)} not in train (expected — val split)')

# %% Cell 9 — Training loop
import time
from tqdm import tqdm

criterion = ArcFaceLoss(512, num_classes, s=ARCFACE_S, m=ARCFACE_M).to(DEVICE)
optimizer = torch.optim.SGD(
    list(backbone.parameters()) + list(criterion.parameters()),
    lr=LR, momentum=0.9, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=LR_STEPS, gamma=0.1)
scaler    = torch.amp.GradScaler('cuda', enabled=(DEVICE=='cuda'))

# Val inference transform (no augmentation)
from PIL import Image as PILImage
_infer_tf_val = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5]),
])

best_loss = float('inf')
history   = []

print(f'\n[Train] {EPOCHS} epochs | {num_classes} identities | 6 types/identity | device={DEVICE}')
print('=' * 75)

for epoch in range(1, EPOCHS+1):
    backbone.train(); criterion.train()
    epoch_loss = 0.0; t0 = time.time()

    for imgs, labels in tqdm(train_loader, desc=f'Ep {epoch:03d}/{EPOCHS}', leave=False):
        imgs = imgs.to(DEVICE, non_blocking=True); labels = labels.to(DEVICE, non_blocking=True)
        optimizer.zero_grad()
        with torch.amp.autocast('cuda', enabled=(DEVICE=='cuda')):
            loss = criterion(backbone(imgs), labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(backbone.parameters(), max_norm=5.0)
        scaler.step(optimizer); scaler.update()
        epoch_loss += loss.item()

    scheduler.step()
    avg_loss = epoch_loss / len(train_loader)
    lr_now   = scheduler.get_last_lr()[0]
    elapsed  = time.time() - t0

    # Validate every epoch — verification accuracy (threshold-based)
    # Val identities are different from train identities, so we use
    # cosine similarity verification: same person (cross-type) vs different person
    backbone.eval()
    VERIF_THRESHOLD = 0.3

    # Build per-identity embedding dict for val identities
    val_emb_cache = {}   # face_id → {folder: embedding tensor}
    with torch.no_grad():
        for fid in val_face_ids_list:
            val_emb_cache[fid] = {}
            for folder in SOURCE_FOLDERS:
                fpath = folder_face_map[folder].get(fid)
                if not fpath:
                    continue
                try:
                    from PIL import Image as _PIL
                    import torchvision.transforms as _TF
                    _tf = _TF.Compose([
                        _TF.Resize((112, 112)),
                        _TF.ToTensor(),
                        _TF.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5]),
                    ])
                    img = _PIL.open(fpath).convert('RGB')
                    t   = _tf(img).unsqueeze(0).to(DEVICE)
                    emb = backbone(t)[0].cpu()
                    val_emb_cache[fid][folder] = emb
                except Exception:
                    pass

    folder_list_v = list(SOURCE_FOLDERS.keys())
    same_sims_val = []
    diff_sims_val = []

    # Same-person: cross-type pairs for each val identity
    for fid in val_face_ids_list:
        embs = val_emb_cache.get(fid, {})
        fkeys = [f for f in folder_list_v if f in embs]
        for i in range(len(fkeys)):
            for j in range(i+1, len(fkeys)):
                ea = embs[fkeys[i]]; eb = embs[fkeys[j]]
                sim = (ea * eb).sum().item()   # both L2-normalised → dot = cosine
                same_sims_val.append(sim)

    # Diff-person: same folder, different identities
    import random as _rng2; _rng2.seed(epoch)
    shuf_v = val_face_ids_list.copy(); _rng2.shuffle(shuf_v)
    for i in range(min(len(shuf_v)-1, 80)):
        fa_id, fb_id = shuf_v[i], shuf_v[i+1]
        for folder in folder_list_v:
            ea = val_emb_cache.get(fa_id, {}).get(folder)
            eb = val_emb_cache.get(fb_id, {}).get(folder)
            if ea is not None and eb is not None:
                sim = (ea * eb).sum().item()
                diff_sims_val.append(sim)

    # Verification accuracy
    if same_sims_val and diff_sims_val:
        tp = sum(1 for s in same_sims_val if s >= VERIF_THRESHOLD)
        tn = sum(1 for s in diff_sims_val if s <  VERIF_THRESHOLD)
        val_acc  = (tp + tn) / (len(same_sims_val) + len(diff_sims_val)) * 100
        avg_same = sum(same_sims_val) / len(same_sims_val)
        avg_diff = sum(diff_sims_val) / len(diff_sims_val)
    else:
        val_acc = 0.0; avg_same = 0.0; avg_diff = 0.0

    # FIX 3: Per-folder cross-type verification accuracy.
    # folder_correct[f] = how many times image-type f matched another type of the
    # same person at cosine >= VERIF_THRESHOLD.  This is cross-type linkage
    # accuracy, not within-type accuracy.
    folder_correct = {f: 0 for f in SOURCE_FOLDERS}
    folder_total   = {f: 0 for f in SOURCE_FOLDERS}
    for fid in val_face_ids_list:
        embs = val_emb_cache.get(fid, {})
        for folder in SOURCE_FOLDERS:
            if folder not in embs:
                continue
            for other in SOURCE_FOLDERS:
                if other == folder or other not in embs:
                    continue
                sim = (embs[folder] * embs[other]).sum().item()
                folder_correct[folder] += int(sim >= VERIF_THRESHOLD)
                folder_total[folder]   += 1

    val_acc_by_folder = {
        f: folder_correct[f] / max(folder_total[f], 1) * 100
        for f in SOURCE_FOLDERS
    }

    # FIX 3 (additional): Per-pipeline input↔output accuracy.
    # Directly measures whether face(N) input matches face(N) output for each
    # pipeline — this is the clearest signal for SketchToPortrait and Aged.
    PIPELINE_PAIRS = [
        ('GFPGAN_input',  'GFPGAN_output',  'GFPGAN  Blur→Unblurred'),
        ('Pix2Pix_input', 'Pix2Pix_output', 'Pix2Pix Sketch→Portrait'),
        ('SAM_input',     'SAM_output',      'SAM     Normal→Aged'),
    ]
    pipeline_acc = {}
    for f_in, f_out, pipe_label in PIPELINE_PAIRS:
        hits = 0; total_pipe = 0
        for fid in val_face_ids_list:
            ea = val_emb_cache.get(fid, {}).get(f_in)
            eb = val_emb_cache.get(fid, {}).get(f_out)
            if ea is None or eb is None: continue
            hits += int((ea * eb).sum().item() >= VERIF_THRESHOLD)
            total_pipe += 1
        pipeline_acc[pipe_label] = hits / max(total_pipe, 1) * 100

    log = (f'Ep {epoch:03d}/{EPOCHS}  loss={avg_loss:.4f}  lr={lr_now:.6f}  '
           f'verif_acc={val_acc:.1f}%  same={avg_same:.3f}  diff={avg_diff:.3f}  '
           f'gap={avg_same-avg_diff:.3f}  t={elapsed:.0f}s')
    print(log)
    if epoch % 5 == 0:
        print('  [Cross-type acc per folder]:')
        for f, label in SOURCE_FOLDERS.items():
            print(f'    {label:<20}: {val_acc_by_folder[f]:.1f}%')
        print('  [Input→Output pipeline acc]:')
        for pipe_label, acc in pipeline_acc.items():
            print(f'    {pipe_label}: {acc:.1f}%')

    history.append({'epoch':epoch, 'loss':avg_loss, 'lr':lr_now,
                    'val_acc':val_acc, 'val_acc_by_folder':val_acc_by_folder,
                    'avg_same':avg_same, 'avg_diff':avg_diff,
                    'pipeline_acc': pipeline_acc})

    # Stage 2 — capture 6×6 folder relationship matrix at key epochs for snapshot chart
    SNAPSHOT_EPOCHS = {1, 10, 25, 50, 100, 150}
    if epoch in SNAPSHOT_EPOCHS:
        _snap_mat = np.zeros((6, 6)); _snap_cnt = np.zeros((6, 6))
        _fkeys = list(SOURCE_FOLDERS.keys())
        for _fid in val_face_ids_list[:20]:   # 20 identities → fast
            for _i, _fa in enumerate(_fkeys):
                for _j, _fb in enumerate(_fkeys):
                    _ea = val_emb_cache.get(_fid, {}).get(_fa)
                    _eb = val_emb_cache.get(_fid, {}).get(_fb)
                    if _ea is not None and _eb is not None:
                        _snap_mat[_i, _j] += (_ea * _eb).sum().item()
                        _snap_cnt[_i, _j] += 1
        _snap_mat = np.where(_snap_cnt > 0, _snap_mat / np.maximum(_snap_cnt, 1), 0)
        np.save(f'{CHARTS_DIR}/snap_epoch_{epoch:03d}.npy', _snap_mat)
        print(f'  [Snapshot] 6×6 matrix saved for epoch {epoch}')

    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(backbone.state_dict(), OUTPUT_PATH)
        print(f'  ✓ Saved best  loss={best_loss:.4f} → {OUTPUT_PATH}')

print('\n' + '='*75)
print(f'[Train] Done.  Best loss: {best_loss:.4f}  Final val_acc: {history[-1]["val_acc"]:.1f}%')

# %% Cell 10 — Chart 4: Loss + Accuracy + LR over epochs
import matplotlib.ticker as mticker

all_epochs   = [h['epoch']   for h in history]
all_losses   = [h['loss']    for h in history]
all_val_accs = [h['val_acc'] for h in history]
all_lrs      = [h['lr']      for h in history]

fig, axes = plt.subplots(3, 1, figsize=(13, 12), sharex=True)
fig.suptitle(f'Training Progress — {EPOCHS} Epochs | {num_classes} Identities | 6 types/identity',
             fontsize=13, fontweight='bold')

# Loss
ax = axes[0]
ax.plot(all_epochs, all_losses, '-', color='#1A5FB4', linewidth=1.5, label='ArcFace Loss')
for step in LR_STEPS:
    ax.axvline(x=step, color='#999999', linestyle='--', linewidth=0.8, alpha=0.7)
    ax.text(step+0.3, max(all_losses)*0.97, 'LR÷10', fontsize=7, color='#666666')
ax.set_ylabel('Loss'); ax.set_title('Training Loss'); ax.legend(); ax.grid(alpha=0.3)

# Per-folder verification accuracy + gap curve
ax = axes[1]
ax.plot(all_epochs, all_val_accs, 'k-', linewidth=2.5, label='Overall verif_acc', zorder=5)
for folder, label in SOURCE_FOLDERS.items():
    accs = [h['val_acc_by_folder'][folder] for h in history]
    ax.plot(all_epochs, accs, '-', linewidth=1.2,
            color=FOLDER_COLORS[folder], label=label, alpha=0.85)
ax.set_ylabel('Verification Accuracy (%)'); ax.set_ylim(0, 105)
ax.set_title('Verification Accuracy per Image Type\n(same-person cosine ≥ 0.3 = correct)'); ax.legend(fontsize=8, ncol=3); ax.grid(alpha=0.3)
# Gap curve (avg_same - avg_diff) on axes[2] alongside LR
ax2_gap = axes[2].twinx()
gap_vals = [h['avg_same']-h['avg_diff'] for h in history]
same_vals = [h['avg_same'] for h in history]
diff_vals = [h['avg_diff'] for h in history]
ax2_gap.plot(all_epochs, gap_vals,   '#D07A20', linewidth=2.0, label='Gap (same−diff)', linestyle='-')
ax2_gap.plot(all_epochs, same_vals,  '#1D6B36', linewidth=1.5, label='Avg same sim',    linestyle='--')
ax2_gap.plot(all_epochs, diff_vals,  '#C0392B', linewidth=1.5, label='Avg diff sim',    linestyle='--')
ax2_gap.axhline(0.3, color='#888888', linestyle=':', linewidth=1.0, alpha=0.7, label='Target gap=0.3')
ax2_gap.set_ylabel('Cosine Similarity', color='#D07A20')
ax2_gap.tick_params(axis='y', labelcolor='#D07A20')
ax2_gap.legend(fontsize=8, loc='upper right')

# LR
ax = axes[2]
ax.plot(all_epochs, all_lrs, 'g-o', markersize=3, linewidth=1.5)
ax.set_ylabel('Learning Rate'); ax.set_xlabel('Epoch')
ax.set_title('LR Schedule'); ax.set_yscale('log')
ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True)); ax.grid(alpha=0.3)

fig.tight_layout()
plt.savefig(f'{CHARTS_DIR}/04_loss_accuracy_lr.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'[Chart 4] Saved → {CHARTS_DIR}/04_loss_accuracy_lr.png')

# ── Data table for Chart 4
print('\n[Chart 4] DATA TABLE — Training History')
print(f'  {"Epoch":>6}  {"Loss":>10}  {"Val Acc":>9}  {"LR":>12}')
print('  ' + '-'*45)
for h in history:
    print(f'  {h["epoch"]:>6}  {h["loss"]:>10.4f}  {h["val_acc"]:>8.1f}%  {h["lr"]:>12.6f}')
print(f'\n  Explanation:')
print(f'  - Loss measures how well ArcFace separates identities in angular space.')
print(f'    Lower = better separation. It should decrease consistently each epoch.')
print(f'  - Val Acc = % of val images correctly identified from {num_classes} possible identities.')
print(f'    0% at early epochs is normal — the model needs many epochs before')
print(f'    embeddings converge enough to classify correctly.')
print(f'  - LR drops at epochs {LR_STEPS} (÷10 each time) to fine-tune convergence.')

# %% Cell 10b — Chart 4b: Input→Output Pipeline Accuracy over epochs (FIX 3 addition)# Shows the per-pipeline input↔output linkage accuracy across training —
# the most direct view of Sketch→Portrait and Normal→Aged learning progress.
PIPE_LINE_COLORS = {'GFPGAN  Blur→Unblurred': '#1A5FB4',
                    'Pix2Pix Sketch→Portrait': '#1D6B36',
                    'SAM     Normal→Aged'    : '#C0392B'}

fig, ax = plt.subplots(figsize=(13, 5))
for pipe_label, color in PIPE_LINE_COLORS.items():
    accs = [h['pipeline_acc'].get(pipe_label, 0.0) for h in history]
    ax.plot(all_epochs, accs, '-', linewidth=2.2, color=color, label=pipe_label)
for step in LR_STEPS:
    ax.axvline(x=step, color='#999999', linestyle='--', linewidth=0.8, alpha=0.5)
ax.set_ylabel('Input→Output Match Accuracy (%)'); ax.set_xlabel('Epoch')
ax.set_ylim(0, 105); ax.set_title('Per-Pipeline Input↔Output Accuracy over Training\n'
    '(cosine ≥ 0.3: does face(N) input match face(N) output?)',
    fontsize=12, fontweight='bold')
ax.legend(fontsize=10); ax.grid(alpha=0.3)
fig.tight_layout()
plt.savefig(f'{CHARTS_DIR}/04b_pipeline_accuracy.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'[Chart 4b] Saved → {CHARTS_DIR}/04b_pipeline_accuracy.png')

# ── Data table for Chart 4b
print('\n[Chart 4b] DATA TABLE — Pipeline Input↔Output Accuracy')
pipe_labels_ordered = list(PIPE_LINE_COLORS.keys())
print(f'  {"Epoch":>6}  ' + '  '.join(f'{p:>28}' for p in pipe_labels_ordered))
print('  ' + '-' * (8 + 30*len(pipe_labels_ordered)))
for h in history[::5]:    # every 5 epochs to keep table concise
    row = f'  {h["epoch"]:>6}  '
    row += '  '.join(f'{h["pipeline_acc"].get(p, 0.0):>27.1f}%' for p in pipe_labels_ordered)
    print(row)
print(f'\n  Explanation: Direct measure of cross-domain identity linkage.')
print(f'  GFPGAN should reach >90% quickly (small domain gap).')
print(f'  Pix2Pix and SAM pipelines show harder cross-domain learning.')

# %% Cell 10c — Chart 4c: Stage 2 — 6×6 Folder Relationship Evolution (epoch snapshots)
# Loads the npy snapshots saved during training and plots 6 side-by-side heatmaps
# showing how the folder relationship matrix evolves across training.

import glob as _glob

SNAP_EPOCHS   = [1, 10, 25, 50, 100, 150]
_fkeys_snap   = list(SOURCE_FOLDERS.keys())
_flabels_snap = [SOURCE_FOLDERS[f] for f in _fkeys_snap]

snap_mats = []
snap_ep_labels = []
for ep in SNAP_EPOCHS:
    fpath = f'{CHARTS_DIR}/snap_epoch_{ep:03d}.npy'
    if os.path.exists(fpath):
        snap_mats.append(np.load(fpath))
        snap_ep_labels.append(f'Epoch {ep}')

if snap_mats:
    ncols = len(snap_mats)
    fig, axes = plt.subplots(1, ncols, figsize=(4.5 * ncols, 5))
    if ncols == 1: axes = [axes]
    fig.suptitle('Stage 2 — 6×6 Folder Relationship Evolution During Training\n'
                 'Avg cosine similarity between each folder-type pair (same person)',
                 fontsize=13, fontweight='bold')

    for ax, mat, ep_label in zip(axes, snap_mats, snap_ep_labels):
        sns.heatmap(mat, ax=ax,
                    xticklabels=[l[:4] for l in _flabels_snap],
                    yticklabels=[l[:4] for l in _flabels_snap],
                    cmap='RdYlGn', vmin=0.0, vmax=1.0,
                    annot=True, fmt='.2f', annot_kws={'size': 7},
                    linewidths=0.5, linecolor='#cccccc', cbar=False)
        ax.set_title(ep_label, fontsize=10, fontweight='bold')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=7)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=7)

    fig.tight_layout()
    plt.savefig(f'{CHARTS_DIR}/04c_relationship_evolution.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f'[Chart 4c] Saved → {CHARTS_DIR}/04c_relationship_evolution.png')

    print('\n[Chart 4c] DATA TABLE — 6×6 Folder Relationship at Key Epochs')
    print('  Row = source type,  Col = target type,  Value = avg cosine sim (same person)\n')
    for mat, ep_label in zip(snap_mats, snap_ep_labels):
        print(f'  ── {ep_label} ──')
        header = f'  {"":>14}' + ''.join(f'{l[:5]:>8}' for l in _flabels_snap)
        print(header)
        for i, row_label in enumerate(_flabels_snap):
            row = f'  {row_label[:14]:<14}' + ''.join(f'{mat[i,j]:>8.2f}' for j in range(6))
            print(row)
        print()
    print(f'  Explanation: Diagonal = same image (should be 1.0 always).')
    print(f'  Off-diagonal cells warm up (→ green) as training teaches the model')
    print(f'  that all 6 types of face(N) represent the same identity.')
    print(f'  Coldest cells early = hardest cross-domain pairs (Sketch↔Aged, Portrait↔Blur).')
else:
    print('[Chart 4c] No snapshot files found — snapshots are saved during training.')

# %% Cell 11 — Chart 5: Per-type accuracy at final epoch (bar chart)
final_accs  = [history[-1]['val_acc_by_folder'][f] for f in SOURCE_FOLDERS]
type_labels = [SOURCE_FOLDERS[f] for f in SOURCE_FOLDERS]
fold_colors = [FOLDER_COLORS[f]  for f in SOURCE_FOLDERS]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(type_labels, final_accs, color=fold_colors, edgecolor='#aaaaaa', width=0.6)
ax.axhline(history[-1]['val_acc'], color='#444444', linestyle='--', linewidth=1.5,
           label=f'Overall={history[-1]["val_acc"]:.1f}%')
ax.set_ylabel('Accuracy (%)'); ax.set_ylim(0, 110)
ax.set_title(f'Final Val Accuracy per Image Type (Epoch {EPOCHS})', fontsize=12, fontweight='bold')
ax.legend(); ax.set_xticklabels(type_labels, rotation=20, ha='right')
for bar, val in zip(bars, final_accs):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
            f'{val:.1f}%', ha='center', va='bottom', fontweight='bold')
fig.tight_layout()
plt.savefig(f'{CHARTS_DIR}/05_final_accuracy_per_type.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'[Chart 5] Saved → {CHARTS_DIR}/05_final_accuracy_per_type.png')

# ── Data table for Chart 5
print('\n[Chart 5] DATA TABLE — Final Val Accuracy per Image Type')
print(f'  {"Type":<22} {"Accuracy":>10}  {"Samples":>9}')
print('  ' + '-'*45)
for folder, label in SOURCE_FOLDERS.items():
    acc = history[-1]['val_acc_by_folder'][folder]
    n   = val_count_by_folder[folder]
    print(f'  {label:<22} {acc:>9.1f}%  {n:>9}')
print(f'  {"Overall":<22} {history[-1]["val_acc"]:>9.1f}%  {total_val:>9}')
print(f'\n  Explanation: Shows how well the final model recognises each image type.')
print(f'  A well-trained model should score consistently across all 6 types.')
print(f'  Lower accuracy on Sketch/Blur vs Normal/Unblurred indicates cross-domain')
print(f'  challenge — the model still needs more epochs to bridge these gaps.')

# %% Cell 12 — Embedding helpers
from PIL import Image as PILImage

backbone.eval()

_infer_tf = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5]),
])

def get_embedding_ft(img_path):
    img = PILImage.open(img_path).convert('RGB')
    t   = _infer_tf(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad(): return backbone(t)[0].cpu()

_orig_sess = ort.InferenceSession(BUFFALO_REC_ONNX, providers=['CPUExecutionProvider'])
_orig_in   = _orig_sess.get_inputs()[0].name

def get_embedding_orig(img_path):
    img = np.array(PILImage.open(img_path).convert('RGB').resize((112,112)),
                   dtype=np.float32).transpose(2,0,1)[None] / 127.5 - 1.0
    out = _orig_sess.run(None, {_orig_in: img})[0][0]
    return torch.from_numpy(out / (np.linalg.norm(out)+1e-8))

def cosine_sim(a, b):
    return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()

print('[Helpers] Embedding functions ready.')

# %% Cell 13 — Collect cosine similarity pairs per image type
# Same-person: ALL C(6,2)=15 cross-type pairs of the same face(N).
#   Each pair's similarity is credited to BOTH folders so that output-only
#   types (SketchToPortrait, Aged) receive fair coverage.
# Diff-person: same folder type, different face IDs.

import random as _random
from itertools import combinations as _combinations
_random.seed(42)

N_PAIRS = 40
same_by_folder = {f: [] for f in SOURCE_FOLDERS}
diff_by_folder = {f: [] for f in SOURCE_FOLDERS}
same_by_folder_orig = {f: [] for f in SOURCE_FOLDERS}
diff_by_folder_orig = {f: [] for f in SOURCE_FOLDERS}

folder_list = list(SOURCE_FOLDERS.keys())

# FIX 1 + FIX 2: Use all C(6,2)=15 cross-type pairs and credit BOTH folders.
# Previously only 6 hardcoded pairs were used and only fa was credited,
# which left SketchToPortrait and Aged with empty same_by_folder lists → F1=0.
for fid in val_face_ids_list[:N_PAIRS]:
    for fa, fb in _combinations(folder_list, 2):   # all 15 pairs
        if fid not in folder_face_map[fa] or fid not in folder_face_map[fb]:
            continue
        try:
            pa  = folder_face_map[fa][fid]
            pb  = folder_face_map[fb][fid]
            sim_ft   = cosine_sim(get_embedding_ft(pa),   get_embedding_ft(pb))
            sim_orig = cosine_sim(get_embedding_orig(pa), get_embedding_orig(pb))
            # Credit BOTH folders — fixes the asymmetry that caused F1=0
            same_by_folder[fa].append(sim_ft);   same_by_folder[fb].append(sim_ft)
            same_by_folder_orig[fa].append(sim_orig); same_by_folder_orig[fb].append(sim_orig)
        except Exception:
            pass

# Diff-person: within each folder, compare face(N) vs face(M)
for folder in SOURCE_FOLDERS:
    shuffled_val = val_face_ids_list.copy(); _random.shuffle(shuffled_val)
    for i in range(min(N_PAIRS, len(shuffled_val)-1)):
        fa_path = folder_face_map[folder].get(shuffled_val[i])
        fb_path = folder_face_map[folder].get(shuffled_val[i+1])
        if not fa_path or not fb_path: continue
        try:
            diff_by_folder[folder].append(cosine_sim(get_embedding_ft(fa_path), get_embedding_ft(fb_path)))
            diff_by_folder_orig[folder].append(cosine_sim(get_embedding_orig(fa_path), get_embedding_orig(fb_path)))
        except Exception:
            pass

print('[Cosine] Pairs collected per folder (all 15 cross-type pairs, both folders credited):')
for f, label in SOURCE_FOLDERS.items():
    s = same_by_folder[f]; d = diff_by_folder[f]
    print(f'  {label:<20}: same_n={len(s):>3}  diff_n={len(d):>3}  ', end='')
    if s and d:
        print(f'same={sum(s)/len(s):.3f}  diff={sum(d)/len(d):.3f}  '
              f'gap={sum(s)/len(s)-sum(d)/len(d):.3f}')
    else:
        print('(insufficient data)')

# %% Cell 14 — Chart 6: Cosine similarity distribution per type
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle('Cosine Similarity Distribution per Image Type\nFine-tuned (top) vs Original buffalo_l (bottom)',
             fontsize=13, fontweight='bold')

for col, (folder, label) in enumerate(SOURCE_FOLDERS.items()):
    for row, (same, diff, model_name) in enumerate([
        (same_by_folder[folder],      diff_by_folder[folder],      'Fine-tuned'),
        (same_by_folder_orig[folder], diff_by_folder_orig[folder], 'Original'),
    ]):
        ax = axes[row][col] if col < 3 else axes[row][col-3]  # handle 6 folders in 2x3
        if same: ax.hist(same, bins=15, alpha=0.75, color='#1A5FB4', label='Same person', density=True)
        if diff: ax.hist(diff, bins=15, alpha=0.75, color='#C0392B',   label='Diff person', density=True)
        ax.axvline(0.3, color='#555555', linestyle='--', linewidth=1, alpha=0.7)
        s_avg = sum(same)/max(len(same),1); d_avg = sum(diff)/max(len(diff),1)
        ax.set_title(f'{label}\n{model_name}  gap={s_avg-d_avg:.3f}', fontsize=9)
        ax.set_xlabel('Cosine Sim'); ax.set_ylabel('Density'); ax.legend(fontsize=7)

fig.tight_layout()
plt.savefig(f'{CHARTS_DIR}/06_cosine_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'[Chart 6] Saved → {CHARTS_DIR}/06_cosine_distribution.png')

# ── Data table for Chart 6
print('\n[Chart 6] DATA TABLE — Cosine Similarity Averages')
print(f'  {"Type":<22} {"FT Same":>9}  {"FT Diff":>9}  {"FT Gap":>9}  {"Orig Same":>10}  {"Orig Diff":>10}  {"Orig Gap":>10}')
print('  ' + '-'*85)
for folder, label in SOURCE_FOLDERS.items():
    s = same_by_folder[folder]; d = diff_by_folder[folder]
    so = same_by_folder_orig[folder]; do = diff_by_folder_orig[folder]
    if s and d:
        ft_s=sum(s)/len(s); ft_d=sum(d)/len(d)
        or_s=sum(so)/max(len(so),1); or_d=sum(do)/max(len(do),1)
        print(f'  {label:<22} {ft_s:>9.3f}  {ft_d:>9.3f}  {ft_s-ft_d:>9.3f}  {or_s:>10.3f}  {or_d:>10.3f}  {or_s-or_d:>10.3f}')
print(f'\n  Explanation: Same=avg cosine sim between different images of the same person.')
print(f'  Diff=avg cosine sim between images of different people.')
print(f'  Gap=Same-Diff. Target: Same>0.4, Diff<0.2, Gap>0.3.')
print(f'  A larger gap means the model better discriminates identities.')

# %% Cell 15 — Chart 7: Cosine box plot — all 6 types side by side
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Cosine Similarity Box Plot — Fine-tuned vs Original buffalo_l',
             fontsize=13, fontweight='bold')

for ax, same_d, diff_d, title in [
    (axes[0], same_by_folder,      diff_by_folder,      'Fine-tuned'),
    (axes[1], same_by_folder_orig, diff_by_folder_orig, 'Original buffalo_l'),
]:
    data, tick_labels, bcolors = [], [], []
    for folder, label in SOURCE_FOLDERS.items():
        data.append(same_d[folder]); tick_labels.append(f'{label}\nSame'); bcolors.append(FOLDER_COLORS[folder])
        data.append(diff_d[folder]); tick_labels.append(f'{label}\nDiff'); bcolors.append('#dddddd')    bp = ax.boxplot(data, tick_labels=tick_labels, patch_artist=True)
    for patch, color in zip(bp['boxes'], bcolors):
        patch.set_facecolor(color); patch.set_alpha(0.75)
    ax.axhline(0.3, color='#555555', linestyle='--', linewidth=1, alpha=0.6, label='thr=0.3')
    ax.set_title(title); ax.set_ylabel('Cosine Similarity')
    ax.tick_params(axis='x', labelsize=7); ax.legend(); ax.grid(axis='y', alpha=0.3)

fig.tight_layout()
plt.savefig(f'{CHARTS_DIR}/07_cosine_boxplot.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'[Chart 7] Saved → {CHARTS_DIR}/07_cosine_boxplot.png')

# %% Cell 16 — Chart 8: F1 / Confusion Matrix per type + model comparison
from sklearn.metrics import (f1_score, confusion_matrix, ConfusionMatrixDisplay,
                              precision_score, recall_score, accuracy_score)

def best_metrics(same, diff):
    y_true = [1]*len(same)+[0]*len(diff); scores = same+diff
    if not scores: return 0.3,0.0,0.0,0.0,0.0, np.zeros((2,2),int)
    best_t, best_f1 = 0.3, 0.0
    for t in [i/100 for i in range(5, 95)]:
        preds = [1 if s>=t else 0 for s in scores]
        f = f1_score(y_true, preds, zero_division=0)
        if f > best_f1: best_f1, best_t = f, t
    y_pred = [1 if s>=best_t else 0 for s in scores]
    return (best_t, f1_score(y_true,y_pred,zero_division=0),
            precision_score(y_true,y_pred,zero_division=0),
            recall_score(y_true,y_pred,zero_division=0),
            accuracy_score(y_true,y_pred),
            confusion_matrix(y_true,y_pred))

results_ft   = {f: best_metrics(same_by_folder[f],      diff_by_folder[f])      for f in SOURCE_FOLDERS}
results_orig = {f: best_metrics(same_by_folder_orig[f], diff_by_folder_orig[f]) for f in SOURCE_FOLDERS}

print('\n' + '='*80)
print(f'  {"Type":<22} {"FT-F1":>8} {"FT-Acc":>8} {"FT-thr":>8} | {"Orig-F1":>8} {"Orig-Acc":>8}')
print('  ' + '-'*78)
for folder, label in SOURCE_FOLDERS.items():
    rf = results_ft[folder]; ro = results_orig[folder]
    print(f'  {label:<22} {rf[1]:>8.4f} {rf[4]:>8.4f} {rf[0]:>8.2f} | {ro[1]:>8.4f} {ro[4]:>8.4f}')
print('='*80)

# Confusion matrices — 2 rows (FT / Orig) × 6 cols (types)
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle('Confusion Matrices — Fine-tuned (top) vs Original (bottom)', fontsize=13, fontweight='bold')
for col, (folder, label) in enumerate(SOURCE_FOLDERS.items()):
    r = col // 3; c = col % 3
    for row_offset, res, mname in [(0, results_ft[folder], 'Fine-tuned'),
                                   (1, results_orig[folder], 'Original')]:
        ax = axes[row_offset][c]
        ConfusionMatrixDisplay(res[5], display_labels=['Diff','Same']).plot(
            ax=ax, cmap='Blues', colorbar=False)
        ax.set_title(f'{label}\n{mname}  F1={res[1]:.3f}', fontsize=9)

fig.tight_layout()
plt.savefig(f'{CHARTS_DIR}/08_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'[Chart 8] Saved → {CHARTS_DIR}/08_confusion_matrices.png')

# ── Data table for Chart 8
print('\n[Chart 8] DATA TABLE — F1/Precision/Recall per Type')
print(f'  {"Type":<22} {"Model":<12} {"Threshold":>10} {"F1":>8} {"Precision":>10} {"Recall":>8} {"Accuracy":>10}')
print('  ' + '-'*85)
for folder, label in SOURCE_FOLDERS.items():
    for res, mname in [(results_ft[folder],'Fine-tuned'), (results_orig[folder],'Original')]:
        print(f'  {label:<22} {mname:<12} {res[0]:>10.2f} {res[1]:>8.4f} {res[2]:>10.4f} {res[3]:>8.4f} {res[4]:>10.4f}')
print(f'\n  Explanation:')
print(f'  - Threshold: cosine similarity cutoff to classify same/different person.')
print(f'  - F1: harmonic mean of precision+recall. Higher=better overall discrimination.')
print(f'  - Precision: of predicted "same person" pairs, % actually same.')
print(f'  - Recall: of actual same-person pairs, % correctly identified as same.')
print(f'  - Compare Fine-tuned vs Original to see if training improved discrimination.')

# %% Cell 17 — Chart 9: F1/Precision/Recall comparison — FT vs Original
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Fine-tuned vs Original buffalo_l — Per-Type Metrics', fontsize=13, fontweight='bold')

type_labels_short = [SOURCE_FOLDERS[f] for f in SOURCE_FOLDERS]
x = np.arange(len(SOURCE_FOLDERS)); width = 0.35

for ax, (mname, midx) in zip(axes, [('F1 Score',1),('Precision',2),('Recall',3)]):
    ft_vals   = [results_ft[f][midx]   for f in SOURCE_FOLDERS]
    orig_vals = [results_orig[f][midx] for f in SOURCE_FOLDERS]
    b1 = ax.bar(x-width/2, ft_vals,   width, label='Fine-tuned',
                color=[FOLDER_COLORS[f] for f in SOURCE_FOLDERS], edgecolor='#aaaaaa', alpha=0.9)
    b2 = ax.bar(x+width/2, orig_vals, width, label='Original',
                color='#b0b0b0', edgecolor='#aaaaaa', alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(type_labels_short, rotation=25, ha='right', fontsize=8)
    ax.set_title(mname); ax.set_ylim(0, 1.15); ax.legend(fontsize=8)
    for bar, val in zip(list(b1)+list(b2), ft_vals+orig_vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                f'{val:.3f}', ha='center', va='bottom', fontsize=7)

fig.tight_layout()
plt.savefig(f'{CHARTS_DIR}/09_model_comparison_metrics.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'[Chart 9] Saved → {CHARTS_DIR}/09_model_comparison_metrics.png')

# %% Cell 18 — Chart 10: Separation gap per type
fig, ax = plt.subplots(figsize=(11, 5))
ft_gaps   = [sum(same_by_folder[f])/max(len(same_by_folder[f]),1)
             - sum(diff_by_folder[f])/max(len(diff_by_folder[f]),1) for f in SOURCE_FOLDERS]
orig_gaps = [sum(same_by_folder_orig[f])/max(len(same_by_folder_orig[f]),1)
             - sum(diff_by_folder_orig[f])/max(len(diff_by_folder_orig[f]),1) for f in SOURCE_FOLDERS]
x = np.arange(len(SOURCE_FOLDERS)); width = 0.35
b1 = ax.bar(x-width/2, ft_gaps,   width, label='Fine-tuned',
            color=[FOLDER_COLORS[f] for f in SOURCE_FOLDERS], edgecolor='#aaaaaa', alpha=0.9)
b2 = ax.bar(x+width/2, orig_gaps, width, label='Original',
            color='#b0b0b0', edgecolor='#aaaaaa', alpha=0.85)
ax.axhline(0.3, color='#1D6B36', linestyle='--', linewidth=1.2, alpha=0.8, label='Target gap=0.3')
ax.set_xticks(x); ax.set_xticklabels(type_labels_short, rotation=20, ha='right')
ax.set_title('Embedding Separation Gap per Type (higher = better)', fontsize=12, fontweight='bold')
ax.set_ylabel('Separation Gap'); ax.legend()
for bar in list(b1)+list(b2):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)
fig.tight_layout()
plt.savefig(f'{CHARTS_DIR}/10_separation_gap.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'[Chart 10] Saved → {CHARTS_DIR}/10_separation_gap.png')

# ── Data table for Chart 10
print('\n[Chart 10] DATA TABLE — Separation Gap Summary')
print(f'  {"Type":<22} {"FT Gap":>10}  {"Orig Gap":>10}  {"Improvement":>12}')
print('  ' + '-'*58)
for folder, label in SOURCE_FOLDERS.items():
    fg = (sum(same_by_folder[folder])/max(len(same_by_folder[folder]),1)
          - sum(diff_by_folder[folder])/max(len(diff_by_folder[folder]),1))
    og = (sum(same_by_folder_orig[folder])/max(len(same_by_folder_orig[folder]),1)
          - sum(diff_by_folder_orig[folder])/max(len(diff_by_folder_orig[folder]),1))
    print(f'  {label:<22} {fg:>10.3f}  {og:>10.3f}  {fg-og:>+12.3f}')
print(f'\n  Explanation: Gap = avg(same-person cosine) − avg(diff-person cosine).')
print(f'  Positive improvement means fine-tuning helped. Target gap > 0.3.')
print(f'  Negative improvement (worse than original) means more training needed.')

# %% Cell 19 — Chart 11: Cosine similarity matrix heatmap (val identities)
import seaborn as sns

HEATMAP_N = 10   # identities per folder in matrix
all_embs, all_labels_hm = [], []

for folder, label in SOURCE_FOLDERS.items():
    for fid in val_face_ids_list[:HEATMAP_N]:
        fpath = folder_face_map[folder].get(fid)
        if not fpath: continue
        try:
            emb = get_embedding_ft(fpath)
            all_embs.append(emb.numpy())
            all_labels_hm.append(f'{label[:5]}-{fid}')
        except Exception:
            pass

if len(all_embs) > 1:
    E = np.stack(all_embs)
    E_norm = E / (np.linalg.norm(E, axis=1, keepdims=True)+1e-8)
    cos_matrix = E_norm @ E_norm.T

    fig_size = max(12, len(all_embs)//2)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size*0.8))
    sns.heatmap(cos_matrix, ax=ax, xticklabels=all_labels_hm, yticklabels=all_labels_hm,
                cmap='RdYlGn', vmin=-0.2, vmax=1.0,
                annot=(len(all_embs)<=30), fmt='.2f', annot_kws={'size':6},
                linewidths=0.3, linecolor='#cccccc')
    ax.set_title('Cosine Similarity Matrix — Val Identities (Fine-tuned)\n'
                 'Blocks of same face(N) across types should be bright green',
                 fontsize=11, fontweight='bold')
    plt.xticks(rotation=45, ha='right', fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    fig.tight_layout()
    plt.savefig(f'{CHARTS_DIR}/11_cosine_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f'[Chart 11] Saved → {CHARTS_DIR}/11_cosine_matrix.png')

# %% Cell 20 — Chart 12: t-SNE embedding visualization
from sklearn.manifold import TSNE

if len(all_embs) >= 6:
    print('[t-SNE] Computing...')
    tsne   = TSNE(n_components=2, perplexity=min(30, len(all_embs)-1), random_state=42, n_iter=1000)
    coords = tsne.fit_transform(np.stack(all_embs))

    fig, ax = plt.subplots(figsize=(13, 9))
    folder_label_list = list(SOURCE_FOLDERS.keys())
    for i, (label_hm, coord) in enumerate(zip(all_labels_hm, coords)):
        folder_key = next((f for f, lbl in SOURCE_FOLDERS.items() if label_hm.startswith(lbl[:5])), None)
        color  = FOLDER_COLORS.get(folder_key, 'gray')
        ax.scatter(*coord, c=color, s=70, alpha=0.85, edgecolors='white', linewidths=0.5)
        ax.annotate(label_hm, coord, fontsize=6, alpha=0.7, xytext=(4,4), textcoords='offset points')

    patches = [mpatches.Patch(color=FOLDER_COLORS[f], label=SOURCE_FOLDERS[f]) for f in SOURCE_FOLDERS]
    ax.legend(handles=patches, fontsize=9, title='Image Type')
    ax.set_title('t-SNE Embedding Visualization — Val Identities\n'
                 'Same face(N) across all 6 types should cluster together',
                 fontsize=11, fontweight='bold')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plt.savefig(f'{CHARTS_DIR}/12_tsne_embeddings.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f'[Chart 12] Saved → {CHARTS_DIR}/12_tsne_embeddings.png')

# %% Cell 21 — Chart 13: Input vs Output cosine similarity (within pipeline)
# Shows how well fine-tuned model links each input with its processed output
# GFPGAN_input↔GFPGAN_output, Pix2Pix_input↔Pix2Pix_output, SAM_input↔SAM_output

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle('Input↔Output Cosine Similarity per Pipeline\n(Same identity, different processing)',
             fontsize=13, fontweight='bold')

for ax, (pipe, (f_in, f_out)) in zip(axes, {
    'GFPGAN\n(Blur→Unblurred)':   ('GFPGAN_input','GFPGAN_output'),
    'Pix2Pix\n(Sketch→Portrait)': ('Pix2Pix_input','Pix2Pix_output'),
    'SAM\n(Normal→Aged)':         ('SAM_input','SAM_output'),
}.items()):
    io_sims_ft   = []
    io_sims_orig = []
    for fid in val_face_ids_list[:50]:
        pa = folder_face_map[f_in].get(fid)
        pb = folder_face_map[f_out].get(fid)
        if not pa or not pb: continue
        try:
            io_sims_ft.append(cosine_sim(get_embedding_ft(pa),   get_embedding_ft(pb)))
            io_sims_orig.append(cosine_sim(get_embedding_orig(pa), get_embedding_orig(pb)))
        except Exception:
            pass
    if io_sims_ft:
        ax.hist(io_sims_ft,   bins=15, alpha=0.75, color='#1A5FB4', label=f'FT  avg={sum(io_sims_ft)/len(io_sims_ft):.3f}',   density=True)
        ax.hist(io_sims_orig, bins=15, alpha=0.75, color='#b0b0b0', label=f'Orig avg={sum(io_sims_orig)/len(io_sims_orig):.3f}', density=True)
    ax.axvline(0.3, color='#555555', linestyle='--', linewidth=1, alpha=0.7)
    ax.set_title(pipe, fontsize=10); ax.set_xlabel('Cosine Similarity'); ax.set_ylabel('Density')
    ax.legend(fontsize=8)

fig.tight_layout()
plt.savefig(f'{CHARTS_DIR}/13_input_output_similarity.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'[Chart 13] Saved → {CHARTS_DIR}/13_input_output_similarity.png')

# ── Data table for Chart 13
print('\n[Chart 13] DATA TABLE — Input↔Output Cosine Similarity')
print(f'  {"Pipeline":<30} {"FT avg":>8}  {"Orig avg":>9}  {"Improvement":>12}')
print('  ' + '-'*65)
for pipe_label, (f_in, f_out) in {
    'GFPGAN (Blur→Unblurred)'   : ('GFPGAN_input',  'GFPGAN_output'),
    'Pix2Pix (Sketch→Portrait)' : ('Pix2Pix_input', 'Pix2Pix_output'),
    'SAM (Normal→Aged)'         : ('SAM_input',      'SAM_output'),
}.items():
    io_ft=[]; io_orig=[]
    for fid in val_face_ids_list[:50]:
        pa=folder_face_map[f_in].get(fid); pb=folder_face_map[f_out].get(fid)
        if not pa or not pb: continue
        try:
            io_ft.append(cosine_sim(get_embedding_ft(pa), get_embedding_ft(pb)))
            io_orig.append(cosine_sim(get_embedding_orig(pa), get_embedding_orig(pb)))
        except Exception: pass
    if io_ft:
        ft_a=sum(io_ft)/len(io_ft); or_a=sum(io_orig)/max(len(io_orig),1)
        print(f'  {pipe_label:<30} {ft_a:>8.3f}  {or_a:>9.3f}  {ft_a-or_a:>+12.3f}')
print(f'\n  Explanation: Measures how similar the model thinks input and output')
print(f'  images of the same person are (e.g. Blur vs Unblurred of face N).')
print(f'  Higher = model correctly links the pair as same identity.')
print(f'  This is the most direct measure of cross-domain recognition quality.')

# %% Cell 22 — Chart 14: Stage 3 — Final 6×6 Folder Relationship Heatmap (FT vs Orig vs Delta)
# Computes avg cosine similarity between EVERY pair of folder types for the same
# person across all val identities.  Shows the full learned relationship matrix.

N_HM = min(40, len(val_face_ids_list))
_fkeys_hm   = list(SOURCE_FOLDERS.keys())
_flabels_hm = [SOURCE_FOLDERS[f] for f in _fkeys_hm]

mat_ft    = np.zeros((6, 6))
mat_orig  = np.zeros((6, 6))
mat_cnt   = np.zeros((6, 6))

for fid in val_face_ids_list[:N_HM]:
    for i, fa in enumerate(_fkeys_hm):
        for j, fb in enumerate(_fkeys_hm):
            pa = folder_face_map[fa].get(fid)
            pb = folder_face_map[fb].get(fid)
            if not pa or not pb: continue
            try:
                mat_ft[i, j]   += cosine_sim(get_embedding_ft(pa),   get_embedding_ft(pb))
                mat_orig[i, j] += cosine_sim(get_embedding_orig(pa), get_embedding_orig(pb))
                mat_cnt[i, j]  += 1
            except Exception:
                pass

mat_ft   = np.where(mat_cnt > 0, mat_ft   / np.maximum(mat_cnt, 1), 0.0)
mat_orig = np.where(mat_cnt > 0, mat_orig / np.maximum(mat_cnt, 1), 0.0)
mat_delta = mat_ft - mat_orig

fig, axes = plt.subplots(1, 3, figsize=(21, 6))
fig.suptitle('Stage 3 — Final 6×6 Folder Relationship Heatmap\n'
             'Avg cosine similarity between every folder-type pair of the same person',
             fontsize=13, fontweight='bold')

for ax, mat, title, vmin, vmax, cmap, fmt in [
    (axes[0], mat_ft,    'Fine-tuned (Final)',     0.0,  1.0,  'RdYlGn', '.2f'),
    (axes[1], mat_orig,  'Original buffalo_l',     0.0,  1.0,  'RdYlGn', '.2f'),
    (axes[2], mat_delta, 'Improvement (FT − Orig)',-0.2, 0.6,  'RdYlGn', '+.2f'),
]:
    sns.heatmap(mat, ax=ax,
                xticklabels=_flabels_hm, yticklabels=_flabels_hm,
                cmap=cmap, vmin=vmin, vmax=vmax,
                annot=True, fmt=fmt, annot_kws={'size': 8},
                linewidths=0.5, linecolor='#cccccc')
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right', fontsize=8)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)

fig.tight_layout()
plt.savefig(f'{CHARTS_DIR}/14_folder_relationship_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'[Chart 14] Saved → {CHARTS_DIR}/14_folder_relationship_heatmap.png')

# ── Data table for Chart 14
print('\n[Chart 14] DATA TABLE — Final 6×6 Folder Relationship (Fine-tuned)')
header = f'  {"":>16}' + ''.join(f'{l:>14}' for l in _flabels_hm)
print(header); print('  ' + '-' * (16 + 14*6))
for i, row_label in enumerate(_flabels_hm):
    row = f'  {row_label:<16}' + ''.join(f'{mat_ft[i,j]:>14.3f}' for j in range(6))
    print(row)
print(f'\n[Chart 14] DATA TABLE — Improvement (FT − Original)')
print(header); print('  ' + '-' * (16 + 14*6))
for i, row_label in enumerate(_flabels_hm):
    row = f'  {row_label:<16}' + ''.join(f'{mat_delta[i,j]:>+14.3f}' for j in range(6))
    print(row)
print(f'\n  Explanation: Diagonal = self-similarity (always 1.0).')
print(f'  Bright green off-diagonal = model strongly links those two folder types.')
print(f'  Cold/dark cells = model still struggles to bridge that domain gap.')
print(f'  Improvement matrix shows where fine-tuning had the largest effect.')
print(f'  Target: all off-diagonal cells > 0.4 (confident cross-domain recognition).')

# %% Cell 23 — Chart 15: Stage 4 — Folder Relationship Network Graph (edge-weight chord)
# Visualises the final folder relationship as a weighted network — node size = avg
# self-similarity, edge thickness = avg cross-type cosine for same person.

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle('Stage 4 — Folder Relationship Network Graph\n'
             'Edge thickness = avg cosine similarity (same person, FT model)\n'
             'Left: Fine-tuned   Right: Original buffalo_l',
             fontsize=12, fontweight='bold')

angles_net = [2 * np.pi * i / 6 - np.pi / 2 for i in range(6)]
pos_net = {f: (np.cos(a), np.sin(a)) for f, a in zip(_fkeys_hm, angles_net)}

for ax, mat, title in [(axes[0], mat_ft, 'Fine-tuned'), (axes[1], mat_orig, 'Original buffalo_l')]:
    ax.set_xlim(-1.7, 1.7); ax.set_ylim(-1.7, 1.7); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(title, fontsize=11, fontweight='bold')

    # Draw edges (skip diagonal)
    drawn_edges = set()
    for i, fa in enumerate(_fkeys_hm):
        for j, fb in enumerate(_fkeys_hm):
            if i >= j: continue
            key = (min(i,j), max(i,j))
            if key in drawn_edges: continue
            drawn_edges.add(key)
            sim = mat[i, j]
            lw    = max(0.3, sim * 6)      # thickness ∝ cosine
            alpha = max(0.15, sim * 0.9)
            is_pipe = (fa, fb) in pipeline_pairs_set or (fb, fa) in pipeline_pairs_set
            color = '#4C8EE8' if is_pipe else '#cccccc'
            x0, y0 = pos_net[fa]; x1, y1 = pos_net[fb]
            ax.plot([x0, x1], [y0, y1], color=color, linewidth=lw, alpha=alpha, zorder=1)
            mx, my = (x0+x1)/2, (y0+y1)/2
            ax.text(mx, my, f'{sim:.2f}', ha='center', va='center',
                    fontsize=6, color='#333333', alpha=0.9,
                    bbox=dict(boxstyle='round,pad=0.1', facecolor='#ffffff', alpha=0.8, edgecolor='#bbbbbb'))

    # Draw nodes
    for f, label in zip(_fkeys_hm, _flabels_hm):
        x, y = pos_net[f]
        ax.scatter(x, y, s=600, c=FOLDER_COLORS[f], zorder=3, edgecolors='white', linewidths=1.5)
        ox, oy = x * 0.38, y * 0.38
        ax.text(x + ox, y + oy, label, ha='center', va='center', fontsize=7.5,
                fontweight='bold', color='#111111',
                bbox=dict(boxstyle='round,pad=0.25', facecolor=FOLDER_COLORS[f],
                          alpha=0.85, edgecolor='#888888', linewidth=0.8))

pipeline_p = mpatches.Patch(color='#4C8EE8', label='Same-pipeline pair')
cross_p    = mpatches.Patch(color='#cccccc', label='Cross-pipeline pair')
fig.legend(handles=[pipeline_p, cross_p], loc='lower center', ncol=2, fontsize=9)
fig.tight_layout(rect=[0, 0.04, 1, 1])
plt.savefig(f'{CHARTS_DIR}/15_folder_network_graph.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'[Chart 15] Saved → {CHARTS_DIR}/15_folder_network_graph.png')

# ── Data table for Chart 15
print('\n[Chart 15] DATA TABLE — Edge Weights (Avg Cosine, Same Person)')
print(f'  {"Pair":<30}  {"FT cosine":>10}  {"Orig cosine":>12}  {"Improvement":>12}  {"Type":>15}')
print('  ' + '-'*84)
from itertools import combinations as _comb4
for i, fa in enumerate(_fkeys_hm):
    for j, fb in enumerate(_fkeys_hm):
        if i >= j: continue
        la = SOURCE_FOLDERS[fa]; lb = SOURCE_FOLDERS[fb]
        is_p = (fa, fb) in pipeline_pairs_set or (fb, fa) in pipeline_pairs_set
        ptype = 'Same-pipeline' if is_p else 'Cross-pipeline'
        print(f'  {la:<14} ↔ {lb:<14}  {mat_ft[i,j]:>10.3f}  {mat_orig[i,j]:>12.3f}  '
              f'{mat_delta[i,j]:>+12.3f}  {ptype:>15}')
print(f'\n  Explanation: Edge weight = how well the model links two image types')
print(f'  of the same person. Thick blue edges = strong same-pipeline links.')
print(f'  Thin grey edges = weaker cross-pipeline links (harder domain gap).')
print(f'  Improvement column shows where fine-tuning helped most.')

# %% Cell 24 — ONNX Export
backbone_export = Backbone(drop_ratio=0.0)
state_dict = torch.load(OUTPUT_PATH, map_location='cpu')
backbone_export.load_state_dict(state_dict)
backbone_export.eval()

total_params = sum(p.numel() for p in backbone_export.parameters())
print(f'[Export] Parameters: {total_params:,}  ({total_params*4/1e6:.1f} MB)')

# Get original InsightFace I/O names
_orig_in_name  = _orig_sess.get_inputs()[0].name    # e.g. 'input.1'
_orig_out_name = _orig_sess.get_outputs()[0].name   # e.g. '683' (numeric — invalid for new torch.onnx)
print(f'[Export] Original buffalo_l input:  {_orig_in_name!r}')
print(f'[Export] Original buffalo_l output: {_orig_out_name!r}')

# Use a valid temp output name for export, then rename via onnx post-processing
_export_out_name = 'embedding_output'
dummy_input = torch.randn(1, 3, 112, 112)

torch.onnx.export(
    backbone_export, dummy_input, ONNX_OUTPUT_PATH,
    input_names  = [_orig_in_name],
    output_names = [_export_out_name],
    dynamic_axes = {
        _orig_in_name     : {0: 'batch_size'},
        _export_out_name  : {0: 'batch_size'},
    },
    opset_version      = 11,
    do_constant_folding = True,
    export_params      = True,
    dynamo             = False,
)
print(f'[Export] Saved (temp names): {ONNX_OUTPUT_PATH}')

# Post-process: rename output node to match InsightFace's expected name
# This ensures face_app.get() uses our weights transparently
import onnx as _onnx
_model = _onnx.load(ONNX_OUTPUT_PATH)

# Rename the output if InsightFace expects a specific name
if _orig_out_name != _export_out_name:
    for node in _model.graph.node:
        for i, out in enumerate(node.output):
            if out == _export_out_name:
                node.output[i] = _orig_out_name
    for i, out in enumerate(_model.graph.output):
        if out.name == _export_out_name:
            _model.graph.output[i].CopyFrom(
                _onnx.helper.make_tensor_value_info(
                    _orig_out_name, _onnx.TensorProto.FLOAT, [None, 512]))
    _onnx.save(_model, ONNX_OUTPUT_PATH)
    print(f'[Export] Output renamed: {_export_out_name!r} → {_orig_out_name!r}')

print(f'[Export] Final size: {os.path.getsize(ONNX_OUTPUT_PATH)/1e6:.1f} MB')

# Verify
_new_sess = ort.InferenceSession(ONNX_OUTPUT_PATH,
                                  providers=['CUDAExecutionProvider','CPUExecutionProvider'])
_test_in  = np.random.randn(1, 3, 112, 112).astype(np.float32)
_new_out  = _new_sess.run(None, {_orig_in_name: _test_in})[0]
_norm     = float(np.linalg.norm(_new_out[0]))
print(f'[Export] ✓ Output shape: {_new_out.shape}  L2 norm={_norm:.4f}  (should be ≈1.0)')
print('[Export] ONNX export complete.')

# %% Cell 25 — Final Summary
print('\n' + '='*65)
print('  TRAINING COMPLETE — SUMMARY')
print('='*65)
print(f'  Epochs          : {EPOCHS}')
print(f'  Identities      : {len(shared_face_ids)}')
print(f'  Image types     : 6  ({", ".join(SOURCE_FOLDERS.values())})')
print(f'  Total images    : {len(shared_face_ids)*6}')
print(f'  Best train loss : {best_loss:.4f}')
print(f'  Final val acc   : {history[-1]["val_acc"]:.1f}%')
print()
print('  Per-type final accuracy:')
for folder, label in SOURCE_FOLDERS.items():
    print(f'    {label:<22}: {history[-1]["val_acc_by_folder"][folder]:.1f}%')
print()
print('  Charts saved to /kaggle/working/charts/:')
chart_index = [
    # ── Stage 1: Data Structure (before training) ─────────────────────────
    '01_dataset_structure         — Images per folder + pipeline breakdown',
    '02_pipeline_pairs            — Input→Output pair illustration per pipeline',
    '02b_identity_relationship_web— Stage 1: Identity hexagon web (3 vs 15 pairs)',
    '03_train_val_split           — Train/val split per type',
    # ── Stage 2: During Training ───────────────────────────────────────────
    '04_loss_accuracy_lr          — Loss + per-folder accuracy + LR over epochs',
    '04b_pipeline_accuracy        — Stage 2: Per-pipeline input↔output accuracy over epochs',
    '04c_relationship_evolution   — Stage 2: 6×6 folder relationship at key epoch snapshots',
    '05_final_accuracy_per_type   — Bar chart of final cross-type accuracy per folder',
    # ── Stage 3: Post-training Cosine Evaluation ───────────────────────────
    '06_cosine_distribution       — Cosine sim histograms per type (FT vs Orig)',
    '07_cosine_boxplot            — Box plots FT vs Original all 6 types',
    '08_confusion_matrices        — F1/confusion per type (FT vs Original)',
    '09_model_comparison_metrics  — F1/Precision/Recall comparison bar chart',
    '10_separation_gap            — Embedding gap per type (FT vs Original)',
    '11_cosine_matrix             — NxN cosine heatmap across val identities',
    '12_tsne_embeddings           — t-SNE 2D cluster plot colored by type',
    '13_input_output_similarity   — Input↔Output cosine per pipeline (histogram)',
    # ── Stage 3: Final Folder Relationship ────────────────────────────────
    '14_folder_relationship_heatmap— Stage 3: Final 6×6 folder cosine matrix (FT/Orig/Delta)',
    # ── Stage 4: FT vs Original Comparison ────────────────────────────────
    '15_folder_network_graph      — Stage 4: Weighted network graph of folder relationships',
]
for c in chart_index:
    print(f'    {c}')
print()
print('  Output files:')
print(f'    {OUTPUT_PATH}')
print(f'    {ONNX_OUTPUT_PATH}  ← set as ARCFACE_MODEL_PATH in server')
print('='*65)
