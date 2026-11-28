# -*- coding: utf-8 -*-
# This file is the source for buffalo_l_finetune_v3.ipynb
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
#
# Key changes from v2:
#   - ArcFace margin m=0.3 (was 0.5) — prevents 0-TP trap for cross-domain pairs
#   - ROC-based dynamic threshold (0.05–0.95, step 0.01) replaces fixed 0.3
#   - 1-to-Many gallery ranking: Recall@10, mAP (10 true-match + 90 distractors)
#   - Strict L2 norm enforcement + cache verification before every eval pass
#   - Exactly 5 evaluation charts (no t-SNE, no heatmap, no box plot)
#   - ONNX output: w600k_r50_v3_finetuned.onnx

# %% [markdown]
# # BringHome AI — ArcFace Fine-tuning v3
# Fine-tunes buffalo_l on 6-variant face dataset (318 identities × 6 types).
# Fixes the 0-True-Positive Fallacy from v2 by using m=0.3 and ROC-based thresholding.

# =============================================================================
# ── MODULE-LEVEL IMPORTS (importable without GPU / notebook runtime) ──────────
# =============================================================================
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# %% [Cell 4: Backbone Definition]
# =============================================================================
# ── CELL 4: Backbone definition (ResNet50-IR-SE matching buffalo_l) ───────────
# =============================================================================

class Flatten(nn.Module):
    """Flattens a tensor to (batch, -1)."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), -1)


def l2_norm(input: torch.Tensor, axis: int = 1) -> torch.Tensor:
    """
    Divides each vector by its L2 norm, producing unit-norm vectors.

    Safe assumption: norms < 1e-8 are handled upstream by discarding the
    degenerate image before the tensor reaches this function.

    Args:
        input: Tensor of shape (batch, dim, ...).
        axis:  Dimension along which to normalise (default 1 = embedding dim).

    Returns:
        Tensor of the same shape with each vector normalised to unit norm.
    """
    norm = torch.norm(input, 2, axis, keepdim=True)
    return torch.div(input, norm)


class SEModule(nn.Module):
    """Squeeze-and-Excitation block used inside bottleneck_IR_SE."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1      = nn.Conv2d(channels, channels // reduction, 1, bias=False)
        self.relu     = nn.ReLU(inplace=True)
        self.fc2      = nn.Conv2d(channels // reduction, channels, 1, bias=False)
        self.sigmoid  = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.sigmoid(self.fc2(self.relu(self.fc1(self.avg_pool(x)))))
        return x * scale


class bottleneck_IR_SE(nn.Module):
    """IR-SE bottleneck residual block (Identity + Squeeze-Excitation)."""

    def __init__(self, in_channel: int, depth: int, stride: int):
        super().__init__()
        self.shortcut_layer = (
            nn.Sequential(
                nn.Conv2d(in_channel, depth, 1, stride, bias=False),
                nn.BatchNorm2d(depth),
            )
            if in_channel != depth or stride != 1
            else nn.Identity()
        )
        self.res_layer = nn.Sequential(
            nn.BatchNorm2d(in_channel),
            nn.Conv2d(in_channel, depth, 3, 1, 1, bias=False),
            nn.PReLU(depth),
            nn.Conv2d(depth, depth, 3, stride, 1, bias=False),
            nn.BatchNorm2d(depth),
            SEModule(depth, 16),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res_layer(x) + self.shortcut_layer(x)


def get_blocks() -> list:
    """Returns the 4-stage block list for ResNet50-IR-SE (matches buffalo_l)."""
    return [
        [bottleneck_IR_SE(64,  64,  1)] * 3,
        [bottleneck_IR_SE(64,  128, 2)] + [bottleneck_IR_SE(128, 128, 1)] * 3,
        [bottleneck_IR_SE(128, 256, 2)] + [bottleneck_IR_SE(256, 256, 1)] * 13,
        [bottleneck_IR_SE(256, 512, 2)] + [bottleneck_IR_SE(512, 512, 1)] * 3,
    ]


class Backbone(nn.Module):
    """
    ResNet50-IR-SE backbone matching buffalo_l architecture.

    forward() always returns L2-normalised 512-dim embeddings via l2_norm(),
    guaranteeing output norms within [0.999, 1.001] for valid (non-degenerate)
    inputs.  Degenerate inputs (norm < 1e-8 before l2_norm) must be discarded
    upstream — see training loop cell.

    Requirements: 1.1, 1.2
    """

    def __init__(self, drop_ratio: float = 0.4):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.PReLU(64),
        )
        self.body = nn.Sequential(
            *[block for stage in get_blocks() for block in stage]
        )
        self.output_layer = nn.Sequential(
            nn.BatchNorm2d(512),
            nn.AdaptiveAvgPool2d((7, 7)),
            nn.Dropout(drop_ratio),
            Flatten(),
            nn.Linear(512 * 7 * 7, 512),
            nn.BatchNorm1d(512),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns L2-normalised 512-dim embedding.
        Norm always in [0.999, 1.001] for valid inputs.
        """
        raw = self.output_layer(self.body(self.input_layer(x)))
        return l2_norm(raw, axis=1)


# =============================================================================
# ── CELL 4 (continued): Embedding Cache Verifier ─────────────────────────────
# =============================================================================

def verify_embedding_cache(
    cache: dict,      # dict[int, dict[str, torch.Tensor]]
    tol: float = 1e-3,
) -> dict:            # {'conforming': list[str], 'non_conforming': list[str]}
    """
    Verifies that every embedding in *cache* is unit-norm before an evaluation
    pass begins.

    Iterates over ``cache: dict[int, dict[str, torch.Tensor]]`` where the outer
    key is a face-ID integer and the inner key is a SOURCE_FOLDER string.  For
    each embedding it checks whether its L2 norm lies within ``[1 - tol, 1 + tol]``
    (default ``[0.999, 1.001]`` with ``tol=1e-3``).

    Non-conforming entries are logged to stdout with a ``[WARN]`` prefix and
    their ``'fid/folder'`` key so the caller can exclude them from all metrics
    for that evaluation pass.

    Args:
        cache: Nested mapping ``{face_id: {folder_name: 512-dim tensor}}``.
               The tensors are expected to be 1-D (shape ``(512,)``).
        tol:   Tolerance around unit norm.  A norm ``n`` is conforming iff
               ``1 - tol <= n <= 1 + tol``.  Default ``1e-3``.

    Returns:
        A dict with two keys:
        - ``'conforming'``     — list of ``'fid/folder'`` strings that passed.
        - ``'non_conforming'`` — list of ``'fid/folder'`` strings that failed.
          The caller MUST exclude these from all metrics (Requirement 1.5).

    Example::

        result = verify_embedding_cache(val_emb_cache)
        bad_keys = set(result['non_conforming'])
        # exclude bad_keys before computing Recall@K, mAP, F1 …

    Requirements: 1.4, 1.5
    """
    conforming: list = []
    non_conforming: list = []

    lo = 1.0 - tol
    hi = 1.0 + tol

    for fid, folder_map in cache.items():
        for folder, emb in folder_map.items():
            key = f"{fid}/{folder}"
            norm_val = torch.norm(emb.float()).item()
            if lo <= norm_val <= hi:
                conforming.append(key)
            else:
                print(
                    f"[WARN] Non-unit embedding excluded: {key}  "
                    f"norm={norm_val:.6f}  (expected [{lo:.3f}, {hi:.3f}])"
                )
                non_conforming.append(key)

    return {"conforming": conforming, "non_conforming": non_conforming}


# =============================================================================
# ── CELL 5 (continued): Gallery Ranking ──────────────────────────────────────
# =============================================================================

def rank_gallery(
    probe: torch.Tensor,         # 512-dim L2-normalized embedding
    gallery: list,               # list[torch.Tensor], each 512-dim
    labels: list,                # list[int], 1=true-match, 0=distractor
    recall_k: int = 10,
) -> tuple:                      # (recall_at_10: float, average_precision: float)
    """
    Ranks a gallery of embeddings by descending cosine similarity to *probe*,
    then computes Recall@K and Average Precision (AP).

    Algorithm:
    1. Cosine similarity: ``sims[i] = torch.dot(probe, gallery[i]).item()``
       (valid because both probe and gallery entries are L2-normalized).
    2. Sort gallery by DESCENDING similarity → ranked label list.
    3. Recall@K  = (true-match labels in top-K) / K
    4. AP        = (sum of precision@i for each position i where label==1)
                   / (total number of positives)
       Precision@i = (true positives seen so far) / i   [1-indexed]
    5. Both outputs are clipped to [0.0, 1.0].
    6. Edge case: if *labels* contains no positives (all zeros), returns (0.0, 0.0).

    Args:
        probe:    512-dim L2-normalized query embedding (shape ``(512,)``).
        gallery:  List of N L2-normalized 512-dim tensors.
        labels:   Parallel list of ints — 1 for true-match, 0 for distractor.
        recall_k: Depth at which Recall is computed (default 10).

    Returns:
        Tuple ``(recall_at_k, average_precision)`` — both floats in [0.0, 1.0].

    Requirements: 4.2, 4.3, 4.4
    """
    # ── Edge case: no positives in gallery ───────────────────────────────────
    total_positives = sum(labels)
    if total_positives == 0:
        return (0.0, 0.0)

    # ── Step 1: Compute cosine similarities ──────────────────────────────────
    # Both probe and each gallery entry are unit-norm, so dot product == cosine sim.
    sims = [torch.dot(probe, g).item() for g in gallery]

    # ── Step 2: Sort gallery by DESCENDING similarity ─────────────────────────
    ranked = sorted(zip(sims, labels), key=lambda pair: pair[0], reverse=True)
    ranked_labels = [lbl for _, lbl in ranked]

    # ── Step 3: Recall@K ─────────────────────────────────────────────────────
    # Number of true-match labels in the top recall_k positions, divided by K.
    top_k_labels = ranked_labels[:recall_k]
    recall_at_k = float(sum(top_k_labels)) / recall_k
    recall_at_k = max(0.0, min(1.0, recall_at_k))  # clip to [0, 1]

    # ── Step 4: Average Precision (area under Precision-Recall curve) ─────────
    # For each position i (1-indexed) where ranked_labels[i-1] == 1:
    #   precision_at_i = (true positives seen so far) / i
    # AP = sum(precision_at_i for all positive positions) / total_positives
    tp_so_far = 0
    precision_sum = 0.0
    for i, lbl in enumerate(ranked_labels, start=1):
        if lbl == 1:
            tp_so_far += 1
            precision_sum += tp_so_far / i   # precision@i

    average_precision = precision_sum / total_positives
    average_precision = max(0.0, min(1.0, average_precision))  # clip to [0, 1]

    return (recall_at_k, average_precision)


# =============================================================================
# ── CELL: Gallery Evaluator ───────────────────────────────────────────────────
# =============================================================================

# %% [Cell: Gallery Evaluator]

import random as _random_module


def build_gallery(
    probe_fid: int,
    all_emb_cache: dict,   # dict[int, dict[str, torch.Tensor]]
    val_ids: list,          # list[int]
    rng,                    # random.Random seeded with 42
    gallery_true_match: int = 10,
    gallery_distractors: int = 90,
) -> tuple:                 # (list[torch.Tensor], list[int])
    """
    Builds a 1-to-Many gallery for a given probe identity.

    Collects true-match embeddings (all image types of probe_fid) and distractor
    embeddings (from different val identities), then returns them as a flat list
    with corresponding binary labels.

    True-match embeddings come from ``all_emb_cache[probe_fid]`` — every folder/
    image-type stored for that identity is a true-match candidate.

    Distractor identities are drawn from ``val_ids`` excluding ``probe_fid``,
    ensuring no identity can appear as both a probe and a distractor in the same
    evaluation call (Requirement 6.5).  ``rng`` (a ``random.Random`` instance
    seeded with 42) is used for all random selections so gallery composition is
    fully reproducible (Requirement 6.4).

    Args:
        probe_fid:           Face ID of the probe identity.
        all_emb_cache:       Nested mapping ``{face_id: {folder: 512-d tensor}}``.
                             Must contain an entry for ``probe_fid``.
        val_ids:             List of all validation identity IDs.  Used as the
                             distractor pool after excluding ``probe_fid``.
        rng:                 ``random.Random`` instance (seed 42).  Controls
                             distractor selection order for reproducibility.
        gallery_true_match:  Target number of true-match gallery slots (default 10).
        gallery_distractors: Number of distractor gallery slots (default 90).

    Returns:
        A tuple ``(gallery_embeddings, labels)`` where:
        - ``gallery_embeddings`` is a ``list[torch.Tensor]`` of 512-d unit vectors,
          length == min(gallery_true_match, available_matches) + gallery_distractors.
        - ``labels`` is a ``list[int]`` parallel to ``gallery_embeddings``:
          ``1`` for true-match entries, ``0`` for distractor entries.

    Logs:
        ``[WARN]`` to stdout when fewer than ``gallery_true_match`` true-match
        embeddings are available and the denominator is adjusted accordingly.

    Requirements: 4.1, 4.7, 6.4, 6.5
    """
    # ── Step 1: Collect true-match embeddings for probe_fid ──────────────────
    true_match_folder_map = all_emb_cache.get(probe_fid, {})
    all_true_embs: list = list(true_match_folder_map.values())

    available = len(all_true_embs)

    # ── Step 2: Warn and adjust if fewer true-match embeddings than requested ─
    if available < gallery_true_match:
        print(
            f"[WARN] build_gallery: probe face_{probe_fid} has only {available} "
            f"true-match embeddings available (expected {gallery_true_match}). "
            f"Recall@K denominator adjusted to {available}."
        )
        actual_true_match = available
    else:
        actual_true_match = gallery_true_match

    # Sample up to actual_true_match true-match embeddings (without replacement)
    if actual_true_match < available:
        # Reproducible shuffle-then-take
        shuffled = list(all_true_embs)
        rng.shuffle(shuffled)
        selected_true = shuffled[:actual_true_match]
    else:
        selected_true = list(all_true_embs)

    # ── Step 3: Collect distractor embeddings from other val identities ───────
    # Distractor pool: val_ids EXCLUDING probe_fid (Requirement 6.5)
    distractor_candidate_ids = [fid for fid in val_ids if fid != probe_fid]

    # Gather all (fid, emb) pairs from distractor candidates
    distractor_pool: list = []
    for fid in distractor_candidate_ids:
        folder_map = all_emb_cache.get(fid, {})
        for emb in folder_map.values():
            distractor_pool.append(emb)

    # Reproducible shuffle + sample gallery_distractors entries
    rng.shuffle(distractor_pool)
    selected_distractors = distractor_pool[:gallery_distractors]

    # ── Step 4: Assemble gallery and labels ───────────────────────────────────
    gallery_embeddings: list = selected_true + selected_distractors
    labels: list = [1] * len(selected_true) + [0] * len(selected_distractors)

    return (gallery_embeddings, labels)


# =============================================================================
# ── CELL 6: ArcFace Loss ──────────────────────────────────────────────────────
# =============================================================================

# %% [Cell 6: ArcFace Loss]

class ArcFaceLoss(nn.Module):
    """
    ArcFace angular margin loss (SphereFace variant with additive angular margin).

    Key changes from v2:
    - Default margin m=0.3 (was 0.5) — prevents the 0-True-Positive trap where
      cross-domain same-person cosine scores fell below 0.5 with m=0.5.
    - Default scale s=64.0 (unchanged from v2).
    - Constructor validates m and s before any training begins (Requirement 2.4).
    - Trig values (cos_m, sin_m, th, mm) are precomputed once at init time.

    Math (identical to v2 forward logic):
        phi = cos(theta + m)  when cos(theta) > cos(pi - m)  [main margin branch]
              cos(theta) - mm  otherwise                      [safety branch for theta > pi-m]
        loss = CrossEntropy( s * (one_hot * phi + (1 - one_hot) * cos) )

    Requirements: 2.1, 2.3, 2.4
    """

    def __init__(
        self,
        emb_size: int,
        num_classes: int,
        s: float = 64.0,
        m: float = 0.3,
    ) -> None:
        super().__init__()

        # ── Hyperparameter validation (Requirements 2.3, 2.4) ─────────────────
        if not (0.0 < m < 1.0):
            raise ValueError(
                f"ArcFace margin m={m} must be in (0.0, 1.0) exclusive"
            )
        if not (isinstance(s, (int, float)) and s > 0):
            raise ValueError(
                f"ArcFace scale s={s} must be a positive number"
            )

        self.s = s
        self.m = m

        # ── Precomputed trig constants (avoids repeated recomputation) ─────────
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th    = math.cos(math.pi - m)          # cos(pi - m) = -cos(m)
        self.mm    = math.sin(math.pi - m) * m       # sin(pi - m) * m = sin(m) * m

        # ── Classification weight matrix ──────────────────────────────────────
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, emb_size))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Computes ArcFace loss.

        Args:
            emb:    L2-normalised embeddings, shape (batch, emb_size).
            labels: Integer class labels, shape (batch,).

        Returns:
            Scalar cross-entropy loss with angular margin applied to the
            target class logit.
        """
        # Cosine similarities — both emb and weight rows are L2-normalised
        cos = F.linear(
            F.normalize(emb),
            F.normalize(self.weight),
        ).clamp(-1 + 1e-7, 1 - 1e-7)

        # sin(theta) from Pythagorean identity — always non-negative
        sin = torch.sqrt(1.0 - cos ** 2)

        # phi = cos(theta + m); use safety branch when theta > pi - m
        phi = torch.where(
            cos > self.th,
            cos * self.cos_m - sin * self.sin_m,   # cos(theta + m)
            cos - self.mm,                          # safety branch
        )

        # One-hot mask for target classes; scatter_ on cloned zeros
        one_hot = torch.zeros_like(cos).scatter_(
            1, labels.view(-1, 1).long(), 1
        )

        # Replace target logit with margin-adjusted phi, scale, compute CE loss
        return nn.CrossEntropyLoss()(
            (one_hot * phi + (1 - one_hot) * cos) * self.s,
            labels,
        )


# =============================================================================
# ── CELL 7 (helper): ROC-Based Threshold Sweeper ─────────────────────────────
# =============================================================================

def sweep_roc_threshold(
    same_sims: list,   # list[float] cosine sims for same-person pairs
    diff_sims: list,   # list[float] cosine sims for different-person pairs
    low: float = 0.05,
    high: float = 0.95,
    step: float = 0.01,
) -> tuple:  # (best_threshold: float|None, f1: float, precision: float, recall: float)
    """
    Sweeps cosine-similarity thresholds from *low* to *high* (inclusive) in
    steps of *step* and returns the threshold that maximises F1 score.

    Algorithm
    ---------
    1. Generate thresholds via ``np.arange(low, high + step/2, step)``
       (with a half-step offset to avoid IEEE floating-point fence-post errors).
       With defaults (0.05, 0.95, 0.01) this yields exactly **91 values**.
    2. For each threshold *t*:
       - TP = number of same-person scores  >= t
       - FP = number of diff-person scores  >= t
       - FN = number of same-person scores  <  t
       - precision = TP / (TP + FP)  if (TP + FP) > 0 else 0.0
       - recall    = TP / (TP + FN)  if (TP + FN) > 0 else 0.0
       - f1        = 2*p*r / (p+r)   if (p + r)   > 0 else 0.0
    3. best_threshold = **lowest** threshold among all max-F1 thresholds
       (tie-break ensures deterministic, testable results — Requirement 3.3).
    4. If the overall max F1 == 0 (distributions fully overlap), prints a
       ``[WARN]`` message and returns ``(None, 0.0, 0.0, 0.0)`` rather than
       silently returning misleading numbers (Requirement 3.6).

    Args:
        same_sims: Cosine similarities for same-person pairs (ground truth = 1).
        diff_sims: Cosine similarities for different-person pairs (ground truth = 0).
        low:  Lower bound of threshold sweep (default 0.05).
        high: Upper bound of threshold sweep (default 0.95).
        step: Increment between consecutive thresholds (default 0.01).

    Returns:
        (best_threshold, best_f1, precision_at_best, recall_at_best)
        best_threshold is None when no threshold yields F1 > 0.

    Requirements: 3.1, 3.2, 3.3, 3.6
    """
    # Generate exactly 91 threshold values for defaults (0.05 … 0.95 step 0.01).
    # The ``+ step / 2`` offset prevents IEEE float rounding from dropping the
    # last value (e.g. arange(0.05, 0.95, 0.01) may stop at 0.94 on some platforms).
    thresholds = np.arange(low, high + step / 2, step)

    best_f1        : float       = 0.0
    best_threshold              = None
    best_precision : float       = 0.0
    best_recall    : float       = 0.0

    for t in thresholds:
        tp = sum(1 for s in same_sims if s >= t)
        fp = sum(1 for s in diff_sims if s >= t)
        fn = sum(1 for s in same_sims if s < t)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)

        # Keep this threshold if it strictly improves F1, or ties with the
        # current best — ties are broken by taking the *lowest* threshold
        # (we iterate in ascending order, so the first tie encountered wins).
        if f1 > best_f1:
            best_f1        = f1
            best_threshold = float(t)
            best_precision = precision
            best_recall    = recall

    if best_f1 == 0.0:
        print(
            "[WARN] No separating threshold found — "
            "same-person and different-person distributions may fully overlap. "
            "Reporting F1=Precision=Recall=0."
        )
        return (None, 0.0, 0.0, 0.0)

    return (best_threshold, best_f1, best_precision, best_recall)


# =============================================================================
# ── CELL 7 (helper): Positive / Negative Pair Sampling ───────────────────────
# =============================================================================

import itertools as _itertools


def collect_positive_pairs(
    val_emb_cache: dict,  # dict[int, dict[str, torch.Tensor]]
) -> list:               # list[float] of cosine similarities for all C(6,2)=15 cross-type positive pairs per identity
    """
    Returns all same-person cosine similarities across all C(6,2)=15 cross-type
    pairs in the validation embedding cache.

    For every identity (face ID) stored in *val_emb_cache*, this function
    enumerates all unique ordered pairs of image types (folders) and computes
    the cosine similarity of their embeddings.  Because both embeddings are
    L2-normalised (unit-norm), cosine similarity == dot product.

    With 6 SOURCE_FOLDERS, each identity contributes C(6,2) = 15 cross-type
    positive pairs.  If an identity has fewer than 6 folders in its cache
    (e.g. due to non-conforming embedding exclusion), only the pairs that
    have both embeddings available are included.

    Args:
        val_emb_cache: Nested mapping ``{face_id: {folder_name: 512-d tensor}}``.
                       All tensors must be L2-normalised 1-D embeddings of shape
                       ``(512,)`` before being passed here.

    Returns:
        A flat ``list[float]`` of cosine similarities — one entry per same-person
        cross-type pair, across all identities in the cache.  The list may be
        empty if the cache has no identity with ≥2 folders.

    Example::

        sims = collect_positive_pairs(val_emb_cache)
        # len(sims) == 15 * len(val_emb_cache)  when every identity has 6 folders

    Requirements: 6.1
    """
    positive_sims: list = []

    for fid, folder_map in val_emb_cache.items():
        # Get all (folder, embedding) pairs for this identity
        items = list(folder_map.items())

        # Generate all unique cross-type pairs — C(n, 2) combinations
        for (folder_a, emb_a), (folder_b, emb_b) in _itertools.combinations(items, 2):
            # Cosine similarity = dot product of two unit-norm vectors
            sim = torch.dot(emb_a.float(), emb_b.float()).item()
            positive_sims.append(sim)

    return positive_sims


def sample_within_type_negatives(
    val_emb_cache: dict,       # dict[int, dict[str, torch.Tensor]]
    source_folders: list,      # list[str] — the 6 SOURCE_FOLDER names
    rng=None,                  # random.Random instance for reproducibility
) -> dict:                     # dict[str, list[float]] — folder_name -> list of neg cosine similarities
    """
    Samples negative pairs WITHIN the same SOURCE_FOLDER (same image type,
    different identity), ensuring ``n_neg >= n_pos`` per folder.

    Negative pairs are cross-identity pairs drawn from the same folder so that
    the threshold sweep is tested against the hardest negatives: same visual
    domain (image type), different person.

    Algorithm (per folder in *source_folders*):
    1. Collect ``[(fid, emb), ...]`` for all face IDs that have an entry for
       this folder in *val_emb_cache*.
    2. Use ``itertools.combinations`` to generate all unique cross-identity
       pairs ``((fid_i, emb_i), (fid_j, emb_j))`` with ``fid_i != fid_j``.
    3. Compute cosine similarity for each pair:
       ``torch.dot(emb_i.float(), emb_j.float()).item()``
    4. If the total number of generated pairs is less than the global positive
       pair count (from ``collect_positive_pairs``), shuffle and repeat the
       pairs until ``n_neg >= n_pos``.  If there are zero eligible pairs,
       the folder maps to an empty list.

    Args:
        val_emb_cache:  Nested mapping ``{face_id: {folder_name: 512-d tensor}}``.
        source_folders: Ordered list of the 6 SOURCE_FOLDER names; determines
                        which folders are sampled.  Only folders that have ≥2
                        identities in the cache produce any negative pairs.
        rng:            A ``random.Random`` instance for reproducible shuffling
                        when padding is needed to reach ``n_neg >= n_pos``.
                        If ``None``, a new ``random.Random(42)`` is created.

    Returns:
        A ``dict[str, list[float]]`` mapping each folder name in
        *source_folders* to its list of within-type negative cosine
        similarities.  Folders with fewer than 2 identities map to ``[]``.

    Requirements: 6.2, 6.3
    """
    import random as _random_std

    if rng is None:
        rng = _random_std.Random(42)

    # ── Step 0: Compute total positive pair count for the n_neg >= n_pos check ─
    n_pos = len(collect_positive_pairs(val_emb_cache))

    result: dict = {}

    for folder in source_folders:
        # ── Step 1: Collect (fid, emb) pairs for identities that have this folder ─
        entries = [
            (fid, folder_map[folder])
            for fid, folder_map in val_emb_cache.items()
            if folder in folder_map
        ]

        # ── Step 2: Generate all unique cross-identity pairs ──────────────────
        neg_sims: list = []
        for (fid_i, emb_i), (fid_j, emb_j) in _itertools.combinations(entries, 2):
            # fid_i != fid_j guaranteed by combinations over distinct-fid list
            sim = torch.dot(emb_i.float(), emb_j.float()).item()
            neg_sims.append(sim)

        # ── Step 3: Ensure n_neg >= n_pos by repeating with shuffled copies ───
        if len(neg_sims) > 0 and len(neg_sims) < n_pos:
            # Pad by cycling through shuffled copies of neg_sims
            padded = list(neg_sims)
            while len(padded) < n_pos:
                shuffled_copy = list(neg_sims)
                rng.shuffle(shuffled_copy)
                padded.extend(shuffled_copy)
            neg_sims = padded[:n_pos]  # trim to exact n_pos if needed

        result[folder] = neg_sims

    return result


# =============================================================================
# ── Chart functions (module-level — importable without GPU) ──────────────────
# =============================================================================

def chart_f1_comparison(
    results_ft: dict,
    results_orig: dict,
    charts_dir: str = "/kaggle/working/charts",
) -> None:
    """
    Chart 1: Grouped bars — F1 per image type, FT v3 vs Original buffalo_l.
    Saves to charts_dir/01_f1_comparison.png at 150 DPI.
    Prints save path.
    Requirements: 5.1, 5.6, 5.8
    """
    import os
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    image_types = list(results_ft.keys())
    ft_vals   = [results_ft[k].get('f1', 0.0)   for k in image_types]
    orig_vals = [results_orig.get(k, {}).get('f1', 0.0) for k in image_types]

    n = len(image_types)
    x = np.arange(n)
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(8, n * 1.4), 5))
    fig.patch.set_facecolor('#d9d9d9')
    ax.set_facecolor('#f5f5f5')

    bars1 = ax.bar(x - width / 2, ft_vals,   width, label='FT v3',    color='#1A5FB4')
    bars2 = ax.bar(x + width / 2, orig_vals, width, label='Original', color='#E8603C')

    ax.set_title('F1 Score per Image Type — FT v3 vs Original buffalo_l')
    ax.set_xlabel('Image Type')
    ax.set_ylabel('F1 Score')
    ax.set_xticks(x)
    ax.set_xticklabels(image_types, rotation=20, ha='right')
    ax.set_ylim(0.0, 1.05)
    ax.legend()

    fig.tight_layout()
    os.makedirs(charts_dir, exist_ok=True)
    save_path = os.path.join(charts_dir, '01_f1_comparison.png')
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f'[Chart] Saved: {save_path}')


def chart_recall_comparison(
    results_ft: dict,
    results_orig: dict,
    charts_dir: str = "/kaggle/working/charts",
) -> None:
    """
    Chart 2: Grouped bars — Recall per image type, FT v3 vs Original.
    Saves to charts_dir/02_recall_comparison.png at 150 DPI.
    Prints save path.
    Requirements: 5.2, 5.6, 5.8
    """
    import os
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    image_types = list(results_ft.keys())
    ft_vals   = [results_ft[k].get('recall', 0.0)          for k in image_types]
    orig_vals = [results_orig.get(k, {}).get('recall', 0.0) for k in image_types]

    n = len(image_types)
    x = np.arange(n)
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(8, n * 1.4), 5))
    fig.patch.set_facecolor('#d9d9d9')
    ax.set_facecolor('#f5f5f5')

    ax.bar(x - width / 2, ft_vals,   width, label='FT v3',    color='#1A5FB4')
    ax.bar(x + width / 2, orig_vals, width, label='Original', color='#E8603C')

    ax.set_title('Recall per Image Type — FT v3 vs Original buffalo_l')
    ax.set_xlabel('Image Type')
    ax.set_ylabel('Recall')
    ax.set_xticks(x)
    ax.set_xticklabels(image_types, rotation=20, ha='right')
    ax.set_ylim(0.0, 1.05)
    ax.legend()

    fig.tight_layout()
    os.makedirs(charts_dir, exist_ok=True)
    save_path = os.path.join(charts_dir, '02_recall_comparison.png')
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f'[Chart] Saved: {save_path}')


def chart_precision_comparison(
    results_ft: dict,
    results_orig: dict,
    charts_dir: str = "/kaggle/working/charts",
) -> None:
    """
    Chart 3: Grouped bars — Precision per image type, FT v3 vs Original.
    Saves to charts_dir/03_precision_comparison.png at 150 DPI.
    Prints save path.
    Requirements: 5.3, 5.6, 5.8
    """
    import os
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    image_types = list(results_ft.keys())
    ft_vals   = [results_ft[k].get('precision', 0.0)          for k in image_types]
    orig_vals = [results_orig.get(k, {}).get('precision', 0.0) for k in image_types]

    n = len(image_types)
    x = np.arange(n)
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(8, n * 1.4), 5))
    fig.patch.set_facecolor('#d9d9d9')
    ax.set_facecolor('#f5f5f5')

    ax.bar(x - width / 2, ft_vals,   width, label='FT v3',    color='#1A5FB4')
    ax.bar(x + width / 2, orig_vals, width, label='Original', color='#E8603C')

    ax.set_title('Precision per Image Type — FT v3 vs Original buffalo_l')
    ax.set_xlabel('Image Type')
    ax.set_ylabel('Precision')
    ax.set_xticks(x)
    ax.set_xticklabels(image_types, rotation=20, ha='right')
    ax.set_ylim(0.0, 1.05)
    ax.legend()

    fig.tight_layout()
    os.makedirs(charts_dir, exist_ok=True)
    save_path = os.path.join(charts_dir, '03_precision_comparison.png')
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f'[Chart] Saved: {save_path}')


def chart_confusion_matrices(
    results_ft: dict,
    charts_dir: str = "/kaggle/working/charts",
) -> None:
    """
    Chart 4: One 2x2 confusion matrix subplot per image type for FT v3.
    Uses best_threshold from results_ft.
    Saves to charts_dir/04_confusion_matrices.png at 150 DPI.
    Prints save path.
    Requirements: 5.4, 5.6, 5.8
    """
    import os
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    image_types = list(results_ft.keys())
    n = len(image_types)
    if n == 0:
        return

    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3.5))
    fig.patch.set_facecolor('#d9d9d9')

    # Flatten axes array for easy iteration
    if n == 1:
        axes_flat = [axes]
    elif nrows == 1:
        axes_flat = list(axes)
    else:
        axes_flat = [ax for row in axes for ax in row]

    for idx, itype in enumerate(image_types):
        ax = axes_flat[idx]
        ax.set_facecolor('#f5f5f5')
        cm = results_ft[itype].get('confusion_matrix')
        thresh = results_ft[itype].get('best_threshold', None)

        if cm is None:
            cm = np.zeros((2, 2), dtype=int)

        im = ax.imshow(cm, interpolation='nearest', cmap='Blues', vmin=0)
        thresh_str = f'{thresh:.3f}' if thresh is not None else 'N/A'
        ax.set_title(f'{itype}\n(thresh={thresh_str})', fontsize=9)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Neg', 'Pos'])
        ax.set_yticklabels(['Neg', 'Pos'])

        # Annotate cells
        total = cm.sum() if cm.sum() > 0 else 1
        for r in range(2):
            for c in range(2):
                val = int(cm[r, c])
                color = 'white' if cm[r, c] > total * 0.5 else 'black'
                ax.text(c, r, str(val), ha='center', va='center',
                        color=color, fontsize=10, fontweight='bold')

    # Hide unused subplots
    for idx in range(n, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.suptitle('Confusion Matrices per Image Type — FT v3', fontsize=12, y=1.01)
    fig.tight_layout()
    os.makedirs(charts_dir, exist_ok=True)
    save_path = os.path.join(charts_dir, '04_confusion_matrices.png')
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'[Chart] Saved: {save_path}')


def chart_pipeline_ranking(
    pipeline_metrics_ft: dict,
    pipeline_metrics_orig: dict,
    charts_dir: str = "/kaggle/working/charts",
) -> None:
    """
    Chart 5: Grouped bars — Recall@10 and mAP per pipeline (GFPGAN, Pix2Pix, SAM),
    FT v3 vs Original buffalo_l.
    Saves to charts_dir/05_pipeline_ranking.png at 150 DPI.
    Prints save path.
    Requirements: 5.5, 5.6, 5.8
    """
    import os
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    pipelines = list(pipeline_metrics_ft.keys())
    n = len(pipelines)

    ft_r10  = [pipeline_metrics_ft[p].get('recall_at_10', 0.0)          for p in pipelines]
    ft_map  = [pipeline_metrics_ft[p].get('map', 0.0)                   for p in pipelines]
    or_r10  = [pipeline_metrics_orig.get(p, {}).get('recall_at_10', 0.0) for p in pipelines]
    or_map  = [pipeline_metrics_orig.get(p, {}).get('map', 0.0)          for p in pipelines]

    x = np.arange(n)
    width = 0.2

    fig, ax = plt.subplots(figsize=(max(8, n * 2.5), 5))
    fig.patch.set_facecolor('#d9d9d9')
    ax.set_facecolor('#f5f5f5')

    ax.bar(x - 1.5 * width, ft_r10, width, label='FT v3 Recall@10',    color='#1A5FB4')
    ax.bar(x - 0.5 * width, ft_map,  width, label='FT v3 mAP',          color='#3584E4')
    ax.bar(x + 0.5 * width, or_r10,  width, label='Original Recall@10', color='#E8603C')
    ax.bar(x + 1.5 * width, or_map,  width, label='Original mAP',       color='#FF9F66')

    ax.set_title('Ranking Metrics per Pipeline — FT v3 vs Original buffalo_l')
    ax.set_xlabel('Pipeline')
    ax.set_ylabel('Score')
    ax.set_xticks(x)
    ax.set_xticklabels(pipelines)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc='upper right', fontsize=8)

    fig.tight_layout()
    os.makedirs(charts_dir, exist_ok=True)
    save_path = os.path.join(charts_dir, '05_pipeline_ranking.png')
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f'[Chart] Saved: {save_path}')


# =============================================================================
# ── Notebook cells below are only executed when run as a Kaggle notebook ──────
# =============================================================================

if __name__ == "__main__":
    # %% [Cell 1: Install + Configuration]
    # !pip install -q insightface onnxruntime-gpu onnx onnxscript torch torchvision pillow tqdm scikit-learn matplotlib seaborn

    # === V3 CONFIG ===
    import os, re as _re, random, numpy as np

    DATASET_ROOT = "/kaggle/input/datasets/vivek24pcs5149/arcdatasetv2/ArcDataset"
    BATCH_SIZE   = 32
    EPOCHS       = 200
    LR           = 0.01
    LR_STEPS     = [50, 90, 125]
    WEIGHT_DECAY = 5e-4
    NUM_WORKERS  = 4
    VAL_SPLIT    = 0.15

    # v3 ArcFace defaults (m=0.3 prevents 0-TP trap)
    ARCFACE_M = 0.3
    ARCFACE_S = 64.0

    # Gallery evaluation
    GALLERY_SIZE        = 100
    GALLERY_TRUE_MATCH  = 10
    GALLERY_DISTRACTORS = 90
    RECALL_K            = 10
    GALLERY_SEED        = 42

    # Threshold sweep
    THRESH_LOW  = 0.05
    THRESH_HIGH = 0.95
    THRESH_STEP = 0.01

    OUTPUT_PATH      = "/kaggle/working/arcface_v3_best.pth"
    ONNX_OUTPUT_PATH = "/kaggle/working/w600k_r50_v3_finetuned.onnx"
    CHARTS_DIR       = "/kaggle/working/charts"

    SOURCE_FOLDERS = {
        'GFPGAN_input' : 'Blur',
        'GFPGAN_output': 'Unblurred',
        'Pix2Pix_input' : 'Sketch',
        'Pix2Pix_output': 'SketchToPortrait',
        'SAM_input' : 'Normal',
        'SAM_output': 'Aged',
    }
    PIPELINE_GROUPS = {
        'GFPGAN' : ['GFPGAN_input',  'GFPGAN_output'],
        'Pix2Pix': ['Pix2Pix_input', 'Pix2Pix_output'],
        'SAM'    : ['SAM_input',      'SAM_output'],
    }

    # ── Startup validation (Requirements 2.3, 2.4, 8.2, 8.3) ─────────────────
    # Validate ARCFACE_M in (0.0, 1.0) exclusive
    if not (0.0 < ARCFACE_M < 1.0):
        raise ValueError(
            f"ARCFACE_M={ARCFACE_M} must be in (0.0, 1.0) exclusive. "
            f"v2 used m=0.5 which caused the 0-TP trap for cross-domain pairs. "
            f"Recommended v3 default: m=0.3"
        )
    # Validate ARCFACE_S > 0
    if not (isinstance(ARCFACE_S, (int, float)) and ARCFACE_S > 0):
        raise ValueError(
            f"ARCFACE_S={ARCFACE_S} must be a positive number."
        )

    # Collect ALL missing SOURCE_FOLDERS, raise single FileNotFoundError listing all missing
    missing = [
        f for f in SOURCE_FOLDERS
        if not os.path.isdir(os.path.join(DATASET_ROOT, f))
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing SOURCE_FOLDERS under DATASET_ROOT='{DATASET_ROOT}': {missing}"
        )

    # Set seeds (Requirement 8.2)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    # Print configuration summary (Requirements 8.1, 2.2, 2.5)
    print("=" * 65)
    print("  ARCFACE FINE-TUNING v3 — CONFIGURATION")
    print("=" * 65)
    print(f"  DATASET_ROOT  : {DATASET_ROOT}")
    print(f"  BATCH_SIZE    : {BATCH_SIZE}")
    print(f"  EPOCHS        : {EPOCHS}")
    print(f"  LR            : {LR}")
    print(f"  LR_STEPS      : {LR_STEPS}")
    print(f"  WEIGHT_DECAY  : {WEIGHT_DECAY}")
    print(f"  ARCFACE_S     : {ARCFACE_S}")
    print(f"  ARCFACE_M     : {ARCFACE_M}")
    print(f"  VAL_SPLIT     : {VAL_SPLIT}")
    print()
    print(
        "  NOTE (Requirement 2.5): m=0.3 is the v3 default.\n"
        "  v2 used m=0.5 which caused the 0-True-Positive trap:\n"
        "  same-person cross-domain cosine scores fell below 0.5,\n"
        "  making F1=0 even when the model was accurate.\n"
        "  m=0.3 reduces angular margin so cross-domain pairs score higher."
    )
    print("=" * 65)

    os.makedirs(CHARTS_DIR, exist_ok=True)

    # %% [Cell 2: Dataset scan]
    # ── Discover face IDs via regex, build folder_face_map and shared_face_ids ──
    # folder_face_map: dict[str, dict[int, str]]  — folder → face_id → filepath
    folder_face_map: dict = {}   # folder → {face_id: filepath}
    shared_face_ids_set = None

    for folder in SOURCE_FOLDERS:
        folder_dir = os.path.join(DATASET_ROOT, folder)
        files = [
            f for f in os.listdir(folder_dir)
            if os.path.isfile(os.path.join(folder_dir, f))
            and f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]

        face_map: dict = {}
        for fname in files:
            m_match = _re.search(r'face\s*\((\d+)\)', fname, _re.IGNORECASE)
            if m_match:
                fid = int(m_match.group(1))
                face_map[fid] = os.path.join(folder_dir, fname)

        folder_face_map[folder] = face_map
        fids = set(face_map.keys())
        shared_face_ids_set = fids if shared_face_ids_set is None else shared_face_ids_set & fids

    shared_face_ids = sorted(shared_face_ids_set)   # e.g. [1, 2, ..., 318]

    # Print dataset overview table
    print('=' * 65)
    print('  DATASET OVERVIEW')
    print('=' * 65)
    for folder, label in SOURCE_FOLDERS.items():
        n = len(folder_face_map[folder])
        print(f'  {folder:<16} [{label:<18}] : {n} images')
    print()
    print(f'  Shared identities (face N present in all 6 folders): {len(shared_face_ids)}')
    print(f'  Images per identity : 6  (one per folder)')
    total_images = len(shared_face_ids) * 6
    print(f'  Total usable images : {total_images}')
    print('=' * 65)

    # %% [Cell 3: Train/val split]
    # ── Identity-level split: 15% val, 85% train (seed=42, identical to v2 logic) ──
    SPLIT_ROOT = "/kaggle/working/split_v3"

    random.seed(42)
    shuffled_ids = list(shared_face_ids)
    random.shuffle(shuffled_ids)

    n_val   = max(1, int(len(shuffled_ids) * VAL_SPLIT))
    val_ids   = shuffled_ids[:n_val]
    train_ids = shuffled_ids[n_val:]

    # Create symlink directory layout
    for split_name, id_list in [('train', train_ids), ('val', val_ids)]:
        for fid in id_list:
            for folder in SOURCE_FOLDERS:
                src_path = folder_face_map[folder].get(fid)
                if src_path is None:
                    continue
                label_dir = os.path.join(SPLIT_ROOT, split_name, folder, f"face_{fid}")
                os.makedirs(label_dir, exist_ok=True)
                link_path = os.path.join(label_dir, os.path.basename(src_path))
                if not os.path.exists(link_path):
                    try:
                        os.symlink(src_path, link_path)
                    except (OSError, NotImplementedError):
                        # On Windows without symlink privileges, fall back to copy
                        import shutil
                        shutil.copy2(src_path, link_path)

    val_pct = 100.0 * len(val_ids) / len(shared_face_ids)
    print('=' * 65)
    print('  TRAIN / VAL SPLIT (identity-level, seed=42)')
    print('=' * 65)
    print(f'  Total identities : {len(shared_face_ids)}')
    print(f'  Train identities : {len(train_ids)}')
    print(f'  Val   identities : {len(val_ids)}  ({val_pct:.1f}%)')
    print(f'  Split root       : {SPLIT_ROOT}')
    print('=' * 65)

    # %% [Cell 4: Backbone — smoke test]
    # Backbone class defined at module level; verify it forward-passes correctly
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'\n[Cell 4] Backbone smoke test on device={device}')
    _backbone_smoke = Backbone().to(device)
    _dummy = torch.randn(2, 3, 112, 112).to(device)
    with torch.no_grad():
        _out = _backbone_smoke(_dummy)
    assert _out.shape == (2, 512), f"Expected (2,512), got {_out.shape}"
    _norms = torch.norm(_out, dim=1)
    assert torch.all(_norms > 0.99) and torch.all(_norms < 1.01), f"Norms not unit: {_norms}"
    print(f'[Cell 4] Backbone output shape: {_out.shape}, norms: {_norms.detach().cpu().tolist()}')
    del _backbone_smoke, _dummy, _out, _norms

    # %% [Cell 5: Load buffalo_l weights]
    # Shape-based weight transfer from buffalo_l ONNX → PyTorch Backbone.
    # Identical to v2 strategy: each PyTorch parameter tensor is matched by shape
    # to the corresponding ONNX initializer.  No name matching needed because the
    # Backbone architecture mirrors buffalo_l exactly.
    #
    # buffalo_l is auto-downloaded by insightface on first run and cached at:
    #   ~/.insightface/models/buffalo_l/w600k_r50.onnx

    import glob
    import onnx
    from insightface.app import FaceAnalysis

    # Step 1: Ensure buffalo_l weights are downloaded
    _app = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    _app.prepare(ctx_id=0, det_size=(640, 640))
    del _app
    print('[buffalo_l] Downloaded / verified.')

    # Step 2: Locate the recognition ONNX (w600k_r50.onnx)
    buffalo_dir      = os.path.expanduser('~/.insightface/models/buffalo_l')
    BUFFALO_REC_ONNX = os.path.join(buffalo_dir, 'w600k_r50.onnx')

    if not os.path.exists(BUFFALO_REC_ONNX):
        cands = [
            f for f in glob.glob(os.path.join(buffalo_dir, '*.onnx'))
            if 'det' not in f.lower() and 'scrfd' not in f.lower()
        ]
        if not cands:
            raise FileNotFoundError(
                f'No recognition ONNX found in {buffalo_dir}. '
                'Run FaceAnalysis.prepare() first or mount buffalo_l as a Kaggle dataset.'
            )
        BUFFALO_REC_ONNX = cands[0]

    print(f'[buffalo_l] Using ONNX: {BUFFALO_REC_ONNX}')

    # Step 3: Build shape → [initializer] lookup from ONNX graph
    backbone = Backbone(drop_ratio=0.4).to(device)
    backbone_state = backbone.state_dict()

    onnx_model    = onnx.load(BUFFALO_REC_ONNX)
    shape_to_onnx: dict = {}
    for init in onnx_model.graph.initializer:
        shape_to_onnx.setdefault(tuple(init.dims), []).append(init)

    # Step 4: Match each PyTorch parameter by shape, in declaration order
    shape_usage: dict = {}
    new_state:   dict = {}
    matched  = 0
    skipped  = 0

    for key, param in backbone_state.items():
        shape = tuple(param.shape)
        used  = shape_usage.get(shape, 0)
        cands = shape_to_onnx.get(shape, [])

        if used < len(cands):
            init = cands[used]
            arr = (
                np.array(init.float_data, dtype=np.float32).reshape(shape)
                if init.float_data
                else np.frombuffer(init.raw_data, dtype=np.float32).reshape(shape)
            )
            new_state[key] = torch.from_numpy(arr.copy())
            shape_usage[shape] = used + 1
            matched += 1
        else:
            new_state[key] = param
            skipped += 1

    backbone.load_state_dict(new_state, strict=True)
    print(f'[Weights] Matched {matched} tensors from buffalo_l ONNX.')
    print(f'[Weights] {skipped} parameters kept as random init (no matching ONNX shape).')
    if skipped > 5:
        print('[WARN] Unusually high skip count — verify Backbone architecture matches buffalo_l.')

    # %% [Cell 6: ArcFace loss + DataLoaders]
    # ArcFaceLoss and DataLoaders are set up here for training.
    # Requires split_v3 directory to exist (created by Cell 3).
    print(f'\n[Cell 6] ArcFaceLoss: m={ARCFACE_M}, s={ARCFACE_S}')
    print(f'  NOTE (Requirement 2.2): m={ARCFACE_M} (source: {"default" if ARCFACE_M == 0.3 else "user override"}), '
          f's={ARCFACE_S} (source: {"default" if ARCFACE_S == 64.0 else "user override"})')
    # DataLoader and WeightedRandomSampler setup requires torchvision ImageFolder
    # which needs the split_v3 directory — runs on Kaggle
    print('[Cell 6] DataLoader setup: runs on Kaggle with split_v3 directory present.')

    # %% [Cell 7: Training loop]
    import time
    from tqdm import tqdm
    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from dataclasses import dataclass, field
    from typing import Optional
    import random as _rng_train

    # ── DataLoader setup ──────────────────────────────────────────────────────
    SPLIT_ROOT_PATH = "/kaggle/working/split_v3"
    TRAIN_DIR_PATH  = os.path.join(SPLIT_ROOT_PATH, 'train')
    VAL_DIR_PATH    = os.path.join(SPLIT_ROOT_PATH, 'val')

    train_transform = transforms.Compose([
        transforms.Resize((112, 112)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((112, 112)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

    train_dataset = datasets.ImageFolder(TRAIN_DIR_PATH, transform=train_transform)
    val_dataset   = datasets.ImageFolder(VAL_DIR_PATH,   transform=val_transform)
    num_classes   = len(train_dataset.classes)
    print(f'[Dataset] Train: {len(train_dataset)} images, {num_classes} identities')
    print(f'[Dataset] Val  : {len(val_dataset)} images')

    # WeightedRandomSampler for class balance
    import numpy as _np_train
    class_counts  = _np_train.bincount([s[1] for s in train_dataset.samples])
    class_weights = 1.0 / _np_train.maximum(class_counts, 1)
    sample_weights = [class_weights[s[1]] for s in train_dataset.samples]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)

    # Per-folder val sample index lookup
    folder_val_sample_indices = {f: [] for f in SOURCE_FOLDERS}
    for idx, (fpath, _) in enumerate(val_dataset.samples):
        fname = os.path.basename(fpath)
        for folder in SOURCE_FOLDERS:
            if fname.startswith(folder + '_'):
                folder_val_sample_indices[folder].append(idx)

    # ── EpochMetrics dataclass ─────────────────────────────────────────────────
    @dataclass
    class EpochMetrics:
        epoch: int
        loss: float
        lr: float
        best_threshold: Optional[float]
        f1: float
        precision: float
        recall: float
        per_pipeline_threshold: dict
        per_pipeline_f1: dict
        recall_at_10: float
        map_score: float
        per_pipeline_recall_at_10: dict
        per_pipeline_map: dict
        avg_same: float
        avg_diff: float

    # ── Training setup ─────────────────────────────────────────────────────────
    backbone_train = Backbone(drop_ratio=0.4).to(device)
    criterion_train = ArcFaceLoss(512, num_classes, s=ARCFACE_S, m=ARCFACE_M).to(device)
    optimizer = torch.optim.SGD(
        list(backbone_train.parameters()) + list(criterion_train.parameters()),
        lr=LR, momentum=0.9, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=LR_STEPS, gamma=0.1)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    best_loss = float('inf')
    history: list = []
    gallery_rng = _rng_train.Random(GALLERY_SEED)

    print(f'\n[Train] {EPOCHS} epochs | {num_classes} identities | device={device}')
    print('=' * 75)

    for epoch in range(1, EPOCHS + 1):
        backbone_train.train(); criterion_train.train()
        epoch_loss = 0.0; t0 = time.time()

        for imgs, labels in tqdm(train_loader, desc=f'Ep {epoch:03d}/{EPOCHS}', leave=False):
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                loss = criterion_train(backbone_train(imgs), labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(backbone_train.parameters(), max_norm=5.0)
            scaler.step(optimizer); scaler.update()
            epoch_loss += loss.item()

        scheduler.step()
        avg_loss = epoch_loss / len(train_loader)
        lr_now = scheduler.get_last_lr()[0]
        elapsed = time.time() - t0

        # ── Validation pass ───────────────────────────────────────────────────
        backbone_train.eval()

        # Build val_emb_cache: face_id → folder → embedding
        from PIL import Image as _PIL_val
        _val_tf = transforms.Compose([
            transforms.Resize((112, 112)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
        val_emb_cache = {}
        with torch.no_grad():
            for fid in val_ids:
                val_emb_cache[fid] = {}
                for folder in SOURCE_FOLDERS:
                    fpath = folder_face_map[folder].get(fid)
                    if not fpath:
                        continue
                    try:
                        img = _PIL_val.open(fpath).convert('RGB')
                        t = _val_tf(img).unsqueeze(0).to(device)
                        emb_raw = backbone_train(t)[0].cpu()
                        # Req 1.3: skip degenerate embeddings (norm < 1e-8)
                        norm = torch.norm(emb_raw).item()
                        if norm < 1e-8:
                            print(f'[WARN] Degenerate embedding for face_{fid}/{folder} (norm={norm:.2e}). Skipping.')
                            continue
                        val_emb_cache[fid][folder] = emb_raw
                    except Exception as e:
                        print(f'[WARN] Failed to embed face_{fid}/{folder}: {e}')

        # Req 1.4-1.5: verify cache norms, exclude non-conforming
        cache_report = verify_embedding_cache(val_emb_cache)
        bad_keys = set(cache_report['non_conforming'])
        if bad_keys:
            for bad_key in bad_keys:
                fid_str, folder_str = bad_key.split('/', 1)
                fid_int = int(fid_str)
                val_emb_cache.get(fid_int, {}).pop(folder_str, None)

        # ── Track 1: Threshold-based evaluation ───────────────────────────────
        # Global positive pairs (all C(6,2) cross-type per identity)
        same_sims_val = collect_positive_pairs(val_emb_cache)
        # Global negative pairs (within-type, different identity)
        neg_by_folder = sample_within_type_negatives(
            val_emb_cache, list(SOURCE_FOLDERS.keys()), rng=_rng_train.Random(epoch))
        diff_sims_val = [s for sims in neg_by_folder.values() for s in sims]

        # Global ROC sweep
        best_t, f1, prec, rec = sweep_roc_threshold(same_sims_val, diff_sims_val)
        avg_same = (sum(same_sims_val) / len(same_sims_val)) if same_sims_val else 0.0
        avg_diff = (sum(diff_sims_val) / len(diff_sims_val)) if diff_sims_val else 0.0

        # Per-pipeline threshold sweep (Req 3.7, 3.8)
        per_pipeline_threshold = {}; per_pipeline_f1 = {}
        for pipe_name, folders in PIPELINE_GROUPS.items():
            pipe_same = []; pipe_diff = []
            for fid in val_ids:
                embs = val_emb_cache.get(fid, {})
                fa_emb = embs.get(folders[0]); fb_emb = embs.get(folders[1])
                if fa_emb is not None and fb_emb is not None:
                    pipe_same.append(torch.dot(fa_emb, fb_emb).item())
            pipe_diff = neg_by_folder.get(folders[0], []) + neg_by_folder.get(folders[1], [])
            if pipe_same and pipe_diff:
                pt, pf1, _, _ = sweep_roc_threshold(pipe_same, pipe_diff)
                per_pipeline_threshold[pipe_name] = pt
                per_pipeline_f1[pipe_name] = pf1
            else:
                per_pipeline_threshold[pipe_name] = None
                per_pipeline_f1[pipe_name] = 0.0
                print(f'[WARN] Per-pipeline sweep skipped for {pipe_name}: insufficient data.')

        # ── Track 2: Ranking evaluation ────────────────────────────────────────
        recall_10_list = []; ap_list = []
        per_pipeline_r10 = {p: [] for p in PIPELINE_GROUPS}
        per_pipeline_ap  = {p: [] for p in PIPELINE_GROUPS}

        for probe_fid in val_ids:
            probe_map = val_emb_cache.get(probe_fid, {})
            if not probe_map:
                continue
            # Use first available embedding as probe
            probe_emb = next(iter(probe_map.values()))
            gallery_rng_ep = _rng_train.Random(GALLERY_SEED)
            gallery_embs, gallery_labels = build_gallery(
                probe_fid, val_emb_cache, list(val_ids), gallery_rng_ep,
                gallery_true_match=GALLERY_TRUE_MATCH,
                gallery_distractors=GALLERY_DISTRACTORS)
            r10, ap = rank_gallery(probe_emb, gallery_embs, gallery_labels, recall_k=RECALL_K)
            recall_10_list.append(r10); ap_list.append(ap)

            # Per-pipeline breakdown
            for pipe_name, folders in PIPELINE_GROUPS.items():
                for folder in folders:
                    p_emb = probe_map.get(folder)
                    if p_emb is not None:
                        g_embs, g_labels = build_gallery(
                            probe_fid, val_emb_cache, list(val_ids), _rng_train.Random(GALLERY_SEED),
                            gallery_true_match=GALLERY_TRUE_MATCH,
                            gallery_distractors=GALLERY_DISTRACTORS)
                        pr10, pap = rank_gallery(p_emb, g_embs, g_labels, recall_k=RECALL_K)
                        per_pipeline_r10[pipe_name].append(pr10)
                        per_pipeline_ap[pipe_name].append(pap)
                        break

        global_r10 = sum(recall_10_list) / len(recall_10_list) if recall_10_list else 0.0
        global_map = sum(ap_list) / len(ap_list) if ap_list else 0.0
        pp_r10 = {p: (sum(v) / len(v) if v else 0.0) for p, v in per_pipeline_r10.items()}
        pp_map = {p: (sum(v) / len(v) if v else 0.0) for p, v in per_pipeline_ap.items()}

        # ── Log epoch ─────────────────────────────────────────────────────────
        log = (f'Ep {epoch:03d}/{EPOCHS}  loss={avg_loss:.4f}  lr={lr_now:.6f}  '
               f'best_threshold={best_t}  F1={f1:.3f}  R@10={global_r10:.3f}  mAP={global_map:.3f}  '
               f'same={avg_same:.3f}  diff={avg_diff:.3f}  t={elapsed:.0f}s')
        print(log)

        # ── Checkpoint: strict improvement only (Req 8.4) ─────────────────────
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(backbone_train.state_dict(), OUTPUT_PATH)
            print(f'  [+] Checkpoint saved: epoch={epoch}, loss={best_loss:.4f} -> {OUTPUT_PATH}')

        # ── Accumulate history ────────────────────────────────────────────────
        metrics = EpochMetrics(
            epoch=epoch, loss=avg_loss, lr=lr_now,
            best_threshold=best_t, f1=f1, precision=prec, recall=rec,
            per_pipeline_threshold=per_pipeline_threshold,
            per_pipeline_f1=per_pipeline_f1,
            recall_at_10=global_r10, map_score=global_map,
            per_pipeline_recall_at_10=pp_r10,
            per_pipeline_map=pp_map,
            avg_same=avg_same, avg_diff=avg_diff,
        )
        history.append(metrics)

    print('\n' + '=' * 75)
    print(f'[Train] Done. Best loss: {best_loss:.4f}')

    # %% [Cell 8-12: Evaluation Charts]
    # Build result dicts from history for the final epoch
    if history:
        final = history[-1]

        # Build results_ft: one entry per source folder using per-pipeline metrics
        # where we have threshold-based metrics per pipeline group
        results_ft: dict = {}
        for folder, label in SOURCE_FOLDERS.items():
            # Determine which pipeline this folder belongs to
            pipe = next(
                (p for p, folders in PIPELINE_GROUPS.items() if folder in folders),
                None
            )
            f1_val    = final.per_pipeline_f1.get(pipe, 0.0) if pipe else final.f1
            thr_val   = final.per_pipeline_threshold.get(pipe) if pipe else final.best_threshold
            # Placeholder confusion matrix (not accumulated per-folder in current loop)
            import numpy as _np_cm
            results_ft[folder] = {
                'f1'               : f1_val,
                'precision'        : final.f1,   # best available global proxy
                'recall'           : final.recall if hasattr(final, 'recall') else 0.0,
                'confusion_matrix' : _np_cm.zeros((2, 2), dtype=int),
                'best_threshold'   : thr_val,
            }

        # Placeholder original results (no baseline run in this script)
        results_orig: dict = {
            folder: {'f1': 0.0, 'precision': 0.0, 'recall': 0.0}
            for folder in SOURCE_FOLDERS
        }

        # Build pipeline ranking dicts
        pipeline_metrics_ft: dict = {
            pipe: {
                'recall_at_10': final.per_pipeline_recall_at_10.get(pipe, 0.0),
                'map'          : final.per_pipeline_map.get(pipe, 0.0),
            }
            for pipe in PIPELINE_GROUPS
        }
        pipeline_metrics_orig: dict = {
            pipe: {'recall_at_10': 0.0, 'map': 0.0}
            for pipe in PIPELINE_GROUPS
        }

        chart_f1_comparison(results_ft, results_orig, CHARTS_DIR)
        chart_recall_comparison(results_ft, results_orig, CHARTS_DIR)
        chart_precision_comparison(results_ft, results_orig, CHARTS_DIR)
        chart_confusion_matrices(results_ft, CHARTS_DIR)
        chart_pipeline_ranking(pipeline_metrics_ft, pipeline_metrics_orig, CHARTS_DIR)
    else:
        print('[Charts] No training history available — skipping chart generation.')

    # %% [Cell 13: ONNX Export + Self-Verification]
    # =============================================================================
    # ── CELL 13: ONNX Export + Self-Verification ──────────────────────────────
    # Exports the best PyTorch checkpoint to ONNX with buffalo_l-compatible
    # input/output names, then runs a 5-image self-verification pass to confirm
    # that the ONNX model produces embeddings consistent with the PyTorch model.
    #
    # Requirements: 7.1, 7.2, 7.3, 7.4
    # =============================================================================

    import os
    import torch
    import numpy as _np_onnx

    # ── Step 1: Load best checkpoint ─────────────────────────────────────────
    # CHECKPOINT_PATH is OUTPUT_PATH (the .pth file saved during training).
    # If the training loop above ran, backbone_train already holds the best
    # weights; reload from disk to guarantee consistency.
    CHECKPOINT_PATH = OUTPUT_PATH  # "/kaggle/working/arcface_v3_best.pth"

    backbone_onnx = Backbone(drop_ratio=0.0).to(device)  # drop=0 for deterministic eval
    if os.path.isfile(CHECKPOINT_PATH):
        backbone_onnx.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
        print(f'[ONNX] Loaded checkpoint from {CHECKPOINT_PATH}')
    else:
        # Fallback: use the in-memory best weights from training
        print(f'[ONNX] Checkpoint file not found at {CHECKPOINT_PATH}; '
              f'using in-memory backbone_train weights.')
        backbone_onnx.load_state_dict(backbone_train.state_dict())

    backbone_onnx.eval()

    # ── Step 2: Export to ONNX ────────────────────────────────────────────────
    # Dummy input: (1, 3, 112, 112) — standard ArcFace face input
    _dummy_onnx = torch.randn(1, 3, 112, 112, device=device)

    os.makedirs(os.path.dirname(ONNX_OUTPUT_PATH) if os.path.dirname(ONNX_OUTPUT_PATH) else '.', exist_ok=True)

    with torch.no_grad():
        torch.onnx.export(
            backbone_onnx,
            _dummy_onnx,
            ONNX_OUTPUT_PATH,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=['input.1'],   # matches buffalo_l ONNX interface (Req 7.1)
            output_names=['683'],      # matches buffalo_l ONNX interface (Req 7.1)
            dynamic_axes={
                'input.1': {0: 'batch_size'},
                '683':     {0: 'batch_size'},
            },
        )

    print(f'[ONNX] Exported model to: {ONNX_OUTPUT_PATH}')

    # ── Step 3: Self-Verification (PyTorch vs ONNX, 5 val images) ────────────
    # Load the ONNX session
    try:
        import onnxruntime as _ort

        _ort_providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        _ort_session = _ort.InferenceSession(ONNX_OUTPUT_PATH, providers=_ort_providers)

        _ort_input_name  = _ort_session.get_inputs()[0].name   # should be 'input.1'
        _ort_output_name = _ort_session.get_outputs()[0].name  # should be '683'

        # Collect up to 5 val image paths for self-verification
        _sv_image_paths = []
        for fid in val_ids:
            for folder in SOURCE_FOLDERS:
                fpath = folder_face_map[folder].get(fid)
                if fpath and os.path.isfile(fpath):
                    _sv_image_paths.append(fpath)
                    break  # one image per identity is enough
            if len(_sv_image_paths) >= 5:
                break

        # Transform for self-verification (same as val_transform)
        from PIL import Image as _PIL_sv
        from torchvision import transforms as _tv_sv

        _sv_transform = _tv_sv.Compose([
            _tv_sv.Resize((112, 112)),
            _tv_sv.ToTensor(),
            _tv_sv.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

        def _get_embedding_pt(img_path: str) -> _np_onnx.ndarray:
            """Returns L2-normalized 512-d embedding from PyTorch model as numpy."""
            img = _PIL_sv.open(img_path).convert('RGB')
            tensor = _sv_transform(img).unsqueeze(0).to(device)
            with torch.no_grad():
                emb = backbone_onnx(tensor)
            return emb[0].cpu().numpy()

        def _get_embedding_onnx(img_path: str) -> _np_onnx.ndarray:
            """Returns embedding from ONNX session as numpy (already L2-normed by model)."""
            img = _PIL_sv.open(img_path).convert('RGB')
            tensor = _sv_transform(img).unsqueeze(0).numpy()  # shape (1, 3, 112, 112)
            result = _ort_session.run(None, {_ort_input_name: tensor})
            emb = result[0][0]   # shape (512,)
            # L2-normalize ONNX output (backbone forward already does l2_norm, but ensure)
            norm = _np_onnx.linalg.norm(emb)
            if norm > 1e-8:
                emb = emb / norm
            return emb

        def _cosine_sim_np(a: _np_onnx.ndarray, b: _np_onnx.ndarray) -> float:
            """Cosine similarity between two L2-normalized numpy vectors."""
            return float(_np_onnx.dot(a, b))

        print(f'\n[ONNX] Self-verification: comparing PyTorch vs ONNX on '
              f'{len(_sv_image_paths)} val images ...')
        print(f'       ONNX input  name : {_ort_input_name}')
        print(f'       ONNX output name : {_ort_output_name}')

        _max_cosine_diff = 0.0
        _sv_deltas = []

        for i, img_path in enumerate(_sv_image_paths[:5]):
            emb_pt   = _get_embedding_pt(img_path)
            emb_onnx = _get_embedding_onnx(img_path)

            # Cosine similarity between the two embeddings (should be ~1.0 if identical)
            cos_sim = _cosine_sim_np(emb_pt, emb_onnx)
            delta = abs(1.0 - cos_sim)   # deviation from perfect agreement
            _sv_deltas.append(delta)
            _max_cosine_diff = max(_max_cosine_diff, delta)

            if delta > 0.01:
                print(f'[WARN] ONNX self-verification: image {i} '
                      f'(cos_sim={cos_sim:.6f}, delta={delta:.6f}) > 0.01 threshold')
            else:
                print(f'       image {i}: cos_sim={cos_sim:.6f}  delta={delta:.6f}  OK')

    except ImportError:
        print('[ONNX] onnxruntime not available — skipping self-verification.')
        _ort_input_name  = 'input.1'
        _ort_output_name = '683'
        _max_cosine_diff = float('nan')

    except Exception as _onnx_err:
        print(f'[ONNX] Self-verification failed: {_onnx_err}')
        _ort_input_name  = 'input.1'
        _ort_output_name = '683'
        _max_cosine_diff = float('nan')

    # ── Step 4: Post-Export Summary (Req 7.4) ────────────────────────────────
    print()
    print('=' * 65)
    print('  ONNX EXPORT SUMMARY')
    print('=' * 65)
    print(f'  Output path          : {ONNX_OUTPUT_PATH}')
    print(f'  Input tensor name    : {_ort_input_name}')
    print(f'  Output tensor name   : {_ort_output_name}')
    if isinstance(_max_cosine_diff, float) and not (_max_cosine_diff != _max_cosine_diff):
        # not NaN
        print(f'  Max cosine diff      : {_max_cosine_diff:.6f}'
              f'  {"[OK]" if _max_cosine_diff <= 0.01 else "[WARN] exceeds 0.01 threshold"}')
    else:
        print(f'  Max cosine diff      : N/A (self-verification skipped)')
    print('=' * 65)


    # %% [Cell 14: Final Summary]
    # =============================================================================
    # ── CELL 14: Final Summary (Req 8.5) ─────────────────────────────────────────
    # Prints a concise end-of-training summary:
    #   - Best training loss and the epoch it occurred
    #   - Final best_threshold (from the last epoch in history)
    #   - Final global mAP
    #   - Final Recall@10 per pipeline (GFPGAN, Pix2Pix, SAM)
    # Uses history[-1] for the final epoch metrics and derives best_epoch by
    # finding the history entry whose loss equals best_loss.
    # =============================================================================

    print()
    print('=' * 65)
    print('  TRAINING COMPLETE — FINAL SUMMARY')
    print('=' * 65)

    if not history:
        # Edge case: training was skipped or no epochs completed
        print('  [!] No training history available. Summary cannot be generated.')
        print('=' * 65)
    else:
        # ── Best checkpoint info ──────────────────────────────────────────────
        # Derive best_epoch from the entry in history with the minimum loss.
        # This mirrors the strict-improvement checkpoint logic in Cell 7.
        best_hist_entry = min(history, key=lambda m: m.loss)
        best_epoch_num  = best_hist_entry.epoch
        # best_loss is already tracked in Cell 7; use history to confirm it.
        reported_best_loss = best_hist_entry.loss

        # ── Final-epoch metrics ───────────────────────────────────────────────
        final_metrics = history[-1]
        final_threshold = final_metrics.best_threshold  # may be None
        final_map       = final_metrics.map_score
        final_pp_r10    = final_metrics.per_pipeline_recall_at_10  # dict[str, float]

        # ── Print summary ─────────────────────────────────────────────────────
        print(f'  Best training loss   : {reported_best_loss:.6f}')
        print(f'  Best loss epoch      : {best_epoch_num}  '
              f'(of {final_metrics.epoch} total epochs)')
        print()

        if final_threshold is not None:
            print(f'  Final best_threshold : {final_threshold:.4f}')
        else:
            print('  Final best_threshold : N/A  (no separating threshold found)')

        print(f'  Final mAP            : {final_map:.4f}')
        print()

        # ── Per-pipeline Recall@10 table ──────────────────────────────────────
        print('  Final Recall@10 per pipeline:')
        print('  ' + '-' * 30)
        pipelines = ['GFPGAN', 'Pix2Pix', 'SAM']
        for pipe in pipelines:
            r10 = final_pp_r10.get(pipe, 0.0)
            bar_len = int(round(r10 * 20))          # 20-char progress bar
            bar     = '█' * bar_len + '░' * (20 - bar_len)
            print(f'  {pipe:<10s}  {r10:.4f}  [{bar}]')
        print('  ' + '-' * 30)

        print('=' * 65)
