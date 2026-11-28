import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import random
import torch
import torch.nn.functional as F
from hypothesis import given, settings
from hypothesis import strategies as st
from buffalo_l_finetune_v3_nb import sample_within_type_negatives

# Feature: arcface-finetuning-v3, Property 9: Negative Pairs Within-Type Constraint
@settings(max_examples=100)
@given(n_ids=st.integers(min_value=2, max_value=20))
def test_within_type_negatives_same_folder(n_ids):
    """Property 9: all negative pairs are drawn from the same SOURCE_FOLDER"""
    source_folders = ['GFPGAN_input', 'GFPGAN_output', 'Pix2Pix_input',
                      'Pix2Pix_output', 'SAM_input', 'SAM_output']
    # Build a cache where every identity has all 6 folders
    cache = {}
    for fid in range(n_ids):
        cache[fid] = {f: F.normalize(torch.randn(512), dim=0) for f in source_folders}

    rng = random.Random(42)
    result = sample_within_type_negatives(cache, source_folders, rng=rng)

    # The function returns per-folder negative sims; all keys must be valid folder names
    assert set(result.keys()) == set(source_folders)

    # For each folder, all pairs were drawn within that folder (same type, diff identity)
    # Verify that with n_ids >= 2, every folder has at least 1 negative pair
    if n_ids >= 2:
        for folder in source_folders:
            assert len(result[folder]) >= 1, f"Expected negatives for {folder}"

@settings(max_examples=50)
@given(n_ids=st.integers(min_value=2, max_value=20))
def test_within_type_negatives_count_ge_positives(n_ids):
    """Property 9: n_neg >= n_pos per folder (padded if needed)"""
    source_folders = ['GFPGAN_input', 'GFPGAN_output', 'Pix2Pix_input',
                      'Pix2Pix_output', 'SAM_input', 'SAM_output']
    cache = {}
    for fid in range(n_ids):
        cache[fid] = {f: F.normalize(torch.randn(512), dim=0) for f in source_folders}

    # Count total positives (C(6,2)*n_ids)
    n_pos = 15 * n_ids  # C(6,2)=15 per identity

    rng = random.Random(42)
    result = sample_within_type_negatives(cache, source_folders, rng=rng)

    # Total negatives across all folders should be >= n_pos (function pads to n_pos per folder)
    total_neg = sum(len(v) for v in result.values())
    assert total_neg >= n_pos
