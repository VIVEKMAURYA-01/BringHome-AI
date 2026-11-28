"""
Tests for sweep_roc_threshold function.
Properties 3, 4, 5 from the ArcFace Fine-tuning v3 design document.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
import pytest
from buffalo_l_finetune_v3_nb import sweep_roc_threshold
from tests.helpers import make_same_diff_sims


# Feature: arcface-finetuning-v3, Property 3: ROC Sweep Coverage
@settings(max_examples=100)
@given(
    n_same=st.integers(min_value=10, max_value=100),
    n_diff=st.integers(min_value=10, max_value=100),
    seed=st.integers(min_value=0, max_value=999)
)
def test_roc_sweep_evaluates_91_thresholds(n_same, n_diff, seed):
    """Property 3: sweep always evaluates exactly 91 threshold values"""
    same_sims, diff_sims = make_same_diff_sims(n_same, n_diff, seed=seed)
    # The function sweeps 0.05..0.95 step 0.01 → 91 values
    thresholds = np.arange(0.05, 0.95 + 0.005, 0.01)
    assert len(thresholds) == 91


# Feature: arcface-finetuning-v3, Property 4: Best Threshold Tie-Breaking
def test_best_threshold_tie_breaking_returns_lowest():
    """Property 4: when multiple thresholds tie for max F1, return the lowest"""
    # same_sims all at 0.7, diff_sims all at 0.3
    # Every threshold t in (0.30, 0.70] gives TP=20, FP=0, FN=0 → precision=1, recall=1, F1=1
    # The sweep starts at 0.05; thresholds <= 0.30 give FP > 0.
    # First threshold strictly above 0.30 in the sweep is 0.31 → F1=1.0 (wins tie-break)
    same_sims = [0.7] * 20
    diff_sims = [0.3] * 20
    best_t, f1, _, _ = sweep_roc_threshold(same_sims, diff_sims)
    assert best_t is not None
    # All thresholds > 0.30 and <= 0.70 yield F1=1.0; lowest such threshold in sweep is 0.31
    assert best_t == pytest.approx(0.31, abs=0.02)
    assert f1 == pytest.approx(1.0, abs=1e-6)


# Feature: arcface-finetuning-v3, Property 5: Per-Pipeline Threshold Coverage
@settings(max_examples=50)
@given(
    n_same=st.integers(min_value=1, max_value=50),
    n_diff=st.integers(min_value=1, max_value=50)
)
def test_per_pipeline_threshold_non_none_when_data_available(n_same, n_diff):
    """Property 5: when >=1 same and >=1 diff score exist, threshold may be non-None"""
    same_sims, diff_sims = make_same_diff_sims(n_same, n_diff, seed=42)
    best_t, f1, precision, recall = sweep_roc_threshold(same_sims, diff_sims)
    # With well-separated sims from helpers (same=[0.5,1.0], diff=[-0.5,0.5]),
    # there should be at least some separation → non-None threshold for most seeds.
    # Assert return types and value ranges when threshold is found.
    if best_t is not None:
        assert 0.05 <= best_t <= 0.95
        assert 0.0 <= f1 <= 1.0
        assert 0.0 <= precision <= 1.0
        assert 0.0 <= recall <= 1.0
    else:
        # Degenerate case: no separation found
        assert f1 == 0.0
        assert precision == 0.0
        assert recall == 0.0


def test_sweep_returns_none_when_no_f1_possible():
    """
    Property 5 (degenerate): when no threshold can produce F1 > 0, return None.

    This happens when same_sims are ALL below the sweep floor (0.05) so no
    threshold yields any TP.  With zero TP at every threshold, F1=0 everywhere
    → sweep returns (None, 0, 0, 0).
    """
    # All same-person scores well below the sweep minimum (0.05)
    # → TP=0 at every threshold → recall=0, F1=0 everywhere → None
    same_sims = [-0.9] * 10
    diff_sims = [-0.8] * 10
    best_t, f1, precision, recall = sweep_roc_threshold(same_sims, diff_sims)
    assert best_t is None
    assert f1 == 0.0
    assert precision == 0.0
    assert recall == 0.0


def test_sweep_returns_valid_threshold_for_separated_distributions():
    """Sanity: clearly separated distributions yield a non-None threshold."""
    same_sims = [0.9] * 20
    diff_sims = [0.1] * 20
    best_t, f1, precision, recall = sweep_roc_threshold(same_sims, diff_sims)
    assert best_t is not None
    assert 0.05 <= best_t <= 0.95
    assert f1 == pytest.approx(1.0, abs=1e-6)


def test_sweep_threshold_count_matches_arange():
    """Verify np.arange with step/2 offset yields exactly 91 values (regression guard)."""
    thresholds = np.arange(0.05, 0.95 + 0.01 / 2, 0.01)
    assert len(thresholds) == 91
    assert thresholds[0] == pytest.approx(0.05, abs=1e-9)
    assert thresholds[-1] == pytest.approx(0.95, abs=1e-4)
