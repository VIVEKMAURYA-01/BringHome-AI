"""
Unit tests for the 5 chart file outputs.

Validates that each chart function produces exactly the expected .png file
in the output directory, and that no extra .png files are present.

Requirements: 5.7
"""
import matplotlib
matplotlib.use('Agg')

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from buffalo_l_finetune_v3_nb import (
    chart_f1_comparison,
    chart_recall_comparison,
    chart_precision_comparison,
    chart_confusion_matrices,
    chart_pipeline_ranking,
)

# ---------------------------------------------------------------------------
# Synthetic metric helpers
# ---------------------------------------------------------------------------

IMAGE_TYPES = ['GFPGAN', 'Pix2Pix', 'SAM']
PIPELINES   = ['GFPGAN', 'Pix2Pix', 'SAM']

EXPECTED_PNG_FILES = {
    '01_f1_comparison.png',
    '02_recall_comparison.png',
    '03_precision_comparison.png',
    '04_confusion_matrices.png',
    '05_pipeline_ranking.png',
}


def _make_results_dict(image_types=IMAGE_TYPES):
    """
    Minimal results dict that satisfies all chart functions that take
    results_ft / results_orig.  Each image-type entry has f1, recall,
    precision, best_threshold, and confusion_matrix.
    """
    return {
        itype: {
            'f1': 0.75,
            'recall': 0.80,
            'precision': 0.70,
            'best_threshold': 0.42,
            'confusion_matrix': np.array([[45, 5], [10, 40]], dtype=int),
        }
        for itype in image_types
    }


def _make_pipeline_metrics(pipelines=PIPELINES):
    """
    Minimal pipeline metrics dict for chart_pipeline_ranking.
    Each pipeline entry has recall_at_10 and map.
    """
    return {
        pipeline: {
            'recall_at_10': 0.80,
            'map': 0.70,
        }
        for pipeline in pipelines
    }


# ---------------------------------------------------------------------------
# Individual chart tests
# ---------------------------------------------------------------------------

def test_chart_f1_comparison_creates_file(tmp_path):
    """chart_f1_comparison saves 01_f1_comparison.png."""
    results_ft   = _make_results_dict()
    results_orig = _make_results_dict()
    chart_f1_comparison(results_ft, results_orig, charts_dir=str(tmp_path))

    assert (tmp_path / '01_f1_comparison.png').exists(), (
        '01_f1_comparison.png was not created'
    )


def test_chart_recall_comparison_creates_file(tmp_path):
    """chart_recall_comparison saves 02_recall_comparison.png."""
    results_ft   = _make_results_dict()
    results_orig = _make_results_dict()
    chart_recall_comparison(results_ft, results_orig, charts_dir=str(tmp_path))

    assert (tmp_path / '02_recall_comparison.png').exists(), (
        '02_recall_comparison.png was not created'
    )


def test_chart_precision_comparison_creates_file(tmp_path):
    """chart_precision_comparison saves 03_precision_comparison.png."""
    results_ft   = _make_results_dict()
    results_orig = _make_results_dict()
    chart_precision_comparison(results_ft, results_orig, charts_dir=str(tmp_path))

    assert (tmp_path / '03_precision_comparison.png').exists(), (
        '03_precision_comparison.png was not created'
    )


def test_chart_confusion_matrices_creates_file(tmp_path):
    """chart_confusion_matrices saves 04_confusion_matrices.png."""
    results_ft = _make_results_dict()
    chart_confusion_matrices(results_ft, charts_dir=str(tmp_path))

    assert (tmp_path / '04_confusion_matrices.png').exists(), (
        '04_confusion_matrices.png was not created'
    )


def test_chart_pipeline_ranking_creates_file(tmp_path):
    """chart_pipeline_ranking saves 05_pipeline_ranking.png."""
    pipeline_metrics_ft   = _make_pipeline_metrics()
    pipeline_metrics_orig = _make_pipeline_metrics()
    chart_pipeline_ranking(
        pipeline_metrics_ft, pipeline_metrics_orig, charts_dir=str(tmp_path)
    )

    assert (tmp_path / '05_pipeline_ranking.png').exists(), (
        '05_pipeline_ranking.png was not created'
    )


# ---------------------------------------------------------------------------
# Consolidated test: all 5 charts, exact file set, no extras
# ---------------------------------------------------------------------------

def test_all_five_charts_exact_files(tmp_path):
    """
    Call all 5 chart functions into the same tmp_path and assert:
      - Exactly 5 .png files are present
      - The filenames are exactly the expected set
      - No extra .png files are present
    """
    charts_dir = str(tmp_path)

    results_ft   = _make_results_dict()
    results_orig = _make_results_dict()
    pipeline_ft   = _make_pipeline_metrics()
    pipeline_orig = _make_pipeline_metrics()

    chart_f1_comparison(results_ft, results_orig, charts_dir=charts_dir)
    chart_recall_comparison(results_ft, results_orig, charts_dir=charts_dir)
    chart_precision_comparison(results_ft, results_orig, charts_dir=charts_dir)
    chart_confusion_matrices(results_ft, charts_dir=charts_dir)
    chart_pipeline_ranking(pipeline_ft, pipeline_orig, charts_dir=charts_dir)

    produced_pngs = {f for f in os.listdir(tmp_path) if f.endswith('.png')}

    # Exactly 5 files
    assert len(produced_pngs) == 5, (
        f'Expected exactly 5 .png files, got {len(produced_pngs)}: {produced_pngs}'
    )

    # Filenames match expected set
    assert produced_pngs == EXPECTED_PNG_FILES, (
        f'PNG files do not match expected set.\n'
        f'  Expected: {EXPECTED_PNG_FILES}\n'
        f'  Got:      {produced_pngs}\n'
        f'  Extra:    {produced_pngs - EXPECTED_PNG_FILES}\n'
        f'  Missing:  {EXPECTED_PNG_FILES - produced_pngs}'
    )


# ---------------------------------------------------------------------------
# Edge-case: charts work with minimal (single image-type) dicts
# ---------------------------------------------------------------------------

def test_charts_single_image_type(tmp_path):
    """Chart functions do not crash when given a single image-type entry."""
    results_ft   = _make_results_dict(image_types=['GFPGAN'])
    results_orig = _make_results_dict(image_types=['GFPGAN'])
    pipeline_ft   = _make_pipeline_metrics(pipelines=['GFPGAN'])
    pipeline_orig = _make_pipeline_metrics(pipelines=['GFPGAN'])
    charts_dir = str(tmp_path)

    chart_f1_comparison(results_ft, results_orig, charts_dir=charts_dir)
    chart_recall_comparison(results_ft, results_orig, charts_dir=charts_dir)
    chart_precision_comparison(results_ft, results_orig, charts_dir=charts_dir)
    chart_confusion_matrices(results_ft, charts_dir=charts_dir)
    chart_pipeline_ranking(pipeline_ft, pipeline_orig, charts_dir=charts_dir)

    produced_pngs = {f for f in os.listdir(tmp_path) if f.endswith('.png')}
    assert produced_pngs == EXPECTED_PNG_FILES


# ---------------------------------------------------------------------------
# Edge-case: confusion matrices without optional fields fall back gracefully
# ---------------------------------------------------------------------------

def test_chart_confusion_matrices_missing_optional_fields(tmp_path):
    """chart_confusion_matrices works when confusion_matrix and best_threshold are absent."""
    results_ft = {
        itype: {'f1': 0.5}   # no confusion_matrix, no best_threshold
        for itype in IMAGE_TYPES
    }
    chart_confusion_matrices(results_ft, charts_dir=str(tmp_path))

    assert (tmp_path / '04_confusion_matrices.png').exists()
