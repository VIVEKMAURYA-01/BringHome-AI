import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from buffalo_l_finetune_v3_nb import ArcFaceLoss

# Feature: arcface-finetuning-v3, Property 12: ArcFace Hyperparameter Validation
@settings(max_examples=100)
@given(
    m=st.one_of(
        st.floats(max_value=0.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=1.0, allow_nan=False, allow_infinity=False),
        st.just(0.0),
        st.just(1.0),
    )
)
def test_arcface_invalid_margin_raises(m):
    """Property 12: m outside (0,1) raises ValueError"""
    if not (0.0 < m < 1.0):
        with pytest.raises(ValueError):
            ArcFaceLoss(512, 100, m=m)

@settings(max_examples=100)
@given(
    s=st.one_of(
        st.floats(max_value=0.0, allow_nan=False, allow_infinity=False),
        st.just(0.0),
        st.just(-1.0),
    )
)
def test_arcface_invalid_scale_raises(s):
    """Property 12: s <= 0 raises ValueError"""
    with pytest.raises(ValueError):
        ArcFaceLoss(512, 100, s=s)

import tempfile

# Feature: arcface-finetuning-v3, Property 13: Missing Folder Reporting
def _validate_source_folders(dataset_root, source_folder_names):
    """Pure function mimicking the startup validation from Cell 1."""
    missing = [f for f in source_folder_names if not os.path.isdir(os.path.join(dataset_root, f))]
    if missing:
        raise FileNotFoundError(f"Missing SOURCE_FOLDERS under DATASET_ROOT='{dataset_root}': {missing}")

@settings(max_examples=100)
@given(n_missing=st.integers(min_value=1, max_value=6))
def test_missing_folder_reporting(n_missing):
    """Property 13: FileNotFoundError message lists ALL n_missing folder names"""
    all_folders = ['GFPGAN_input', 'GFPGAN_output', 'Pix2Pix_input', 'Pix2Pix_output', 'SAM_input', 'SAM_output']
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create only (6 - n_missing) folders; leave n_missing absent
        present_folders = all_folders[:6 - n_missing]
        missing_folders = all_folders[6 - n_missing:]
        for f in present_folders:
            os.makedirs(os.path.join(tmpdir, f))
        with pytest.raises(FileNotFoundError) as exc_info:
            _validate_source_folders(tmpdir, all_folders)
        error_msg = str(exc_info.value)
        for missing_f in missing_folders:
            assert missing_f in error_msg, f"Missing folder '{missing_f}' not in error: {error_msg}"


# Feature: arcface-finetuning-v3, Property 14: Checkpoint Save Strict Improvement
def _checkpoint_manager(epoch_losses):
    """
    Pure function simulating checkpoint logic: saves iff current loss < all previous.
    Returns list of (epoch_idx, loss) pairs where checkpoint was saved.
    """
    saved = []
    best_loss = float('inf')
    for epoch, loss in enumerate(epoch_losses):
        if loss < best_loss:
            best_loss = loss
            saved.append((epoch, loss))
    return saved

@settings(max_examples=100)
@given(losses=st.lists(st.floats(min_value=0.01, max_value=10.0, allow_nan=False, allow_infinity=False), min_size=1, max_size=20))
def test_checkpoint_save_strict_improvement(losses):
    """Property 14: checkpoint written iff current loss < all previous (strictly)"""
    saved = _checkpoint_manager(losses)
    # Verify saves are strictly decreasing
    save_losses = [loss for _, loss in saved]
    for i in range(1, len(save_losses)):
        assert save_losses[i] < save_losses[i-1], f"Non-strict improvement at save {i}: {save_losses[i]} >= {save_losses[i-1]}"
    # Verify no plateau saves (equal losses don't trigger save)
    for i, loss in enumerate(losses):
        preceding = losses[:i]
        if preceding and loss >= min(preceding):
            # This epoch should NOT have saved
            assert not any(epoch == i for epoch, _ in saved), f"Plateau save at epoch {i} with loss {loss}"
