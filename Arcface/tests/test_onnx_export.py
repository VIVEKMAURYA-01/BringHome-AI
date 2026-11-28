# Feature: arcface-finetuning-v3, Property 15: ONNX PyTorch Embedding Consistency
"""
Integration tests for ONNX export — Property 15.

These tests are skipped automatically when:
  - No .pth checkpoint file is found at BEST_CHECKPOINT_PATH, OR
  - onnxruntime is not installed

Property 15: For any valid 112×112 RGB face image, the cosine similarity between
the embedding produced by the PyTorch checkpoint and the embedding produced by
the exported ONNX model SHALL differ by at most 0.01 in absolute value.

Validates: Requirements 7.2
"""

import sys
import os

# Ensure the Arcface package root is on the path so we can import from
# buffalo_l_finetune_v3_nb (which lives one level above this tests/ dir).
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
import torch
import torch.nn.functional as F

# Skip the entire module if onnxruntime is not installed.
ort = pytest.importorskip('onnxruntime', reason='onnxruntime not installed — skipping ONNX export tests')

from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

# ---------------------------------------------------------------------------
# Path constants — mirrors the design doc configuration block.
# ---------------------------------------------------------------------------
BEST_CHECKPOINT_PATH = '/kaggle/working/best_backbone_v3.pth'
ONNX_OUTPUT_PATH     = '/kaggle/working/w600k_r50_v3_finetuned.onnx'

# Allow overriding via environment variables for local testing.
BEST_CHECKPOINT_PATH = os.environ.get('ARCFACE_CHECKPOINT_PATH', BEST_CHECKPOINT_PATH)
ONNX_OUTPUT_PATH     = os.environ.get('ARCFACE_ONNX_PATH', ONNX_OUTPUT_PATH)

# ---------------------------------------------------------------------------
# Availability checks — evaluated once at import time for skipif decorators.
# ---------------------------------------------------------------------------
_checkpoint_exists = os.path.isfile(BEST_CHECKPOINT_PATH)
_onnx_exists       = os.path.isfile(ONNX_OUTPUT_PATH)
_models_available  = _checkpoint_exists and _onnx_exists

_skip_reason = []
if not _checkpoint_exists:
    _skip_reason.append(f'checkpoint not found: {BEST_CHECKPOINT_PATH}')
if not _onnx_exists:
    _skip_reason.append(f'ONNX model not found: {ONNX_OUTPUT_PATH}')

_SKIP_REASON_MSG = '; '.join(_skip_reason) if _skip_reason else ''


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def pytorch_backbone():
    """
    Loads the fine-tuned Backbone from the .pth checkpoint.

    Skips (not fails) the test if the checkpoint is absent.
    """
    if not _checkpoint_exists:
        pytest.skip(f'PyTorch checkpoint not found: {BEST_CHECKPOINT_PATH}')

    from buffalo_l_finetune_v3_nb import Backbone

    model = Backbone()
    state = torch.load(BEST_CHECKPOINT_PATH, map_location='cpu')
    # Support both raw state_dict and wrapped checkpoints.
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']
    elif isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    model.load_state_dict(state)
    model.eval()
    return model


@pytest.fixture(scope='module')
def onnx_session():
    """
    Creates an onnxruntime InferenceSession for the exported ONNX model.

    Skips the test if the .onnx file is absent.
    """
    if not _onnx_exists:
        pytest.skip(f'ONNX model not found: {ONNX_OUTPUT_PATH}')

    session = ort.InferenceSession(
        ONNX_OUTPUT_PATH,
        providers=['CPUExecutionProvider'],
    )
    return session


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors (L2-normalised dot product)."""
    a_norm = a / (np.linalg.norm(a) + 1e-8)
    b_norm = b / (np.linalg.norm(b) + 1e-8)
    return float(np.dot(a_norm, b_norm))


def _pt_embedding(model: torch.nn.Module, img_np: np.ndarray) -> np.ndarray:
    """
    Run a single image through the PyTorch Backbone.

    Args:
        model:  Backbone in eval mode (CPU).
        img_np: numpy array shape (1, 3, 112, 112), dtype float32, values in [0, 1].

    Returns:
        1-D numpy array of shape (512,), L2-normalised.
    """
    with torch.no_grad():
        tensor = torch.from_numpy(img_np)          # (1, 3, 112, 112)
        emb = model(tensor)                        # (1, 512)
        return emb.squeeze(0).numpy()              # (512,)


def _onnx_embedding(session, img_np: np.ndarray) -> np.ndarray:
    """
    Run a single image through the ONNX model via onnxruntime.

    Args:
        session: onnxruntime.InferenceSession.
        img_np:  numpy array shape (1, 3, 112, 112), dtype float32, values in [0, 1].

    Returns:
        1-D numpy array of shape (512,), L2-normalised.
    """
    input_name = session.get_inputs()[0].name   # expected: 'input.1'
    outputs = session.run(None, {input_name: img_np})
    emb = outputs[0]                             # (1, 512) or (512,)
    return np.array(emb).reshape(-1)             # (512,)


# ---------------------------------------------------------------------------
# Property 15: ONNX PyTorch Embedding Consistency
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _models_available, reason=_SKIP_REASON_MSG or 'models unavailable')
@settings(
    max_examples=100,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    images=st.lists(
        arrays(
            dtype=np.float32,
            shape=(1, 3, 112, 112),
            elements=st.floats(min_value=0.0, max_value=1.0,
                               allow_nan=False, allow_infinity=False),
        ),
        min_size=5,
        max_size=5,
    )
)
def test_onnx_pytorch_embedding_consistency(pytorch_backbone, onnx_session, images):
    """
    Property 15: ONNX PyTorch Embedding Consistency

    For any 5 random 112×112 RGB images, the cosine similarity between embeddings
    produced by the PyTorch checkpoint and the ONNX model must satisfy:
        abs(1.0 - cosine_similarity(pt_emb, onnx_emb)) <= 0.01

    Both models return L2-normalised 512-dim vectors, so the cosine similarity of
    identical vectors should be exactly 1.0; the tolerance of 0.01 accounts for
    floating-point precision differences between PyTorch and the ONNX runtime.

    Validates: Requirements 7.2
    """
    for img_np in images:
        pt_emb   = _pt_embedding(pytorch_backbone, img_np)
        onnx_emb = _onnx_embedding(onnx_session, img_np)

        cosine_sim = _cosine_similarity(pt_emb, onnx_emb)
        diff       = abs(1.0 - cosine_sim)

        assert diff <= 0.01, (
            f'ONNX/PyTorch cosine diff {diff:.6f} exceeds threshold 0.01 '
            f'(cosine_sim={cosine_sim:.6f})'
        )


# ---------------------------------------------------------------------------
# Smoke test: verify ONNX input/output tensor names (Requirement 7.1)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _onnx_exists, reason=_SKIP_REASON_MSG or 'ONNX model unavailable')
def test_onnx_tensor_names(onnx_session):
    """
    Unit test: the exported ONNX model must expose input name 'input.1'
    and output name '683', matching the buffalo_l ONNX interface.

    Validates: Requirements 7.1
    """
    input_names  = [inp.name for inp in onnx_session.get_inputs()]
    output_names = [out.name for out in onnx_session.get_outputs()]

    assert 'input.1' in input_names,  (
        f"Expected input name 'input.1', got {input_names}"
    )
    assert '683' in output_names, (
        f"Expected output name '683', got {output_names}"
    )
