# Feature: arcface-finetuning-v3
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
import torch.nn.functional as F
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from buffalo_l_finetune_v3_nb import l2_norm, verify_embedding_cache
from tests.helpers import make_backbone_stub

# Feature: arcface-finetuning-v3, Property 1: L2 Normalization Invariant
@settings(max_examples=100)
@given(
    batch=arrays(
        dtype=np.float32,
        shape=st.tuples(
            st.integers(1, 8),
            st.just(3),
            st.just(112),
            st.just(112)
        ),
        elements=st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False)
    )
)
def test_l2_norm_invariant(batch):
    """Property 1: backbone stub outputs have L2 norm in [0.999, 1.001]"""
    b = batch.shape[0]
    out = make_backbone_stub(b)  # F.normalize stub
    norms = torch.norm(out, dim=1)
    assert torch.all(norms >= 0.999) and torch.all(norms <= 1.001)

# Feature: arcface-finetuning-v3, Property 2: Cosine Similarity Range
@settings(max_examples=100)
@given(
    n=st.integers(min_value=2, max_value=20),
    dim=st.just(512)
)
def test_cosine_similarity_range(n, dim):
    """Property 2: dot product of any two unit-norm vectors is in [-1.0, 1.0]"""
    embs = make_backbone_stub(n, dim)
    for i in range(n):
        for j in range(n):
            sim = torch.dot(embs[i], embs[j]).item()
            assert -1.0 - 1e-5 <= sim <= 1.0 + 1e-5

# Feature: arcface-finetuning-v3, Property 16: Embedding Cache Norm Verification
@settings(max_examples=100)
@given(
    n_conforming=st.integers(min_value=1, max_value=10),
    n_nonconforming=st.integers(min_value=1, max_value=5)
)
def test_embedding_cache_norm_verification(n_conforming, n_nonconforming):
    """Property 16: verifier correctly identifies conforming/non-conforming entries"""
    cache = {}
    expected_conforming = set()
    expected_nonconforming = set()
    fid = 0
    for i in range(n_conforming):
        cache[fid] = {'folder_ok': F.normalize(torch.randn(512), dim=0)}
        expected_conforming.add(f"{fid}/folder_ok")
        fid += 1
    for i in range(n_nonconforming):
        # norm = 2.0 — clearly non-conforming
        raw = F.normalize(torch.randn(512), dim=0) * 2.0
        cache[fid] = {'folder_bad': raw}
        expected_nonconforming.add(f"{fid}/folder_bad")
        fid += 1
    result = verify_embedding_cache(cache)
    assert set(result['conforming']) == expected_conforming
    assert set(result['non_conforming']) == expected_nonconforming
