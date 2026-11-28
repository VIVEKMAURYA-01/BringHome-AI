import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from buffalo_l_finetune_v3_nb import ArcFaceLoss

def test_arcface_default_margin():
    loss = ArcFaceLoss(512, 100)
    assert loss.m == 0.3

def test_arcface_default_scale():
    loss = ArcFaceLoss(512, 100)
    assert loss.s == 64.0

def test_arcface_custom_values():
    loss = ArcFaceLoss(512, 100, s=32.0, m=0.5)
    assert loss.m == 0.5
    assert loss.s == 32.0
