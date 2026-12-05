"""Checks for stage 11 helpers:  .venv/bin/python -m pytest training/test_real.py"""
import numpy as np

import ai4mars_data as D
import real as R


def test_renumber_matches_our_class_order():
    # AI4Mars: 0 soil, 1 bedrock, 2 sand, 3 big rock, 255 none
    theirs = np.array([0, 1, 2, 3, 255], np.uint8)
    ours = D.RENUMBER[theirs]
    assert [R.NAMES[k] for k in ours[:4]] == ["soil", "bedrock", "sand", "rock"]
    assert ours[4] == D.IGNORE


def test_iou_perfect_and_ignored():
    y = np.array([0, 1, 2, 3, 255])
    m = R.confusion(np.array([0, 1, 2, 3, 0]), y)
    assert np.allclose(R.iou(m), 1)


def test_sky_answer_counts_as_a_miss():
    y = np.array([0, 0, 1, 1])
    m = R.confusion(np.array([0, 4, 1, 1]), y)          # one soil pixel called sky
    assert np.allclose(R.iou(m)[:2], [0.5, 1.0])


def test_wrong_class_hurts_both():
    y = np.array([0, 0, 1, 1])
    m = R.confusion(np.array([0, 1, 1, 1]), y)          # one soil pixel called sand
    assert np.allclose(R.iou(m)[:2], [0.5, 2 / 3])
