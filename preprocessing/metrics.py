"""Overlap metrics for comparing two masks in the same coordinate space.

Both masks must already share geometry. Comparing a mask in original
coordinates against one in preprocessed coordinates produces a number, and the
number is meaningless; use :func:`preprocessing.apply_geometry_to_mask` first.
"""

from __future__ import annotations

import numpy as np

__all__ = ["dice", "iou", "pixel_confusion"]


def _binary(a: np.ndarray) -> np.ndarray:
    return (np.asarray(a) > 0).astype(np.uint8)


def dice(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    """Sorensen-Dice coefficient. Two empty masks score 0, not 1.

    That convention matters when averaging over a dataset: scoring an empty
    prediction against an empty truth as a perfect 1.0 inflates the mean on any
    set with negative cases. Decide explicitly how to handle true negatives
    rather than letting this function decide for you.
    """
    a, b = _binary(a), _binary(b)
    intersection = int((a & b).sum())
    return float(2 * intersection / (a.sum() + b.sum() + eps))


def iou(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    """Intersection over union."""
    a, b = _binary(a), _binary(b)
    intersection = int((a & b).sum())
    union = int((a | b).sum())
    return float(intersection / (union + eps))


def pixel_confusion(prediction: np.ndarray, truth: np.ndarray) -> dict:
    """Pixel-level confusion counts and rates.

    Returns ``tp``, ``fp``, ``fn``, ``tn`` plus ``sensitivity``, ``precision``
    and ``specificity``. A rate whose denominator is zero is ``nan`` rather
    than 0, so an undefined rate cannot be averaged in as though it were a
    measured zero.
    """
    prediction, truth = _binary(prediction), _binary(truth)
    tp = int((prediction & truth).sum())
    fp = int((prediction & (1 - truth)).sum())
    fn = int(((1 - prediction) & truth).sum())
    tn = int(((1 - prediction) & (1 - truth)).sum())
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "sensitivity": tp / (tp + fn) if (tp + fn) else float("nan"),
        "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
    }
