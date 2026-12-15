"""Auxiliary stable-anchor selection; final EGD emissions remain p0."""

import numpy as np
from .core import viterbi_split


def safe_prob(probability: np.ndarray) -> np.ndarray:
    result = np.asarray(probability, dtype=np.float32).copy()
    if not np.isfinite(result).all():
        raise ValueError("Probabilities must be finite")
    result = np.clip(result, 1e-7, 1.0)
    result /= result.sum(axis=-1, keepdims=True)
    return result


def repair_isolated(p0: np.ndarray, branches: np.ndarray) -> np.ndarray:
    p, branches = safe_prob(p0), safe_prob(branches)
    if branches.ndim != 4 or p.shape != (7, branches.shape[1], 6) or branches.shape[0] != 7 or branches.shape[-1] != 6:
        raise ValueError("p0 (7,n,6); branches (7,n,n_branches,6) are required")
    pred = p.argmax(2)
    conf = p.max(2)
    ordered = np.sort(p, axis=-1)
    margin = ordered[..., -1] - ordered[..., -2]
    agreement = (branches.argmax(3) == pred[:, :, None]).mean(2)
    corrected = p.copy()
    for t in range(1, 6):
        isolated = (pred[t - 1] == pred[t + 1]) & (pred[t] != pred[t - 1])
        weak = (
            (conf[t] < 0.65).astype(np.int8)
            + (margin[t] < 0.20).astype(np.int8)
            + (agreement[t] < 0.60).astype(np.int8)
        ) >= 2
        mask = isolated & weak
        corrected[t, mask] = (p[t - 1, mask] + p[t, mask] + p[t + 1, mask]) / 3.0
    return safe_prob(corrected)


def estimate_year_effect(p1: np.ndarray) -> dict:
    p = np.asarray(p1)
    labels = p.argmax(-1)
    q = np.clip(p, 1e-3, None)
    e = np.log(q[..., 4]) - np.log(np.delete(q, 4, axis=-1).max(-1))
    e = np.where(labels == 4, np.maximum(e, 1e-6), np.minimum(e, -1e-6)).astype(np.float64)
    ambiguous = np.median(np.abs(e), 0) <= 2.0
    if not ambiguous.any():
        raise ValueError("No panel sites meet the ambiguous-support criterion median(abs(e)) <= 2")
    m = np.median(e, 0)
    b = np.median(e[:, ambiguous] - m[ambiguous], axis=1)
    t = np.arange(7, dtype=np.float64)
    i, j = np.triu_indices(7, 1)
    slope = float(np.median((b[j] - b[i]) / (t[j] - t[i])))
    intercept = float(np.median(b - slope * t))
    return {"b": b, "r": b - (intercept + slope * t), "slope": slope, "intercept": intercept}


def select_anchors(p0: np.ndarray, branches: np.ndarray, year_residual: np.ndarray | None = None) -> dict:
    """Panel p0 and calibrated branch probabilities -> auxiliary anchor path and year residual."""
    p1 = repair_isolated(p0, branches)
    effect = estimate_year_effect(p1) if year_residual is None else {"r": np.asarray(year_residual)}
    if effect["r"].shape != (7,):
        raise ValueError("year_residual must contain seven values")
    q = p1.copy()
    q[..., 4] = q[..., 4] * np.exp(-effect["r"])[:, None]
    # The adjusted supports are not renormalised.
    y = viterbi_split(q, 1.0, 3.0)
    return {"labels": y, "r": effect["r"]}
