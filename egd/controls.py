"""Controls and evidence ablations in the common Viterbi framework."""

import numpy as np
from .core import decode, viterbi_split

# Penalty multipliers that match each method to EGD's development-set any-switch rate (2.185%).
MATCHED_MULTIPLIERS = {
    "EGD": 1.0,
    "A-raw": 1.082662,
    "A-agn": 1.090508,
    "FIX": 0.878126,
    "P-JS": 1.224054,
    "P-JSnorm": 2.395649,
}
PERM_SEED = 20261010


def js(p):
    q = p.astype(np.float64)
    q = q / q.sum(-1, keepdims=True)
    a, b = q[:-1], q[1:]
    m = (a + b) / 2
    terms = lambda x: np.where(x > 0, x * (np.log(np.maximum(x, 1e-300)) - np.log(np.maximum(m, 1e-300))), 0)
    ans = (terms(a) + terms(b)).sum(-1) / (2 * np.log(2))
    assert np.nanmin(ans) >= -1e-12 and np.nanmax(ans) <= 1 + 1e-12
    return np.clip(ans, 0, 1)


def js_gate(p, normalised, bg):
    j = js(p)
    z = (j - bg[0][:, None]) / bg[1][:, None] if normalised else j
    g = np.ones_like(p, dtype=np.float64)
    g[1:] = np.exp(-0.25 * np.clip(z, -2, 4))[:, :, None] if normalised else np.exp(-z)[:, :, None]
    return g


def fit_js_background(panel_p0):
    """Unlabelled panel probabilities (7,n,6); year-pair median and MAD."""
    j = js(panel_p0)
    centre = np.median(j, axis=1)
    scale = np.maximum(1.4826 * np.median(np.abs(j - centre[:, None]), axis=1), 1e-6)
    return centre, scale


def permute_evidence(z, seed=PERM_SEED):
    """PERM: permute evidence across sites within each year pair; the first year is unused."""
    z = np.asarray(z)
    rng = np.random.default_rng(seed)
    out = z.copy()
    for t in range(1, z.shape[0]):
        out[t] = z[t, rng.permutation(z.shape[1])]
    return out


def decode_evidence(p0, z, multiplier=1.0):
    """EGD, A-raw, A-agn or PERM evidence with both baseline penalties scaled by a common multiplier."""
    return decode(p0, z, penalty_nonbuilt=2 * multiplier, penalty_built=4.5 * multiplier)


def decode_control(p0, method="FIX", multiplier=1.0, background=None):
    """Decode with FIX, P-JS or P-JSnorm; multiplier scales both baseline penalties."""
    p0 = np.asarray(p0, dtype=float)
    if p0.ndim != 3 or p0.shape[0] != 7 or p0.shape[-1] != 6:
        raise ValueError("p0 must have shape (7,n,6)")
    if not np.isfinite(p0).all() or (p0 < 0).any() or not np.allclose(p0.sum(-1), 1, atol=1e-5):
        raise ValueError("Invalid probabilities")
    if not np.isfinite(multiplier) or multiplier < 0:
        raise ValueError("Invalid multiplier")
    if method == "FIX":
        gate = None
    elif method in ("P-JS", "P-JSnorm"):
        if method == "P-JSnorm" and background is None:
            raise ValueError("Supply unlabelled-panel background")
        gate = js_gate(p0, method == "P-JSnorm", background)
    else:
        raise ValueError("Unknown control")
    return viterbi_split(p0, 2 * multiplier, 4.5 * multiplier, gate)
