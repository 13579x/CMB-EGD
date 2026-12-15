"""Evidence-gated decoding for seven annual observations and six land-cover classes."""

from __future__ import annotations
from pathlib import Path
import warnings
import numpy as np

B = 4
N_PAIR, N_CLS = 6, 6
MIN_ANCHOR, U_CLIP, Z_CLIP, EPS = 30, 10.0, (-2.0, 4.0), 1e-6
LAM_NB, LAM_B = 2.0, 4.5
CLASS_NAMES = ("forest", "shrub/grass", "paddy", "dryland", "built-up", "water")


def viterbi_split(
    p: np.ndarray, lam_nb: float = LAM_NB, lam_b: float = LAM_B, gate: np.ndarray | None = None
) -> np.ndarray:
    """p (T, n, C) -> labels (T, n) maximising sum ln p_t(y_t) minus the switch penalties; gate (T, n, C) scales the
    penalty of a switch out of class c at year t (EGD), None = 1."""
    lp = np.log(np.clip(p, 1e-6, None)).astype(np.float64)
    T, n, C = lp.shape
    pen = lam_nb * (1 - np.eye(C))
    pen[B, :] = pen[:, B] = lam_b
    pen[B, B] = 0.0
    dp, bp = lp[0], np.zeros((T, n, C), np.int8)
    for t in range(1, T):
        sc = dp[:, :, None] - (pen[None] if gate is None else pen[None] * gate[t][:, :, None])
        bp[t] = sc.argmax(1)
        dp = sc.max(1) + lp[t]
    y = np.empty((T, n), np.int8)
    y[-1] = dp.argmax(-1)
    for t in range(T - 1, 0, -1):
        y[t - 1] = bp[t][np.arange(n), y[t]]
    return y


def nmad(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.nanmedian(x, axis=0)
    return med, 1.4826 * np.nanmedian(np.abs(x - med), axis=0)


def ref_scale(x: np.ndarray) -> tuple[float, float]:
    """Robust location / scale of a 1-D anchor statistic; MAD = 0 falls back to 1.2533 x mean absolute deviation."""
    med, mad = nmad(x)
    if not mad > 0:
        mad = 1.2533 * np.nanmean(np.abs(x - med))
    return med, mad


def logdist(D: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """D (n, d) -> ln RMS of the clipped robust residual; NaN when fewer than half of the features are valid."""
    u = np.clip((D - mu) / sd, -U_CLIP, U_CLIP)
    ok = np.isfinite(u)
    k = ok.sum(-1)
    ss = np.where(ok, u * u, 0.0).sum(-1)
    return np.where(k >= D.shape[-1] / 2, 0.5 * np.log(np.maximum(ss / np.maximum(k, 1), EPS * EPS)), np.nan)


def anchor_stats(Dp: np.ndarray, anc: np.ndarray, mode: str = "cls") -> dict[str, np.ndarray]:
    """Panel deltas of one branch (P, n, d), anchors (P, n, C) -> per year pair and from-class feature location /
    scale mu, sd (P, C, d), class-agnostic flag fb (P, C) (< 30 anchors) and the anchor ln-distance location / scale
    med, mad (P, C).

    mode "cls": year pair x predecessor class (EGD); "agn": year pair only (A-agn); "raw": no drift normalisation,
    i.e. zero location and one scale pooled over all year pairs and classes (A-raw)."""
    if mode not in ("cls", "agn", "raw"):
        raise ValueError("mode must be 'cls', 'agn' or 'raw'")
    d = Dp.shape[-1]
    if mode == "raw":
        a_any = anc.any(-1)
        sd1 = np.fmax(1.4826 * np.nanmedian(np.abs(Dp[a_any]), axis=0), 1e-12)
        mu, sd = np.zeros((N_PAIR, N_CLS, d)), np.tile(sd1, (N_PAIR, N_CLS, 1))
        ld = np.concatenate([logdist(Dp[p], mu[p, 0], sd1)[a_any[p]] for p in range(N_PAIR)])
        med, mad = ref_scale(ld)
        shape = (N_PAIR, N_CLS)
        return {"mu": mu, "sd": sd, "fb": np.ones(shape, bool), "med": np.full(shape, med), "mad": np.full(shape, mad)}
    mu, sd, fb = np.zeros((N_PAIR, N_CLS, d)), np.ones((N_PAIR, N_CLS, d)), np.ones((N_PAIR, N_CLS), bool)
    for p in range(N_PAIR):
        ma, sa = nmad(Dp[p][anc[p].any(-1)])
        for c in range(N_CLS):
            m = anc[p, :, c]
            if mode == "cls" and m.sum() >= MIN_ANCHOR:
                mu[p, c], sd[p, c] = nmad(Dp[p][m])
                fb[p, c] = False
            else:
                mu[p, c], sd[p, c] = ma, sa
    floor = 0.01 * np.nanmedian(sd.reshape(-1, d), axis=0)
    sd = np.fmax(sd, np.fmax(floor, 1e-12))
    med, mad = np.zeros((N_PAIR, N_CLS)), np.zeros((N_PAIR, N_CLS))
    for p in range(N_PAIR):
        a_any, ld = anc[p].any(-1), {}
        for c in range(N_CLS):
            key = -1 if fb[p, c] else c
            if key not in ld:
                ld[key] = logdist(Dp[p], mu[p, c], sd[p, c])
            med[p, c], mad[p, c] = ref_scale(ld[key][a_any if fb[p, c] else anc[p, :, c]])
    return {"mu": mu, "sd": sd, "fb": fb, "med": med, "mad": mad}


def validate_cubes(cubes: list[np.ndarray]) -> None:
    if len(cubes) != 3:
        raise ValueError("Supply embedding, optical and SAR evidence cubes, in that order")
    n = cubes[0].shape[1] if cubes[0].ndim == 3 else -1
    for x in cubes:
        if x.ndim != 3 or x.shape[:2] != (7, n) or x.shape[2] < 1:
            raise ValueError("Each evidence cube must have shape (7, n_sites, n_features)")
        if np.isinf(x).any():
            raise ValueError("Use NaN for missing features, not infinity")


def prepare_evidence(
    embedding: np.ndarray, optical: np.ndarray, sar: np.ndarray, ndvi_count: np.ndarray
) -> list[np.ndarray]:
    """Optical input: 20 annual index statistics; counts are valid 10-day NDVI observations."""
    cubes = [np.asarray(x, dtype=np.float32).copy() for x in (embedding, optical, sar)]
    validate_cubes(cubes)
    if np.asarray(ndvi_count).shape != cubes[1].shape[:2]:
        raise ValueError("ndvi_count must have shape (7, n_sites)")
    cubes[1][np.asarray(ndvi_count) < 4] = np.nan
    return cubes


def fit_background(cubes: list[np.ndarray], anchor_labels: np.ndarray, mode: str = "cls") -> dict[str, np.ndarray]:
    """Estimate year-pair × predecessor-class backgrounds from unlabelled-panel auxiliary paths.

    mode "cls" is EGD; "agn" and "raw" give the A-agn and A-raw ablations (see anchor_stats)."""
    validate_cubes(cubes)
    y = np.asarray(anchor_labels)
    if y.shape != cubes[0].shape[:2] or not np.isin(y, np.arange(6)).all():
        raise ValueError("anchor_labels must have shape (7,n_sites), with classes 0..5")
    anchors = (y[1:] == y[:-1])[..., None] & (y[1:, :, None] == np.arange(N_CLS))
    if not anchors.any(axis=(1, 2)).all():
        raise ValueError("Every year pair needs at least one auxiliary stable anchor")
    result = {"n_anchor": anchors.sum(1)}
    for b, cube in enumerate(cubes):
        stats = anchor_stats(cube[1:] - cube[:-1], anchors, mode)
        result.update({f"{key}_{b}": value for key, value in stats.items()})
    return result


def change_evidence(cubes: list[np.ndarray], background: dict[str, np.ndarray], chunk: int = 200000) -> np.ndarray:
    """Return (7,n_sites,6) float32 evidence. First year and unsupported evidence are NaN."""
    validate_cubes(cubes)
    if chunk < 1:
        raise ValueError("chunk must be positive")
    if any(x.shape[-1] != background[f"mu_{b}"].shape[-1] for b, x in enumerate(cubes)):
        raise ValueError("Feature dimensions differ from those of the fitted background")
    n = cubes[0].shape[1]
    z = np.full((7, n, N_CLS), np.nan, np.float32)
    for s in range(0, n, chunk):
        sl = slice(s, min(s + chunk, n))
        for p in range(N_PAIR):
            zb = np.full((len(cubes), sl.stop - s, N_CLS), np.nan, np.float32)
            for b, x in enumerate(cubes):
                D, ld = x[p + 1, sl] - x[p, sl], {}
                for c in range(N_CLS):
                    key = -1 if background[f"fb_{b}"][p, c] else c
                    if key not in ld:
                        ld[key] = logdist(D, background[f"mu_{b}"][p, c], background[f"sd_{b}"][p, c])
                    if background[f"mad_{b}"][p, c] > 0:
                        zb[b, :, c] = (ld[key] - background[f"med_{b}"][p, c]) / background[f"mad_{b}"][p, c]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                z[p + 1, sl] = np.nanmean(zb, 0)
    return z


def decode(
    p0: np.ndarray, z: np.ndarray, alpha: float = 0.25, penalty_nonbuilt: float = 2.0, penalty_built: float = 4.5
) -> np.ndarray:
    """Decode original fused p0 using predecessor-class evidence; labels are zero-based."""
    p0, z = np.asarray(p0), np.asarray(z)
    if p0.ndim != 3 or p0.shape[0] != 7 or p0.shape[-1] != 6 or z.shape != p0.shape:
        raise ValueError("p0 and z must have shape (7,n_sites,6)")
    if not np.isfinite(p0).all() or (p0 < 0).any() or not np.allclose(p0.sum(-1), 1, atol=1e-5):
        raise ValueError("p0 must contain finite, non-negative class probabilities summing to one")
    if not all(np.isfinite(v) and v >= 0 for v in (alpha, penalty_nonbuilt, penalty_built)):
        raise ValueError("Gate coefficient and penalties must be finite and non-negative")
    gate = np.where(np.isfinite(z), np.exp(-alpha * np.clip(z, *Z_CLIP)), 1.0)
    return viterbi_split(p0, penalty_nonbuilt, penalty_built, gate)


def save_background(path: str | Path, background: dict[str, np.ndarray]) -> None:
    np.savez_compressed(path, **background)


def load_background(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}
