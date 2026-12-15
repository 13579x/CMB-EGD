"""Location-equal reference metrics; results are proportions."""

import numpy as np

METRICS = ("stable_any_switch", "endpoint_detection", "endpoint_direction", "boundary_accuracy", "oa")


def vectors(y, ref):
    change = (ref[1:] != ref[:-1]).any(0)
    ix = np.flatnonzero(change)
    t = (ref[1:, change] != ref[:-1, change]).argmax(0) + 1
    det = y[0] != y[-1]
    boundary = np.zeros(ref.shape[1], float)
    boundary[ix] = (y[t - 1, ix] == ref[t - 1, ix]) & (y[t, ix] == ref[t, ix])
    return dict(
        stable_any_switch=(y[1:] != y[:-1]).any(0).astype(float),
        endpoint_detection=det.astype(float),
        endpoint_direction=(det & (y[0] == ref[0]) & (y[-1] == ref[-1])).astype(float),
        boundary_accuracy=boundary,
        oa=(y == ref).mean(0),
    )


def masks(ref):
    change = (ref[1:] != ref[:-1]).any(0)
    return {
        k: ~change if k == "stable_any_switch" else np.ones(ref.shape[1], bool) if k == "oa" else change
        for k in METRICS
    }


def score(y, ref):
    v = vectors(y, ref)
    return {k: float(v[k][mask].mean()) for k, mask in masks(ref).items()}


def evaluate(labels, reference):
    """Shape (7,n), classes 0..5, at most one true transition per site.

    Empty stable/change strata return NaN for their respective metrics.
    Boundary accuracy requires both classes around the reference boundary.
    """
    labels = np.asarray(labels)
    reference = np.asarray(reference)
    if labels.shape != reference.shape or labels.ndim != 2 or labels.shape[0] != 7:
        raise ValueError("Labels and reference must have shape (7,n)")
    if not np.isin(labels, np.arange(6)).all() or not np.isin(reference, np.arange(6)).all():
        raise ValueError("Use classes 0..5")
    if ((reference[1:] != reference[:-1]).sum(0) > 1).any():
        raise ValueError("Reference boundary requires at most one transition")
    v = vectors(labels, reference)
    return {k: float(v[k][mask].mean()) if mask.any() else float("nan") for k, mask in masks(reference).items()}


def evaluate_change_events(labels, reference, tolerance=0):
    """Binary annual change events, separately from class-identity accuracy.

    Arrays have shape (7,n), classes 0..5, at most one reference event per
    site. Each reference matches at most one prediction at the same site;
    all additional predicted boundaries are false positives. ``tolerance``
    is an integer number of annual boundaries. All sites, including stable
    sites, contribute predicted events. Rates are reference-sample estimates.
    """
    y, r = np.asarray(labels), np.asarray(reference)
    if y.shape != r.shape or y.ndim != 2 or y.shape[0] != 7:
        raise ValueError("Labels and reference must have shape (7,n)")
    if not np.isin(y, np.arange(6)).all() or not np.isin(r, np.arange(6)).all():
        raise ValueError("Use classes 0..5")
    if not isinstance(tolerance, (int, np.integer)) or tolerance < 0:
        raise ValueError("Tolerance must be a non-negative integer")
    actual, predicted = r[1:] != r[:-1], y[1:] != y[:-1]
    if (actual.sum(0) > 1).any():
        raise ValueError("Reference allows at most one event per site")
    tp = 0
    for i in np.flatnonzero(actual.any(0)):
        true_boundary = np.flatnonzero(actual[:, i])[0]
        tp += int(np.any(np.abs(np.flatnonzero(predicted[:, i]) - true_boundary) <= tolerance))
    nr, npred = int(actual.sum()), int(predicted.sum())
    return dict(
        TP=tp,
        FP=npred - tp,
        FN=nr - tp,
        change_PA=tp / nr if nr else float("nan"),
        change_UA=tp / npred if npred else float("nan"),
        change_F1=2 * tp / (nr + npred) if nr + npred else float("nan"),
    )
