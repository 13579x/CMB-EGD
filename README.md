# CMB-EGD core

Evidence-gated decoding for seven-year, six-class land-cover sequences. Annual fused class probabilities are combined with drift-normalised feature-change evidence conditioned on year pair and candidate predecessor class.

## Install and run

Python 3.10+ and NumPy are required. Run from this directory:

```bash
python -m pip install .
python examples/run_example.py
python -m egd example_output/decode_input.npz example_output/decoded.npz
python -m unittest discover -s tests -v
```

The example uses synthetic data.

## Inputs and outputs

Arrays use **year-major** order: `(7, n_sites, n_features)` or `(7, n_sites, 6)` for probabilities/evidence. Class codes are **0 forest, 1 shrub/grass, 2 paddy, 3 dryland, 4 built-up, 5 water**. Raster products may use different storage codes; map them explicitly before using this API.

`p0` is the calibrated annual fused posterior, with finite non-negative components summing to one. It is the final decoder's emission probability. Calibrated branch probabilities have shape `(7,n_sites,n_branches,6)` and are used only for auxiliary anchor selection. They must be finite for every branch: an unavailable branch stays in the branch-agreement denominator, so supply the classifier output for that branch rather than NaN. RF training, probability calibration and feature extraction are upstream inputs to this core package.

`prepare_evidence` accepts embedding (64 dimensions in the paper), optical (20 annual statistics), SAR (73 dimensions), and valid NDVI 10-day observation counts `(7,n_sites)`. Optical statistics are mean, standard deviation, minimum, maximum and range, in that order for each of NDVI, EVI, NDMI and NBR. NBR is computed from NIR and SWIR2. Do not include coverage descriptors, terrain or the full 168-dimensional S2 classification vector. NaN represents missing features; years with fewer than four NDVI observations have all optical evidence masked.

## Workflow

1. Use `select_anchors(panel_p0, panel_branch_probabilities)` on the unlabelled panel. Weak A–B–A events are identified from the unchanged original probabilities: at least two of maximum probability <0.65, margin <0.20, and branch agreement <0.60. Their full vectors are replaced by the three-year mean, without recursive updates.
2. The auxiliary procedure estimates a built-up annual support residual on sites with median absolute log support ≤2, removes a Theil–Sen linear trend, scales only built-up support by `exp(-r)`, and runs auxiliary Viterbi with penalties 1/3. These adjusted supports remain unnormalised. Numerical support uses a 1e-3 probability floor and a 1e-6 signed tie guard.
3. `fit_background(panel_cubes, anchor_labels)` estimates stable backgrounds separately for each year pair and predecessor class. Fewer than 30 class anchors uses pooled anchors for that year pair. Scales use 1.4826 MAD, a per-feature floor equal to max(1% median scale over pairs/classes, 1e-12), and an anchor-distance zero-MAD fallback to 1.2533 mean absolute deviation.
4. `change_evidence(target_cubes, background)` computes log RMS distances after residual clipping to [-10,10], then standardises them on the matching anchors. At least half the features must be valid. Distances have a 1e-6 RMS floor. Available branch evidence is averaged; unsupported evidence remains NaN. A zero or invalid final evidence scale leaves that branch unsupported.
5. `decode(target_p0,z)` uses `exp(-0.25 clip(z,-2,4))` to scale candidate-predecessor transition costs, with base penalties 2 for non-built transitions and 4.5 for transitions involving built-up. Staying in the same class costs zero. Positive evidence reduces penalties; negative evidence increases them; missing evidence retains the baseline. Final emissions are the original `p0`.

The full sequence is decoded jointly. No built-up area monotonicity constraint is imposed during inference. Regional backgrounds can be re-estimated using local unlabelled panels while retaining decoder parameters. The number of years (7) and classes (6) is fixed.

## Background files and command line

`save_background` / `load_background` use numerical NPZ files with `allow_pickle=False`. An input NPZ containing `p0` and `z` can be decoded directly. Alternatively, supply `p0`, `embedding`, `optical`, `sar`, `ndvi_count` and a previously fitted background:

```bash
python -m egd target.npz decoded.npz --background background.npz
```

The output key is `labels`, an int8 array `(7,n_sites)` using the class order above. The caller retains site identifiers/georeferencing and associates them with these columns.

## Research resources

Paper: *Evidence-Gated Temporal Decoding for Multi-Year Land-Cover Mapping under Non-Stationary Remote-Sensing Observations*.

Code repository: https://github.com/13579x/CMB-EGD
Software version: 1.1.0
Annual map dataset: https://doi.org/10.5281/zenodo.23375711

The package covers the temporal decoding step. Classifier training and satellite feature extraction are not included.

## License

The code is distributed under the MIT License; see LICENSE. The map dataset has its own license (CC BY 4.0).

## Comparison and evaluation utilities

`egd.controls` provides the comparison methods of the paper. All share `p0`, the Viterbi decoder and the 2/4.5 baseline penalties.

| Method | Evidence or gate | Call | Matched multiplier |
|---|---|---|---|
| EGD | year pair × predecessor class background | `fit_background(cubes, y)` | 1.000000 |
| A-agn | year-pair background, no class conditioning | `fit_background(cubes, y, mode="agn")` | 1.090508 |
| A-raw | no drift normalisation | `fit_background(cubes, y, mode="raw")` | 1.082662 |
| PERM | EGD evidence permuted across sites within each year pair | `permute_evidence(z)` | not matched |
| FIX | gate fixed at 1 | `decode_control(p0, "FIX", m)` | 0.878126 |
| P-JS | Jensen-Shannon divergence of `p0` | `decode_control(p0, "P-JS", m)` | 1.224054 |
| P-JSnorm | Jensen-Shannon divergence standardised on the panel | `decode_control(p0, "P-JSnorm", m, background)` | 2.395649 |

The matched multipliers scale both penalties so that each method has the same any-switch rate (2.185%) on the development set. They are stored in `egd.controls.MATCHED_MULTIPLIERS`; the default multiplier is 1. For evidence-based methods use `decode_evidence(p0, z, multiplier)`. For P-JSnorm, `background = fit_js_background(panel_p0)`.

```python
from egd import fit_background, change_evidence
from egd.controls import MATCHED_MULTIPLIERS, decode_evidence

z_raw = change_evidence(target_cubes, fit_background(panel_cubes, anchors["labels"], mode="raw"))
labels = decode_evidence(p0, z_raw, MATCHED_MULTIPLIERS["A-raw"])
```

`egd.evaluation.evaluate_change_events` reports binary annual change PA, UA and F1, plus TP, FP and FN counts. `tolerance=0` requires the same year boundary; `tolerance=1` allows a one-year difference. Each reference event matches at most one predicted event, and all additional changes, including those at stable sites, count as FP. `egd.evaluation.evaluate` reports location-equal OA, stable any-switch, endpoint measures and `boundary_accuracy`, which is the strict retention of the paper (a switch at the reference boundary with correct source and target classes). Labels have shape `(7,n)` with classes 0-5; probabilities have shape `(7,n,6)`. Results are proportions. Reference sites may have at most one transition.

```bash
python examples/evaluate_npz.py input.npz metrics.csv
```

The input NPZ contains `p0`, `z`, `reference` and optionally `panel_p0`. This example uses multiplier 1.
