"""Run the full workflow on synthetic data."""

from pathlib import Path
import numpy as np
from egd import select_anchors, prepare_evidence, fit_background, change_evidence, decode, save_background


def main():
    rng = np.random.default_rng(42)
    n = 360
    classes = np.arange(n) % 6
    p0 = np.full((7, n, 6), 0.04, dtype=np.float32)
    for c in range(6):
        p0[:, classes == c, c] = 0.8
    branches = np.repeat(p0[:, :, None, :], 4, axis=2)
    # Ambiguous supports ensure the auxiliary panel contains its required support subset.
    p0[:, :60] = 1 / 6
    branches[:, :60] = 1 / 6
    cubes = prepare_evidence(
        *(rng.normal(size=(7, n, d)).astype(np.float32) for d in (64, 20, 73)), np.full((7, n), 30)
    )
    anchors = select_anchors(p0, branches)
    background = fit_background(cubes, anchors["labels"])
    z = change_evidence(cubes, background)
    labels = decode(p0, z)
    out = Path("example_output")
    out.mkdir(exist_ok=True)
    save_background(out / "background.npz", background)
    np.savez_compressed(out / "decode_input.npz", p0=p0, z=z)
    np.savez_compressed(out / "labels.npz", labels=labels)
    print(f"Decoded {n} synthetic sites across seven years; output: {out.resolve()}")


if __name__ == "__main__":
    main()
