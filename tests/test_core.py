import itertools
import unittest
import numpy as np
from egd import decode, fit_background, change_evidence
from egd.anchors import repair_isolated


class CoreTests(unittest.TestCase):
    def test_exact_path_objective(self):
        rng = np.random.default_rng(6)
        p = rng.dirichlet(np.ones(6), size=(7, 1)).astype(np.float32)
        z = rng.normal(size=p.shape).astype(np.float32)
        actual = decode(p, z)[:, 0]
        paths = np.array(list(itertools.product(range(6), repeat=7)), dtype=np.int8)
        score = np.log(np.clip(p[:, 0], 1e-6, None)).astype(np.float64)[np.arange(7)[None, :], paths].sum(1)
        gate = np.exp(-0.25 * np.clip(z[:, 0], -2, 4))
        for t in range(1, 7):
            a, b = paths[:, t - 1], paths[:, t]
            penalty = np.where(a == b, 0, np.where((a == 4) | (b == 4), 4.5, 2.0))
            score -= penalty * gate[t, a]
        np.testing.assert_array_equal(actual, paths[score.argmax()])

    def test_missing_evidence_is_baseline(self):
        p = np.random.default_rng(2).dirichlet(np.ones(6), size=(7, 5)).astype(np.float32)
        np.testing.assert_array_equal(decode(p, np.full_like(p, np.nan)), decode(p, np.zeros_like(p)))

    def test_missing_branch_and_fallback(self):
        rng = np.random.default_rng(7)
        cubes = [rng.normal(size=(7, 50, d)).astype(np.float32) for d in (4, 5, 3)]
        cubes[1][:] = np.nan
        y = np.zeros((7, 50), dtype=np.int8)
        with np.errstate(invalid="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                bg = fit_background(cubes, y)
        self.assertTrue(bg["fb_0"][:, 1:].all())
        z = change_evidence(cubes, bg, chunk=13)
        self.assertTrue(np.isnan(z[0]).all())
        self.assertTrue(np.isfinite(z[1:]).all())

    def test_weak_reversal_vector_average(self):
        p = np.full((7, 1, 6), 0.02, dtype=np.float32)
        p[:, :, 0] = 0.9
        p[3, 0] = [0.3, 0.4, 0.1, 0.1, 0.05, 0.05]
        b = np.repeat(p[:, :, None, :], 4, axis=2)
        b[3, :, :, 0] = 0.6
        b[3, :, :, 1] = 0.1
        q = repair_isolated(p, b)
        safe = p / p.sum(-1, keepdims=True)
        np.testing.assert_allclose(q[3], (safe[2] + safe[3] + safe[4]) / 3, atol=1e-7)
        np.testing.assert_allclose(q[[0, 1, 2, 4, 5, 6]], safe[[0, 1, 2, 4, 5, 6]], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
