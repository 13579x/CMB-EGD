import unittest
import numpy as np
from egd import change_evidence, decode, fit_background
from egd.controls import MATCHED_MULTIPLIERS, decode_control, decode_evidence, permute_evidence


class AblationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.cubes = [rng.normal(size=(7, 240, d)).astype(np.float32) for d in (4, 5, 3)]
        self.labels = np.tile(np.arange(240) % 6, (7, 1))
        self.p0 = rng.dirichlet(np.ones(6), size=(7, 240))

    def test_raw_and_agnostic_ignore_class(self):
        for mode in ("raw", "agn"):
            z = change_evidence(self.cubes, fit_background(self.cubes, self.labels, mode))
            np.testing.assert_array_equal(z[1:], np.repeat(z[1:, :, :1], 6, axis=2))

    def test_raw_has_one_background(self):
        bg = fit_background(self.cubes, self.labels, "raw")
        for b in range(3):
            self.assertTrue((bg[f"mu_{b}"] == 0).all())
            self.assertEqual(np.unique(bg[f"med_{b}"]).size, 1)
            self.assertEqual(np.unique(bg[f"sd_{b}"], axis=1).shape, bg[f"sd_{b}"][:, :1].shape)

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            fit_background(self.cubes, self.labels, "other")

    def test_permutation_keeps_rows_within_pair(self):
        z = change_evidence(self.cubes, fit_background(self.cubes, self.labels))
        q = permute_evidence(z)
        self.assertFalse(np.array_equal(q[1:], z[1:]))
        for t in range(1, 7):
            np.testing.assert_array_equal(np.sort(q[t, :, 0]), np.sort(z[t, :, 0]))

    def test_multiplier(self):
        zero = np.zeros_like(self.p0)
        np.testing.assert_array_equal(decode_evidence(self.p0, zero), decode(self.p0, zero))
        m = MATCHED_MULTIPLIERS["FIX"]
        np.testing.assert_array_equal(decode_evidence(self.p0, zero, m), decode_control(self.p0, "FIX", m))

    def test_feature_dimension_mismatch_rejected(self):
        bg = fit_background(self.cubes, self.labels)
        with self.assertRaises(ValueError):
            change_evidence([self.cubes[0][..., :1], *self.cubes[1:]], bg)

    def test_non_finite_alpha_rejected(self):
        with self.assertRaises(ValueError):
            decode(self.p0, np.zeros_like(self.p0), alpha=float("nan"))


if __name__ == "__main__":
    unittest.main()
