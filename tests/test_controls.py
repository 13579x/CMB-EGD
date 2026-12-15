import unittest
import numpy as np
from egd import decode
from egd.controls import js, fit_js_background, decode_control
from egd.evaluation import evaluate


class ControlTests(unittest.TestCase):
    def test_js(self):
        p = np.zeros((7, 2, 6))
        p[:, :, 0] = 1
        self.assertTrue(np.allclose(js(p), 0))
        p[1:, :, 0] = 0
        p[1:, :, 1] = 1
        self.assertTrue(np.allclose(js(p)[0], 1))

    def test_fixed(self):
        p = np.random.default_rng(7).dirichlet(np.ones(6), size=(7, 12))
        np.testing.assert_array_equal(decode(p, np.zeros_like(p)), decode_control(p))
        c, s = fit_js_background(p)
        self.assertEqual(c.shape, (6,))
        self.assertTrue((s >= 1e-6).all())

    def test_metrics(self):
        ref = np.zeros((7, 2), int)
        ref[3:, 1] = 4
        v = evaluate(ref, ref)
        self.assertEqual(v["oa"], 1)
        self.assertEqual(v["stable_any_switch"], 0)
        self.assertEqual(v["endpoint_detection"], 1)
        self.assertEqual(v["boundary_accuracy"], 1)
