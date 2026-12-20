# -*- coding: utf-8 -*-
"""Basic unit tests for the minimal reference implementation."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from injection_bandwidth import (  # noqa: E402
    correct_host_output,
    h_at_fms,
    highpass_kernel,
    kappa_star,
    lowpass_kernel,
)


class TestCriterion(unittest.TestCase):
    def test_kappa_closed_form(self):
        self.assertAlmostEqual(kappa_star(0.26), 0.70, places=6)

    def test_kernel_size_and_dc(self):
        lp = lowpass_kernel(0.26, 4, 0.70)
        self.assertEqual(lp.shape, (41, 41))
        self.assertAlmostEqual(float(lp.sum()), 1.0, places=10)
        hp = highpass_kernel(0.26, 4, 0.70)
        self.assertAlmostEqual(float(hp.sum()), 0.0, places=10)

    def test_half_power_at_fms(self):
        h = h_at_fms(0.26, 4, 0.70)
        self.assertLess(abs(h - 0.5), 0.005)


class TestCorrection(unittest.TestCase):
    def test_constant_image_is_unchanged(self):
        ms = np.full((16, 16, 4), 0.5, dtype=np.float32)
        host = np.full((64, 64, 4), 0.5, dtype=np.float32)
        out = correct_host_output(host, ms, "GF-2", ratio=4)
        np.testing.assert_allclose(out, host, atol=1e-6)

    def test_shape_range_and_info(self):
        rng = np.random.default_rng(0)
        ms = rng.random((16, 16, 4), dtype=np.float32)
        host = rng.random((64, 64, 4), dtype=np.float32)
        out, info = correct_host_output(
            host, ms, "GF-2", ratio=4, return_info=True
        )
        self.assertEqual(out.shape, host.shape)
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)
        self.assertEqual(len(info["kappa_values"]), 4)
        self.assertEqual(len(info["h_at_fms"]), 4)


if __name__ == "__main__":
    unittest.main()
