"""Tests for the optional, inference-only patch sequence."""

import unittest

import numpy as np

from contrast_fusion.incremental import blend_strong_scenes, correct_half_shift, protect_flat_regions


class PatchTests(unittest.TestCase):
    def setUp(self):
        self.tile = np.full((2, 48, 64), .5, np.float32)

    def test_mean_and_support(self):
        observed, result = self.tile.copy(), self.tile.copy()
        observed[1, 12:16, 14:18] += .08
        result[:, 12:16, 14:18] += .08
        out = protect_flat_regions(observed, result)
        np.testing.assert_allclose(out.mean((1, 2)), result.mean((1, 2)), atol=1e-6)
        self.assertLess(out[0, 13, 15], .52)
        self.assertGreater(out[1, 13, 15], .57)

    def test_poor_fit_bypasses_smoothing(self):
        noisy = np.random.default_rng(10).random(self.tile.shape).astype(np.float32)
        np.testing.assert_array_equal(protect_flat_regions(noisy, noisy), noisy)

    def test_blending_is_per_image(self):
        joint = self.tile.copy()
        joint[0, :, :30] -= .4
        baseline = .8 * self.tile
        out = blend_strong_scenes(joint, baseline)
        np.testing.assert_allclose(out[0], baseline[0])
        np.testing.assert_allclose(out[1], joint[1])

    def test_half_shift_requires_input_evidence(self):
        shifted = self.tile.copy()
        shifted[:, 24:] += .06
        observed = shifted.copy()
        observed[1] = .5
        out = correct_half_shift(observed, shifted)
        np.testing.assert_array_equal(out[1], shifted[1])
        np.testing.assert_array_equal(out[:, :24], shifted[:, :24])
        np.testing.assert_allclose(out[0, 24:], .512, atol=1e-6)
        np.testing.assert_allclose(shifted[:, 24:], .56)

    def test_conservative_switch_reserves_faint_contrast(self):
        joint = self.tile.copy()
        joint[0, :, :30] -= .35
        baseline = self.tile.copy()
        np.testing.assert_allclose(blend_strong_scenes(joint, baseline, conservative=True), joint)
        np.testing.assert_allclose(blend_strong_scenes(joint, baseline), baseline, atol=1e-6)

    def test_misaligned_input_rejected(self):
        for patch in (protect_flat_regions, blend_strong_scenes, correct_half_shift):
            with self.assertRaises(ValueError):
                patch(self.tile, self.tile[:, :12])


if __name__ == '__main__':
    unittest.main()
