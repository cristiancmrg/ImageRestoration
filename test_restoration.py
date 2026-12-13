"""CPU tests for the synthetic restoration losses and line observer."""

import unittest

import numpy as np
import torch

from contrast_fusion.flat_detail_loss import flat_detail_penalty
from contrast_fusion.layer_losses import GRAY_TOLERANCE, layer_losses, make_layer_weights, weighted_penalty
from experiments.benchmark_losses import mix_loss
from experiments.operating_points import compare, line_scores


class RestorationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_flat_loss_separates_tone_and_spatial_error(self):
        target = torch.full((1, 1, 24, 24), 0.5, dtype=torch.float64)
        labels = torch.zeros_like(target, dtype=torch.int8)
        shifted = target + GRAY_TOLERANCE / 2
        shifted_loss = flat_detail_penalty(shifted, target, labels, flat_strength=1, line_strength=0)
        self.assertAlmostEqual(shifted_loss.item(), 0.25 * 0.5**2)

        spatial = target.clone()
        spatial[..., :12] += GRAY_TOLERANCE
        spatial[..., 12:] -= GRAY_TOLERANCE
        self.assertAlmostEqual(spatial.mean().item(), target.mean().item())
        spatial_loss = flat_detail_penalty(spatial, target, labels, flat_strength=1, line_strength=0)
        self.assertGreater(spatial_loss.item(), shifted_loss.item())

    def test_line_loss_pushes_bright_and_dark_lines_in_opposite_directions(self):
        target = torch.full((1, 1, 24, 24), 0.5, dtype=torch.float64)
        labels = torch.zeros_like(target, dtype=torch.int8)
        positions = torch.arange(5, 11)
        labels[0, 0, positions, positions] = 1
        labels[0, 0, positions, positions + 8] = 3
        target[labels == 1] -= 0.1
        target[labels == 3] += 0.1
        prediction = torch.full_like(target, 0.5, requires_grad=True)
        loss = flat_detail_penalty(prediction, target, labels, flat_strength=0, line_strength=1)
        loss.backward()
        self.assertGreater(loss.item(), 0)
        self.assertTrue(torch.all(prediction.grad[labels == 1] > 0).item())
        self.assertTrue(torch.all(prediction.grad[labels == 3] < 0).item())
        shifted_match = flat_detail_penalty(target + 0.05, target, labels, flat_strength=0, line_strength=1)
        self.assertAlmostEqual(shifted_match.item(), 0)

    def test_unannotated_pixels_do_not_contribute_auxiliary_loss(self):
        target = torch.full((1, 1, 24, 24), 0.4, dtype=torch.float64)
        prediction = torch.full_like(target, 0.7, requires_grad=True)
        labels = torch.full_like(target, -1, dtype=torch.int8)
        weights = make_layer_weights(labels, target.dtype)
        pyramid = layer_losses(prediction, target, weights, repeat_prediction=target)
        loss = flat_detail_penalty(prediction, target, labels) + weighted_penalty(pyramid)
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertEqual(pyramid.keys(), {'shape', 'contrast', 'gray', 'repeat', 'background'})
        self.assertTrue(all(value.item() == 0 for value in pyramid.values()))
        self.assertEqual(torch.count_nonzero(prediction.grad).item(), 0)

    def test_repeat_penalty_measures_flat_region_variation(self):
        target = torch.full((1, 1, 24, 24), 0.5, dtype=torch.float64)
        labels = torch.zeros_like(target, dtype=torch.int8)
        weights = make_layer_weights(labels, target.dtype)
        components = layer_losses(target, target, weights, repeat_prediction=target + GRAY_TOLERANCE)
        self.assertAlmostEqual(components['repeat'].item(), 0.5)
        self.assertAlmostEqual(weighted_penalty(components).item(), 0.15 * 0.5)

    def test_observer_scores_share_line_geometry_and_polarity(self):
        labels = np.zeros((3, 24, 24), dtype=np.int8)
        positions = np.arange(5, 11)
        labels[:, positions, positions] = 1
        labels[:2, positions, positions + 8] = 3
        clean = np.full(labels.shape, 0.5)
        faint = clean.copy()
        blank = clean.copy()
        clean[labels == 1], clean[labels == 3] = 0.4, 0.6
        faint[labels == 1], faint[labels == 3] = 0.45, 0.58
        blank[labels == 1], blank[labels == 3] = 0.55, 0.54

        scores = line_scores(faint, blank, clean, labels)
        np.testing.assert_allclose(scores[0], [[12.75, -12.75], [20.4, 10.2]])
        self.assertTrue(np.isnan(scores[-1, 1]).all())

    def test_observer_threshold_excludes_ties_and_intervals_are_paired(self):
        control = np.zeros((12, 2, 2))
        control[..., 1] = np.arange(24).reshape(12, 2)
        untied = compare({'control': control}, n_bootstrap=32)['control']
        self.assertEqual(untied['threshold_gray'], 21)
        self.assertAlmostEqual(untied['fpr'], 2 / 24)

        control[..., 1] = (control[..., 1] >= 20)
        candidate = control.copy() + 5
        candidate[..., 0] = 7
        result = compare({'control': control, 'candidate': candidate}, n_bootstrap=32)
        self.assertEqual(result['control']['threshold_gray'], 1)
        self.assertEqual(result['candidate']['threshold_gray'], 6)
        self.assertEqual(result['candidate']['fpr'], 0)
        self.assertEqual(result['candidate']['sensitivity_difference'], 1)
        self.assertEqual(result['candidate']['difference_ci95'], [1, 1])

    def test_mix_is_zero_on_identity_and_differentiable(self):
        target = torch.linspace(0.2, 0.8, 64, dtype=torch.float64).reshape(1, 1, 8, 8)
        self.assertAlmostEqual(mix_loss(target, target).item(), 0)
        prediction = (0.8 * target + 0.1).requires_grad_()
        loss = mix_loss(prediction, target)
        loss.backward()
        self.assertGreater(loss.item(), 0)
        self.assertTrue(torch.isfinite(prediction.grad).all().item())
        self.assertGreater(torch.linalg.vector_norm(prediction.grad).item(), 0)


if __name__ == '__main__':
    unittest.main()
