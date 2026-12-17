import unittest

import numpy as np
import torch

from road.geometry import estimate, LaneTracker, ransac
from road.transfer import ResUNet, augment
from road.model import RoadNet, loss, scores
from road.prepare import masks


class RoadTests(unittest.TestCase):
    def test_ransac_outliers(self):
        points = [(y, 100 + .001*y*y + (80 if y in (40, 120) else 0))
                  for y in range(0, 216, 20)]
        fit = ransac(points, 384, 216)
        np.testing.assert_allclose(fit, [.001, 0, 100], atol=1e-6)

    def test_short_occlusion(self):
        tracker = LaneTracker()
        mask = np.zeros((216, 384), np.uint8)
        mask[:, 90:95] = mask[:, 280:285] = 1
        self.assertIsNotNone(estimate(mask, tracker=tracker))
        mask[:145, 280:285] = 0
        for _ in range(2):
            self.assertIsNotNone(estimate(mask, tracker=tracker))
        self.assertIsNone(estimate(mask, tracker=tracker))
        self.assertIsNone(estimate(np.zeros_like(mask), tracker=tracker))

    def test_hd_inputs(self):
        rows = torch.zeros(2, 72, 128, 4, dtype=torch.uint8)
        rows[:, :, :64, 3] = 3
        x, masks = augment(rows)
        self.assertEqual(masks.sum(), 2*72*64*2)
        self.assertTrue(x.abs().max() <= 1)
        with torch.no_grad():
            self.assertEqual(ResUNet().eval()(x).shape, masks.shape)

    def test_saturated_lane_mask(self):
        self.assertIsNone(estimate(np.ones((216, 384), np.uint8)))

    def test_missing_and_straight(self):
        mask = np.zeros((216, 384), np.uint8)
        mask[:, 88:92] = 1
        self.assertIsNone(estimate(mask))
        mask[:, 280:284] = 1
        _, _, radius, offset = estimate(mask)
        self.assertGreater(radius, 10000)
        self.assertAlmostEqual(offset, 6*3.7/192)

    def test_curve(self):
        mask = np.zeros((216, 384), np.uint8)
        for y in range(216):
            x = round(96 + 30 * (1-y/215)**2)
            mask[y, x:x+4] = mask[y, x+192:x+196] = 1
        self.assertTrue(600 < estimate(mask)[2] < 950)

    def test_labels(self):
        poly = dict(vertices=[[0, 0], [640, 360], [0, 720]], types="LLL")
        attrs = dict(laneDirection="parallel", laneType="road curb")
        labels = [dict(category="lane", attributes=attrs, poly2d=[poly]),
                  dict(category="drivable area", attributes={}, poly2d=[poly])]
        road, lane = masks(labels)
        self.assertEqual(road[108, 50], 1)
        self.assertFalse(lane.any())
        attrs["laneType"] = "single white"
        self.assertEqual(masks(labels)[1][108, 192], 1)

    def test_scores(self):
        result = scores(torch.tensor([[2, 0], [3, 0], [4, 0]]))
        self.assertAlmostEqual(result[0, 0].item(), .4)
        self.assertAlmostEqual(result[0, 1].item(), 4/7)
        self.assertTrue(torch.isfinite(result).all())

    def test_forward_backward(self):
        model = RoadNet()
        logits = model(torch.randn(2, 3, 48, 80))
        self.assertEqual(logits.shape, (2, 2, 48, 80))
        loss(logits, torch.zeros_like(logits)).backward()
        self.assertTrue(torch.isfinite(model.head.weight.grad).all())
