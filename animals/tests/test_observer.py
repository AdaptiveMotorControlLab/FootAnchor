import unittest

import numpy as np

from footanchor_animals import DogBody, ObserverConfig, StanceDetector, run_footanchor
from footanchor_animals.metrics import align, camera_ate, world_metrics

FPS = 30.0


def standing_dog(frames: int, paw_velocity=(0.0, 0.0, 0.0), true_scale: float = 2.0):
    """A dog seen by a camera that translates sideways; returns its body and the unscaled camera centres.

    Joints: root, left/right shoulder, left/right hip. Paws are on the ground
    and move with ``paw_velocity`` (m/s) in the world; the camera axes equal
    the world axes.
    """
    time = np.arange(frames) / FPS
    camera = np.stack([np.zeros(frames), -3.0 + 0.6 * time, np.full(frames, 0.4)], 1)
    torso = np.array([[0.0, 0, 0.5], [0.3, 0.1, 0.5], [0.3, -0.1, 0.5], [-0.3, 0.1, 0.5], [-0.3, -0.1, 0.5]])
    paws = np.array([[0.3, 0.1, 0.0], [0.3, -0.1, 0.0], [-0.3, 0.1, 0.0], [-0.3, -0.1, 0.0]])
    joints = torso[None] - camera[:, None]
    paws = paws[None] + np.asarray(paw_velocity) * time[:, None, None] - camera[:, None]
    body = DogBody.from_skeleton(joints, paws, (1, 2, 3, 4), np.ones(frames, dtype=bool))
    return body, camera / true_scale


class ObserverTest(unittest.TestCase):
    def test_planted_paws_recover_the_camera_scale(self):
        body, raw_centers = standing_dog(150)
        rotations = np.repeat(np.eye(3)[None], 150, 0)
        result = run_footanchor(body, raw_centers, rotations, initial_scale=1.6, fps=FPS)
        self.assertGreater(result["confirmed"].sum(), 0)
        self.assertAlmostEqual(result["scale"][-1], 2.0, delta=0.02)
        np.testing.assert_allclose(result["center"][0], 1.6 * raw_centers[0])

    def test_sliding_paws_are_not_in_stance(self):
        body, raw_centers = standing_dog(150, paw_velocity=(0.5, 0.0, 0.0))
        rotations = np.repeat(np.eye(3)[None], 150, 0)
        result = run_footanchor(body, raw_centers, rotations, initial_scale=1.6, fps=FPS)
        self.assertEqual(result["confirmed"].sum(), 0)
        np.testing.assert_array_equal(result["scale"], 1.6)

    def test_scale_stays_within_bounds(self):
        body, raw_centers = standing_dog(300, true_scale=4.0)
        rotations = np.repeat(np.eye(3)[None], 300, 0)
        result = run_footanchor(body, raw_centers, rotations, initial_scale=1.6, fps=FPS)
        self.assertLessEqual(result["scale"].max(), 1.6 * ObserverConfig().scale_ratio_bounds[1] + 1e-12)

    def test_invalid_frames_hold_the_scale(self):
        body, raw_centers = standing_dog(60)
        body = body.with_valid(np.zeros(60, dtype=bool))
        rotations = np.repeat(np.eye(3)[None], 60, 0)
        result = run_footanchor(body, raw_centers, rotations, initial_scale=1.6, fps=FPS)
        np.testing.assert_array_equal(result["scale"], 1.6)
        np.testing.assert_allclose(result["center"], 1.6 * raw_centers)

    def test_stance_needs_a_contiguous_run(self):
        detector = StanceDetector(FPS)
        joints = np.array([[0.3, 0.1, 0.5], [0.3, -0.1, 0.5], [-0.3, 0.1, 0.5], [-0.3, -0.1, 0.5]])
        paws = np.array([[0.3, 0.1, 0.0], [0.3, -0.1, 0.0], [-0.3, 0.1, 0.0], [-0.3, -0.1, 0.0]])
        flags = [detector.update(paws, joints, frame_id=t, timestamp=t / FPS, body_scale=1.0, valid=True)
                 for t in range(1, 6)]
        # The first frame has no velocity; three still steps make 0.08 s at 30 fps.
        self.assertEqual([int(f.sum()) for f in flags], [0, 0, 0, 4, 4])
        flags = detector.update(paws, joints, frame_id=8, timestamp=8 / FPS, body_scale=1.0, valid=True)
        self.assertEqual(flags.sum(), 0)


class MetricsTest(unittest.TestCase):
    def test_align_recovers_a_similarity(self):
        rng = np.random.default_rng(0)
        source = rng.normal(size=(50, 3))
        angle = 0.7
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        target = 1.8 * source @ rotation.T + [1.0, -2.0, 0.5]
        scale, r, t = align(target, source)
        self.assertAlmostEqual(scale, 1.8)
        np.testing.assert_allclose(r, rotation, atol=1e-12)
        np.testing.assert_allclose(t, [1.0, -2.0, 0.5], atol=1e-12)
        self.assertAlmostEqual(camera_ate(target, source @ rotation.T * 1.8 + [1.0, -2.0, 0.5]), 0.0)

    def test_world_metrics_are_zero_for_a_perfect_prediction(self):
        rng = np.random.default_rng(1)
        joints = np.cumsum(rng.normal(scale=0.01, size=(250, 14, 3)), axis=0)
        orientation = np.repeat(np.eye(3)[None], 250, 0)
        metrics = world_metrics(joints, joints.copy(), orientation, orientation)
        for name, values in metrics.items():
            self.assertLess(values.max(), 1e-6, name)
        self.assertEqual(len(metrics["w_mpjpe"]), 249)


if __name__ == "__main__":
    unittest.main()
