import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from footanchor.evaluation.metric_helpers import compute_similarity_transform
from footanchor.evaluation.metrics import smooth_root
from footanchor.evaluation.sequence_io import camera_rotations, load_human, load_predictions, replay


class EvaluationTest(unittest.TestCase):
    def test_first_two_scales_and_prefix(self):
        camera = np.array([
            [2, 1, 0, 0, 0, 0, 0, 1],
            [4, 2, 0, 0, 0, 0, 0, 1],
        ], dtype=np.float64)
        feet = np.zeros((2, 6, 3))
        final, details = replay(camera, camera_rotations(camera), feet, "release")
        prefix, _ = replay(camera[:1], camera_rotations(camera[:1]), feet[:1], "release")
        np.testing.assert_array_equal(final[:1], prefix)
        np.testing.assert_array_equal(final[:, 0:2], [[1, 2], [1, 5]])
        np.testing.assert_array_equal(final[:, 4:], camera[:, 4:])
        self.assertEqual(details["baseline"], 3)

    def test_release_keeps_confirmed_target_above_legacy_clip(self):
        frames = 14
        camera = np.tile([1.0, 0, 0, 0, 0, 0, 0, 1], (frames, 1))
        camera[:, 1] = np.arange(frames) * 0.25
        feet = np.zeros((frames, 6, 3))
        # Static world feet for a true camera scale of 1.75.
        feet[:, :, 0] = -1.75 * camera[:, 1, None]
        rotations = camera_rotations(camera)
        release, release_details = replay(camera, rotations, feet, "release")
        clipped, clipped_details = replay(camera, rotations, feet, "clipped")
        np.testing.assert_array_equal(release[:10], clipped[:10])
        self.assertEqual(release_details["clipped_rows"], 0)
        self.assertEqual(clipped_details["clipped_rows"], 4)
        self.assertGreater(release[-1, 1], clipped[-1, 1])

    def test_similarity_transform_aligns_every_batch_size(self):
        generator = torch.Generator().manual_seed(0)
        for batch in (1, 2, 3, 5):
            source = torch.randn(batch, 14, 3, generator=generator)
            rotation = torch.linalg.qr(torch.randn(batch, 3, 3, generator=generator)).Q
            rotation = rotation * torch.linalg.det(rotation)[:, None, None]  # det(R) = +1
            shift = torch.randn(batch, 1, 3, generator=generator)
            target = 1.7 * source @ rotation.transpose(1, 2) + shift
            torch.testing.assert_close(compute_similarity_transform(source, target), target, rtol=0, atol=1e-4)

    def test_root_smoothing_is_causal(self):
        rows = torch.arange(12, dtype=torch.float32)[:, None, None].expand(-1, 24, 3)
        torch.testing.assert_close(smooth_root(rows)[:9], smooth_root(rows[:9]), rtol=0, atol=0)
        torch.testing.assert_close(smooth_root(rows)[0], rows[0], rtol=0, atol=0)

    def test_human_frame_ids_are_required_and_consecutive(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "human.npz"
            fields = {
                "pred_rotmat": np.tile(np.eye(3), (2, 24, 1, 1)),
                "pred_shape": np.zeros((2, 10)),
                "pred_trans": np.zeros((2, 1, 3)),
            }
            np.savez(path, **fields)
            with self.assertRaisesRegex(ValueError, "missing arrays frame_ids"):
                load_human(path, 2)
            np.savez(path, **fields, frame_ids=[1, 2])
            with self.assertRaisesRegex(ValueError, "consecutive"):
                load_human(path, 2)
            np.savez(path, **fields, frame_ids=[0, 1])
            np.testing.assert_array_equal(load_human(path, 2)["frame_ids"], [0, 1])

    def test_prefix_accepts_full_and_prefix_pairs_with_matching_lengths(self):
        with tempfile.TemporaryDirectory() as directory:
            human_path = Path(directory) / "human.npz"
            camera_path = Path(directory) / "camera.txt"
            camera = np.tile([1, 0, 0, 0, 0, 0, 0, 1], (4, 1))
            for saved_frames in (4, 2):
                with self.subTest(saved_frames=saved_frames):
                    np.savez(
                        human_path, frame_ids=np.arange(saved_frames),
                        pred_rotmat=np.tile(np.eye(3), (saved_frames, 24, 1, 1)),
                        pred_shape=np.zeros((saved_frames, 10)), pred_trans=np.zeros((saved_frames, 3)),
                    )
                    np.savetxt(camera_path, camera[:saved_frames])
                    human, poses = load_predictions(human_path, camera_path, 4, max_frames=2)
                    np.testing.assert_array_equal(human["frame_ids"], [0, 1])
                    np.testing.assert_array_equal(poses, camera[:2])

            with self.assertRaisesRegex(ValueError, "expected 3 to 4"):
                load_predictions(human_path, camera_path, 4, max_frames=3)
            with self.assertRaisesRegex(ValueError, "frame_ids must be consecutive"):
                load_predictions(human_path, camera_path, 4, max_frames=None)
            np.savetxt(camera_path, camera)
            with self.assertRaisesRegex(ValueError, "expected 2 rows"):
                load_predictions(human_path, camera_path, 4, max_frames=2)


if __name__ == "__main__":
    unittest.main()
