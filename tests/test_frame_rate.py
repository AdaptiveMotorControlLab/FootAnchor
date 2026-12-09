import unittest

import numpy as np

from footanchor.observer import FootAnchor, frame_settings


class FrameRateTest(unittest.TestCase):
    def test_reference_rate_keeps_the_settings(self):
        self.assertEqual(frame_settings(), {
            "fps": 30.0, "window": 10, "fusion_alpha": 0.05, "hold_rows": 30, "decay_alpha": 0.01,
        })
        self.assertEqual(frame_settings(30, 0.2)["fusion_alpha"], 0.2)

    def test_settings_keep_their_duration_and_rate_per_second(self):
        fast = frame_settings(60)
        self.assertEqual((fast["window"], fast["hold_rows"]), (20, 60))
        # Two frames at 60 fps act like one frame at 30 fps.
        self.assertAlmostEqual((1 - fast["fusion_alpha"]) ** 2, 0.95)
        self.assertAlmostEqual((1 - fast["decay_alpha"]) ** 2, 0.99)
        self.assertEqual([frame_settings(fps)["window"] for fps in (15, 20, 24, 25, 29.97, 50)], [5, 7, 8, 8, 10, 17])
        self.assertEqual(frame_settings(6)["window"], 4)
        for fps in (0, -30, float("nan")):
            with self.assertRaisesRegex(ValueError, "fps must be finite"):
                frame_settings(fps)

    def test_first_observation_needs_a_full_window(self):
        for fps, window in ((15, 5), (30, 10), (60, 20)):
            observer = FootAnchor(1.0, fps=fps)
            accepted = []
            for frame in range(window + 1):
                if frame == 1:
                    observer.lock_baseline(1.0)
                center = np.array([0.25 * frame, 0.0, 0.0])
                # Static world feet for a true camera scale of 1.75.
                feet = np.zeros((6, 3))
                feet[:, 0] = -1.75 * center[0]
                scale, _, diagnostics = observer.update(center, np.eye(3), feet, frame)
                accepted.append(diagnostics["observation"]["accepted"])
            self.assertEqual(accepted.index(True), window - 1)
            # The first confirmed row moves the scale from 1 toward 1.75 by the converted weight.
            self.assertAlmostEqual(np.log(scale) / np.log(1.75), frame_settings(fps)["fusion_alpha"])


if __name__ == "__main__":
    unittest.main()
