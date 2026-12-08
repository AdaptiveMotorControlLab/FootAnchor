import unittest

import numpy as np

from footanchor.online import _first_two_update, build_parser, predict_video


class FusionWeightTest(unittest.TestCase):
    def test_option_is_unset_unless_given(self):
        parser = build_parser()
        base = ["--video", "clip.mp4", "--run-dir", "out"]
        self.assertIsNone(parser.parse_args(base).fusion_alpha)
        self.assertEqual(parser.parse_args([*base, "--fusion-alpha", "0.1"]).fusion_alpha, 0.1)

    def test_weight_outside_zero_to_one_is_rejected(self):
        for value in (-0.1, 1.5, float("nan")):
            with self.assertRaisesRegex(ValueError, "fusion_alpha must be in"):
                predict_video("clip.mp4", "out", fusion_alpha=value)

    def test_first_frame_builds_the_observer_with_the_weight(self):
        still = np.zeros(3), np.eye(3), np.zeros((6, 3))
        anchor, *_ = _first_two_update(None, 0, [1.0], *still, 30.0, 0.1)
        self.assertEqual(anchor.fusion_alpha, 0.1)
        # Two frames at 20 fps act like three frames at 30 fps.
        anchor, *_ = _first_two_update(None, 0, [1.0], *still, 20.0, 0.1)
        self.assertAlmostEqual((1 - anchor.fusion_alpha) ** 2, 0.9 ** 3)


if __name__ == "__main__":
    unittest.main()
