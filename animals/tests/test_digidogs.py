"""Regression test on DigiDogs 00109 (test split) against the released results.

Set FOOTANCHOR_DIGIDOGS_INPUTS to the prepared inputs folder and
FOOTANCHOR_DIGIDOGS_FRAMES to the frames folder to run it. The expected values
come from the cameras used in the paper; regenerated cameras give different values.
"""

import os
import unittest
from pathlib import Path

from footanchor_animals.evaluate import evaluate_sequence

INPUTS, FRAMES = os.environ.get("FOOTANCHOR_DIGIDOGS_INPUTS"), os.environ.get("FOOTANCHOR_DIGIDOGS_FRAMES")
# W-MPJPE100 (mm), final scale over the true scale, and confirmed updates.
EXPECTED = {
    "prima/without": (252.286119, 0.930517, None), "prima/with": (158.027890, 0.465259, 159),
    "digidogs_model/without": (283.645575, 0.930517, None), "digidogs_model/with": (151.515413, 0.486523, 264),
    "gt/without": (262.512846, 0.930517, None), "gt/with": (91.896461, 0.465259, 54),
}


@unittest.skipUnless(INPUTS and FRAMES, "set FOOTANCHOR_DIGIDOGS_INPUTS and FOOTANCHOR_DIGIDOGS_FRAMES")
class DigiDogsTest(unittest.TestCase):
    def test_sequence_00109(self):
        summary, _ = evaluate_sequence(Path(INPUTS), Path(FRAMES), "dd00109")
        for key, (w_mpjpe, scale, updates) in EXPECTED.items():
            with self.subTest(key):
                self.assertAlmostEqual(summary[key]["w_mpjpe"], w_mpjpe, places=5)
                self.assertAlmostEqual(summary[key]["final_scale_over_true"], scale, places=6)
                self.assertEqual(summary[key]["updates"], updates)


if __name__ == "__main__":
    unittest.main()
