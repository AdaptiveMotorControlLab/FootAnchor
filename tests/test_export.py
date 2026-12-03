import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import torch

from footanchor.export import main as export_weights


class ExportTest(unittest.TestCase):
    def test_export_keeps_weights_and_step_but_not_smpl(self):
        weights = {
            "backbone.weight": torch.randn(2, 3),
            "smpl_decoder.smpl_head.init_betas": torch.zeros(1, 10),
            "smpl.v_template": torch.randn(4, 3),
            "smpl.vertex_joint_selector.extra_joints_idxs": torch.arange(3),
        }
        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder) / "checkpoint_best.pth.tar", Path(folder) / "exported.pth"
            torch.save({"model": weights, "global_step": 42_000, "optimizer": {"lr": 1e-4}}, source)
            with contextlib.redirect_stdout(io.StringIO()):
                export_weights([str(source), str(output)])
            exported = torch.load(output, map_location="cpu", weights_only=True)

        self.assertEqual(set(exported), {"model", "global_step"})
        self.assertEqual(exported["global_step"], 42_000)
        self.assertEqual(set(exported["model"]), {"backbone.weight", "smpl_decoder.smpl_head.init_betas"})
        for name, tensor in exported["model"].items():
            self.assertTrue(torch.equal(tensor, weights[name]))


if __name__ == "__main__":
    unittest.main()
