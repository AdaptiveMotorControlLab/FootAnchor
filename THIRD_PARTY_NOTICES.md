# Third-party notices

FootAnchor is released under the [Apache License 2.0](LICENSE.txt), except the two SLAM configuration files noted below. Parts of the code are adapted from the projects below, which keep their own licenses; their license files are in [LICENSES/](LICENSES/).

| Project | License | Used in |
| --- | --- | --- |
| [TRAM](https://github.com/yufu-wang/tram) | [MIT](LICENSES/TRAM.txt) | `footanchor/evaluation/metric_helpers.py` (except `compute_similarity_transform`), `footanchor/models/smpl_head.py`, and `get_transform`, `transform`, `crop_crop` and `rot_aa` in `footanchor/training/augmentation.py` |
| [WHAM](https://github.com/yohanshin/WHAM) | [MIT](LICENSES/WHAM.txt) | `batch_align_by_pelvis`, `compute_jpe` and `compute_rte` in `metric_helpers.py` |
| [SLAHMR](https://github.com/vye16/slahmr) | [MIT](LICENSES/SLAHMR.txt) | `global_align_joints`, `first_align_joints` and `align_pcl` in `metric_helpers.py` |
| [Human Dynamics](https://github.com/akanazawa/human_dynamics) | [BSD-2-Clause](LICENSES/HumanDynamics.txt) | `compute_error_accel` in `metric_helpers.py` |
| [4D-Humans](https://github.com/shubham-goel/4D-Humans) | [MIT](LICENSES/4D-Humans.txt) | `footanchor/models/components/pose_transformer.py` and the SMPL head in `smpl_head.py` |
| [ProHMR](https://github.com/nkolot/ProHMR) | [BSD-3-Clause](LICENSES/ProHMR.txt) | `compute_similarity_transform` in `metric_helpers.py` and `rotation_6d_to_matrix` in `footanchor/models/geometry.py` |
| [SPIN](https://github.com/nkolot/SPIN) | [BSD-3-Clause](LICENSES/SPIN.txt) | `footanchor/training/geometry.py`, and the four functions in `augmentation.py` listed under TRAM |
| [Stacked Hourglass](https://github.com/princeton-vl/pose-hg-train) | [BSD-3-Clause](LICENSES/pose-hg-train.txt) | `get_transform`, `transform` and `crop_crop` in `augmentation.py` |
| [PyTorch3D](https://github.com/facebookresearch/pytorch3d) | [BSD-3-Clause](LICENSES/PyTorch3D.txt) | the quaternion and axis-angle conversions in `footanchor/models/geometry.py` |
| [MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM) by Riku Murai, Eric Dexheimer and Andrew J. Davison | [CC BY-NC-SA 4.0](LICENSES/MASt3R-SLAM.txt) | `footanchor/resources/base.yaml` and `footanchor/resources/base_4090.yaml`, adapted from its `config/base.yaml`. These two files are licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) instead of Apache 2.0. |
