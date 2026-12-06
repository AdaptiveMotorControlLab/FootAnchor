# FootAnchor for quadrupeds

FootAnchor only needs metric foot positions and SLAM camera motion, so it also applies to animals. This folder adapts it to dogs, with the four paws as landmarks, and evaluates it on the synthetic [DigiDogs](https://github.com/mshooter/DigiDogs_release) dataset, the only public dataset with a moving camera, a moving animal and world-frame 3D ground truth.

## Adaptation from humans

The scale model is the one used for humans: a planted paw `q` (rotated into world axes) and the unscaled camera centre `C` satisfy `q + s C = anchor`, so the camera scale `s` is a least-squares slope. Only how observations are selected and fused changes.

- **Stance.** A swing paw moves at a nearly constant velocity relative to the camera, which also fits the scale model. A paw is therefore used only while it is the lowest paw (within 3% of the body length) and does not move forward or vertically in the dog's body frame (0.2 body lengths per second) for at least 0.08 s.
- **Episodes.** Each uninterrupted stance episode has its own world anchor. Samples are centred within their episode and the episodes of the last 12 s are pooled into one fit, with per-episode and per-paw weight caps.
- **Smoothing.** Predicted paws jitter 10 to 15 times more than ground truth. For scale estimation only, the dog is smoothed by a causal moving average with weight 0.1 for PRIMA meshes and 0.3 for DigiDogs-model joints. Dogs are placed and scored with the unsmoothed pose.
- **Fusion.** Dog sequences are short (about 5 s) and stance episodes sparse, so the fusion gain is larger than for humans: 0.5 at 25 fps, with a cap of 0.08 per update on the log scale. The scale stays within 0.5 to 1.45 times its initial value.

All settings were chosen on the 51 moving-camera training sequences and are the defaults of [`ObserverConfig`](footanchor_animals/observer.py) and [`StanceConfig`](footanchor_animals/stance.py).

## Results

DigiDogs validation and test sets, 48 sequences whose camera moves more than 0.5 m (a static camera makes the scale unobservable). All dog inputs share the same MASt3R-SLAM camera, MoGe-2 initial scale and frames within the table; scores use the 14 joints every input provides.

| Dog input | FootAnchor | WA-MPJPE100 (mm) | W-MPJPE100 (mm) | RTE (%) | ERVE (mm/frame) | Camera ATE (m) | Scale error (median) |
|---|---|---:|---:|---:|---:|---:|---:|
| PRIMA mesh | | 168.6 | 858.7 | 16.34 | 70.3 | 1.26 | 45% |
| PRIMA mesh | ✓ | 188.8 | 599.2 | 8.84 | 60.9 | 0.45 | 27% |
| DigiDogs model | | 134.9 | 872.6 | 15.68 | 43.1 | 1.26 | 45% |
| DigiDogs model | ✓ | 104.5 | 376.5 | 6.48 | 31.4 | 0.47 | 16% |
| Ground truth | | 123.0 | 1043.4 | 15.31 | 26.6 | 1.26 | 45% |
| Ground truth | ✓ | 51.2 | 339.7 | 5.22 | 9.9 | 0.40 | 8% |

PRIMA meshes are rescaled to the DigiDogs model's metric size. Without FootAnchor the camera keeps its initial MoGe-2 scale. W-MPJPE100 aligns each 100-frame segment on its first two frames, WA-MPJPE100 on the whole segment, as in TRAM. Camera ATE is the RMSE of the camera centres after a rigid fit without scale; the scale error is the median over sequences of the final scale's relative error.

## Installation

The method and the evaluation need NumPy, SciPy, OpenCV and Pillow. Install this folder as a package.

```bash
python -m pip install -e animals
footanchor-animals --help
```

Each model that prepares the inputs runs in its own environment:

| Step | Needs |
| --- | --- |
| `prima` | A [PRIMA](https://github.com/AdaptiveMotorControlLab/PRIMA) checkout with its checkpoint and SMAL files under `data/`, and its environment. |
| `digidogs-model` | A [DigiDogs_release](https://github.com/mshooter/DigiDogs_release) checkout (commit 156160f) with the GTA checkpoint `checkpoints/gta_poseF16`, and its environment. The model loads DINOv2 through `torch.hub`. |
| `camera` | The main `footanchor` package with MASt3R-SLAM, the MASt3R and MoGe-2 checkpoints, set up as in the [installation guide](../docs/INSTALL.md). |

## Data

Download DigiDogs from [cvssp.org/data/DigiDogs](https://cvssp.org/data/DigiDogs/), a single 30 GB archive, and extract it into `animals/datasets/digidogs/`, so that the sequences are in `<date>/<sequence>/` folders, for example `animals/datasets/digidogs/09_26_2022/00109/`. The training, validation and test sequences in [`footanchor_animals/splits`](footanchor_animals/splits) are those of the dataset's `split/{train,val,test}pose.pickle`.

```bash
mkdir -p animals/datasets/digidogs
curl -L -o animals/datasets/DigiDogs2024_full.tar.gz https://cvssp.org/data/DigiDogs/DigiDogs2024_full.tar.gz
tar -xzf animals/datasets/DigiDogs2024_full.tar.gz -C animals/datasets/digidogs
```

## Reproduce the evaluation

`run_digidogs.sh` runs every step below. It takes the dataset, a work folder, and optionally sequence IDs.

```bash
export PRIMA_PYTHON=/path/to/prima/env/bin/python PRIMA_ROOT=/path/to/PRIMA
export DIGIDOGS_PYTHON=/path/to/digidogs/env/bin/python DIGIDOGS_ROOT=/path/to/DigiDogs_release
export SLAM_PYTHON=/path/to/footanchor/env/bin/python FOOTANCHOR_ASSETS=/path/to/assets
./animals/run_digidogs.sh animals/datasets/digidogs /path/to/work
```

The steps can also be run one at a time. All take `--sequences` to process a subset.

```bash
footanchor-animals frames         --dataset-root DATA --frames WORK/frames
footanchor-animals ground-truth   --dataset-root DATA --frames WORK/frames --inputs WORK/inputs
footanchor-animals prima          --dataset-root DATA --frames WORK/frames --inputs WORK/inputs --prima-root PRIMA
footanchor-animals digidogs-model --dataset-root DATA --frames WORK/frames --inputs WORK/inputs --digidogs-root DIGIDOGS
footanchor-animals camera         --dataset-root DATA --frames WORK/frames --inputs WORK/inputs
footanchor-animals evaluate       --inputs WORK/inputs --frames WORK/frames --split unseen --out WORK/results
```

| Step | Writes |
| --- | --- |
| `frames` | `frames/<sequence>/images/*.jpg` at 960x540 and the dog masks `masks/*_mask.png`. |
| `ground-truth` | `inputs/<sequence>_gt.npz`: camera-to-world poses `T_c2w` in OpenCV camera axes, all joints and the four paws in the camera (`joints_cam`, `paws_cam`, metres). |
| `prima` | `inputs/<sequence>_prima.npz`: SMAL `vertices` and `joints_smal35` relative to `translation_true_focal`, computed with the true focal length. |
| `digidogs-model` | `inputs/<sequence>_digidogs_model.npz`: 26 camera-space joints `joints_cam` and paws `paws_cam`. |
| `camera` | `inputs/<sequence>_camera.npz`: one row `scale tx ty tz qx qy qz qw` per frame (camera-to-world, raw SLAM units, scale = initial scale), `tracking_valid`, and the MoGe-2 depth scales of the two frames that set the initial scale. |
| `evaluate` | `table.md`, `table.json` and per-sequence results in `sequences/`. |

`--split` selects `train`, `val`, `test` or `unseen` (validation and test, as in the table). `--gt-camera-scale` replaces SLAM with the ground-truth camera, started at a wrong scale, to test the scale estimate alone. The paper's table was computed from cameras tracked with the same MASt3R-SLAM configuration. SLAM is not bit-reproducible across GPUs and library versions, so regenerated cameras give close but not identical numbers. Given the same inputs, the evaluation is deterministic.

## Use with other animals

The observer takes camera-space paws and the shoulder and hip joints of any quadruped, and the SLAM camera:

```python
from footanchor_animals import DogBody, run_footanchor

body = DogBody.from_smal(vertices, joints, translation, valid)   # SMAL meshes, e.g. from PRIMA
# or DogBody.from_skeleton(joints, paws, frame_joint_indices, valid), with joint 0 the root
result = run_footanchor(body.smoothed(0.1), raw_centers, rotations_c2w, initial_scale, fps=30)
metric_centers, scale = result["center"], result["scale"]
```

For frame-by-frame use, feed [`StanceDetector`](footanchor_animals/stance.py) and [`QuadrupedFootAnchor`](footanchor_animals/observer.py) directly. The thresholds are in body lengths and seconds, but they were only tuned on DigiDogs.

## Tests

```bash
python -m unittest discover -s animals/tests
```

To also check the evaluation against the paper's numbers on sequence 00109, set `FOOTANCHOR_DIGIDOGS_INPUTS` and `FOOTANCHOR_DIGIDOGS_FRAMES` to inputs prepared with the paper's cameras.

## Limitations

When no stance is detected, for example while the dog runs or after the camera has stopped, FootAnchor keeps the initial scale. With PRIMA meshes, part of the gain comes from offsetting the overestimated MoGe-2 initialization: started from the ground-truth camera at 0.8 times its scale (`evaluate --gt-camera-scale 0.8`), FootAnchor brings the median final scale to 0.93 and 0.95 of the true scale with DigiDogs-model and ground-truth joints, but drives it to 0.53 with PRIMA meshes. FootAnchor needs accurate metric paws. DigiDogs is synthetic and its sequences are short. Real videos add paw jitter, occlusion and uneven ground.

## Acknowledgements

We thank the authors of [DigiDogs](https://github.com/mshooter/DigiDogs_release) for their dataset and pose model, and of [MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM), [MoGe](https://github.com/microsoft/MoGe) and [TRAM](https://github.com/yufu-wang/tram), whose evaluation protocol we follow. DigiDogs is released under CC BY-NC-SA 4.0; cite it if you use the data:

```bibtex
@InProceedings{Shooter_2024_WACV,
    author    = {Shooter, Moira and Malleson, Charles and Hilton, Adrian},
    title     = {DigiDogs: Single-View 3D Pose Estimation of Dogs Using Synthetic Training Data},
    booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV) Workshops},
    year      = {2024},
    pages     = {80-89}
}
```
