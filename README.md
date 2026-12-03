# FootAnchor: Gait-Grounded Metric Scale Refinement for Online 3D Mesh Recovery

![Version](https://img.shields.io/badge/python_version-3.11-purple)

Code:[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE.txt)
Models:[![License: NC](https://img.shields.io/badge/License-NC-red.svg)](https://creativecommons.org/licenses/by-nc/4.0/deed.en)

This is the official implementation of the approach described in:

**FootAnchor: Gait-Grounded Metric Scale Refinement for Online 3D Mesh Recovery**\
Ti Wang, Xiaohang Yu, Mackenzie Weygandt Mathis

<p align="center"><img src="./assets/Fig1_double_v8.jpg" width="95%" alt="World-frame body trajectories from FootAnchor (orange), OnlineHMR (blue), and ground truth (gray) in a reconstructed scene" /></p>

## 🚀 TL;DR

FootAnchor performs online, world-grounded human mesh recovery from a monocular video. A planted foot is briefly stationary, so it serves as a metric ruler: FootAnchor refines the camera translation scale from predicted foot motion as frames arrive, without training or revising past outputs. **MotionAdapter** keeps the body and foot predictions temporally coherent with constant memory.

## Installation

With Python 3.11, install the package from this directory.

```bash
python -m pip install -e .
footanchor --help
```

Follow the [environment and model setup guide](docs/INSTALL.md) for full inference, viewing, or evaluation. Inference uses one NVIDIA GPU. The browser viewer runs on CPU.

## Demo

### Run a video

From the source checkout, run the shell demo in your configured Python environment.

```bash
./demo/run_demo.sh
```

The script processes the entire `demo/input_videos/running3s.mp4` clip, saves the scene, and prints the command to open the result. To use another video, run `./demo/run_demo.sh /path/to/video.mp4`. Set `FOOTANCHOR_ASSETS` if you keep the model assets in a separate directory. Each run has its own folder under `demo/runs/videos_MMDD/`, with predictions in `output/` and the console log in `run.log`.

The shell demo uses the 24 GB preset for short clips. You can edit `SLAM_PRESET` at the top of the script. To control the frame limit and other options from the command line, use the installed package. The person should be visible in the first frame.

```bash
export FOOTANCHOR_ASSETS=/path/to/assets
footanchor demo \
  --video /path/to/video.mp4 \
  --run-dir "demo/runs/video_$(date +%Y-%m-%d_%H%M%S)" \
  --max-frames 64 \
  --save-scene
```

Use a fresh output directory for each run. Omit `--max-frames` to process the whole video. For short clips on a 24 GB GPU, add `--slam-preset 24gb`. This limits SLAM to 256 keyframes. The default configuration reserves 2,800 slots and is intended for GPUs with at least 48 GB.

Open a finished run with the viewer, then visit the address it prints. From the checkout, `./demo/view_demo.sh` discovers finished runs under `demo/runs/`. For the browser controls and remote access, see the [demo viewer guide](demo/README.md). To select a run explicitly, use the command below.

```bash
./demo/view_demo.sh --run-dir /path/to/run
```

You can also call the demo from Python. It returns the path to the completed run.

```python
from footanchor.online import predict_video

run_dir = predict_video("video.mp4", "demo/runs/example", max_frames=64, save_scene=True)
```

### Outputs

| Output | Contents |
| --- | --- |
| `human/<video>.npz` | Camera-frame SMPL predictions in metres, with source frame IDs. |
| `final_global_pose/<video>_images_incremental_all.txt` | One camera-to-world pose per processed frame, with translations in metres and scale 1. |
| `raw_global_pose/<video>_images_incremental_all.txt` | The camera trajectory and initial depth scales before FootAnchor. |
| `boxes/`, `footanchor/` | Person detections and per-frame scale diagnostics. |
| `scene/keyframes.npz` | Optional scene data for the viewer. |
| `run_config.json`, `timing/summary.json` | Settings and timing. |

Each camera row is `scale tx ty tz qx qy qz qw`. A camera-frame point `p` is placed in the world as `R(q) p + scale × t`. The viewer displays the optional scene and a causally smoothed body root path. The saved SMPL predictions preserve the original values.

## Training and evaluation

### Dataset setup

Training uses prepared crops and annotation archives of 3DPW, Human3.6M, and BEDLAM, and evaluation uses EMDB-2. The original data are available from [3DPW](https://virtualhumans.mpi-inf.mpg.de/3DPW/), [Human3.6M](http://vision.imar.ro/human3.6m/description.php), [BEDLAM](https://bedlam.is.tue.mpg.de/), and [EMDB](https://eth-ait.github.io/emdb/). Organize the prepared data as follows.

```text
datasets/
  3dpw/
  h36m/
  bedlam_vid.npz
  bedlam_30fps/
  emdb/
```

From the source checkout, `train_HMR.sh` reads `datasets/` and `evaluate_emdb2.sh` reads `datasets/emdb/` by default. Use `--dataset-root` and `--emdb-root` for other locations. `run_emdb2.sh` always requires `--emdb-root`. The [training guide](training/README.md) and the [EMDB-2 guide](evaluation/README.md) list the files in each folder.

### Train the HMR model with MotionAdapter

Prepare the HMR2 initialization, SMPL files, and preprocessed 3DPW, Human3.6M, and BEDLAM datasets as described in the [training guide](training/README.md). From the source checkout, launch a training run on one GPU.

```bash
./training/train_HMR.sh --dataset-root /path/to/datasets --assets-root /path/to/assets
```

### EMDB-2 evaluation

To generate predictions from EMDB-2 images and compute world-coordinate metrics, use the GPU workflow.

```bash
./evaluation/run_emdb2.sh --emdb-root /path/to/EMDB --assets-root /path/to/assets
```

With the EMDB-2 annotations, SMPL assets, and saved HMR and raw SLAM predictions in the default locations, run FootAnchor and score the full split on CPU. The [EMDB-2 guide](evaluation/README.md) lists the input directories and override options.

```bash
./evaluation/evaluate_emdb2.sh
```

Replay FootAnchor from aligned camera-frame predictions and raw camera poses. The evaluator uses the EMDB-2 annotations and a local SMPL installation.

```bash
footanchor evaluate \
  --human-root /path/to/human \
  --raw-camera-root /path/to/raw_global_pose \
  --emdb-root /path/to/EMDB \
  --run-dir "runs/emdb2_$(date +%Y-%m-%d_%H%M%S)"
```

Use `--final-camera-root` in place of `--raw-camera-root` to score an existing metric trajectory. The release replay uses a 10-frame window, fusion weight 0.05, and confirmed observations without clipping. Use `--observer-preset clipped` for arithmetic group averaging with observation clipping or `--observer-preset historical` for geometric group averaging with clipping. All three presets retain the scale acceptance gate and adjacent-frame confirmation.

Video inference estimates intrinsics. For paper comparisons use the camera and human inputs from the matching EMDB-2 protocol.

## Quadrupeds

FootAnchor also refines the camera scale from the paws of dogs. The [quadruped guide](animals/README.md) describes the adaptation and reproduces the DigiDogs evaluation.

## Acknowledgements

We thank the authors of [OnlineHMR](https://github.com/Tsukasane/Video-OnlineHMR), [4D-Humans](https://github.com/shubham-goel/4D-Humans), and [MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM) for their code, and the authors of [3DPW](https://virtualhumans.mpi-inf.mpg.de/3DPW/), [Human3.6M](http://vision.imar.ro/human3.6m/description.php), [BEDLAM](https://bedlam.is.tue.mpg.de/), and [EMDB](https://eth-ait.github.io/emdb/) for their datasets.
