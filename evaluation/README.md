# EMDB-2 evaluation

Choose the launcher for the inputs you have. Both run the same EMDB-2 world-pose metrics.

| Launcher | Inputs | Compute |
| --- | --- | --- |
| [`run_emdb2.sh`](run_emdb2.sh) | EMDB-2 image frames and annotations | NVIDIA GPU for inference, CPU for scoring |
| [`evaluate_emdb2.sh`](evaluate_emdb2.sh) | Saved camera-frame human predictions and camera poses, plus EMDB-2 annotations | CPU |

Activate the FootAnchor environment and install the required model files. The EMDB root is the directory containing the `P0/`, `P1/`, and other subject folders. The evaluators require neutral, male, and female SMPL models. See the [installation guide](../docs/INSTALL.md).

## Evaluate the saved EMDB-2 predictions

Place the prediction files in these fixed directories relative to the project root.

```text
results/emdb2_results/
  human/<sequence>.npz
  raw_global_pose/<sequence>_images_incremental_all.txt
```

Place the EMDB annotations under `datasets/emdb/` and the SMPL assets under `data/smpl/`. FootAnchor replay also uses `J_regressor_extra.npy`. Then run the CPU evaluator from the project root.

```bash
./evaluation/evaluate_emdb2.sh
```

The launcher loads the saved HMR and raw SLAM predictions, applies FootAnchor and scores all 25 sequences. It writes the corrected camera trajectories and scores under a new run in `evaluation/runs/`. Use `--emdb-root` and `--smpl-root` when the annotations or SMPL files live elsewhere.

## Run from dataset frames

Start with a single sequence on a GPU. The example limits each stage to the first 64 frames and saves the aligned predictions for inspection.

```bash
./evaluation/run_emdb2.sh \
  --emdb-root /path/to/EMDB \
  --assets-root /path/to/assets \
  --sequence P9_77_outdoor_stairs_up \
  --max-frames 64
```

Omit `--max-frames` to score the complete sequence. Repeat `--sequence` to select several sequences, or omit it to run all 25. Use `--slam-preset 24gb` for a short run on a 24 GB GPU. The `standard` preset reserves the full keyframe buffer. Use flags such as `--smpl-root`, `--checkpoint`, and `--detector-checkpoint` to override paths under the assets directory.

The launcher reads source frames in order and uses the camera calibration stored in the EMDB annotation. It uses the annotated bounding box when ViTDet yields no eligible detection. It runs detection, human mesh reconstruction, camera tracking, and the release FootAnchor observer. Scoring requires more than 100 valid frames in each selected sequence or prefix. Shorter runs still save their predictions.

## Score saved predictions or replay FootAnchor

Pass matching human and camera directories. This command takes raw camera poses, replays FootAnchor, and scores the resulting metric camera trajectory.

```bash
./evaluation/evaluate_emdb2.sh \
  --emdb-root /path/to/EMDB \
  --smpl-root /path/to/SMPL \
  --human-root /path/to/human \
  --raw-camera-root /path/to/raw_global_pose \
  --sequence P9_77_outdoor_stairs_up
```

Use `--final-camera-root /path/to/final_global_pose` to score poses that are already corrected. With `--max-frames N`, the evaluator takes the first N frames from complete saved predictions or a saved prefix that covers those frames. The human and camera files must have the same length and start at source frame zero. Omit `--max-frames` to score complete sequences.

- `human/<sequence>.npz` contains `frame_ids`, `pred_rotmat`, `pred_shape`, and `pred_trans`. The SMPL translations are in camera coordinates and measured in metres.
- Camera files are named `<sequence>_images_incremental_all.txt`. Each row is one camera-to-world pose in `scale tx ty tz qx qy qz qw` order. FootAnchor's final camera files use scale 1 and translations in metres.
- Raw replay defaults to the `release` observer. `--observer-preset clipped` enables clipping with arithmetic group averaging. `--observer-preset historical` enables clipping with geometric group averaging.

Use the matching saved predictions and raw cameras to reproduce a reported result. A fresh frame run can produce different detector boxes and SLAM estimates, so its scores can differ from frozen-input results even with the same observer and metric settings. Reuse the saved human predictions across camera or observer variants. `--evaluation-start-frame 1` scores the common cohort from frame one while retaining frame zero in filter history.

## Run folders

Frame runs use `evaluation/runs/emdb2_online_YYYY-MM-DD_HHMMSS/`. If runs start in the same second, later runs add a counter before the timestamp, starting at `2`. Saved-input runs use `evaluation/runs/saved_MMDD/`. Pass `--run-root` to change the parent directory. The script headers contain editable defaults for repeated runs.

- Frame runs write predictions under `output/human/`, `output/raw_global_pose/`, and `output/final_global_pose/`. `output/benchmark.json` lists processed sequences and frame counts. Scored runs also write `output/evaluation/global_pose.json`.
- Saved-input runs write `output/global_pose.json`. Raw replay also writes `output/final_global_pose/`.
- Every run records the command, launcher and package sources, and console output in `command.sh`, `source/`, and `run.log`. To reuse the archived source, invoke its launcher with the same input and asset paths and a new `--run-root`.

Use `--help` on either launcher to see the full list of options.