# Train the HMR model with MotionAdapter

Training uses the same MotionAdapter architecture as the released 60,000-step weights. It initializes the ViT-H backbone and SMPL head with HMR2.0b, then trains those modules and the new decoder jointly. FootAnchor's camera-scale correction is applied during inference and evaluation on camera trajectories.

## Prepare the inputs

Follow the [environment setup](../docs/INSTALL.md) on a CUDA machine. A single NVIDIA H100 with 80 GB was used for the reference training run. The training process also keeps prepared video annotations in memory. The BEDLAM annotation archive alone is about 14 GB.

Point `--dataset-root` at prepared, indexed crops and annotation archives laid out as follows. Use the [OnlineHMR data layout](https://github.com/Tsukasane/Video-OnlineHMR#installation) and the dataset providers for access and preparation.

```text
datasets/
  3dpw/
    3dpw_vid_train.npz
    3dpw_vid_test.npz
    crops/00000000.jpg
    crops_test/00000000.jpg
  h36m/
    h36m_train.npz
    crops/00000000.jpg
  bedlam_vid.npz
  bedlam_30fps/crops/00000000.jpg
```

Each crop index must match its row in the corresponding NPZ archive. The annotation files provide SMPL pose and shape, 2D and 3D joints, crop center and scale, and camera intrinsics. 3DPW and BEDLAM use sequence names and validity fields to define windows. Human3.6M derives sequence boundaries from the prepared image names. The crops are 256 × 256 RGB images after decoding.

In the assets root, provide the SMPL models and auxiliary files listed below. `--hmr-init` can select a different location for the HMR2.0b checkpoint. Download HMR2.0b from [4D-Humans](https://github.com/shubham-goel/4D-Humans#installation). Obtain the SMPL model files from [SMPL](https://smpl.is.tue.mpg.de/). The auxiliary files must be compatible with the prepared OnlineHMR setup.

```text
assets/
  data/pretrain/hmr2b/epoch=35-step=1000000.ckpt
  data/pascal_occluders.pkl
  data/smpl/
    SMPL_NEUTRAL.pkl
    SMPL_MALE.pkl
    SMPL_FEMALE.pkl
    J_regressor_extra.npy
    J_regressor_h36m.npy
    smpl_mean_params.npz
```

Use a trusted HMR2.0b checkpoint and occluder file. Both use upstream Python serialization formats.

## Start training

From the source checkout, set the paths near the top of `train_HMR.sh` or pass them on the command line. The script starts the Python training command in the active environment.

```bash
./training/train_HMR.sh \
  --dataset-root /path/to/datasets \
  --assets-root /path/to/assets
```

The [training recipe](../footanchor/resources/motion_adapter_training.yaml) trains for 60,000 updates with six 16-frame windows per batch. 3DPW, Human3.6M and BEDLAM are sampled with probabilities 16.50%, 16.50% and 67.00%. Each window starts with an empty motion state, and its first two frames warm up that state. The recipe scores the first 300 valid 3DPW test windows and selects the best checkpoint by PA-MPJPE after step 5,000.

For a short functional check with the prepared data, run one update with one training window and one validation window.

```bash
./training/train_HMR.sh \
  --dataset-root /path/to/datasets \
  --assets-root /path/to/assets \
  --max-steps 1 --batch-size 1 --workers 0 --validation-windows 1 \
  --skip-initial-validation
```

The trainer creates a fresh timestamped folder under `training/runs/`, or a new directory selected with `--run-dir`. Each run records the resolved configuration, original invocation, replay command, source snapshot, log, and JSONL metrics. Training saves the full state to `checkpoint.pth.tar` periodically and at the last step. `checkpoint_best.pth.tar` contains model weights and validation metadata.

## Resume or export

Resume into a fresh output folder with the same prepared data and training batch size. The trainer restores the model, optimizer, learning-rate schedule and remaining batch order. With multiprocessing enabled, data workers start new augmentation streams.

```bash
./training/train_HMR.sh \
  --dataset-root /path/to/datasets \
  --assets-root /path/to/assets \
  --resume /path/to/run/checkpoint.pth.tar
```

For a fresh repeat of a run, execute its archived command with `bash /path/to/run/command.sh`. It uses the recorded input paths, settings, and source snapshot and creates its own output folder.

Export a training checkpoint, such as the final `checkpoint.pth.tar` or the best-validation `checkpoint_best.pth.tar`, into the inference format with the package command.

```bash
footanchor export-weights /path/to/run/checkpoint.pth.tar models/HMR_MotionAdapter_60k_retrained.pth
```
