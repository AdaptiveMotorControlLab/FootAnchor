# Environment setup

## Hardware and system software

Use Linux and one NVIDIA GPU. The build steps below compile CUDA extensions, so you also need a CUDA toolkit with `nvcc` matching the PyTorch build (12.4). If `nvcc` is not on your `PATH`, set `CUDA_HOME` to the directory above its `bin/` folder, for example `/usr/local/cuda-12.4` for `/usr/local/cuda-12.4/bin/nvcc`.

Tested on Ubuntu 22.04 with CUDA 12.4.1 and GCC 11.4.

The default SLAM configuration is intended for GPUs with at least 48 GB of memory. For short clips on a 24 GB GPU, use `--slam-preset 24gb`, which allocates 256 keyframe slots. The Viser viewer runs on CPU.

On Debian or Ubuntu, install a C++ toolchain and the system libraries used by OpenCV and SLAM. Package names can vary with the distribution version.

```bash
sudo apt-get install git build-essential libgl1 libglib2.0-0 libusb-1.0-0 libudev1
```

## Create the environment

Install the CUDA build of PyTorch first. Run the editable package install from the source checkout.

```bash
conda create -n footanchor python=3.11.5 cmake ninja setuptools=70.0.0 wheel
conda activate footanchor

python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e '.[runtime]'

python -m pip install --no-build-isolation \
  'git+https://github.com/mattloper/chumpy.git@580566eafc9ac68b2614b64d6f7aaa84eebb70da'
```

The `runtime` extra installs the Python dependencies. Build the native vision libraries below for video inference.

The [PyTorch version archive](https://pytorch.org/get-started/previous-versions/#v251) provides the wheel matrix. Keep NumPy and OpenCV paired at the versions in `requirements.txt`.

## Build MASt3R-SLAM and install the vision libraries

Use the following [MASt3R-SLAM fork](https://github.com/Tsukasane/MASt3R-SLAM/tree/d24d80cb5cf1ae98265669748dede8db75f0c349) revision. Build the extensions with the GPU visible.

```bash
git clone https://github.com/Tsukasane/MASt3R-SLAM.git thirdparty/MASt3R-SLAM
git -C thirdparty/MASt3R-SLAM checkout --detach d24d80cb5cf1ae98265669748dede8db75f0c349
git -C thirdparty/MASt3R-SLAM submodule update --init --recursive

python -m pip install --no-build-isolation \
  'git+https://github.com/princeton-vl/lietorch.git@e7df86554156b36846008d8ddbcc4d8521a16554'
python -m pip install --no-build-isolation -e thirdparty/MASt3R-SLAM/thirdparty/mast3r
python -m pip install --no-build-isolation --no-deps -e thirdparty/MASt3R-SLAM
python -m pip install --no-build-isolation \
  'git+https://github.com/facebookresearch/detectron2.git@a59f05630a8f205756064244bf5beb8661f96180'
python -m pip install \
  'git+https://github.com/microsoft/MoGe.git@07444410f1e33f402353b99d6ccd26bd31e469e8'
python -m pip check
```

The `--no-deps` install of MASt3R-SLAM keeps the pinned LieTorch build. Its other Python dependencies are listed in `requirements.txt`.

## Place the model files

Paths below are relative to your asset directory. The wheel contains the model and SLAM configurations. Obtain each checkpoint and SMPL asset separately from its provider under the applicable terms.

| Component | File or location | Source |
| --- | --- | --- |
| MotionAdapter | `models/motion_adapter_60k.pth`, with the matching configuration supplied by the package | Use the supplied 60,000-step inference checkpoint. If you already have the original training checkpoint, `footanchor export-weights /path/to/checkpoint.pth.tar /path/to/assets/models/motion_adapter_60k.pth` can extract its inference state. |
| ViTDet-H | `model_final_f05665.pkl` in the Detectron2 cache, plus the detector config supplied with the code | [Detectron2 ViTDet](https://github.com/facebookresearch/detectron2/tree/main/projects/ViTDet). The first run can populate the cache. |
| SAM ViT-H | `data/pretrain/sam_vit_h_4b8939.pth` | [Segment Anything checkpoints](https://github.com/facebookresearch/segment-anything#model-checkpoints). |
| MoGe-v2 ViT-L | `data/pretrain/mogev2_model.pt` | [MoGe-v2 ViT-L model](https://huggingface.co/Ruicheng/moge-2-vitl-normal). Save the upstream `model.pt` under this local name. |
| MASt3R and retrieval | `checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth`, `checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_trainingfree.pth`, and `checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_codebook.pkl` | [MASt3R-SLAM checkpoint setup](https://github.com/Tsukasane/MASt3R-SLAM/tree/d24d80cb5cf1ae98265669748dede8db75f0c349#installation). |
| SMPL | `data/smpl/SMPL_NEUTRAL.pkl` | [SMPLify](https://smplify.is.tue.mpg.de/). Rename `basicModel_neutral_lbs_10_207_0_v1.0.0.pkl` from the official download. |
| SMPL auxiliary data | `data/smpl/J_regressor_extra.npy` and `data/smpl/smpl_mean_params.npz` | [OnlineHMR supplementary model data](https://drive.google.com/drive/folders/1GWQKcrpJl84g9ouG5L3S1uy-eIloZJGI). |

Set `FOOTANCHOR_ASSETS=/path/to/assets` to use the same asset directory for the demo, viewer and evaluation. For a wheel install, paths default to the current directory when this variable is unset. A source checkout defaults to its root. The demo also accepts `--assets-root` and individual checkpoint paths. See `footanchor demo --help`. Pass `--smpl-root` to the viewer or evaluator to use a separate SMPL directory.

On a machine with multiple GPUs, set `CUDA_VISIBLE_DEVICES` before launching the demo. MASt3R retrieval uses the first visible GPU, which PyTorch sees as `cuda:0`.

For EMDB-2 evaluation, also place `SMPL_MALE.pkl` and `SMPL_FEMALE.pkl` from [SMPL](https://smpl.is.tue.mpg.de/) alongside the neutral model. Obtain the annotations from [EMDB](https://eth-ait.github.io/emdb/) and pass the local directory via `--emdb-root`.

## Training assets

MotionAdapter training also uses the HMR2.0b initialization, Pascal occluder cutouts, the H36M joint regressor, and prepared 3DPW, Human3.6M and BEDLAM data. The [training guide](../training/README.md) lists their required filenames and directories.

## Check the installation

Run `footanchor --version` and `footanchor demo --help` from any directory. For GPU inference, also check the CUDA runtime and compiled libraries.

```bash
nvidia-smi
nvcc --version
python - <<'PY'
import torch
import detectron2._C
import mast3r_slam_backends
from moge.model.v2 import MoGeModel

assert torch.cuda.is_available(), "PyTorch cannot see a CUDA device"
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
PY
```

Run the [demo](../README.md#run-a-video) and open the finished run in the viewer. Check that the human file and final camera trajectory contain one row per processed frame.
