# LOFT-FOA

Paper: [Learning to Extract Building Footprints From Off-Nadir Aerial Images](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=9743742)

## 📖 Overview

Following the [BONAI repository](https://github.com/jwwangchn/BONAI), we implemented three versions of LOFT-FOA for building footprint extraction from off-nadir aerial images.

| Architecture | BONAI configuration |
| --- | --- |
| Mask R-CNN | [Config](configs/loft_foa/mask_rcnn/loft_foa_r50_fpn_2x_bonai.py) |
| Hybrid Task Cascade | [Config](configs/loft_foa/hybrid_task_cascade/loft_foa_r50_fpn_2x_bonai.py) |
| Cascade Mask R-CNN | [Config](configs/loft_foa/cascade_mask_rcnn/cascade_loft_foa_r50_fpn_2x_bonai.py) |

## 🛠️ Installation

### 1. Create and activate a Conda environment

```bash
conda create -n env python=3.8
conda activate env
```

### 2. Install PyTorch and MMCV

```bash
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
pip install mmcv-full==1.7.0 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.11.0/index.html
```

### 3. Install MMDetection 2.3.0

Run the following command from the repository root to install this repository's MMDetection 2.3.0 package in editable mode.

```bash
pip install -v -e .
```

### 4. Install the remaining dependencies

```bash
pip install yapf==0.40.1
pip install matplotlib terminaltables mmpycocotools geopandas tqdm
pip install tensorboard==2.14.0
pip install google-auth==2.29.0
pip install cryptography==41.0.7
```

## 📊 BONAI Evaluation

The original BONAI evaluation required a separate installation of `bstool`. In this repository, [the evaluation script](tools/bonai_evaluation.py) uses the local [evaluation utilities](tools/bonai_eval_utils.py), which remove the `bstool` dependency.
