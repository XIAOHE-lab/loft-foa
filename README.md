# LOFT-FOA

## Overview

Following the [BONAI repository](https://github.com/jwwangchn/BONAI), we implemented three versions of LOFT-FOA for building footprint extraction from off-nadir aerial images.

| Architecture | BONAI configuration |
| --- | --- |
| Mask R-CNN | [Config](configs/loft_foa/mask_rcnn/loft_foa_r50_fpn_2x_bonai.py) |
| Hybrid Task Cascade | [Config](configs/loft_foa/hybrid_task_cascade/loft_foa_r50_fpn_2x_bonai.py) |
| Cascade Mask R-CNN | [Config](configs/loft_foa/cascade_mask_rcnn/cascade_loft_foa_r50_fpn_2x_bonai.py) |

## Installation

### Create and activate a Conda environment

```bash
conda create -n env python=3.8
conda activate env
```

### Install PyTorch and MMCV

```bash
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
pip install mmcv-full==1.7.0 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.11.0/index.html
```

### Install LOFT-FOA and the remaining dependencies

Run these commands from the repository root.

```bash
pip install -v -e .
pip install yapf==0.40.1
pip install matplotlib terminaltables mmpycocotools geopandas tqdm
pip install tensorboard==2.14.0
pip install google-auth==2.29.0
pip install cryptography==41.0.7
```
