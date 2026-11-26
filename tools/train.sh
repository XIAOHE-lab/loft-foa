#!/usr/bin/env bash

export CUDA_VISIBLE_DEVICES=4

python tools/bonai_train.py \
    configs/mask_rcnn/loft_foa_r50_fpn_2x_bonai.py \
    --work-dir "work_dirs/mask_rcnn" \
    --no-validate
