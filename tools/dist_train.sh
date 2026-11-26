#!/usr/bin/env bash

export CUDA_VISIBLE_DEVICES=3,4,5,6
export OMP_NUM_THREADS=8

GPUS=4
PORT=$((29500 + RANDOM % 1000))
model=hybrid_task_cascade

torchrun \
    --nproc_per_node=${GPUS} \
    --master_port=${PORT} \
    tools/bonai_train.py \
    configs/${model}/loft_foa_r50_fpn_2x_bonai.py \
    --work-dir work_dirs/${model} \
    --launcher pytorch \
    --no-validate
