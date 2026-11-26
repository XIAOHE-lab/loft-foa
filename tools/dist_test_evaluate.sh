#!/usr/bin/env bash

export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=3,4,5,6

GPUS=4
PORT=$((29500 + RANDOM % 1000))

CITY="shanghai_xian"
model=hybrid_task_cascade
CONFIG="work_dirs/${model}/loft_foa_r50_fpn_2x_bonai.py"
CHECKPOINT="work_dirs/${model}/latest.pth"
OUTPUT_DIR="work_dirs/${model}/${CITY}"
mkdir -p ${OUTPUT_DIR}

torchrun \
    --nproc_per_node=${GPUS} \
    --master_port=${PORT} \
    tools/bonai_test.py \
    ${CONFIG} \
    ${CHECKPOINT} \
    --out ${OUTPUT_DIR}/results.pkl \
    --city ${CITY} \
    --launcher pytorch

python tools/bonai_evaluation.py \
    --result-pkl ${OUTPUT_DIR}/results.pkl \
    --city ${CITY}
