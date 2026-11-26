_base_ = [
    '../cascade_mask_rcnn/cascade_loft_foa_r50_fpn_2x_bonai.py',
]

model = dict(
    roi_head=dict(
        type='HybridTaskCascadeLoftRoIHead',
        interleaved=True,
        mask_info_flow=True,
        semantic_fusion=('bbox', 'mask'),
        mask_head=[
            dict(
                type='HTCMaskHead',
                # Stage 0 has no preceding mask feature to transform.
                with_conv_res=stage > 0,
                num_convs=4,
                in_channels=256,
                conv_out_channels=256,
                num_classes=1,
                loss_mask=dict(
                    type='CrossEntropyLoss',
                    use_mask=True,
                    loss_weight=1.0))
            for stage in range(3)
        ],
        semantic_roi_extractor=dict(
            type='SingleRoIExtractor',
            roi_layer=dict(type='RoIAlign', output_size=14, sampling_ratio=0),
            out_channels=256,
            featmap_strides=[8]),
        semantic_head=dict(
            type='FusedSemanticHead',
            num_ins=5,
            fusion_level=1,
            num_convs=4,
            in_channels=256,
            conv_out_channels=256,
            num_classes=2,
            ignore_label=255,
            loss_weight=0.2)))

img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    to_rgb=True)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='LoadAnnotations',
        with_bbox=True,
        with_mask=True,
        with_offset=True),
    dict(type='InstanceMasksToSemantic', mask_key='gt_masks'),
    dict(type='Resize', img_scale=(1024, 1024), keep_ratio=True),
    dict(
        type='RandomFlip',
        flip_ratio=0.5,
        direction=['horizontal', 'vertical']),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size_divisor=32),
    # FusedSemanticHead uses FPN level P3 (stride 8).
    dict(type='SegRescale', scale_factor=1 / 8),
    dict(type='DefaultFormatBundle'),
    dict(
        type='Collect',
        keys=[
            'img', 'gt_bboxes', 'gt_labels', 'gt_masks', 'gt_offsets',
            'gt_semantic_seg'
        ]),
]

data = dict(
    samples_per_gpu=2,
    workers_per_gpu=2,
    train=dict(pipeline=train_pipeline),
)
