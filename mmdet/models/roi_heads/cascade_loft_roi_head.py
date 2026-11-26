"""Cascade Mask R-CNN RoI head with the LOFT offset branch."""

import numpy as np
import torch

from mmdet.core import bbox2roi

from ..builder import HEADS, build_head, build_roi_extractor
from .cascade_roi_head import CascadeRoIHead
from .test_mixins import OffsetTestMixin


@HEADS.register_module()
class CascadeLoftRoIHead(CascadeRoIHead, OffsetTestMixin):
    """Cascade RoI head that predicts one building offset per final box.

    Bboxes and masks are optimized at every cascade stage. The shared offset
    branch is trained from the positive samples of the final cascade stage and
    evaluated on the final refined detections.
    """

    def __init__(self, offset_roi_extractor, offset_head, **kwargs):
        if offset_roi_extractor is None or offset_head is None:
            raise ValueError('The Cascade LOFT head requires an offset branch')
        super().__init__(**kwargs)
        self.offset_roi_extractor = build_roi_extractor(offset_roi_extractor)
        self.offset_head = build_head(offset_head)

    def init_weights(self, pretrained):
        super().init_weights(pretrained)
        self.offset_roi_extractor.init_weights()
        self.offset_head.init_weights()

    def _offset_forward(self, x, rois):
        offset_feats = self.offset_roi_extractor(
            x[:self.offset_roi_extractor.num_inputs], rois)
        offset_pred = self.offset_head(offset_feats)
        return dict(offset_pred=offset_pred, offset_feats=offset_feats)

    def _offset_forward_train(self, x, sampling_results, gt_offsets,
                              rcnn_train_cfg):
        pos_rois = bbox2roi([res.pos_bboxes for res in sampling_results])
        offset_results = self._offset_forward(x, pos_rois)
        offset_targets = self.offset_head.get_targets(
            sampling_results, gt_offsets, rcnn_train_cfg)
        loss_offset = self.offset_head.loss(
            offset_results['offset_pred'], offset_targets)
        offset_results.update(
            loss_offset=loss_offset, offset_targets=offset_targets)
        return offset_results

    def forward_train(self,
                      x,
                      img_metas,
                      proposal_list,
                      gt_bboxes,
                      gt_labels,
                      gt_bboxes_ignore=None,
                      gt_masks=None,
                      gt_offsets=None):
        if gt_offsets is None:
            raise ValueError('gt_offsets is required to train Cascade LOFT')

        losses = {}
        for stage in range(self.num_stages):
            self.current_stage = stage
            rcnn_train_cfg = self.train_cfg[stage]
            loss_weight = self.stage_loss_weights[stage]
            sampling_results = []

            num_images = len(img_metas)
            stage_ignored_bboxes = gt_bboxes_ignore
            if stage_ignored_bboxes is None:
                stage_ignored_bboxes = [None for _ in range(num_images)]
            for image_index in range(num_images):
                assign_result = self.bbox_assigner[stage].assign(
                    proposal_list[image_index],
                    gt_bboxes[image_index],
                    stage_ignored_bboxes[image_index],
                    gt_labels[image_index])
                sampling_result = self.bbox_sampler[stage].sample(
                    assign_result,
                    proposal_list[image_index],
                    gt_bboxes[image_index],
                    gt_labels[image_index],
                    feats=[level[image_index][None] for level in x])
                sampling_results.append(sampling_result)

            bbox_results = self._bbox_forward_train(
                stage, x, sampling_results, gt_bboxes, gt_labels,
                rcnn_train_cfg)
            for name, value in bbox_results['loss_bbox'].items():
                losses[f's{stage}.{name}'] = (
                    value * loss_weight if 'loss' in name else value)

            if self.with_mask:
                mask_results = self._mask_forward_train(
                    stage, x, sampling_results, gt_masks, rcnn_train_cfg,
                    bbox_results['bbox_feats'])
                if mask_results['loss_mask'] is not None:
                    for name, value in mask_results['loss_mask'].items():
                        losses[f's{stage}.{name}'] = (
                            value * loss_weight if 'loss' in name else value)

            # Train the offset on final-stage positives: these have the same
            # box quality distribution as the detections used at inference.
            if stage == self.num_stages - 1:
                offset_results = self._offset_forward_train(
                    x, sampling_results, gt_offsets, rcnn_train_cfg)
                losses.update(offset_results['loss_offset'])

            if stage < self.num_stages - 1:
                pos_is_gts = [res.pos_is_gt for res in sampling_results]
                roi_labels = bbox_results['bbox_targets'][0]
                with torch.no_grad():
                    roi_labels = torch.where(
                        roi_labels == self.bbox_head[stage].num_classes,
                        bbox_results['cls_score'][:, :-1].argmax(1),
                        roi_labels)
                    proposal_list = self.bbox_head[stage].refine_bboxes(
                        bbox_results['rois'], roi_labels,
                        bbox_results['bbox_pred'], pos_is_gts, img_metas)

        return losses

    def simple_test(self, x, proposal_list, img_metas, rescale=False):
        bbox_results, segmentation_results = super().simple_test(
            x, proposal_list, img_metas, rescale=rescale)

        bbox_arrays = [array for array in bbox_results if len(array)]
        if bbox_arrays:
            detections = np.vstack(bbox_arrays)
            labels = np.concatenate([
                np.full(len(array), label, dtype=np.int64)
                for label, array in enumerate(bbox_results) if len(array)
            ])
        else:
            detections = np.empty((0, 5), dtype=np.float32)
            labels = np.empty((0, ), dtype=np.int64)

        device = x[0].device
        det_bboxes = torch.as_tensor(detections, device=device)
        det_labels = torch.as_tensor(labels, device=device)
        if len(det_bboxes):
            offset_results = self.simple_test_offset(
                x, img_metas, det_bboxes, det_labels, rescale=rescale)
        else:
            offset_results = np.empty((0, 2), dtype=np.float32)
        return bbox_results, segmentation_results, offset_results
