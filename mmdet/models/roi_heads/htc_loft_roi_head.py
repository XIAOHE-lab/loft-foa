"""Hybrid Task Cascade RoI head with the LOFT-FOA offset branch."""

import numpy as np
import torch

from mmdet.core import bbox2roi

from ..builder import HEADS, build_head, build_roi_extractor
from .htc_roi_head import HybridTaskCascadeRoIHead
from .test_mixins import OffsetTestMixin


@HEADS.register_module()
class HybridTaskCascadeLoftRoIHead(HybridTaskCascadeRoIHead,
                                   OffsetTestMixin):
    """HTC for roof instances, with offset prediction at the final stage."""

    def __init__(self, offset_roi_extractor, offset_head, **kwargs):
        if offset_roi_extractor is None or offset_head is None:
            raise ValueError('HTC LOFT requires an offset branch')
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
                      gt_offsets=None,
                      gt_semantic_seg=None):
        if gt_offsets is None:
            raise ValueError('gt_offsets is required to train HTC LOFT')
        if self.with_semantic and gt_semantic_seg is None:
            raise ValueError(
                'gt_semantic_seg is required when the semantic head is enabled')

        losses = {}
        if self.with_semantic:
            semantic_pred, semantic_feat = self.semantic_head(x)
            losses['loss_semantic_seg'] = self.semantic_head.loss(
                semantic_pred, gt_semantic_seg)
        else:
            semantic_feat = None

        num_images = len(img_metas)
        ignored_bboxes = gt_bboxes_ignore
        if ignored_bboxes is None:
            ignored_bboxes = [None for _ in range(num_images)]

        for stage in range(self.num_stages):
            self.current_stage = stage
            rcnn_train_cfg = self.train_cfg[stage]
            loss_weight = self.stage_loss_weights[stage]
            bbox_assigner = self.bbox_assigner[stage]
            bbox_sampler = self.bbox_sampler[stage]

            sampling_results = []
            for image_index in range(num_images):
                assign_result = bbox_assigner.assign(
                    proposal_list[image_index],
                    gt_bboxes[image_index],
                    ignored_bboxes[image_index],
                    gt_labels[image_index])
                sampling_result = bbox_sampler.sample(
                    assign_result,
                    proposal_list[image_index],
                    gt_bboxes[image_index],
                    gt_labels[image_index],
                    feats=[level[image_index][None] for level in x])
                sampling_results.append(sampling_result)

            bbox_results = self._bbox_forward_train(
                stage, x, sampling_results, gt_bboxes, gt_labels,
                rcnn_train_cfg, semantic_feat)
            roi_labels = bbox_results['bbox_targets'][0]
            for name, value in bbox_results['loss_bbox'].items():
                losses[f's{stage}.{name}'] = (
                    value * loss_weight if 'loss' in name else value)

            # HTC interleaving trains the mask using boxes refined by the
            # bbox head from the same stage.
            if self.interleaved:
                pos_is_gts = [res.pos_is_gt for res in sampling_results]
                with torch.no_grad():
                    proposal_list = self.bbox_head[stage].refine_bboxes(
                        bbox_results['rois'], roi_labels,
                        bbox_results['bbox_pred'], pos_is_gts, img_metas)
                    sampling_results = []
                    for image_index in range(num_images):
                        assign_result = bbox_assigner.assign(
                            proposal_list[image_index],
                            gt_bboxes[image_index],
                            ignored_bboxes[image_index],
                            gt_labels[image_index])
                        sampling_result = bbox_sampler.sample(
                            assign_result,
                            proposal_list[image_index],
                            gt_bboxes[image_index],
                            gt_labels[image_index],
                            feats=[
                                level[image_index][None] for level in x
                            ])
                        sampling_results.append(sampling_result)

            mask_results = self._mask_forward_train(
                stage, x, sampling_results, gt_masks, rcnn_train_cfg,
                semantic_feat)
            for name, value in mask_results['loss_mask'].items():
                losses[f's{stage}.{name}'] = (
                    value * loss_weight if 'loss' in name else value)

            # The final refined RoIs are closest to inference detections, so
            # use only their positive samples for the shared FOA branch.
            if stage == self.num_stages - 1:
                offset_results = self._offset_forward_train(
                    x, sampling_results, gt_offsets, rcnn_train_cfg)
                losses.update(offset_results['loss_offset'])

            if stage < self.num_stages - 1 and not self.interleaved:
                pos_is_gts = [res.pos_is_gt for res in sampling_results]
                with torch.no_grad():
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
