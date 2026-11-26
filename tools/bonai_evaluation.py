import warnings
warnings.filterwarnings(
    "ignore", 
    message = ".*MMCV will release v2.0.0.*"
)

import os
import sys
import argparse
import numpy as np
from contextlib import redirect_stdout
from tqdm import tqdm

from bonai_eval_utils import (COCOParser, CSVParser, PredictionParser,
                              dump_prediction_csvs, mask_to_polygon)


class Tee:
    """Write evaluation output to both the terminal and a text file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


class Evaluation:
    """Convert predictions and run the original BONAI evaluation."""

    def __init__(self,
                 anno_file,
                 pkl_file,
                 gt_roof_csv_file,
                 gt_footprint_csv_file,
                 roof_csv_file,
                 footprint_csv_file,
                 iou_threshold=0.1,
                 score_threshold=0.4,
                 min_area=500):
        self.anno_file = anno_file
        self.gt_roof_csv_file = gt_roof_csv_file
        self.gt_footprint_csv_file = gt_footprint_csv_file
        self.roof_csv_file = roof_csv_file
        self.footprint_csv_file = footprint_csv_file

        parser_kwargs = {
            'iou_threshold': iou_threshold,
            'score_threshold': score_threshold,
            'min_area': min_area,
            'with_offset': True,
            'with_height': False,
            'gt_roof_csv_file': gt_roof_csv_file,
            'replace_pred_roof': False,
            'offset_model': 'footprint2roof',
            'replace_pred_offset': False,
            'merge_splitted': False,
        }
        parser = PredictionParser(
            anno_file,
            pkl_file,
            score_threshold=parser_kwargs['score_threshold'],
            min_area=parser_kwargs['min_area'],
            offset_model=parser_kwargs['offset_model'])
        self.dump_result = dump_prediction_csvs(
            parser.objects, roof_csv_file, footprint_csv_file)

    @staticmethod
    def _match_buildings(gt_buildings, pred_buildings, gt_polygons):
        pred_polygons = [building['polygon'] for building in pred_buildings]
        if not gt_polygons or not pred_polygons:
            return None

        iou = np.zeros((len(pred_polygons), len(gt_polygons)))
        for pred_index, pred_polygon in enumerate(pred_polygons):
            for gt_index, gt_polygon in enumerate(gt_polygons):
                if pred_polygon.is_empty or gt_polygon.is_empty:
                    continue
                intersection = pred_polygon.intersection(gt_polygon).area
                if intersection == 0:
                    continue
                union = pred_polygon.area + gt_polygon.area
                iou[pred_index, gt_index] = (
                    intersection / (union - intersection + 1.0))

        matches = np.argwhere(iou >= 0.5)
        gt_tp = list(matches[:, 1])
        pred_tp = list(matches[:, 0])
        gt_offsets = [building['offset'] for building in gt_buildings]
        pred_offsets = [building['offset'] for building in pred_buildings]
        return {
            'gt_TP_indexes': gt_tp,
            'pred_TP_indexes': pred_tp,
            'gt_FN_indexes': list(set(range(len(gt_polygons))) - set(gt_tp)),
            'pred_FP_indexes':
            list(set(range(len(pred_polygons))) - set(pred_tp)),
            'gt_offsets': np.array(gt_offsets)[gt_tp].tolist(),
            'pred_offsets': np.array(pred_offsets)[pred_tp].tolist(),
        }

    def get_confusion_matrix_indexes(self, mask_type='footprint'):
        if mask_type == 'footprint':
            gt_file = self.gt_footprint_csv_file
            pred_file = self.footprint_csv_file
        else:
            gt_file = self.gt_roof_csv_file
            pred_file = self.roof_csv_file

        gt_parser = CSVParser(gt_file)
        pred_parser = CSVParser(pred_file)
        objects = {}
        for image_name in tqdm(
                gt_parser.image_name_list,
                desc=f'Matching {mask_type}',
                unit='image'):
            gt_buildings = gt_parser.objects[image_name]
            pred_buildings = pred_parser.objects.get(image_name, [])
            gt_polygons = [building['polygon'] for building in gt_buildings]
            buildings = self._match_buildings(gt_buildings, pred_buildings,
                                              gt_polygons)
            if buildings is None:
                print(f'Skip this image: {image_name}, because length '
                      'gt_polygons or length pred_polygons is zero')
                continue
            objects[image_name] = buildings
        return objects

    def get_confusion_matrix_indexes_json_gt(self):
        gt_parser = COCOParser(self.anno_file)
        pred_parser = CSVParser(self.footprint_csv_file)
        self.image_names = pred_parser.image_name_list
        gt_image_files = {
            os.path.splitext(os.path.basename(image_file))[0]: image_file
            for image_file in gt_parser.anno_info
        }
        objects = {}

        for image_name in tqdm(
                self.image_names,
                desc='Matching offsets',
                unit='image'):
            gt_buildings = gt_parser(gt_image_files[image_name])
            pred_buildings = pred_parser.objects.get(image_name, [])
            gt_polygons = [
                mask_to_polygon(building['footprint_mask']).buffer(0)
                for building in gt_buildings
            ]
            buildings = self._match_buildings(gt_buildings, pred_buildings,
                                              gt_polygons)
            if buildings is None:
                print(f'Skip this image: {image_name}, because length '
                      'gt_polygons or length pred_polygons is zero')
                continue
            objects[image_name] = buildings
        return objects

    def segmentation(self, mask_types=('roof', 'footprint')):
        results = {}
        for mask_type in mask_types:
            print(f'========== Processing {mask_type} segmentation ==========')
            objects = self.get_confusion_matrix_indexes(mask_type)
            tp = sum(len(item['gt_TP_indexes']) for item in objects.values())
            fn = sum(len(item['gt_FN_indexes']) for item in objects.values())
            fp = sum(len(item['pred_FP_indexes']) for item in objects.values())

            print('Summary:')
            print('TP: ', tp)
            print('FN: ', fn)
            print('FP: ', fp)

            precision = float(tp) / (tp + fp)
            recall = float(tp) / (tp + fn)
            f1_score = 2 * precision * recall / (precision + recall)
            print('Precision: ', precision)
            print('Recall: ', recall)
            print('F1 score: ', f1_score)

            results[mask_type] = {
                'F1_score': f1_score,
                'Precision': precision,
                'Recall': recall,
                'TP': tp,
                'FN': fn,
                'FP': fp,
            }
        return results

    @staticmethod
    def cosine_distance(a, b):
        # Keep all operands one-dimensional.  Using ``keepdims=True`` here
        # turns the denominator into (N, 1), which broadcasts against the
        # (N,) dot product as an unintended (N, N) matrix.
        a_norm = np.linalg.norm(a, axis=1)
        b_norm = np.linalg.norm(b, axis=1)
        similarity = (a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]) / (
            a_norm * b_norm + 1e-8)
        # Guard against tiny floating-point excursions outside [-1, 1].
        return 1.0 - np.clip(similarity, -1.0, 1.0)

    def offset_error_vector(self):
        objects = self.get_confusion_matrix_indexes_json_gt()
        gt_offsets = []
        pred_offsets = []
        for image_name in self.image_names:
            if image_name not in objects:
                continue
            gt_offsets += objects[image_name]['gt_offsets']
            pred_offsets += objects[image_name]['pred_offsets']

        gt_offsets = np.array(gt_offsets)
        pred_offsets = np.array(pred_offsets)
        error_vectors = gt_offsets - pred_offsets
        epe = np.sqrt(error_vectors[..., 0]**2 + error_vectors[..., 1]**2)
        gt_angle = np.arctan2(gt_offsets[..., 1], gt_offsets[..., 0])
        pred_angle = np.arctan2(pred_offsets[..., 1], pred_offsets[..., 0])

        aepe = epe.mean()
        aae = np.abs(gt_angle - pred_angle).mean()
        average_cos_distance = self.cosine_distance(gt_offsets,
                                                    pred_offsets).mean()
        print(f'Offset AEPE: {aepe}, aAE: {aae}, cos distance: ',
              {average_cos_distance})
        return {
            'aEPE': aepe,
            'aAE': aae,
            'cos distance': average_cos_distance,
        }


def print_result_summary(result_dict, offset_result):
    """Print the final metrics in the legacy BONAI report format."""
    print('\n========== Results ==========')
    print('result_dict:  {')
    result_items = list(result_dict.items())
    for index, (name, value) in enumerate(result_items):
        suffix = ',' if index < len(result_items) - 1 else ''
        print(f"    {name!r}: {value}{suffix} ")
    print('}')
    print('Offset EPE:  {')
    print(f"    'aEPE': {offset_result['aEPE']}, ")
    print(f"    'aAE': {offset_result['aAE']},")
    print(f"    cos distance:  {{{offset_result['cos distance']}}}")
    print('}')


def build_paths(result_pkl, city):
    if city == 'shanghai_xian':
        dataset_root = 'data/BONAI'
        csv_root = f'{dataset_root}/csv'
        anno_file = f'{dataset_root}/coco/bonai_shanghai_xian_test.json'
        gt_roof_csv_file = (
            f'{csv_root}/'
            'shanghai_xian_v3_merge_val_roof_crop1024_gt_minarea500.csv')
        gt_footprint_csv_file = (
            f'{csv_root}/'
            'shanghai_xian_v3_merge_val_footprint_crop1024_gt_minarea500.csv')
    elif city == 'hongkong':
        dataset_root = 'data/HongKong'
        csv_root = f'{dataset_root}/csv'
        anno_file = f'{dataset_root}/coco/hongkong_test_footprint.json'
        gt_roof_csv_file = f'{csv_root}/hongkong_roof_gt_minarea500.csv'
        gt_footprint_csv_file = (
            f'{csv_root}/hongkong_footprint_gt_minarea500.csv')
    else:
        raise ValueError(f'Unsupported city: {city}')

    result_pkl = os.path.abspath(result_pkl)
    output_dir = os.path.dirname(result_pkl)
    result_name = os.path.splitext(os.path.basename(result_pkl))[0]
    os.makedirs(output_dir, exist_ok=True)
    return {
        'anno': anno_file,
        'gt_roof': gt_roof_csv_file,
        'gt_footprint': gt_footprint_csv_file,
        'pkl': result_pkl,
        'pred_roof': os.path.join(output_dir, f'{result_name}_roof.csv'),
        'pred_footprint': os.path.join(output_dir,
                                       f'{result_name}_footprint.csv'),
        'summary_txt': os.path.join(output_dir,
                                    f'{result_name}_evaluation.txt'),
    }


def parse_args():
    parser = argparse.ArgumentParser(description='BONAI evaluation')
    parser.add_argument(
        '--result-pkl',
        default='./output/results.pkl',
        help='path to the result pkl file')
    parser.add_argument(
        '--city',
        choices=['shanghai_xian', 'hongkong'],
        default='shanghai_xian',
        help='dataset for evaluation')
    return parser.parse_args()


def main():
    args = parse_args()
    paths = build_paths(args.result_pkl, args.city)

    with open(paths['summary_txt'], 'w') as text_file:
        with redirect_stdout(Tee(sys.stdout, text_file)):
            print(f"========== Evaluating {paths['pkl']} ==========")
            evaluation = Evaluation(
                anno_file=paths['anno'],
                pkl_file=paths['pkl'],
                gt_roof_csv_file=paths['gt_roof'],
                gt_footprint_csv_file=paths['gt_footprint'],
                roof_csv_file=paths['pred_roof'],
                footprint_csv_file=paths['pred_footprint'])

            if not evaluation.dump_result:
                print('All the results of images are empty!')
                return

            segmentation_results = evaluation.segmentation()
            print('========== Processing offset EPE ==========')
            offset_result = evaluation.offset_error_vector()
            result_dict = {
                'Roof F1: ':
                segmentation_results['roof']['F1_score'],
                'Roof Precition: ':
                segmentation_results['roof']['Precision'],
                'Roof Recall: ':
                segmentation_results['roof']['Recall'],
                'Footprint F1: ':
                segmentation_results['footprint']['F1_score'],
                'Footprint Precition: ':
                segmentation_results['footprint']['Precision'],
                'Footprint Recall: ':
                segmentation_results['footprint']['Recall'],
            }
            print_result_summary(result_dict, offset_result)


if __name__ == '__main__':
    main()
