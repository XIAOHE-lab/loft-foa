import ast
import json
import os
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd
from shapely import affinity, wkt
from shapely.geometry import Polygon
from tqdm import tqdm


def mask_to_polygon(mask):
    """Convert a flat ``[x1, y1, ...]`` mask boundary to a polygon."""
    coordinates = list(zip(mask[0::2], mask[1::2]))
    return Polygon([(int(x), int(y)) for x, y in coordinates])


def polygon_to_mask(polygon):
    """Convert a polygon exterior to a flat integer coordinate list."""
    return np.asarray(polygon.exterior.coords, dtype=int)[:-1].ravel().tolist()


def _valid_polygon(polygon):
    return polygon.is_valid and polygon.geom_type in ('Polygon', 'MultiPolygon')


def _load_pickle(path):
    with open(path, 'rb') as stream:
        return pickle.load(stream)


def _flatten_class_results(class_results):
    return [item for class_result in class_results for item in class_result]


def _largest_contour_polygon(segmentation):
    """Decode a COCO RLE mask and return its largest external contour."""
    try:
        import cv2
        from pycocotools import mask as mask_utils
    except ImportError as exc:
        raise ImportError(
            'BONAI result conversion needs opencv-python and pycocotools, '
            'which are also runtime dependencies of MMDetection. bstool is '
            'not required.') from exc

    # pycocotools accepts byte and string compressed RLE counts. Avoid
    # mutating the result object loaded from the pickle file.
    rle = dict(segmentation)
    binary_mask = mask_utils.decode(rle).astype(np.uint8) * 255
    contours_result = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = (contours_result[0] if len(contours_result) == 2
                else contours_result[1])
    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 5:
        return None
    mask = np.asarray(contour).reshape(-1).tolist()
    if len(mask) < 8:
        return None

    polygon = mask_to_polygon(mask)
    if not _valid_polygon(polygon):
        polygon = polygon.buffer(0)
        if polygon.geom_type != 'Polygon' or polygon.is_empty:
            return None
    return polygon


class PredictionParser:
    """Convert MMDetection BONAI pickle output into building dictionaries."""

    def __init__(self,
                 annotation_file,
                 result_file,
                 score_threshold=0.4,
                 min_area=500,
                 offset_model='footprint2roof'):
        self.score_threshold = score_threshold
        self.min_area = min_area
        self.offset_model = offset_model

        results = _load_pickle(result_file) if isinstance(
            result_file, (str, os.PathLike)) else result_file
        with open(annotation_file, encoding='utf-8') as stream:
            images = json.load(stream)['images']
        if len(results) != len(images):
            raise ValueError(
                f'Result/image count mismatch: {len(results)} results for '
                f'{len(images)} annotated images')

        self.objects = {}
        image_results = zip(images, results)
        for image, result in tqdm(
                image_results,
                total=len(images),
                desc='Converting predictions',
                unit='image'):
            image_name = os.path.splitext(
                os.path.basename(image['file_name']))[0]
            self.objects[image_name] = self._convert_result(result)

    def _convert_result(self, result):
        if not isinstance(result, (tuple, list)) or len(result) < 3:
            raise ValueError(
                'Each BONAI result must contain bbox, segmentation, and '
                'offset outputs')

        detections = np.vstack(result[0])
        segmentations = _flatten_class_results(result[1])
        offsets = result[2][0] if isinstance(result[2], tuple) else result[2]
        if len(detections) == 0:
            offsets = []

        if not (len(detections) == len(segmentations) == len(offsets)):
            raise ValueError(
                'Detection, segmentation, and offset counts do not match: '
                f'{len(detections)}, {len(segmentations)}, {len(offsets)}')

        buildings = []
        for detection, segmentation, offset in zip(
                detections, segmentations, offsets):
            score = float(detection[4])
            if score < self.score_threshold:
                continue

            roof_polygon = _largest_contour_polygon(segmentation)
            if roof_polygon is None or roof_polygon.area < self.min_area:
                continue

            offset = np.asarray(offset, dtype=float)
            if self.offset_model == 'footprint2roof':
                x_translation, y_translation = -offset[0], -offset[1]
            elif self.offset_model == 'roof2footprint':
                x_translation, y_translation = offset[0], offset[1]
            else:
                raise ValueError(f'Unsupported offset model: {self.offset_model}')
            footprint_polygon = affinity.translate(
                roof_polygon, xoff=x_translation, yoff=y_translation)

            buildings.append({
                'bbox': detection[:4].tolist(),
                'offset': offset.tolist(),
                'score': score,
                'roof_polygon': roof_polygon,
                'footprint_polygon': footprint_polygon,
            })
        return buildings


def dump_prediction_csvs(objects, roof_csv_file, footprint_csv_file):
    """Write roof and footprint predictions to CSV files."""
    roof_rows = []
    footprint_rows = []
    for image_name, buildings in objects.items():
        for building_id, building in enumerate(buildings):
            common = {
                'ImageId': image_name,
                'BuildingId': building_id,
                'Confidence': building['score'],
                'Offset': building['offset'],
            }
            if building['roof_polygon'] is not None:
                roof_rows.append({
                    **common,
                    'PolygonWKT_Pix': building['roof_polygon'],
                })
            if building['footprint_polygon'] is not None:
                footprint_rows.append({
                    **common,
                    'PolygonWKT_Pix': building['footprint_polygon'],
                })

    if not roof_rows and not footprint_rows:
        return False

    columns = [
        'ImageId', 'BuildingId', 'PolygonWKT_Pix', 'Confidence', 'Offset'
    ]
    pd.DataFrame(roof_rows, columns=columns).to_csv(roof_csv_file, index=False)
    pd.DataFrame(footprint_rows, columns=columns).to_csv(
        footprint_csv_file, index=False)
    return True


class CSVParser:
    """Read a BONAI polygon CSV into objects grouped by image name."""

    def __init__(self, csv_file, min_area=10, check_valid=True):
        frame = pd.read_csv(csv_file)
        self.image_name_list = list(frame.ImageId.unique())
        self.objects = defaultdict(list)

        rows = frame.itertuples(index=False)
        for row in tqdm(
                rows,
                total=len(frame),
                desc=f'Reading {os.path.basename(csv_file)}',
                unit='building'):
            polygon = wkt.loads(row.PolygonWKT_Pix)
            if polygon.area < min_area:
                continue
            if check_valid and not _valid_polygon(polygon):
                polygon = polygon.buffer(0)
                if polygon.geom_type != 'Polygon' or polygon.is_empty:
                    continue

            raw_offset = getattr(row, 'Offset', None)
            if isinstance(raw_offset, str):
                offset = ([0, 0] if raw_offset == '[0 0]'
                          else ast.literal_eval(raw_offset))
            elif raw_offset is None or pd.isna(raw_offset):
                offset = [0, 0]
            else:
                offset = raw_offset
            self.objects[row.ImageId].append({
                'polygon': polygon,
                'mask': polygon_to_mask(polygon),
                'score': row.Confidence,
                'offset': offset,
                'height': getattr(row, 'Height', 0),
            })


class COCOParser:
    """Read just the image/annotation mapping needed by offset evaluation."""

    def __init__(self, annotation_file):
        with open(annotation_file, encoding='utf-8') as stream:
            dataset = json.load(stream)
        images_by_id = {image['id']: image for image in dataset['images']}
        self.anno_info = {
            image['file_name']: []
            for image in dataset['images']
        }
        for annotation in dataset['annotations']:
            image = images_by_id[annotation['image_id']]
            self.anno_info[image['file_name']].append(annotation)

    def __call__(self, image_file):
        return self.anno_info[image_file]
