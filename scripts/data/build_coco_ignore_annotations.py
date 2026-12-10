import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from tqdm import tqdm


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description='将忽略区域 sidecar 合并为 COCO crowd 标注')
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--ignore-regions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    coco = json.loads(args.annotations.read_text())
    sidecar = json.loads(args.ignore_regions.read_text())
    if sidecar['coordinate_format'] != 'xywh':
        raise ValueError('忽略区域必须使用 xywh 坐标')

    image_ids = {image['id'] for image in coco['images']}
    category_ids = {category['name']: category['id'] for category in coco['categories']}
    next_id = max((annotation['id'] for annotation in coco['annotations']), default=0) + 1
    source_types = Counter()
    crowd_categories = Counter()
    added = []

    for image in tqdm(sidecar['images'], desc=args.output.stem):
        image_id = image['image_id']
        if image_id not in image_ids:
            raise ValueError(f'忽略区域引用了不存在的 image_id: {image_id}')
        for region in image['regions']:
            x, y, width, height = region['bbox']
            if width <= 0 or height <= 0:
                raise ValueError(f'忽略区域面积非正: image_id={image_id}')
            source_types[region['source_type']] += 1
            for category_name in region['applies_to']:
                if category_name not in category_ids:
                    raise ValueError(f'忽略区域引用了不存在的类别: {category_name}')
                added.append({
                    'id': next_id,
                    'image_id': image_id,
                    'category_id': category_ids[category_name],
                    'bbox': [x, y, width, height],
                    'area': width * height,
                    'iscrowd': 1,
                    'ignore_source': region['source_type'],
                })
                crowd_categories[category_name] += 1
                next_id += 1

    coco['annotations'].extend(added)
    coco['ignore_integration'] = {
        'policy': 'sidecar_applies_to_as_category_specific_coco_crowd_v1',
        'source_annotations': str(args.annotations),
        'source_annotations_sha256': file_sha256(args.annotations),
        'source_ignore_regions': str(args.ignore_regions),
        'source_ignore_regions_sha256': file_sha256(args.ignore_regions),
        'source_region_count': sum(source_types.values()),
        'crowd_annotation_count': len(added),
        'source_type_counts': dict(sorted(source_types.items())),
        'crowd_category_counts': dict(sorted(crowd_categories.items())),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + '.tmp')
    temporary.write_text(json.dumps(coco, ensure_ascii=False, separators=(',', ':')))
    temporary.replace(args.output)
    print(json.dumps({
        'output': str(args.output),
        'crowd_annotations': len(added),
        'sha256': file_sha256(args.output),
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
