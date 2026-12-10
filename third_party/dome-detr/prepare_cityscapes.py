"""为官方 Dome-DETR 训练入口转换六类标注和 VisDrone-M 初始权重。"""
import json
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parent
ANNOTATIONS = HERE.parents[1] / 'derived_annotations/cityscapes'
OUTPUT = HERE / 'cityscapes'
# 左列是 Cityscapes 标注 ID，右列是作者转换脚本中的 VisDrone 标签 ID。
CLASSES = [
    (1, 1),   # 行人 → pedestrian
    (3, 4),   # 汽车 → car
    (4, 6),   # 卡车 → truck
    (5, 9),   # 公交车 → bus
    (6, 10),  # 摩托车 → motor
    (7, 3),   # 自行车 → bicycle
]


def main():
    OUTPUT.mkdir(exist_ok=True)
    label_by_id = {category: label for label, (category, _) in enumerate(CLASSES)}
    for split in ('train', 'val'):
        source = ANNOTATIONS / f'instances_{split}_6cls_with_ignore.json'
        data = json.loads(source.read_text())
        for category in data['categories']:
            category['id'] = label_by_id[category['id']]
        for annotation in data['annotations']:
            annotation['category_id'] = label_by_id[annotation['category_id']]
        (OUTPUT / source.name).write_text(json.dumps(data, ensure_ascii=False))

    checkpoint = torch.load(HERE / 'weights/dome-m-visdrone_converted.pth',
                            map_location='cpu', weights_only=True)
    state = checkpoint['ema']['module'] if 'ema' in checkpoint else checkpoint['model']
    rows = [source for _, source in CLASSES]
    for key, tensor in state.items():
        if key.startswith(('decoder.enc_score_head.', 'decoder.dec_score_head.')):
            if tensor.shape[0] != 12:
                raise ValueError(f'VisDrone 分类头的输出维度不符：{key}')
            state[key] = tensor[rows]
    key = 'decoder.denoising_class_embed.weight'
    state[key] = state[key][[*rows, -1]]
    torch.save({'model': state}, OUTPUT / 'dome-m-visdrone_cityscapes-init.pth')


if __name__ == '__main__':
    main()
