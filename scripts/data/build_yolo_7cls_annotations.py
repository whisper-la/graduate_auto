"""把七类 COCO 标注转换为 YOLO 检测格式。"""

import json
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

SRC = Path("/root/graduate_auto/derived_annotations/cityscapes")
OUT = SRC / "yolo_7cls"
IMAGES_ROOT = Path(
    "/root/datasets/Cityscapes/processed/coco_7cls_v1/images"
)

SPLITS = ("train", "val")


def convert(split: str) -> dict:
    coco = json.loads((SRC / f"instances_{split}_with_ignore.json").read_text())
    images = {img["id"]: img for img in coco["images"]}
    cat_index = {cat["id"]: i for i, cat in enumerate(coco["categories"])}

    anns_by_image = defaultdict(list)
    for ann in coco["annotations"]:
        anns_by_image[ann["image_id"]].append(ann)

    label_dir = OUT / "labels" / split
    label_dir.mkdir(parents=True, exist_ok=True)

    kept = 0
    ignored_crowd = 0
    image_paths = []
    for image_id, img in tqdm(images.items(), desc=f"{split} 转换", unit="img"):
        stem = Path(img["file_name"]).stem
        w, h = img["width"], img["height"]
        lines = []
        for ann in anns_by_image.get(image_id, []):
            if ann.get("iscrowd", 0):
                ignored_crowd += 1
                continue
            cid = ann["category_id"]
            x, y, bw, bh = ann["bbox"]
            cx = (x + bw / 2) / w
            cy = (y + bh / 2) / h
            nw = bw / w
            nh = bh / h
            lines.append(f"{cat_index[cid]} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")
            kept += 1
        (label_dir / f"{stem}.txt").write_text("".join(lines))
        image_paths.append(str(IMAGES_ROOT / split / img["file_name"]))

    (OUT / f"{split}.txt").write_text("\n".join(image_paths) + "\n")
    return {
        "images": len(images),
        "kept_boxes": kept,
        "ignored_crowd": ignored_crowd,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {split: convert(split) for split in SPLITS}
    category_mapping = {
        "source_category_id_to_yolo_class": {
            str(cat_id): index
            for cat_id, index in sorted(
                {
                    cat["id"]: i
                    for i, cat in enumerate(
                        json.loads(
                            (SRC / "instances_train_with_ignore.json").read_text()
                        )["categories"]
                    )
                }.items()
            )
        }
    }
    (OUT / "category_mapping.json").write_text(
        json.dumps(category_mapping, ensure_ascii=False, indent=2) + "\n"
    )
    (OUT / "conversion_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
