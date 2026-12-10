import argparse
import json
import os
import sys
from pathlib import Path

import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
WEIGHTS = {
    "butter": "best.pt",
    "local-butter": "code/runs/detect/butter_cityscapes_7cls8/weights/best.pt",
    "hyper-yolo": "hyper-yolos.pt",
    "yolov9": "yolov9-c-converted.pt",
    "yolov10": "yolov10s.pt",
    "yolov12": "yolov12s.pt",
    "yolov13": "yolov13l.pt",
    "yolo26": "yolo26m.pt",
    "yolov8": "yolov8s.pt",
    "d-fine-s": "dfine_s_coco.pth",
    "d-fine-m": "dfine_m_coco.pth",
    "d-fine-m-cityscapes": "cityscapes-finetune/output/d-fine-m/seed3407/best_stg2.pth",
    "d-fine-s-cityscapes": "cityscapes-finetune/output/d-fine-s/seed3407/best_stg1.pth",
    "d-fine-l-cityscapes": "cityscapes-finetune/output/d-fine-l/seed3407/best_stg1.pth",
    "d-fine-l": "dfine_l_coco.pth",
    "fcos": "fcos_resnet50_fpn_coco-99b0c9b7.pth",
    "faster-rcnn": "fasterrcnn_resnet50_fpn_coco-258fb6c6.pth",
    "dino": "checkpoint0011_5scale.pth",
    "rtmdet": "rtmdet_s_8xb32-300e_coco_20220905_161602-387a891e.pth",
    "rtmdet-s-cityscapes": "cityscapes-finetune/output/rtmdet-s/seed3407/best_coco_bbox_mAP_epoch_50.pth",
    "yolo-ms": "yoloms-s-coco-previous.pth",
    "co-detr": "co_deformable_detr_r50_1x_coco.pth",
    "rt-detrv3": "rtdetrv3_r18vd_6x.pdparams",
    "rt-detrv3-cityscapes": "cityscapes-finetune/output/rt-detrv3-r18/seed3407/epoch_40.pth",
    "deimv2": "model.safetensors",
    "deimv2-m": "m/model.safetensors",
    "deimv2-l": "l/model.safetensors",
    "deimv2-s-cityscapes": "cityscapes-finetune/output/deimv2-s/seed3407/best_stg2.pth",
    "deimv2-m-cityscapes": "cityscapes-finetune/output/deimv2-m/seed3407/best_stg2.pth",
    "rt-detrv4": "RTv4-L-hgnet.pth",
    "rt-detrv4-s-cityscapes": "cityscapes-finetune/output/rt-detrv4-s/seed3407/best_stg2.pth",
    "rt-detrv4-s-fdcp-p3-120ep": "cityscapes-finetune/output/rt-detrv4-s-fdcp-p3-120ep/seed3407/best_stg2.pth",
    "rt-detrv4-s-fdcp-120ep": "cityscapes-finetune/output/rt-detrv4-s-fdcp-120ep/seed3407/best_stg2.pth",
}
SIX_CLASSES = [1, 3, 4, 5, 6, 7]
COCO_IDS = {1: 1, 2: 7, 3: 3, 4: 6, 6: 5, 8: 4}
COCO_NAMES = {"person": 1, "bicycle": 7, "car": 3, "motorcycle": 6, "bus": 5, "truck": 4}


def load_deimv2(weight):
    from safetensors.torch import load_file
    from engine.backbone import DINOv3STAs
    from engine.deim import DEIMTransformer, HybridEncoder
    from engine.deim.postprocessor import PostProcessor

    config = json.loads(weight.with_name("config.json").read_text())
    model = torch.nn.Sequential()
    model.add_module("backbone", DINOv3STAs(**config["DINOv3STAs"]))
    model.add_module("encoder", HybridEncoder(**config["HybridEncoder"]))
    model.add_module("decoder", DEIMTransformer(**config["DEIMTransformer"]))
    state = load_file(str(weight))
    # 官方权重省略了由模型配置生成的两个固定回归系数。
    state.setdefault("decoder.up", model.decoder.up.detach())
    state.setdefault("decoder.reg_scale", model.decoder.reg_scale.detach())
    model.load_state_dict(state)
    return model, PostProcessor(**config["PostProcessor"])


def load_rtdetrv4(config, weight):
    from engine.core import YAMLConfig

    cfg = YAMLConfig(str(config))
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
    model = cfg.model
    model.load_state_dict(checkpoint["ema"]["module"] if "ema" in checkpoint else checkpoint["model"])
    # 作者实现将位置编码缓存为普通张量，模块迁移设备时需单独移动。
    for index in getattr(model.encoder, "use_encoder_idx", ()):
        name = f"pos_embed{index}"
        setattr(model.encoder, name, getattr(model.encoder, name).cuda())
    return model, cfg.postprocessor


def load_rtdetrv3_cityscapes(checkpoint):
    code = ROOT / "rt-detrv3/pytorch-code"
    sys.path.insert(0, str(code / "src"))
    from detrs.cli.infer import build_model, load_config

    cfg = load_config(str(code / "configs/rtdetrv3/rtdetrv3_r18vd_cityscapes_6cls.yml"))
    return build_model(cfg, checkpoint, "cuda", use_ema=True), cfg


def load_predictor(name, *, detector_only=False, checkpoint_path=None):
    code = ROOT / name / "code"
    weight = checkpoint_path or ROOT / name / WEIGHTS[name]
    if name == "rt-detrv3-cityscapes":
        model, cfg = load_rtdetrv3_cityscapes(checkpoint_path or ROOT / WEIGHTS[name])
        from detrs.cli.infer import create_preprocessors, prepare_image_batch

        device = torch.device("cuda")
        sample_transform, batch_transform = create_preprocessors(cfg)

        def predict(path):
            batch = prepare_image_batch([path], [0], sample_transform, batch_transform, device)
            output = model(batch)["bbox"]
            return output[:, 2:].tolist(), output[:, 1].tolist(), output[:, 0].tolist()

        return predict, dict(enumerate(SIX_CLASSES))
    if name == "rt-detrv3":
        sys.path.insert(0, str(code))
        import paddle
        from ppdet.core.workspace import create, load_config
        from ppdet.data.reader import Compose
        from ppdet.data.source.category import get_categories
        from ppdet.utils.checkpoint import load_weight

        paddle.set_device("gpu:0")
        cfg = load_config(str(code / "configs/rtdetrv3/rtdetrv3_r18vd_6x_coco.yml"))
        model = create(cfg.architecture)
        load_weight(model, str(weight))
        model.eval()
        transform = Compose(cfg.TestReader["sample_transforms"])
        categories, _ = get_categories("COCO")

        @paddle.no_grad()
        def predict(path):
            sample = transform({"im_file": str(path)})
            inputs = {key: paddle.to_tensor(sample[key][None]) for key in ("image", "im_shape", "scale_factor")}
            output = model(inputs)["bbox"].numpy()
            return output[:, 2:].tolist(), output[:, 1].tolist(), output[:, 0].tolist()

        return predict, {index: COCO_IDS[category] for index, category in categories.items() if category in COCO_IDS}
    if name in {"rtmdet", "rtmdet-s-cityscapes", "yolo-ms", "co-detr"}:
        if name == "co-detr":
            sys.path.insert(0, str(code))
            config = code / "projects/configs/co_deformable_detr/co_deformable_detr_r50_1x_coco.py"
        else:
            sys.path.insert(0, str(ROOT / "rtmdet/code"))
            if name == "rtmdet":
                config = code / "configs/rtmdet/rtmdet_s_8xb32-300e_coco.py"
            elif name == "rtmdet-s-cityscapes":
                runtime = Path(sys.prefix) / "share/cityscapes-benchmark"
                sys.path[:0] = [str(runtime / "openmmlab-albu"), str(runtime / "openmmlab")]
                from mmengine.config import Config

                config = Config.fromfile(str(ROOT / "cityscapes-finetune/rtmdet-s.py"))
                dataset = config.test_dataloader.dataset
                dataset.pipeline = [op for op in dataset.pipeline if op.type != "LoadAnnotations"]
                weight = checkpoint_path or ROOT / WEIGHTS[name]
                # 本地 MMEngine 检查点包含训练历史对象。
                os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
            else:
                code = code / "mmyolo"
                sys.path.insert(0, str(code))
                import yoloms

                config = code / "configs/yoloms_previous/yoloms-s_syncbn_fast_8xb32-300e_coco_previous.py"
        from mmdet.apis import inference_detector, init_detector

        if name == "co-detr":
            import projects.models

        if isinstance(config, Path):
            config = str(config)
        model = init_detector(config, str(weight), device="cuda:0")
        if detector_only:
            return model
        if name == "co-detr":
            classes = model.CLASSES
        else:
            classes = model.dataset_meta["classes"]

        def predict(path):
            output = inference_detector(model, str(path))
            if name == "co-detr":
                boxes = [box for category in output for box in category.tolist()]
                labels = [index for index, category in enumerate(output) for _ in category]
                return [box[:4] for box in boxes], [box[4] for box in boxes], labels
            outputs = output.pred_instances
            return outputs.bboxes.tolist(), outputs.scores.tolist(), outputs.labels.tolist()

        category_ids = COCO_NAMES | {"pedestrian": 1} if name == "rtmdet-s-cityscapes" else COCO_NAMES
        return predict, {index: category_ids[label] for index, label in enumerate(classes) if label in category_ids}
    if name == "dino":
        sys.path.insert(0, str(code))
        from PIL import Image
        from torchvision.transforms import Compose, Normalize, ToTensor
        from datasets.transforms import RandomResize
        from models.dino import build_dino
        from util.slconfig import SLConfig

        cfg = SLConfig.fromfile(str(code / "config/DINO/DINO_5scale.py"))
        cfg.device = "cuda"
        model, _, postprocess = build_dino(cfg)
        checkpoint = torch.load(weight, map_location="cpu", weights_only=False, mmap=True)
        model.load_state_dict(checkpoint["model"])
        model = model.cuda().eval()
        if detector_only:
            return model, postprocess["bbox"]
        resize = RandomResize([800], max_size=1333)
        normalize = Compose([ToTensor(), Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

        def predict(path):
            with Image.open(path) as source:
                image = source.convert("RGB")
            tensor = normalize(resize(image, None)[0]).cuda()
            sizes = torch.tensor([[image.height, image.width]], device="cuda")
            output = postprocess["bbox"](model(tensor[None]), sizes)[0]
            return output["boxes"].tolist(), output["scores"].tolist(), output["labels"].tolist()

        return predict, COCO_IDS
    if name in {"fcos", "faster-rcnn"}:
        from PIL import Image
        from torchvision.models.detection import fcos_resnet50_fpn, fasterrcnn_resnet50_fpn
        from torchvision.transforms.functional import to_tensor

        if name == "fcos":
            model = fcos_resnet50_fpn(weights_backbone=None, score_thresh=0.001, detections_per_img=300)
        else:
            model = fasterrcnn_resnet50_fpn(weights_backbone=None, box_score_thresh=0.001,
                                            box_detections_per_img=300)
        weight = checkpoint_path or ROOT / "torchvision" / WEIGHTS[name]
        model.load_state_dict(torch.load(weight, weights_only=True))
        model = model.cuda().eval()

        if detector_only:
            return model

        def predict(path):
            with Image.open(path) as source:
                tensor = to_tensor(source.convert("RGB")).cuda()
            output = model([tensor])[0]
            return output["boxes"].tolist(), output["scores"].tolist(), output["labels"].tolist()

        return predict, COCO_IDS
    if name == "local-butter":
        code = ROOT / "butter" / "code"
        weight = ROOT / "butter" / WEIGHTS[name]
    deimv2_cityscapes = name in {"deimv2-s-cityscapes", "deimv2-m-cityscapes"}
    deimv2 = deimv2_cityscapes or name in {"deimv2", "deimv2-m", "deimv2-l"}
    if deimv2:
        code = ROOT / "deimv2" / "code"
        weight = checkpoint_path or (ROOT if deimv2_cityscapes else ROOT / "deimv2") / WEIGHTS[name]
    rtdetrv4_cityscapes = name.startswith("rt-detrv4-s-")
    rtdetrv4 = rtdetrv4_cityscapes or name == "rt-detrv4"
    if rtdetrv4_cityscapes:
        code = ROOT / "rt-detrv4/code"
        weight = checkpoint_path or ROOT / WEIGHTS[name]
    dfine_name = name.removesuffix("-cityscapes")
    dfine = dfine_name in {"d-fine-s", "d-fine-m", "d-fine-l"}
    dfine_cityscapes = dfine and name != dfine_name
    if dfine:
        code = ROOT / "d-fine" / "code"
        weight = checkpoint_path or (ROOT if dfine_cityscapes else ROOT / "d-fine") / WEIGHTS[name]
    if deimv2 or dfine or rtdetrv4:
        sys.path.insert(0, str(code))

        from PIL import Image
        from torchvision.transforms import Compose, Normalize, Resize, ToTensor

        transforms = [Resize((640, 640)), ToTensor()]
        if deimv2 or rtdetrv4:
            from engine.data.dataset import mscoco_label2category

            if deimv2:
                if deimv2_cityscapes:
                    from engine.core import YAMLConfig

                    cfg = YAMLConfig(str(ROOT / f"cityscapes-finetune/{name.removesuffix('-cityscapes')}.yml"))
                    model, postprocess = cfg.model, cfg.postprocessor
                    checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
                    model.load_state_dict(checkpoint["ema"]["module"])
                else:
                    model, postprocess = load_deimv2(weight)
                transforms.append(Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
            else:
                rtdetrv4_config = name.removesuffix("-cityscapes").removesuffix("-120ep")
                config_path = (ROOT / f"cityscapes-finetune/{rtdetrv4_config}.yml" if rtdetrv4_cityscapes
                               else code / "configs/rtv4/rtv4_hgnetv2_l_coco.yml")
                model, postprocess = load_rtdetrv4(config_path, weight)
                if not detector_only:
                    model = model.deploy()
        elif dfine:
            from src.core import YAMLConfig
            from src.data.dataset import mscoco_label2category

            config_path = (ROOT / f"cityscapes-finetune/{dfine_name}.yml" if dfine_cityscapes
                           else code / f"configs/dfine/dfine_hgnetv2_{name[-1]}_coco.yml")
            cfg = YAMLConfig(str(config_path))
            cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
            checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
            model = cfg.model
            model.load_state_dict(checkpoint["ema"]["module"] if "ema" in checkpoint else checkpoint["model"])
            if not detector_only:
                model = model.deploy()
            postprocess = cfg.postprocessor
        if detector_only:
            return model, postprocess
        if dfine_cityscapes or deimv2_cityscapes or rtdetrv4_cityscapes:
            mapping = dict(enumerate(SIX_CLASSES))
        else:
            mapping = {index: COCO_IDS[category] for index, category in mscoco_label2category.items()
                       if category in COCO_IDS}
        model = model.cuda().eval()
        postprocess = postprocess.deploy().cuda().eval()
        transform = Compose(transforms)

        def predict(path):
            with Image.open(path) as source:
                image = source.convert("RGB")
            sizes = torch.tensor([image.size], device="cuda")
            labels, boxes, scores = postprocess(model(transform(image)[None].cuda()), sizes)
            return boxes[0].tolist(), scores[0].tolist(), labels[0].tolist()

        return predict, mapping

    sys.path.insert(0, str(code))
    if name == "yolov9":
        import cv2
        from models.common import DetectMultiBackend
        from utils.augmentations import letterbox
        from utils.general import non_max_suppression, scale_boxes

        model = DetectMultiBackend(str(weight), device=torch.device("cuda:0"))

        def predict(path):
            image = cv2.imread(str(path))
            padded = letterbox(image, 640, auto=True, stride=model.stride)[0]
            tensor = torch.from_numpy(padded[:, :, ::-1].transpose(2, 0, 1).copy()).cuda().float()[None] / 255
            result = non_max_suppression(model(tensor), conf_thres=0.001, iou_thres=0.7, max_det=300)[0]
            scale_boxes(tensor.shape[2:], result[:, :4], image.shape)
            return result[:, :4].tolist(), result[:, 4].tolist(), result[:, 5].tolist()

    else:
        if name == "yolov10":
            from ultralytics import YOLOv10 as YOLO
        else:
            from ultralytics import YOLO

        model = YOLO(str(weight), task="detect")

        def predict(path):
            result = model.predict(str(path), imgsz=640, conf=0.001, iou=0.7,
                                   max_det=300, device=0, verbose=False)[0]
            return result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()

    ids = {"person": 1, "pedestrian": 1, "rider": 2, "car": 3, "truck": 4,
           "bus": 5, "motorcycle": 6, "bicycle": 7}
    labels = model.names.items() if isinstance(model.names, dict) else enumerate(model.names)
    mapping = {index: ids[label] for index, label in labels if label in ids}
    return predict, mapping


def evaluate_predictions(coco, predictions):
    if not predictions:
        raise RuntimeError("全部图像均无有效检测框，请检查权重和类别映射")
    evaluator = COCOeval(coco, coco.loadRes(predictions), "bbox")
    evaluator.params.catIds = SIX_CLASSES
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    precision = evaluator.eval["precision"]
    per_class = {}
    for index, category in enumerate(evaluator.params.catIds):
        values = precision[:, :, index, 0, -1]
        valid = values[values >= 0]
        per_class[coco.cats[category]["name"]] = float(valid.mean()) if valid.size else None
    return {"6": dict(
        zip(("AP", "AP50", "AP75", "AP_S", "AP_M", "AP_L"), map(float, evaluator.stats[:6]), strict=True),
        per_class_AP=per_class,
    )}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=WEIGHTS)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--images", type=Path, default=Path(
        "/root/datasets/Cityscapes/processed/coco_7cls_v1/images/val"))
    parser.add_argument("--limit", type=int, choices=[1])
    args = parser.parse_args()
    if args.checkpoint and args.output_dir is None:
        parser.error("--checkpoint 需要同时指定 --output-dir")
    annotation = ROOT.parent / "derived_annotations/cityscapes/instances_val_with_ignore.json"
    coco = COCO(str(annotation))
    images = list(coco.imgs.values())
    if args.limit:
        images = [next(image for image in images if any(
            not item.get("iscrowd", 0) for item in coco.imgToAnns[image["id"]]))]

    predict, mapping = load_predictor(args.model, checkpoint_path=args.checkpoint)
    if not set(SIX_CLASSES).issubset(mapping.values()):
        raise ValueError(f"类别映射与评估协议不一致：{mapping}")
    predictions = []
    for image in tqdm(images, desc=args.model):
        boxes, scores, labels = predict(args.images / image["file_name"])
        for (x1, y1, x2, y2), score, label in zip(boxes, scores, labels, strict=True):
            category = mapping.get(int(label))
            if category not in SIX_CLASSES:
                continue
            x1, x2 = (min(max(x, 0), image["width"]) for x in (x1, x2))
            y1, y2 = (min(max(y, 0), image["height"]) for y in (y1, y2))
            if x2 > x1 and y2 > y1:
                predictions.append(dict(image_id=image["id"], category_id=category,
                                        bbox=[x1, y1, x2 - x1, y2 - y1], score=score))

    output = args.output_dir or ROOT / "results" / args.model
    output.mkdir(parents=True, exist_ok=True)
    filename = "smoke.json" if args.limit else "predictions.json"
    (output / filename).write_text(json.dumps(predictions))
    print(f"处理 {len(images)} 张图像，导出 {len(predictions)} 个检测框：{output / filename}")
    if args.limit:
        return

    metrics = evaluate_predictions(coco, predictions)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=4))


if __name__ == "__main__":
    main()
