import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.flop_counter import FlopCounterMode
from torchvision.transforms.functional import to_tensor

ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = ROOT / "third_party"
IMAGE_DIR = Path("/root/datasets/Cityscapes/processed/coco_7cls_v1/images/val")


def load_yolo(name, checkpoint):
    code = "butter" if name == "local-butter" else name
    sys.path.insert(0, str(THIRD_PARTY / code / "code"))
    os.environ["YOLO_CONFIG_DIR"] = str(Path(sys.prefix) / "share/cityscapes-benchmark" / code)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = (state.get("ema") or state["model"]).float().cuda().eval()
    options = dict(conf_thres=0.001, iou_thres=0.7, max_det=300)
    if name == "yolov9":
        from utils.general import non_max_suppression
    elif name == "yolo26":
        from ultralytics.utils.nms import non_max_suppression

        options["end2end"] = model.end2end
    else:
        from ultralytics.utils.ops import non_max_suppression

    if name == "yolov12":
        from ultralytics.nn.modules.block import AAttn

        for module in model.modules():
            if isinstance(module, AAttn):
                module.fp32_attention = True
    elif name == "yolov13":
        from ultralytics.nn.modules import block

        block.USE_FLASH_ATTN = False
    elif name == "yolov10":
        from ultralytics.utils.ops import v10postprocess, xywh2xyxy

        def forward(image):
            output = model(image)
            detections = output["one2one"] if isinstance(output, dict) else output
            if isinstance(detections, (list, tuple)):
                detections = detections[0]
            if detections.shape[-1] == 6:
                return detections[0, :, :4], detections[0, :, 4], detections[0, :, 5]
            detections = detections.transpose(-1, -2)
            boxes, scores, labels = v10postprocess(detections, 300, detections.shape[-1] - 4)
            return xywh2xyxy(boxes[0]), scores[0], labels[0]

        return model, forward

    def forward(image):
        detections = non_max_suppression(model(image), **options)[0]
        return detections[:, :4], detections[:, 4], detections[:, 5]

    return model, forward


def load_external(name, checkpoint):
    from cityscapes_predict import load_predictor, load_rtdetrv3_cityscapes

    prepare = lambda image: image
    if name in {"rt-detrv3", "rt-detrv3-cityscapes"}:
        if name == "rt-detrv3-cityscapes":
            model, _ = load_rtdetrv3_cityscapes(checkpoint)
        else:
            code = THIRD_PARTY / "rt-detrv3/pytorch-code"
            sys.path.insert(0, str(code / "src"))
            from detrs.cli.infer import build_model, load_config

            config = load_config(str(code / "configs/rtdetrv3/rtdetrv3_r18vd_6x_coco.yml"))
            model = build_model(config, checkpoint, "cuda")
        shape = torch.tensor([[640., 640.]], device="cuda")
        scale = torch.ones_like(shape)

        def forward(image):
            output = model({"image": image, "im_shape": shape, "scale_factor": scale})["bbox"]
            return output[:, 2:6], output[:, 1], output[:, 0]

    elif name in {"rtmdet", "rtmdet-s-cityscapes", "yolo-ms", "co-detr"}:
        if name in {"rtmdet", "rtmdet-s-cityscapes"}:
            # 官方本地检查点包含 MMEngine 训练历史对象。
            os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
        model = load_predictor(name, detector_only=True, checkpoint_path=checkpoint)
        if name == "co-detr":
            shape = (640, 640, 3)
            meta = [dict(img_shape=shape, ori_shape=shape, pad_shape=shape,
                         batch_input_shape=(640, 640), scale_factor=1., flip=False)]
            mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None]
            std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None]
            prepare = lambda image: (image - mean) / std

            def forward(image):
                features = model.extract_feat(image, meta)
                boxes, labels = model.query_head.simple_test_bboxes(features, meta, rescale=False)[0]
                return boxes[:, :4], boxes[:, 4], labels

        else:
            from mmdet.structures import DetDataSample

            sample = DetDataSample(metainfo=dict(
                img_shape=(640, 640), ori_shape=(640, 640), batch_input_shape=(640, 640),
                scale_factor=(1., 1.), pad_param=(0., 0., 0., 0.)))
            preprocessor = model.data_preprocessor

            def prepare(image):
                if not preprocessor._channel_conversion:
                    image = image.flip(1)
                return (image * 255 - preprocessor.mean) / preprocessor.std

            def forward(image):
                output = model.predict(image, [sample], rescale=False)[0].pred_instances
                return output.bboxes, output.scores, output.labels

    elif name in {"fcos", "faster-rcnn"}:
        model = load_predictor(name, detector_only=True, checkpoint_path=checkpoint)
        model.transform.min_size = (640,)
        model.transform.max_size = 640
        prepare = lambda image: model.transform([image[0]])[0]

        def forward(images):
            features = model.backbone(images.tensors)
            if name == "fcos":
                levels = list(features.values())
                counts = [feature.shape[-2] * feature.shape[-1] for feature in levels]
                head = {key: list(value.split(counts, dim=1)) for key, value in model.head(levels).items()}
                anchors = [list(anchor.split(counts)) for anchor in model.anchor_generator(images, levels)]
                output = model.postprocess_detections(head, anchors, images.image_sizes)[0]
            else:
                proposals, _ = model.rpn(images, features)
                detections, _ = model.roi_heads(features, proposals, images.image_sizes)
                output = detections[0]
            return output["boxes"], output["scores"], output["labels"]

    else:
        model, postprocess = load_predictor(name, detector_only=True, checkpoint_path=checkpoint)
        model = model.float().cuda().eval()
        if name == "dino" or name.startswith("deimv2"):
            mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None]
            std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None]
            prepare = lambda image: (image - mean) / std
        sizes = torch.tensor([[640, 640]], device="cuda")
        if name == "dino":
            from mmcv import _ext
            from models.dino.ops.functions import ms_deform_attn_func

            ms_deform_attn_func.MSDA = _ext

            def forward(image):
                output = postprocess(model(image), sizes)[0]
                return output["boxes"], output["scores"], output["labels"]

        else:
            postprocess = postprocess.deploy().cuda().eval()

            def forward(image):
                labels, boxes, scores = postprocess(model(image), sizes)
                return boxes[0], scores[0], labels[0]

    return model, prepare, forward


def load_forward(model_name, name, checkpoint):
    if model_name == "Dome-DETR-M":
        dome = THIRD_PARTY / "dome-detr"
        sys.path[:0] = [str(dome / "code"), str(dome / "deps")]
        from src.core import YAMLConfig

        cfg = YAMLConfig(str(dome / "code/configs/dome/Dome-M-Cityscapes-6cls.yml"))
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
        model = cfg.model
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["ema"]["module"], strict=True)
        model = model.deploy().float().cuda()
        postprocessor = cfg.postprocessor.deploy().cuda()
        sizes = torch.tensor([[640, 640]], device="cuda")

        def forward(image):
            labels, boxes, scores = postprocessor(model(image), sizes)
            return boxes[0], scores[0], labels[0]

        return model, lambda image: image, forward

    if (name.startswith("yolo") and name != "yolo-ms") or name in {"local-butter", "hyper-yolo"}:
        model, forward = load_yolo(name, checkpoint)
        return model, lambda image: image, forward
    return load_external(name, checkpoint)


@torch.inference_mode()
def measure(model_name, name, checkpoint, smoke):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    runtime = Path(sys.prefix) / "share/cityscapes-benchmark"
    sys.path[:0] = [
        str(runtime / dependency)
        for dependency in (("openmmlab-legacy",) if name == "co-detr" else ("openmmlab-albu",))
        + ("openmmlab",)
    ]
    model, prepare, detect = load_forward(model_name, name, checkpoint)
    model.requires_grad_(False)

    def forward(image):
        boxes, scores, labels = detect(image)
        keep = scores > 0.001
        return boxes[keep][:300], scores[keep][:300], labels[keep][:300].long()

    annotation = ROOT / "derived_annotations/cityscapes/instances_val_with_ignore.json"
    images = sorted(json.loads(annotation.read_text())["images"], key=lambda entry: entry["id"])
    inputs = []
    for index in range(16):
        path = IMAGE_DIR / images[index * len(images) // 16]["file_name"]
        with Image.open(path) as source:
            canvas = source.convert("RGB").resize((640, 640), Image.Resampling.BILINEAR)
            inputs.append(prepare(to_tensor(canvas).unsqueeze(0).cuda()))
    parameters = sum(parameter.numel() for parameter in model.parameters())
    with FlopCounterMode(display=False) as counter:
        boxes, scores, labels = forward(inputs[0])
    flops = counter.get_total_flops()
    assert parameters > 0 and flops > 0
    assert 0 < len(boxes) <= 300 and boxes.shape == (len(boxes), 4)
    assert scores.shape == labels.shape == (len(boxes),)
    assert boxes.dtype == scores.dtype == torch.float32 and labels.dtype == torch.int64
    assert all(tensor.is_cuda for tensor in (boxes, scores, labels))
    assert torch.isfinite(boxes).all() and torch.isfinite(scores).all()
    if smoke:
        print(f"{model_name} 单图验证通过，{parameters / 1e6:.2f}M 参数，{flops / 1e9:.2f} GFLOPs")
        return

    for index in range(50):
        forward(inputs[index % len(inputs)])
    latency = []
    for _ in range(3):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for index in range(200):
            forward(inputs[index % len(inputs)])
        torch.cuda.synchronize()
        latency.append((time.perf_counter() - start) * 1000 / 200)
    median = statistics.median(latency)
    print(json.dumps({
        "model": model_name,
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "parameters_M": f"{parameters / 1e6:.2f}",
        "flops_GFLOPs": f"{flops / 1e9:.2f}",
        "flops_method": "PyTorch FlopCounterMode 已注册算子（GPU 输入到检测输出，一次乘加计 2 FLOPs）",
        "fps": f"{1000 / median:.2f}",
        "latency_ms": f"{median:.4f}",
        "round_latency_ms": "/".join(f"{value:.4f}" for value in latency),
        "device": torch.cuda.get_device_name(),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "input_size": "640x640",
        "batch_size": 1,
        "precision": "FP32",
    }, ensure_ascii=False))


def main():
    with (THIRD_PARTY / "reproduction_results.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    models = {row["model"]: row for row in rows if row["num_classes"] == "6"}
    parser = argparse.ArgumentParser(description="统一统计模型参数量、GFLOPs 和 GPU 检测推理延迟")
    parser.add_argument("--smoke", action="store_true", help="仅执行一次 GPU 检测并统计参数量和 GFLOPs")
    parser.add_argument("--model", choices=models, help="只运行指定模型")
    args = parser.parse_args()
    if args.model:
        row = models[args.model]
        name = Path(row["metrics_source"]).parent.name
        checkpoint = ROOT / row["checkpoint"]
        if args.model in {"RT-DETRv4-S + FDCP-P3", "RT-DETRv4-S + FDCP"}:
            name = checkpoint.parent.parent.name
        if name == "rt-detrv3":
            checkpoint = checkpoint.with_name("rtdetrv3_r18vd_6x_coco.pth")
        measure(args.model, name, checkpoint, args.smoke)
        return

    records = {}
    for model_name in models:
        print(f"正在验证 {model_name}" if args.smoke else f"正在测速 {model_name}", flush=True)
        command = [sys.executable, __file__, "--model", model_name]
        if args.smoke:
            command.append("--smoke")
        output = subprocess.check_output(command, text=True)
        if args.smoke:
            print(output.strip())
        else:
            record = json.loads(output.splitlines()[-1])
            print(f"{record['parameters_M']}M 参数，{record['flops_GFLOPs']} GFLOPs，"
                  f"{record['fps']} FPS，{record['latency_ms']} ms", flush=True)
            records[model_name] = record

    if records:
        results = [dict(records[row["model"]], num_classes=row["num_classes"]) for row in rows]
        destination = THIRD_PARTY / "unified_fps.csv"
        staging = destination.with_suffix(".csv.tmp")
        with staging.open("w", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=results[0])
            writer.writeheader()
            writer.writerows(results)
        os.replace(staging, destination)
        print(f"已保存 {destination}")


if __name__ == "__main__":
    main()
