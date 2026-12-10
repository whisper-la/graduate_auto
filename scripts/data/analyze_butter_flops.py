"""按本项目口径统计 Butter 模型参数量与主要计算量。"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/root/graduate_auto/third_party/butter/code")

import torch
from torch.utils.flop_counter import FlopCounterMode
from ultralytics.nn.tasks import DetectionModel

BUTTER_PT = "/root/graduate_auto/third_party/butter/best.pt"


class AuditedFlopCounter(FlopCounterMode):
    def __init__(self):
        super().__init__(display=False)
        self.uncounted = Counter()

    def _count_flops(self, func_packet, out, args, kwargs):
        if func_packet not in self.flop_registry:
            self.uncounted[str(func_packet)] += 1
        return super()._count_flops(func_packet, out, args, kwargs)


def main() -> None:
    ckpt = torch.load(BUTTER_PT, map_location="cpu", weights_only=False)
    cfg = dict(ckpt["model"].yaml)
    cfg["nc"] = 7
    model = DetectionModel(cfg, ch=3, nc=7).eval()
    data = torch.zeros(1, 3, 640, 640)

    counter = AuditedFlopCounter()
    with torch.no_grad(), counter:
        model(data)
    total = counter.get_total_flops()

    result = {
        "model": "Butter-m，Cityscapes 七类，640×640",
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "counted_flops": total,
        "counted_gflops": total / 1e9,
        "torch_version": torch.__version__,
        "convention": "一次乘法加一次加法计2 FLOPs；结果为已覆盖算子的主要计算量，非全部运算",
        "uncounted_ops": dict(sorted(counter.uncounted.items())),
    }
    out = Path("RT-DETR/rtdetr_pytorch/output/butter_complexity")
    out.mkdir(parents=True, exist_ok=True)
    (out / "flops.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
