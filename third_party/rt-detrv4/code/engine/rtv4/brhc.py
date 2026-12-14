import torch
import torch.nn.functional as F

from .box_ops import box_cxcywh_to_xyxy


def brhc_local8_loss(detail, targets):
    height, width = detail.shape[-2:]
    if min(height, width) < 10:
        return detail.float().sum() * 0

    background = torch.stack([target['brhc_background'] for target in targets]).unsqueeze(1)
    unsafe = F.adaptive_max_pool2d((~background).float(), (height, width)).bool()
    xs = torch.arange(width, device=detail.device)
    ys = torch.arange(height, device=detail.device)
    # 仿射后的 GT 外接框也排除，覆盖旋转框在掩码之外的部分。
    for index, target in enumerate(targets):
        boxes = box_cxcywh_to_xyxy(target['boxes'].float())
        x0, y0, x1, y1 = (boxes * boxes.new_tensor([width, height, width, height])).unbind(1)
        inside_x = (xs >= x0.floor()[:, None]) & (xs < x1.ceil()[:, None])
        inside_y = (ys >= y0.floor()[:, None]) & (ys < y1.ceil()[:, None])
        unsafe[index, 0] |= (inside_y[:, :, None] & inside_x[:, None, :]).any(dim=0)

    unsafe = F.max_pool2d(unsafe.float(), 3, stride=1, padding=1)
    valid = F.max_pool2d(unsafe[:, 0, 1:-1, 1:-1], 8, stride=8) == 0
    batch, row, col = valid.nonzero(as_tuple=True)
    if batch.numel() == 0:
        return detail.float().sum() * 0

    with torch.autocast(device_type=detail.device.type, enabled=False):
        windows = detail[:, :, 1:-1, 1:-1].unfold(2, 8, 8).unfold(3, 8, 8)
        windows = windows.permute(0, 2, 3, 1, 4, 5)[batch, row, col].float()
        centered = windows - windows.mean(dim=(2, 3), keepdim=True)
        residual = centered[:, :, 1:-1, 1:-1] - F.avg_pool2d(centered, 3, stride=1)
        rms = (centered.square().mean(dim=(1, 2, 3)) + 1e-12).sqrt()
        ratios = residual.abs().mean(dim=(1, 2, 3)) / rms
        totals = ratios.new_zeros(detail.shape[0]).scatter_add(0, batch, ratios)
        return (totals / valid.sum(dim=(1, 2)).clamp_min(1)).mean()
