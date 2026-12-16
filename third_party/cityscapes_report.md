# Cityscapes 第三方模型核验报告

已归档模型的源码、权重及运行验证状态见下表。其余候选核查了本地归档和公开来源。结果表的 `year` 列沿用文档标注的论文或官方发布年份。FDCP 及其变体的 2026 年为本地实验年份。[资料索引与执行命令](README.md) · [带年份的结果表](reproduction_results.csv)

## 源码与权重

| 方法 | 年份 | 源码 | 权重与验证结论 |
| --- | --- | --- | --- |
| Butter | [2025 · ACM Multimedia](https://doi.org/10.1145/3746027.3754865) | 已归档作者实现 | 作者 Cityscapes 权重 `butter/best.pt` 通过单张推理。本地训练的 Butter-m 最佳权重完成 500 张六类复测。[指标](results/local-butter/metrics.json) |
| Hyper-YOLO-S | [2025 · IEEE TPAMI](https://ieeexplore.ieee.org/document/10818703/) | 已归档作者实现 | COCO 权重 `hyper-yolo/hyper-yolos.pt` 已完成 500 张六类评估。[指标](results/hyper-yolo/metrics.json) |
| YOLOv9-C | [2024 · ECCV](https://doi.org/10.1007/978-3-031-72751-1_1) | 已归档作者实现 | COCO 转换版权重 `yolov9/yolov9-c-converted.pt` 已完成 500 张六类评估。[指标](results/yolov9/metrics.json) |
| YOLOv10-S | [2024 · NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c34ddd05eb089991f06f3c5dc36836e0-Abstract.html) | 已归档作者实现 | COCO 权重 `yolov10/yolov10s.pt` 已完成 500 张六类评估。[指标](results/yolov10/metrics.json) |
| YOLOv12-S v1.0 | [2025 · NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2025/hash/7103444259031cc58051f8c9a4868533-Abstract-Conference.html) | 使用匹配权重的作者 `v1.0` 标签，无独立 FlashAttention 扩展时用 PyTorch SDPA | COCO 权重 `yolov12/yolov12s.pt` 已完成 500 张六类评估。[指标](results/yolov12/metrics.json) |
| YOLO26-M | [2026 · 官方发布](https://docs.ultralytics.com/models/yolo26) | 作者 Ultralytics `v8.4.218` | 官方 COCO 权重已完成 500 张六类评估。[指标](results/yolo26/metrics.json) |
| DEIMv2-S | [2025 · arXiv 首版](https://arxiv.org/abs/2509.20787v1) | 作者 DEIMv2 源码，提交 `f005f50` | COCO 初始化，在 Cityscapes 六类微调 50 轮。第 48 轮 EMA 权重复测 500 张验证图，轮次由保存时间与 TensorBoard 验证记录核对。[指标](results/cityscapes-ft/deimv2-s-cityscapes/metrics.json) |
| DEIMv2-M | [2025 · arXiv 首版](https://arxiv.org/abs/2509.20787v1) | 与 DEIMv2-S 共用作者源码 | COCO 初始化，在 Cityscapes 六类微调 50 轮。第 48 轮 EMA 权重复测 500 张验证图。[指标](results/cityscapes-ft/deimv2-m-cityscapes/metrics.json) |
| DEIMv2-L | [2025 · arXiv 首版](https://arxiv.org/abs/2509.20787v1) | 与 DEIMv2-S 共用作者源码 | `deimv2/l/` 的官方 COCO 权重已完成 500 张六类评估。[指标](results/deimv2-l/metrics.json) |
| RT-DETRv4-L (COCO) | [2026 · ECCV](https://arxiv.org/abs/2510.25257) | 作者源码，提交 `55fefaa`。本地入口显式将位置编码缓存迁移到 CUDA | 官方 COCO 权重已完成 500 张六类评估。[指标](results/rt-detrv4/metrics.json) |
| RT-DETRv4-S | 2026 · ECCV | 与 RT-DETRv4-L 共用作者源码 | 第二批采用 S 版。COCO 初始化，在 Cityscapes 六类微调 50 轮。第 50 轮 EMA 权重复测 500 张验证图。[指标](results/cityscapes-ft/rt-detrv4-s-cityscapes/metrics.json) |
| RT-DETRv4-S + FDCP-P3 | 2026 · 本地实验 | [训练配置](cityscapes-finetune/rt-detrv4-s-fdcp-p3.yml) | 从 v4-S 六类初始权重微调 120 轮，训练 batch=16，输入 640×640。第 118 轮 EMA 验证 mAP50–95 为 40.26%，AP_S 为 10.25%。[训练日志](cityscapes-finetune/output/rt-detrv4-s-fdcp-p3-120ep/seed3407/log.txt#L118) |
| RT-DETRv4-S + FDCP | 2026 · 本地实验 | [训练配置](cityscapes-finetune/rt-detrv4-s-fdcp.yml) | 从同一份初始权重微调 120 轮，训练 batch=8，输入 640×640。第 111 轮 EMA 验证 mAP50–95 为 43.02%，AP_S 为 13.65%。[训练日志](cityscapes-finetune/output/rt-detrv4-s-fdcp-120ep/seed3407/log.txt#L111) |
| RT-DETRv4-M | 2026 · 本地实验 | [训练配置](cityscapes-finetune/rt-detrv4-m.yml) | Cityscapes 六类微调 120 轮，第 113 轮 EMA 验证 mAP50–95 为 45.13%，AP_S 为 8.87%。[训练日志](cityscapes-finetune/output/rt-detrv4-m-120ep/seed3407/log.txt#L113) |
| RT-DETRv4-M + FDCP | 2026 · 本地实验 | [训练配置](cityscapes-finetune/rt-detrv4-m-fdcp.yml) | Cityscapes 六类微调 120 轮，第 109 轮 EMA 验证 mAP50–95 为 45.27%，AP_S 为 14.31%。[训练日志](cityscapes-finetune/output/rt-detrv4-m-fdcp-semantic4-120ep/seed3407/log.txt#L109) |
| RT-DETRv4-L | 2026 · 本地实验 | [训练配置](cityscapes-finetune/rt-detrv4-l.yml) | Cityscapes 六类微调 120 轮，第 116 轮 EMA 验证 mAP50–95 为 46.23%，AP_S 为 10.46%。[训练日志](cityscapes-finetune/output/rt-detrv4-l-120ep/seed3407/log.txt#L116) |
| RT-DETRv4-L + FDCP | 2026 · 服务器训练 | [训练配置](cityscapes-finetune/rt-detrv4-l-fdcp.yml) | Cityscapes 六类微调 120 轮，第 86 轮 EMA 验证 mAP50–95 为 46.70%，AP_S 为 15.67%。[训练日志](cityscapes-finetune/output/rt-detrv4-l-fdcp-server-120ep/seed3407/log.txt#L86) · [实际运行配置](cityscapes-finetune/output/rt-detrv4-l-fdcp-server-120ep/server_training_config.txt) |
| YOLOv13-L | [2025 · arXiv 首版](https://arxiv.org/abs/2506.17733) | 作者发布标签 `yolov13`，提交 `70f23ed`。本地使用矩阵乘法实现的注意力分支 | 官方 COCO 权重已完成 500 张六类评估。[指标](results/yolov13/metrics.json) |
| RT-DETR-R18 | [2024 · CVPR](https://openaccess.thecvf.com/content/CVPR2024/html/Zhao_DETRs_Beat_YOLOs_on_Real-time_Object_Detection_CVPR_2024_paper.html) | 已归档作者实现，评估使用兼容当前 torchvision 的本地原版 R18 配置 | 官方 COCO 权重与本地 Cityscapes 七类 EMA 权重均已完成 500 张六类评估。[COCO 权重指标](results/rt-detr/metrics.json) · [本地训练权重指标](results/local-rt-detr/metrics.json) |
| RT-DETRv3-R18 | 2024 | PaddleDetection | 官方 COCO 权重。[指标](results/rt-detrv3/metrics.json) |
| D-FINE-S | 2025 · ICLR | 作者实现 | COCO 初始化，在 Cityscapes 六类微调 50 轮。第 39 轮 EMA 权重复测 500 张验证图。[指标](results/cityscapes-ft/d-fine-s-cityscapes/metrics.json) |
| D-FINE-M | 2025 · ICLR | 作者实现 | 官方 COCO 权重。[指标](results/d-fine-m/metrics.json) |
| D-FINE-L | 2025 · ICLR | 作者实现 | COCO 初始化，在 Cityscapes 六类微调 50 轮。第 45 轮 EMA 权重复测 500 张验证图。[指标](results/cityscapes-ft/d-fine-l-cityscapes/metrics.json) |
| YOLOv8s | 2023 | Ultralytics | 官方 COCO 权重。[指标](results/yolov8/metrics.json) |
| FCOS R50-FPN | 2019 | Torchvision | Torchvision COCO 权重。[指标](results/fcos/metrics.json) |
| Faster R-CNN R50-FPN | 2015 | Torchvision | Torchvision COCO 权重。[指标](results/faster-rcnn/metrics.json) |
| DINO-R50 5-scale | 2023 · ICLR | 作者实现 | 官方 COCO 权重。[指标](results/dino/metrics.json) |
| RTMDet-S | 2022 | MMDetection | COCO 初始化，在 Cityscapes 六类微调 50 轮。第 50 轮 EMA 权重复测 500 张验证图。[指标](results/cityscapes-ft/rtmdet-s-cityscapes/metrics.json) |
| Co-Deformable-DETR-R50 | 2023 · ICCV | 作者实现 | 官方 COCO 权重的归档镜像。[指标](results/co-detr/metrics.json) |
| YOLO-MS-S | 2025 · TPAMI | 作者实现 | 官方旧版 COCO 权重。[指标](results/yolo-ms/metrics.json) |
| FDCP | 2026 · 本地实验 | 本项目 | Cityscapes 训练权重。[指标](results/fdcp/metrics.json) |
| FDCP+BRHC Local8 | 2026 · 本地实验 | 本项目 | Cityscapes 训练权重。[指标](results/fdcp-brhc-local8/metrics.json) |

## 已排除的方法

以下方法缺少可用的模型实现，不进入当前实验计划。

| 方法 | 年份 | 源码 | 权重与验证结论 |
| --- | --- | --- | --- |
| TriNeXt | 2025 | 未找到可核验的作者实现 | 未找到匹配权重。[论文](https://journals.sagepub.com/doi/10.1177/00368504251395116) |
| FDL-YOLO | 2025 | 未找到可核验的作者实现 | 有公开数据入口，未找到模型权重。[论文](https://link.springer.com/article/10.1007/s11227-025-07398-1) |
| DF-FCOS | 2024 | 未找到可核验的作者实现 | 未找到匹配权重。[论文](https://www.tandfonline.com/doi/10.1080/09540091.2024.2321345) |
| GC-YOLOv9 | 2024 | 未找到可核验的改进模型实现 | 未找到匹配权重。原版 YOLOv9-C 单列。[论文](https://doi.org/10.1016/j.aej.2024.07.004) |
| YOLOv8-DSAF | 2024 | 未找到可核验的作者实现 | 未找到匹配权重。论文公开了数据集入口。[论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11282212/#Sec24) |
| Sensors 改进 YOLOv8 | 2024 | 未找到可核验的作者实现 | 未找到匹配权重。[论文](https://www.mdpi.com/1424-8220/24/18/6116) |
| Efficient Object-Detection NAS for ADAS | 2024 | 未找到可核验的实现或最终模型配置 | 未找到匹配权重。[作者机构页面](https://research.ibm.com/publications/on-efficient-object-detection-nas-for-adas-on-edge-devices) |
| TCF-DETR | 2025 | 作者仓库有训练入口和配置。已核查主分支完整历史，缺少入口导入的 `src/zoo/tcf_detr` 实现 | 本地、作者主分支历史和 README 未找到可用权重。已排除并移除本地源码。[作者仓库](https://github.com/Leihuan42/TCF-DETR) |

## 本地评估口径

- 本地标注中的 500 张验证图像均可定位，共 10,694 个框，其中 537 个为 crowd。脚本保留原 COCO 图像 ID、类别 ID 和 crowd 标注。
- 后续统一评估 pedestrian、car、truck、bus、motorcycle、bicycle 六类。上述 COCO 权重缺少独立的 rider 类。本地七类权重保留原检测头，导出时过滤 rider 预测，按同一类集合计算 COCO AP。
- 分尺度指标 AP_S、AP_M、AP_L 采用 COCOeval 的默认面积范围，分界为 $32^2$ 和 $96^2$ 像素²。按原图标注面积分组，在 IoU 0.50 至 0.95 上取平均，每张图每类最多评估 100 个检测框。[结果表](reproduction_results.csv)
- RT-DETRv4 的 M、L 两档各组取训练日志中整体 AP 最高的轮次。通过 TensorBoard 的验证时间与检查点保存时间核对实际轮次，测速使用各组对应的 EMA 权重，统一在本机 RTX 5070 上进行。[统一测速表](unified_fps.csv)
- Butter 作者权重的原训练划分是否与本地验证集重叠仍待确认。公开 COCO 权重的直接推理结果按跨数据集评估汇报。
