# Cityscapes 七类 COCO 数据集统计与处理报告

> RT-DETR-R18 迁移说明：数据划分、标注统计与指纹继续有效；七类配置与原版数据处理已经接入，完整训练链路尚未验证。历史转换/解码检查记录不等于本次重新执行检查。新训练状态见 [实验计划](../experiments/experiment_plan.md)。

## 1. 数据集定位

Cityscapes 使用官方 fine train/val 划分，分别训练 RT-DETR-R18 基线和最终改进模型；正式对照种子为 3407、3408、3409。官方 test 不参与本地指标。数据划分不随模型改变，本实验为独立训练的适用性验证。

当前冻结版本为 1.0.0，制备日期为 2026-10-12，划分协议为 `official_fine_train_2975_val_500`。划分、标注转换与结构验证结果已经冻结；如需改变划分或标注，只能创建新版本，不能原地覆盖。完整图像解码验证仍未登记。

## 2. 路径与划分

原始目录：

```text
/root/datasets/Cityscapes
```

转换目录：

```text
/root/datasets/Cityscapes/processed/coco_7cls_v1
```

| Split | 图像数 | 七类正框数 | 无七类正目标图像 |
|---|---:|---:|---:|
| train | 2,975 | 52,298 | 10 |
| val | 500 | 10,157 | 8 |
| 合计 | 3,475 | 62,455 | 18 |

数据集保留官方 train/val 划分，两个划分的文件名交集为 0。无七类目标的图像作为背景负样本保留。

## 3. 七类统计

| 类别 | train 图像/框 | val 图像/框 | 总框数 |
|---|---:|---:|---:|
| pedestrian | 2,326 / 17,994 | 402 / 3,419 | 21,413 |
| rider | 1,024 / 1,807 | 254 / 556 | 2,363 |
| car | 2,831 / 27,155 | 478 / 4,667 | 31,822 |
| truck | 363 / 489 | 80 / 93 | 582 |
| bus | 276 / 385 | 75 / 98 | 483 |
| motorcycle | 511 / 739 | 93 / 149 | 888 |
| bicycle | 1,538 / 3,729 | 331 / 1,175 | 4,904 |

类别分布明显不均衡。car 和 pedestrian 占多数，bus、truck、motorcycle 为稀有类。正式结果需要同时报告 COCO mAP 和逐类别 AP，不能只看总体 mAP。

## 4. 类别转换和忽略规则

原始 `person` 映射为 `pedestrian`，其余六类同名保留。train、traffic light、traffic sign、caravan、trailer，以及道路、建筑等非目标语义类不进入正标注。

| 群组类型 | train | val | 合计 | 处理 |
|---|---:|---:|---:|---|
| persongroup | 927 | 142 | 1,069 | pedestrian 忽略区域 |
| ridergroup | 11 | 2 | 13 | rider 忽略区域 |
| cargroup | 1,895 | 160 | 2,055 | car 忽略区域 |
| truckgroup | 1 | 0 | 1 | truck 忽略区域 |
| motorcyclegroup | 9 | 0 | 9 | motorcycle 忽略区域 |
| bicyclegroup | 816 | 233 | 1,049 | bicycle 忽略区域 |

群组标注不作为普通正框，保存在 `metadata/ignored_regions_train.json` 与 `ignored_regions_val.json`。当前 RT-DETR 配置使用 `/root/graduate_auto/derived_annotations/cityscapes` 下的 crowd 增强 JSON，每个群组区域按 `applies_to` 转为对应类别的 `iscrowd=1` 标注；原始 JSON 保持不变。

## 5. 图像和预处理

三个数据集直接继承第一版 `configs/rtdetr/include/dataloader.yml` 的处理流程，不单独重写增强算子：

- 训练：随机颜色扰动（p=0.5）→ 随机向外扩展画布（fill=0）→ 随机 IoU 裁剪（p=0.8）→ 清理无效框（min_size=1）→ 随机水平翻转（默认 p=0.5）→ Resize 到 640×640 → 图像转张量及 float [0,1] → 再次清理无效框 → 框转归一化 cxcywh。
- 模型训练前向：从 `[480,512,544,576,608,640,640,640,672,704,736,768,800]` 随机选择方形边长，对整个 batch 插值；640 出现三次，保留原版采样权重。
- 验证：仅 Resize 到 640×640、转张量和 float [0,1]，无随机增强。编码器与解码器的 `eval_spatial_size` 均为 `[640,640]`。

Resize 为直接拉伸，不保持原始宽高比，也不添加 letterbox 灰边；RandomZoomOut 仍可能在训练时添加黑色背景。沿用原版配方，不额外做 ImageNet mean/std 标准化。

图像与检测框通过 torchvision 的 BoundingBox 类型同步执行扩展、裁剪、翻转和缩放。单独直接 Resize 时，原图宽高为 $W,H$，横坐标乘 $640/W$，纵坐标乘 $640/H$；经过随机裁剪时则使用裁剪后的图像尺寸与框坐标。训练框最终归一化为 cxcywh，模型内部多尺度插值不需要再次修改归一化框。

验证框保持 Resize 后的像素 xyxy；评价器的 GT 来自原始 COCO JSON。原生后处理将预测归一化框转成 xyxy 后乘原图宽高，直接恢复原图坐标；`orig_size` 顺序是 `[宽,高]`。类别 ID 1…K 映射为模型标签 0…K−1，输出再反向映射。不改写原图、原始标注或数据划分。

当前配置：`RT-DETR/rtdetr_pytorch/configs/rtdetr/cityscapes_baseline.yml`。训练 batch=16、验证 batch=16，训练与验证前向均使用 AMP；120 轮上限、学习率里程碑 [84,108]、每 5 轮验证及连续 4 次验证未提升早停属于本项目训练协议。完整训练链路仍需在 `rtdetr-blackwell` 环境验收。

## 6. 完整性与边界处理

- 原始 train 图像/标签：2,975 / 2,975；
- 原始 val 图像/标签：500 / 500；
- 转换后结构验证状态：passed；
- train 中 174 个正类或群组边界框超出原图范围，转换时裁剪到图像边界；
- val 中没有越界框；
- 非正面积边界框不会写入 COCO；
- 图像使用硬链接物化，原始数据未被改写；
- 转换器拒绝覆盖已有输出，通过同级临时目录原子发布；
- 完整图像解码验证尚未登记，执行带 `--verify-image-content` 的验证后再更新冻结状态。

## 7. 转换产物

```text
annotations/instances_train.json
annotations/instances_val.json
images/train/
images/val/
manifests/train.txt
manifests/val.txt
metadata/category_mapping.json
metadata/ignored_regions_train.json
metadata/ignored_regions_val.json
reports/conversion_report.json
```

`scripts/data/build_coco_ignore_annotations.py` 另行生成：

```text
/root/graduate_auto/derived_annotations/cityscapes/instances_train_with_ignore.json
/root/graduate_auto/derived_annotations/cityscapes/instances_val_with_ignore.json
```

## 8. 数据指纹

| 产物 | SHA-256 |
|---|---|
| train COCO | 97f7cbe1f96bb5541f408577b80e9fec80ca14edd1c2e3c59d3f8572d4d6229f |
| val COCO | d0bebe2f6e6b345a3823ca3919714f1ab51a4548d9ebc35ed08dd77371dae3fa |
| train manifest | 14746896a05a5e4a8e17135439365717e5192835fb51e627eff4b6475554a910 |
| val manifest | d1eb4676a7a2ca69830078c44ac175a7674cbd62f0daded67f627c89bc0c951d |
| category mapping | aa5de2f233d54fccb9f1910cb37b4a5019ab01509a5c9b8b0f93b16b3af92df3 |
| train ignore regions | cd61ae158f75b1ad7b0d541307211ea57b3636c5dbd83c7e83598a36cef8e30f |
| val ignore regions | 4601b1802da444cc3a82859d7726e044abc7263ee9d7421e7802bce19e6f750b |
| train crowd 增强 COCO | ec375393e803fc08bff87da22f6ea10e2fe1bea0c789edccb17b5f0747a79bdb |
| val crowd 增强 COCO | 6311f3ff6b5aff67231510a91f765824c9a93ff6f71b7a89389e1d1bf05d4e14 |

## 9. RT-DETR-R18 接入状态

保留七类标注，数据根目录、固定划分、类别、忽略区域路径和产物指纹均已直接记录在本报告。当前配置为 `RT-DETR/rtdetr_pytorch/configs/rtdetr/cityscapes_baseline.yml`，已接入类别映射、原版数据处理和 crowd 增强 COCO 标注。训练中 crowd 随几何增强同步变换，增强后拆为分类别忽略框；它不参与匹配和回归，并按预测框 IoA≥0.5 屏蔽对应类别的未匹配查询 VFL 项。验证 COCO API 保留 crowd。完整训练链路仍待验收，训练入口和要求见 [实验计划](../experiments/experiment_plan.md)。

## FDCP 配置统计

当前协议采用原版增强、640×640 Resize 和随机多尺度。FDCP 统一固定执行 4 次串行最大池化（`pool_depth: 4`），不根据极小目标比例计算池化深度。
