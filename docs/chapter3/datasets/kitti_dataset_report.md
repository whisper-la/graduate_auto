# KITTI 三类 COCO 数据集统计与处理报告

> RT-DETR-R18 迁移说明：数据划分、标注统计与指纹继续有效；三类配置与原版数据处理已经接入，完整训练链路尚未验证。历史转换/解码检查记录不等于本次重新执行检查。新训练状态见 [实验计划](../experiments/experiment_plan.md)。

## 1. 数据集定位

KITTI 是第三章独立道路域数据。BDD100K-10K 承担主实验和消融，KITTI 与 Cityscapes 分别训练 RT-DETR-R18 基线和最终改进模型，正式对照种子为 3407、3408、3409。该实验验证跨数据集适用性，不是直接跨域零样本测试。

本报告与 bdd100k_dataset_report.md 对称，记录数据来源、固定划分、类别、转换规则、统计、完整性检查和使用边界。当前 COCO 转换、结构完整性验证和 7,481 张图像完整解码验证均已通过，实际产物哈希已回填，数据集状态为 frozen。

当前冻结版本为 0.1.0，制备日期为 2026-10-07，划分协议为 `OpenPCDet_common_3712_train_3769_val`。划分、标注转换与结构验证结果均已冻结；如需改变划分或标注，只能创建新版本，不能原地覆盖。

## 2. 路径与划分

原始目录：

    /root/datasets/graduate_detection/kitti/raw

转换输出目录：

    /root/datasets/graduate_detection/kitti/processed/coco_3cls_v1

采用 OpenPCDet ImageSets 的常用划分：

| Split | 图像数 | 正类框数 | 无三类正目标图像 |
|---|---:|---:|---:|
| train | 3,712 | 17,298 | 0 |
| val | 3,769 | 17,558 | 0 |
| 合计 | 7,481 | 34,856 | 0 |

train 与 val 交集为 0，全集覆盖 7,481 张公开带标签图像。官方 testing 的 7,518 张图像无公开标签，不参与本地指标。

## 3. 三类统计

| Split | Car 图像/框 | Pedestrian 图像/框 | Cyclist 图像/框 |
|---|---:|---:|---:|
| train | 3,260 / 14,357 | 955 / 2,207 | 514 / 734 |
| val | 3,424 / 14,385 | 824 / 2,280 | 627 / 893 |
| 合计 | 6,684 / 28,742 | 1,779 / 4,487 | 1,141 / 1,627 |

Cyclist 数量明显少于 Car，后续分析必须报告分类别 AP，不能只报告总体 mAP。

## 4. 忽略与排除对象

| 类型 | train | val | 合计 | 处理 |
|---|---:|---:|---:|---|
| DontCare | 5,399 | 5,896 | 11,295 | 三类通用忽略区域 |
| Van | 1,297 | 1,617 | 2,914 | Car 相邻忽略类 |
| Person_sitting | 56 | 166 | 222 | Pedestrian 相邻忽略类 |
| Truck | 488 | 606 | 1,094 | 不进入三类正标注 |
| Tram | 224 | 287 | 511 | 不进入三类正标注 |
| Misc | 337 | 636 | 973 | 不进入三类正标注 |

源 COCO JSON 只写入 Car、Pedestrian、Cyclist 正标注，忽略区域保存在 `metadata/ignored_regions_train.json` 和 `ignored_regions_val.json`，原始 KITTI TXT 保持不变。当前 RT-DETR 配置使用 `/root/graduate_auto/derived_annotations/kitti` 下的 crowd 增强 JSON：DontCare 分别展开为三个类别的 crowd，Van 映射为 Car crowd，Person_sitting 映射为 Pedestrian crowd。

## 5. 难度统计

| 类别 | Split | Easy | Moderate | Hard | Outside hard |
|---|---|---:|---:|---:|---:|
| Car | train | 3,064 | 4,770 | 2,919 | 3,604 |
| Car | val | 2,907 | 4,969 | 3,087 | 3,422 |
| Pedestrian | train | 1,176 | 654 | 274 | 103 |
| Pedestrian | val | 1,134 | 605 | 433 | 108 |
| Cyclist | train | 373 | 181 | 40 | 140 |
| Cyclist | val | 281 | 263 | 56 | 293 |

难度字段按 KITTI 的目标高度、遮挡和截断阈值计算并保存在每个 COCO annotation 的 kitti 元数据中。

## 6. 原始数据完整性

- training 图像：7,481。
- training 标签：7,481。
- 缺失标签：0。
- 孤立标签：0。
- 原始标注对象：51,865。
- 格式错误：0。
- 非法或越界边界框：0。
- 标签 ZIP SHA-256：4efc76220d867e1c31bb980bbf8cbc02599f02a9cb4350effa98dbb04aaed880。
- 图像 ZIP SHA-256：尚未登记。

图像尺寸共有 1224×370、1238×374、1241×376 和 1242×375 四种，不预先改写原图。

### 6.1 正式输入尺寸

三个数据集直接继承第一版 `configs/rtdetr/include/dataloader.yml` 的处理流程，不单独重写增强算子：

- 训练：随机颜色扰动（p=0.5）→ 随机向外扩展画布（fill=0）→ 随机 IoU 裁剪（p=0.8）→ 清理无效框（min_size=1）→ 随机水平翻转（默认 p=0.5）→ Resize 到 640×640 → 图像转张量及 float [0,1] → 再次清理无效框 → 框转归一化 cxcywh。
- 模型训练前向：从 `[480,512,544,576,608,640,640,640,672,704,736,768,800]` 随机选择方形边长，对整个 batch 插值；640 出现三次，保留原版采样权重。
- 验证：仅 Resize 到 640×640、转张量和 float [0,1]，无随机增强。编码器与解码器的 `eval_spatial_size` 均为 `[640,640]`。

Resize 为直接拉伸，不保持原始宽高比，也不添加 letterbox 灰边；RandomZoomOut 仍可能在训练时添加黑色背景。沿用原版配方，不额外做 ImageNet mean/std 标准化。

图像与检测框通过 torchvision 的 BoundingBox 类型同步执行扩展、裁剪、翻转和缩放。单独直接 Resize 时，原图宽高为 $W,H$，横坐标乘 $640/W$，纵坐标乘 $640/H$；经过随机裁剪时则使用裁剪后的图像尺寸与框坐标。训练框最终归一化为 cxcywh，模型内部多尺度插值不需要再次修改归一化框。

验证框保持 Resize 后的像素 xyxy；评价器的 GT 来自原始 COCO JSON。原生后处理将预测归一化框转成 xyxy 后乘原图宽高，直接恢复原图坐标；`orig_size` 顺序是 `[宽,高]`。类别 ID 1…K 映射为模型标签 0…K−1，输出再反向映射。不改写原图、原始标注或数据划分。

当前配置：`RT-DETR/rtdetr_pytorch/configs/rtdetr/kitti_baseline.yml`。训练 batch=16、验证 batch=16，训练与验证前向均使用 AMP；120 轮上限、学习率里程碑 [84,108]、每 5 轮验证及连续 4 次验证未提升早停属于本项目训练协议。完整训练链路仍需在 `rtdetr-blackwell` 环境验收。

## 7. 转换产物

运行 convert_kitti_to_coco.py 后生成：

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

图像默认使用硬链接。转换器拒绝覆盖已有输出目录，并在同级临时目录完成全部写入后原子发布。

`scripts/data/build_coco_ignore_annotations.py` 在不改写上述产物的前提下生成：

```text
/root/graduate_auto/derived_annotations/kitti/instances_train_with_ignore.json
/root/graduate_auto/derived_annotations/kitti/instances_val_with_ignore.json
```

## 8. 使用与评价边界

数据根目录、固定划分、类别、忽略区域路径和产物指纹均已直接记录在本报告。当前 RT-DETR 三类训练配置为 `RT-DETR/rtdetr_pytorch/configs/rtdetr/kitti_baseline.yml`。

派生标注把 sidecar 按 `applies_to` 转为分类别 `iscrowd=1`。训练加载器让 crowd 与正框同步经过裁剪、翻转和缩放，再将其拆为忽略框，因此 crowd 不进入匈牙利匹配、L1 或 GIoU；对未匹配查询，预测框自身面积至少 50% 落入对应类别忽略区时，该类别的 VFL 项被屏蔽。验证 COCO API 保留 crowd，使匹配这些区域的检测不计作普通误检。该处理不等同于 KITTI 官方难度与 AP_R40 协议。

训练与最佳权重选择采用 COCO AP50–95，另报分类别 AP。KITTI AP_R40 若报告，需适配并验证独立评价链路、难度过滤和忽略规则；不得将 COCO AP 或本地 val 成绩称为官方 KITTI AP_R40 或隐藏 test 成绩。

## 9. 当前状态

已完成：

- 原始图像与标签配对审计；
- 51,865 个标注解析与边界检查；
- 3,712/3,769 划分获取、来源登记、互斥和全集检查；
- KITTI→COCO 转换脚本与完整转换；
- COCO 结构、数量、类别、边界框和产物哈希验证；
- 7,481 张图像完整解码验证；
- 合成转换测试。

实际产物 SHA-256：

| 产物 | SHA-256 |
|---|---|
| train COCO | 6ac7c841302af525cb12735eaceef5d1d3cb56f1bf9621020e0e5a3a579b707e |
| val COCO | 8041d37f934d686095e5fa6c963f7446babee4cf1ac76c0153c22068a33f0a89 |
| train manifest | 6431936be3e52f72b56e2c4d5a2117344a3c0b9b55ed5fc172fe967972f6bf50 |
| val manifest | 6c8e2e48884e5f8b9cda8a4a1e0e755f5c4e3999c2a2b2dbdf848565847a55e6 |
| category mapping | 0e7530c604110bdeba3ccf9fc3f4e5fcaa04d17cef2dbd4aa6cead08dc45a17e |
| train ignore regions | 315dfdbd459091cc8c3c9bd5ab76590568b9e83b86c9e4527148ca495c0e0d05 |
| val ignore regions | dc7f7f2e5065df309ce9b4d0b615d1b84a7bd700988d97415e425445aaa69206 |
| train crowd 增强 COCO | 6839ee0d277a3f8ea9d2b42d51f9bc3854f21f6876a69f9482978e0d36f1b9eb |
| val crowd 增强 COCO | 5fd4030193bc976cb34db505ee854147b140c46f3ea4d2632496de19b227b3fb |

历史数据制备报告登记了全量解码验证和 frozen 状态；本次接入未重跑该流程。已添加 `kitti_baseline.yml`，接入三类映射、原版数据处理和 crowd 增强 COCO 评价；完整训练链路与 KITTI AP_R40 仍待验收。

## FDCP 配置统计

当前协议采用原版增强、640×640 Resize 和随机多尺度。FDCP 统一固定执行 4 次串行最大池化（`pool_depth: 4`），不根据极小目标比例计算池化深度。
