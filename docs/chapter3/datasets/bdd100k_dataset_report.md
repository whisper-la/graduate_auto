# BDD100K-Det-10K（7 类）冻结数据集说明与验收报告

> RT-DETR-R18 迁移说明：数据划分、标注统计与指纹继续有效；下文 BDD100K 几何协议、类别映射与坐标还原已接入；完整训练链路尚未验证。历史转换/解码检查记录不等于本次重新执行检查。新训练状态见 [实验计划](../experiments/experiment_plan.md)。

## 1. 数据集定位

第三章使用 **10K 训练子集 + 官方验证集的七类有效图像子集**，不是完整官方验证集。`10K` 指训练集抽样规模；本次只把参与抽样和评价的类别范围收缩为七类常见自动驾驶参与者：

`pedestrian`、`rider`、`car`、`truck`、`bus`、`motorcycle`、`bicycle`。

源标注中的 `train`、`traffic light`、`traffic sign` 被统一删除：

- train：从官方 train 的 69,405 张七类有效图像中分层抽样 10,000 张；
- val：不做随机抽样；官方 val 删除 79 张无七类目标图像后保留 9,921 张；
- 标注格式：COCO Detection JSON；类别数：7；抽样种子：3407。

当前数据集冻结版本为 1.0.0，冻结日期为 2026-10-06，对应第三章协议 v0.4.0。抽样协议为 `class_floor_seeded_iterative_multilabel_stratification_v3`，随机种子为 3407，禁止在现有版本上重新抽样。后续 RT-DETR-R18 基线及改进组只能复用当前标注、manifest 和类别映射；如需重新抽样或修改标注，必须创建新的数据集与协议版本。

## 2. 最终目录

```text
/root/datasets/graduate_detection/bdd100k_10k/
├── images/
│   ├── train/                         # 10,000 JPG hard links
│   └── val/                           # 9,921 JPG hard links
├── annotations/
│   ├── instances_train.json
│   └── instances_val.json
├── manifests/
│   ├── train.txt
│   └── val.txt
├── metadata/
│   ├── category_mapping.json
│   ├── train_attributes.csv
│   └── val_attributes.csv
└── reports/
    └── sampling_report.json
```

图像使用硬链接，原始 BDD100K 图像和标注不修改。

## 3. 划分与标注规模

| 划分 | 来源与策略 | 图像数 | 检测框数 | 类别数 | 用途 |
|---|---|---:|---:|---:|---|
| train | 官方 train 七类有效池，固定种子分层抽样 | 10,000 | 128,737 | 7 | 模型训练 |
| val | 官方 val 七类有效图像，不随机抽样 | 9,921 | 123,718 | 7 | 模型选择与评价 |
| 合计 | — | 19,921 | 252,455 | 7 | — |

## 4. 类别统计

| 模型索引 | COCO ID | 类别 | train 图像/框 | val 图像/框 |
|---:|---:|---|---:|---:|
| 0 | 1 | pedestrian | 3,488 / 15,119 | 3,220 / 13,262 |
| 1 | 2 | rider | 1,085 / 1,490 | 515 / 649 |
| 2 | 3 | car | 9,950 / 103,049 | 9,879 / 102,506 |
| 3 | 4 | truck | 2,737 / 4,263 | 2,689 / 4,245 |
| 4 | 5 | bus | 1,372 / 1,813 | 1,242 / 1,597 |
| 5 | 6 | motorcycle | 652 / 897 | 334 / 452 |
| 6 | 7 | bicycle | 1,273 / 2,106 | 578 / 1,007 |

抽样训练集的最低图像覆盖要求为 pedestrian 2,000、rider 700、car 7,500、truck 1,000、bus 600、motorcycle 400、bicycle 800；实测全部满足。

## 5. 处理方法

1. train 和 val 均删除 `train`、`traffic light`、`traffic sign` 标注；
2. 删除过滤后没有任何七类目标的图像，得到 train 候选 69,405 张、val 有效图像 9,921 张；
3. train 对 rider、motorcycle、bicycle 设置覆盖下限，并按类别、`timeofday`、`weather`、`scene`、目标密度和尺度存在性固定种子分层抽样 10,000 张；
4. val 不做随机抽样，9,921 张有效图像全部用于验证；
5. 所有实验固定复用当前 manifest，不针对模型重新抽样。

### 5.1 正式训练输入策略

三个数据集直接继承第一版 `configs/rtdetr/include/dataloader.yml` 的处理流程，不单独重写增强算子：

- 训练：随机颜色扰动（p=0.5）→ 随机向外扩展画布（fill=0）→ 随机 IoU 裁剪（p=0.8）→ 清理无效框（min_size=1）→ 随机水平翻转（默认 p=0.5）→ Resize 到 640×640 → 图像转张量及 float [0,1] → 再次清理无效框 → 框转归一化 cxcywh。
- 模型训练前向：从 `[480,512,544,576,608,640,640,640,672,704,736,768,800]` 随机选择方形边长，对整个 batch 插值；640 出现三次，保留原版采样权重。
- 验证：仅 Resize 到 640×640、转张量和 float [0,1]，无随机增强。编码器与解码器的 `eval_spatial_size` 均为 `[640,640]`。

Resize 为直接拉伸，不保持原始宽高比，也不添加 letterbox 灰边；RandomZoomOut 仍可能在训练时添加黑色背景。沿用原版配方，不额外做 ImageNet mean/std 标准化。

图像与检测框通过 torchvision 的 BoundingBox 类型同步执行扩展、裁剪、翻转和缩放。单独直接 Resize 时，原图宽高为 $W,H$，横坐标乘 $640/W$，纵坐标乘 $640/H$；经过随机裁剪时则使用裁剪后的图像尺寸与框坐标。训练框最终归一化为 cxcywh，模型内部多尺度插值不需要再次修改归一化框。

验证框保持 Resize 后的像素 xyxy；评价器的 GT 来自原始 COCO JSON。原生后处理将预测归一化框转成 xyxy 后乘原图宽高，直接恢复原图坐标；`orig_size` 顺序是 `[宽,高]`。类别 ID 1…K 映射为模型标签 0…K−1，输出再反向映射。不改写原图、原始标注或数据划分。

当前配置：`RT-DETR/rtdetr_pytorch/configs/rtdetr/bdd100k_baseline.yml`。单卡训练 batch=16、验证 batch=16，使全局训练 batch 与原仓库常用的 4 卡×每卡 4 对齐；训练与验证前向均使用 AMP，普通参数与骨干学习率分别保持 1e-4 和 1e-5。120 轮上限、学习率里程碑 [84,108]、每 5 轮验证及连续 4 次验证未提升早停属于本项目训练协议。`rtdetr-blackwell` 环境已完成真实数据加载、GPU 前向反向和优化器更新预跑。

## 6. 场景属性统计

### 6.1 timeofday

| timeofday | train | val |
|---|---:|---:|
| dawn/dusk | 706 | 776 |
| daytime | 5,443 | 5,233 |
| night | 3,833 | 3,878 |
| undefined | 18 | 34 |

### 6.2 weather

| weather | train | val |
|---|---:|---:|
| clear | 5,270 | 5,299 |
| foggy | 19 | 13 |
| overcast | 1,291 | 1,231 |
| partly cloudy | 702 | 732 |
| rainy | 702 | 730 |
| snowy | 769 | 761 |
| undefined | 1,247 | 1,155 |

### 6.3 scene

| scene | train | val |
|---|---:|---:|
| city street | 6,422 | 6,089 |
| gas stations | 4 | 7 |
| highway | 2,325 | 2,454 |
| parking lot | 51 | 49 |
| residential | 1,135 | 1,245 |
| tunnel | 17 | 27 |
| undefined | 46 | 50 |

## 7. 目标密度与尺度

| 每图七类目标数 | train | val |
|---|---:|---:|
| 1-5 | 1,534 | 1,572 |
| 6-15 | 5,298 | 5,355 |
| 16+ | 3,168 | 2,994 |

| COCO 原图尺度 | train 框数 | val 框数 |
|---|---:|---:|
| small | 54,560 | 52,944 |
| medium | 50,736 | 48,232 |
| large | 23,441 | 22,542 |

尺度划分使用 COCO 原图像素面积标准：small < 32²，medium < 96²，其余为 large。

## 8. 完整性验收

2026-10-06 已重新校验并冻结：

- train/val 图像数严格为 10,000/9,921；
- COCO JSON 分别包含 128,737/123,718 个有效七类框；
- 每张派生图像至少含一个七类目标；
- COCO image、annotation、category ID 连续且引用完整；
- 所有边界框面积为正并位于图像边界内；
- 三个排除类别未出现在派生标注中；
- JSON、manifest、属性 CSV 和磁盘图像集合完全一致；
- train/val 文件名与视频前缀交集均为 0。

| 文件 | SHA-256 |
|---|---|
| `instances_train.json` | `3e03bf3da783ebddfe6235c46070e841e1667f4fafe35c36eb5b1e95e0a35f56` |
| `instances_val.json` | `128b0780a4de722e00a291ee28d5c54565b34074b68a54567851e37b6febd7be` |
| `train.txt` | `06849c046e47d7884f8e3cc302006f9a7b41bbbb3dcfceb9ba8c2c203bad26df` |
| `val.txt` | `093f3bf4727c52ebe72cdcf462d2ae545218dd158050eecaffff3ff65decaa01` |
| `category_mapping.json` | `5026ddfb083405979708b7770709aee1158b892edf2cb55a1c3d2453402b07ae` |

## 9. 复现与校验

```bash
cd /root/automation_graduate
/root/anaconda3/envs/graduate/bin/python scripts/data/create_bdd100k_stratified_subset.py --overwrite
/root/anaconda3/envs/graduate/bin/python scripts/data/validate_bdd100k_fixed_10k.py \
  --root /root/datasets/graduate_detection/bdd100k_10k
```

数据集根目录、划分数量、类别范围、抽样种子、冻结版本和文件指纹均已直接记录在本报告。历史抽样脚本为 `scripts/data/create_bdd100k_stratified_subset.py`，校验脚本为 `scripts/data/validate_bdd100k_fixed_10k.py`；机器可读统计保存在 `data_manifests/bdd100k/dataset_statistics.json`。这些旧工程脚本不作为 RT-DETR 训练入口。

## 10. RT-DETR-R18 接入状态

早期 R18 实验沿用七类数据根目录、标注与 manifest。训练入口现已退役，实验设置见 [BDD100K 基线配置快照](../../../RT-DETR/rtdetr_pytorch/output/bdd100k_baseline/seed3407/config_start_epoch0001.yml)。

## 11. FDCP 统计口径

当前协议采用原版增强、640×640 Resize 和随机多尺度。FDCP 统一固定执行 4 次串行最大池化（`pool_depth: 4`），不根据极小目标比例计算池化深度。
