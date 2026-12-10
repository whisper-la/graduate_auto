# 第三章实验计划：RT-DETR-R18

## 1. 当前目标与状态

采用第一版 RT-DETR-R18 建立道路检测基线，再验证 FDCP 与另外两项待设计机制。实验尽量保持原仓库的模型结构、初始化、优化器、数据增强、随机多尺度和 COCO 评价流程，只针对 BDD100K、KITTI、Cityscapes 修改数据路径、类别数量与类别映射。三套配置已经接入；完整依赖环境中的训练验收与新训练结果尚未完成。

## 2. 数据协议

| 数据集 | 类别 | train/val | 验证输入 H×W | 用途 |
|---|---:|---:|---|---|
| BDD100K-10K | 7 | 10000/9921 | 640×640 | 主结果、消融、多种子 |
| KITTI | 3 | 3712/3769 | 640×640 | 独立训练的适用性验证 |
| Cityscapes | 7 | 2975/500 | 640×640 | 独立训练的适用性验证 |

沿用现有数据划分与类别，不改写标注和 manifest。三个数据集分别训练和评价，不称为零样本泛化。

## 3. 基线训练协议

先从 `RT-DETR/rtdetr_pytorch/configs/rtdetr/rtdetr_r18vd_6x_coco.yml` 继承模型与优化配置，再构建独立道路配置。初始方案如下，正式运行前以解析配置冻结：

- 骨干使用原配置 ImageNet 预训练，新增模块从头初始化；完整 COCO 检测器微调另列协议。
- 采用原配方 AdamW：基础 lr=0.0001、骨干 lr=0.00001、weight_decay=0.0001，保留原参数分组例外。
- 训练上限 120 epochs；保留 MultiStepLR 类型，并将 milestones 统一设为 [84,108]、gamma=0.1。普通参数学习率按 $10^{-4}\rightarrow10^{-5}\rightarrow10^{-6}$ 变化，骨干学习率按 $10^{-5}\rightarrow10^{-6}\rightarrow10^{-7}$ 变化。该日程按训练上限的 70% 和 90% 设置，是针对 120 轮道路实验的统一适配，不冒称原仓库默认日程。
- 梯度裁剪 0.1，沿用 EMA 配置；精度模式在预跑后固定，不能直接沿用旧 bf16 声明。
- 使用统一训练上限和早停规则，三套配置均设置 eval_interval=5，每 5 轮及最后一轮验证；按验证 bbox AP50–95 严格提升自动保存 best.pth，启用 EMA 时以 EMA 选优。只比较实际验证过的轮次，不声称逐轮最优；设置 early_stop_patience=4，连续 4 次验证未提升则早停，约对应 20 个训练轮次；未验证的轮次不计数，提升后计数清零。
- BDD100K 单卡训练 batch=16，使全局 batch 与原仓库常用的 4 卡×每卡 4 对齐；普通参数与骨干学习率分别保持 1e-4 和 1e-5。KITTI/Cityscapes 暂沿用训练 batch=4，三套配置的验证 batch 统一为 16；使用 `--amp` 时训练与验证前向均启用 AMP。各数据集的基线、改进和不同随机种子必须使用同一有效 batch 与精度协议，并记录吞吐和峰值显存；当前训练器不使用梯度累积。
- 正式种子 3407、3408、3409；先用 3407 完成工程验收和结构试验，再补齐最终对照的三种子。

三个数据集直接继承第一版 `configs/rtdetr/include/dataloader.yml` 的处理流程，不单独重写增强算子：

- 训练：随机颜色扰动（p=0.5）→ 随机向外扩展画布（fill=0）→ 随机 IoU 裁剪（p=0.8）→ 清理无效框（min_size=1）→ 随机水平翻转（默认 p=0.5）→ Resize 到 640×640 → 图像转张量及 float [0,1] → 再次清理无效框 → 框转归一化 cxcywh。
- 模型训练前向：从 `[480,512,544,576,608,640,640,640,672,704,736,768,800]` 随机选择方形边长，对整个 batch 插值；640 出现三次，保留原版采样权重。
- 验证：仅 Resize 到 640×640、转张量和 float [0,1]，无随机增强。编码器与解码器的 `eval_spatial_size` 均为 `[640,640]`。

Resize 为直接拉伸，不保持原始宽高比，也不添加 letterbox 灰边；RandomZoomOut 仍可能在训练时添加黑色背景。沿用原版配方，不额外做 ImageNet mean/std 标准化。

该改动使数据处理与本地原版配置一致，不保证精度等同官方 COCO 结果。数据集、类别、120 轮训练上限、验证间隔及早停仍与官方实验有差异；各基线和改进组必须统一这些条件。

## 4. 实施顺序和验收

1. 接入三套数据路径与 K 类配置，验证 COCO ID 1…K ↔ 模型标签 0…K−1；禁用 COCO80 内置类别映射并显式实现自定义映射。
2. 检查原版增强的图像/框同步、Resize 坐标往返、多尺度输入、空 GT、批次反向与 checkpoint 恢复。
3. KITTI/Cityscapes 的 sidecar 已按 `applies_to` 转为分类别 `iscrowd=1` 派生标注。训练时 crowd 随普通框同步增强、增强后拆为忽略框；它不进入匹配和框回归，且会屏蔽对应类别、落入忽略区的未匹配查询 VFL 项（IoA 阈值 0.5）。COCO evaluator 同时保留 crowd 评价语义。该协议只用于统一 COCO AP，不冒称 KITTI 官方 AP_R40。
4. 完成 BDD100K RT-DETR-R18 基线，保存配置、日志、初始化文件哈希和环境信息。
5. 实现并执行 FDCP 的 R0–R3 对照，详见方法文档。先验尺度、输出步长、融合拓扑等变化分别记录。
6. 确定另外两项机制后，再执行单模块、必要的两两组合和完整模型；不以旧模块名填充未定义实验。
7. 为最终基线和保留方法补齐三种子；KITTI/Cityscapes 分别重新训练基线和完整方法。

## 5. 消融与证据

FDCP 的 R0→R1 是尺度与融合拓扑联合变化，R1→R2 是细节路由替换，R2→R3 验证池化；不将其错误写成每一步只改变一个标量。三项改进确定后，用 B0、B0+A、B0+B、B0+C 及组合区分独立收益与互补性，最终名称随方案冻结。

同一对照固定数据、初始化、训练预算、查询数 300、解码层数 3、损失和评价条件。匹配/损失研究若确需改变相应项，应单独声明为实验变量。

## 6. 指标与效率

报告 AP、AP50、AP75、APS/APM/APL、Recall 和逐类 AP，最终对照报告均值、标准差与逐 seed 差值。BDD100K 可按原属性分析昼夜，明确分组样本量。

记录参数量、FLOPs、峰值显存、epoch 时间、吞吐和推理延迟；固定硬件、输入尺寸、batch、精度、预热及计时范围。区分纯模型延迟与含预后处理的延迟；基线和改进采用相同导出/部署后端。

模型输出 Top-k 与 COCO maxDets 分别记录。KITTI COCO AP 与 KITTI AP_R40 分开呈现；AP_R40 需验证独立评价适配，不用 COCO 成绩替代官方指标。

## 7. 记录与运行入口

道路 YAML 按 `<数据集>_<模块>.yml` 命名，无创新模块时使用 baseline。当前已创建 `bdd100k_baseline.yml`、`kitti_baseline.yml`、`cityscapes_baseline.yml`；随机种子由必填命令行参数 `--seed` 设置，训练入口自动将不同种子归入 `output/<数据集>_<模块>/seed<种子>/`，如 `output/bdd100k_baseline/seed3407`。每个种子独立保存权重和日志，只改变种子，其他训练配置保持一致。保存解析 YAML、Git commit、数据指纹、环境、种子、逐轮结果、checkpoint 与效率指标。模型权重只保存 best.pth 与每轮覆盖的 latest.pth，不生成按轮次归档文件。best.json 保存最佳轮次（从 1 开始）、0–1 AP、权重来源和同次 COCO 指标；日志及 last_epoch 保持从 0 开始。续训从 latest 恢复最佳指标和连续未提升次数；已达到早停条件的断点不会自动继续训练。旧断点没有计数时从 0 开始。保存/恢复控制逻辑已通过隔离测试，完整训练仍待依赖适配。

从 `RT-DETR/rtdetr_pytorch` 执行；三套配置已创建；完整训练仍需先通过环境与集成验收：

```text
python3 tools/train.py -c configs/rtdetr/bdd100k_baseline.yml --seed 3407 --amp
python3 tools/train.py -c configs/rtdetr/kitti_baseline.yml --seed 3407 --amp
python3 tools/train.py -c configs/rtdetr/cityscapes_baseline.yml --seed 3407 --amp
python3 tools/train.py -c configs/rtdetr/bdd100k_baseline.yml -r output/bdd100k_baseline/seed3407/best.pth --seed 3407 --test-only
```

FDCP 作为可替换编码器接入，不改变基线配置。`configs/rtdetr/include/fdcp.yml` 统一定义 C2–C5 输入、P2/P3/P4 输出、C2 渐进细节流、stride 16 上下文聚合和 stride 感知查询先验；三个数据集分别使用 `bdd100k_fdcp.yml`、`kitti_fdcp.yml` 和 `cityscapes_fdcp.yml`。关闭模块时使用原 `*_baseline.yml`。FDCP 训练统一采用物理 batch=4、梯度累积 4 次（有效 batch=16），验证 batch=4；基线为物理 batch=16、无累积。有效 batch 一致，但 BatchNorm 的统计微批不同，必须在实验设置和局限性中注明。正式对比先完成尺度下移、细节流、上下文聚合和查询先验消融，并同时报告 AP、APS、AR-small、参数量、FLOPs、峰值显存和推理延迟。

第一版参数是 `--amp`，不能混用 v2 的 `--use-amp`。只有配置和验收实际完成后，才更新状态为“可训练”或“已完成”。
