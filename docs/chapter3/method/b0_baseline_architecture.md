# RT-DETR-R18 基线架构说明

## 1. 定义与版本边界

第三章基线为第一版 RT-DETR-R18。源码根目录为 `RT-DETR/rtdetr_pytorch`，配置起点为 `configs/rtdetr/rtdetr_r18vd_6x_coco.yml`。所有相对源码路径均相对此根目录。

数据适配后的模型称为“RT-DETR-R18，道路数据协议”。实验尽量保持原仓库配置，只修改三套道路数据所需的数据路径、类别数量和映射，以及论文统一要求的训练上限、验证间隔、早停与保存策略；其结果不称为官方 COCO 配方成绩。本文档不表示新基线已训练完成。

## 2. 总体架构

```text
图像 [B,3,H,W]
  → PResNet(depth=18, variant=d)
      C3: [B,128,H/8,W/8]
      C4: [B,256,H/16,W/16]
      C5: [B,512,H/32,W/32]
  → HybridEncoder
      1×1 投影到 256 通道
      C5 尺度内 Transformer 编码
      自顶向下 FPN + 自底向上 PAN（CSPRepLayer）
      输出 P3/P4/P5，步长 8/16/32
  → 查询初始化与 RTDETRTransformer（3 层，300 个查询）
  → 分类 logits 与归一化 cxcywh 框
  → 分数 Top-k 与原图坐标还原，无 NMS
```

骨干也具有 C2（64 通道、步长 4），但原基线 `return_idx=[1,2,3]` 不输出 C2。R18 配置的 `HybridEncoder.expansion=0.5`、`hidden_dim=256`；解码器 `num_decoder_layers=3`、`num_denoising=100`。300 是查询数，不是多尺度特征网格总数。

## 3. 初始化和训练状态

原配置使用 `PResNet.pretrained=True`，表示骨干预训练；不等价于加载完整 COCO 检测器权重。第一阶段采用该初始化路线，完整检测器微调若另行实验须独立记录，不能在基线与改进组之间混用。

R18 配置设置 `freeze_at=-1`、`freeze_norm=False`，并使用 BatchNorm 等原生归一化。同组实验固定预训练文件、哈希、初始化方式及参数学习率分组。新增模块单独记录初始化，保留模块尽量复用相同初始参数。

## 4. 匹配与检测损失

`HungarianMatcher` 对预测与 GT 执行一对一匹配。当前配置匹配代价权重为分类 2、L1 框距离 5、GIoU 2。

主检测损失按当前配置为：

$$
L_{main}=L_{VFL}+5L_{L1}+2L_{GIoU}.
$$

总训练目标还包含实现中启用的解码器辅助、编码器辅助及去噪分支损失。论文须说明各分支及其权重，不能将上式误称为忽略辅助项的完整训练目标。原生训练没有 TAL、CIoU 或 DFL。

## 5. 输入、输出与评价

三个数据集直接继承第一版 `configs/rtdetr/include/dataloader.yml` 的处理流程，不单独重写增强算子：

- 训练：随机颜色扰动（p=0.5）→ 随机向外扩展画布（fill=0）→ 随机 IoU 裁剪（p=0.8）→ 清理无效框（min_size=1）→ 随机水平翻转（默认 p=0.5）→ Resize 到 640×640 → 图像转张量及 float [0,1] → 再次清理无效框 → 框转归一化 cxcywh。
- 模型训练前向：从 `[480,512,544,576,608,640,640,640,672,704,736,768,800]` 随机选择方形边长，对整个 batch 插值；640 出现三次，保留原版采样权重。
- 验证：仅 Resize 到 640×640、转张量和 float [0,1]，无随机增强。编码器与解码器的 `eval_spatial_size` 均为 `[640,640]`。

Resize 为直接拉伸，不保持原始宽高比，也不添加 letterbox 灰边；RandomZoomOut 仍可能在训练时添加黑色背景。沿用原版配方，不额外做 ImageNet mean/std 标准化。

图像与检测框通过 torchvision 的 BoundingBox 类型同步执行扩展、裁剪、翻转和缩放。单独直接 Resize 时，原图宽高为 $W,H$，横坐标乘 $640/W$，纵坐标乘 $640/H$；经过随机裁剪时则使用裁剪后的图像尺寸与框坐标。训练框最终归一化为 cxcywh，模型内部多尺度插值不需要再次修改归一化框。

验证框保持 Resize 后的像素 xyxy；评价器的 GT 来自原始 COCO JSON。原生后处理将预测归一化框转成 xyxy 后乘原图宽高，直接恢复原图坐标；`orig_size` 顺序是 `[宽,高]`。类别 ID 1…K 映射为模型标签 0…K−1，输出再反向映射。不改写原图、原始标注或数据划分。

保持原生无 NMS 的 Top-k 后处理。区分模型输出上限（配置 300）与 COCO 评价器的 `maxDets`，报告实际设置；展示阈值不作为 AP 评价筛选阈值。

## 6. 源码位置

| 组件 | 文件 |
|---|---|
| 骨干 | `src/nn/backbone/presnet.py` |
| 混合编码器 | `src/zoo/rtdetr/hybrid_encoder.py` |
| 解码器 | `src/zoo/rtdetr/rtdetr_decoder.py` |
| 匹配器 | `src/zoo/rtdetr/matcher.py` |
| 损失 | `src/zoo/rtdetr/rtdetr_criterion.py` |
| 后处理 | `src/zoo/rtdetr/rtdetr_postprocessor.py` |
| 检测器 | `src/zoo/rtdetr/rtdetr.py` |
| 数据加载 | `src/data/coco/coco_dataset.py` |
| 训练入口 | `tools/train.py` |

## 7. 基线验收

完成类别映射、原版多尺度输入前向、空 GT 批次反向、Resize 坐标还原、评价器和 checkpoint 恢复检查后，再开展正式训练。KITTI/Cityscapes 使用分类别 COCO crowd 派生标注：crowd 随几何增强同步变换，不参与匈牙利匹配与框回归；对应类别的未匹配查询若预测框 IoA 达到 0.5，则不计算该 VFL 分类项。COCO evaluator 继续执行 crowd 忽略判断。固定源码 commit、转换脚本、派生标注哈希和解析后的完整配置。

新基线及 FDCP 尚无本项目的已验证性能结论。
