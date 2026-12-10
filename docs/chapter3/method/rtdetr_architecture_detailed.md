# RT-DETR 模型结构详解

本文以仓库中的 `RT-DETR/rtdetr_pytorch` 实现为准，重点说明 R18 检测器从输入图像到最终检测结果的结构和数据流，并对照当前 Cityscapes FDCP 配置说明各模块的变化。RT-DETR 的核心是：卷积骨干提取多尺度特征，混合编码器融合不同尺度信息，Transformer 解码器用一组目标查询直接产生类别和边界框。

## 1. 总体结构

```mermaid
flowchart LR
    A[输入图像] --> B[PResNet-18 骨干]
    B -->|C3 C4 C5 / 或 C2 C3 C4 C5| C[HybridEncoder / FDCPHybridEncoder]
    C -->|多尺度特征| D[特征投影与展平]
    D --> E[编码器候选分类与框预测]
    E --> F[按分类分数选 Top-K 查询]
    F --> G[Transformer 解码器逐层更新查询]
    G --> H[类别分数与边界框]
    H --> I[后处理 Top-K 与坐标缩放]
```

检测器可分为五个部分：

1. **骨干网络（Backbone）**：提取图像的层级特征。
2. **混合编码器（Hybrid Encoder）**：对高层特征做全局交互，再通过自顶向下和自底向上的路径融合尺度信息。
3. **查询初始化（Query Selection）**：在编码器的空间位置中挑出最有希望的候选，作为解码器输入。
4. **Transformer 解码器（Decoder）**：让候选查询与多尺度特征交互，逐层精炼目标类别和位置。
5. **训练准则和后处理**：训练时通过匈牙利匹配监督集合预测；推理时筛选查询结果并转换坐标，不使用传统 NMS。

## 2. PResNet-18 骨干

R18 配置使用 PResNet-18。输入先经过卷积 stem 和最大池化，再依次经过四个残差阶段。以输入尺寸 $H\times W$ 表示，各阶段的输出为：

| 特征 | 对应阶段 | 通道数 | 步长 | 空间尺寸约为 |
|---|---|---:|---:|---:|
| C2 | ResNet stage 2 | 64 | 4 | $H/4\times W/4$ |
| C3 | ResNet stage 3 | 128 | 8 | $H/8\times W/8$ |
| C4 | ResNet stage 4 | 256 | 16 | $H/16\times W/16$ |
| C5 | ResNet stage 5 | 512 | 32 | $H/32\times W/32$ |

R18 基线通常将 C3、C4、C5 交给 HybridEncoder；当前 FDCP 配置把 `return_idx` 设为 `[0, 1, 2, 3]`，因此额外返回 C2。C2 的分辨率较高，空间细节更多，但特征图较大，后续融合与注意力计算也更贵。

## 3. HybridEncoder：全局编码与跨尺度融合

### 3.1 通道投影

各输入层通道数不同，编码器先对每层做 $1\times1$ 卷积和归一化，将通道统一到 `hidden_dim=256`。统一通道便于后续拼接、特征交互和解码器处理。

### 3.2 高层尺度内 Transformer 编码

标准配置的 `use_encoder_idx=[2]` 表示只对输入特征列表的第三层做 Transformer 编码。对 R18 的 C3/C4/C5 输入来说，这一层是 C5；对 FDCP 的 C2/C3/C4/C5 输入来说，`use_encoder_idx=[3]` 指向的仍是 C5。

该层特征从 `[B,C,H,W]` 展平为 `[B,HW,C]`，加入二维正弦位置编码后执行自注意力和前馈网络，再还原为空间特征图。这样做让低分辨率高层特征进行全局位置间交互，避免在高分辨率特征上直接做完整自注意力所带来的高开销。

### 3.3 FPN/PAN 跨尺度融合

HybridEncoder 的跨尺度路径包括：

- **自顶向下 FPN**：上采样高层语义特征，与较低层的横向特征拼接并融合，将语义信息传向高分辨率层。
- **自底向上 PAN**：对高分辨率融合结果下采样，与下一层特征拼接并融合，补充定位和尺度信息。

标准 R18 路径输出对应 stride 8、16、32 的三层特征。FDCP 路径输出 stride 4、8、16 的 P2、P3、P4；因此它改变了送入检测器的尺度集合，而不只是给原有三层特征增加一个旁路。

### 3.4 FDCP 在当前结构中的位置

当前 `FDCPHybridEncoder` 接收 C2–C5：先统一四层通道，并在 C5 上进行尺度内 Transformer 编码；其跨尺度路径引入 C2 细节流与 C5 语义上下文融合，最终输出三层 256 通道特征 P2/P3/P4，步长为 4/8/16。配置中的 `pool_depth=4` 控制 FDCP 内串行最大池化的深度。

FDCP 的输出继续进入 RT-DETR 解码器，并不替代解码器。由于特征步长变为 `[4,8,16]`，解码器的 `feat_strides`、锚点尺度先验以及输入特征图大小也必须与之匹配。

## 4. 查询初始化与编码器候选

解码器接收多尺度特征后，先用投影层统一通道，再将各尺度展平成序列并拼接为 `memory`。每个空间位置都对应一个候选位置。

实现会为每个位置生成一个初始锚框先验，并用编码器输出预测其类别分数和边界框偏移。随后按每个位置的最大类别分数排序，选取得分最高的 `num_queries` 个位置。默认 `num_queries=300`，这些位置的特征成为解码器查询的初始内容，预测框与锚框先验共同形成初始参考点。

这里有三个容易混淆的步骤：

- **查询选择**：从大量特征位置中挑选固定数量的候选，发生在解码器之前。
- **匈牙利匹配**：训练时把预测查询与 GT 一对一分配，用于计算监督损失。
- **推理 Top-K**：模型完成预测后，从类别分数中选出最终输出项。

三者用途不同，不能把“Top-K 查询选择”理解成 GT 匹配，也不能把后处理 Top-K 当作查询初始化。

## 5. Transformer 解码器

每个解码层主要包含两种交互：

1. **查询间自注意力**：查询之间交换信息，帮助模型协调多个目标预测。
2. **多尺度可变形交叉注意力**：每个查询围绕当前参考点，在多个特征层的少量采样位置读取图像特征，而不是对所有空间位置做稠密交叉注意力。

随后经过前馈网络更新查询表示。该层的分类头输出类别 logits，边界框头输出相对参考框的更新量；更新后的参考框传给下一层继续细化。R18 配置使用 3 个解码层并以最后一层作为评估输出（`eval_idx: -1`）。

分类分支和边界框分支在代码中分别由每层的 `dec_score_head` 与 `dec_bbox_head` 实现。边界框使用归一化的中心点和宽高表示，即 `(cx, cy, w, h)`；后处理再转换为图像坐标中的 `(x1, y1, x2, y2)`。

## 6. 训练时的额外结构

### 6.1 匈牙利一对一匹配

RT-DETR 使用集合预测：每个 GT 在一次匹配中对应一个预测查询，未匹配查询作为背景。匹配代价综合分类与框位置相关项，匹配完成后计算分类、L1 框回归和 GIoU 损失。当前仓库还支持 Cityscapes ignore/crowd 区域对未匹配分类项的处理。

### 6.2 辅助解码层监督

训练时不仅监督最后一层，还会把中间解码层和编码器 Top-K 候选的预测加入辅助损失。它们帮助较早层获得直接训练信号。推理只需使用选定评估层的输出，不需要计算这些训练损失。

### 6.3 去噪查询

当 `num_denoising > 0` 时，训练阶段从 GT 构造带标签噪声和框噪声的去噪查询，并与正常查询一起输入解码器。注意力掩码限制去噪组之间及其与正常查询之间的信息泄漏。去噪查询提供已知目标附近的学习样例，帮助模型学习分类和定位。

当前 R18 配置设 `num_denoising=100`。去噪分支只在训练时构造；推理时没有 GT，因此不生成这些查询。

## 7. 推理与后处理

推理的数据流为：

1. 图像经过骨干、编码器和解码器，得到查询级类别 logits 与归一化框。
2. 将 `(cx,cy,w,h)` 转成 `(x1,y1,x2,y2)`，并按原图尺寸缩放。
3. 对类别分数展平后取最高的 `num_top_queries` 项；默认上限为 300。
4. 返回类别、分数和框。该实现不做 NMS。

对于 sigmoid/focal-loss 路径，一个查询可以对多个类别产生分数，因此后处理的 Top-K 是在“查询—类别”组合上取值，同一查询可能对应多个类别候选。部署或评估时的类别映射与坐标缩放由后处理模块负责。

## 8. 当前 R18 与 Cityscapes FDCP 配置对照

| 配置项 | R18 基线结构 | 当前 FDCP 结构 |
|---|---|---|
| 骨干返回层 | C3/C4/C5（stride 8/16/32） | C2/C3/C4/C5（stride 4/8/16/32） |
| 编码器 | HybridEncoder | FDCPHybridEncoder |
| 编码器 Transformer 层 | 作用于 C5 | 作用于 C5 |
| 编码器输出 | 三层，stride 8/16/32 | P2/P3/P4，stride 4/8/16 |
| 解码器输入通道 | `[256,256,256]` | `[256,256,256]` |
| 解码器输入步长 | `[8,16,32]` | `[4,8,16]` |
| 解码层数 | 3 | 沿用 R18 配置 |
| Cityscapes 类别数 | 由数据集配置覆盖 | 7 |

当前 `cityscapes_baseline.yml` 继承 R18 配置并覆盖数据集类别数和训练参数；FDCP 配置再替换编码器、骨干返回层及解码器步长。因此讨论“当前 RT-DETR”时，需要区分原始 C3–C5 基线和实验中的 C2–C5/FDCP 变体。

## 9. 读代码时的入口

| 结构 | 代码位置 |
|---|---|
| R18 与 Cityscapes 配置 | `RT-DETR/rtdetr_pytorch/configs/rtdetr/rtdetr_r18vd_6x_coco.yml`、`cityscapes_baseline.yml` |
| FDCP 配置 | `RT-DETR/rtdetr_pytorch/configs/rtdetr/include/fdcp.yml` |
| 整体前向组织 | `RT-DETR/rtdetr_pytorch/src/zoo/rtdetr/rtdetr.py` |
| PResNet | `RT-DETR/rtdetr_pytorch/src/nn/backbone/presnet.py` |
| HybridEncoder 与 FDCPHybridEncoder | `RT-DETR/rtdetr_pytorch/src/zoo/rtdetr/hybrid_encoder.py` |
| 查询选择、锚点和 Transformer 解码器 | `RT-DETR/rtdetr_pytorch/src/zoo/rtdetr/rtdetr_decoder.py` |
| 匈牙利匹配与检测损失 | `RT-DETR/rtdetr_pytorch/src/zoo/rtdetr/matcher.py`、`rtdetr_criterion.py` |
| 推理后处理 | `RT-DETR/rtdetr_pytorch/src/zoo/rtdetr/rtdetr_postprocessor.py` |

## 10. 结构理解要点

- RT-DETR 不是“骨干加一个 Transformer”：骨干、混合编码器、查询初始化和逐层解码共同构成检测器。
- HybridEncoder 负责形成可供检测的多尺度记忆特征；Transformer 解码器负责用固定数量的查询直接预测目标集合。
- 解码器查询来自编码器候选分数 Top-K，而不是一组完全独立于图像的固定目标槽位（除非启用可学习查询初始化选项）。
- 去噪查询、辅助层损失属于训练机制；常规推理链路不依赖 GT，也不运行匈牙利匹配。
- 将输入层改成 stride 4 会改变特征空间大小、计算开销和锚点先验；不能只改编码器输出而不检查解码器的步长配置。
- FDCP 改的是进入解码器之前的多尺度特征构建方式；BHRC 等损失约束则作用于训练目标。二者处于模型流程的不同位置。

## 11. 各模块内部结构详解

本节进一步拆开前述模块，按实现中的张量流说明每个子模块具体做什么。为便于阅读，默认输入特征的形状写作 `[B,C,H,W]`，其中 `B` 是批大小，`C` 是通道数。

### 11.1 PResNet-18 的 Stem、残差块和阶段

**Stem。** 当前 PResNet 默认使用 `variant='d'`。Stem 由三个 `3×3` 卷积组成：第一个卷积步长为 2，后两个步长为 1，通道依次从 RGB 变为 32、32、64。每层卷积后接 BatchNorm 和激活。随后使用 `3×3`、步长 2 的最大池化，将空间步长从 2 变为 4。

**BasicBlock。** R18 使用 BasicBlock，每个块的主分支是两个 `3×3` 卷积：第一层负责通道或分辨率变化，第二层保持尺寸；主分支末端与捷径分支相加，再过激活函数。若块的输入输出通道或分辨率不同，捷径分支用投影卷积匹配尺寸；对于 `variant='d'` 的下采样块，捷径分支先平均池化，再用 `1×1` 卷积变换通道。

**四个残差阶段。** R18 每阶段包含 `[2,2,2,2]` 个 BasicBlock。第一个阶段在 stride 4 上工作；后面三个阶段各自第一个块用步长 2 下采样，因此阶段输出步长依次是 4、8、16、32。每个阶段的输出通道依次为 64、128、256、512。`return_idx` 决定哪些阶段输出给检测头：基线取后三个阶段，FDCP 取四个阶段。

```mermaid
flowchart LR
    A[RGB 输入] --> B[Stem: 三个 3x3 卷积]
    B --> C[最大池化: stride 4]
    C --> D[Stage 2: 2 个 BasicBlock]
    D -->|C2: 64 通道 stride 4| E[Stage 3: 首块下采样]
    E -->|C3: 128 通道 stride 8| F[Stage 4: 首块下采样]
    F -->|C4: 256 通道 stride 16| G[Stage 5: 首块下采样]
    G -->|C5: 512 通道 stride 32| H[选择 return_idx 输出]
```

BasicBlock 内部的残差结构如下：

```mermaid
flowchart LR
    A[输入 x] --> B[3x3 卷积 stride s]
    B --> C[3x3 卷积 stride 1]
    A --> D[捷径: 恒等映射或下采样投影]
    C --> E[逐元素相加]
    D --> E
    E --> F[激活]
```

### 11.2 特征投影与二维位置编码

HybridEncoder 和 FDCPHybridEncoder 都为各输入层建立独立的 `1×1` 投影卷积及 BatchNorm，把通道映射到 256。投影只改变通道，不改变空间尺寸。

执行尺度内 Transformer 编码时，特征先按空间位置展平：

$$
[B,C,H,W] \rightarrow [B,HW,C]
$$

每个空间位置加二维正弦位置编码。位置编码把横坐标和纵坐标分别映射到不同频率的正弦、余弦表示，再拼成 256 维向量。它告诉注意力模块 token 原来位于特征图的什么位置。编码完成后，序列再还原为 `[B,256,H,W]`。

```mermaid
flowchart LR
    A[多尺度特征图] --> B[每层 1x1 Conv + BatchNorm]
    B --> C[选定层展平为 B x HW x 256]
    C --> D[加入二维正弦位置编码]
    D --> E[TransformerEncoderLayer]
    E --> F[还原为 B x 256 x H x W]
```

### 11.3 TransformerEncoderLayer

尺度内编码层由以下运算组成：

1. 用带位置编码的特征构造 Query 和 Key，用原始特征作 Value，执行多头自注意力。配置中 `nhead=8`，所以每个头处理 32 维通道。
2. 注意力输出经过 Dropout，与输入残差相加，再做 LayerNorm。
3. 两层前馈网络把通道从 256 扩到 1024，经 GELU 激活和 Dropout 后再投回 256 维。
4. 前馈输出再次经过 Dropout、残差相加和 LayerNorm。

基线和 FDCP 默认都只在 C5 上执行一层这种编码器。它建模的是 C5 特征图不同位置间的全局关系；它不是解码器，也不直接输出检测框。

```mermaid
flowchart LR
    A[位置编码后的 token] --> B[多头自注意力]
    B --> C[Dropout + 残差 + LayerNorm]
    C --> D[Linear: 256 到 1024]
    D --> E[GELU + Dropout]
    E --> F[Linear: 1024 到 256]
    F --> G[Dropout + 残差 + LayerNorm]
    C -->|残差| G
```

### 11.4 HybridEncoder 的 FPN/PAN 融合单元

**Lateral 投影。** 自顶向下路径每次先把较粗尺度特征经过 `1×1` ConvNormLayer 调整，再最近邻上采样 2 倍。

**融合块。** 上采样特征与同分辨率横向特征沿通道维拼接，送入 CSPRepLayer。CSPRepLayer 将输入分为两条投影支路：一条经过若干 RepVggBlock，另一条作为较短的直连支路；两路相加后再投影到输出通道。这样既保留较直接的信息通道，也增加局部卷积变换。

**RepVggBlock。** 训练态由 `3×3` 和 `1×1` Conv-BN 分支相加后激活；部署转换时，两分支的卷积和 BatchNorm 可合并成单个 `3×3` 卷积。融合块内部默认堆叠 `round(3×depth_mult)` 个 RepVggBlock。

**PAN 回流。** 自顶向下得到的最高分辨率特征逐级用 `3×3`、步长 2 的卷积下采样，并与相应自顶向下特征拼接，再经 CSPRepLayer 融合。最终输出是三层特征，各自包含不同尺度信息。

```mermaid
flowchart TB
    C5[C5 经过尺度内 Transformer] --> F5[最高层特征]
    F5 --> U4[上采样]
    C4[C4 横向特征] --> CAT4[拼接后 CSPRepLayer]
    U4 --> CAT4
    CAT4 --> F4[自顶向下 stride 16 特征]
    F4 --> U3[上采样]
    C3[C3 横向特征] --> CAT3[拼接后 CSPRepLayer]
    U3 --> CAT3
    CAT3 --> F3[自顶向下 stride 8 特征]
    F3 --> P3[P3 输出]
    F3 --> D4[stride 2 下采样]
    F4 --> CATPAN4[拼接后 CSPRepLayer]
    D4 --> CATPAN4
    CATPAN4 --> P4[P4 输出]
    P4 --> D5[stride 2 下采样]
    F5 --> CATPAN5[拼接后 CSPRepLayer]
    D5 --> CATPAN5
    CATPAN5 --> P5[P5 输出]
```

每个 CSPRepLayer 的内部数据流为：

```mermaid
flowchart LR
    A[输入特征] --> B1[投影支路 1]
    A --> B2[投影支路 2]
    B1 --> C[RepVggBlock 堆叠]
    C --> D[逐元素相加]
    B2 --> D
    D --> E[输出投影或恒等映射]
```

RepVggBlock 在训练态并行计算 `3×3` 和 `1×1` Conv-BN 分支；部署转换后两支路折叠为一个 `3×3` 卷积：

```mermaid
flowchart LR
    A[输入] --> B[3x3 Conv-BN]
    A --> C[1x1 Conv-BN]
    B --> D[相加 + 激活]
    C --> D
    D -.部署转换时折叠.-> E[单个 3x3 卷积]
```

### 11.5 FDCPHybridEncoder 的细节流和语义流

FDCP 先把 C2、C3、C4、C5 分别投影为 256 通道，并对 C5 执行前文的尺度内 Transformer 编码。之后分成相互补充的语义和细节处理路径：

1. **高层语义融合 `semantic4`：** 将投影后的 C4 与 C5 在 stride 16 尺度融合，得到 `s4`。实现通过 CSPRepLayer 的双输入形式，将两层卷积投影拆分到两路输入上，再把粗尺度分支上采样到细尺度相加。
2. **上下文池化：** 对 `s4` 连续执行 `pool_depth` 次 `5×5`、步长 1、padding 2 的最大池化，并把每次池化结果累加。默认 `pool_depth=4`。累加上下文除以 `pool_depth+1` 后，经 `1×1` 卷积投影，再与 `s4` 残差相加，形成增强的 `u4`。池化不改变 stride 16 的空间大小，但扩大了聚合上下文的范围。
3. **stride 8 语义特征 `semantic3`：** 融合 C3 投影特征与上采样语义 `u4`，得到 `u3`。
4. **细节下采样：** C2 投影特征作为 `d2`；一个 `3×3`、步长 2 卷积将其变为 stride 8 的 `d3`；第二个同类卷积将 `d3` 变为 stride 16 的 `d4`。
5. **输出 P2：** 将 stride 4 的 `d2` 与 stride 8 的 `u3` 通过 FDCP 双输入 CSPRepLayer 融合，输出 stride 4 的 P2。该融合内部把较粗语义分支上采样到细节分支的尺寸。
6. **输出 P3、P4：** 分别拼接 `(d3,u3)` 和 `(d4,u4)`，再用 CSPRepLayer 融合，得到 stride 8 的 P3 与 stride 16 的 P4。

因此，P2 的细节来自高分辨率 C2，语义信息由 u3 传入；P3/P4 则融合对应尺度的下采样细节与语义特征。三个输出都是 256 通道。训练时若开启 BRHC，编码器还会返回未经过输出融合的 `d2` 供损失计算；推理前向只需返回 P2/P3/P4。

```mermaid
flowchart TB
    C5[C5 投影] --> S4[与 C4 融合: s4]
    S4 --> POOL[连续 4 次 5x5 最大池化并累加]
    POOL --> PROJ[平均后 1x1 投影]
    S4 --> ADD4[残差相加: u4]
    PROJ --> ADD4
    C4[C4 投影] --> S4
    C3[C3 投影] --> S3[与上采样 u4 融合: u3]
    ADD4 --> S3
    C2[C2 投影: d2] --> D3[stride 2 卷积: d3]
    D3 --> D4[stride 2 卷积: d4]
    D2X[d2] --> P2[与上采样 u3 融合: P2 stride 4]
    S3 --> P2
    D3 --> P3[与 u3 拼接融合: P3 stride 8]
    S3 --> P3
    D4 --> P4[与 u4 拼接融合: P4 stride 16]
    ADD4 --> P4
```

### 11.6 解码器输入投影、锚点与候选排序

RTDETRTransformer 会再次为编码器输出建立输入投影层，将各层映射到 `hidden_dim=256`。这些特征展平后拼接为记忆序列 `memory`，同时记录每层的高宽和序列起始索引，供可变形注意力定位采样。

对每个空间位置，代码按该层步长生成归一化网格中心；初始锚框宽高取 `0.05×(stride/8)`。锚框先转为 logit 空间表示，边界无效的位置用无穷值标记。编码器输出经 `enc_output` 后分别送入分类头和三层 MLP 框头：分类头估计该位置各类别分数，框头预测相对于锚框的偏移。

查询排序使用每个位置所有类别 logits 中的最大值，选出 300 个位置。选中位置的特征作为查询内容，默认从特征初始化并在进入解码器前 detach；选中框偏移加到锚框上形成初始参考框。该步骤让解码器从图像内容中选取候选，而不是对整张特征图的所有位置逐一解码。

```mermaid
flowchart LR
    A[P2 P3 P4] --> B[1x1 投影到 256 通道]
    B --> C[展平并拼接为 memory]
    C --> D[为每个位置生成网格锚框]
    C --> E[编码器分类头]
    C --> F[编码器框头]
    E --> G[各位置最大类别分数]
    G --> H[Top-300 索引]
    H --> I[Gather 候选特征]
    H --> J[Gather 锚框]
    F --> K[预测框偏移]
    J --> L[初始参考框]
    K --> L
    I --> M[解码器初始查询]
    L --> M
```

### 11.7 TransformerDecoderLayer 的三个子层

R18 配置的解码器有 3 层，每层按以下顺序处理查询：

1. **查询自注意力：** 当前查询位置编码由参考框经 `query_pos_head`（两层 MLP）生成，并加到 Query/Key 上；Value 使用查询本身。多头自注意力后做残差、Dropout 和 LayerNorm。
2. **多尺度可变形交叉注意力：** 参考框作为采样中心。每个注意力头针对每个特征层预测若干采样偏移和权重，从特征图稀疏采样，再加权汇总。配置默认 8 个头、每层 4 个采样点、3 个输入尺度，即每个查询每层约进行 `8×3×4` 个头级采样。与把查询和所有像素做稠密交叉注意力相比，这显著减少了采样位置数量。
3. **前馈网络：** 两层全连接网络将 256 维扩到 1024，经过 ReLU 后投回 256；然后残差相加、Dropout、LayerNorm。实现还将归一化前的数值限制在半精度可表示范围内。

每层都有自己的分类线性层和三层 MLP 框回归头。新框通过“当前框的 inverse-sigmoid 表示 + 本层预测增量，再做 sigmoid”得到。更新框成为下一层参考框；训练时参考点在层间 detach，避免梯度沿参考点迭代路径无限回传。训练阶段保留各层预测用于辅助监督；推理阶段只运行到配置指定的 `eval_idx` 并输出该层结果。

```mermaid
flowchart LR
    A[查询 tgt] --> B[查询自注意力]
    B --> C[残差 + LayerNorm]
    C --> D[多尺度可变形交叉注意力]
    M[多尺度 memory] --> D
    R[当前参考框] --> P[参考框位置编码 MLP]
    P --> B
    R --> D
    D --> E[残差 + LayerNorm]
    E --> F[前馈网络 256-1024-256]
    F --> G[残差 + LayerNorm]
    G --> H[分类头]
    G --> I[边界框增量头]
    R --> J[inverse-sigmoid]
    I --> K[增量相加后 sigmoid]
    J --> K
    K -->|下一解码层| R
```

### 11.8 去噪查询组如何接入解码器

训练时，去噪构造器从每张图的 GT 标签和 GT 框生成额外查询：标签可按设定比例随机扰动，框中心和宽高添加噪声。类别经 embedding 映射到 256 维；框经过 inverse-sigmoid 转换后作为参考框输入。

去噪查询拼在正常 Top-K 查询之前，并通过注意力掩码约束可见关系，使不同去噪组不互相借用目标信息，同时阻止正常查询直接访问去噪查询。解码结束后，去噪预测和正常预测按数量拆开，分别进入去噪损失与常规检测损失。这个分支训练时使用，验证和部署时关闭。

```mermaid
flowchart LR
    GT[GT 标签与框] --> NOISE[复制并加入标签/框噪声]
    NOISE --> DN[去噪查询组]
    Q[Top-K 正常查询] --> CAT[拼接查询]
    DN --> CAT
    MASK[注意力掩码隔离查询组] --> DEC[Transformer 解码器]
    CAT --> DEC
    DEC --> SPLIT[按 dn_num_split 拆分输出]
    SPLIT --> DNL[去噪辅助损失]
    SPLIT --> MAIN[正常检测损失]
```

### 11.9 HungarianMatcher 与 SetCriterion

**HungarianMatcher。** 对每张图，matcher 为每个预测查询和每个 GT 计算代价矩阵。当前 focal-loss 配置下，分类代价由目标类别的 sigmoid 概率构造；定位代价包括边界框坐标的 L1 距离和负 GIoU。各代价乘以配置权重后相加，再用线性分配算法求一对一最小总代价匹配。matcher 本身在 `no_grad` 下运行，不通过离散匹配步骤反向传播。

**SetCriterion。** 得到匹配后，SetCriterion 对匹配查询计算分类及框损失。当前 Cityscapes 训练配置的主损失是 VFL、L1 和 GIoU：VFL 的正样本目标分数由匹配预测框与 GT 的 IoU 提供；L1 比较归一化 `(cx,cy,w,h)`；GIoU 衡量框形状和重叠。未匹配查询承担背景分类监督。中间解码层、编码器候选和去噪预测会按配置加入辅助项。

仓库还实现了 ignore/crowd 分类处理：对未匹配预测框，若其相对自身面积与同类别 ignore 框的交并比（IoA）达到阈值，就屏蔽相应类别的 VFL 项；已经匹配到有效 GT 的查询仍保留完整监督。该处理改变损失掩码，不改变推理结构。

```mermaid
flowchart LR
    P[预测查询与 GT] --> COST[分类 + L1 + GIoU 匹配代价]
    COST --> MATCH[Hungarian 一对一匹配]
    MATCH --> POS[匹配查询: VFL + L1 + GIoU]
    MATCH --> NEG[未匹配查询: 背景分类监督]
    IGN[Ignore/Crowd 框] --> IOA[计算未匹配预测与 ignore 框 IoA]
    IOA --> MASK[屏蔽符合条件的分类损失项]
    NEG --> MASK
```

### 11.10 RTDETR 包装器与后处理器

**RTDETR 包装器。** 顶层 `RTDETR.forward` 按顺序调用骨干、编码器和解码器。训练时把 targets 传给解码器，以便构造去噪查询；如果训练配置启用 BRHC，还从 FDCP 编码器取得 D2，并把它附加到输出字典，由训练引擎计算相应约束。普通推理不返回 D2 辅助量。

**后处理器。** 后处理接收最后一层 logits 和归一化框。框先从中心点形式换成角点形式，再乘原图宽高还原像素坐标。Focal-loss 路径对 logits 做 sigmoid，把查询数和类别维展平并取最高分；因此一个查询可能贡献多个类别结果。最终输出标签、分数、框，可按配置执行类别 ID 映射。实现没有 NMS。

```mermaid
flowchart LR
    A[图像] --> B[RTDETR: Backbone]
    B --> C[Encoder]
    C --> D[Decoder]
    T[训练 targets] -.仅训练.-> D
    D --> E[分类 logits 与归一化框]
    E --> F[训练: Matcher + Criterion]
    E --> G[推理: sigmoid 与类别-查询 Top-K]
    G --> H[中心框转角点框]
    H --> I[缩放到原图尺寸并映射类别]
    I --> J[检测结果]
```

