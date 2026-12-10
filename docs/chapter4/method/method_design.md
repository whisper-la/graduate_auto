# 第四章 基于频率解耦任务驱动 Mamba 的红外–可见光目标检测方法

## 4.1 本章总体思路

本章提出频率解耦任务驱动 Mamba（Frequency-Decoupled Task-Driven Mamba，FDT-Mamba），用于红外–可见光目标检测。FDT-Mamba 的红外/可见光卷积特征提取部分采用 WaveMamba 的双流层级组织、卷积结构、通道规模和下采样设置，但不沿用其 WMFB 或改进检测头。跨模态融合由频率解耦任务驱动融合块（Frequency-Decoupled Task-Driven Fusion Block，FDTF Block）完成，检测端采用 YOLOv8 Neck 与解耦检测头。因此，本章的方法创新集中在频率解耦融合与任务驱动状态建模，而非卷积主干。

FDT-Mamba 在双流主干的多个尺度设置“DWT–FDTF–IDWT”频域处理路径。当前尺度的两路空间域特征先由 FDTF 外部的 DWT 分解为低频与高频子带，FDTF 仅接收两组小波子带并执行差异化融合，融合子带最后由 FDTF 外部的单次 IDWT 重建为空间域检测特征。

低频部分采用低频融合（Low-Frequency Fusion，LFF）。LFF 先通过 ICMamba 在两路 $LL$ 子带之间建立数据依赖的跨模态通道联系，但不把双流压缩成单流；任务感知门控（Task-Aware Gate，TAG）根据两路 ICMamba 输出预测当前阶段的 $\alpha_s$；红外和可见光随后分别通过各自的 TDG-SASF Unit 建模任务相关的长距离状态与二维邻域结构。两路深层低频特征再进入双路跨模态融合模块（Dual Cross-Modal Fusion，DCF），通过模态专属 $1\times1$ 卷积门控执行对称跨模态融合，并经 $1\times1$ 卷积输出投影和外层残差得到两路增强低频子带。

高频部分采用高频融合（High-Frequency Fusion，HFF）。HFF 对三对子带进行轻量聚合，通过滑动窗口 Mamba（Sliding-Window Mamba，SW-Mamba）建立重叠窗口内的双向蛇形局部依赖，同时保留无参数 HFE 作为稳健候选，再由 $\alpha_s$ 条件化的门控预测两类候选的融合比例。两路增强低频分别进入下一阶段红外和可见光主干；在当前阶段检测出口，两路低频通过 `Concat + 1×1 Conv` 得到单路融合低频，并与 HFF 输出的共享 $LH/HL/HH$ 子带一起作为 FDTF 的重建子带输出。该子带组在 FDTF 外部经单次 IDWT 恢复为送入 YOLOv8 Neck/检测头的空间域多尺度特征。

TDG-Mamba 是通用 Mamba 写入机制的任务驱动扩展，并用于低频双路状态写入。TAG 作为独立轻量模块，在每个融合阶段分别预测 $\alpha_s$，但不执行跨尺度特征融合；同一阶段的两条低频路径共享该门控。高频 SW-Mamba 使用标准 Mamba，不引入 $B_t^{task}$；$\alpha_s$ 只在高频输出端调节 SW-Mamba 候选与 HFE 候选的融合比例。

本章统一使用以下正式名称：

| 层级 | 正式名称 | 简称/写法 | 功能边界 |
|---|---|---|---|
| 整体方法 | Frequency-Decoupled Task-Driven Mamba | FDT-Mamba | 双流特征提取、频域融合与检测的完整方法 |
| 尺度级频域路径 | DWT–FDTF–IDWT Stage | DWT–FDTF–IDWT | 外部 DWT 分解、子带域融合与外部单次 IDWT 重建 |
| 完整融合块 | Frequency-Decoupled Task-Driven Fusion Block | FDTF Block | 仅在子带域内执行 LFF、HFF 与检测出口低频聚合；不包含 DWT/IDWT |
| 低频融合 | Low-Frequency Fusion | LFF | ICMamba、TAG 与 DCF |
| 高频融合 | High-Frequency Fusion | HFF | 轻量子带聚合、SW-Mamba、HFE 与候选门控 |
| 任务门控 | Task-Aware Gate | TAG | 当前阶段任务位置门控预测，不做跨尺度特征融合 |
| 任务驱动状态单元 | TDG-Mamba + residualized SASF | TDG-SASF Unit | 任务状态写入、长程传播、二维邻域状态融合与观测 |
| 低频深融合模块 | Dual Cross-Modal Fusion | DCF | 双路 TDG-SASF Unit、对称 $1\times1$ 卷积门控、输出投影与外层残差 |
| 高频可学习候选 | Sliding-Window Mamba | SW-Mamba | 重叠窗口、双向蛇形扫描与归一化恢复 |
| 高频稳健候选 | High-Frequency Enhancement | HFE | 沿用 WaveMamba 的绝对值最大系数选择 |

最终低频 `Concat + 1×1 Conv` 和高频轻量子带聚合保持功能性描述，不再额外设置缩写。

---

## 4.2 整体网络流程

### 4.2.1 输入

在尺度 $s$ 上，红外和可见光特征提取分支分别输出：

$$
F_{IR}^{s},F_{RGB}^{s}
\in\mathbb{R}^{B\times C_s\times H_s\times W_s}.
$$

两路特征必须具有相同的 batch、通道数和空间尺寸。若原始主干输出通道数不同，应在执行外部 DWT 之前使用 $1\times1$ 投影完成维度对齐。

### 4.2.2 WaveMamba 同构双流卷积特征提取

FDT-Mamba 采用与 WaveMamba 一致的双流卷积特征提取路径。红外图像和可见光图像分别进入结构同构、参数独立的卷积分支；各阶段的卷积块类型、重复次数、输出通道数和步长设置均按照 WaveMamba 的对应配置复现。两路分支在相同层级输出同形状特征，先经外部 DWT 获得两组小波子带，再将子带送入本章重新设计的 FDTF Block。

因此，主干对比必须遵循以下边界：

- 仅保持 WaveMamba 双流卷积特征提取层的拓扑、通道和下采样设置不变；
- 保持输入尺寸、主干宽度/深度系数和预训练初始化策略不变；
- 不复用 WaveMamba 的 WMFB，改用本章 FDTF Block；
- 不复用 WaveMamba 的改进检测头，FDTF 输出的融合子带经外部 IDWT 生成 $P_3/P_4/P_5$，并送入本方案原有 YOLOv8 Neck 与解耦检测头；
- 不把卷积主干结构计入本文方法创新，只比较融合机制带来的变化；
- 卷积层号、通道数和张量尺寸按照 WaveMamba 双流特征提取路径映射，检测端结构独立配置。

其阶段关系可概括为：

$$
\left(F_{IR}^{s},F_{RGB}^{s}\right)
=
\left(
\mathcal B_{IR}^{s}(X_{IR}^{s}),
\mathcal B_{RGB}^{s}(X_{RGB}^{s})
\right),
$$

其中 $\mathcal B_{IR}^{s}$ 与 $\mathcal B_{RGB}^{s}$ 具有相同卷积拓扑但参数独立；FDTF 只改变同尺度双流特征之间的融合与递进方式。

### 4.2.3 尺度级 DWT–FDTF–IDWT 融合流程

尺度 $s$ 上的处理路径固定为“外部 DWT 分解—FDTF 子带域融合—外部 IDWT 重建”。其中，第 1 步和第 9 步不属于 FDTF Block，FDTF 本体对应第 2–8 步：

1. **FDTF 外部：**$F_{IR}^{s}$ 与 $F_{RGB}^{s}$ 分别进行一级 DWT，得到各自的 LL/LH/HL/HH 子带；
2. LFF 对两路 $LL$ 子带执行 ICMamba，保持 $\widetilde F_{LL,s}^{IR}$ 与 $\widetilde F_{LL,s}^{RGB}$ 两路输出；
3. 独立 TAG 模块 $\operatorname{TAG}_s$ 根据两路 ICMamba 输出预测当前阶段共享门控 $\alpha_s$；
4. 红外和可见光低频特征分别进入各自的 TDG-SASF Unit，得到 $E_{L,s}^{IR}$ 与 $E_{L,s}^{RGB}$；
5. DCF 通过模态专属 $1\times1$ 卷积门控对两路深层状态特征执行对称跨模态融合；两个结果分别经过 $1\times1$ 卷积输出投影，并与对应 ICMamba 输出执行无 LayerScale 的外层残差，得到 $\widehat F_{LL,s}^{IR}$ 与 $\widehat F_{LL,s}^{RGB}$；
6. HFF 对三对子带进行共享轻量聚合，并行产生 SW-Mamba 候选和 HFE 候选，再由 $\alpha_s$ 条件化的门控执行候选融合；
7. 两路增强低频分别进入红外和可见光主干的下一阶段，在下一融合位置重新预测 $\alpha_{s+1}$；
8. 在当前阶段的最终检测输出端，将两路增强低频沿通道维拼接，并通过 $1\times1$ 卷积压缩为融合低频 $F_{LL,s}^{fus}$；
9. **FDTF 外部：**$F_{LL,s}^{fus}$ 与共享高频三子带共同经过一次 IDWT，得到空间域融合特征 $P_s$；
10. 多阶段输出 $\{P_3,P_4,P_5\}$ 按尺度送入 YOLOv8 Neck 与解耦检测头。

### 4.2.4 输出

尺度 $s$ 的 FDTF 具有两类子带域输出。第一类是继续传递给双流主干的两路增强低频：

$$
\widehat F_{LL,s}^{IR},\widehat F_{LL,s}^{RGB}
\in\mathbb{R}^{B\times C_s\times\frac{H_s}{2}\times\frac{W_s}{2}}.
$$

第二类是供外部 IDWT 使用的四子带重建组：

$$
\mathcal S_s^{fus}
=
\left\{
F_{LL,s}^{fus},
\widehat F_{LH,s},
\widehat F_{HL,s},
\widehat F_{HH,s}
\right\}.
$$

因此，FDTF 的正式接口为：

$$
\operatorname{FDTF}_s
\left(
\mathcal S_{IR}^{s},
\mathcal S_{RGB}^{s}
\right)
=
\left(
\widehat F_{LL,s}^{IR},
\widehat F_{LL,s}^{RGB},
\mathcal S_s^{fus}
\right).
$$

空间域检测特征由 FDTF 外部的 IDWT 生成：

$$
P_s
=
\operatorname{IDWT}
\left(
F_{LL,s}^{fus},
\widehat F_{LH,s},
\widehat F_{HL,s},
\widehat F_{HH,s}
\right)
\in\mathbb{R}^{B\times C_s\times H_s\times W_s},
$$

其中：

$$
F_{LL,s}^{fus}
=
\operatorname{Conv}_{1\times1}^{s}
\left(
\operatorname{Concat}_{C}
\left[
\widehat F_{LL,s}^{IR},
\widehat F_{LL,s}^{RGB}
\right]
\right).
$$

这里的低频合并只发生在 FDTF 的检测子带出口，不改变两路低频继续进入各自主干的路径。高频保持单组共享输出，不复制为两个模态；$P_s$ 是尺度级 DWT–FDTF–IDWT 路径的输出，而不是 FDTF 的直接输出。

### 4.2.5 整体流程图

```text
WaveMamba同构红外卷积主干 ─→ F_IR^s  ─→ DWT ─→ {LL_IR,LH_IR,HL_IR,HH_IR}
WaveMamba同构可见光卷积主干 → F_RGB^s ─→ DWT ─→ {LL_RGB,LH_RGB,HL_RGB,HH_RGB}
                                  │
                    ┌─────────────┴─────────────┐
                    │                           │
                    ▼                           ▼
       LFF：ICMamba保持双流          HFF：轻量聚合 → 重叠窗口
          │                │             SW-Mamba ∥ HFE
          └──→ TAG_s → α_s ───────────→ 候选门控
          │                │
          ▼                ▼
 红外TDG-SASF Unit  可见光TDG-SASF Unit
          │                │
       E_L,IR^s         E_L,RGB^s
          │                │
          └──────→ DCF ←────────┘
                 对称Linear门控深融合
          │                │
   Linear + 外层残差  Linear + 外层残差
          │                │
      LL̂_IR^s         LL̂_RGB^s
        │    └────────┬────────┘    │
        │             ▼             │
        │       Concat(C) + 1×1 Conv│
        │             │             │
        │          LL_fus^s         │
        │             │             │
        │     与共享 LĤ/HL̂/HĤ    │
        │             ▼             │
        │          单次 IDWT        │
        │             │             │
        │            P_s            │
        │             │             │
        │   YOLOv8 Neck/解耦检测头   │
        ▼                           ▼
   红外下一主干阶段             可见光下一主干阶段
        └────→ 下一融合阶段重新预测 α_(s+1) ←────┘
```

![](../figures/fig_4_2_overall_architecture_side_interaction_v7.png)

*图 4-2 FDT-Mamba 整体网络架构*

---

## 4.3 基础改进算子：TDG-Mamba 任务驱动 Mamba

TDG-Mamba（Task-Driven Gain Mamba，任务驱动增益 Mamba）是对通用选择性 Mamba 单元写入机制的改进。该算子不绑定 SS2D、二维四方向扫描、检测尺度或具体模态分支；序列构造与恢复由承载 TDG-Mamba 的外部扫描模块负责。在 FDT-Mamba 中，TDG-Mamba 被用于 LFF 的双路低频空间状态建模。

### 4.3.1 设计动机

标准 Mamba 的选择性状态写入由当前输入动态决定，但没有显式接收下游任务提供的“哪些序列位置更重要”这一监督。TDG-Mamba 在保留基线输入相关写入的基础上，增加一项由任务门控控制的残差写入，使状态更新能够根据当前任务调整不同序列位置的信息注入强度。

TDG-Mamba 只改造选择性扫描中的状态写入系数 $B_t$，不重新定义状态转移矩阵 $A$、观测参数 $C$、跳连参数 $D^{skip}$ 和离散化过程。因此，该模块是对标准 Mamba 写入端的残差式扩展，而不是一种新的扫描方式。

### 4.3.2 标准选择性状态空间模型

对任意一条输入序列，统一采用以下记号：

- $x_t\in\mathbb{R}^{C_m}$：时刻 $t$ 的输入特征；
- $h_t\in\mathbb{R}^{C_m\times N}$：状态；
- $C_m$：Mamba 内部特征维度；
- $N$：状态维度；
- $B_t\in\mathbb{R}^{N}$：由当前输入动态生成的状态注入系数；
- $\bar A_t,\bar B_t$：经步长 $\Delta_t$ 离散化后的参数。

抽象的逐通道状态更新为：

$$
h_{t,d,n}
=
\bar A_{t,d,n}h_{t-1,d,n}
+
\bar B_{t,n}x_{t,d},
$$

$$
y_{t,d}
=
\sum_{n=1}^{N}C_{t,n}h_{t,d,n}
+
D_d^{skip}x_{t,d}.
$$

具体实现沿用最终选定的 Mamba selective-scan 内核及其张量布局。TDG-Mamba 只替换送入扫描内核的 $B_t$ 序列。

### 4.3.3 任务驱动残差写入

基线分量和任务分量均由当前输入动态生成：

$$
B_t^{base}=W_{base}x_t,
\qquad
B_t^{task}=W_{task}x_t.
$$

TDG-Mamba 的核心定义为：

$$
\boxed{
B_t^{TDG}
=
B_t^{base}
+
\alpha_tB_t^{task}
}.
$$

离散化过程仍采用基线实现：

$$
\bar B_t^{TDG}
=
\operatorname{Discretize}
\left(
A,B_t^{TDG},\Delta_t
\right).
$$

状态更新相应变为：

$$
h_{t,d,n}
=
\bar A_{t,d,n}h_{t-1,d,n}
+
\bar B_{t,n}^{TDG}x_{t,d}.
$$

三个分量的定义固定如下：

| 分量 | 作用 | 初始化 |
|---|---|---|
| $B_t^{base}$ | 保留基线 Mamba 的通用输入相关写入 | 加载基线权重 |
| $B_t^{task}$ | 学习上层任务相关的残差写入 | 零初始化 |
| $\alpha_t$ | 控制任务残差写入的序列位置强度 | 门控输出偏置初始化为 $-2$ |

$B_t^{task}=W_{task}x_t$ 是输入投影生成的状态注入系数，而不是最终写入状态的完整张量。selective-scan 内核还会把它与各通道输入 $x_{t,d}$ 按合法维度广播组合，外部实现不能无维度说明地再次计算 `B_task(x) * x`。

### 4.3.4 任务门控生成

任务门控回答的问题是：

> 当前序列位置是否应该增强任务相关的状态写入？

设输入序列为：

$$
X=[x_1,x_2,\ldots,x_L]
\in\mathbb{R}^{B\times L\times C_m}.
$$

与该序列位置对齐的任务上下文记为：

$$
G=[g_1,g_2,\ldots,g_L]
\in\mathbb{R}^{B\times L\times C_g}.
$$

任务门控定义为：

$$
\alpha
=
\sigma\left(G_\alpha(G)\right),
\qquad
\alpha\in[0,1]^{B\times L\times1}.
$$

其中 $G_\alpha$ 是轻量门控预测器。任务上下文 $G$ 可以来自 Mamba 输入本身，也可以来自与输入位置对齐的上游条件特征。FDT-Mamba 使用 TAG 根据两路 ICMamba 输出预测门控，并将 $\alpha_s$ 按相同空间顺序展开为 TDG-Mamba 的序列门控。为保持严格前馈，$G$ 不读取当前模块之后才产生的特征或推理阶段不可获得的 GT 信息。

如果没有独立任务上下文，最简形式直接令：

$$
G=X,\qquad
\alpha=\sigma\left(G_\alpha(X)\right).
$$

训练时，任务标签需要按照当前序列的构造规则排列成监督序列：

$$
M=[m_1,m_2,\ldots,m_L]
\in[0,1]^{B\times L\times1}.
$$

对于目标检测任务，$M$ 可以由目标框生成二维软掩码后，再按照外部扫描模块的序列顺序展开；对于其他任务，则使用与其序列位置语义相匹配的监督信号。监督序列的构造属于任务适配层，不属于 TDG-Mamba 状态更新公式本身。

门控监督保持为：

$$
L_{\alpha}
=
L_{\mathrm{FocalBCE}}(\alpha,M)
+
\eta L_{\mathrm{Dice}}(\alpha,M).
$$

Focal BCE 缓解重要位置与非重要位置的数量失衡，Dice 项约束门控与任务监督的序列重叠。推理时 $\alpha$ 完全由可用特征预测，不使用监督标签。

### 4.3.5 序列对齐约束

TDG-Mamba 不规定输入序列如何从原始数据构造，但要求输入、门控和监督在序列维严格对齐：

$$
\operatorname{Index}(x_t)
=
\operatorname{Index}(\alpha_t)
=
\operatorname{Index}(m_t).
$$

如果外部模块采用普通一维顺序，TDG-Mamba 直接沿该顺序处理。如果外部模块采用二维、反向、通道或多方向扫描，则必须先使用完全相同的排列操作构造 $X$、$\alpha$ 和 $M$，再调用 TDG-Mamba；扫描结果如何恢复也由外部模块负责。

当 TDG-Mamba 被嵌入多方向扫描结构时，外部封装负责 `scan-expand/merge`；TDG-Mamba 本身只接收一条合法序列并执行：

$$
B_t^{TDG}
=
B_t^{base}
+
\alpha_tB_t^{task}.
$$

### 4.3.6 输入与输出接口

TDG-Mamba 的通用接口为：

$$
X\in\mathbb{R}^{B\times L\times C_m},
\quad
G\in\mathbb{R}^{B\times L\times C_g}
\xrightarrow{\operatorname{TDG\text{-}Mamba}}
Y\in\mathbb{R}^{B\times L\times C_m}.
$$

如果门控由模块内部直接读取 $X$ 生成，则接口可简化为：

$$
X
\xrightarrow{\operatorname{TDG\text{-}Mamba}}
(Y,\alpha).
$$

模块的输入输出序列长度和特征维度均保持不变。它不负责二维特征展开、通道交错、多方向复制或序列恢复，这些操作由载体模块完成。

### 4.3.7 初始化与基线等价性

TDG 保持以下初始化规则：

1. $W_{base}$ 从训练好的基线模型加载；
2. $W_{task}$ 使用零初始化；
3. 门控输出层偏置初始化为 $-2$，使初始 $\alpha\approx0.119$；
4. TDG-Mamba 基本单元不包含额外辅助头。

当 $W_{task}=0$ 时：

$$
B_t^{TDG}=B_t^{base}.
$$

因此，在输入、状态参数和扫描顺序完全相同的条件下，TDG-Mamba 在数值误差范围内与原 Mamba 单元行为一致。单元级测试通过比较 $W_{task}=0$ 时两者的输出来验证这一性质。

### 4.3.8 训练目标

TDG-Mamba 的训练目标为：

$$
L_{v1}
=
L_{task}
+
\lambda_{\alpha}L_{\alpha}.
$$

其中 $L_{task}$ 表示上层任务的主损失。若用于目标检测，则 $L_{task}=L_{det}$；若用于其他任务，则替换为对应任务损失。$L_{task}$ 通过主网络训练 $W_{task}$，$L_\alpha$ 直接训练门控预测器。

TDG-Mamba 不包含辅助扫描、辅助分类头、写入能量正则或 LQR 相关损失，其训练目标仅由上层任务损失和门控监督构成。

### 4.3.9 训练与推理路径

训练阶段：

```text
输入序列 X / 任务上下文 G
        ├─→ 门控预测器 → α → L_α
        └─→ TDG-Mamba：B_base + α·B_task
                            ↓
                        上层任务网络
                            ↓
                          L_task
```

推理阶段：

```text
输入序列 X / 可用任务上下文 G
        ↓
预测 α
        ↓
TDG-Mamba：B_base + α·B_task
        ↓
上层网络
```

推理时保留门控预测器、$W_{task}$ 和 TDG-Mamba 主扫描，不计算 $L_\alpha$，也不需要监督序列 $M$。

### 4.3.10 技术作用

TDG 的设计目标是：

1. 保留基线 Mamba 的通用状态写入能力；
2. 为上层任务增加一条受序列门控调节的残差写入路径；
3. 通过任务监督让门控显式学习不同序列位置的重要性；
4. 通过零初始化保持模块接入时的基线等价性；
5. 兼容一维、二维、通道或其他序列组织方式；
6. 推理阶段不依赖监督标签。

该机制在保持基线写入路径的同时，为任务相关状态注入提供了显式、可监督的残差控制通道。

---

## 4.4 基础低频算子定义：ICMamba

### 4.4.1 模块定位与设计动机

本节先独立定义 ICMamba 算子，实际前向顺序以 4.6 节的低频支路为准。ICMamba（Interleaved Cross-Modal Channel Mamba，交错式跨模态通道 Mamba）位于 DWT 之后的低频支路入口。它只接收红外和可见光的 $LL$ 子带，在低频通道维完成数据依赖的跨模态交互，并把两路增强特征分别送入独立任务门控和双路 TDG-SASF Unit 路径。

固定 Channel Swapping 只能按照预定义规则交换部分通道，无法根据当前图像内容改变交换关系。ICMamba 将两种模态的对应通道组织为一条交错序列，并使用双向选择性状态空间扫描建模整条通道序列，使每条输出分支在保留自身模态表征的同时获得另一模态的通道信息。

ICMamba 在本方案中只承担**低频入口通道交互**，不处理 $LH/HL/HH$ 高频子带，也不把两路 $LL$ 特征压缩为单路。其输出仍为红外主导和可见光主导的两路增强特征，分别保留各自模态身份。

### 4.4.2 输入与输出

在尺度 $s$ 上，两路 DWT 低频子带及 ICMamba 输出为：

$$
F_{LL,IR}^{s},F_{LL,RGB}^{s},
\widetilde F_{LL,IR}^{s},\widetilde F_{LL,RGB}^{s}
\in
\mathbb{R}^{B\times C_s\times H_s'\times W_s'},
\qquad H_s'=H_s/2,\quad W_s'=W_s/2.
$$

模块满足以下接口约束：

- 输入和输出均使用 BCHW；
- 两路输入形状必须完全一致；
- ICMamba 不改变通道数和空间分辨率；
- 单模态通道宽度为 $C_s$；
- RGB–IR 交错后的扫描长度为 $2C_s$；
- 输出按模态身份拆回两路，并分别保留自身残差；
- 两路输出不在 ICMamba 末端直接相加、拼接或压缩，而是继续进入各自低频路径。

### 4.4.3 双模态通道对齐

为减少红外和可见光通道基底不一致的问题，先分别进行可学习的通道投影：

$$
X_{IR}^{s}
=
\phi_{IR}^{s}(F_{LL,IR}^{s}),
\qquad
X_{RGB}^{s}
=
\phi_{RGB}^{s}(F_{LL,RGB}^{s}),
$$

其中 $\phi_{IR}^{s}$ 和 $\phi_{RGB}^{s}$ 均保持形状不变，并采用：

```text
Pre-Norm → 1×1 Input Projection → SiLU
```

当 Channel Mamba 内核已经包含 Pre-Norm 和输入投影时，外部不重复计算，完整前向路径只保留一次输入投影。

### 4.4.4 通道序列构造

ICMamba 将每个空间位置的响应保留下来，并把原通道轴变为选择性扫描的序列轴：

$$
X_m^{ch}
=
\operatorname{Unsqueeze}
\left[
\operatorname{Transpose}
\left(
\operatorname{Flatten}_{HW}(X_m^s)
\right)
\right],
$$

$$
X_m^{ch}
\in
\mathbb{R}^{B\times H_s'W_s'\times1\times C_s},
\qquad
m\in\{IR,RGB\}.
$$

随后在通道扫描展开阶段构造交错序列：

$$
U^s
=
[IR_1,RGB_1,IR_2,RGB_2,\ldots,IR_{C_s},RGB_{C_s}],
$$

$$
U^s
\in
\mathbb{R}^{B\times H_s'W_s'\times2C_s}.
$$

从 0 开始计数时：

- 偶数序列位置属于红外分支；
- 奇数序列位置属于可见光分支。

该顺序使配对通道在序列中相邻。这里的“配对”只表示对齐投影后的索引对应关系，不预设原始两分支的第 $c$ 个通道天然具有相同语义。

### 4.4.5 双向通道选择性扫描

正向通道序列为：

$$
U^{\rightarrow}
=
[IR_1,RGB_1,\ldots,IR_{C_s},RGB_{C_s}],
$$

反向通道序列为：

$$
U^{\leftarrow}
=
\operatorname{Flip}(U^{\rightarrow}).
$$

两个方向分别执行选择性状态转移：

$$
h_t=\bar A_t h_{t-1}+\bar B_tu_t,
$$

$$
y_t=C_th_t+D^{skip}u_t.
$$

其中 $\bar B_t$、$C_t$ 与 $\Delta_t$ 根据当前通道序列动态生成。反向输出先翻转回正向索引：

$$
\widehat Y^{\leftarrow}
=
\operatorname{Flip}(Y^{\leftarrow}),
$$

再与正向输出求和：

$$
Y^{bi}
=
Y^{\rightarrow}
+
\widehat Y^{\leftarrow}.
$$

本方案固定采用通道轴正向和反向两个方向，即 $K=2$，不在 ICMamba 内执行二维空间四方向扫描。

### 4.4.6 双流拆分与残差输出

双向输出按照交错索引拆回两种模态：

$$
Y_{IR}^{seq}
=
Y^{bi}[:,:,0::2],
$$

$$
Y_{RGB}^{seq}
=
Y^{bi}[:,:,1::2].
$$

两个分支分别进行输出投影，并与各自的 ICMamba 输入做残差连接：

$$
\widetilde X_{IR}^{ch}
=
X_{IR}^{ch}
+
\operatorname{Proj}_{IR}(Y_{IR}^{seq}),
$$

$$
\widetilde X_{RGB}^{ch}
=
X_{RGB}^{ch}
+
\operatorname{Proj}_{RGB}(Y_{RGB}^{seq}).
$$

恢复 BCHW 后得到：

$$
\widetilde F_{LL,IR}^{s},
\widetilde F_{LL,RGB}^{s}
=
\operatorname{ICMamba}
\left(
F_{LL,IR}^{s},F_{LL,RGB}^{s}
\right).
$$

分支内残差用于保留各自的基础模态表征，使模块学习跨模态通道残差，而不是从随机初始化开始重建全部特征。

### 4.4.7 与 DWT、TAG 和双路低频路径的接口

ICMamba 位于 DWT 之后，只处理两路 $LL$ 子带。其前后边界固定为：

```text
F_IR^s, F_RGB^s
     ↓          ↓
    DWT        DWT
     ↓          ↓
 F_LL,IR^s  F_LL,RGB^s
        \      /
         ICMamba
        /       \
F̃_LL,IR^s  F̃_LL,RGB^s
      │             │
      ├────→ TAG_s ┤
      │        ↓α_s │
      ▼             ▼
红外TDG-SASF Unit   可见光TDG-SASF Unit
      │             │
      └─→ 对称Linear门控深融合 ←─┘
      │             │
输出Linear+残差  输出Linear+残差
      │             │
 F̂_LL,IR^s     F̂_LL,RGB^s
```

因此 ICMamba 不影响高频支路的原始 DWT 子带；$LH/HL/HH$ 直接进入高频轻量聚合、SW-Mamba 与 HFE 并行路径。

### 4.4.8 训练、推理与实现约束

ICMamba 位于网络主路径中，不增加独立监督头或损失。其参数通过最终任务损失端到端更新，训练和推理阶段均保留该模块。

ICMamba 的输入投影采用 Mamba 基线初始化，输出投影采用较小方差初始化。双向通道扫描保留两个分支各自的残差，不增加独立辅助头或损失。

设通道扫描长度为 $L_c=2C_s$、每个通道位置携带的空间特征维为 $D_c=H_s'W_s'$、状态维为 $N_c$，选择性扫描的主要计算量级为：

$$
\mathcal O(BD_cL_cN_c)
=
\mathcal O
\left(
BH_s'W_s'\cdot2C_s\cdot N_c
\right).
$$

双向扫描使扫描项约增加一倍，但不构造通道自注意力所需的 $(2C_s)\times(2C_s)$ 关系矩阵。实际参数量、FLOPs、延迟和显存仍须由代码实测，不能在实验前声称 ICMamba 一定比 `Channel Swapping + VSS` 更高效。

由于 Channel Mamba 的内部特征维绑定 $H_s'W_s'$，各融合尺度分别实例化对应空间尺寸的参数。动态输入分辨率通过与空间尺寸无关的投影设计或尺度专属参数实现，并保留合法的尺寸断言。

实现时至少验证：

- BCHW 与 $[B,H_s'W_s',1,C_s]$ 的 reshape 往返；
- 交错序列长度严格等于 $2C_s$；
- 正向、反向输出对齐后再求和；
- 偶数位置拆回红外，奇数位置拆回可见光；
- 两个分支分别做自身残差；
- ICMamba 两路输出可以无形状变换地分别送入 TAG 和双路 TDG-SASF Unit；
- forward、backward、AMP和梯度非零测试；
- 参数量、FLOPs、延迟和峰值显存实测。

ICMamba 的位置固定为“DWT 之后、TAG 与双路 TDG-SASF Unit 之前”。

---

## 4.5 DWT–FDTF–IDWT 尺度级频域外壳

### 4.5.1 设计动机

空间域特征同时混合了大尺度主体结构、局部边缘纹理和高频噪声，直接采用同一种算子进行融合，难以针对不同频率成分采用差异化策略。因此，尺度级频域路径首先通过离散小波变换（Discrete Wavelet Transform，DWT）把两路输入特征分解为低频和高频子带，再由 FDTF 在小波域内完成融合，最后通过逆离散小波变换（Inverse Discrete Wavelet Transform，IDWT）恢复到原始空间分辨率。

DWT 和 IDWT 分别构成 FDTF 外部的分析与重建接口，FDTF 位于二者之间且仅在子带域工作。因此，“DWT–FDTF–IDWT”共同组成尺度级频域外壳，但 DWT 和 IDWT 不属于 FDTF Block 的内部算子。

### 4.5.2 输入与输出

本方案中，DWT 的两路输入固定为双流特征提取分支输出：

$$
F_{IR}^{s},
F_{RGB}^{s}
\in\mathbb{R}^{B\times C\times H\times W}.
$$

为使后续小波公式保持紧凑，本节记：

$$
F_A:=F_{IR}^{s},
\qquad
F_B:=F_{RGB}^{s}.
$$

要求：

- 两路输入具有相同的 batch、通道数和空间尺寸；
- $H$ 和 $W$ 默认为偶数；
- DWT 对每个通道独立执行，不在变换阶段混合通道；
- 送入任一 IDWT 的四个子带必须具有相同形状和固定顺序。

经过外部 DWT 与 FDTF 融合后，两路增强低频继续作为双流主干的递进特征；在当前阶段的检测子带出口，两路低频在 FDTF 内部通过 `Concat + 1×1 Conv` 聚合为单路融合低频：

$$
F_{LL,s}^{fus}
\in\mathbb{R}^{B\times C\times\frac H2\times\frac W2}.
$$

融合低频与单组共享高频子带组成一套合法 IDWT 输入，最终得到当前尺度的单路空间域检测特征：

$$
P_s\in\mathbb{R}^{B\times C\times H\times W}.
$$

因此，FDTF 输出“两路递进低频 + 一组重建子带”；外部 IDWT 只对重建子带执行一次空间域恢复，不使用双流空间域回注接口。

### 4.5.3 模块结构

尺度级结构固定为：

```text
输入特征 F_A [B,C,H,W] ─→ DWT ─→ {LL_A,LH_A,HL_A,HH_A} ─┐
                                                            ├→ FDTF Block（仅子带域）
输入特征 F_B [B,C,H,W] ─→ DWT ─→ {LL_B,LH_B,HL_B,HH_B} ─┘
                                                            │
                                  ┌─────────────────────────┴────────────────────────┐
                                  ▼                                                  ▼
                         LFF → LL̂_A、LL̂_B                 HFF → 共享高频 LĤ、HL̂、HĤ
                               │        │                                    │
                 分别进入下一双流主干阶段                         │
                               │        └────────────┐                       │
                               └─────────────────────┤                       │
                                                     ▼                       │
                                          Concat(C) + 1×1 Conv               │
                                                     │                       │
                                                 LL_fus^s                    │
                                                     └───────────┬───────────┘
                                                                 ▼
                                                        外部单次 IDWT
                                                                 │
                                                                 ▼
                                                    P_s → YOLOv8 Neck/Head
```

本节固定四个边界：

1. 两路空间域输入分别经过 FDTF 外部的 DWT；
2. FDTF 以两组 DWT 子带为输入，内部仅包含 LFF、HFF 和检测出口低频聚合；
3. FDTF 输出两路增强低频以及一组由融合低频和共享高频构成的重建子带；
4. 重建子带只在 FDTF 外部执行一次 IDWT，得到当前尺度的 $P_s$。

LFF 与 HFF 不共享主体参数；二者的具体执行顺序和接口由 4.6 节固定。

### 4.5.4 前向计算过程

完整前向过程按照以下顺序执行。

**第一步：外部小波分解。**分别对两路输入进行一级二维 DWT：

$$
\mathcal S_A
=
\operatorname{DWT}(F_A)
=
\{F_{LL}^{A},F_{LH}^{A},F_{HL}^{A},F_{HH}^{A}\},
$$

$$
\mathcal S_B
=
\operatorname{DWT}(F_B)
=
\{F_{LL}^{B},F_{LH}^{B},F_{HL}^{B},F_{HH}^{B}\}.
$$

每个子带的形状均为：

$$
F_{\omega}^{m}
\in
\mathbb{R}^{B\times C\times\frac H2\times\frac W2},
\qquad
\omega\in\{LL,LH,HL,HH\},
\quad
m\in\{A,B\}.
$$

**第二步：FDTF 子带域融合。**将两路子带送入 FDTF 内由 LFF 与 HFF 构成的双频融合路径：

$$
\left(
\widehat F_{LL}^{A},
\widehat F_{LL}^{B},
\widehat{\mathcal H}
\right)
=
\mathcal F_{\theta}
\left(
\mathcal S_A,\mathcal S_B
\right),
$$

$$
\widehat{\mathcal H}
=
\{
\widehat F_{LH},
\widehat F_{HL},
\widehat F_{HH}
\}.
$$

这里 $\mathcal F_\theta$ 仅表示 FDTF 内部 LFF/HFF 两条双频分支的子带域映射，完整 FDTF 接口还包含第三步的低频聚合。DWT 不属于该映射。两个低频输出和三个共享高频输出均保持：

$$
\widehat F_{\omega}
\in
\mathbb{R}^{B\times C\times\frac H2\times\frac W2}.
$$

**第三步：FDTF 检测出口低频聚合。**只在当前阶段的检测子带出口沿通道维拼接两路增强低频，并用 $1\times1$ 卷积恢复通道数：

$$
F_{LL,s}^{fus}
=
\operatorname{Conv}_{1\times1}^{s}
\left(
\operatorname{Concat}_{C}
\left[
\widehat F_{LL}^{A},
\widehat F_{LL}^{B}
\right]
\right).
$$

若两个低频输入均为 $C$ 通道，则拼接结果为 $2C$ 通道，$1\times1$ 卷积执行 $2C\rightarrow C$ 的可学习压缩。该聚合层不作用于返回双流主干的原始两路低频张量。聚合后，FDTF 形成供外部 IDWT 使用的重建子带组：

$$
\mathcal S_s^{fus}
=
\left\{
F_{LL,s}^{fus},
\widehat F_{LH,s},
\widehat F_{HL,s},
\widehat F_{HH,s}
\right\}.
$$

**第四步：FDTF 外部单路逆小波重建。**融合低频与共享高频共同经过一次 IDWT：

$$
P_s
=
\operatorname{IDWT}
\left(
F_{LL,s}^{fus},
\widehat F_{LH,s},
\widehat F_{HL,s},
\widehat F_{HH,s}
\right).
$$

整个检测输出路径可以抽象写为：

$$
\boxed{
P_s
=
\operatorname{IDWT}
\left[
\mathcal A_{LL}
\left(
\widehat F_{LL}^{A},
\widehat F_{LL}^{B}
\right),
\widehat{\mathcal H}
\right],
\qquad
\mathcal A_{LL}
=
\operatorname{Conv}_{1\times1}\circ\operatorname{Concat}_{C}
}.
$$

### 4.5.5 数学定义

本方案采用一级二维正交 Haar 小波。分析低通和高通滤波器定义为：

$$
L=\frac{1}{\sqrt2}[1,1],
\qquad
H=\frac{1}{\sqrt2}[1,-1].
$$

通过二维可分离滤波构造四个核：

$$
K_{LL}=L^{\mathsf T}L,
\qquad
K_{LH}=L^{\mathsf T}H,
$$

$$
K_{HL}=H^{\mathsf T}L,
\qquad
K_{HH}=H^{\mathsf T}H.
$$

对任意输入特征 $F$，四个子带通过逐通道卷积和步长为 2 的下采样得到：

$$
F_{\omega}
=
\left(
F*_{\mathrm{dw}}K_{\omega}
\right)\downarrow_2,
\qquad
\omega\in\{LL,LH,HL,HH\}.
$$

四个子带的典型含义为：

| 子带 | 主要信息 |
|---|---|
| $LL$ | 平滑主体、全局结构和低频语义 |
| $LH$ | 一个方向上的局部变化与边缘 |
| $HL$ | 与 $LH$ 正交方向上的局部变化与边缘 |
| $HH$ | 对角细节、细粒度纹理及部分高频噪声 |

IDWT 使用与分析滤波器匹配的合成滤波器，对四个子带分别进行 2 倍上采样和逐通道重建，再将结果相加：

$$
\operatorname{IDWT}
\left(
\widehat F_{LL},
\widehat F_{LH},
\widehat F_{HL},
\widehat F_{HH}
\right)
=
\sum_{\omega}
\left(
\widehat F_{\omega}\uparrow_2
\right)
*_{\mathrm{dw}}
\widetilde K_{\omega}.
$$

对于正交 Haar 小波，分析核与合成核相互匹配。由于深度学习库中的 `Conv2d` 通常实现互相关而非严格数学卷积，具体核的翻转方式、子带符号和排列顺序必须以代码的往返重建测试为准，不能只依赖公式直觉。

### 4.5.6 技术作用

该频域外壳具有以下作用：

1. **显式频率分解**：把低频主体结构与高频边缘细节分开表示；
2. **为融合模块提供结构化输入**：LFF 与 HFF 分别处理不同频率子带；
3. **降低子带空间尺寸**：每个子带的高宽减半，从而降低融合阶段的空间序列长度；
4. **恢复检测接口**：IDWT 将当前尺度的融合子带恢复到 $B\times C\times H\times W$，形成可直接送入 YOLOv8 Neck/Head 的空间域特征；
5. **保持接口模块化**：融合算子在固定 DWT 输入和 IDWT 输出契约下独立实现。

DWT/IDWT 本身不完成跨输入融合，也不自动保证检测性能提升。它们的作用是提供可逆的频率表示与重建路径；最终效果取决于中间融合模块是否能够有效处理不同子带。

### 4.5.7 可逆性与实现约束

在不经过融合模块、直接将原始子带送回 IDWT 时，应满足：

$$
\operatorname{IDWT}
\left(
\operatorname{DWT}(F)
\right)
\approx F.
$$

工程实现必须先完成以下测试：

- 偶数高宽下的 DWT–IDWT 往返误差；
- 四个子带顺序固定为 `LL, LH, HL, HH`；
- DWT 和 IDWT 使用完全匹配的归一化系数；
- 不允许 DWT 隐式 padding、IDWT 静默裁剪；
- FP32 与混合精度下分别验证重建误差；
- 验证梯度能够从 $P_s$ 反向传播到低频聚合层、低频双路、高频共享子带、ICMamba 和两路特征提取分支。

对于奇数高宽输入，DWT 前采用显式 padding，IDWT 后按记录的边界裁剪回原尺寸。

### 4.5.8 频域外壳与双频融合核心的接口

频域外壳与 FDTF 通过以下映射连接：

$$
\mathcal F_{\theta}:
\left(
\mathcal S_A,\mathcal S_B
\right)
\longrightarrow
\left(
\widehat F_{LL}^{A},
\widehat F_{LL}^{B},
\mathcal S_s^{fus}
\right).
$$

LFF 使用 ICMamba、TAG、双路 TDG-SASF Unit 与 DCF，并将两路增强低频分别送入下一双流主干阶段；HFF 使用 SW-Mamba、HFE 与 $\alpha_s$ 条件门控，输出一组共享高频子带。两路增强低频在 FDTF 的检测出口通过 `Concat + 1×1 Conv` 聚合，并与共享高频组成 $\mathcal S_s^{fus}$。LFF、HFF 和该低频聚合共同构成完整 FDTF Block；DWT 与用于生成 $P_s$ 的 IDWT 均位于 FDTF 外部。

---

## 4.6 频率解耦任务驱动融合块（FDTF Block）

### 4.6.1 设计动机

FDTF Block 接收由外部 DWT 生成的两组同尺度小波子带，在子带域内执行 LFF/HFF 差异化融合与检测出口低频聚合。该模块不包含 DWT 或 IDWT，也不直接输出空间域特征 $P_s$；其作用是输出两路增强低频与一组供外部 IDWT 重建的融合子带。FDTF 不对所有子带使用统一算子，而是根据主体语义和局部细节的不同信息属性实施差异化处理。

LFF 面向低频 $LL$ 子带承载的目标整体轮廓、大尺度场景结构和平滑语义，采用“ICMamba双流通道交互—TAG任务位置感知—双路TDG-SASF Unit—DCF对称门控深融合—双路残差输出”的结构。ICMamba 完成交错式跨模态通道交互后，红外与可见光特征仍保持两条路径，在低频主处理过程中不进行 `Concat`、轻量压缩或单路化。TAG 根据当前阶段的两路 ICMamba 输出预测共享空间门控 $\alpha_s$；两条路径随后使用各自的 TDG-SASF Unit 学习模态专属状态，DCF 再通过模态专属 $1\times1$ 卷积门控完成深层跨模态融合。只有在当前阶段的最终检测出口，两路增强低频才通过 `Concat + 1×1 Conv` 产生一个额外的融合副本。

ICMamba 负责浅层通道交互；每条 TDG-SASF Unit 依次执行 TDG-Mamba 任务驱动状态转移、SASF 二维邻域状态融合和状态观测，整体替代原 DFM 中类似 VSS/SS2D 的主处理分支；DCF 则在两条深层特征之间完成对称 $1\times1$ 卷积门控融合。共享 $\alpha_s$ 只负责任务相关状态写入和高频候选门控条件，DCF 的模态融合门控 $Z_s^{IR}$、$Z_s^{RGB}$ 只负责深层特征调制；二者来源、作用位置和监督方式均不同。

HFF 面向 $LH/HL/HH$ 中的方向边缘、纹理和噪声，采用“共享轻量子带聚合—重叠滑动窗口提取—双向蛇形 SW-Mamba—归一化窗口恢复”形成可学习候选，并与参数无关的 HFE 候选并行。当前阶段 TAG 输出的 $\alpha_s$ 只作为两类高频候选输出门控的条件，不进入 SW-Mamba 的状态写入公式。

### 4.6.2 输入与输出

尺度 $s$ 上的 FDTF Block 输入为两组小波子带：

$$
\mathcal S_m^s
=
\left\{
F_{LL,s}^{m},
F_{LH,s}^{m},
F_{HL,s}^{m},
F_{HH,s}^{m}
\right\},
\qquad m\in\{IR,RGB\},
$$

其中每个子带的形状均为：

$$
F_{k,s}^{m}
\in
\mathbb{R}^{B\times C_s\times H_s/2\times W_s/2},
\qquad k\in\{LL,LH,HL,HH\}.
$$

完整 FDTF 输出两路递进低频特征与一组重建子带：

$$
\widehat F_{LL,s}^{IR},\widehat F_{LL,s}^{RGB}
\in
\mathbb{R}^{B\times C_s\times H_s/2\times W_s/2},
\qquad
\mathcal S_s^{fus}
=
\left\{
F_{LL,s}^{fus},
\widehat F_{LH,s},
\widehat F_{HL,s},
\widehat F_{HH,s}
\right\}.
$$

对应的正式接口写为：

$$
\boxed{
\operatorname{FDTF}_s
\left(
\mathcal S_{IR}^{s},
\mathcal S_{RGB}^{s}
\right)
=
\left(
\widehat F_{LL,s}^{IR},
\widehat F_{LL,s}^{RGB},
\mathcal S_s^{fus}
\right)
}.
$$

只有在 FDTF 外部执行 $P_s=\operatorname{IDWT}(\mathcal S_s^{fus})$ 后，才得到 $B\times C_s\times H_s\times W_s$ 的空间域检测特征。

LFF 输入为两路 DWT 的 $LL$ 子带：

$$
F_{LL}^{IR},F_{LL}^{RGB}
\in
\mathbb{R}^{B\times C\times H'\times W'},
\qquad
H'=H/2,\quad W'=W/2.
$$

LFF 输出两路增强低频子带：

$$
\widehat F_{LL,s}^{IR},
\widehat F_{LL,s}^{RGB}
\in
\mathbb{R}^{B\times C_s\times H_s'\times W_s'}.
$$

两路低频结果不在低频主处理支路中相加，而是分别继续进入红外和可见光主干的下一阶段。在当前阶段的检测出口，二者同时作为低频聚合器的输入，产生单路融合低频 $F_{LL,s}^{fus}$；原来的两路张量不会被该聚合操作替换。

### 4.6.3 模块结构

如图 4-3 所示，DWT 与 IDWT 均位于 FDTF 边界之外。FDTF 在子带域内复用 LFF 和 HFF，并分别输出双路增强低频与一组共享高频子带；两路增强低频同时经通道拼接和 $1\times1$ 卷积生成检测出口所需的融合低频。

![图 4-3 FDTF 融合核心及其外部 DWT/IDWT 接口](../figures/fig_4_3_fdtf_overview_v4.png)

*图 4-3 FDTF 融合核心及其外部 DWT/IDWT 接口。DWT 与 IDWT 位于模块边界之外，LFF 和 HFF 分别处理低频与高频子带。*

### 4.6.4 前向计算过程

**第一步：执行低频 ICMamba。**对两路 $LL$ 子带执行交错式双向通道扫描：

$$
\left(
\widetilde F_{LL}^{IR},
\widetilde F_{LL}^{RGB}
\right)
=
\operatorname{ICMamba}
\left(
F_{LL}^{IR},
F_{LL}^{RGB}
\right).
$$

ICMamba 保持双流输出及原有 $B\times C\times H'\times W'$ 形状，只建立低频跨模态通道联系，不处理高频子带。

**第二步：通过独立 TAG 生成阶段任务门控。**两个模态门控头分别读取 ICMamba 输出：

$$
Q_s^{IR}
=
G_{\alpha,s}^{IR}
\left(
\widetilde F_{LL,s}^{IR}
\right),
$$

$$
Q_s^{RGB}
=
G_{\alpha,s}^{RGB}
\left(
\widetilde F_{LL,s}^{RGB}
\right),
$$

$$
\alpha_s
=
\sigma
\left(
\frac{Q_s^{IR}+Q_s^{RGB}}{2}
\right),
$$

$$
\alpha_s
\in
[0,1]^{B\times1\times H_s'\times W_s'}.
$$

每个模态门控头采用：

```text
Norm → 3×3 DWConv → SiLU → 1×1 Conv(C_s→1)
```

两个门控头结构相同但参数不共享，以保留红外热响应和可见光纹理响应之间的差异。TAG 不在特征层执行 `Concat`，只对两个单通道 logit 在 Sigmoid 之前求平均；这可以避免双流特征被提前压缩，也避免直接平均两个饱和概率图。TAG 的前向输出为 $\alpha_s$，$Q_s^{IR}$ 和 $Q_s^{RGB}$ 仅用于训练诊断与可视化。

各融合阶段使用结构相同、参数独立的 $\operatorname{TAG}_s$，不传递上一阶段的 $\alpha_{s-1}$，也不执行跨尺度特征融合。训练时使用当前尺度软掩码 $M_s$ 监督 $\alpha_s$；推理时保留 TAG，但不生成或读取 $M_s$。

**第三步：在双路 TDG-SASF Unit 中分别构造单向空间序列。**对 $m\in\{IR,RGB\}$，将对应 ICMamba 输出按同一 row-major 顺序展开：

$$
U_{L,s}^{m}
=
\operatorname{Flatten}_{row}
\left(
\widetilde F_{LL,s}^{m}
\right)
\in
\mathbb{R}^{B\times C_s\times L_s},
\qquad
L_s=H_s'W_s'.
$$

门控使用完全相同的顺序展开：

$$
\alpha_s^{seq}
=
\operatorname{Flatten}_{row}(\alpha_s)
\in
\mathbb{R}^{B\times1\times L_s}.
$$

两条低频路径使用相同空间扫描顺序，以保证 $\alpha_s$ 与两个模态的序列位置严格对齐。低频路径不调用四方向SS2D，二维邻域关系由各自后续 SASF 补充。

**第四步：分别执行两条 TDG 状态转移。**对模态 $m$，状态注入系数为：

$$
B_{t,s,m}^{TDG}
=
B_{t,s,m}^{base}
+
\alpha_{s,t}B_{t,s,m}^{task}.
$$

状态转移为：

$$
x_{t,c,n}^{L,s,m}
=
\bar A_{t,c,n}^{s,m}x_{t-1,c,n}^{L,s,m}
+
\bar B_{t,n}^{TDG,s,m}u_{t,c}^{L,s,m}.
$$

两条 TDG-Mamba 共享 $\alpha_s$，但 $B^{base}$、$B^{task}$ 和状态参数不共享。这里不立即执行最终观测方程，而是分别保留完整状态轨迹：

$$
X_{L,s,m}^{seq}
\in
\mathbb{R}^{B\times C_s\times N_s\times L_s}.
$$

**第五步：恢复二维状态并分别执行 SASF。**每条路径恢复为：

$$
X_{L,s,m}^{2D}
\in
\mathbb{R}^{B\times(C_sN_s)\times H_s'\times W_s'}.
$$

两条 SASF 结构相同但参数不共享。采用三条 $3\times3$ 深度卷积分支融合多尺度邻域状态，空洞率为：

$$
\mathcal D=\{1,3,5\},
$$

该配置恢复为 Spatial-Mamba 原始 SASF 使用的多尺度空洞率，以更充分地覆盖近邻、中距离和较大范围的二维状态邻域。结构感知状态定义为：

$$
H_{L,s,m}^{2D}
=
X_{L,s,m}^{2D}
+
\sum_{d\in\mathcal D}
\operatorname{DWConv}_{3\times3,d}
\left(
X_{L,s,m}^{2D}
\right).
$$

第一项是本文增加的显式状态残差，用于保留原始长程状态并提高训练稳定性。因此，该结构定义为 SASF 的残差化适配，而不是原始 SASF 公式的直接复现。

**第六步：分别执行观测方程。**把 $H_{L,s,m}^{2D}$ 恢复为：

$$
H_{L,s,m}^{seq}
\in
\mathbb{R}^{B\times C_s\times N_s\times L_s}.
$$

每条路径使用自身同一次 TDG 状态转移生成并缓存的 $C_t^{s,m}$ 与 $D_{s,m}^{skip}$ 完成观测：

$$
y_{t,c}^{L,s,m}
=
\sum_{n=1}^{N_s}
C_{t,n}^{s,m}h_{t,c,n}^{L,s,m}
+
D_{c,s,m}^{skip}u_{t,c}^{L,s,m}.
$$

观测输出恢复成模态专属深层低频特征：

$$
E_{L,s}^{m}
\in
\mathbb R^{B\times C_s\times H_s'\times W_s'}.
$$

第三至第六步共同定义一个 TDG-SASF Unit：

$$
\boxed{
E_{L,s}^{m}
=
\operatorname{TDG\text{-}SASF}_{s,m}
\left(
\widetilde F_{LL,s}^{m},
\alpha_s
\right)
}.
$$

**第七步：在 DCF 中生成模态专属 $1\times1$ 卷积融合门控。**每条 ICMamba 输出同时保留一条轻量门控分支。为与模块图保持一致，本文将“归一化—$1\times1$ 卷积—非线性激活”记为模态专属复合门控函数 $\psi_{z,s}^{m}(\cdot)$：

$$
\psi_{z,s}^{m}(X)
=
\operatorname{SiLU}
\left[
W_{z,s}^{m}
\operatorname{Norm}
\left(
X
\right)
\right].
$$

其中 $W_{z,s}^{m}$ 采用逐点 $1\times1$ 卷积实现，在每个空间位置上独立完成通道映射，因此可视为保持二维空间结构的逐点通道卷积映射。

因此，DCF 的门控图可写为：

$$
Z_s^{m}
=
\psi_{z,s}^{m}
\left(
\widetilde F_{LL,s}^{m}
\right)
,
\qquad
m\in\{IR,RGB\}.
$$

$Z_s^m$ 与对应深层特征保持可广播的形状。它不使用目标软掩码监督，而是随主任务损失学习当前输出支路需要保留和引入的深层特征响应。

**第八步：在 DCF 中执行对称跨模态深融合。**以红外为主输出时，使用红外门控同时调制红外主特征和可见光辅助特征：

$$
C_{L,s}^{IR}
=
Z_s^{IR}\odot E_{L,s}^{IR}
+
Z_s^{IR}\odot E_{L,s}^{RGB}.
$$

以可见光为主输出时：

$$
C_{L,s}^{RGB}
=
Z_s^{RGB}\odot E_{L,s}^{RGB}
+
Z_s^{RGB}\odot E_{L,s}^{IR}.
$$

DCF 保持参考 DFM 的“主模态门控调节主特征与辅助特征，再求和”对称融合逻辑，同时用双路 TDG-SASF Unit 替换原 VSS 主处理算子。DCF 是比单个 TDG-SASF Unit 更大的低频深融合模块。

**第九步：在 DCF 中执行 $1\times1$ 卷积投影和外层残差输出。**最终两路低频输出为：

$$
\boxed{
\widehat F_{LL,s}^{IR}
=
\widetilde F_{LL,s}^{IR}
+
W_{o,s}^{IR}
\left(
C_{L,s}^{IR}
\right)
}.
$$

$$
\boxed{
\widehat F_{LL,s}^{RGB}
=
\widetilde F_{LL,s}^{RGB}
+
W_{o,s}^{RGB}
\left(
C_{L,s}^{RGB}
\right)
}.
$$

其中 $W_{o,s}^{m}$ 同样采用逐点 $1\times1$ 卷积实现，用于在保持空间分辨率不变的情况下完成融合特征的通道投影。

外层残差与参考 DFM 的底部跳连一致，用于保留各自主模态身份和直接梯度通路。该路径不增加 $\gamma_{L,s}^{m}$ 或其他 LayerScale 系数，避免在 $1\times1$ 卷积门控和输出投影之外重复缩放融合残差。

![](../figures/fig_4_4_task_driven.png)

*图 4-4 任务驱动状态空间建模机制*

### 4.6.5 数学定义

低频融合可以概括为：

$$
\left(
\widetilde F_{LL,s}^{IR},
\widetilde F_{LL,s}^{RGB}
\right)
=
\operatorname{ICMamba}
\left(
F_{LL,s}^{IR},F_{LL,s}^{RGB}
\right),
$$

$$
\alpha_s
=
\operatorname{TAG}_s
\left(
\widetilde F_{LL,s}^{IR},
\widetilde F_{LL,s}^{RGB}
\right),
$$

对于 $m\in\{IR,RGB\}$：

$$
X_{L,s,m}^{seq}
=
\operatorname{StateTransition}_{TDG,s,m}
\left(
\operatorname{Flatten}_{row}
\left(
\widetilde F_{LL,s}^{m}
\right),
\operatorname{Flatten}_{row}(\alpha_s)
\right),
$$

$$
H_{L,s,m}^{2D}
=
X_{L,s,m}^{2D}
+
\sum_{d\in\{1,3,5\}}
\operatorname{DWConv}_{3\times3,d}^{s,m}
\left(
X_{L,s,m}^{2D}
\right),
$$

$$
E_{L,s}^{m}
=
\operatorname{Observe}_{s,m}
\left(
H_{L,s,m}^{2D};
C_{s,m}^{seq},D_{s,m}^{skip}
\right),
$$

$$
Z_s^{m}
=
\psi_{z,s}^{m}
\left(
\widetilde F_{LL,s}^{m}
\right)
,
$$

$$
C_{L,s}^{m}
=
Z_s^{m}\odot E_{L,s}^{m}
+
Z_s^{m}\odot E_{L,s}^{\bar m},
\qquad
\bar m\neq m,
$$

$$
\boxed{
\widehat F_{LL,s}^{m}
=
\widetilde F_{LL,s}^{m}
+
W_{o,s}^{m}
\left(
C_{L,s}^{m}
\right)
}.
$$

因此，DCF 的完整双输入–双输出接口写为：

$$
\boxed{
\left(
\widehat F_{LL,s}^{IR},
\widehat F_{LL,s}^{RGB}
\right)
=
\operatorname{DCF}_s
\left(
\widetilde F_{LL,s}^{IR},
\widetilde F_{LL,s}^{RGB},
\alpha_s
\right)
}.
$$

其中两条 `StateTransition` 都必须返回完整状态轨迹，并分别缓存同一次参数投影产生的 $C_{s,m}^{seq}$；`Observe` 不能重新生成一套与状态位置不对应的 $C$。

![图 4-5(a) 低频融合（LFF）整体流程](../figures/fig_4_low_frequency_fusion_overview.png)

*图 4-5(a) 低频融合（LFF）整体流程。该图展示 ICMamba、TAG、双路 TDG-SASF 与 DCF 之间的主干数据流，其中 $\alpha_s$ 仅作为条件控制信号作用于两路 TDG-SASF。*

![图 4-5(b) ICMamba 交错式跨模态通道交互结构](../figures/fig_4_5a_icmamba_detail.png)

*图 4-5(b) ICMamba 交错式跨模态通道交互结构。该图展开两路低频子带的通道投影、交错序列构造、双向通道扫描、序列拆分与双路残差输出过程。*

### 4.6.6 技术作用

LFF 的模块分工为：

| 组件 | 作用 |
|---|---|
| ICMamba | 在两路 $LL$ 子带之间建立数据依赖的跨模态通道联系 |
| TAG | 根据两路 ICMamba 输出预测当前阶段共享任务门控 $\alpha_s$ |
| 双路 TDG-SASF Unit | 分别完成 TDG-Mamba 任务状态写入、单向长程传播、SASF 二维邻域状态融合和观测 |
| SASF 状态残差 | 保留原始长程状态，降低邻域状态过度改写风险 |
| DCF 模态专属 $1\times1$ 卷积门控 | 使用主模态门控分别调制主特征和辅助模态特征 |
| DCF 对称跨模态深融合 | 在双路 TDG-SASF Unit 之后融合两路深层低频信息 |
| DCF 输出 $1\times1$ 卷积与外层残差 | 映射融合结果并保留各自主模态身份，不增加 LayerScale |

该设计的主要风险是低频过度平滑以及大空洞率导致不同目标或前景背景发生状态混合。因此：

- 低频SASF只使用一次；
- 采用 Spatial-Mamba 原始 SASF 的空洞率 $\{1,3,5\}$；
- 保留 SASF 状态残差和 DCF 外层残差；
- 不增加额外 $\gamma_L$ 或 LayerScale；
- 两条 TDG-SASF Unit 路径参数不共享；
- ICMamba 后串联一个 DCF，避免重复堆叠跨模态深融合模块；
- 对较低分辨率尺度额外比较 $\{1\}$、$\{1,2\}$；
- 对较高分辨率尺度比较 $\{1,2,3\}$ 与 $\{1,3,5\}$；
- 通过小目标AP和目标边界可视化检查过度平滑。

该结构联合建模低频长距离依赖与二维邻域状态，并通过后续消融实验分别检验 TDG-Mamba、SASF 与 DCF 的作用。

### 4.6.7 高频融合（HFF）

HFF 接收两种模态的三对子带：

$$
\left\{
F_{k}^{IR},F_{k}^{RGB}
\right\}_{k\in\{LH,HL,HH\}},
\qquad
F_k^m\in\mathbb R^{B\times C\times H'\times W'}.
$$

该支路并行产生两类候选：SW-Mamba 候选 $F_H^{M}$ 与参数无关的 HFE 候选 $F_H^{HFE}$。前者采用真正重叠的滑动窗口和双向蛇形扫描，后者沿用 WaveMamba 的逐点绝对值最大选择策略。两者均保持 $B\times3C\times H'\times W'$，再由当前阶段任务门控 $\alpha_s$ 引导的空间门控完成自适应插值。HFE 在本章中是稳健基线候选，不作为原创模块。

完整流程为：

```text
RGB/IR 的 LH、HL、HH
        │
        ├─→ 三个子带分别共享轻量聚合 → F_H^0
        │                                  │
        │                       Overlapping Unfold
        │                                  │
        │                         SW-Mamba
        │                                  │
        │                    Fold + 覆盖次数归一化
        │                                  │
        │                    1×1 Conv + 分支内残差
        │                                  │
        │                               F_H^M
        │
        ├─→ 逐点绝对值最大 HFE ─────────→ F_H^HFE
        │
        └─→ Conv([H_RGB;H_IR]) + λ_g α_s → σ → w_H
                                                   │
                                                   ▼
                         w_H F_H^M + (1-w_H)F_H^HFE
                                                   │
                                                   ▼
                            F̂_LH，F̂_HL，F̂_HH
```

**第一步：共享轻量子带聚合。**为保持 $LH/HL/HH$ 的子带身份，三个子带分别完成跨模态压缩，但共享同一套参数 $\phi_H$：

$$
F_0^k
=
\phi_H
\left(
[F_k^{IR};F_k^{RGB}]
\right),
\qquad
k\in\{LH,HL,HH\},
$$

其中 $\phi_H$ 采用 `Norm → 1×1 Conv → SiLU`，通道映射为 $2C\rightarrow C$。随后按固定顺序拼接：

$$
F_H^0
=
[F_0^{LH};F_0^{HL};F_0^{HH}]
\in
\mathbb R^{B\times3C\times H'\times W'}.
$$

这种共享聚合既控制参数量，也避免使用一个不受约束的 $6C\rightarrow3C$ 投影过早打乱三个小波子带的输出分组。

**第二步：提取真正重叠的滑动窗口。**对 $F_H^0$ 使用窗口大小 $w$、步长 $s_w<w$ 和显式 padding $p$：

$$
\mathcal W
=
\operatorname{Unfold}
\left(
F_H^0;w,s_w,p
\right),
$$

$$
N_w
=
\left(
\left\lfloor\frac{H'+2p-w}{s_w}\right\rfloor+1
\right)
\left(
\left\lfloor\frac{W'+2p-w}{s_w}\right\rfloor+1
\right).
$$

窗口整理为：

$$
\mathcal W
\in
\mathbb R^{(BN_w)\times3C\times w\times w}.
$$

SW-Mamba 采用 $w=8,s_w=4$ 的 50% 重叠窗口。padding 显式保证边界全部被至少一个窗口覆盖，恢复后再裁剪回 $H'\times W'$；$w=4,s_w=2$ 用作轻量消融配置。

**第三步：执行 SW-Mamba。**每个窗口按逐行交替方向的 S 形顺序展开：

$$
U_j
=
\operatorname{SnakeFlatten}(\mathcal W_j)
\in
\mathbb R^{3C\times w^2}.
$$

每个窗口独立初始化状态 $h_{j,0}=0$，所有窗口共享 Mamba 参数。HFF 采用标准选择性状态转移：

$$
h_{j,t}
=
\bar A_{j,t}h_{j,t-1}
+
\bar B_{j,t}u_{j,t},
$$

$$
y_{j,t}
=
C_{j,t}h_{j,t}
+
D^{skip}u_{j,t}.
$$

这里不定义 $B_t^{task}$，也不把 $\alpha_s$ 写入高频 Mamba 的状态方程。正向和反向窗口序列分别执行同一套标准 Mamba；反向结果恢复到正向索引后取平均：

$$
Y_j
=
\frac12
\left[
\operatorname{Mamba}(U_j)
+
\operatorname{Reverse}
\left(
\operatorname{Mamba}(\operatorname{Reverse}(U_j))
\right)
\right].
$$

正反方向共享参数，避免双向扫描额外增加一套状态空间参数。

**第四步：归一化窗口恢复。**把所有窗口输出恢复到原空间网格：

$$
Y_{\mathrm{sum}}
=
\operatorname{Fold}
\left(
\{Y_j\}_{j=1}^{N_w}
\right).
$$

由于重叠位置会被重复相加，同时计算覆盖次数：

$$
D_H
=
\operatorname{Fold}
\left[
\operatorname{Unfold}
\left(
\mathbf1;w,s_w,p
\right)
\right].
$$

归一化窗口输出为：

$$
Y_H^{OW}
=
\frac{Y_{\mathrm{sum}}}{D_H+\varepsilon}.
$$

在完成裁剪后形成可学习高频候选：

$$
F_H^{M}
=
F_H^0
+
\operatorname{Conv}_{1\times1}^{H}(Y_H^{OW}).
$$

其中，$\operatorname{Conv}_{1\times1}^{H}$ 为逐点 $1\times1$ 卷积，在保持空间分辨率和 $3C$ 通道规模不变的情况下完成窗口恢复特征的通道投影。

HFF 不使用 $\gamma_H$。训练初期的稳定性由分支内残差和偏向 HFE 的候选门控共同提供。

**第五步：构造 HFE 候选。**先按固定顺序拼接每种模态的三个高频子带：

$$
H^{IR}
=
[F_{LH}^{IR};F_{HL}^{IR};F_{HH}^{IR}],
\qquad
H^{RGB}
=
[F_{LH}^{RGB};F_{HL}^{RGB};F_{HH}^{RGB}].
$$

HFE 使用逐点绝对值最大选择，同时保留被选系数的符号：

$$
F_H^{HFE}(i)
=
\begin{cases}
H^{IR}(i),&|H^{IR}(i)|\ge |H^{RGB}(i)|,\\
H^{RGB}(i),&|H^{IR}(i)|<|H^{RGB}(i)|.
\end{cases}
$$

**第六步：阶段任务门控引导的高频融合。**门控预测器读取原始双模态高频输入，并把独立 TAG 产生的 $\alpha_s$ 作为门控 logit 的引导项：

$$
w_H
=
\sigma
\left(
G_H([H^{IR};H^{RGB}])
+
\lambda_g\alpha_s
\right),
$$

$$
w_H
\in
[0,1]^{B\times1\times H'\times W'}.
$$

最终高频输出为：

$$
\boxed{
F_H^{out}
=
w_H\odot F_H^{M}
+
(1-w_H)\odot F_H^{HFE}
}.
$$

再按通道顺序拆分：

$$
F_H^{out}
\longrightarrow
\left(
\widehat F_{LH},
\widehat F_{HL},
\widehat F_{HH}
\right).
$$

$w_H$ 在通道和三个子带之间共享，不引入 $3C$ 个独立门控。令 $\lambda_g=1$，门控输出层偏置初始化为 $-1$，使训练初期整体偏向稳健的 HFE 候选，同时保留 SW-Mamba 分支的非零权重与梯度。

SW-Mamba、轻量聚合层和高频门控均通过 $L_{\mathrm{det}}$ 端到端训练，不增加 $B_t^{task}$、高频门控监督或额外辅助损失。$\alpha_s$ 由当前阶段 TAG 预测，并使用对应尺度目标软掩码损失 $L_{\alpha,s}$ 监督；推理时完全由当前阶段双流低频特征预测。

![图 4-6(a) 高频融合（HFF）整体流程](../figures/fig_4_high_frequency_fusion_overview_v5.png)

*图 4-6(a) 高频融合（HFF）整体流程。两模态高频子带配对后，分别生成 SW-Mamba 可学习候选、HFE 稳健候选和空间候选门控 $w_H$；两类候选使用互补权重融合，并拆分为唯一一组共享高频子带。*

![图 4-6(b) 滑动窗口 Mamba（SW-Mamba）结构](../figures/fig_4_swmamba_schematic_v10.png)

*图 4-6(b) 滑动窗口 Mamba（SW-Mamba）结构。输入高频特征经重叠窗口采样形成窗口序列，通过正向与反向蛇形 Mamba 建模后执行索引对齐、平均融合、覆盖次数归一化、$1\times1$ 卷积与分支内残差。*

![图 4-6(c) HFE 与任务条件候选门控](../figures/fig_4_hfe_task_gate_v2.png)

*图 4-6(c) HFE 与任务条件候选门控。HFE 逐点选择绝对值较大的高频系数并保留其原始符号；Task Gate 根据原始双模态高频输入生成共享空间权重 $w_H$。*

### 4.6.8 最终低频聚合与 FDTF 输出接口

低频聚合只位于尺度 $s$ 的 FDTF 检测子带出口。首先沿通道维拼接两路增强低频：

$$
F_{LL,s}^{cat}
=
\operatorname{Concat}_{C}
\left[
\widehat F_{LL,s}^{IR},
\widehat F_{LL,s}^{RGB}
\right]
\in
\mathbb{R}^{B\times2C_s\times H_s'\times W_s'}.
$$

随后使用阶段专属的 $1\times1$ 卷积完成跨模态线性组合和通道压缩：

$$
\boxed{
F_{LL,s}^{fus}
=
\operatorname{Conv}_{1\times1}^{s}
\left(
F_{LL,s}^{cat}
\right)
}
\in
\mathbb{R}^{B\times C_s\times H_s'\times W_s'}.
$$

低频聚合只使用该 $1\times1$ 卷积，不额外叠加融合门控、归一化或激活函数，使该层专注于两个模态的可学习线性组合与 $2C_s\rightarrow C_s$ 通道对齐。`Conv + Norm + SiLU` 作为非线性聚合消融变体。

融合低频与共享高频组成严格的四子带重建组，它是 FDTF 的第三个输出：

$$
\mathcal S_s^{fus}
=
\left\{
F_{LL,s}^{fus},
\widehat F_{LH,s},
\widehat F_{HL,s},
\widehat F_{HH,s}
\right\}.
$$

四个子带必须具有相同的 batch、通道数和空间尺寸，且顺序固定为 `LL, LH, HL, HH`。该子带组离开 FDTF 后，由外部单次 IDWT 得到：

$$
\boxed{
P_s
=
\operatorname{IDWT}
\left(
\mathcal S_s^{fus}
\right)
}
\in
\mathbb{R}^{B\times C_s\times H_s\times W_s}.
$$

$P_s$ 是送往 YOLOv8 Neck/检测头的尺度级空间域融合特征；$\widehat F_{LL,s}^{IR}$ 与 $\widehat F_{LL,s}^{RGB}$ 则分别送往下一红外/可见光主干阶段。因而 FDTF 本体采用“两个递进低频出口 + 一组重建子带出口”：

$$
\boxed{
\mathcal O_s^{\mathrm{FDTF}}
=
\left(
\widehat F_{LL,s}^{IR},
\widehat F_{LL,s}^{RGB},
\mathcal S_s^{fus}
\right).
}
$$

对于三个检测尺度，外部 IDWT 分别将 $\mathcal S_3^{fus}$、$\mathcal S_4^{fus}$ 和 $\mathcal S_5^{fus}$ 重建为 $\{P_3,P_4,P_5\}$。这些特征先进入 YOLOv8 Neck 完成自顶向下与自底向上的多尺度聚合，再由解耦检测头输出分类和边界框预测。共享高频只参与当前尺度 $P_s$ 的构造，不继续传入更深主干，从而避免高频噪声在阶段间重复累积。

---

## 4.7 张量尺寸与多阶段递推

### 4.7.1 张量尺寸变化

| 流程位置 | 张量名称 | 张量形状 | 说明 |
|---|---|---|---|
| 双流主干输入 | $F_{IR}^{s},F_{RGB}^{s}$ | $[B,C,H,W]\times2$ | 同尺度红外/可见光特征 |
| 外部 DWT 两路子带 | $\mathcal S_{IR}^{s},\mathcal S_{RGB}^{s}$ | $[B,C,H/2,W/2]\times4\times2$ | FDTF 输入；子带顺序固定为 LL/LH/HL/HH |
| 低频 ICMamba 输出 | $\widetilde F_{LL}^{IR},\widetilde F_{LL}^{RGB}$ | $[B,C,H/2,W/2]\times2$ | 保持双流低频和子带尺寸 |
| ICMamba 内部交错序列 | $U^{LL}$ | $[B,HW/4,2C]$ | 通道扫描长度 $2C$ |
| 阶段任务门控 | $\alpha_s$ | $[B,1,H/2,W/2]$ | TAG 根据双流 ICMamba 输出预测 |
| 双路深层低频特征 | $E_L^{IR},E_L^{RGB}$ | $[B,C,H/2,W/2]\times2$ | 双路 TDG-SASF Unit 观测输出 |
| 模态融合门控 | $Z^{IR},Z^{RGB}$ | 可广播至 $[B,C,H/2,W/2]\times2$ | Linear + SiLU；只由主任务损失训练 |
| 双路低频输出 | $\widehat F_{LL}^{IR},\widehat F_{LL}^{RGB}$ | $[B,C,H/2,W/2]\times2$ | 对称门控深融合、输出 $1\times1$ 卷积与外层残差 |
| 高频聚合特征 | $F_H^0$ | $[B,3C,H/2,W/2]$ | 子带共享 $2C\rightarrow C$ 聚合后拼接 |
| 高频两类候选 | $F_H^M,F_H^{HFE}$ | $[B,3C,H/2,W/2]\times2$ | SW-Mamba 与绝对值最大候选 |
| 高频融合门控 | $w_H$ | $[B,1,H/2,W/2]$ | 由高频输入和当前阶段 $\alpha_s$ 共同预测 |
| 低频拼接 | $F_{LL,s}^{cat}$ | $[B,2C,H/2,W/2]$ | 仅检测出口沿通道维拼接 |
| 融合低频 | $F_{LL,s}^{fus}$ | $[B,C,H/2,W/2]$ | $1\times1$ Conv 执行 $2C\rightarrow C$ |
| FDTF 重建子带输出 | $\mathcal S_s^{fus}=\{F_{LL,s}^{fus},\widehat F_{LH},\widehat F_{HL},\widehat F_{HH}\}$ | $[B,C,H/2,W/2]\times4$ | 供外部 IDWT 使用；子带顺序严格固定 |
| 外部 IDWT 检测输出 | $P_s$ | $[B,C,H,W]$ | 尺度级单路空间域融合特征 |
| 双流递进输出 | $\widehat F_{LL,s}^{IR},\widehat F_{LL,s}^{RGB}$ | $[B,C,H/2,W/2]\times2$ | 分别进入下一主干阶段 |

### 4.7.2 多阶段尺度递推

为避免 DWT 下采样与主干原有下采样重复叠加，“外部 DWT + FDTF”组合应放在双流主干的尺度转换位置，并由 FDTF 外部 DWT 的 $2$ 倍降采样承担该位置的空间尺度变化。尺度递推写为：

$$
\left(
F_{IR}^{s},
F_{RGB}^{s}
\right)
\in
\mathbb{R}^{B\times C_s\times H_s\times W_s}
\longrightarrow
\left(
\widehat F_{LL,s}^{IR},
\widehat F_{LL,s}^{RGB}
\right)
\in
\mathbb{R}^{B\times C_s\times\frac{H_s}{2}\times\frac{W_s}{2}},
$$

$$
F_m^{s+1}
=
\mathcal B_m^{s+1}
\left(
\widehat F_{LL,s}^{m}
\right),
\qquad
m\in\{IR,RGB\}.
$$

$\mathcal B_m^{s+1}$ 负责后续语义提取和必要的 $C_s\rightarrow C_{s+1}$ 通道变换，但其入口不再重复执行步长为 2 的空间下采样。与此同时，FDTF 外部的 IDWT 将 $\mathcal S_s^{fus}$ 恢复为 $H_s\times W_s$ 的 $P_s$，形成检测金字塔的一个尺度。三个连续阶段可递推得到 $P_3/P_4/P_5$。在最深融合阶段之后若不再存在双流主干阶段，则两路低频只用于构造该阶段的 $F_{LL}^{fus}$，无需额外输出到不存在的下一阶段。

由此形成从双流特征提取、外部 DWT 频率分解、FDTF 内 LFF/HFF 差异化融合、低频双流递进、外部单次 IDWT 空间域重建到 $P_3/P_4/P_5$ 多尺度检测的完整前向链路。训练时，$L_{\mathrm{det}}$ 通过 IDWT 同时更新低频与高频路径，$L_\alpha$ 监督各阶段 TAG；推理时只移除软掩码生成与损失计算。各尺度的 DWT–FDTF–IDWT 位置、通道数及最深阶段的主干结构由所选 YOLOv8 规模统一配置。

---

## 4.8 训练路径

### 4.8.1 训练阶段参与的模块

ICMamba、各阶段 TAG、DCF（含双路 TDG-SASF Unit、$1\times1$ 卷积门控与输出投影）、最终低频 $1\times1$ 聚合层、HFF（含高频轻量聚合、SW-Mamba、HFE 与候选门控）、YOLOv8 Neck 和检测头均参与端到端训练。FDTF 外部的 DWT 与 IDWT 没有可学习参数，但必须保持可微，使检测损失能够通过 $P_s$ 同时传播到 FDTF 的低频与高频支路，并继续穿过 DWT 到达红外/可见光特征提取分支。

ICMamba、DCF、低频聚合器、SW-Mamba、高频候选门控和 IDWT 均不增加独立损失。多阶段 $L_\alpha$ 只监督各阶段 TAG 输出的 $\alpha_s$；SW-Mamba 不使用 $B_t^{task}$，高频门控 $w_H$ 由检测损失自动学习。

### 4.8.2 损失函数

总损失由 YOLOv8 原生检测损失和多阶段门控监督项构成：

$$
\boxed{
L_{\mathrm{total}}
=
L_{\mathrm{det}}
+
\lambda_{\alpha}L_{\alpha}
}.
$$

YOLOv8 检测损失写为：

$$
L_{\mathrm{det}}
=
\lambda_{\mathrm{box}}L_{\mathrm{box}}
+
\lambda_{\mathrm{cls}}L_{\mathrm{cls}}
+
\lambda_{\mathrm{dfl}}L_{\mathrm{DFL}},
$$

其中 $L_{\mathrm{box}}$ 为 IoU 类边界框回归损失，$L_{\mathrm{cls}}$ 为分类损失，$L_{\mathrm{DFL}}$ 为分布焦点边界框回归损失。$\lambda_{\mathrm{box}}$、$\lambda_{\mathrm{cls}}$ 和 $\lambda_{\mathrm{dfl}}$ 沿用所选 YOLOv8 基线配置，避免因修改检测损失权重干扰融合模块对照。

设网络共有 $S$ 个任务门控阶段，每个阶段的预测门控为 $\alpha_s$，由增强后的 GT 框在对应低频网格上生成软目标掩码：

$$
M_s
\in
[0,1]^{B\times1\times H_s'\times W_s'}.
$$

对于第 $k$ 个目标框，令网格点 $(u,v)$ 到目标框最近边界的距离为 $d_{s,k}(u,v)$，框内距离记为 0。单目标软区域定义为：

$$
m_{s,k}(u,v)
=
\exp
\left(
-\frac{d_{s,k}(u,v)^2}{2\tau_s^2}
\right).
$$

多个目标在同一位置取最大响应：

$$
\boxed{
M_s(u,v)
=
\max_k m_{s,k}(u,v)
}.
$$

该构造使框内响应为 1、框外在有限邻域平滑衰减、远处背景趋近 0。为避免小目标在深层网格消失，每个有效目标至少保留一个中心网格及最小软邻域；无目标图像的 $M_s$ 设为全零。GT 框必须先完成与图像一致的数据增强、裁剪和坐标变换，再生成各尺度掩码。

单阶段门控损失定义为：

$$
L_{\alpha,s}
=
L_{\mathrm{FocalBCE}}
\left(
\alpha_s,M_s
\right)
+
\eta
L_{\mathrm{Dice}}
\left(
\alpha_s,M_s
\right).
$$

多阶段门控损失为：

$$
\boxed{
L_{\alpha}
=
\sum_{s=1}^{S}\rho_sL_{\alpha,s},
\qquad
\sum_{s=1}^{S}\rho_s=1
}.
$$

各阶段等权，即 $\rho_s=1/S$，避免高分辨率阶段因像素数量更多而天然主导门控训练。软掩码不输入主网络，只作为 $\alpha_s$ 的监督目标；训练时不得直接用 $M_s$ 替换 $\alpha_s$，推理时完全删除掩码生成与损失计算。Dice 项实现加入数值稳定项，Focal BCE 则继续为无目标图像提供背景监督。

令 $\eta=1$、$\lambda_\alpha=0.1$，并在 $\{0,0.05,0.1,0.2\}$ 上进行敏感性实验。$\lambda_\alpha=0$ 构成“无显式门控监督”的消融设置。

训练目标不加入以下损失：

- ICMamba 辅助分类损失；
- $B^{task}$ 写入幅值正则；
- 高频门控监督；
- 高频稀疏或窗口一致性损失；
- DWT/IDWT 重建损失。

其中不使用重建损失并不意味着忽略 DWT/IDWT 正确性：无融合往返重建应作为单元测试验证，而不是作为训练目标。融合后的子带本来就用于合成新的检测特征，不需要逼近任一原始模态。

### 4.8.3 训练启动策略

整个网络从第一个 epoch 开始联合训练，TAG 不单独预训练，门控监督从训练开始即参与优化。训练初始化如下：

1. YOLOv8 主干、Neck 和检测头尽可能加载对应基线预训练参数；
2. TDG-Mamba 的 $B^{task}$ 投影采用零初始化，以保持接入时接近基线 Mamba；
3. TAG 输出偏置初始化为 $-2$，避免初期在全图产生过强任务写入；
4. 高频门控输出偏置初始化为 $-1$，使初期适度偏向 HFE 候选；
5. ICMamba、SASF、低频聚合 $1\times1$ 卷积和 SW-Mamba 使用各自标准初始化。

网络从第一个 epoch 开始使用固定 $\lambda_\alpha$ 联合优化所有主路径模块。

### 4.8.4 梯度传播路径

检测梯度存在两条互补路径。直接检测路径训练当前阶段全部频域融合组件，递进路径则通过后续阶段的检测输出训练双流低频：

```text
L_det
  ↓
YOLOv8 解耦检测头与 Neck
  ↓
多尺度融合特征 P3、P4、P5
  ↓
外部单次 IDWT
  ↓
FDTF 重建子带输出
  ↓
├─ 最终低频聚合 → 双路低频模块
└─ 共享高频支路
  ↓
外部 DWT
  ↓
红外/可见光特征提取分支

更深尺度的 L_det
  ↓
下一阶段融合块
  ↓
LL̂_IR、LL̂_RGB
  ↓
当前阶段双路低频模块与更浅双流主干
```

门控监督路径为：

```text
GT boxes → 多尺度软掩码 M_s → L_{α,s}
                                    ↓
双模态 TAG_s → α_s ───────────────┘
                    ↓
          双路 TDG-SASF Unit 与 HFF 候选门控
```

因此，$\alpha_s$ 同时受到显式位置监督和最终检测目标约束；软掩码负责提供训练初期的位置先验，$L_{\mathrm{det}}$ 决定这种门控是否真正有利于检测。

---

## 4.9 推理路径

### 4.9.1 推理阶段保留的模块

完整推理主路径为“外部 DWT → FDTF → 外部 IDWT → YOLOv8 Neck/检测头”。其中 FDTF 包含 LFF（ICMamba、TAG、双路 TDG-SASF Unit 与 DCF）、最终低频 `Concat + 1×1 Conv` 以及 HFF（SW-Mamba、HFE 与候选门控）；上述组件推理时全部保留。

### 4.9.2 仅训练期存在的模块

仅训练期存在的内容包括 GT 软掩码生成、$L_\alpha$ 与检测损失计算。ICMamba、TAG、TDG-SASF Unit、DCF 和 HFF 均属于推理主路径，不作为辅助分支裁剪。

### 4.9.3 部署流程

部署阶段使用预测特征完成全部前向计算，不读取 GT 框、软掩码或其他训练标签。DWT/IDWT 的子带顺序、归一化系数、低频聚合接口和主干尺度转换位置必须与训练阶段完全一致。三个尺度的 $P_3/P_4/P_5$ 直接作为 YOLOv8 Neck 的输入接口。

---

## 4.10 数据集、评价协议与实验设计

### 4.10.1 数据集定位

M3FD 作为第四章主数据集。该数据集提供 4,200 对配准的红外–可见光图像、六类道路相关目标及白天、阴天、夜间和挑战场景，承担模态对照、方法对比、主消融、内部消融、场景分组、效率评估和定性分析。第三章在完全相同的 M3FD 划分上训练 visible-only BDS-Det，用于建立单模态—双模态跨章节共同协议。

LLVIP 更新版作为极低照度外部泛化数据集。实验使用 15,488 对图像版本及其 12,025/3,463 训练—测试划分，仅保留官方行人类别。LLVIP 不重复全部内部消融，只用于验证完整方法在另一套传感器、固定监控视角和极低照度数据分布上的适用性。

FLIR-Aligned 作为多类别自动驾驶外部泛化数据集，用于验证 FDT-Mamba 在不同车载传感器、道路环境和类别体系下的适用性。正式实验只接受来源、生成方法和许可信息可追溯，并通过 RGB–热红外空间配准审计的版本。样本数量、类别集合和训练/验证/测试划分不得从不同 FLIR 派生版本拼接，须在下载和审计完成后写入冻结协议；未经配准验证的原始 FLIR 图像不得直接进入同位置特征融合训练。

KAIST、MSRS 与 TNO 不纳入当前正式实验矩阵。KAIST 可作为行人检测扩展，但与 LLVIP 的单类别作用重复；MSRS/TNO 更适合融合图像质量或分割评价。当前章节以检测输出为核心，不为增加数据集数量而引入缺少统一检测标注或协议不匹配的数据集。

### 4.10.2 标注、划分与配对质量控制

M3FD、LLVIP 与 FLIR-Aligned 均使用公开或公开派生的检测标注，不重新手工标注整个数据集。原始标注只读保存，格式转换、类别编号重排、越界框修复和异常样本过滤全部通过脚本执行，并输出处理日志。三个数据集均须随机可视化抽查 RGB、IR 和检测框三者的空间对应关系；发现系统性错位时应先修正数据协议，不得用模型模块掩盖配准问题。

M3FD 的公开研究存在不同划分方式，本文须在首次实验前选择一种有明确文献或代码来源的划分，冻结训练、验证和测试文件清单。第三章 M3FD visible-only 与第四章所有 M3FD 实验共同使用该清单、六类别顺序和评价脚本。LLVIP 使用官方更新版标注，并在论文中明确版本、图像对数量和标签修订来源。FLIR-Aligned 必须额外记录原始 FLIR 发布版本、aligned 派生来源、配准或裁剪方法、有效配对清单、类别映射、标注坐标变换和相应 SHA-256；任何无法追溯到源图像与源标注的二次打包版本不得进入正式实验。

任何几何增强必须对 RGB、IR 和检测框同步执行；颜色抖动、亮度变化等模态特定增强只能作用于对应模态，并记录概率与参数。训练集、验证集和测试集之间不得共享同一图像对或由同一原始帧复制得到的样本。

### 4.10.3 公平训练协议

特征提取基线采用 WaveMamba 的双流卷积结构，红外和可见光分支拓扑同构、参数独立。完整模型保持卷积块类型、层数、通道数与下采样位置不变；各尺度融合统一使用“外部 DWT → FDTF → 外部 IDWT”路径，检测端使用 YOLOv8 Neck 与解耦检测头，而不采用 WaveMamba 的改进检测头。

所有自行复现方法在同一数据集内部保持输入尺寸、数据划分、增强策略、预训练权重、训练轮数、优化器、学习率调度、检测损失和评价脚本一致。M3FD、LLVIP 与 FLIR-Aligned 分别训练独立权重和独立检测头；在一个数据集训练后直接测试另一个数据集只能标记为零样本泛化，不能替代目标数据集上的重新训练结果。公开论文结果与自行复现结果分组报告，协议不一致的结果不用于宣称领先。

实验按单卡 NVIDIA GeForce RTX 5070 规划。训练使用自动混合精度时须记录精度模式、batch size、梯度累积、显存峰值和实际训练时长。主基线与完整模型至少使用三个随机种子重复训练并报告均值与标准差；若关键消融增益接近随机波动，应追加重复实验。

### 4.10.4 模态与融合基线

| 编号 | RGB | IR | 融合方式 | 作用 |
|---|:---:|:---:|---|---|
| M0 | ✓ |  | 无 | 可见光单模态基线 |
| M1 |  | ✓ | 无 | 红外单模态基线 |
| M2 | ✓ | ✓ | Add | 最简单双模态基线 |
| M3 | ✓ | ✓ | Concat + $1\times1$ Conv | 可学习简单融合 |
| M4 | ✓ | ✓ | 同预算空间域融合 | 排除参数量带来的增益 |
| M5 | ✓ | ✓ | 完整 FDT-Mamba | 本章方法 |

M0–M5 均在 M3FD 上独立训练。M0 与第三章 BDS-Det visible-only 使用相同数据协议，但二者结构不同：M0 用于第四章内部隔离模态增益，BDS-Det 用于章节级整体方案比较。主表同时引用第三章的 B0 与 BDS-Det 结果，但不得将结构差异解释为纯粹的红外增益。

### 4.10.5 主模块消融

| 编号 | DWT/IDWT | ICMamba | TDG-Mamba/TAG | 高频 SW-Mamba | 目的 |
|---|:---:|:---:|:---:|:---:|---|
| F0 |  |  |  |  | 同预算空间域融合基线 |
| F1 | ✓ |  |  |  | 仅频率外壳 |
| F2 | ✓ | ✓ |  |  | 验证低频跨模态交互 |
| F3 | ✓ | ✓ | ✓ |  | 验证任务驱动低频建模 |
| F4 | ✓ | ✓ | ✓ | ✓ | 完整 FDT-Mamba |

F0–F4 为必须完成的因果链。除结构开关外，其余训练设置完全相同；每一行同时报告精度、参数量、FLOPs、延迟和峰值显存，防止只用精度解释复杂模块的价值。

### 4.10.6 重点内部消融

内部消融按“每个设计选择对应一个问题”组织，不把所有变体堆入同一张表：

- **ICMamba**：直接双路输入、固定 Channel Swapping、单向/双向扫描、模态分块/交错序列、删除分支残差、参数量匹配的 $1\times1$ 卷积对照；
- **TAG 与 TDG-SASF**：有无 $L_\alpha$、阶段共享/独立门控、门控头共享/独立、硬框/软边界监督、双路参数共享/独立、标准 Mamba 写入/任务驱动写入；
- **低频聚合**：平均、逐元素相加、Concat + 1×1 Conv，以及有无外层残差和 LayerScale；
- **高频路径**：HFE 单支、非重叠/重叠窗口、单向/双向扫描、row-major/S 形序列、有无阶段门控引导；
- **频域必要性**：完整频域方案与参数量、FLOPs 尽量匹配的空间域融合对照；
- **跨阶段递推**：共享高频仅用于当前尺度 IDWT，与继续传入下一主干阶段的方案对照。

每组内部消融先固定其他模块为完整配置，再只改变一个因素。若组合因素存在耦合，应增加最小二因素交互实验，不用单因素结果推断交互结论。

### 4.10.7 LLVIP 外部泛化实验

LLVIP 仅训练四个关键配置：RGB-only、IR-only、Concat 简单融合和完整 FDT-Mamba。检测头改为单类别，其他设置尽量与 M3FD 保持同一实现原则，但不要求跨数据集使用相同超参数数值。LLVIP 结果单独成表，报告 $mAP_{50:95}$、$mAP_{50}$、Precision、Recall、Params、FLOPs 和延迟，并展示极暗、遮挡、密集行人及失败案例。

LLVIP 的作用是验证方法跨传感器和跨场景的适用性，不用于证明六类别道路检测能力。M3FD 与 LLVIP 的绝对指标不得直接横向比较。

### 4.10.8 FLIR-Aligned 自动驾驶泛化实验

FLIR-Aligned 同样只训练四个关键配置：RGB-only、IR-only、Concat 简单融合和完整 FDT-Mamba。检测头类别数严格采用所选 aligned 版本的冻结类别集合，不把官方扩展版的十五类别数量自动套用到类别较少的派生版本。实验结果单独成表，报告 $mAP_{50:95}$、$mAP_{50}$、分类别 AP、$AP_S/AP_M/AP_L$、Params、FLOPs 和延迟，并展示白天、夜间、遮挡、远距离目标及配准误差导致的失败案例。

FLIR-Aligned 的主要作用是验证方法在多类别自动驾驶热红外—可见光数据域中的外部泛化。若最终 aligned 版本保留可复现的昼夜元数据，则补充 Day/Night 分组结果；否则不得根据图像观感手工推断场景标签。其绝对指标不得与 M3FD 或 LLVIP 直接横向比较。

### 4.10.9 指标与效率评估

M3FD 报告 $mAP_{50:95}$、$mAP_{50}$、分类别 AP、$AP_S/AP_M/AP_L$，并按数据集可复现的 Daytime、Overcast、Night 与 Challenge 清单进行场景分组。LLVIP 报告单类别 AP、Precision 与 Recall。FLIR-Aligned 报告其冻结类别集合上的 $mAP_{50:95}$、$mAP_{50}$、分类别 AP 和尺度 AP；只有在元数据来源明确时才报告昼夜分组。所有表格标明指标方向、输入尺寸、类别数、数据版本和结果来源。

效率评估至少报告参数量、FLOPs、单图端到端延迟、吞吐率和峰值显存，并同时给出训练与推理阶段是否存在额外分支。软掩码生成和 $L_\alpha$ 只在训练期存在，其开销与推理主路径分开统计。计时统一在 RTX 5070 上完成，固定 batch size、精度模式、预热次数、计时图像数量，并说明是否包含数据传输、预处理和 NMS。

### 4.10.10 实验证据验收

- [ ] M3FD 与第三章使用同一冻结划分、六类别顺序和评价脚本；
- [ ] 完成 RGB-only、IR-only、Add、Concat、同预算空间融合和完整模型；
- [ ] 完成 F0–F4 主模块因果链；
- [ ] 每个核心结构主张都有对应消融、定性图和效率代价；
- [ ] LLVIP 使用更新版标注并完成四个关键配置；
- [ ] FLIR-Aligned 的来源、配准方法、有效配对清单、类别集合、划分和校验值均已冻结；
- [ ] FLIR-Aligned 完成 RGB-only、IR-only、Concat 与完整模型四个关键配置；
- [ ] 主基线与完整模型至少三个随机种子；
- [ ] 原始标注、转换脚本、异常日志、配置、权重和结果表可追溯；
- [ ] 结果产生前不使用“显著提升”“证明有效”等确定性表述。

---

## 4.11 第四章插图规划与绘制规范

### 4.11.1 总体安排

本章最终规划六张主图，采用“动机分析—整体网络—完整融合块—任务驱动机制—LFF—HFF”的递进顺序。整体网络图和 FDTF Block 图负责建立层级关系，核心创新模块则通过多子图展开，避免将全部内容压缩到一张难以阅读的复合图中。六张图共包含两个单面板架构图和十一个带编号子图，共计十三个内容面板。

| 图号 | 建议图名 | 面板安排 | 核心作用 | 完成时机 |
|---|---|---:|---|---|
| 图 4-1 | 频率解耦与任务驱动融合的动机分析 | 3 个子图 | 说明双模态频域差异以及引入任务门控的必要性 | 模型训练和统计完成后补充 |
| 图 4-2 | FDT-Mamba 整体网络架构 | 1 个完整面板 | 说明双流主干、三阶段 FDTF、$P_3/P_4/P_5$ 与检测头的连接关系 | 可立即绘制 |
| 图 4-3 | FDTF 融合核心及外部 DWT/IDWT 接口 | 1 个完整面板 | 说明两组 DWT 子带输入、LFF/HFF、双路低频返回、低频聚合及融合子带输出；DWT/IDWT 只作边界外上下文 | 可立即绘制 |
| 图 4-4 | 任务驱动状态空间建模机制 | 3 个子图 | 展开 TAG、TDG-Mamba 和 TDG-SASF Unit | 可立即绘制 |
| 图 4-5 | 低频融合（LFF）的跨模态交互结构 | 2 个子图 | 展示 LFF 整体流程，并展开 ICMamba 通道交互 | 可立即绘制 |
| 图 4-6 | 高频融合（HFF）结构 | 3 个子图 | 展开完整高频路径、SW-Mamba 及 HFE/候选门控 | 可立即绘制 |

其中，图 4-1 属于证据驱动的动机图，必须使用真实样本、统计量和训练后响应结果，不得用主观绘制的热图或未经实验验证的数据替代。图 4-2 至图 4-6 属于方法结构图，可以在实现完成前依据确定的张量接口绘制，但图中模块名称、输入输出和训练/推理标记必须与最终代码一致。

### 4.11.2 图 4-1：频率解耦与任务驱动融合的动机分析

图 4-1 采用横向三子图布局，三个子图依次回答“模态差异是什么”“频带差异是什么”以及“任务驱动是否带来更准确的融合响应”。

#### （a）RGB–红外模态信息差异

选择具有代表性的配准 RGB–红外图像对，优先覆盖弱光、小目标、遮挡或背景纹理复杂场景。子图从左到右依次放置 RGB 图像、红外图像和统一标注后的目标区域局部放大图。RGB 与红外图像必须使用同一裁剪范围，目标框颜色和类别标记保持一致，以直观呈现 RGB 的纹理、颜色信息与红外的热目标显著性差异。

#### （b）DWT 后不同频带的信息分布

对同一层级的 RGB 和红外特征执行 DWT，分别展示 $LL$ 以及由 $LH/HL/HH$ 组成的高频响应。除特征热图外，右侧增加低频信息熵、目标—背景对比度、高频梯度能量或其他可复现统计量。所有统计必须注明数据集、特征层级、样本数量和归一化方式，用于支撑低频与高频采用不同融合策略的设计动机。

#### （c）固定融合与任务驱动融合对比

选择同一测试样本，对比普通 `Concat/Add`、去除 TAG 的频域融合以及完整 FDT-Mamba 的响应热图。若版面允许，在完整模型一列中进一步展示 $P_3/P_4/P_5$ 对应的 $\alpha_s$，说明不同阶段门控并不共享固定响应。该子图只在模型训练完成后绘制，所有热图必须来自同一可视化方法和同一颜色范围，避免因归一化差异产生误导。

### 4.11.3 图 4-2：FDT-Mamba 整体网络架构

图 4-2 使用横向单面板结构，宽度覆盖论文或学位论文正文版心。左侧放置 RGB 与红外输入，中部绘制拓扑同构、参数独立的双流卷积特征提取主干，在三个对应尺度处插入“外部 DWT → FDTF → 外部 IDWT”路径，右侧依次连接 $P_3/P_4/P_5$、YOLOv8 Neck 和解耦检测头。

图中只展示整体层级，不展开 FDTF 内部细节。RGB 主干和红外主干使用两种固定颜色，FDTF 使用第三种强调色，融合后的 $P_s$ 使用统一的融合色。每个尺度必须画出三类连接：

1. RGB、红外主干特征经外部 DWT 后，将两组子带输入 FDTF；
2. FDTF 将两路增强低频特征分别返回下一阶段 RGB、红外主干；
3. FDTF 的融合子带输出经外部 IDWT 生成 $P_s$，再送入 YOLOv8 Neck。

图中应明确标注三次融合分别发生在 $s\in\{3,4,5\}$ 或对应的实际主干层级。检测端保持为标准 YOLOv8 Neck 与解耦检测头，不绘制为 WaveMamba 的改进 IDWT 检测头。若需要标注特征尺寸，只在每个尺度入口处写一次 $C_s\times H_s\times W_s$，避免在线路上重复堆叠尺寸文字。

### 4.11.4 图 4-3：FDTF 融合核心及外部 DWT/IDWT 接口

图 4-3 使用横向单面板结构，并通过上下两个彩色区域区分 LFF 与 HFF。左侧可保留 $F_s^{RGB}$、$F_s^{IR}$ 及两个中性灰色 DWT 框作为上下文，但 DWT 必须放在 FDTF 大边界框之外。FDTF 的直接输入是两组 $LL/LH/HL/HH$ 子带，而不是空间域主干特征。

低频区域完整绘制以下流程：

```text
LL_RGB、LL_IR
      ↓
LFF
      ↓
LL̂_RGB、LL̂_IR
   ├────────────→ 分别返回 RGB、红外主干
   └→ Concat(C) + 1×1 Conv → LL_fus
```

高频区域将两模态的 $LH/HL/HH$ 输入 HFF，输出唯一一组共享高频子带：

```text
{LH_RGB, HL_RGB, HH_RGB} + {LH_IR, HL_IR, HH_IR}
                              ↓
                         HFF
                              ↓
                    {LĤ, HL̂, HĤ}
```

右侧将 $F_{LL,s}^{fus}$ 与 $\widehat F_{LH,s}/\widehat F_{HL,s}/\widehat F_{HH,s}$ 组成 $\mathcal S_s^{fus}$，并将其作为 FDTF 的子带域输出。$\mathcal S_s^{fus}$ 离开 FDTF 边界后，再经边界外的中性灰色 IDWT 框得到当前尺度检测融合特征 $P_s$。TAG 产生的 $\alpha_s$ 是 FDTF 内部条件信号，从 LFF 虚线连接到 HFF 候选门控；虚线表示条件控制而非新的特征主路。图中不得把双路低频返回与最终低频聚合画成同一条路径，也不得将共享高频复制成 RGB、红外两套输出。

### 4.11.5 图 4-4：任务驱动状态空间建模机制

图 4-4 包含三个横向排列的子图。三个子图宽度不必相等，建议 TAG 占约 25%，TDG-Mamba 占约 35%，TDG-SASF Unit 占约 40%，以保证状态方程和 SASF 空间分支具有足够显示空间。

#### （a）TAG 任务感知门控

实线主路径绘制两个模态特定门控头：

```text
低频 RGB 特征 → Pool/Conv/MLP → z_RGB ─┐
                                       ├→ Logit 融合 → Sigmoid → α_s
低频 IR 特征  → Pool/Conv/MLP → z_IR  ─┘
```

训练监督路径用虚线绘制：

```text
GT boxes → 当前尺度软目标掩码 M_s → L_{α,s}
                                      ↑
                                     α_s
```

虚线区域必须标记 `Training Only`，同时注明推理阶段保留 TAG 前向计算、删除 GT 掩码生成和 $L_{\alpha}$。图中不能将 $M_s$ 直接连接到 TDG-Mamba 或 HFF，以避免产生“推理需要真实目标位置”的误解。

#### （b）TDG-Mamba

TDG-Mamba 子图必须独立、清晰地展示任务增益写入，而不能只作为 TDG-SASF Unit 中的一个无细节方框。输入 $x_t$ 经参数投影产生基础状态空间参数，其中写入矩阵被分解为：

$$
B_{\mathrm{TDG},t}
=
B_{\mathrm{base},t}
+
\alpha_s B_{\mathrm{task},t}.
$$

图中使用两条支路分别表示 $B_{\mathrm{base},t}$ 与 $B_{\mathrm{task},t}$，在乘法节点处将 $\alpha_s$ 作用于任务支路，再在加法节点处生成 $B_{\mathrm{TDG},t}$。$A_t/\Delta_t/C_t/D_{\mathrm{skip}}$ 保持标准生成路径，不与 $\alpha_s$ 相连。状态递推区域至少显示相邻的 $h_{t-1}\rightarrow h_t\rightarrow h_{t+1}$，并明确本模块向后输出完整状态序列 $H=[h_1,\ldots,h_L]$，而非仅输出观测序列。

#### （c）TDG-SASF Unit

子图按照严格前向顺序绘制：

```text
输入序列 X
   ↓
TDG-Mamba 状态转移
   ↓
完整状态序列 H
   ↓
Restore 2D
   ↓
SASF：并行空洞率 {1,3,5}
   ↓
状态域残差
   ↓
Flatten / Sequence Restore
   ↓
Observe：C_t h_t
   ↓
输出特征
```

SASF 区域画出三条不同空洞率的空间路径及其融合节点，残差连接跨越 SASF 而不跨越整个 TDG-SASF Unit。图中使用“State Transition”和“Observation”两个标识区分状态生成与状态观测，突出 SASF 的输入是 Mamba 状态而不是普通卷积特征。

### 4.11.6 图 4-5：低频融合（LFF）的跨模态交互结构

图 4-5 采用两个子图。子图（a）展示 LFF 的整体数据流，突出 ICMamba、TAG、双路 TDG-SASF 与 DCF 的连接关系；子图（b）展开 ICMamba 的交错式跨模态通道交互细节。LFF 的频域外壳和检测出口已由图 4-3 说明，因此本图不再重复 DWT、最终低频聚合和 IDWT。

#### （a）ICMamba

子图同时保留 RGB 与红外两条路径，并依次绘制：

1. 双模态通道投影与对齐；
2. RGB–IR 通道交错序列构造；
3. 正向与反向通道选择性扫描；
4. 双向结果融合；
5. 按原始索引恢复通道顺序；
6. 拆分为 RGB、红外两路；
7. 两个模态各自的分支内残差。

通道交错前后应使用少量彩色通道条示意索引变化，例如将 RGB 通道和红外通道分别用蓝色与橙色表示。扫描轨迹只表示沿通道序列的双向遍历，不画成 SS2D 的二维空间扫描。输出明确标记为 $L_{\mathrm{RGB}}^{IC}$ 和 $L_{\mathrm{IR}}^{IC}$，不得在此处通过 `Concat` 合并为单路。

#### （b）ICMamba 细节

ICMamba 细节图应重点展示通道交错和双向通道扫描。两路低频输入分别经过 `Norm → 1×1 Input Projection → SiLU` 得到 $X_{RGB}^{ch}$ 与 $X_{IR}^{ch}$，随后沿通道维构造交错序列 $U=[IR_1,RGB_1,IR_2,RGB_2,\ldots,IR_C,RGB_C]$。正向与反向通道扫描结果对齐后相加，再按原始交错索引拆回 RGB 与 IR 两路，经过各自输出投影和分支内残差得到 $\widetilde F_{LL,s}^{RGB}$ 与 $\widetilde F_{LL,s}^{IR}$。图中不得把 ICMamba 输出合并为单路特征。

DCF 在开题报告阶段不再单独绘制，正文保留其公式和文字说明即可。

### 4.11.7 图 4-6：高频融合（HFF）结构

图 4-6 建议采用“上方完整分支、下方两个细节子图”的布局。子图（a）横跨整行，子图（b）和（c）在下方并列，从而保证三组高频子带和 SW-Mamba 窗口恢复过程具有足够宽度。

#### （a）高频融合（HFF）完整结构

子图输入为 RGB 与红外的三组高频子带。原始双模态高频输入同时分出三条并行路径：第一条经轻量子带聚合和 SW-Mamba 形成可学习候选，第二条直接经逐点绝对值最大选择形成 HFE 候选，第三条读取原始双模态高频输入并结合当前阶段 $\alpha_s$ 生成候选融合权重 $w_H$。

```text
RGB/IR 对应高频子带
        ├→ 轻量子带聚合 → SW-Mamba → F_H^M
        ├→ HFE 逐点绝对值最大选择 → F_H^{HFE}
        └→ Conv([H^{IR};H^{RGB}]) + λ_g α_s → σ → w_H
                                      ↓
                w_H F_H^M + (1-w_H)F_H^{HFE}
                                      ↓
                              共享融合高频子带
```

三个子带最终输出 $\widehat{LH}_s/\widehat{HL}_s/\widehat{HH}_s$。为控制图面复杂度，三组路径可以完整绘制一组，并使用带括号的“Applied to $LH/HL/HH$”说明其余两组共享相同流程；若三组参数不共享，则改为标注“same topology, independent parameters”。

#### （b）SW-Mamba

SW-Mamba 子图依次画出：

1. 二维高频特征图；
2. 重叠窗口划分；
3. `Unfold` 得到窗口集合；
4. 每个窗口内的正向蛇形序列；
5. 反向蛇形序列；
6. 两个标准 Mamba 扫描结果融合；
7. 逆序列恢复；
8. `Fold` 回二维特征图；
9. 按覆盖次数进行归一化。
10. 经过 `1×1 Conv` 后与 $F_H^0$ 执行分支内残差，得到 $F_H^M$。

正向和反向扫描使用两种颜色，窗口重叠区使用半透明阴影。恢复端必须明确显示覆盖计数图或除法节点，说明真正的重叠窗口输出不是简单拼接。该模块采用标准 Mamba 写入，不再绘制 $B_{\mathrm{task}}$，避免与高频候选门控重复调制。

#### （c）HFE 与任务条件候选门控

左侧画出 RGB、红外对应位置高频响应的绝对值比较，并保留绝对值较大的原符号特征，形成 $F_H^{HFE}$。右侧画出由原始双模态高频输入和当前阶段 $\alpha_s$ 共同生成的候选权重 $w_H$，随后执行：

$$
F_H^{out}
=
w_H\odot F_H^{M}
+
(1-w_H)\odot F_H^{HFE}.
$$

图中使用互补权重标记 $w_H$ 和 $1-w_H$，避免画成两个互不约束的独立门控。该子图需要突出：HFE 负责保留显著局部突变和边缘，SW-Mamba 负责上下文建模，$\alpha_s$ 负责提供检测任务条件，但不直接改写高频 Mamba 状态参数。

### 4.11.8 统一视觉规范

六张图应使用统一的颜色、符号和线型语义：

| 图形语义 | 建议表现 |
|---|---|
| RGB 模态 | 蓝色系 |
| 红外模态 | 橙色或红色系 |
| 双模态融合特征 | 紫色系 |
| 低频路径 | 绿色系背景或边框 |
| 高频路径 | 黄色系背景或边框 |
| 普通特征传递 | 黑色或对应模态颜色的实线 |
| 任务条件控制 | 紫色虚线 |
| 仅训练期监督 | 灰色虚线框，并标记 `Training Only` |
| 残差连接 | 跨模块弧线与加法节点 |
| 拼接 | `Concat(C)`，不能使用加法符号替代 |
| 逐元素加法 | 圆形 `+` 节点 |
| 逐元素乘法/门控 | 圆形 `×` 节点 |

所有图统一采用从左到右的主数据流。只有状态递推、训练监督或返回原主干的连接允许使用局部上下布局。模块名首次出现时使用“英文全称（缩写）”，之后统一使用缩写。图内公式仅保留能够区分创新机制的核心表达，例如 $B_{\mathrm{TDG}}=B_{\mathrm{base}}+\alpha_sB_{\mathrm{task}}$ 和高频候选融合公式，其余推导放在正文中。

### 4.11.9 不单独占用图号的内容

以下内容不再分别建立独立图：

- DWT 与 IDWT：仅在图 4-2 或图 4-3 中作为 FDTF 边界外的分解/重建接口简示；
- 标准 Mamba 或标准 SS2D；
- 单独的 SASF；
- 单独的 HFE；
- 低频 `Concat + 1×1 Conv`；
- 高频轻量子带聚合；
- 标准 YOLOv8 Neck 与检测头；
- GT 软掩码生成；
- 损失函数总览；
- 训练和推理路径总图。

损失设计通过公式和训练路径文字说明，TAG 的训练/推理差异则集中在图 4-4（a）的实线与虚线中表达。若后续发现训练目标或部署路径发生实质性变化，应优先更新图 4-4（a）和图 4-3，而不是新增重复结构图。

### 4.11.10 推荐绘制顺序与验收标准

结构图的实际绘制顺序建议为：

1. 先绘制图 4-3，锁定一个 FDTF Block 的全部张量入口和出口；
2. 再绘制图 4-4，确认 $\alpha_s$、状态序列和 SASF 的接口；
3. 绘制图 4-5 和图 4-6，分别固定低频与高频内部机制；
4. 根据已经确定的 FDTF 接口绘制图 4-2，避免整体图与模块图不一致；
5. 完成训练、频带统计和可视化实验后绘制图 4-1。

每张图完成后需要检查以下内容：

- 图中每个输入均能在正文中找到来源；
- 图中每个输出均在后续模块或损失中实际使用；
- 实线、虚线、残差、拼接、加法和乘法的语义一致；
- 训练期路径与推理期路径能够仅通过图例区分；
- RGB、红外、低频、高频和融合特征的颜色在六张图中保持一致；
- 图 4-2 与图 4-3 均将 DWT/IDWT 放在 FDTF 边界外，并保持“两路增强低频 + 一组重建子带”的 FDTF 输出契约；
- 图 4-3 与图 4-5 保持双路低频返回；
- 图 4-3 与图 4-6 保持单组共享高频；
- 图 4-4 中只有 TDG-Mamba 的 $B$ 写入接受任务增益；
- 图 4-6 中 SW-Mamba 使用标准 Mamba，高频任务信息通过候选门控注入；
- 所有字号在最终缩放到正文版心后仍然清晰可读。

完成上述验收后，六张图即可分别承担动机证据、系统总览、融合闭环和三个核心机制层级，不需要再增加重复的模块示意图。
