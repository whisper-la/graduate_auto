# 第三章 R18 历史方法设计

第三章的早期实验以第一版 RT-DETR-R18 为基线，研究道路场景的小目标检测。基线使用 PResNet-R18、混合编码器和三层 Transformer 解码器，保留原生匈牙利匹配、VFL/L1/GIoU 和去噪监督。

该阶段实验使用原 FDCP＋BRHC D2 Local8，输出 P2/P3/P4。训练期在 D2 安全背景上使用 8×8 窗口，取窗步长 8，权重 0.01。

## 历史实验

RT-DETR-R18 对应 [CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Zhao_DETRs_Beat_YOLOs_on_Real-time_Object_Detection_CVPR_2024_paper.html)。下表中的年份为本地实验年份。

| 模型 | 实验年份 | 改动位置 | Cityscapes 六类 AP50–95 |
| --- | --- | --- | ---: |
| FDCP | 2026 | 编码器跨尺度融合。引入 C2 细节流，输出 P2/P3/P4，保留 C5 尺度内编码 | 37.037% |
| FDCP-P3 | 2026 | 六类训练。保留 C2 细节流，使用 P3/P4/P5 检测 | 35.175% |
| FDCP+BRHC Local8 | 2026 | 在 D2 的安全背景上施加步长 8 的局部高频正则 | 37.585% |
| FDCP-P3+BRHC D3-only | 2026 | 速度优先变体。在融合前的 D3 上施加局部高频正则，窗口 8×8、取窗步长 8，权重 0.01 | 35.718% |
| FDCP-P3+BRHC P3-only Stride4 | 2026 | 消融对照。在 P3 融合输出上施加局部高频正则，窗口 8×8、取窗步长 4 | 35.581% |

统一测速中，D3-only 为 83.16 FPS，原始 RT-DETR-R18 为 84.73 FPS，两者相差 1.57 FPS。六类评估 AP 为 35.72% 对 34.05%，小目标 AP 为 7.23% 对 5.83%。与同为六类训练的无正则 FDCP-P3 相比，D3-only 的 AP 提升 0.54 个百分点、AP75 提升 1.04 个百分点，小目标 AP 降低 0.45 个百分点。[复现结果总表](../../../third_party/results/r18-history/reproduction_results.csv)

BRHC Local8 在 FDCP 上增加训练期高频正则。表内结果来自各组最佳 EMA 权重在 500 张验证图像上的单种子复测，统一排除 `rider`。[复测结果](../../../third_party/results/r18-history/reproduction_results.csv)
