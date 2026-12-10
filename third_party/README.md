# Cityscapes 第三方资料

归档目录中的 `code/` 为作者仓库，`commit.txt` 记录实际提交，`SHA256SUMS` 记录完整下载文件的校验值。带 `.part` 的文件是未完成下载。许可证栏描述代码或源代码归档的声明。

| 候选 | 年份 | 官方来源与选用产物 | 代码许可证 |
| --- | --- | --- | --- |
| Butter | [2025 · ACM Multimedia](https://doi.org/10.1145/3746027.3754865) | [代码](https://github.com/Aveiro-Lin/Butter) · [Cityscapes best.pt](https://huggingface.co/Christopher-Lim/Butter/blob/main/Butter%20Weight/Cityscapes/best.pt) → `butter/best.pt` | AGPL-3.0 |
| Hyper-YOLO | [2025 · IEEE TPAMI](https://ieeexplore.ieee.org/document/10818703/) | [代码](https://github.com/iMoonLab/Hyper-YOLO) · [S 权重 v0.1](https://github.com/iMoonLab/Hyper-YOLO/releases/download/v0.1/hyper-yolos.pt) → `hyper-yolo/hyper-yolos.pt` | AGPL-3.0 |
| YOLOv9 | [2024 · ECCV](https://doi.org/10.1007/978-3-031-72751-1_1) | [代码](https://github.com/WongKinYiu/yolov9) · [C 转换版 v0.1](https://github.com/WongKinYiu/yolov9/releases/download/v0.1/yolov9-c-converted.pt) → `yolov9/yolov9-c-converted.pt` | GPL-3.0 |
| YOLOv10 | [2024 · NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c34ddd05eb089991f06f3c5dc36836e0-Abstract.html) | [代码](https://github.com/THU-MIG/yolov10) · [S 权重 v1.1](https://github.com/THU-MIG/yolov10/releases/download/v1.1/yolov10s.pt) → `yolov10/yolov10s.pt` | AGPL-3.0 |
| YOLOv12 | [2025 · NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2025/hash/7103444259031cc58051f8c9a4868533-Abstract-Conference.html) | [代码](https://github.com/sunsmarterjie/yolov12) · [S 权重 v1.0](https://github.com/sunsmarterjie/yolov12/releases/download/v1.0/yolov12s.pt) → `yolov12/yolov12s.pt` | AGPL-3.0 |
| YOLO26-M | [2026 · 官方发布](https://docs.ultralytics.com/models/yolo26) | [Ultralytics v8.4.218](https://github.com/ultralytics/ultralytics/tree/v8.4.218) → `yolo26/code/` · [COCO 检测权重](https://huggingface.co/Ultralytics/YOLO26/blob/main/yolo26m.pt) → `yolo26/yolo26m.pt` | AGPL-3.0 |
| DEIMv2-S | [2025 · arXiv 首版](https://arxiv.org/abs/2509.20787v1) | [作者源码](https://github.com/Intellindust-AI-Lab/DEIMv2) → `deimv2/code/` · [DINOv3-S COCO 权重与配置](https://huggingface.co/Intellindust/DEIMv2_DINOv3_S_COCO) → `deimv2/model.safetensors`、`deimv2/config.json` | [作者许可证](deimv2/code/LICENSE.md) |
| DEIMv2-M | [2025 · arXiv 首版](https://arxiv.org/abs/2509.20787v1) | 复用 `deimv2/code/` · [COCO 权重与配置](https://huggingface.co/Intellindust/DEIMv2_DINOv3_M_COCO) → `deimv2/m/` | [作者许可证](deimv2/code/LICENSE.md) |
| DEIMv2-L | [2025 · arXiv 首版](https://arxiv.org/abs/2509.20787v1) | 复用 `deimv2/code/` · [COCO 权重与配置](https://huggingface.co/Intellindust/DEIMv2_DINOv3_L_COCO) → `deimv2/l/` | [作者许可证](deimv2/code/LICENSE.md) |
| RT-DETRv4-L | [2026 · ECCV](https://arxiv.org/abs/2510.25257) | [作者源码](https://github.com/AIMIA-PKU/RT-DETRv4) → `rt-detrv4/code/` · [COCO 权重](https://drive.google.com/file/d/1shO9EzZvXZyKedE2urLsN4dwEv8Jqa_8/view) → `rt-detrv4/RTv4-L-hgnet.pth` | Apache-2.0 |
| YOLOv13-L | [2025 · arXiv 首版](https://arxiv.org/abs/2506.17733) | [作者源码及发布版本](https://github.com/iMoonLab/yolov13/releases/tag/yolov13) → `yolov13/code/` · [COCO 权重](https://github.com/iMoonLab/yolov13/releases/download/yolov13/yolov13l.pt) → `yolov13/yolov13l.pt` | AGPL-3.0 |
| RT-DETR | [2024 · CVPR](https://openaccess.thecvf.com/content/CVPR2024/html/Zhao_DETRs_Beat_YOLOs_on_Real-time_Object_Detection_CVPR_2024_paper.html) | [代码](https://github.com/lyuwenyu/RT-DETR/tree/main/rtdetr_pytorch) · [R18 COCO 权重](https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth) → `rt-detr/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth` | Apache-2.0 |

## 其余 COCO 对比模型

以下模型已纳入 Cityscapes 六类对比。每个目录的 `commit.txt` 和 `SHA256SUMS` 记录源码提交和权重校验值。

| 模型 | 年份 | 本地权重 | 来源 |
| --- | --- | --- | --- |
| RT-DETRv3-R18 | 2024 | `rt-detrv3/rtdetrv3_r18vd_6x.pdparams` | [PaddleDetection 配置和权重](https://github.com/PaddlePaddle/PaddleDetection/tree/develop/configs/rtdetrv3) · [PyTorch 转换权重](https://github.com/yyq19990828/DETR-series/releases/tag/v0.1.0) 用于统一测速 |
| D-FINE-S / M / L | 2025 · ICLR | `d-fine/dfine_s_coco.pth`、`d-fine/dfine_m_coco.pth`、`d-fine/dfine_l_coco.pth` | [代码](https://github.com/Peterande/D-FINE) · [作者权重库](https://huggingface.co/Peterande/D-FINE/tree/main) |
| YOLOv8s | 2023 | `yolov8/yolov8s.pt` | [Ultralytics v8.3.0](https://github.com/ultralytics/ultralytics/tree/v8.3.0) · [权重](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt) |
| FCOS R50-FPN | 2019 | `torchvision/fcos_resnet50_fpn_coco-99b0c9b7.pth` | [Torchvision 模型库](https://docs.pytorch.org/vision/stable/models.html#object-detection) |
| Faster R-CNN R50-FPN | 2015 | `torchvision/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth` | [Torchvision 模型库](https://docs.pytorch.org/vision/stable/models.html#object-detection) |
| DINO-R50 5-scale | 2023 · ICLR | `dino/checkpoint0011_5scale.pth` | [代码](https://github.com/IDEA-Research/DINO) · [作者权重](https://drive.google.com/file/d/1DEoJzk8NL1hHQqTtDSkSHj5K6PRJ8bXq/view) |
| RTMDet-S | 2022 | `rtmdet/rtmdet_s_8xb32-300e_coco_20220905_161602-387a891e.pth` | [MMDetection v3.3.0 配置和权重](https://github.com/open-mmlab/mmdetection/tree/v3.3.0/configs/rtmdet) |
| Co-Deformable-DETR-R50 | 2023 · ICCV | `co-detr/co_deformable_detr_r50_1x_coco.pth` | [作者代码和权重目录](https://github.com/Sense-X/Co-DETR) · [下载镜像](https://huggingface.co/dronefreak/co-deformable-detr-r50-1x-coco) |
| YOLO-MS-S | 2025 · TPAMI | `yolo-ms/yoloms-s-coco-previous.pth` | [作者模型库](https://github.com/FishAndWasabi/YOLO-MS/blob/main/docs/model_zoos.md)，选用 8.1M 参数旧版及其配套配置 |

## Cityscapes 六类 AP 评估

复现总表的 AP 列以百分比表示，列名以 `_pct` 结尾，例如 `mAP50_95_pct` 的 37.04 表示 37.04%。`parameters_M` 以百万参数为单位，`flops_GFLOPs` 以十亿浮点操作为单位，`fps` 以帧/秒为单位，`latency_ms` 和 `round_latency_ms` 以毫秒为单位。上述数值在总表统一保留两位小数。完整精度的 AP 和延迟分别见 `metrics_source` 对应文件和 `unified_fps.csv`。两张表均已写入统一复测的参数量和 GFLOPs，口径见 `flops_method`。RT-DETRv3-R18 使用转换后的 PyTorch 模型计数。[结果表](reproduction_results.csv) · [RT-DETRv3 官方统计](https://github.com/PaddlePaddle/PaddleDetection/tree/develop/configs/rtdetrv3)

在仓库根目录执行。沿用现有 Blackwell 环境的 PyTorch 和 torchvision，补齐作者代码需要的通用运行依赖。脚本按模型加载对应作者仓库中的模块。

```bash
city_py=.conda/envs/rtdetr-blackwell/bin/python3
"$city_py" -m pip install 'numpy<2' 'opencv-python>=4.6,<4.12' matplotlib pandas seaborn scipy PyYAML requests tqdm Pillow psutil py-cpuinfo pycocotools ultralytics-thop einops dill huggingface-hub
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
```

先执行单张验证，再执行完整评估。把 `model` 换成下列命令名。完整评估会输出预测 JSON 和指标 JSON 到 `third_party/results/<model>/`。脚本默认读取实际存在的 Cityscapes 验证图像目录，可用 `--images` 指定其他图像根目录。

```bash
model=hyper-yolo
"$city_py" third_party/cityscapes_predict.py "$model" --limit 1
"$city_py" third_party/cityscapes_predict.py "$model"
```

命令名为 `butter`、`hyper-yolo`、`yolov9`、`yolov10`、`yolov12`、`yolo26`、`deimv2`、`deimv2-m`、`deimv2-l`、`rt-detrv4`、`yolov13`。脚本统一输出 Cityscapes 六类 COCO 指标，排除 `rider`。汇总表记录 AP、AP50、AP75 和小、中、大目标 AP。[结果表](reproduction_results.csv) · [核验报告](cityscapes_report.md)

复测本地训练的 Butter-m 时使用 `local-butter`，读取第 52 轮最佳权重，结果保存在 `results/local-butter/`。

DEIMv2 的模型入口依赖 `faster-coco-eval` 和 `safetensors`。本地 Blackwell 环境已安装，最终 AP 仍由共享入口的 `pycocotools` 计算。

RT-DETRv4 的作者代码入口还需要 `calflops`、`transformers` 和 `tensorboard`。

新增的评估命令名为 `yolov8`、`d-fine-s`、`d-fine-m`、`d-fine-l`、`fcos`、`faster-rcnn`、`dino`、`rtmdet`、`yolo-ms`、`co-detr` 和 `rt-detrv3`。DINO、FCOS、Faster R-CNN 和 Co-DETR 沿用原配置的等比例缩放，其余模型也沿用各自推理入口的预处理。所有指标按原图标注面积计算。

本地运行 DINO 时，可变形注意力使用作者提供的 PyTorch 参考实现。RTMDet 与 YOLO-MS 使用 `.conda/openmmlab` 中适配本机 PyTorch 的 MMCV 2.2 CUDA 算子，且需要 `.conda/openmmlab-albu`。Co-DETR 在相同的 CUDA 算子上使用 `.conda/openmmlab-legacy` 中的 MMCV 1.7 Python 接口。运行时将相关目录加入 `PYTHONPATH`，且将旧版接口目录放在最前面。DINO 的配置解析也从 `.conda/openmmlab` 读取 `addict` 和 `yapf`。

RT-DETRv3 使用 `.conda/paddle-city-runtime` 中的 Paddle GPU 3.3.0 读取作者的 `.pdparams`，运行时加载本机已有的 CUDA 12.8 库。在仓库根目录运行以下命令：

```bash
city_py=.conda/envs/rtdetr-blackwell/bin/python3
city_cuda_libs=$(find .conda/envs/rtdetr-blackwell/lib/python3.11/site-packages/nvidia -type d -name lib -printf "$PWD/%p\n" | paste -sd:)
LD_LIBRARY_PATH="$PWD/.conda/envs/rtdetr-blackwell/lib:/usr/lib/wsl/lib:$city_cuda_libs" \
    PYTHONPATH="$PWD/.conda/paddle-city-runtime:$PWD/.conda/openmmlab-albu:$PWD/.conda/openmmlab" \
    OMP_NUM_THREADS=1 "$city_py" third_party/cityscapes_predict.py rt-detrv3
```

## 整表统一 Benchmark

在仓库根目录执行。新建的 `cityscapes-benchmark` 环境使用 Python 3.11、PyTorch 2.11.0+cu128 和 RTX 5070。激活时会自动加载该环境的 C++ 和 WSL CUDA 运行库。每个模型在独立进程中使用同一个 Python，作者仓库和 MMCV 兼容层按模型加载。

```bash
conda activate "$PWD/.conda/envs/cityscapes-benchmark"
python3 third_party/benchmark_cityscapes.py --smoke
python3 third_party/benchmark_cityscapes.py
```

`--smoke` 执行单图检测并输出参数量和 GFLOPs。`--model 'RT-DETRv4-S + FDCP-P3' --smoke` 可只检查指定模型。整表测速完成后写入 `third_party/unified_fps.csv`，包含实际测速权重、类别评估口径、参数量、GFLOPs、FPS、延迟、三轮耗时以及硬件和软件版本。[统一 FPS 表](unified_fps.csv) 当前保留 33 条测速记录。测速数据已按模型和 `num_classes` 写入 [复现结果总表](reproduction_results.csv)。总表的 `checkpoint` 记录 AP 评估所用权重，RT-DETRv3-R18 (COCO) 的测速权重见统一 FPS 表。

YOLOv10-S、Hyper-YOLO-S、YOLO26-M 和 YOLOv13-L 从 COCO 权重初始化，在 Cityscapes 七类上各微调 50 轮，再用各自的 `best.pt` 对同一批 500 张验证图做六类复测和测速。微调权重的评估日志与测速原始记录位于 [results/cityscapes-ft/](results/cityscapes-ft/)，表中带 `(COCO)` 的行对应公开权重直测。

D-FINE-S/M/L 和 RT-DETRv3-R18 从映射到六类的 COCO 权重初始化，在 Cityscapes 六类上各微调 50 轮。D-FINE 按训练验证 AP 选择 EMA 权重复测，S 和 L 分别选中第一阶段的第 39 和第 45 轮，M 选中第二阶段的第 48 轮。RT-DETRv3-R18 对 [50 轮 EMA 权重逐一复评](results/cityscapes-ft/rt-detrv3-cityscapes/epoch_metrics.csv)，按六类 AP 选权重，再用标准 COCOeval 核对所选结果。

第二、三批中的 RT-DETRv4-S、DEIMv2-S、DEIMv2-M 和 RTMDet-S 均在 Cityscapes 六类上微调 50 轮，分别选第 50、48、48 和 50 轮的 EMA 权重进行验证和测速。DEIMv2-S 的轮次根据检查点保存时间和 TensorBoard 验证记录确认。[微调复测记录](results/cityscapes-ft/)

以下为退役 R18 实验的历史测速。本地训练权重已清理，原始结果和测速记录分别保存在历史表中。 [R18 历史结果](results/r18-history/reproduction_results.csv) · [R18 历史测速](results/r18-history/unified_fps.csv)

| 模型 | 部署参数量 M | GFLOPs | FPS | 延迟 ms |
| --- | ---: | ---: | ---: | ---: |
| RT-DETR-R18 | 19.89 | 58.04 | 84.73 | 11.80 |
| RT-DETR-R18 (COCO) | 19.98 | 58.36 | 84.29 | 11.86 |
| FDCP | 20.45 | 117.52 | 58.21 | 17.18 |
| FDCP+BRHC Local8 | 20.45 | 117.52 | 60.37 | 16.57 |
| FDCP-P2W64 | 20.03 | 97.58 | 64.88 | 15.41 |
| FDCP-P2D1 | 20.15 | 102.40 | 63.02 | 15.87 |
| FDCP-P3 | 19.84 | 72.39 | 74.75 | 13.38 |
| FDCP-P3+BRHC P3-only | 19.84 | 72.39 | 76.86 | 13.01 |
| FDCP-P3+BRHC P3-only Stride4 | 19.84 | 72.39 | 80.12 | 12.48 |
| FDCP-P3+BRHC D3-only | 19.84 | 72.39 | 83.16 | 12.03 |
| FDCP-P3+BRHC P3+P4 | 19.84 | 72.39 | 76.86 | 13.01 |
| FDCP-P3+BRHC D3+U3 | 19.84 | 72.39 | 76.27 | 13.11 |
| FDCP-P3+BRHC D3+U3+E5 | 19.84 | 72.39 | 75.75 | 13.20 |
| FDCP-P3+BRHC U3-only | 19.84 | 72.39 | 72.86 | 13.72 |
| FDCP-P3+Out3Split | 19.43 | 67.19 | 76.54 | 13.06 |
| FDCP-P2D1+Out3Split | 19.74 | 97.20 | 66.59 | 15.02 |
| FDCP-D3Sep | 19.92 | 110.82 | 61.31 | 16.31 |
| FDCP-P2D1+D3Sep | 19.63 | 95.72 | 68.31 | 14.64 |
| FDCP-Layerwise Scale | 20.40 | 110.76 | 59.95 | 16.68 |

[完整测速记录](results/repvgg_fused.json) · [FDCP 融合计算明细](results/fdcp/flops_cityscapes_fdcp_fused.csv) · [R18 融合计算明细](results/fdcp/flops_cityscapes_baseline_fused.csv)

- 输入为相同的 16 张 Cityscapes 验证图像，统一缩放到 640×640，batch 1。每个模型按其需要提前归一化，输入留在 GPU。所有模型使用 PyTorch CUDA FP32，关闭 TF32。
- 计时从预处理完毕的 GPU 输入开始，到 GPU 输出检测框、分数和类别结束。计入各模型适用的框解码、Top-K 或 NMS，以及最终的分数过滤（大于 0.001）。YOLO 系列的 NMS IoU 阈值为 0.7，其他模型沿用各自的后处理配置。最多保留 300 个输出，模型原生上限较低时沿用其上限。六类映射在 AP 评估时应用。文件读取、缩放、归一化、主机与 GPU 之间的数据传输以及 AP 计算均在计时之外。
- 参数量统计实际部署形态的模型参数，含冻结参数，排除缓冲区和融合后停用的 RepVGG 分支。默认按统一测速所用的模型形态计数。
- GFLOPs 用同一张固定抽样图像，从 GPU 输入到检测输出执行一次 `FlopCounterMode`。一次乘加计 2 FLOPs，只累加当前 PyTorch 注册了计数规则的算子。未注册的 `grid_sample`、自定义 CUDA 注意力和 NMS 等操作仍计入 FPS 耗时。两阶段检测器的计算量可能随候选框数量变化。计数在 FPS 计时之外单独执行。
- 预热 50 次，同步计时 3 轮，每轮 200 次。表中延迟取三轮平均单图延迟的中位数，并由该延迟换算 FPS。
- YOLOv12 的注意力在测速入口启用 PyTorch FP32 SDPA。DINO、Co-DETR 的可变形注意力使用本机 MMCV CUDA 算子。RT-DETRv3-R18 (COCO) 使用由原 Paddle 检查点转换的 PyTorch 权重测速，本地代码提交为 `1a675c1db244ffee7a46fc06f5d27408c3dc19cb`。在全部 500 张 Cityscapes 验证图像上按原预处理复核，PyTorch 与 Paddle 的六类 AP 均为 28.18%，差约 0.00001 个百分点。[RT-DETRv3 转换来源](https://github.com/yyq19990828/DETR-series/releases/tag/v0.1.0)
