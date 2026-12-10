# RT-DETRv4 道路小目标检测实验

从项目根目录启动训练。把仓库检出到 `datasets/` 的同级目录。S、M 和 L 配置共用以下 Cityscapes 数据路径。

- 图片位于 `../datasets/Cityscapes/processed/coco_7cls_v1/images/{train,val}`。
- v4 六类标注位于 `../datasets/Cityscapes/processed/coco_6cls_v4/annotations/instances_{train,val}_6cls_with_ignore.json`。

## 服务器检出

在服务器上使用有权读取私有仓库的 GitHub 凭据。

```bash
cd /home/user/whisper/graduate_workspace
git clone --depth 1 https://github.com/whisper-la/graduate_auto.git graduate_auto
cd graduate_auto
```

训练前，把本地的 `rt-detrv4-s-coco-6cls.pth`、`rt-detrv4-m-coco-6cls.pth` 和 `rt-detrv4-l-coco-6cls.pth` 复制到服务器项目的 `third_party/cityscapes-finetune/`。只跑某一档时，复制该档位的权重即可。

## 训练环境

可使用已经配好的 Python 3.11 和 PyTorch CUDA 环境。若需要新建环境，以下命令使用已验证的 PyTorch 2.11、torchvision 0.26 和 CUDA 12.8 组合。

```bash
conda create -n rt-detrv4 python=3.11 pip
conda activate rt-detrv4
python3 -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python3 -m pip install -r third_party/rt-detrv4/code/requirements.txt
```

## Cityscapes 训练

S、M 和 L 的 baseline 与 FDCP 配置都在 `third_party/cityscapes-finetune/`，默认训练 120 轮。下面以当前 M + FDCP 为例。换档位时同时选择对应的 YAML 和六类初始化权重，每次新训练指定一个独立的输出目录。

```bash
python3 third_party/rt-detrv4/code/train.py \
    -c third_party/cityscapes-finetune/rt-detrv4-m-fdcp.yml \
    -t third_party/cityscapes-finetune/rt-detrv4-m-coco-6cls.pth \
    --seed 3407 --use-amp \
    --output-dir third_party/cityscapes-finetune/output/rt-detrv4-m-fdcp-run01/seed3407
```

跨机器续训时，另行带上对应实验的完整检查点和日志，用 `-r` 指定检查点，并沿用该次实验的配置、种子和 batch。评估 v4 时，使用对应训练配置和检查点，并加 `--test-only`。数据、训练产物和本机 Conda 环境由各机器单独管理。 [FDCP 设计](docs/chapter3/method/fdcp_rtdetrv4_current_design.md)
