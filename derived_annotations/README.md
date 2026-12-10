# RT-DETR crowd 增强标注

本目录保存 KITTI 与 Cityscapes 的本地派生 COCO 标注。原始正标注保持不变，`metadata/ignored_regions_*.json` 中的区域按 `applies_to` 展开为对应类别的 `iscrowd=1` 标注。

RT-DETR 训练加载器先保留 crowd，并让它与普通框一起经过裁剪、翻转和缩放；增强完成后才将其拆为分类别忽略框。忽略框不进入匈牙利匹配、L1 或 GIoU；对未匹配查询，若预测框至少 50% 的自身面积落入对应类别忽略区，则屏蔽该类别的 VFL 项。COCO 验证器仍按 crowd 语义处理相应检测。该协议用于统一 COCO AP，不等同于 KITTI 官方 AP_R40。

| 数据集 | 划分 | 正框 | crowd | SHA-256 |
|---|---|---:|---:|---|
| KITTI | train | 17,298 | 17,550 | `6839ee0d277a3f8ea9d2b42d51f9bc3854f21f6876a69f9482978e0d36f1b9eb` |
| KITTI | val | 17,558 | 19,471 | `5fd4030193bc976cb34db505ee854147b140c46f3ea4d2632496de19b227b3fb` |
| Cityscapes | train | 52,298 | 3,659 | `ec375393e803fc08bff87da22f6ea10e2fe1bea0c789edccb17b5f0747a79bdb` |
| Cityscapes | val | 10,157 | 537 | `6311f3ff6b5aff67231510a91f765824c9a93ff6f71b7a89389e1d1bf05d4e14` |

重新生成时执行：

```bash
python3 scripts/data/build_coco_ignore_annotations.py \
    --annotations <instances_train_or_val.json> \
    --ignore-regions <ignored_regions_train_or_val.json> \
    --output <instances_train_or_val_with_ignore.json>
```

每个输出 JSON 的 `ignore_integration` 字段保存转换策略、源文件路径、源文件 SHA-256 和分类别 crowd 数量。
