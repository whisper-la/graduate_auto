_base_ = '../rtmdet/code/configs/rtmdet/rtmdet_s_8xb32-300e_coco.py'

data_root = '/root/datasets/Cityscapes/processed/coco_7cls_v1/images/'
annotations = '/root/graduate_auto/derived_annotations/cityscapes'
metainfo = dict(classes=('pedestrian', 'car', 'truck', 'bus', 'motorcycle', 'bicycle'))
load_from = '/root/graduate_auto/third_party/cityscapes-finetune/rtmdet-s-coco-6cls.pth'
work_dir = '/root/graduate_auto/third_party/cityscapes-finetune/output/rtmdet-s/seed3407'
randomness = dict(seed=3407)

model = dict(backbone=dict(init_cfg=None), bbox_head=dict(num_classes=6))

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(640, 640), keep_ratio=False),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor')),
]

train_dataloader = dict(
    batch_size=28, num_workers=4,
    dataset=dict(data_root=data_root, data_prefix=dict(img='train/'),
                 ann_file=f'{annotations}/instances_train_6cls_with_ignore.json',
                 metainfo=metainfo))
val_dataloader = dict(
    batch_size=28, num_workers=4,
    dataset=dict(data_root=data_root, data_prefix=dict(img='val/'),
                 ann_file=f'{annotations}/instances_val_6cls_with_ignore.json',
                 metainfo=metainfo, pipeline=test_pipeline))
test_dataloader = val_dataloader
val_evaluator = dict(ann_file=f'{annotations}/instances_val_6cls_with_ignore.json',
                     proposal_nums=(1, 10, 100))
test_evaluator = val_evaluator

train_cfg = dict(max_epochs=50, val_interval=1, dynamic_intervals=[])
optim_wrapper = dict(type='AmpOptimWrapper', loss_scale=dict(init_scale=128),
                     optimizer=dict(lr=0.00025))
param_scheduler = [
    dict(type='LinearLR', start_factor=1.0e-3, by_epoch=False, begin=0, end=500),
    dict(type='CosineAnnealingLR', eta_min=0.0000125, begin=25, end=50, T_max=25,
         by_epoch=True, convert_to_iter_based=True),
]

train_pipeline_stage2 = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(640, 640), keep_ratio=False),
    dict(type='YOLOXHSVRandomAug'),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs'),
]
custom_hooks = [
    dict(type='EMAHook', ema_type='ExpMomentumEMA', momentum=0.0002,
         update_buffers=True, priority=49),
    dict(type='PipelineSwitchHook', switch_epoch=45, switch_pipeline=train_pipeline_stage2),
]
default_hooks = dict(checkpoint=dict(interval=1, max_keep_ckpts=1,
                                     save_best='coco/bbox_mAP', rule='greater'))
