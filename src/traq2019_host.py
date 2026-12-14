"""Host the TRAQ 2019 RoI Transformer checkpoint (AerialDetection epoch_12.pth) in mmrotate.

Env: py3.10, torch 1.13 CPU, mmcv-full 1.7.2, mmdet 2.28.2, mmrotate 0.3.4.
Set TRAQ_CKPT to the path of epoch_12.pth (Google Drive link in MingZx8/satellite).
"""
import torch, sys, numpy as np, cv2, time, math
from mmcv import ConfigDict
from mmdet.models import build_detector
import mmrotate  # noqa

CLASSES = ('plane', 'baseball-diamond', 'bridge', 'ground-track-field', 'small-vehicle',
           'large-vehicle', 'ship', 'tennis-court', 'basketball-court', 'storage-tank',
           'soccer-ball-field', 'roundabout', 'harbor', 'swimming-pool', 'helicopter')


def wrap(x):
    return ConfigDict({k: wrap(v) for k, v in x.items()}) if isinstance(x, dict) else x


def build(angle_version='oc'):
    cfg = wrap(dict(
        type='RoITransformer',
        backbone=dict(type='ResNet', depth=50, num_stages=4, out_indices=(0, 1, 2, 3), frozen_stages=1,
                      norm_cfg=dict(type='BN', requires_grad=True), norm_eval=True, style='pytorch'),
        neck=dict(type='FPN', in_channels=[256, 512, 1024, 2048], out_channels=256, num_outs=5),
        rpn_head=dict(type='RotatedRPNHead', in_channels=256, feat_channels=256, version=angle_version,
                      anchor_generator=dict(type='AnchorGenerator', scales=[8], ratios=[0.5, 1.0, 2.0],
                                            strides=[4, 8, 16, 32, 64]),
                      bbox_coder=dict(type='DeltaXYWHBBoxCoder', target_means=[.0, .0, .0, .0],
                                      target_stds=[1.0, 1.0, 1.0, 1.0]),
                      loss_cls=dict(type='CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
                      loss_bbox=dict(type='SmoothL1Loss', beta=1.0 / 9.0, loss_weight=1.0)),
        roi_head=dict(
            type='RoITransRoIHead', version=angle_version, num_stages=2, stage_loss_weights=[1, 1],
            bbox_roi_extractor=[
                dict(type='SingleRoIExtractor', roi_layer=dict(type='RoIAlign', output_size=7, sampling_ratio=0),
                     out_channels=256, featmap_strides=[4, 8, 16, 32]),
                dict(type='RotatedSingleRoIExtractor',
                     roi_layer=dict(type='RoIAlignRotated', out_size=7, sample_num=2, clockwise=True),
                     out_channels=256, featmap_strides=[4, 8, 16, 32])],
            bbox_head=[
                dict(type='RotatedShared2FCBBoxHead', in_channels=256, fc_out_channels=1024, roi_feat_size=7,
                     num_classes=15,
                     bbox_coder=dict(type='DeltaXYWHAHBBoxCoder', angle_range=angle_version, norm_factor=None,
                                     edge_swap=False, target_means=[0., 0., 0., 0., 0.],
                                     target_stds=[0.1, 0.1, 0.2, 0.2, 1]),
                     reg_class_agnostic=True,
                     loss_cls=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
                     loss_bbox=dict(type='SmoothL1Loss', beta=1.0, loss_weight=1.0)),
                dict(type='RotatedShared2FCBBoxHead', in_channels=256, fc_out_channels=1024, roi_feat_size=7,
                     num_classes=15,
                     bbox_coder=dict(type='DeltaXYWHAOBBoxCoder', angle_range=angle_version, norm_factor=None,
                                     edge_swap=False, proj_xy=False, target_means=[0., 0., 0., 0., 0.],
                                     target_stds=[0.05, 0.05, 0.1, 0.1, 0.5]),
                     reg_class_agnostic=False,
                     loss_cls=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
                     loss_bbox=dict(type='SmoothL1Loss', beta=1.0, loss_weight=1.0))]),
        train_cfg=None,
        test_cfg=dict(
            rpn=dict(nms_pre=2000, max_per_img=2000, nms=dict(type='nms', iou_threshold=0.7), min_bbox_size=0),
            rcnn=dict(nms_pre=2000, min_bbox_size=0, score_thr=0.05,
                      nms=dict(type='nms_rotated', iou_thr=0.1), max_per_img=2000))))
    model = build_detector(cfg)
    import os
    ck = torch.load(os.environ.get('TRAQ_CKPT', 'epoch_12.pth'), map_location='cpu')['state_dict']
    new = model.state_dict()

    def rename(k):
        if k.startswith('bbox_head.'):
            return 'roi_head.bbox_head.0.' + k[len('bbox_head.'):]
        if k.startswith('rbbox_head.'):
            return 'roi_head.bbox_head.1.' + k[len('rbbox_head.'):]
        return k
    mapped = {}
    for k, v in ck.items():
        if 'fc_reg' in k or 'fc_cls' in k:
            continue
        nk = rename(k)
        if nk in new and tuple(new[nk].shape) == tuple(v.shape):
            mapped[nk] = v
    model.load_state_dict(mapped, strict=False)
    # old AerialDetection slot 0 = background, slots 1..15 = the 15 DOTA classes;
    # mmdet 2.x/mmtotate expects background as the LAST cls row -> rotate rows, shift reg rows.
    with torch.no_grad():
        for head_idx, ck_prefix in ((0, 'bbox_head.'), (1, 'rbbox_head.')):
            head = model.roi_head.bbox_head[head_idx]
            w = ck[ck_prefix + 'fc_cls.weight']; b = ck[ck_prefix + 'fc_cls.bias']
            head.fc_cls.weight.copy_(torch.cat([w[1:16], w[0:1]], 0))
            head.fc_cls.bias.copy_(torch.cat([b[1:16], b[0:1]], 0))
        reg_w = ck['rbbox_head.fc_reg.weight']; reg_b = ck['rbbox_head.fc_reg.bias']
        head1 = model.roi_head.bbox_head[1]
        head1.fc_reg.weight.copy_(torch.cat([reg_w[5 * (c + 1):5 * (c + 2)] for c in range(15)], 0))
        head1.fc_reg.bias.copy_(torch.cat([reg_b[5 * (c + 1):5 * (c + 2)] for c in range(15)], 0))
    model.eval()
    return model


MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


def preprocess(path):
    bgr = cv2.imread(path)
    H, W = bgr.shape[:2]
    img = bgr[:, :, ::-1].astype(np.float32)
    img = (img - MEAN) / STD
    t = torch.from_numpy(img.transpose(2, 0, 1)).float()
    hp, wp = int(math.ceil(H / 32) * 32), int(math.ceil(W / 32) * 32)
    pad = torch.zeros(3, hp, wp)
    pad[:, :H, :W] = t
    meta = dict(ori_shape=(H, W, 3), img_shape=(H, W, 3), pad_shape=(hp, wp, 3),
                scale_factor=np.array([1., 1., 1., 1.], dtype=np.float32), flip=False,
                flip_direction=None, filename=path)
    return pad.unsqueeze(0), [meta]


@torch.no_grad()
def infer(model, path):
    x, metas = preprocess(path)
    out = model.simple_test(x, metas, rescale=True)
    return out


if __name__ == '__main__':
    model = build()
    p = sys.argv[1] if len(sys.argv) > 1 else 'E:/Vehicle Classification/data/vedai_yolo/images/val/1002.jpg'
    t0 = time.time()
    out = infer(model, p)
    print('time %.2fs' % (time.time() - t0))
    res = out[0]
    print(type(res), len(res) if isinstance(res, (list, tuple)) else '')
    # typical mmrotate output: list per class of arrays [x,y,w,h,theta,score]
    for i, arr in enumerate(res if isinstance(res, (list, tuple)) else []):
        a = np.asarray(arr)
        if a.size:
            print(i, CLASSES[i] if i < len(CLASSES) else '?', a.shape, 'max score %.2f' % a[:, -1].max())
