"""Network definitions, copied from the thesis pipeline (src/liverlib.py and src/b13_lesion_seg.py) so that the published
checkpoints load with identical parameter names. Only the single-stream path that the final system uses is kept.

LesionNet : timm backbone -> feature map -> global average pool -> LayerNorm -> head (one malignancy logit)
UNet      : lesion finder, U-Net decoder on a timm ConvNeXt-Tiny encoder, input = 256 x 256 'whole' image
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
TIMM_NAMES = {'dinov3_vitl16': 'vit_large_patch16_dinov3.lvd1689m', 'convnext_tiny': 'convnext_tiny.fb_in22k_ft_in1k',
              'densenet121': 'densenet121.tv_in1k'}
SEG_ENCODER = 'convnext_tiny.fb_in22k_ft_in1k'


def _norm3(x):
    x = x.repeat(1, 3, 1, 1)
    m = torch.tensor(IMNET_MEAN, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(IMNET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


def eval_transform(xb, size=224, hflip=False):
    """xb uint8 (B,H,W) -> normalised float (B,3,size,size)."""
    x = xb.float().unsqueeze(1) / 255.0
    x = F.interpolate(x, size=(size, size), mode='bilinear', antialias=True, align_corners=False)
    if hflip:
        x = torch.flip(x, dims=[3])
    return _norm3(x)


class FeatureMap(nn.Module):
    """Wraps a timm backbone so forward() returns an NCHW feature map (hookable for Grad-CAM)."""

    def __init__(self, name, pretrained=False, drop_path=0.1):
        super().__init__()
        kw = dict(pretrained=pretrained, num_classes=0, global_pool='')
        tid = TIMM_NAMES[name]
        if name == 'convnext_tiny' or any(k in tid for k in ('convnext', 'swin', 'dinov', 'eva02', 'siglip')):
            kw['drop_path_rate'] = drop_path
        if tid.startswith(('vit_', 'eva02')):
            kw['img_size'] = 224
        self.name = name
        self.m = timm.create_model(tid, **kw)
        self.out_ch = self.m.num_features
        mean, std = self.m.pretrained_cfg.get('mean', IMNET_MEAN), self.m.pretrained_cfg.get('std', IMNET_STD)
        self.renorm = bool(np.abs(np.array(mean) - np.array(IMNET_MEAN)).max() > 1e-3 or np.abs(np.array(std) - np.array(IMNET_STD)).max() > 1e-3)
        if self.renorm:  # inputs arrive ImageNet-normalised; convert to this model's own normalisation
            a = torch.tensor(IMNET_STD) / torch.tensor(std); b = (torch.tensor(IMNET_MEAN) - torch.tensor(mean)) / torch.tensor(std)
            self.register_buffer('rn_a', a.view(1, 3, 1, 1), persistent=False); self.register_buffer('rn_b', b.view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        if self.renorm:
            x = x * self.rn_a + self.rn_b
        f = self.m.forward_features(x)
        if f.ndim == 3:  # ViT tokens (B, 1+N(+reg), C)
            npre = getattr(self.m, 'num_prefix_tokens', 1)
            t = f[:, npre:]
            n = int(round(math.sqrt(t.shape[1])))
            f = t.transpose(1, 2).reshape(t.shape[0], t.shape[2], n, n)
        elif f.ndim == 4 and f.shape[-1] == self.out_ch and f.shape[1] != self.out_ch:  # NHWC
            f = f.permute(0, 3, 1, 2)
        return f.contiguous()


class Identity2d(nn.Module):
    def forward(self, x):
        return x


class LesionNet(nn.Module):
    """Single-stream classifier; same module layout (and state-dict keys) as LiverNet(streams=[name], cbam=False) in liverlib."""

    def __init__(self, backbone, out_dim=1, drop=0.2):
        super().__init__()
        self.streams = nn.ModuleList([FeatureMap(backbone)])
        self.att = nn.ModuleList([Identity2d()])
        self.norms = nn.ModuleList([nn.LayerNorm(self.streams[0].out_ch)])
        self.head = nn.Sequential(nn.LayerNorm(self.streams[0].out_ch), nn.Dropout(drop), nn.Linear(self.streams[0].out_ch, out_dim))

    def forward(self, x):
        f = self.att[0](self.streams[0](x))
        return self.head(self.norms[0](f.mean((2, 3))))


class UNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.enc = timm.create_model(SEG_ENCODER, pretrained=pretrained, features_only=True)
        ch = self.enc.feature_info.channels()                       # strides 4, 8, 16, 32

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.up3, self.up2, self.up1 = blk(ch[3] + ch[2], 256), blk(256 + ch[1], 128), blk(128 + ch[0], 64)
        self.head = nn.Sequential(blk(64, 32), nn.Conv2d(32, 1, 1))

    def forward(self, x):
        f0, f1, f2, f3 = self.enc(x)
        up = lambda a, b: F.interpolate(a, size=b.shape[-2:], mode='bilinear', align_corners=False)
        y = self.up3(torch.cat([up(f3, f2), f2], 1))
        y = self.up2(torch.cat([up(y, f1), f1], 1))
        y = self.up1(torch.cat([up(y, f0), f0], 1))
        return self.head(F.interpolate(y, scale_factor=4, mode='bilinear', align_corners=False))


def seg_prep(x):
    """(B,1,H,W) in [0,1] -> ImageNet-normalised 3-channel input of the lesion finder."""
    x = x.expand(-1, 3, -1, -1)
    return (x - torch.tensor(IMNET_MEAN, device=x.device).view(1, 3, 1, 1)) / torch.tensor(IMNET_STD, device=x.device).view(1, 3, 1, 1)
