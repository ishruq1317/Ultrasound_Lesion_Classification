"""liverlib: single-file training / evaluation library for the liver ultrasound thesis (Kaggle T4 x2).

Design rules
  * Every number reported in the thesis must trace to a saved prediction file written here
    (preds_<run_id>.npz: bundle row indices, labels, logits, TTA logits for every evaluation set).
  * No metric is ever hard-coded. No synthetic data.
  * Data live on the GPU as uint8; augmentation is done on the GPU (no CPU bottleneck).
  * Vertical flips are never used (ultrasound beam geometry).
"""
import os, sys, json, time, math, copy, glob, random, traceback, socket
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------------------------
# paths
# ----------------------------------------------------------------------------------------------

def find_bundle():
    cands = glob.glob('/kaggle/input/**/images.npz', recursive=True)
    cands += glob.glob(os.environ.get('LIVER_BUNDLE', '') + '/images.npz')
    if not cands:
        raise FileNotFoundError('images.npz bundle not found under /kaggle/input')
    return os.path.dirname(cands[0])


WORK = os.environ.get('LIVER_WORK', '/kaggle/working')
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

TIMM_NAMES = {
    'resnet50': 'resnet50.tv_in1k',
    'vgg16': 'vgg16.tv_in1k',
    'densenet121': 'densenet121.tv_in1k',
    'efficientnet_b0': 'efficientnet_b0.ra_in1k',
    'efficientnetv2_s': 'tf_efficientnetv2_s.in21k_ft_in1k',
    'convnext_tiny': 'convnext_tiny.fb_in22k_ft_in1k',
    'swin_tiny': 'swin_tiny_patch4_window7_224.ms_in22k_ft_in1k',
    'dinov2_vits14': 'vit_small_patch14_dinov2.lvd142m',
    # breast study (PREREGISTRATION_v3_breast.md): names match the B7 feature bank
    'convnext_tiny_in22k': 'convnext_tiny.fb_in22k_ft_in1k',
    'swin_tiny_in22k': 'swin_tiny_patch4_window7_224.ms_in22k_ft_in1k',
    'convnextv2_tiny': 'convnextv2_tiny.fcmae_ft_in22k_in1k',
    'dinov2_vits14_reg': 'vit_small_patch14_reg4_dinov2.lvd142m',
    'dinov2_vitb14_reg': 'vit_base_patch14_reg4_dinov2.lvd142m',
    'dinov3_vits16': 'vit_small_patch16_dinov3.lvd1689m',
    'dinov3_vitb16': 'vit_base_patch16_dinov3.lvd1689m',
    'dinov3_vitl16': 'vit_large_patch16_dinov3.lvd1689m',
    'dinov3_convnext_tiny': 'convnext_tiny.dinov3_lvd1689m',
    'dinov3_convnext_base': 'convnext_base.dinov3_lvd1689m',
    'eva02_small': 'eva02_small_patch14_336.mim_in22k_ft_in1k',
    'siglip2_vitb16': 'vit_base_patch16_siglip_224.v2_webli',
}
TRANSFORMER_LIKE = {'swin_tiny', 'dinov2_vits14'}


# ----------------------------------------------------------------------------------------------
# reproducibility
# ----------------------------------------------------------------------------------------------

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True  # speed; seeds still fix init/order/augment draws


# ----------------------------------------------------------------------------------------------
# GPU augmentation
# ----------------------------------------------------------------------------------------------

def _norm3(x):
    x = x.repeat(1, 3, 1, 1)
    m = torch.tensor(IMNET_MEAN, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(IMNET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


def eval_transform(xb, size=224, hflip=False, scale=1.0):
    """xb uint8 (B,H,W) on device -> normalised float (B,3,size,size)."""
    x = xb.float().unsqueeze(1) / 255.0
    if scale != 1.0:
        B = x.shape[0]
        A = torch.zeros(B, 2, 3, device=x.device)
        A[:, 0, 0] = scale; A[:, 1, 1] = scale
        grid = F.affine_grid(A, (B, 1, size, size), align_corners=False)
        x = F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    else:
        x = F.interpolate(x, size=(size, size), mode='bilinear', antialias=True, align_corners=False)
    if hflip:
        x = torch.flip(x, dims=[3])
    return _norm3(x)


def _gauss_blur(x, sigma):
    # per-batch-element sigma via grouped conv with a 7-tap kernel
    B = x.shape[0]
    k = torch.arange(7, device=x.device).float() - 3
    ker = torch.exp(-(k[None, :] ** 2) / (2 * sigma[:, None] ** 2))
    ker = ker / ker.sum(1, keepdim=True)
    xh = F.conv2d(F.pad(x.transpose(0, 1), (3, 3, 0, 0), mode='reflect'), ker.view(B, 1, 1, 7), groups=B)
    xv = F.conv2d(F.pad(xh, (0, 0, 3, 3), mode='reflect'), ker.view(B, 1, 7, 1), groups=B)
    return xv.transpose(0, 1)


def train_transform(xb, size=224, mode='strong', calipers=False):
    x = xb.float().unsqueeze(1) / 255.0
    B, dev = x.shape[0], x.device
    flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    if mode == 'light':
        A = torch.zeros(B, 2, 3, device=dev); A[:, 0, 0] = flip; A[:, 1, 1] = 1.0
    else:
        s = torch.sqrt(torch.empty(B, device=dev).uniform_(0.70, 1.0))       # area scale 0.70-1.0
        ar = torch.exp(torch.empty(B, device=dev).uniform_(math.log(0.9), math.log(1.1)))
        sx, sy = s * torch.sqrt(ar), s / torch.sqrt(ar)
        th = torch.empty(B, device=dev).uniform_(-12, 12) * math.pi / 180
        tx = (1 - sx).clamp(min=0) * torch.empty(B, device=dev).uniform_(-1, 1)
        ty = (1 - sy).clamp(min=0) * torch.empty(B, device=dev).uniform_(-1, 1)
        c, si = torch.cos(th), torch.sin(th)
        A = torch.zeros(B, 2, 3, device=dev)
        A[:, 0, 0] = sx * c * flip; A[:, 0, 1] = -sy * si; A[:, 0, 2] = tx
        A[:, 1, 0] = sx * si * flip; A[:, 1, 1] = sy * c; A[:, 1, 2] = ty
    grid = F.affine_grid(A, (B, 1, size, size), align_corners=False)
    x = F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    if mode != 'light':
        mask = (x > 0.004).float()
        g = torch.exp(torch.empty(B, 1, 1, 1, device=dev).uniform_(math.log(0.7), math.log(1.4)))
        x = x.clamp(0, 1) ** g
        cst = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.8, 1.2)
        brt = torch.empty(B, 1, 1, 1, device=dev).uniform_(-0.08, 0.08)
        mu = (x * mask).sum((2, 3), keepdim=True) / mask.sum((2, 3), keepdim=True).clamp(min=1)
        x = ((x - mu) * cst + mu + brt) * mask
        # multiplicative speckle on 30 % of images
        sp = (torch.rand(B, 1, 1, 1, device=dev) < 0.3).float() * torch.empty(B, 1, 1, 1, device=dev).uniform_(0.0, 0.15)
        x = x * (1 + sp * torch.randn_like(x))
        # gaussian blur on 15 % of images
        bl = torch.rand(B, device=dev) < 0.15
        if bl.any():
            sig = torch.empty(int(bl.sum()), device=dev).uniform_(0.4, 1.2)
            x[bl] = _gauss_blur(x[bl], sig)
        x = x.clamp(0, 1)
        if mode == 'dr':
            x = _domain_randomise(x, mask)
    if calipers:
        x = _draw_calipers(x)
    return _norm3(x)


def _draw_calipers(x, p=0.5):
    """Synthetic caliper marks ('+' crosses, optional dotted line) on a random half of the batch, independent of the
    label, so that radiologists' measurement marks cannot act as a malignancy shortcut (PREREGISTRATION_v3_breast.md)."""
    B, _, H, W = x.shape
    for i in torch.nonzero(torch.rand(B) < p).flatten().tolist():
        v = float(torch.empty(1).uniform_(0.8, 1.0)); n = int(torch.randint(2, 5, (1,)))
        pts = [(int(torch.randint(12, H - 12, (1,))), int(torch.randint(12, W - 12, (1,)))) for _ in range(n)]
        for (cy, cx) in pts:
            a = int(torch.randint(3, 9, (1,)))
            x[i, 0, cy, cx - a:cx + a + 1] = v; x[i, 0, cy - a:cy + a + 1, cx] = v
        if n >= 2 and torch.rand(1) < 0.5:
            (y0, x0), (y1, x1) = pts[0], pts[1]; m = max(abs(y1 - y0), abs(x1 - x0)) // 4
            for t in range(1, max(m, 1)):
                yy = y0 + (y1 - y0) * t // max(m, 1); xx = x0 + (x1 - x0) * t // max(m, 1)
                x[i, 0, yy, xx] = v
    return x


def _domain_randomise(x, mask):
    """Scanner/acquisition randomisation (aug='dr'): random monotone grey-level curve (TGC/dynamic-range
    differences), resolution degradation (probe frequency / export resampling), additive noise, stronger blur.
    Applied inside the scan mask only."""
    B, dev = x.shape[0], x.device
    # 1) random monotone piecewise-linear intensity curve (5 segments), p = 0.6
    sel = torch.rand(B, device=dev) < 0.6
    if sel.any():
        n = int(sel.sum()); K = 5
        kn = torch.sort(torch.rand(n, K - 1, device=dev), 1).values
        kn = torch.cat([torch.zeros(n, 1, device=dev), kn, torch.ones(n, 1, device=dev)], 1)  # n x (K+1)
        xs = x[sel].clamp(0, 1); pos = xs * K; i0 = pos.floor().clamp(max=K - 1).long(); fr = pos - i0
        k0 = torch.gather(kn, 1, i0.view(n, -1)).view_as(xs); k1 = torch.gather(kn, 1, (i0 + 1).view(n, -1)).view_as(xs)
        x[sel] = 0.5 * xs + 0.5 * (k0 + (k1 - k0) * fr)  # blend with identity to keep curves plausible
    # 2) resolution degradation, p = 0.5
    sel = torch.rand(B, device=dev) < 0.5
    if sel.any():
        f = float(torch.empty(1).uniform_(0.35, 0.85)); S = x.shape[-1]
        lo = F.interpolate(x[sel], scale_factor=f, mode='area')
        x[sel] = F.interpolate(lo, size=(S, S), mode='bilinear', align_corners=False)
    # 3) additive gaussian noise, p = 0.5
    sel = (torch.rand(B, 1, 1, 1, device=dev) < 0.5).float() * torch.empty(B, 1, 1, 1, device=dev).uniform_(0, 0.04)
    x = x + sel * torch.randn_like(x)
    # 4) stronger blur, p = 0.25
    bl = torch.rand(B, device=dev) < 0.25
    if bl.any():
        x[bl] = _gauss_blur(x[bl], torch.empty(int(bl.sum()), device=dev).uniform_(0.8, 2.0))
    return (x * mask).clamp(0, 1)


# ----------------------------------------------------------------------------------------------
# models
# ----------------------------------------------------------------------------------------------

class CBAM(nn.Module):
    """Convolutional Block Attention Module (Woo et al., ECCV 2018)."""

    def __init__(self, c, r=16, k=7):
        super().__init__()
        self.mlp = nn.Sequential(nn.Conv2d(c, c // r, 1, bias=False), nn.ReLU(inplace=True), nn.Conv2d(c // r, c, 1, bias=False))
        self.spatial = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        ca = torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1)))
        x = x * ca
        sa = torch.sigmoid(self.spatial(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))
        return x * sa


class FeatureMap(nn.Module):
    """Wraps a timm backbone so forward() returns an NCHW feature map (hookable for Grad-CAM)."""

    def __init__(self, name, pretrained=True, drop_path=0.1):
        super().__init__()
        import timm
        kw = dict(pretrained=pretrained, num_classes=0, global_pool='')
        tid = TIMM_NAMES[name]
        if name in ('convnext_tiny', 'swin_tiny', 'efficientnetv2_s') or any(k in tid for k in ('convnext', 'swin', 'dinov', 'eva02', 'siglip')):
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
        elif f.ndim == 4 and f.shape[-1] == self.out_ch and f.shape[1] != self.out_ch:  # NHWC (swin)
            f = f.permute(0, 3, 1, 2)
        return f.contiguous()


class Identity2d(nn.Module):
    def forward(self, x):
        return x


class LiverNet(nn.Module):
    """Generic single- or dual-stream network.

    streams=['resnet50']                -> plain transfer-learning baseline (GAP + linear head)
    streams=['convnext_tiny'], cbam=True -> single-stream + CBAM
    streams=['convnext_tiny','swin_tiny'], cbam=True, fusion='gated' -> proposed hybrid (LiverHybridNet)
    """

    def __init__(self, streams, out_dim, cbam=False, fusion='gated', pretrained=True, proj=512, drop=0.2, aux=True):
        super().__init__()
        self.streams = nn.ModuleList([FeatureMap(s, pretrained) for s in streams])
        self.att = nn.ModuleList([CBAM(s.out_ch) if cbam else Identity2d() for s in self.streams])
        self.norms = nn.ModuleList([nn.LayerNorm(s.out_ch) for s in self.streams])
        self.fusion = fusion if len(streams) > 1 else 'none'
        self.dual = len(streams) > 1
        if self.dual:
            self.proj = nn.ModuleList([nn.Linear(s.out_ch, proj) for s in self.streams])
            if self.fusion == 'gated':
                self.gate = nn.Linear(sum(s.out_ch for s in self.streams), proj)
                fdim = proj
            else:  # concat
                fdim = proj * len(streams)
            self.aux_heads = nn.ModuleList([nn.Linear(s.out_ch, out_dim) for s in self.streams]) if aux else None
        else:
            fdim = self.streams[0].out_ch
            self.aux_heads = None
        self.head = nn.Sequential(nn.LayerNorm(fdim), nn.Dropout(drop), nn.Linear(fdim, out_dim))
        self.feat_dim = fdim

    def cam_layers(self):
        return list(self.att) if not isinstance(self.att[0], Identity2d) else list(self.streams)

    def embed(self, x, return_streams=False):
        pooled = []
        for s, a, n in zip(self.streams, self.att, self.norms):
            f = a(s(x))
            pooled.append(n(f.mean((2, 3))))
        if not self.dual:
            z = pooled[0]
        else:
            p = [pr(v) for pr, v in zip(self.proj, pooled)]
            if self.fusion == 'gated':
                g = torch.sigmoid(self.gate(torch.cat(pooled, 1)))
                z = g * p[0] + (1 - g) * p[1]
            else:
                z = torch.cat(p, 1)
        return (z, pooled) if return_streams else z

    def forward(self, x, return_aux=False):
        z, pooled = self.embed(x, return_streams=True)
        out = self.head(z)
        if return_aux and self.aux_heads is not None:
            return out, [h(v) for h, v in zip(self.aux_heads, pooled)]
        return out


def build_model(cfg, out_dim):
    return LiverNet(cfg['streams'], out_dim, cbam=cfg.get('cbam', False), fusion=cfg.get('fusion', 'gated'),
                    pretrained=cfg.get('pretrained', True))


# ----------------------------------------------------------------------------------------------
# losses / probability conversion
# ----------------------------------------------------------------------------------------------

def corn_loss(logits, y, K):
    """CORN (Shi, Cao & Raschka 2021): conditional binary tasks P(y>k | y>k-1)."""
    loss, n = 0.0, 0
    for k in range(K - 1):
        m = y >= k  # samples conditioned on y > k-1
        if m.sum() == 0:
            continue
        t = (y[m] > k).float()
        loss = loss + F.binary_cross_entropy_with_logits(logits[m, k], t, reduction='sum')
        n += int(m.sum())
    return loss / max(n, 1)


def corn_class_probs(logits):
    cond = torch.sigmoid(logits)
    cum = torch.cumprod(cond, dim=1)            # P(y > k)
    K = logits.shape[1] + 1
    p = torch.zeros(logits.shape[0], K, device=logits.device)
    p[:, 0] = 1 - cum[:, 0]
    for k in range(1, K - 1):
        p[:, k] = cum[:, k - 1] - cum[:, k]
    p[:, K - 1] = cum[:, K - 2]
    return p.clamp(min=0)


def focal_bce(logit, t, w, gamma=2.0):
    p = torch.sigmoid(logit)
    ce = F.binary_cross_entropy_with_logits(logit, t, reduction='none')
    pt = p * t + (1 - p) * (1 - t)
    return ((1 - pt) ** gamma * ce * w).sum() / w.sum()


def logits_to_probs(logits, loss):
    """numpy logits -> class probabilities (N,K) ; binary tasks return (N,2) [P(neg),P(pos)]."""
    t = torch.from_numpy(np.asarray(logits, dtype=np.float32))
    if loss == 'corn':
        return corn_class_probs(t).numpy()
    if loss in ('bce', 'focal'):
        p = torch.sigmoid(t[:, 0]).numpy()
        return np.stack([1 - p, p], 1)
    return torch.softmax(t, 1).numpy()


# ----------------------------------------------------------------------------------------------
# quick metrics (selection only; the thesis statistics are recomputed offline from saved logits)
# ----------------------------------------------------------------------------------------------

def quick_metrics(y, probs, task_kind):
    from sklearn.metrics import cohen_kappa_score, roc_auc_score, f1_score, balanced_accuracy_score
    y = np.asarray(y)
    if task_kind == 'ordinal':
        pred = probs.argmax(1)
        exp = (probs * np.arange(probs.shape[1])).sum(1)
        out = dict(acc=float((pred == y).mean()), qwk=float(cohen_kappa_score(y, pred, weights='quadratic')),
                   f1=float(f1_score(y, pred, average='macro')), mae=float(np.abs(pred - y).mean()))
        try:
            out['auc'] = float(roc_auc_score(y, probs, multi_class='ovr', average='macro'))
        except Exception:
            out['auc'] = float('nan')
        out['sel'] = out['qwk']
        return out
    p = probs[:, 1]
    out = dict(acc=float(((p > 0.5) == y).mean()), bacc=float(balanced_accuracy_score(y, (p > 0.5).astype(int))))
    try:
        out['auc'] = float(roc_auc_score(y, p))
    except Exception:
        out['auc'] = float('nan')
    out['sel'] = out['auc']
    return out


# ----------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------

class Bundle:
    def __init__(self, path=None, versions=None):
        path = path or find_bundle()
        self.path = path
        z = np.load(os.path.join(path, 'images.npz'))
        self.arr = {v: z[v] for v in (versions or z.files)}
        self.man = pd.read_csv(os.path.join(path, 'manifest.csv'), keep_default_na=False)
        self.man['label'] = self.man['label'].astype(int)
        # blinded lock-box crops (amendment 1, section 4): appended as unlabeled rows (cohort LOCKBOX, label -2); prediction only
        lb = sorted(glob.glob('/kaggle/input/**/lockbox_crops.npz', recursive=True)) + glob.glob(os.environ.get('LOCKBOX_DIR', '/nonexistent') + '/lockbox_crops.npz')
        if lb and (self.man.cohort == 'BUSBRA').any():
            with np.load(lb[0]) as Z:
                n0, ids = len(self.man), [str(x) for x in Z['lb_id']]
                assert all(v in Z.files for v in self.arr), f'lock-box file lacks {set(self.arr) - set(Z.files)}'
                self.arr = {v: np.concatenate([a, Z[v]]) for v, a in self.arr.items()}
            extra = pd.DataFrame(dict(idx=np.arange(n0, n0 + len(ids)), cohort='LOCKBOX', file=ids, label=-2, patient_id='', group=[f'LB_{i}' for i in ids], lbfold=-1))
            # WP5 / B17 only (after unblinding): labels, authors' folds and near-duplicate groups for in-domain CV on the lock-box cohort
            lab = sorted(glob.glob('/kaggle/input/**/lockbox_labels.csv', recursive=True)) + glob.glob(os.path.join(os.path.dirname(lb[0]), 'lockbox_labels.csv'))
            if lab:
                L = pd.read_csv(lab[0], dtype={'lb_id': str}).set_index('lb_id').loc[ids]
                extra['label'], extra['lbfold'], extra['group'] = L.label.to_numpy(int), L.fold.to_numpy(int), ('LBG_' + L.group.astype(str)).to_numpy()
                print('lock-box labels attached from', lab[0], flush=True)
            self.man = pd.concat([self.man, extra], ignore_index=True).fillna('')
            self.man['label'] = self.man['label'].astype(int)
            print('lock-box rows appended:', len(ids), 'from', lb[0], flush=True)
        # PLAN_WIN WP6 item 2: 'sq' crops of the development cohorts cut from the automatic lesion finder's boxes -> version 'sq_auto'
        au = sorted(glob.glob('/kaggle/input/**/auto_dev_crops.npz', recursive=True)) + glob.glob(os.environ.get('AUTO_CROPS_DIR', '/nonexistent') + '/auto_dev_crops.npz')
        if au and 'sq' in self.arr:
            with np.load(au[0]) as Z:
                a = self.arr['sq'].copy(); a[Z['idx']] = Z['sq_auto']; self.arr['sq_auto'] = a
                print('automatic-box sq crops attached:', len(Z['idx']), 'from', au[0], flush=True)


def _group_val_mask(a, seed, frac=0.2):
    """Group-disjoint validation subset: add whole groups (random order) until >= frac of rows and
    >= 15 % of each class's rows are in validation."""
    rng = np.random.RandomState(seed)
    gs = np.array(sorted(a.group.unique())); rng.shuffle(gs)
    need = {c: max(1, int(0.15 * n)) for c, n in a.label.value_counts().items()}
    chosen, have, tot = set(), {c: 0 for c in need}, 0
    gl = a.groupby('group').label.apply(list).to_dict()
    # first satisfy each class, then the overall fraction
    for c in sorted(need, key=lambda c: need[c]):
        for g in gs:
            if have[c] >= need[c]:
                break
            if g in chosen or c not in gl[g]:
                continue
            if len(gl[g]) > 0.5 * len(a):
                continue
            chosen.add(g); tot += len(gl[g])
            for l in gl[g]:
                have[l] += 1
    for g in gs:
        if tot >= frac * len(a):
            break
        if g in chosen or len(gl[g]) > 0.5 * len(a):
            continue
        chosen.add(g); tot += len(gl[g])
    return a.group.isin(chosen).values


def resolve_split(man, cfg, bundle_path=None):
    """Returns dict name -> (row indices, labels) for train / val / test / extra evaluation sets."""
    task, split = cfg['task'], cfg['split']
    sets = {}
    if task in ('A', 'B'):
        coh = 'FIB' if task == 'A' else 'BEH'
        d = man[man.cohort == coh]
        if split == 'leaky':  # prior-work protocol: random split over RAW files incl. exact duplicates
            lp = pd.read_csv(os.path.join(bundle_path or find_bundle(), 'leaky_protocol.csv'), keep_default_na=False)
            lp = lp[lp.cohort == coh]
            m2 = man.set_index('idx')
            def mk(s):
                rows = m2.loc[lp[lp.leaky_split == s].idx.values].reset_index()
                return rows
            tr, va, te = mk('Train'), mk('Validation'), mk('Test')
        elif split == 'canonical':
            tr, va, te = d[d.split == 'Train'], d[d.split == 'Validation'], d[d.split == 'Test']
        elif split == 'site':  # BEHSOF multi-site external validation: Behbood clinic -> Taleghani hospital
            site = np.where(d.layout.str.startswith('taleghani'), 'taleghani', 'behbood')
            a, te = d[site == 'behbood'], d[site == 'taleghani']
            vmask = _group_val_mask(a, cfg['seed'])
            tr, va = a[~vmask], a[vmask]
        elif split == 'site_byra':  # multi-source: Behbood clinic + Byra (Poland) -> Taleghani hospital
            site = np.where(d.layout.str.startswith('taleghani'), 'taleghani', 'behbood')
            a, te = d[site == 'behbood'], d[site == 'taleghani']
            vmask = _group_val_mask(a, cfg['seed'])
            by = man[man.cohort == 'BYRA']
            pts = by.groupby('patient_id').label.first()
            rng = np.random.RandomState(cfg['seed'])
            vp = set()
            for lab in (0, 1):  # 20 % of Byra patients per class -> validation
                p = pts[pts == lab].index.values.copy(); rng.shuffle(p); vp |= set(p[:max(1, int(round(0.2 * len(p))))])
            bv = by.patient_id.isin(vp).values
            tr, va = pd.concat([a[~vmask], by[~bv]]), pd.concat([a[vmask], by[bv]])
        elif split.startswith('cv'):
            k = int(split[2:]); kv = (k + 1) % 5
            te, va = d[d.cv_fold == k], d[d.cv_fold == kv]
            tr = d[(d.cv_fold != k) & (d.cv_fold != kv)]
        else:
            raise ValueError(split)
        sets = dict(train=tr, val=va, test=te)
        if task == 'B':
            if split != 'site_byra':  # Byra is training data in the multi-source design
                sets['byra'] = man[man.cohort == 'BYRA']
            sets['mend'] = man[(man.cohort == 'MEND') & (man.label >= 0)]
    elif task == 'A_F1F4':   # cross-source (internal-external) validation, F1 vs F4
        d = man[(man.cohort == 'FIB') & (man.label.isin([1, 4]))].copy()
        d['src'] = np.where(d.layout == '640x480_jpg', 'jpg640', 'png449')
        src_tr = cfg['src_train']
        a, b = d[d.src == src_tr], d[d.src != src_tr]
        vmask = _group_val_mask(a, cfg['seed'])
        sets = dict(train=a[~vmask], val=a[vmask], test=b)
    elif task == 'BYRA_FT':  # patient-grouped 5-fold CV inside the Byra cohort
        d = man[man.cohort == 'BYRA'].copy()
        pts = d.groupby('patient_id').label.first()
        from sklearn.model_selection import StratifiedKFold
        skf = StratifiedKFold(5, shuffle=True, random_state=2018)
        fold_of = {}
        for f, (_, te_i) in enumerate(skf.split(pts.index, pts.values)):
            for p in pts.index[te_i]:
                fold_of[p] = f
        d['pfold'] = d.patient_id.map(fold_of)
        k = int(split[2:]); kv = (k + 1) % 5
        sets = dict(train=d[(d.pfold != k) & (d.pfold != kv)], val=d[d.pfold == kv], test=d[d.pfold == k])
    elif task == 'BR':  # breast benign vs malignant (PREREGISTRATION_v3_breast.md): BUS-BRA development, 4 external cohorts
        L = man[man.label >= 0].copy()
        bra = L[L.cohort == 'BUSBRA'].copy(); bra['fold'] = bra.fold.astype(float).astype(int)
        ext = {c.lower(): L[L.cohort == c] for c in ('BrEaST', 'WHU', 'BUSI', 'UCLM')}
        if split.startswith('cv'):  # official patient-wise folds 1..5: test = k, validation = k % 5 + 1
            k = int(split[2:]); kv = k % 5 + 1
            sets = dict(train=bra[(bra.fold != k) & (bra.fold != kv)], val=bra[bra.fold == kv], test=bra[bra.fold == k])
        elif split == 'full':  # all BUS-BRA except validation fold 1, evaluated on every external cohort
            sets = dict(train=bra[bra.fold != 1], val=bra[bra.fold == 1], **ext)
        elif split.startswith('lodo_'):  # leave one cohort out: train on the other four, test on the held-out one
            held = split[5:]
            alln = dict(busbra=bra, **ext)
            a = pd.concat([d for c, d in alln.items() if c != held])
            vmask = _group_val_mask(a, cfg['seed'], frac=0.15)
            sets = dict(train=a[~vmask], val=a[vmask], test=alln[held])
        elif split == 'all5':  # final models (amendment 1, section 4): all 5 cohorts; predictions for the blinded lock-box (no labels)
            a = pd.concat([bra] + list(ext.values()))
            vmask = _group_val_mask(a, cfg['seed'], frac=0.15)
            lbx = man[man.cohort == 'LOCKBOX']
            sets = dict(train=a[~vmask], val=a[vmask], **({'lockbox': lbx} if len(lbx) else {}))
        elif split.startswith('indom_'):  # in-domain K-fold group CV inside one cohort (amendment 2, section 3): indom_<cohort>_k<K>_f<i>
            _, held, kk, ff = split.split('_'); K, i = int(kk[1:]), int(ff[1:])
            d = dict(busbra=bra, **ext)[held].reset_index(drop=True)
            from sklearn.model_selection import StratifiedGroupKFold
            fold = np.zeros(len(d), int)
            for f, (_, te) in enumerate(StratifiedGroupKFold(K, shuffle=True, random_state=2026).split(d, d.label, d.group)):
                fold[te] = f
            v = (i + 1) % K
            sets = dict(train=d[(fold != i) & (fold != v)], val=d[fold == v], test=d[fold == i])
        elif split.startswith('busileaky_f'):  # PLAN_WIN WP6 item 3: BUSI image-level 5-fold, LEAKY ON PURPOSE (near-duplicates straddle folds)
            i = int(split[len('busileaky_f'):]); d = ext['busi'].reset_index(drop=True)
            from sklearn.model_selection import StratifiedKFold
            fold = np.zeros(len(d), int)
            for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=2026).split(d, d.label)):
                fold[te] = f
            v = (i + 1) % 5
            sets = dict(train=d[(fold != i) & (fold != v)], val=d[fold == v], test=d[fold == i])
        elif split.startswith('lbcv') or split.startswith('lbgcv'):  # WP5 / B17: GDPH&SYSUCC in-domain 5-fold (after unblinding)
            d = man[(man.cohort == 'LOCKBOX') & (man.label >= 0)].reset_index(drop=True)
            assert len(d) == 2405, 'lockbox_labels.csv not attached'
            if split.startswith('lbcv'):    # the authors' folds (HoVer-Trans protocol, image-level)
                i, fold = int(split[4:]), d.lbfold.astype(int).to_numpy()
            else:                           # stricter: group-aware folds over near-duplicate groups
                i = int(split[5:])
                from sklearn.model_selection import StratifiedGroupKFold
                fold = np.zeros(len(d), int)
                for f, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=2026).split(d, d.label, d.group)):
                    fold[te] = f
            v = (i + 1) % 5
            sets = dict(train=d[(fold != i) & (fold != v)], val=d[fold == v], test=d[fold == i])
        else:
            raise ValueError(split)
    elif task == 'BYRA_LOPO':  # Byra et al. (2018) protocol: leave-one-patient-out, fixed schedule, no model selection
        d = man[man.cohort == 'BYRA']
        pts = sorted(d.patient_id.unique()); k = int(split.replace('lopo', ''))
        sets = dict(train=d[d.patient_id != pts[k]], test=d[d.patient_id == pts[k]])
    else:
        raise ValueError(task)
    out = {}
    dbg = int(os.environ.get('LIVER_DEBUG_N', '0'))
    for n, s in sets.items():
        if dbg:
            s = pd.concat([g.head(max(2, dbg // 5)) for _, g in s.groupby('label')])
        lab = s.label.values.copy()
        if task == 'A_F1F4':
            lab = (lab == 4).astype(int)
        out[n] = (s.idx.values.astype(int), lab.astype(int))
    return out


# ----------------------------------------------------------------------------------------------
# EMA
# ----------------------------------------------------------------------------------------------

class EMA:
    def __init__(self, model, decay=0.998):
        self.m = copy.deepcopy(model).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.decay, self.n = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        msd = model.state_dict()
        for k, v in self.m.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


# ----------------------------------------------------------------------------------------------
# train / evaluate one run
# ----------------------------------------------------------------------------------------------

@torch.no_grad()
def predict(model, X, idx, bs=128, tta=False):
    model.eval()
    outs = []
    for i in range(0, len(idx), bs):
        xb = X[torch.as_tensor(idx[i:i + bs], device=X.device)]
        with torch.autocast('cuda', dtype=torch.float16, enabled=X.is_cuda):
            o = model(eval_transform(xb)).float()
            if tta:
                o = o + model(eval_transform(xb, hflip=True)).float()
                o = o / 2
        outs.append(o.cpu())
    return torch.cat(outs).numpy()


@torch.no_grad()
def embed_all(model, X, idx, bs=128):
    model.eval(); outs = []
    for i in range(0, len(idx), bs):
        xb = X[torch.as_tensor(idx[i:i + bs], device=X.device)]
        with torch.autocast('cuda', dtype=torch.float16, enabled=X.is_cuda):
            z = (model.embed(eval_transform(xb)).float() + model.embed(eval_transform(xb, hflip=True)).float()) / 2
        outs.append(z.cpu())
    return torch.cat(outs).numpy()


def run_one(cfg, bundle, device, out_dir):
    t0 = time.time()
    set_seed(cfg['seed'])
    task = cfg['task']
    K = 5 if task == 'A' else 2
    loss_kind = cfg['loss']
    kind = 'ordinal' if task == 'A' else 'binary'
    out_dim = (K - 1) if loss_kind == 'corn' else (1 if loss_kind in ('bce', 'focal') else K)
    sets = resolve_split(bundle.man, cfg, bundle.path)
    X = torch.from_numpy(bundle.arr[cfg.get('version', 'v1')]).to(device)
    tr_idx, tr_y = sets['train']
    ytr_t = torch.as_tensor(tr_y, device=device)

    model = build_model(cfg, out_dim)
    if cfg.get('init_ckpt'):
        if cfg['init_ckpt'].startswith('FIND:'):  # checkpoint from an attached notebook output (mount path varies)
            root = os.environ.get('LIVER_CKPT_ROOT', '/kaggle/input')
            hits = sorted(glob.glob(os.path.join(root, '**', cfg['init_ckpt'][5:]), recursive=True))
            if not hits:
                raise FileNotFoundError(cfg['init_ckpt'])
            cfg['init_ckpt'] = hits[0]
        sd = torch.load(cfg['init_ckpt'], map_location='cpu')
        sd = {k: v.float() for k, v in sd.items()}
        missing = model.load_state_dict(sd, strict=False)
        print('init from', cfg['init_ckpt'], 'missing:', len(missing.missing_keys), flush=True)
    model.to(device)

    bb_params, hd_params = [], []
    for n, p in model.named_parameters():
        (bb_params if n.startswith('streams.') else hd_params).append(p)
    lr = cfg.get('lr', 1e-4)
    if not cfg.get('pretrained', True):
        lr_bb, lr_hd = lr * 5, lr * 10
    else:
        lr_bb, lr_hd = lr, lr * 10
    opt = torch.optim.AdamW([{'params': bb_params, 'lr': lr_bb}, {'params': hd_params, 'lr': lr_hd}], weight_decay=0.05)
    epochs, bs = cfg.get('epochs', 40), cfg.get('bs', 32)
    steps_ep = max(1, len(tr_idx) // bs)
    total, warm = epochs * steps_ep, max(1, int(cfg.get('warmup', 2) * steps_ep))
    base = [g['lr'] for g in opt.param_groups]
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))
    ema = EMA(model, cfg.get('ema', 0.998))

    # class weights (binary tasks): balanced
    if kind == 'binary':
        cnt = np.bincount(tr_y, minlength=2).astype(float)
        cw = torch.tensor(len(tr_y) / (2 * np.maximum(cnt, 1)), device=device, dtype=torch.float32)

    hist, best, best_state, step = [], -1e9, None, 0
    va_idx, va_y = sets['val'] if 'val' in sets else (None, None)  # no validation set -> keep the last EMA weights
    if cfg.get('keep_init') and va_idx is not None:  # fine-tuning from a checkpoint: the starting model is a candidate too (amendment 2)
        m0 = quick_metrics(va_y, logits_to_probs(predict(ema.m, X, va_idx), loss_kind), kind)
        best, best_ep = m0['sel'], 0
        best_state = {k: v.detach().clone().cpu() for k, v in ema.m.state_dict().items()}
        hist.append(dict(epoch=0, train_loss=float('nan'), **{f'val_{k}': v for k, v in m0.items()}))
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(tr_idx), device=device)
        tl, nb = 0.0, 0
        for b in range(steps_ep):
            sel = perm[b * bs:(b + 1) * bs]
            ib = torch.as_tensor(tr_idx, device=device)[sel]
            yb = ytr_t[sel]
            xb = train_transform(X[ib], mode=cfg.get('aug', 'strong'), calipers=cfg.get('calipers', False))
            for gi, g in enumerate(opt.param_groups):
                g['lr'] = base[gi] * (step + 1) / warm if step < warm else \
                    1e-6 + (base[gi] - 1e-6) * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            with torch.autocast('cuda', dtype=torch.float16, enabled=(device.type == 'cuda')):
                out, aux = (model(xb, return_aux=True) if model.aux_heads is not None else (model(xb), []))
            out = out.float(); aux = [a.float() for a in aux]

            def L(o):
                if loss_kind == 'corn':
                    return corn_loss(o, yb, K)
                if loss_kind == 'ce':
                    return F.cross_entropy(o, yb, label_smoothing=cfg.get('ls', 0.1))
                w = cw[yb]
                if loss_kind == 'focal':
                    return focal_bce(o[:, 0], yb.float(), w)
                return (F.binary_cross_entropy_with_logits(o[:, 0], yb.float(), reduction='none') * w).sum() / w.sum()
            loss = L(out) + cfg.get('aux_w', 0.3) * sum(L(a) for a in aux)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); ema.update(model)
            tl += loss.item(); nb += 1; step += 1
        if va_idx is None:
            hist.append(dict(epoch=ep + 1, train_loss=tl / max(nb, 1)))
            if not np.isfinite(tl):
                raise RuntimeError('non-finite training loss')
            continue
        lv = predict(ema.m, X, va_idx)
        m = quick_metrics(va_y, logits_to_probs(lv, loss_kind), kind)
        hist.append(dict(epoch=ep + 1, train_loss=tl / max(nb, 1), **{f'val_{k}': v for k, v in m.items()}))
        if m['sel'] > best + 1e-6 and ep >= cfg.get('min_select_epoch', 3):
            best = m['sel']
            best_state = {k: v.detach().clone().cpu() for k, v in ema.m.state_dict().items()}
            best_ep = ep + 1
        if not np.isfinite(tl):
            raise RuntimeError('non-finite training loss')
    if best_state is None:
        best_state = {k: v.detach().clone().cpu() for k, v in ema.m.state_dict().items()}; best_ep = epochs
    ema.m.load_state_dict(best_state)
    final = ema.m

    # ---- evaluation on every set; save raw logits ----
    save = dict(run_id=cfg['run_id'], loss=loss_kind)
    summary = dict(cfg)
    for n, (idx, y) in sets.items():
        if n == 'train':
            continue
        lg = predict(final, X, idx)
        lgt = predict(final, X, idx, tta=True)
        save[f'{n}_idx'] = idx; save[f'{n}_y'] = y; save[f'{n}_logits'] = lg; save[f'{n}_logits_tta'] = lgt
        if len(np.unique(y)) > 1 and n in ('val', 'test'):
            summary.update({f'{n}_{k}': v for k, v in quick_metrics(y, logits_to_probs(lgt, loss_kind), kind).items()})
    if cfg.get('save_embed'):
        for n in cfg['save_embed']:
            d = bundle.man[bundle.man.cohort == n]
            save[f'emb_{n}_idx'] = d.idx.values
            save[f'emb_{n}'] = embed_all(final, X, d.idx.values)
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, f"preds_{cfg['run_id']}.npz"), **save)
    pd.DataFrame(hist).to_csv(os.path.join(out_dir, f"hist_{cfg['run_id']}.csv"), index=False)
    if cfg.get('save_ckpt'):
        torch.save({k: v.half() if v.dtype.is_floating_point else v for k, v in best_state.items()},
                   os.path.join(out_dir, f"ckpt_{cfg['run_id']}.pt"))
    summary.update(best_epoch=best_ep, best_val_sel=best, seconds=round(time.time() - t0, 1),
                   gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
                   n_train=len(tr_idx), n_params=sum(p.numel() for p in final.parameters()))
    json.dump(summary, open(os.path.join(out_dir, f"summary_{cfg['run_id']}.json"), 'w'), indent=1, default=str)
    del model, ema, final, X
    torch.cuda.empty_cache()
    return summary


# ----------------------------------------------------------------------------------------------
# file-lock job queue: one worker process per GPU, dynamic load balancing
# ----------------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------------
# FM-Adapt: linear probe -> LP-FT with layer-wise lr decay -> WiSE-FT (PREREGISTRATION_v3_breast.md section 4)
# ----------------------------------------------------------------------------------------------

def _stage(model, X, sets, cfg, device, groups, epochs, warm_ep, train_streams, loss_kind, kind, cw):
    """One training stage (EMA weights, cosine schedule, AMP); returns the EMA state with the best validation score."""
    tr_idx, tr_y = sets['train']; ytr_t = torch.as_tensor(tr_y, device=device)
    va_idx, va_y = sets['val']
    opt = torch.optim.AdamW(groups)
    base = [g['lr'] for g in opt.param_groups]
    bs = cfg.get('bs', 32); steps_ep = max(1, len(tr_idx) // bs); total = epochs * steps_ep; warm = max(1, int(warm_ep * steps_ep))
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))
    ema = EMA(model, cfg.get('ema', 0.998))
    best, best_state, best_ep, hist, step = -1e9, None, epochs, [], 0
    params = [p for g in groups for p in g['params']]
    for ep in range(epochs):
        model.train()
        if not train_streams:
            for st in model.streams:
                st.eval()
        perm = torch.randperm(len(tr_idx), device=device); tl = 0.0
        for b in range(steps_ep):
            sel = perm[b * bs:(b + 1) * bs]
            ib = torch.as_tensor(tr_idx, device=device)[sel]; yb = ytr_t[sel]
            xb = train_transform(X[ib], mode=cfg.get('aug', 'strong'), calipers=cfg.get('calipers', False))
            for gi, g in enumerate(opt.param_groups):
                g['lr'] = base[gi] * (step + 1) / warm if step < warm else \
                    base[gi] * 0.01 + base[gi] * 0.99 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            with torch.autocast('cuda', dtype=torch.float16, enabled=(device.type == 'cuda')):
                out = model(xb)
            out = out.float(); w = cw[yb]
            loss = (F.binary_cross_entropy_with_logits(out[:, 0], yb.float(), reduction='none') * w).sum() / w.sum()
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); ema.update(model); tl += loss.item(); step += 1
        lv = predict(ema.m, X, va_idx)
        m = quick_metrics(va_y, logits_to_probs(lv, loss_kind), kind)
        hist.append(dict(epoch=ep + 1, train_loss=tl / steps_ep, **{f'val_{k}': v for k, v in m.items()}))
        if m['sel'] > best + 1e-6 and ep >= cfg.get('min_select_epoch', 2):
            best, best_ep = m['sel'], ep + 1
            best_state = {k: v.detach().clone().cpu() for k, v in ema.m.state_dict().items()}
        if not np.isfinite(tl):
            raise RuntimeError('non-finite training loss')
    if best_state is None:
        best_state = {k: v.detach().clone().cpu() for k, v in ema.m.state_dict().items()}
    del ema
    return best_state, best_ep, best, hist


def run_adapt(cfg, bundle, device, out_dir):
    """Feature-preserving adaptation. Writes three result sets per run: <run_id>__LP, <run_id>__LPFT, <run_id>__WISE
    (WiSE-FT alpha fixed in advance), plus summary_<run_id>.json (marks the job done)."""
    from timm.optim import param_groups_layer_decay
    t0 = time.time(); set_seed(cfg['seed'])
    loss_kind, kind = 'bce', 'binary'
    sets = resolve_split(bundle.man, cfg, bundle.path)
    X = torch.from_numpy(bundle.arr[cfg.get('version', 'roi')]).to(device)
    tr_y = sets['train'][1]
    cnt = np.bincount(tr_y, minlength=2).astype(float)
    cw = torch.tensor(len(tr_y) / (2 * np.maximum(cnt, 1)), device=device, dtype=torch.float32)
    model = build_model(dict(cfg, cbam=False, fusion='concat'), 1).to(device)
    model.aux_heads = None
    # ---- stage 1: linear probe (backbones frozen, eval mode)
    for p in model.streams.parameters():
        p.requires_grad_(False)
    head = [p for n, p in model.named_parameters() if not n.startswith('streams.')]
    lp_state, lp_ep, lp_best, h1 = _stage(model, X, sets, cfg, device, [dict(params=head, lr=cfg.get('lr_lp', 1e-3), weight_decay=0.01)],
                                          cfg.get('lp_epochs', 10), 1, False, loss_kind, kind, cw)
    model.load_state_dict(lp_state)
    # ---- stage 2: LP-FT, all layers trainable, layer-wise lr decay inside every backbone
    for p in model.parameters():
        p.requires_grad_(True)
    lr = cfg.get('lr_ft', 3e-5); groups = []
    for st in model.streams:
        for g in param_groups_layer_decay(st.m, weight_decay=0.05, layer_decay=cfg.get('layer_decay', 0.75)):
            groups.append(dict(params=g['params'], lr=lr * g.get('lr_scale', 1.0), weight_decay=g['weight_decay']))
    groups.append(dict(params=[p for n, p in model.named_parameters() if not n.startswith('streams.')], lr=lr, weight_decay=0.01))
    ft_state, ft_ep, ft_best, h2 = _stage(model, X, sets, cfg, device, groups, cfg.get('ft_epochs', 20), 2, True, loss_kind, kind, cw)
    a = cfg.get('wise_alpha', 0.5)
    wise_state = {k: (a * lp_state[k].float() + (1 - a) * ft_state[k].float()).to(ft_state[k].dtype) if ft_state[k].is_floating_point() else ft_state[k]
                  for k in ft_state}
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame([dict(stage='LP', **h) for h in h1] + [dict(stage='LPFT', **h) for h in h2]).to_csv(os.path.join(out_dir, f"hist_{cfg['run_id']}.csv"), index=False)
    summary = dict(cfg, lp_best_epoch=lp_ep, lp_val=lp_best, ft_best_epoch=ft_ep, ft_val=ft_best,
                   gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
                   n_train=len(sets['train'][0]), n_params=sum(p.numel() for p in model.parameters()))
    for var, st in (('LP', lp_state), ('LPFT', ft_state), ('WISE', wise_state)):
        model.load_state_dict(st); model.eval()
        save = dict(run_id=f"{cfg['run_id']}__{var}", loss=loss_kind)
        for n, (idx, y) in sets.items():
            if n == 'train':
                continue
            save[f'{n}_idx'] = idx; save[f'{n}_y'] = y
            save[f'{n}_logits'] = predict(model, X, idx); save[f'{n}_logits_tta'] = predict(model, X, idx, tta=True)
            if len(np.unique(y)) > 1:
                summary.update({f'{var}_{n}_{k}': v for k, v in quick_metrics(y, logits_to_probs(save[f'{n}_logits_tta'], loss_kind), kind).items()})
        np.savez_compressed(os.path.join(out_dir, f"preds_{cfg['run_id']}__{var}.npz"), **save)
        if cfg.get('save_ckpt') and var == 'WISE':
            torch.save({k: v.half() if v.is_floating_point() else v for k, v in st.items()}, os.path.join(out_dir, f"ckpt_{cfg['run_id']}__WISE.pt"))
    summary.update(seconds=round(time.time() - t0, 1), best_epoch=ft_ep)
    json.dump(summary, open(os.path.join(out_dir, f"summary_{cfg['run_id']}.json"), 'w'), indent=1, default=str)
    del model, X
    torch.cuda.empty_cache()
    return summary


def worker(jobs_file, gpu, out_dir):
    device = torch.device(f'cuda:{gpu}' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    jobs = json.load(open(jobs_file))
    bundle = Bundle()
    claim_dir = os.path.join(out_dir, '_claims'); os.makedirs(claim_dir, exist_ok=True)
    log = open(os.path.join(out_dir, f'worker_gpu{gpu}.log'), 'a')

    def say(*a):
        msg = time.strftime('%H:%M:%S') + f' [gpu{gpu}] ' + ' '.join(str(x) for x in a)
        print(msg, flush=True); log.write(msg + '\n'); log.flush()

    pending = list(jobs)
    stall = 0
    while pending:
        progressed = False
        for cfg in list(pending):
            if os.path.exists(os.path.join(out_dir, f"summary_{cfg['run_id']}.json")):
                pending.remove(cfg); continue
            req = cfg.get('requires')
            if req and not os.path.exists(req):
                continue
            try:
                os.mkdir(os.path.join(claim_dir, cfg['run_id']))
            except FileExistsError:
                pending.remove(cfg); continue
            pending.remove(cfg); progressed = True
            say('START', cfg['run_id'])
            try:
                s = (run_adapt if cfg.get('adapt') == 'lpft' else run_one)(cfg, bundle, device, out_dir)
                say('DONE', cfg['run_id'], f"{s['seconds']}s best_ep={s['best_epoch']}",
                    ' '.join(f"{k}={s[k]:.4f}" for k in s if k.startswith('test_') and isinstance(s[k], float)))
            except Exception as e:
                say('FAIL', cfg['run_id'], repr(e))
                log.write(traceback.format_exc()); log.flush()
                with open(os.path.join(out_dir, f"error_{cfg['run_id']}.txt"), 'w') as fh:
                    fh.write(traceback.format_exc())
                torch.cuda.empty_cache()
            break
        if not progressed:
            stall += 1
            if stall > 360:  # 30 min waiting on unmet requirements
                say('GIVING UP on', [c['run_id'] for c in pending]); break
            time.sleep(5)
        else:
            stall = 0
    say('WORKER EXIT')


if __name__ == '__main__':
    worker(sys.argv[1], int(sys.argv[2]), sys.argv[3])
