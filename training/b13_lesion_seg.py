"""B13: automatic lesion finder for the lock-box (PREREGISTRATION_v3_breast_AMENDMENT1.md section 4b).

Model    : U-Net decoder on a timm ConvNeXt-T encoder (ImageNet-22k), input = harmonised 'whole' image 256x256 (grey x3).
Training : lesion images of the 5 development cohorts that have a mask (masks_whole.npz, mapped onto 'whole');
           BCE + soft Dice, AdamW (encoder 1e-4, decoder 3e-4), cosine schedule with 1 warm-up epoch, 30 epochs, batch 16, AMP,
           GPU augmentation (horizontal flip, rotation +-10 deg, scale +-15 %, shift +-8 %, gamma, contrast, brightness, speckle).
           Best epoch = highest mean Dice on a 15 % group-disjoint validation subset of the training rows (early stop after 8).
Jobs     : lodo_<cohort> (train on 4 cohorts, test on the 5th: Dice, IoU, box IoU, hit rate) and all5 (all 5 cohorts; this model
           alone is applied to the blinded lock-box). Inference = mean of the image and its horizontal flip.
Box rule : largest connected component of prob >= 0.5; if nothing passes 0.5, threshold at 0.5 x the image's maximum prob.
Outputs  : summary_<job>.json, permetrics_<job>.csv, probs_<job>.npz (uint8 prob x 255 with bundle/lock-box row indices),
           ckpt_seg_all5.pt (fp16 state dict). Labels of the lock-box are never available here.
Usage    : python b13_lesion_seg.py <gpu> <out_dir>
"""
import os, sys, json, time, glob, math, traceback
import numpy as np, pandas as pd, cv2
import torch, torch.nn as nn, torch.nn.functional as F

ENC = 'convnext_tiny.fb_in22k_ft_in1k'
EPOCHS, BS, LR_ENC, LR_DEC, WD, VAL_FRAC, SEED, PATIENCE = 30, 16, 1e-4, 3e-4, 1e-4, 0.15, 42, 8
COH = {'busbra': 'BUSBRA', 'breast': 'BrEaST', 'busi': 'BUSI', 'whu': 'WHU', 'uclm': 'UCLM'}
JOBS = ['all5'] + [f'lodo_{k}' for k in ('whu', 'busbra', 'busi', 'breast', 'uclm')]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def find(name):
    c = sorted(glob.glob(f'/kaggle/input/**/{name}', recursive=True)) + sorted(glob.glob(os.path.join(os.environ.get('SEG_DATA', '.'), name)))
    if not c:
        raise FileNotFoundError(name)
    return c[0]


def load_data():
    with np.load(find('images.npz')) as Z:
        whole = Z['whole']
    man = pd.read_csv(os.path.join(os.path.dirname(find('images.npz')), 'manifest.csv'), keep_default_na=False)
    with np.load(find('masks_whole.npz')) as Z:
        mask = Z['mask']
    with np.load(find('lockbox_whole.npz')) as Z:
        lock = Z['whole']
    assert len(man) == len(whole) == len(mask)
    return whole, mask, man, lock


class UNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        import timm
        self.enc = timm.create_model(ENC, pretrained=pretrained, features_only=True)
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


def prep(x):                                                       # (B,1,H,W) in [0,1] -> normalised 3-channel
    x = x.expand(-1, 3, -1, -1)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def augment(x, m):
    B, d = x.shape[0], x.device
    r = lambda: torch.rand(B, device=d) * 2 - 1
    flip = (torch.rand(B, device=d) < 0.5).view(B, 1, 1, 1)
    x, m = torch.where(flip, x.flip(-1), x), torch.where(flip, m.flip(-1), m)
    ang, sc, tx, ty = r() * math.radians(10), 1 + r() * 0.15, r() * 0.08, r() * 0.08
    c, s = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([c, -s, tx], 1), torch.stack([s, c, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    m = F.grid_sample(m, grid, mode='nearest', padding_mode='zeros', align_corners=False)
    x = x.clamp(0, 1) ** torch.exp(r() * math.log(1.4)).view(B, 1, 1, 1)
    x = (x - 0.5) * (1 + r() * 0.2).view(B, 1, 1, 1) + 0.5 + (r() * 0.1).view(B, 1, 1, 1)
    x = x * (1 + torch.randn_like(x) * (torch.rand(B, device=d) * 0.1).view(B, 1, 1, 1))   # multiplicative speckle
    return x.clamp(0, 1), m


def loss_fn(logit, m):
    bce = F.binary_cross_entropy_with_logits(logit, m)
    p = torch.sigmoid(logit)
    inter, den = (p * m).sum((1, 2, 3)), p.sum((1, 2, 3)) + m.sum((1, 2, 3))
    return bce + (1 - (2 * inter + 1) / (den + 1)).mean()


@torch.no_grad()
def predict(model, X, dev, bs=32):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        x = torch.as_tensor(X[i:i + bs]).to(dev).float().div(255).unsqueeze(1)
        with torch.autocast('cuda', dtype=torch.float16):
            p = torch.sigmoid(model(prep(x)).float()) + torch.sigmoid(model(prep(x.flip(-1))).float()).flip(-1)
        out.append((p / 2).squeeze(1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def box_of(b):
    ys, xs = np.where(b)
    return None if len(ys) == 0 else (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)


def lesion_box(p):
    """Largest connected component of p >= 0.5 (fallback: >= 0.5 x max). Returns (box, used_fallback)."""
    b, fb = p >= 0.5, False
    if not b.any():
        b, fb = p >= 0.5 * p.max(), True
    n, lab, st, _ = cv2.connectedComponentsWithStats(b.astype(np.uint8), 8)
    if n <= 1:
        return None, fb
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return box_of(lab == k), fb


def box_iou(a, b):
    if a is None or b is None:
        return 0.0
    ih, iw = max(0, min(a[1], b[1]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[2], b[2]))
    i = ih * iw; u = (a[1] - a[0]) * (a[3] - a[2]) + (b[1] - b[0]) * (b[3] - b[2]) - i
    return float(i / u) if u > 0 else 0.0


def metrics(P, M):
    rows = []
    for p, m in zip(P, M):
        pb, gb = p >= 0.5, m > 0
        inter, s = (pb & gb).sum(), pb.sum() + gb.sum()
        bx, fb = lesion_box(p); gx = box_of(gb)
        cy, cx = (None, None) if bx is None else ((bx[0] + bx[1] - 1) // 2, (bx[2] + bx[3] - 1) // 2)
        rows.append(dict(dice=float(2 * inter / s) if s else 1.0, iou=float(inter / (s - inter)) if s - inter else 1.0,
                         box_iou=box_iou(bx, gx), centre_in_lesion=bool(bx is not None and gb[cy, cx]), fallback=fb, no_box=bx is None))
    return pd.DataFrame(rows)


def summarise(df):
    return dict(n=len(df), dice_mean=df.dice.mean(), dice_median=df.dice.median(), iou_mean=df.iou.mean(),
                box_iou_mean=df.box_iou.mean(), box_iou_ge_05=(df.box_iou >= 0.5).mean(), centre_in_lesion=df.centre_in_lesion.mean(),
                fallback=int(df.fallback.sum()), no_box=int(df.no_box.sum()))


def val_split(groups, seed):
    rng = np.random.RandomState(seed); g = np.array(sorted(set(groups))); rng.shuffle(g)
    cnt = pd.Series(groups).value_counts(); chosen, tot = set(), 0
    for x in g:
        if tot >= VAL_FRAC * len(groups):
            break
        chosen.add(x); tot += cnt[x]
    return np.array([x in chosen for x in groups])


def run(job, data, dev, out):
    whole, mask, man, lock = data
    t0 = time.time(); torch.manual_seed(SEED); np.random.seed(SEED)
    use = (man.label.astype(int) >= 0).to_numpy() & mask.reshape(len(mask), -1).any(1)
    held = COH[job[5:]] if job.startswith('lodo_') else None
    pool = np.where(use & (man.cohort != held).to_numpy())[0]
    vm = val_split(man.group.to_numpy()[pool], SEED)
    tr, va = pool[~vm], pool[vm]
    log = open(os.path.join(out, f'log_{job}.txt'), 'a')
    pr = lambda *a: (print(*a, file=log, flush=True), print(job, *a, flush=True))
    pr(f'train {len(tr)} val {len(va)} held {held}')
    Xtr, Mtr = torch.as_tensor(whole[tr]).to(dev), torch.as_tensor(mask[tr]).to(dev)
    model = UNet().to(dev)
    enc = list(model.enc.parameters()); encid = {id(p) for p in enc}
    dec = [p for p in model.parameters() if id(p) not in encid]
    opt = torch.optim.AdamW([dict(params=enc, lr=LR_ENC), dict(params=dec, lr=LR_DEC)], weight_decay=WD)
    steps = EPOCHS * math.ceil(len(tr) / BS); warm = math.ceil(len(tr) / BS)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: (k + 1) / warm if k < warm else 0.5 * (1 + math.cos(math.pi * (k - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler('cuda')
    best, best_ep, best_state, hist = -1, -1, None, []
    for ep in range(EPOCHS):
        model.train(); perm = torch.randperm(len(tr), device=dev); tl = 0.0
        for i in range(0, len(tr) - BS + 1, BS):
            b = perm[i:i + BS]
            x, m = augment(Xtr[b].float().div(255).unsqueeze(1), Mtr[b].float().unsqueeze(1))
            with torch.autocast('cuda', dtype=torch.float16):
                logit = model(prep(x))
            loss = loss_fn(logit.float(), m)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item()
        vd = float(metrics(predict(model, whole[va], dev), mask[va]).dice.mean())
        hist.append(dict(epoch=ep, train_loss=tl / max(1, len(tr) // BS), val_dice=vd))
        pr(f'ep {ep} loss {hist[-1]["train_loss"]:.4f} val_dice {vd:.4f} ({(time.time() - t0) / 60:.1f} min)')
        if vd > best:
            best, best_ep, best_state = vd, ep, {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif ep - best_ep >= PATIENCE:
            break
    model.load_state_dict(best_state)
    res = dict(job=job, encoder=ENC, held=held, n_train=len(tr), n_val=len(va), best_epoch=best_ep, val_dice=best, history=hist)
    if held:
        te = np.where(use & (man.cohort == held).to_numpy())[0]
        P = predict(model, whole[te], dev); df = metrics(P, mask[te]); df.insert(0, 'idx', te)
        df.to_csv(os.path.join(out, f'permetrics_{job}.csv'), index=False)
        res['test'] = summarise(df)
        np.savez_compressed(os.path.join(out, f'probs_{job}.npz'), idx=te, prob=np.round(P * 255).astype(np.uint8))
    else:
        P = predict(model, lock, dev)
        fb = [lesion_box(p) for p in P]
        res['lockbox'] = dict(n=len(P), fallback=int(sum(f for _, f in fb)), no_box=int(sum(b is None for b, _ in fb)))
        np.savez_compressed(os.path.join(out, 'probs_all5_lockbox.npz'), lb_idx=np.arange(len(P)), prob=np.round(P * 255).astype(np.uint8))
        torch.save({k: v.half() for k, v in model.state_dict().items()}, os.path.join(out, 'ckpt_seg_all5.pt'))
    res['seconds'] = time.time() - t0
    json.dump(res, open(os.path.join(out, f'summary_{job}.json'), 'w'), indent=1, default=float)
    pr('DONE', json.dumps({k: v for k, v in res.items() if k != 'history'}, default=float))
    del Xtr, Mtr, model, opt; torch.cuda.empty_cache()


if __name__ == '__main__':
    g, out = int(sys.argv[1]), sys.argv[2]
    torch.cuda.set_device(g); dev = f'cuda:{g}'
    os.makedirs(os.path.join(out, '_claims'), exist_ok=True)
    data = load_data()
    for job in JOBS:
        try:
            os.mkdir(os.path.join(out, '_claims', job))
        except FileExistsError:
            continue
        try:
            run(job, data, dev, out)
        except Exception:
            open(os.path.join(out, f'error_{job}.txt'), 'w').write(traceback.format_exc()); print(traceback.format_exc(), flush=True)
