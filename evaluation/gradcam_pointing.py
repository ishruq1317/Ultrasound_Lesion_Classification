"""Grad-CAM + pointing game for ConvNeXt-T LODO members (C = sq, G = whole). CPU only."""
import os, sys, json, time
import numpy as np, pandas as pd, cv2, torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.join(ROOT, 'training'))
import liverlib as L
import build_breast_bundle as B
from us_preprocess import to_gray
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

torch.set_num_threads(os.cpu_count())
S, MARGIN, TOL, BS = 256, 0.20, 15, 16
COH = {'breast': 'BrEaST', 'busbra': 'BUSBRA', 'busi': 'BUSI', 'uclm': 'UCLM', 'whu': 'WHU'}
MEM = {'C': 'sq', 'G': 'whole'}
bdir = os.path.join(ROOT, 'breast_bundle')
man = pd.read_csv(os.path.join(bdir, 'manifest.csv'), keep_default_na=False)
with np.load(os.path.join(bdir, 'images.npz')) as Z:
    IM = {k: Z[k] for k in ('sq', 'whole')}
with np.load(os.path.join(ROOT, 'seg_bundle', 'masks_whole.npz')) as Z:
    MW = Z['mask'] > 0
N = len(man); assert MW.shape == (N, S, S), MW.shape


# ---------- sq-space masks ----------
def window(mk):
    ys, xs = np.where(mk)
    cy, cx = (ys.min() + ys.max() + 1) / 2, (xs.min() + xs.max() + 1) / 2
    side = int(round(max(ys.max() + 1 - ys.min(), xs.max() + 1 - xs.min()) * (1 + 2 * MARGIN)))
    H, W = mk.shape
    y0, x0 = int(round(cy - side / 2)), int(round(cx - side / 2))
    y0, x0 = min(max(0, y0), max(0, H - side)), min(max(0, x0), max(0, W - side))
    return y0, x0, side


def crop_pad(a, y0, x0, side):
    c = a[y0:y0 + side, x0:x0 + side]
    if c.shape != (side, side):
        out = np.zeros((side, side), c.dtype); oy, ox = (side - c.shape[0]) // 2, (side - c.shape[1]) // 2
        out[oy:oy + c.shape[0], ox:ox + c.shape[1]] = c; c = out
    return c


def sq_grey(g, y0, x0, side):  # identical to add_square_roi.square_crop given the window
    c = g[y0:y0 + side, x0:x0 + side].astype(np.float32)
    lo, hi = np.percentile(c, [0.5, 99.5]); c = np.clip((c - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    if c.shape != (side, side):
        out = np.zeros((side, side), np.uint8); oy, ox = (side - c.shape[0]) // 2, (side - c.shape[1]) // 2
        out[oy:oy + c.shape[0], ox:ox + c.shape[1]] = c; c = out
    return cv2.resize(c, (S, S), interpolation=cv2.INTER_AREA if side > S else cv2.INTER_CUBIC)


t00 = time.time()
FIG_ONLY = os.environ.get('FIG_ONLY') == '1'   # quick re-draw of the figure only; does not write the table
os.makedirs(os.path.join(ROOT, 'results/breast/figures'), exist_ok=True)
os.makedirs(os.path.join(ROOT, 'results/breast/tables'), exist_ok=True)
key = {(r.cohort, r.file): r.idx for r in man.itertuples()}
MSQ = np.zeros((N, S, S), bool); has_sq = np.zeros(N, bool); recon = []
for gen in (B.rows_busbra, B.rows_breast, B.rows_busi, B.rows_whu, B.rows_uclm):
    for r in gen():
        i = key[(r['cohort'], r['file'])]
        g = None; mk = None
        for mp in r['masks']:
            if os.path.exists(mp):
                if g is None:
                    g = to_gray(B.read(r['img']))
                b = B.binmask(B.read(mp))
                if b.shape != g.shape:
                    b = cv2.resize(b.astype(np.uint8), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                mk = b if mk is None else (mk | b)
        if mk is not None and mk.any():
            y0, x0, side = window(mk)
            MSQ[i] = cv2.resize(crop_pad(mk.astype(np.uint8), y0, x0, side), (S, S), interpolation=cv2.INTER_NEAREST) > 0
            has_sq[i] = True
            recon.append((i, np.abs(sq_grey(g, y0, x0, side).astype(float) - IM['sq'][i]).mean()))
    print(gen.__name__, 'masks built', flush=True)
rng = np.random.RandomState(0)
sel = rng.choice(len(recon), 50, replace=False)
rd = np.array([recon[k][1] for k in sel])
print(f'SQ RECON CHECK (50 random imgs): mean abs diff {rd.mean():.4f}, max {rd.max():.4f}; all {len(recon)} imgs mean {np.mean([x[1] for x in recon]):.4f} max {np.max([x[1] for x in recon]):.4f}', flush=True)
print('masks: sq', int(has_sq.sum()), 'whole', int(MW.reshape(N, -1).any(1).sum()), 'of', N, flush=True)

# ---------- metrics ----------
ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * TOL + 1, 2 * TOL + 1))


def dil(m):
    return cv2.dilate(m.astype(np.uint8), ker) > 0


def load_model(c, ver):
    tag = f'BR_lodo_{c}_FT_convnext_tiny_{ver}_s456'
    cfg = dict(json.load(open(os.path.join(ROOT, 'results/breast/b16/out', f'summary_{tag}.json'))))
    cfg['pretrained'] = False   # weights come from the checkpoint; avoids a download
    m = L.build_model(cfg, 1)
    sd = torch.load(os.path.join(ROOT, 'results/breast/b16_ckpt/out', f'ckpt_{tag}.pt'), map_location='cpu')
    sd = {k: v.float() for k, v in sd.items()}
    r = m.load_state_dict(sd, strict=False)
    print(f'  {tag}: missing {len(r.missing_keys)} unexpected {len(r.unexpected_keys)}', flush=True)
    assert len(r.missing_keys) == 0
    pz = np.load(os.path.join(ROOT, 'results/breast/b16/out', f'preds_{tag}.npz'))
    return m.eval(), pz


def gradcam(m, X):  # X uint8 (b,256,256) -> logits (b,), cam (b,256,256)
    store = {}

    def hook(mod, i, o):
        o.retain_grad(); store['a'] = o
    h = m.streams[0].register_forward_hook(hook)
    xin = L.eval_transform(X).requires_grad_(True)
    out = m(xin)[:, 0]
    out.sum().backward()
    h.remove()
    a = store['a']; w = a.grad.mean((2, 3), keepdim=True)
    cam = torch.relu((w * a).sum(1, keepdim=True)).detach()
    cam = torch.nn.functional.interpolate(cam, size=(S, S), mode='bilinear', align_corners=False)[:, 0]
    return out.detach().numpy(), cam.numpy()


recs, ex, maxdiff, plain_diff = [], {}, {}, {}
for mem, ver in MEM.items():
    for c, cname in COH.items():
        t0 = time.time()
        m, pz = load_model(c, ver)
        ti, ty, tl = pz['test_idx'], pz['test_y'], pz['test_logits'].reshape(-1)
        assert (man.cohort.values[ti] == cname).all() and (man.label.values[ti] == ty).all()
        masks = MSQ if ver == 'sq' else MW
        ok = masks[ti].reshape(len(ti), -1).any(1)
        nsk = int((~ok).sum())
        Xt = torch.from_numpy(IM[ver])
        pl = L.predict(m, Xt, ti[:32], bs=16)[:, 0]
        plain_diff[(mem, c)] = float(np.abs(pl - tl[:32]).max())
        use = np.where(ok)[0]
        if FIG_ONLY:
            use = np.sort(np.random.RandomState(1).choice(use, 80, replace=False))
        logit, zero_l, first = [], 0, len(recs)
        for s in range(0, len(use), BS):
            ii = use[s:s + BS]
            lg, cam = gradcam(m, Xt[torch.as_tensor(ti[ii])])
            logit.append(lg)
            for k, j in enumerate(ii):
                mk = masks[ti[j]]; md = dil(mk); cm = cam[k]; tot = cm.sum()
                if tot <= 0:
                    zero_l += 1
                am = np.unravel_index(np.argmax(cm), cm.shape)
                hit = bool(md[am]) if tot > 0 else False
                recs.append(dict(member=mem, cohort=cname, label=int(ty[j]), hit=hit,
                                 energy=float(cm[mk].sum() / tot) if tot > 0 else np.nan,
                                 centre=bool(md[128, 128]), rnd=float(md.mean()), skipped=nsk))
                lst = ex.setdefault((mem, cname), [])
                if len(lst) < 2 and all(e['label'] != int(ty[j]) for e in lst):
                    lst.append(dict(img=IM[ver][ti[j]], cam=cm / max(cm.max(), 1e-9), mask=mk, hit=hit, label=int(ty[j]), p=float(lg[k])))
        logit = np.concatenate(logit)
        maxdiff[(mem, c)] = float(np.abs(logit - tl[use]).max())
        print(f'[{mem}] {cname}: test {len(ti)} used {len(use)} skipped(no mask) {nsk} zero-CAM {zero_l} | gradcam-pass logit maxdiff {maxdiff[(mem, c)]:.2e} plain-predict(32) maxdiff {plain_diff[(mem, c)]:.2e} | {time.time() - t0:.0f}s', flush=True)

df = pd.DataFrame(recs)


def agg(d, mem, coh):
    f = lambda x: float(x.mean()) if len(x) else np.nan
    sk = int(d.groupby('cohort').skipped.first().sum()) if len(d) else 0
    return dict(member=mem, cohort=coh, n=len(d), n_skipped_no_mask=sk,
                n_benign=int((d.label == 0).sum()), n_malignant=int((d.label == 1).sum()),
                pointing_hit_rate=f(d.hit), pointing_hit_rate_benign=f(d.hit[d.label == 0]), pointing_hit_rate_malignant=f(d.hit[d.label == 1]),
                energy_inside_mask_mean=float(np.nanmean(d.energy)), centre_baseline_hit_rate=f(d.centre), mask_area_fraction_mean=f(d.rnd))


out = []
for mem in MEM:
    for coh in list(COH.values()) + ['all']:
        out.append(agg(df[(df.member == mem) & ((df.cohort == coh) | (coh == 'all'))], mem, coh))
T = pd.DataFrame(out)
if not FIG_ONLY:
    T.to_csv(os.path.join(ROOT, 'results/breast/tables/gradcam_pointing.csv'), index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(T.round(3).to_string())
print('max |gradcam-pass logit - saved| overall:', max(maxdiff.values()), '| plain predict(32):', max(plain_diff.values()))

# ---------- figure ----------
fig, axs = plt.subplots(5, 4, figsize=(12, 15))
for r_, cname in enumerate(COH.values()):
    for q, (mem, k) in enumerate([('C', 0), ('C', 1), ('G', 0), ('G', 1)]):
        ax = axs[r_, q]; ax.axis('off'); e = ex.get((mem, cname), [])
        if k >= len(e):
            continue
        e = e[k]
        ax.imshow(e['img'], cmap='gray'); ax.imshow(e['cam'], cmap='jet', alpha=0.4)
        ax.contour(e['mask'].astype(float), levels=[0.5], colors='lime', linewidths=1.2)
        ax.set_title(f"{cname} {mem}: {'malig' if e['label'] else 'benign'}, logit {e['p']:.1f}, {'HIT' if e['hit'] else 'miss'}", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(ROOT, 'results/breast/figures/gradcam_examples.png'), dpi=110)
print(f'total runtime {time.time() - t00:.0f}s')
