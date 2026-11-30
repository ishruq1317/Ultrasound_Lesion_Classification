"""Lock-box crops from the automatic lesion finder (PREREGISTRATION_v3_breast_AMENDMENT1.md section 4b).

For every blinded lock-box image: B13 all-5 probability map (whole 256 space) -> largest component box (b13_lesion_seg.lesion_box)
-> inverse of the harmonise crop + letterbox -> box in original pixels -> the same square_crop ('sq') and roi_crop ('roi')
functions as the development cohorts. Writes lockbox_crops/lockbox_crops.npz (lb_id, roi, whole, sq) + boxes.csv.

The lb_id -> file mapping is rebuilt from the deterministic permutation in build_lockbox_bundle.py and verified against the
SHA-256 in manifest_blind.csv; file names are used only to open the pixels (the sealed key is never read here).

Self-check (`python build_lockbox_crops.py selfcheck`): the same mapping applied to the ground-truth masks of the development
cohorts (mapped into whole space) must reproduce the stored 'sq' crops almost exactly.
"""
import os, sys, glob, json, hashlib
import numpy as np, pandas as pd, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_breast_bundle as B
from us_preprocess import to_gray, harmonise
from add_square_roi import square_crop
from b13_lesion_seg import lesion_box

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RAW = os.path.join(os.environ.get('BREAST_RAW', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'Breast_US')), 'GDPH_SYSUCC_lockbox')
S = 256


def whole_box_to_orig(box, hbox):
    """box (y0,y1,x0,x1) in whole-256 coords -> original pixel box, inverting harmonise's crop + letterbox."""
    y0, y1, x0, x1 = hbox
    h, w = y1 - y0, x1 - x0
    s = S / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    oy, ox = (S - nh) // 2, (S - nw) // 2
    sy, sx = nh / h, nw / w                                  # exact per-axis scale used by letterbox's resize
    by0, by1, bx0, bx1 = box                                 # pixel-edge coordinates, end exclusive
    Y0 = int(np.clip(round(y0 + (by0 - oy) / sy), y0, y1 - 1)); Y1 = int(np.clip(round(y0 + (by1 - oy) / sy), Y0 + 1, y1))
    X0 = int(np.clip(round(x0 + (bx0 - ox) / sx), x0, x1 - 1)); X1 = int(np.clip(round(x0 + (bx1 - ox) / sx), X0 + 1, x1))
    return Y0, Y1, X0, X1


def crops_from_prob(g, prob):
    """g: original grey image; prob: (256,256) float in [0,1] in whole space. Returns sq, roi, orig box, fallback flag."""
    _, hb, _ = harmonise(g, S, return_mask=True)
    box, fb = lesion_box(prob)
    if box is None:                                   # nothing at all: whole scan region as the box (counted and reported)
        Y0, Y1, X0, X1 = hb; fb = 'none'
    else:
        Y0, Y1, X0, X1 = whole_box_to_orig(box, hb)
    mk = np.zeros(g.shape, bool); mk[Y0:Y1, X0:X1] = True
    sq, _ = square_crop(g, mk); roi, _ = B.roi_crop(g, mk)
    return sq, roi, (Y0, Y1, X0, X1), fb


def lockbox_files():
    fs = sorted(glob.glob(os.path.join(RAW, 'extracted', '*', '*.png')))
    order = np.random.RandomState(20261125).permutation(len(fs))       # identical to build_lockbox_bundle.py
    return [fs[j] for j in order]


def main():
    out = os.path.join(ROOT, 'lockbox_crops'); os.makedirs(out, exist_ok=True)
    man = pd.read_csv(os.path.join(ROOT, 'lockbox_bundle', 'manifest_blind.csv'))
    hits = sorted(glob.glob(os.path.join(ROOT, 'results', 'breast', 'b13', '**', 'probs_all5_lockbox.npz'), recursive=True))
    with np.load(hits[0]) as Z:
        P = Z['prob'].astype(np.float32) / 255
    with np.load(os.path.join(ROOT, 'lockbox_bundle', 'images.npz')) as Z:
        whole = Z['whole']
    fs = lockbox_files(); assert len(fs) == len(man) == len(P)
    sq, roi, rows = [], [], []
    for k, (f, r) in enumerate(zip(fs, man.itertuples())):
        raw = open(f, 'rb').read(); assert hashlib.sha256(raw).hexdigest() == r.sha256, f'mapping mismatch at {r.lb_id}'
        g = to_gray(cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB))
        s_, r_, bx, fb = crops_from_prob(g, P[k])
        sq.append(s_); roi.append(r_); rows.append(dict(lb_id=r.lb_id, y0=bx[0], y1=bx[1], x0=bx[2], x1=bx[3], fallback=str(fb)))
    np.savez_compressed(os.path.join(out, 'lockbox_crops.npz'), lb_id=man.lb_id.to_numpy().astype(str), roi=np.stack(roi), whole=whole, sq=np.stack(sq))
    bx = pd.DataFrame(rows); bx.to_csv(os.path.join(out, 'boxes.csv'), index=False)
    rep = dict(images=len(bx), fallback_counts=bx.fallback.value_counts().to_dict(), source=hits[0])
    json.dump(rep, open(os.path.join(out, 'CROPS_REPORT.json'), 'w'), indent=1); print(json.dumps(rep, indent=1))


def selfcheck(n_per=60):
    man = pd.read_csv(os.path.join(B.OUT, 'manifest.csv'), keep_default_na=False)
    with np.load(os.path.join(B.OUT, 'images.npz')) as Z:
        sq_ref = Z['sq']
    with np.load(os.path.join(ROOT, 'seg_bundle', 'masks_whole.npz')) as Z:
        M = Z['mask']
    key = {(r.cohort, r.file): r.idx for r in man.itertuples()}; rng = np.random.RandomState(0); res = []
    for gen in (B.rows_busbra, B.rows_breast, B.rows_busi, B.rows_whu, B.rows_uclm):
        rows = [r for r in gen() if M[key[(r['cohort'], r['file'])]].any()]
        for j in rng.choice(len(rows), min(n_per, len(rows)), replace=False):
            r = rows[j]; i = key[(r['cohort'], r['file'])]
            g = to_gray(B.read(r['img']))
            n, lab, st, _ = cv2.connectedComponentsWithStats(M[i], 8)
            if n > 2:                                  # several lesions: the stored crop used their union box, skip
                continue
            s_, _, bx, _ = crops_from_prob(g, M[i].astype(np.float32))
            mk = None
            for mp in r['masks']:
                if os.path.exists(mp):
                    b_ = B.binmask(B.read(mp))
                    if b_.shape != g.shape:
                        b_ = cv2.resize(b_.astype(np.uint8), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                    mk = b_ if mk is None else (mk | b_)
            ys, xs = np.where(mk); gt = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)
            ih, iw = max(0, min(bx[1], gt[1]) - max(bx[0], gt[0])), max(0, min(bx[3], gt[3]) - max(bx[2], gt[2]))
            u = (bx[1] - bx[0]) * (bx[3] - bx[2]) + (gt[1] - gt[0]) * (gt[3] - gt[2]) - ih * iw
            a, b = s_.astype(np.float32), sq_ref[i].astype(np.float32)
            res.append(dict(cohort=r['cohort'], idx=i, box_iou=ih * iw / u, corr=float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), mad=float(np.abs(a - b).mean())))
    df = pd.DataFrame(res); print(df.groupby('cohort')[['box_iou', 'corr', 'mad']].describe(percentiles=[0.05, 0.5]).T.round(3).to_string())
    return df


if __name__ == '__main__':
    selfcheck() if 'selfcheck' in sys.argv else main()
