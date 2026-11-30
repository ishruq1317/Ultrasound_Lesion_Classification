"""Add a square-context lesion ROI ('sq') to breast_bundle/images.npz (PREREGISTRATION_v3_breast.md section 10, amendment 1).

Why: the original 'roi' crop is the mask bounding box + 20 % margin, letterboxed. Letterboxing writes the lesion's aspect ratio
into black padding bars, so the network can read "taller-than-wide" from the bars instead of from the tissue. 'sq' takes a
square window centred on the lesion, side = longest box side x 1.4, shifted to stay inside the image (black padding only when
the image itself is smaller than the window), percentile-stretched exactly like 'roi'. The lesion shape is still visible, but
only through the tissue. The existing 'roi' and 'whole' arrays are copied unchanged (checked byte-for-byte).
"""
import os, sys, json
import numpy as np, pandas as pd, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_breast_bundle as B
from us_preprocess import to_gray

S, MARGIN = 256, 0.20


def square_crop(g, mk):
    ys, xs = np.where(mk)
    cy, cx = (ys.min() + ys.max() + 1) / 2, (xs.min() + xs.max() + 1) / 2
    side = int(round(max(ys.max() + 1 - ys.min(), xs.max() + 1 - xs.min()) * (1 + 2 * MARGIN)))
    H, W = g.shape
    y0, x0 = int(round(cy - side / 2)), int(round(cx - side / 2))
    y0, x0 = min(max(0, y0), max(0, H - side)), min(max(0, x0), max(0, W - side))   # shift inside the image
    c = g[y0:y0 + side, x0:x0 + side].astype(np.float32)
    lo, hi = np.percentile(c, [0.5, 99.5]); c = np.clip((c - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    padded = c.shape != (side, side)
    if padded:                                                                         # image smaller than the window
        out = np.zeros((side, side), np.uint8); oy, ox = (side - c.shape[0]) // 2, (side - c.shape[1]) // 2
        out[oy:oy + c.shape[0], ox:ox + c.shape[1]] = c; c = out
    return cv2.resize(c, (S, S), interpolation=cv2.INTER_AREA if side > S else cv2.INTER_CUBIC), padded


def main():
    out = B.OUT
    man = pd.read_csv(os.path.join(out, 'manifest.csv'), keep_default_na=False)
    with np.load(os.path.join(out, 'images.npz')) as Z:
        roi, whole = Z['roi'], Z['whole']
    key = {(r.cohort, r.file): r.idx for r in man.itertuples()}
    sq = roi.copy()                                    # rows without a mask (normal images) keep their 'roi' fallback
    n_pad = {}
    for gen in (B.rows_busbra, B.rows_breast, B.rows_busi, B.rows_whu, B.rows_uclm):
        for r in gen():
            i = key[(r['cohort'], r['file'])]
            g = to_gray(B.read(r['img'])); mk = None
            for mp in r['masks']:
                if os.path.exists(mp):
                    b = B.binmask(B.read(mp))
                    if b.shape != g.shape:
                        b = cv2.resize(b.astype(np.uint8), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                    mk = b if mk is None else (mk | b)
            if mk is not None and mk.any():
                sq[i], p = square_crop(g, mk); n_pad[r['cohort']] = n_pad.get(r['cohort'], 0) + int(p)
        print(gen.__name__, flush=True)
    tmp = os.path.join(out, 'images_tmp.npz')
    np.savez_compressed(tmp, roi=roi, whole=whole, sq=sq)
    with np.load(tmp) as Z2:
        assert np.array_equal(Z2['roi'], roi) and np.array_equal(Z2['whole'], whole)
    os.replace(tmp, os.path.join(out, 'images.npz'))
    rep = json.load(open(os.path.join(out, 'DEDUP_REPORT.json')))
    rep['_sq_roi'] = dict(side='1.4 x longest mask-box side, square, shifted inside image', images_needing_padding=n_pad)
    json.dump(rep, open(os.path.join(out, 'DEDUP_REPORT.json'), 'w'), indent=1)
    print('padding needed:', n_pad)


if __name__ == '__main__':
    main()
