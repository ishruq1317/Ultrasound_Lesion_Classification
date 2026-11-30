"""Lesion-mask bundle for the automatic lesion finder (PREREGISTRATION_v3_breast_AMENDMENT1.md section 4b).

The lock-box (GDPH&SYSUCC) has no lesion masks, so a segmentation model trained on the five development cohorts' masks
finds the lesion; its box then gives the same square-context crop ('sq') the classifiers were trained on.
This script writes seg_bundle/ (uploaded as a private Kaggle dataset, no labels of the lock-box anywhere):
  masks_whole.npz : mask  (N,256,256) uint8 0/1, the union of every lesion mask of bundle row i, mapped through exactly the
                          same crop + letterbox as the 'whole' image (us_preprocess.harmonise), so mask[i] overlays whole[i];
                    hbox  (N,4) harmonise crop box y0,y1,x0,x1 in original pixels; hw (N,2) original height, width
  lockbox_whole.npz : whole (2405,256,256), copied from lockbox_bundle/images.npz (blinded, anonymous LB ids)
  manifest_blind.csv: copied from lockbox_bundle (no labels, no original names)
The recomputed 'whole' images are checked to be byte-identical to breast_bundle/images.npz['whole'].
"""
import os, sys, json, shutil
import numpy as np, pandas as pd, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_breast_bundle as B
from us_preprocess import to_gray, harmonise

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT = os.path.join(ROOT, 'seg_bundle')
S = 256


def mask_to_whole(mk, hbox):
    """Map an original-resolution binary mask into 'whole' coordinates (same crop + letterbox as harmonise)."""
    y0, y1, x0, x1 = hbox
    c = mk[y0:y1, x0:x1].astype(np.uint8) * 255
    h, w = c.shape
    s = S / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    r = cv2.resize(c, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((S, S), np.uint8)
    oy, ox = (S - nh) // 2, (S - nw) // 2
    out[oy:oy + nh, ox:ox + nw] = (r > 127).astype(np.uint8)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    man = pd.read_csv(os.path.join(B.OUT, 'manifest.csv'), keep_default_na=False)
    with np.load(os.path.join(B.OUT, 'images.npz')) as Z:
        whole_ref = Z['whole']
    key = {(r.cohort, r.file): r.idx for r in man.itertuples()}
    N = len(man)
    mask = np.zeros((N, S, S), np.uint8); hbox = np.zeros((N, 4), np.int32); hw = np.zeros((N, 2), np.int32)
    seen = np.zeros(N, bool); lost = {}
    for gen in (B.rows_busbra, B.rows_breast, B.rows_busi, B.rows_whu, B.rows_uclm):
        for r in gen():
            i = key[(r['cohort'], r['file'])]
            g = to_gray(B.read(r['img']))
            wh, hb, _ = harmonise(g, S, return_mask=True)
            assert np.array_equal(wh, whole_ref[i]), f'whole mismatch at row {i}'
            hbox[i] = hb; hw[i] = g.shape; seen[i] = True
            mk = None
            for mp in r['masks']:
                if os.path.exists(mp):
                    b = B.binmask(B.read(mp))
                    if b.shape != g.shape:
                        b = cv2.resize(b.astype(np.uint8), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                    mk = b if mk is None else (mk | b)
            if mk is not None and mk.any():
                mask[i] = mask_to_whole(mk, hb)
                if not mask[i].any():
                    lost[r['cohort']] = lost.get(r['cohort'], 0) + 1
        print(gen.__name__, flush=True)
    assert seen.all()
    np.savez_compressed(os.path.join(OUT, 'masks_whole.npz'), mask=mask, hbox=hbox, hw=hw)
    with np.load(os.path.join(ROOT, 'lockbox_bundle', 'images.npz')) as Z:
        np.savez_compressed(os.path.join(OUT, 'lockbox_whole.npz'), whole=Z['whole'])
    shutil.copy(os.path.join(ROOT, 'lockbox_bundle', 'manifest_blind.csv'), os.path.join(OUT, 'manifest_blind.csv'))
    has = man.has_mask.astype(str).str.lower().eq('true').to_numpy()
    rep = dict(rows=N, rows_with_mask=int(has.sum()), masks_nonempty_after_mapping=int(mask.reshape(N, -1).any(1).sum()),
               masks_lost_in_mapping=lost, whole_identical_to_bundle=True,
               mean_mask_fraction=float(mask[has].mean()), lockbox_images=2405)
    json.dump(rep, open(os.path.join(OUT, 'SEG_BUNDLE_REPORT.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
