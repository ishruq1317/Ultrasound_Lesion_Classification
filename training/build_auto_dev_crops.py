"""PLAN_WIN WP6 item 2: 'sq' crops of the five development cohorts rebuilt from the AUTOMATIC lesion finder (no radiologist mask).

For every development image with a B13 leave-one-cohort-out probability map (probs_lodo_<cohort>.npz: the map comes from the lesion
finder trained WITHOUT that image's cohort): largest-component box -> inverse harmonise -> the same square_crop as the stored 'sq'
(exactly the lock-box path, build_lockbox_crops.crops_from_prob). Writes auto_dev_crops/auto_dev_crops.npz (idx, sq_auto),
boxes.csv and AUTO_CROPS_REPORT.json. On Kaggle, liverlib.Bundle exposes it as image version 'sq_auto' (rows without an automatic
crop keep their 'sq'). Used for inference only (epochs=0) with the B16 checkpoints: what automatic boxes cost before the lock-box.
"""
import os, sys, glob, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_breast_bundle as B
from us_preprocess import to_gray
from build_lockbox_crops import crops_from_prob

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')


def main():
    out = os.path.join(ROOT, 'auto_dev_crops'); os.makedirs(out, exist_ok=True)
    man = pd.read_csv(os.path.join(B.OUT, 'manifest.csv'), keep_default_na=False)
    key = {(r.cohort, r.file): r.idx for r in man.itertuples()}
    P = {}
    for f in sorted(glob.glob(os.path.join(ROOT, 'results', 'breast', 'b13', 'out', 'probs_lodo_*.npz'))):
        with np.load(f) as Z:
            for i, p in zip(Z['idx'], Z['prob']):
                P[int(i)] = p
    idx, sq, rows = [], [], []
    for gen in (B.rows_busbra, B.rows_breast, B.rows_busi, B.rows_whu, B.rows_uclm):
        for r in gen():
            i = key[(r['cohort'], r['file'])]
            if i not in P:
                continue
            g = to_gray(B.read(r['img']))
            s_, _, bx, fb = crops_from_prob(g, P[i].astype(np.float32) / 255)
            idx.append(i); sq.append(s_); rows.append(dict(idx=i, cohort=r['cohort'], y0=bx[0], y1=bx[1], x0=bx[2], x1=bx[3], fallback=str(fb)))
        print(gen.__name__, len(idx), flush=True)
    o = np.argsort(idx)
    np.savez_compressed(os.path.join(out, 'auto_dev_crops.npz'), idx=np.asarray(idx)[o], sq_auto=np.stack(sq)[o])
    bx = pd.DataFrame(rows).sort_values('idx'); bx.to_csv(os.path.join(out, 'boxes.csv'), index=False)
    rep = dict(images=len(bx), maps_available=len(P), by_cohort=bx.cohort.value_counts().to_dict(),
               fallback_counts=bx.fallback.value_counts().to_dict())
    json.dump(rep, open(os.path.join(out, 'AUTO_CROPS_REPORT.json'), 'w'), indent=1); print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
