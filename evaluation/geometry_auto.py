"""Lesion geometry from the AUTOMATIC lesion finder (PREREGISTRATION_v3_breast_AMENDMENT2.md section 2). Never uses radiologists' masks.

For each image: largest connected component of the B13 probability map at >= 0.5 (fallback: >= 0.5 x the image maximum, exactly as
b13_lesion_seg.lesion_box), then
  geo_area   = log(component pixels / non-zero pixels of the harmonised 'whole' image)   (lesion size relative to the scan)
  geo_aspect = log(box height / box width)                                                (taller-than-wide)
  geo_depth  = (centroid row - first scan row) / (scan height)                            (depth below the skin line)
Development rows use the leave-one-cohort-out maps (probs_lodo_<cohort>.npz: each image is segmented by a model that never saw its
cohort); lock-box rows use probs_all5_lockbox.npz. Output: results/breast/tables/geometry_auto.csv (key = bundle row index for
development rows, lb_id for lock-box rows).
"""
import os, glob
import numpy as np, pandas as pd, cv2

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
B13 = os.path.join(ROOT, 'results', 'breast', 'b13', 'out')
OUT = os.path.join(ROOT, 'results', 'breast', 'tables', 'geometry_auto.csv')
GEO = ['geo_area', 'geo_aspect', 'geo_depth']


def features(p, whole):
    b, fb = p >= 0.5, False
    if not b.any():
        b, fb = p >= 0.5 * p.max(), True
    n, lab, st, cen = cv2.connectedComponentsWithStats(b.astype(np.uint8), 8)
    scan = whole > 0; rows = np.where(scan.any(1))[0]
    if n <= 1 or not len(rows):
        return dict(geo_area=np.nan, geo_aspect=np.nan, geo_depth=np.nan, fallback=fb, found=False)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    area, h, w = st[k, cv2.CC_STAT_AREA], st[k, cv2.CC_STAT_HEIGHT], st[k, cv2.CC_STAT_WIDTH]
    return dict(geo_area=float(np.log(area / max(scan.sum(), 1))), geo_aspect=float(np.log(h / w)),
                geo_depth=float((cen[k][1] - rows.min()) / (rows.max() - rows.min() + 1)), fallback=fb, found=True)


def build():
    man = pd.read_csv(os.path.join(ROOT, 'breast_bundle', 'manifest.csv'), keep_default_na=False)
    with np.load(os.path.join(ROOT, 'breast_bundle', 'images.npz')) as Z:
        W = Z['whole']
    rows = []
    for f in sorted(glob.glob(os.path.join(B13, 'probs_lodo_*.npz'))):
        z = np.load(f); held = os.path.basename(f)[11:-4]
        for i, p in zip(z['idx'], z['prob']):
            rows.append(dict(key=str(int(i)), set='dev', cohort=man.cohort[i], seg_model=f'lodo_{held}', **features(p.astype(np.float32) / 255, W[i])))
    z = np.load(os.path.join(B13, 'probs_all5_lockbox.npz'))
    with np.load(os.path.join(ROOT, 'lockbox_bundle', 'images.npz')) as Z:
        LW = Z['whole']
    ids = pd.read_csv(os.path.join(ROOT, 'lockbox_bundle', 'manifest_blind.csv')).lb_id.to_numpy()
    for k, p in zip(z['lb_idx'], z['prob']):
        rows.append(dict(key=ids[k], set='lockbox', cohort='LOCKBOX', seg_model='all5', **features(p.astype(np.float32) / 255, LW[k])))
    d = pd.DataFrame(rows); d.to_csv(OUT, index=False)
    return d


def load():
    """Returns (dev: DataFrame indexed by bundle row index, lockbox: DataFrame indexed by lb_id) with the three GEO columns."""
    d = pd.read_csv(OUT) if os.path.exists(OUT) else build()
    dev = d[d.set == 'dev'].copy(); dev.index = dev.key.astype(int)
    lb = d[d.set == 'lockbox'].copy(); lb.index = lb.key.astype(str)
    return dev, lb


if __name__ == '__main__':
    d = build()
    print(d.groupby('set')[['found', 'fallback']].sum(), '\n', d.groupby('cohort')[GEO].median().round(3))
    from sklearn.metrics import roc_auc_score
    man = pd.read_csv(os.path.join(ROOT, 'breast_bundle', 'manifest.csv'), keep_default_na=False)
    dev = d[d.set == 'dev'].copy(); dev['y'] = man.label.to_numpy()[dev.key.astype(int)]
    print('AUROC of automatic geometry alone (development cohorts, exploratory):')
    print(pd.DataFrame({c: {g: roc_auc_score(x.y, x[g].fillna(x[g].median())) for g in GEO} for c, x in dev.groupby('cohort')}).round(3))
