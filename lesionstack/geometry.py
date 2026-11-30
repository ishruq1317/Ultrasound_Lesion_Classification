"""Lesion box and lesion geometry from the lesion finder's probability map, copied from the thesis pipeline
(src/b13_lesion_seg.py: box_of, lesion_box; local_analysis/geometry_auto.py: features).

geo_area   = log(lesion pixels / scan pixels of the 'whole' image)   (lesion size relative to the scan)
geo_aspect = log(box height / box width)                              (taller-than-wide)
geo_depth  = (centroid row - first scan row) / (scan height)          (depth below the skin line)
"""
import cv2
import numpy as np

GEO = ['geo_area', 'geo_aspect', 'geo_depth']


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
