"""Image preprocessing, copied unchanged from the thesis pipeline (src/us_preprocess.py, src/add_square_roi.py,
src/build_lockbox_crops.py). All functions are deterministic.

harmonise : grey image -> scan-region mask (removes burned-in text and labels outside the scan) -> crop -> letterbox -> 256 x 256,
            percentile stretch inside the scan ('whole' image, input of the lesion finder and of the whole-image member G)
square_crop : square window around the lesion box, side = longest box side x 1.4, 256 x 256 ('sq' crop, input of members B, C, D)
whole_box_to_orig : maps a box found on the 256 x 256 'whole' image back to original pixel coordinates
"""
import cv2
import numpy as np

S = 256
MARGIN = 0.20


def to_gray(img):
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        img = img[..., :3]
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def scan_mask(gray, thr=6, open_k=None, min_frac=0.02):
    """Binary mask of the ultrasound scan region (thin text and tick marks removed, large components replaced by convex hulls)."""
    h, w = gray.shape
    if open_k is None:
        open_k = max(7, int(round(min(h, w) * 0.035)) | 1)
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    m = (g > thr).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    out = np.zeros_like(m)
    areas = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([])
    if len(areas) == 0:
        return np.ones_like(gray, dtype=np.uint8)
    keep = [i + 1 for i, a in enumerate(areas) if a >= min_frac * h * w]
    if not keep:
        keep = [int(np.argmax(areas)) + 1]
    for i in keep:
        comp = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.convexHull(np.vstack(cnts))
        cv2.fillConvexPoly(out, hull, 1)
    return out


def letterbox(img, S):
    h, w = img.shape
    s = S / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((S, S), np.uint8)
    y0, x0 = (S - nh) // 2, (S - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = r
    return out


def harmonise(gray, S=S, return_mask=False):
    m = scan_mask(gray)
    ys, xs = np.where(m > 0)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    g = gray.copy()
    g[m == 0] = 0
    crop = g[y0:y1, x0:x1]
    cm = m[y0:y1, x0:x1]
    vals = crop[cm > 0]
    lo, hi = np.percentile(vals, [0.5, 99.5]) if vals.size > 100 else (0, 255)
    if hi - lo < 10:
        lo, hi = 0, 255
    st = np.clip((crop.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    st[cm == 0] = 0
    out = letterbox(st, S)
    if return_mask:
        return out, (y0, y1, x0, x1), float(m.mean())
    return out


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
