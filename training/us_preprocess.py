"""Ultrasound harmonisation utilities (deterministic, CPU, OpenCV).

V0 "naive"      : full frame -> grayscale -> squash-resize to SxS (what the legacy pipeline did).
V1 "harmonised" : grayscale -> scan-region (fan/sector) mask -> zero everything outside the mask
                  (removes burned-in text, patient names, calibration bars, ECG traces)
                  -> crop to mask bounding box -> letterbox to square -> resize SxS
                  -> robust intensity stretch (0.5-99.5 percentile inside the mask).

All functions are pure; no randomness.
"""
import cv2
import numpy as np

S_DEFAULT = 256


def to_gray(img):
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        img = img[..., :3]
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def scan_mask(gray, thr=6, open_k=None, min_frac=0.02):
    """Binary mask of the ultrasound scan region.

    Thin structures (text, tick marks, dashed lines) are removed with a morphological opening
    whose kernel scales with image size; the remaining large connected components are kept
    and replaced by their convex hulls (fills anechoic vessels / dark parenchyma inside the fan).
    """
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


def harmonise(gray, S=S_DEFAULT, return_mask=False):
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


def naive(gray, S=S_DEFAULT):
    return cv2.resize(gray, (S, S), interpolation=cv2.INTER_AREA)


def phash64(gray):
    """Classic DCT perceptual hash (32x32 -> 8x8 low-frequency block, median threshold)."""
    r = cv2.resize(gray.astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(r)[:8, :8]
    med = np.median(d.ravel()[1:])
    bits = (d > med).ravel()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return np.uint64(v)


def hamming_matrix(h):
    h = np.asarray(h, dtype=np.uint64)
    x = h[:, None] ^ h[None, :]
    # popcount on uint64 via byte view
    b = x.view(np.uint8).reshape(x.shape + (8,))
    return np.unpackbits(b, axis=-1).sum(-1)
