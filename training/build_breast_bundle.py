"""Build the breast-ultrasound bundle (benign vs malignant lesion classification, five countries).

Sources (open, downloaded unmodified to 01_Raw_Datasets/Breast_US/<name>/):
  BUS-BRA  (Brazil, Zenodo 8231412, CC BY 4.0)  1,875 images / 1,064 patients, biopsy; official patient-wise 5-fold split
  BrEaST   (Poland, TCIA, CC BY 4.0)             256 cases, biopsy or follow-up; clinical xlsx
  BUSI     (Egypt, Kaggle mirror of Al-Dhabyani et al. 2020) 780 images, no patient IDs
  BUSI-WHU (China, Mendeley k6cpmwybk3 v3, CC BY 4.0) 927 images / 816 patients
  BUS-UCLM (Spain, Mendeley 7fvgj4jsp7 v3, CC BY 4.0) 683 images / 38 patients; caliper-mark flag

Outputs (breast_bundle/): images.npz with
  roi   : lesion ROI = mask bounding box + 20 % margin each side, letterboxed, 256x256, percentile-stretched
  whole : harmonised whole scan region (us_preprocess.harmonise), 256x256
manifest.csv : cohort, file, label (1 malignant, 0 benign, -1 normal), patient_id, group, fold (BUS-BRA official kFold),
               sha256, phash, exact/near-duplicate flags, marks (UCLM), device, verification (BrEaST), roi bbox.
DEDUP_REPORT.json : exact and near-duplicate statistics within and across cohorts.
"""
import os, re, sys, json, glob, hashlib
import numpy as np, pandas as pd, cv2
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from us_preprocess import to_gray, harmonise, letterbox, phash64, hamming_matrix

RAW = os.environ.get('BREAST_RAW', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'Breast_US'))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'breast_bundle')
S, MARGIN, NEAR_H = 256, 0.20, 6
LAB = {'benign': 0, 'malignant': 1, 'normal': -1}


def read(p):
    return np.array(Image.open(p))


def binmask(a):
    if a.dtype == bool:
        return a
    if a.ndim == 3:
        a = a[..., 3] if a.shape[2] == 4 and a[..., 3].max() > 0 and a[..., :3].max() == 0 else a[..., :3].max(-1)
    return a > 127


def rows_busbra():
    d = os.path.join(RAW, 'BUS-BRA/extracted/BUSBRA')
    m = pd.read_csv(os.path.join(d, 'bus_data.csv')); f5 = pd.read_csv(os.path.join(d, '5-fold-cv.csv'))[['ID', 'kFold']]
    m = m.merge(f5, on='ID')
    for r in m.itertuples():
        yield dict(cohort='BUSBRA', file=f'Images/{r.ID}.png', img=os.path.join(d, 'Images', f'{r.ID}.png'),
                   masks=[os.path.join(d, 'Masks', f"mask_{r.ID.split('_')[1]}.png")], label=LAB[r.Pathology],
                   patient_id=f'BRA_{r.Case}', fold=int(r.kFold), device=r.Device, histology=r.Histology, birads=str(r.BIRADS))


def rows_breast():
    d = os.path.join(RAW, 'BrEaST/extracted/BrEaST-Lesions_USG-images_and_masks')
    m = pd.read_excel(os.path.join(RAW, 'BrEaST/BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx'))
    for r in m.itertuples():
        yield dict(cohort='BrEaST', file=r.Image_filename, img=os.path.join(d, r.Image_filename),
                   masks=[os.path.join(d, x) for x in str(r.Mask_tumor_filename).split('&')] if isinstance(r.Mask_tumor_filename, str) else [],
                   label=LAB[r.Classification], patient_id=f'BrEaST_{r.CaseID}', verification=r.Verification, birads=str(r.BIRADS))


def rows_busi():
    d = os.path.join(RAW, 'BUSI/extracted/Dataset_BUSI_with_GT')
    for cls in ('benign', 'malignant', 'normal'):
        for p in sorted(glob.glob(os.path.join(d, cls, '*.png'))):
            if '_mask' in os.path.basename(p):
                continue
            stem = p[:-4]
            yield dict(cohort='BUSI', file=f'{cls}/{os.path.basename(p)}', img=p, masks=sorted(glob.glob(glob.escape(stem) + '_mask*.png')),
                       label=LAB[cls], patient_id='')


def rows_whu():
    d = os.path.join(RAW, 'BUSI-WHU/extracted')
    m = pd.read_excel(os.path.join(RAW, 'BUSI-WHU/Patient_infos_BUSI-WHU.xlsx'))
    lc = [c for c in m.columns if c.lower().startswith('benign')][0]
    for _, r in m.iterrows():
        n = str(r['img_names']); stem = n.rsplit('.', 1)[0]
        yield dict(cohort='WHU', file=f'img/{n}', img=os.path.join(d, 'img', n), masks=[os.path.join(d, 'gt', f'{stem}_anno.bmp')],
                   label=int(r[lc]), patient_id=f"WHU_{r['patient_index']}")


def rows_uclm():
    d = os.path.join(RAW, 'BUS-UCLM/extracted/BUS-UCLM Breast ultrasound lesion segmentation dataset/BUS-UCLM')
    m = pd.read_csv(os.path.join(d, 'INFO.csv'), sep=';', encoding='utf-8-sig')
    for r in m.itertuples():
        yield dict(cohort='UCLM', file=f'images/{r.Image}', img=os.path.join(d, 'images', r.Image), masks=[os.path.join(d, 'masks', r.Image)],
                   label=LAB[r.Label.lower()], patient_id=f"UCLM_{r.Image.split('_')[0]}", marks=r.Marks, doppler=r.Doppler)


def roi_crop(g, mk):
    if mk is None or not mk.any():
        return harmonise(g, S), None
    ys, xs = np.where(mk); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = int(round(MARGIN * max(y1 - y0, x1 - x0)))
    y0, y1, x0, x1 = max(0, y0 - m), min(g.shape[0], y1 + m), max(0, x0 - m), min(g.shape[1], x1 + m)
    c = g[y0:y1, x0:x1].astype(np.float32)
    lo, hi = np.percentile(c, [0.5, 99.5]); c = np.clip((c - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    return letterbox(c, S), [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, roi, whole = [], [], []
    for gen in (rows_busbra, rows_breast, rows_busi, rows_whu, rows_uclm):
        for r in gen():
            raw = open(r['img'], 'rb').read()
            g = to_gray(read(r['img']))
            mk = None
            for mp in r['masks']:
                if os.path.exists(mp):
                    b = binmask(read(mp))
                    if b.shape != g.shape:
                        b = cv2.resize(b.astype(np.uint8), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                    mk = b if mk is None else (mk | b)
            ri, bbox = roi_crop(g, mk)
            wh = harmonise(g, S)
            r2 = {k: v for k, v in r.items() if k not in ('img', 'masks')}
            r2.update(width=g.shape[1], height=g.shape[0], has_mask=bool(mk is not None and mk.any()), roi_bbox=json.dumps(bbox),
                      sha256=hashlib.sha256(raw).hexdigest(), phash=f'{int(phash64(wh)):016x}')
            rows.append(r2); roi.append(ri); whole.append(wh)
        print(gen.__name__, len(rows), flush=True)
    man = pd.DataFrame(rows); man.insert(0, 'idx', np.arange(len(man)))
    # ---- exact duplicates (byte-identical) and near-duplicates (pHash of the harmonised whole image)
    man['exact_dup_of'] = -1
    first = {}
    for i, h in enumerate(man.sha256):
        if h in first:
            man.at[i, 'exact_dup_of'] = first[h]
        else:
            first[h] = i
    H = hamming_matrix(np.array([np.uint64(int(h, 16)) for h in man.phash]))
    near = (H <= NEAR_H) & ~np.eye(len(man), dtype=bool)
    parent = list(range(len(man)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    coh = man.cohort.to_numpy(dtype=object)
    for a, b in zip(*np.where(np.triu(near))):
        if coh[a] == coh[b]:
            parent[find(a)] = find(b)
    pid_first = {}
    for i, p in enumerate(man.patient_id):
        if p:
            if p in pid_first:
                parent[find(i)] = find(pid_first[p])
            else:
                pid_first[p] = i
    man['group'] = [f'G{find(i)}' for i in range(len(man))]
    man['n_near_dups_within'] = [int(near[i][coh == coh[i]].sum()) for i in range(len(man))]
    cross = near & (coh[:, None] != coh[None, :])
    man['n_near_dups_cross_cohort'] = cross.sum(1)
    label_conflict = man.groupby('group').label.transform(lambda s: s[s >= 0].nunique() > 1)
    man['group_label_conflict'] = label_conflict.astype(int)
    rep = {}
    for c, d in man.groupby('cohort'):
        rep[c] = dict(images=len(d), lesions=int((d.label >= 0).sum()), benign=int((d.label == 0).sum()), malignant=int((d.label == 1).sum()),
                      normal=int((d.label == -1).sum()), patients=int(d.patient_id.replace('', np.nan).nunique()),
                      groups=int(d.group.nunique()), exact_duplicates=int((d.exact_dup_of >= 0).sum()),
                      images_with_near_duplicate=int((d.n_near_dups_within > 0).sum()),
                      groups_with_conflicting_labels=int(d[d.group_label_conflict == 1].group.nunique()),
                      images_with_cross_cohort_near_duplicate=int((d.n_near_dups_cross_cohort > 0).sum()), masks_found=int(d.has_mask.sum()))
    rep['_params'] = dict(S=S, roi_margin=MARGIN, near_dup_hamming=NEAR_H)
    json.dump(rep, open(os.path.join(OUT, 'DEDUP_REPORT.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(OUT, 'images.npz'), roi=np.stack(roi), whole=np.stack(whole))
    man.to_csv(os.path.join(OUT, 'manifest.csv'), index=False)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
