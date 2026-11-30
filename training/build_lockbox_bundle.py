"""Blinded lock-box bundle for GDPH&SYSUCC (PREREGISTRATION_v3_breast_AMENDMENT1.md section 4).

Source: Mo et al., IEEE TMI 2023 (HoVer-Trans), 2,405 images (886 benign / 1,519 malignant). The official OneDrive link is
dead (GitHub issue yuhaomo/HoVerTrans#7), so the files come from the Kaggle mirror muhardaf/sysucc-and-gdph (licence "unknown",
counts identical to the paper). Original file names contain the label, so:
  lockbox_bundle/   images.npz (whole = harmonised 256x256, same function as the 5 cohorts), manifest_blind.csv
                    (lb_id, site, sha256, phash, exact/near-duplicate groups, size) - NO labels, NO original names.
  lockbox_sealed/   SEALED_key.csv (lb_id -> original name, label, BI-RADS reader 1/2, fold) + SEALED_key.sha256.
The sealed key is read only by the final evaluation script after every model is frozen; it is never uploaded to Kaggle.
"""
import os, re, sys, glob, json, hashlib, io, zipfile
import numpy as np, pandas as pd, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from us_preprocess import to_gray, harmonise, phash64, hamming_matrix

RAW = os.path.join(os.environ.get('BREAST_RAW', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'Breast_US')), 'GDPH_SYSUCC_lockbox')
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT, SEALED = os.path.join(ROOT, 'lockbox_bundle'), os.path.join(ROOT, 'lockbox_sealed')
S, NEAR_H = 256, 6


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(SEALED, exist_ok=True)
    fs = sorted(glob.glob(os.path.join(RAW, 'extracted', '*', '*.png')))
    rng = np.random.RandomState(20261125); order = rng.permutation(len(fs))      # anonymous IDs in random order
    rows, key, whole = [], [], []
    for k, j in enumerate(order):
        f = fs[j]; raw = open(f, 'rb').read(); name = os.path.basename(f)
        bgr = cv2.imread(f); g = to_gray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)); wh = harmonise(g, S)
        lb = f'LB{k:04d}'
        rows.append(dict(idx=k, lb_id=lb, site=os.path.basename(os.path.dirname(f)), width=g.shape[1], height=g.shape[0],
                         sha256=hashlib.sha256(raw).hexdigest(), phash=f'{int(phash64(wh)):016x}'))
        key.append(dict(lb_id=lb, original_name=name, label=int(name.startswith('malignant'))))
        whole.append(wh)
    man = pd.DataFrame(rows)
    first = {}; man['exact_group'] = ''
    for i, h in enumerate(man.sha256):
        first.setdefault(h, f'E{i}'); man.at[i, 'exact_group'] = first[h]
    H = hamming_matrix(np.array([np.uint64(int(h, 16)) for h in man.phash])); np.fill_diagonal(H, 99)
    par = list(range(len(man)))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for a, b in zip(*np.where(np.triu(H <= NEAR_H))):
        par[find(a)] = find(b)
    for i, h in enumerate(man.sha256):                       # exact duplicates always share a group
        par[find(i)] = find(int(first[h][1:]))
    man['group'] = [f'G{find(i)}' for i in range(len(man))]
    man.to_csv(os.path.join(OUT, 'manifest_blind.csv'), index=False)
    np.savez_compressed(os.path.join(OUT, 'images.npz'), whole=np.stack(whole))
    # sealed key: labels + radiologist BI-RADS + the authors' folds (from BIRADS_FOLD.xlsx inside the zip)
    z = zipfile.ZipFile(os.path.join(RAW, 'sysucc-and-gdph.zip'))
    bx = pd.read_excel(io.BytesIO(z.read('BIRADS_FOLD.xlsx'))); bx['original_name'] = bx['ID'].astype(str) + '.png'
    K = pd.DataFrame(key).merge(bx.drop(columns=['ID']), on='original_name', how='left')
    K.to_csv(os.path.join(SEALED, 'SEALED_key.csv'), index=False)
    h = hashlib.sha256(open(os.path.join(SEALED, 'SEALED_key.csv'), 'rb').read()).hexdigest()
    open(os.path.join(SEALED, 'SEALED_key.sha256'), 'w').write(f'{h} *SEALED_key.csv\n')
    rep = dict(images=len(man), sites=man.site.value_counts().to_dict(), exact_duplicate_groups=int((man.exact_group.value_counts() > 1).sum()),
               images_in_exact_duplicate_groups=int(man.exact_group.duplicated(keep=False).sum()),
               images_with_near_duplicate=int((H <= NEAR_H).any(1).sum()), groups=int(man.group.nunique()),
               near_dup_hamming=NEAR_H, cross_cohort_check='0 byte-identical, 1 near-duplicate (H<=6, BUSI) vs the 5 development cohorts',
               sealed_key_sha256=h, source='Kaggle mirror muhardaf/sysucc-and-gdph of Mo et al. 2023 (official link dead)')
    json.dump(rep, open(os.path.join(OUT, 'LOCKBOX_REPORT.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
