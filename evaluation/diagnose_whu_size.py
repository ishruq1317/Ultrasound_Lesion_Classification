"""Post-hoc diagnostics behind PLAN_WIN.md (2026-11-26). CPU only; exploratory (uses labels of the five development cohorts).

Answers four questions and writes results/breast/tables/diag_*.csv|json:
 1. Is BUSI-WHU joined correctly? Each xlsx row carries gt_area / Image_area / centroid; they are recomputed from the mask and
    image files of that row (diag_whu_alignment.json).
 2. Does the lesion-normalised crop throw information away? AUROC of mask geometry alone per cohort (diag_geometry_auroc.csv)
    and the gain from a 4-feature stacker [model logit, log area fraction, log aspect, depth] fitted only on validation rows
    of the training cohorts (diag_geometry_stacker.csv).
 3. How hard is each cohort in-domain, and does site-wise normalisation or whole-image context help? Frozen DINOv3 ViT-L
    probes: in-domain group CV and leave-one-country-out (diag_frozen_probes.csv).
 4. Where do we stand under the published in-domain protocols without any fine-tuning? WHU 10-fold / BrEaST 5-fold group CV
    (diag_indomain_lower_bound.csv) and BUS-BRA official 5-fold accuracy / sensitivity / specificity / F1 (diag_busbra_cv.csv).
Geometry here comes from the radiologists' masks; the final system must use the automatic lesion finder's masks instead.
"""
import os, sys, glob, json, warnings
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); sys.path.insert(0, os.path.join(ROOT, 'training'))
import build_breast_bundle as B
RES = os.path.join(ROOT, 'results', 'breast'); TAB = os.path.join(RES, 'tables'); FB = os.path.join(RES, 'b7', 'feature_bank')
C5 = ['BUSBRA', 'BUSI', 'BrEaST', 'UCLM', 'WHU']; LOW = {'BUSBRA': 'busbra', 'BUSI': 'busi', 'BrEaST': 'breast', 'UCLM': 'uclm', 'WHU': 'whu'}
man = pd.read_csv(os.path.join(ROOT, 'breast_bundle', 'manifest.csv'), keep_default_na=False)
y, coh, grp = man.label.to_numpy(), man.cohort.to_numpy(), man.group.to_numpy(); L = y >= 0
LR = lambda C=0.05: LogisticRegression(C=C, max_iter=3000)


def whu_alignment():
    R = os.path.join(B.RAW, 'BUSI-WHU')
    m = pd.read_excel(os.path.join(R, 'Patient_infos_BUSI-WHU.xlsx'))
    m.columns = ['pid', 'y', 'img', 'scale', 'scale_cat', 'gt_area', 'img_area', 'gt_cm2', 'gt_frac', 'cx', 'cy', 'dmax', 'dmin']
    a, ia, col = [], [], []
    for r in m.itertuples():
        g = B.read(os.path.join(R, 'extracted', 'img', r.img)); mk = B.binmask(B.read(os.path.join(R, 'extracted', 'gt', r.img[:-4] + '_anno.bmp')))
        a.append(mk.sum()); ia.append(g.shape[0] * g.shape[1]); col.append(g.ndim)
    a, ia = np.array(a), np.array(ia)
    out = dict(rows=len(m), mask_area_equals_xlsx=int((np.abs(a / m.gt_area - 1) <= 0.05).sum()), image_area_equals_xlsx=int((np.abs(ia / m.img_area - 1) <= 0.02).sum()),
               grey_images=int((np.array(col) == 2).sum()), benign=int((m.y == 0).sum()), malignant=int((m.y == 1).sum()),
               patients=int(m.pid.nunique()), patients_with_both_labels=int((m.groupby('pid').y.nunique() > 1).sum()),
               auroc_lesion_area_cm2=float(roc_auc_score(m.y, m.gt_cm2)), auroc_pixels_per_cm=float(roc_auc_score(m.y, m.scale)),
               median_area_cm2=dict(benign=float(m.gt_cm2[m.y == 0].median()), malignant=float(m.gt_cm2[m.y == 1].median())))
    json.dump(out, open(os.path.join(TAB, 'diag_whu_alignment.json'), 'w'), indent=1); print(json.dumps(out, indent=1))


def geometry():
    with np.load(os.path.join(ROOT, 'seg_bundle', 'masks_whole.npz')) as Z: M = Z['mask']
    with np.load(os.path.join(ROOT, 'breast_bundle', 'images.npz')) as Z: W = Z['whole']
    F = np.zeros((len(man), 3), np.float32)
    for i in np.where(M.reshape(len(M), -1).any(1))[0]:
        ys, xs = np.where(M[i]); sy = np.where((W[i] > 0).any(1))[0]; h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
        F[i] = [np.log(M[i].sum() / (W[i] > 0).sum()), np.log(h / w), (ys.mean() - sy.min()) / (sy.max() - sy.min() + 1)]
    return F


def ens(pattern, key):
    lg, idx, yy = [], None, None
    for f in sorted(glob.glob(pattern)):
        z = np.load(f); idx, yy = z[f'{key}_idx'], z[f'{key}_y'].astype(int); lg.append(z[f'{key}_logits_tta'][:, 0])
    return idx, yy, np.mean(lg, 0)


def geometry_tables(G):
    names = ['log_area_fraction', 'log_aspect_h_over_w', 'depth_position']
    a = pd.DataFrame({c: {n: roc_auc_score(y[(coh == c) & L], G[(coh == c) & L, k]) for k, n in enumerate(names)} for c in C5})
    a.to_csv(os.path.join(TAB, 'diag_geometry_auroc.csv')); print(a.round(3).to_string())
    rows = []
    for enc in ['convnext_tiny', 'densenet121']:
        for held in ['breast', 'whu', 'busi', 'uclm', 'busbra']:
            pat = os.path.join(RES, 'b12c_s*', 'out', f'preds_BR_lodo_{held}_FT_{enc}_sq_s*.npz')
            ti, ty, tl = ens(pat, 'test'); V = [np.load(f) for f in sorted(glob.glob(pat))]
            Xv = np.concatenate([np.c_[z['val_logits_tta'][:, 0], G[z['val_idx']]] for z in V]); yv = np.concatenate([z['val_y'] for z in V]).astype(int)
            st = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xv, yv)
            rows.append(dict(system=f'LODO FT {enc} sq', held_out=held, n_seeds=len(V), model=roc_auc_score(ty, tl), model_plus_geometry=roc_auc_score(ty, st.predict_proba(np.c_[tl, G[ti]])[:, 1])))
    pat = os.path.join(RES, 'b10a', 'out', 'preds_BR_full_FT_dinov3_vitl16_s*.npz'); vi, vy, vl = ens(pat, 'val')
    st = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(np.c_[vl, G[vi]], vy)
    for k in ['breast', 'whu', 'busi', 'uclm']:
        ti, ty, tl = ens(pat, k); rows.append(dict(system='BUS-BRA-only FT dinov3_vitl16 roi', held_out=k, n_seeds=3, model=roc_auc_score(ty, tl), model_plus_geometry=roc_auc_score(ty, st.predict_proba(np.c_[tl, G[ti]])[:, 1])))
    d = pd.DataFrame(rows); d['gain'] = d.model_plus_geometry - d.model; d.to_csv(os.path.join(TAB, 'diag_geometry_stacker.csv'), index=False); print(d.round(3).to_string(index=False))


def frozen_probes(G):
    ld = lambda v: np.load(os.path.join(FB, f'feat_dinov3_vitl16_{v}.npy')).astype(np.float32)
    sets = {'roi': ld('roi'), 'whole': ld('whole')}; sets['roi+whole'] = np.c_[sets['roi'], sets['whole']]
    rows = []
    for name, X in sets.items():
        r = dict(protocol='in-domain 5-fold group CV', features=name, norm='per cohort')
        for c in C5:
            m = np.where((coh == c) & L)[0]; Xc = StandardScaler().fit_transform(X[m]); oof = np.zeros(len(m))
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(Xc, y[m], grp[m]): oof[te] = LR().fit(Xc[tr], y[m][tr]).decision_function(Xc[te])
            r[c] = roc_auc_score(y[m], oof)
        rows.append(r)
        for mode in ['global z-score', 'per-site z-score']:
            Xz = X.copy()
            if mode.startswith('global'): Xz = (Xz - Xz[L].mean(0)) / (Xz[L].std(0) + 1e-6)
            else:
                for c in C5: mm = (coh == c) & L; Xz[coh == c] = (Xz[coh == c] - Xz[mm].mean(0)) / (Xz[mm].std(0) + 1e-6)
            r = dict(protocol='leave-one-country-out', features=name, norm=mode)
            for c in C5: r[c] = roc_auc_score(y[L & (coh == c)], LR().fit(Xz[L & (coh != c)], y[L & (coh != c)]).decision_function(Xz[L & (coh == c)]))
            rows.append(r)
    d = pd.DataFrame(rows); d.to_csv(os.path.join(TAB, 'diag_frozen_probes.csv'), index=False); print(d.round(3).to_string(index=False))
    rows = []
    for c, K in [('WHU', 10), ('BrEaST', 5)]:
        m = np.where((coh == c) & L)[0]; Xs = StandardScaler().fit_transform(sets['roi+whole'][m]); oof = np.zeros(len(m))
        for tr, te in StratifiedGroupKFold(K, shuffle=True, random_state=0).split(Xs, y[m], grp[m]): oof[te] = LR().fit(Xs[tr], y[m][tr]).decision_function(Xs[te])
        r = np.random.RandomState(0); bs = [roc_auc_score(y[m][i], oof[i]) for i in (r.randint(0, len(m), len(m)) for _ in range(2000))]
        rows.append(dict(cohort=c, folds=K, features='frozen DINOv3 ViT-L roi+whole, no fine-tuning', auroc=roc_auc_score(y[m], oof), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
    d = pd.DataFrame(rows); d.to_csv(os.path.join(TAB, 'diag_indomain_lower_bound.csv'), index=False); print(d.round(3).to_string(index=False))


def busbra_cv():
    rows = []
    for tag, encs in [('FT convnext_tiny, 3 seeds', ['convnext_tiny']), ('5 fine-tuned models averaged', ['convnext_tiny', 'densenet121', 'resnet50', 'efficientnetv2_s', 'swin_tiny'])]:
        Y, S, H = [], [], []
        for k in range(1, 6):
            ps, vs = [], []
            for e in encs:
                for f in glob.glob(os.path.join(RES, 'b10a', 'out', f'preds_BR_cv{k}_FT_{e}_s*.npz')):
                    z = np.load(f); ps.append(z['test_logits_tta'][:, 0]); vs.append(z['val_logits_tta'][:, 0]); yt, yv = z['test_y'].astype(int), z['val_y'].astype(int)
            p, v = np.mean(ps, 0), np.mean(vs, 0); ths = np.unique(v)
            t = ths[int(np.argmax([(v >= t)[yv == 1].mean() + (v < t)[yv == 0].mean() for t in ths]))]          # Youden on the validation fold
            Y.append(yt); S.append(p); H.append(p >= t)
        Y, S, H = np.concatenate(Y), np.concatenate(S), np.concatenate(H).astype(int)
        rows.append(dict(system=tag, threshold='Youden on validation fold', auroc=roc_auc_score(Y, S), accuracy=(H == Y).mean(), sensitivity=H[Y == 1].mean(), specificity=1 - H[Y == 0].mean(), f1=f1_score(Y, H)))
    d = pd.DataFrame(rows); d.to_csv(os.path.join(TAB, 'diag_busbra_cv.csv'), index=False); print(d.round(3).to_string(index=False))


if __name__ == '__main__':
    whu_alignment(); G = geometry(); geometry_tables(G); frozen_probes(G); busbra_cv()
