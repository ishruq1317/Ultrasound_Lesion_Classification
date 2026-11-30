"""Encoder selection for the breast study (PREREGISTRATION_v3_breast.md section 5).
Frozen B7 features, ROI input, L2 logistic probe, BUS-BRA official patient-wise 5-fold CV (mean AUROC).
External cohorts are NOT read. Writes results/breast/feature_bank/screening.csv and SELECTION.json (frozen).
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
FB = os.environ.get('FEATURE_BANK', os.path.join(ROOT, 'results', 'breast', 'b7', 'feature_bank'))
OUT = os.path.join(ROOT, 'results', 'breast', 'feature_bank'); os.makedirs(OUT, exist_ok=True)
CNN = ['resnet50', 'efficientnetv2_s', 'convnext_tiny_in22k', 'convnextv2_tiny', 'dinov3_convnext_tiny', 'dinov3_convnext_base']
TRF = ['swin_tiny_in22k', 'dinov2_vits14_reg', 'dinov2_vitb14_reg', 'dinov3_vits16', 'dinov3_vitb16', 'dinov3_vitl16', 'eva02_small', 'siglip2_vitb16']
MARGIN = 0.005
man = pd.read_csv(os.path.join(ROOT, 'breast_bundle', 'manifest.csv'), keep_default_na=False)
dev = man[(man.cohort == 'BUSBRA') & (man.label >= 0)]
IDX, Y, FOLD = dev.idx.values, dev.label.values.astype(int), dev.fold.astype(float).astype(int).values


def feats(name, ver='roi'):
    f = os.path.join(FB, f'feat_{name}_{ver}.npy')
    return np.load(f).astype(np.float32) if os.path.exists(f) else None


def cv(X):
    s = []
    for k in sorted(set(FOLD)):
        tr, te = FOLD != k, FOLD == k
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000, class_weight='balanced')).fit(X[IDX][tr], Y[tr])
        s.append(roc_auc_score(Y[te], m.predict_proba(X[IDX][te])[:, 1]))
    return float(np.mean(s)), float(np.std(s)), s


if __name__ == '__main__':
    if os.path.exists(os.path.join(OUT, 'SELECTION.json')) and '--force' not in sys.argv:
        raise SystemExit('SELECTION.json already frozen; refusing to overwrite (pre-registration rule).')
    rows = []
    for n in [x for x in CNN + TRF if feats(x) is not None]:
        for ver in ('roi', 'whole'):
            m, sd, s = cv(feats(n, ver))
            rows.append(dict(encoder=n, family='CNN' if n in CNN else 'transformer', input=ver, cv_auroc=m, cv_sd=sd,
                             folds=' '.join(f'{v:.4f}' for v in s)))
    R = pd.DataFrame(rows)
    roi = R[R.input == 'roi'].sort_values('cv_auroc', ascending=False)
    bc, bt = roi[roi.family == 'CNN'].iloc[0].encoder, roi[roi.family == 'transformer'].iloc[0].encoder
    mh, sdh, sh = cv(np.hstack([feats(bc), feats(bt)]))
    R = pd.concat([R, pd.DataFrame([dict(encoder=f'{bc}+{bt}', family='hybrid', input='roi', cv_auroc=mh, cv_sd=sdh,
                                         folds=' '.join(f'{v:.4f}' for v in sh))])])
    R.sort_values(['input', 'cv_auroc'], ascending=[True, False]).to_csv(os.path.join(OUT, 'screening.csv'), index=False)
    best = roi.iloc[0]
    choice = f'{bc}+{bt}' if mh >= best.cv_auroc + MARGIN else best.encoder
    sel = dict(selected=choice, best_single=best.encoder, best_single_cv=best.cv_auroc, best_cnn=bc, best_transformer=bt,
               hybrid=f'{bc}+{bt}', hybrid_cv=mh, rule=f'hybrid only if >= best single + {MARGIN}',
               _note='Frozen by breast_probe_selection.py on BUS-BRA official 5-fold CV only (PREREGISTRATION_v3_breast.md section 5).')
    json.dump(sel, open(os.path.join(OUT, 'SELECTION.json'), 'w'), indent=1)
    print(R.sort_values(['input', 'cv_auroc'], ascending=[True, False]).round(4).to_string(index=False)); print('SELECTED:', choice)
