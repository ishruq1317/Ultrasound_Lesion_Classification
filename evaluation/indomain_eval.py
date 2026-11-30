"""Protocol-matched in-domain benchmarks (PREREGISTRATION_v3_breast_AMENDMENT2.md section 3), from the B15 (arm XFT) predictions.

Per cohort, the candidates of section 2 are rebuilt in every fold from the XFT members (F's stacker fitted on that fold's validation
rows), the test folds are pooled, and the following are reported for every candidate, with the one selected by the LODO rule
(FINAL_SYSTEM.json) flagged:
  pooled out-of-fold AUROC, DeLong CI and 95 % cluster-bootstrap CI over `group`;
  accuracy / sensitivity / specificity / F1 at two thresholds chosen on each fold's validation rows (max accuracy, Youden).
Folds are whatever the B15 run used (the saved idx): fold assignment by StratifiedGroupKFold can differ between sklearn versions.
Writes results/breast/tables/indomain_benchmarks.csv.
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, f1_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import system_lib as S
from geometry_auto import load as load_geo
from stats_utils import delong_ci

FOLDS = {'whu': [f'indom_whu_k10_f{i}' for i in range(10)], 'breast': [f'indom_breast_k5_f{i}' for i in range(5)],
         'busi': [f'indom_busi_k5_f{i}' for i in range(5)], 'uclm': [f'indom_uclm_k5_f{i}' for i in range(5)], 'busbra': [f'cv{k}' for k in range(1, 6)]}
COMPARATOR = {'whu': 'Antu 2026 AUC 0.828-0.834 (10-fold patient-grouped); Al Shafi 2026 preprint AUC 0.949 (one split, 143 test images)',
              'breast': 'Al-Tam 2026 AUC 0.881 (80/20 within dataset)', 'busbra': 'Motta 2026 acc 88.38 / sens 82.90 / spec 91.00 / F1 82.18 (split not stated)',
              'busi': 'Chakir preprint AUROC 0.887 (group-aware nested CV); leaky image-level papers up to 0.977', 'uclm': 'no in-domain benchmark published'}


def thresholds(yv, pv):
    f, t, th = roc_curve(yv, pv); you = th[int(np.argmax(t - f))]
    cand = np.unique(pv); acc = [((pv >= c) == yv).mean() for c in cand]
    return dict(youden=float(you), max_acc=float(cand[int(np.argmax(acc))]))


def fold_val_scores(split, c, sq, geo_dev):
    """Validation (y, score) of candidate c in one fold (seed 42 runs)."""
    V = {m: S.val_rows(split, m, 'XFT') for m in sq + ['G']}
    s = sorted(set.intersection(*[set(v) for v in V.values() if v]))[0]
    idx, y = V[sq[0]][s][0], V[sq[0]][s][1]
    if c in sq + ['G']:
        return y, S.sig(V[c][s][2])
    if c == 'E':
        return y, np.mean([S.sig(V[m][s][2]) for m in sq], 0)
    st, _ = S.fit_stacker(split, sq, geo_dev, 'XFT')
    X = np.c_[np.mean([V[m][s][2] for m in sq], 0), V['G'][s][2], geo_dev.loc[idx, S.GEO].to_numpy()]
    return y, st.predict_proba(np.where(np.isnan(X), st.nan_fill_, X))[:, 1]


def main():
    geo_dev, _ = load_geo(); man = pd.read_csv(os.path.join(S.ROOT, 'breast_bundle', 'manifest.csv'), keep_default_na=False)
    fs = json.load(open(os.path.join(S.RES, 'tables', 'FINAL_SYSTEM.json')))
    rows = []
    for coh, splits in FOLDS.items():
        pooled = {}
        for sp in splits:
            M = S.member(sp, 'C', 'test', 'XFT')
            if M is None:
                continue
            idx, y, cand, info = S.candidates(sp, 'test', geo_dev.loc[M['idx'], S.GEO], geo_dev, 'XFT', members=('B', 'C', 'D'))
            sq = [m for m in ('B', 'C', 'D') if m in cand]
            for c, p in cand.items():
                yv, pv = fold_val_scores(sp, c, sq, geo_dev); th = thresholds(yv, pv)
                d = pooled.setdefault(c, dict(idx=[], y=[], p=[], h_you=[], h_acc=[], folds=0))
                d['idx'].append(idx); d['y'].append(y); d['p'].append(p); d['h_you'].append(p >= th['youden']); d['h_acc'].append(p >= th['max_acc']); d['folds'] += 1
        for c, d in pooled.items():
            idx, y, p = np.concatenate(d['idx']), np.concatenate(d['y']), np.concatenate(d['p'])
            a, lo, hi = delong_ci(y, p); g = man.group.to_numpy()[idx]; r = np.random.RandomState(0); ug = np.unique(g); rw = {x: np.where(g == x)[0] for x in ug}; bs = []
            for _ in range(2000):
                i = np.concatenate([rw[x] for x in r.choice(ug, len(ug))])
                if len(np.unique(y[i])) > 1:
                    bs.append(roc_auc_score(y[i], p[i]))
            row = dict(cohort=coh, candidate=c, selected_by_lodo_rule=(c == fs.get('selected')), folds=d['folds'], n=len(y), auroc=a, delong_lo=lo, delong_hi=hi,
                       cluster_lo=np.percentile(bs, 2.5), cluster_hi=np.percentile(bs, 97.5))
            for tag in ('acc', 'you'):
                h = np.concatenate(d[f'h_{tag}']).astype(int)
                row.update({f'{tag}_accuracy': (h == y).mean(), f'{tag}_sensitivity': h[y == 1].mean(), f'{tag}_specificity': 1 - h[y == 0].mean(), f'{tag}_f1': f1_score(y, h)})
            row['published_comparator'] = COMPARATOR[coh]; rows.append(row)
    out = pd.DataFrame(rows); out.to_csv(os.path.join(S.RES, 'tables', 'indomain_benchmarks.csv'), index=False)
    pd.set_option('display.width', 250)
    print(out.drop(columns='published_comparator').round(3).to_string(index=False))


if __name__ == '__main__':
    main()
