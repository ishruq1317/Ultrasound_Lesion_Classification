"""WP5 / B17: GDPH&SYSUCC in-domain 5-fold benchmarks (run only after the lock-box was frozen and unblinded; PLAN_WIN section 4).

Two protocols, from B17's XFT runs (members B, C, D, G fine-tuned inside the cohort from the all5 checkpoints of B14):
  lbcv   the authors' 5 folds (HoVer-Trans protocol, image-level: near-duplicate groups can straddle folds)
  lbgcv  group-aware 5 folds over near-duplicate groups (no group in two folds)
Per protocol and candidate (B, C, D, E, F, G; the system chosen by the LODO rule is flagged), as in indomain_eval.py:
  pooled out-of-fold AUROC with DeLong CI and 95 % cluster-bootstrap CI over near-duplicate groups,
  per-fold mean +- SD of AUROC / accuracy / sensitivity / specificity / F1 (HoVer-Trans reports mean +- SD over its 5 folds),
  thresholds chosen on each fold's validation rows (max accuracy; Youden), and the pooled AUROC on the primary subset
  (one image per byte-identical group, conflicting groups excluded) as in the lock-box analysis.
Labelled "in-domain, protocol-matched"; this is not the external result.
Writes results/breast/tables/lockbox_indomain_benchmarks.csv.
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, f1_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import system_lib as S
from geometry_auto import load as load_geo
from stats_utils import delong_ci
from indomain_eval import thresholds, fold_val_scores

N_DEV = 4521
COMPARATOR = 'HoVer-Trans (Mo 2023, IEEE TMI) authors\' 5-fold: AUC 0.924+-0.016, ACC 0.893+-0.021, SENS 0.926+-0.019, SPEC 0.836+-0.038, F1 0.916+-0.019'
ROOT = os.path.join(HERE, '..')


def main():
    _, geo_lb = load_geo()
    lb_ids = np.load(os.path.join(ROOT, 'lockbox_crops', 'lockbox_crops.npz'))['lb_id'].astype(str)
    geo = geo_lb.loc[lb_ids, S.GEO].set_axis(N_DEV + np.arange(len(lb_ids)))           # indexed like the bundle rows of B17
    lab = pd.read_csv(os.path.join(ROOT, 'lockbox_labels', 'lockbox_labels.csv'), dtype={'lb_id': str}).set_index('lb_id').loc[lb_ids]
    man = pd.read_csv(os.path.join(ROOT, 'lockbox_bundle', 'manifest_blind.csv')).set_index('lb_id').loc[lb_ids]
    grp, exact = man.group.to_numpy(), man.exact_group.to_numpy()
    conflict = pd.Series(lab.label.to_numpy()).groupby(exact).transform('nunique').to_numpy() > 1
    primary = (~conflict) & ~pd.Series(exact).duplicated().to_numpy()
    fs = json.load(open(os.path.join(S.RES, 'tables', 'FINAL_SYSTEM.json')))
    rows = []
    for proto in ('lbcv', 'lbgcv'):
        pooled = {}
        for i in range(5):
            sp = f'{proto}{i}'
            if S.member(sp, 'C', 'test', 'XFT') is None:
                print('missing', sp); continue
            M = S.member(sp, 'C', 'test', 'XFT')
            pos = M['idx'] - N_DEV
            assert (M['y'] == lab.label.to_numpy()[pos]).all(), f'{sp}: test labels do not match lockbox_labels.csv (row mapping broken)'
            idx, y, cand, info = S.candidates(sp, 'test', geo.loc[M['idx']], geo, 'XFT', members=('B', 'C', 'D'))
            sq = [m for m in ('B', 'C', 'D') if m in cand]
            for c, p in cand.items():
                th = thresholds(*fold_val_scores(sp, c, sq, geo))
                d = pooled.setdefault(c, dict(pos=[], y=[], p=[], h_you=[], h_acc=[], fold=[]))
                d['pos'].append(pos); d['y'].append(y); d['p'].append(p); d['h_you'].append(p >= th['youden']); d['h_acc'].append(p >= th['max_acc'])
                d['fold'].append(np.full(len(y), i))
        for c, d in pooled.items():
            pos, y, p, fold = (np.concatenate(d[k]) for k in ('pos', 'y', 'p', 'fold'))
            a, lo, hi = delong_ci(y, p); g = grp[pos]; ug = np.unique(g); rw = {x: np.where(g == x)[0] for x in ug}; r = np.random.RandomState(0); bs = []
            for _ in range(2000):
                j = np.concatenate([rw[x] for x in r.choice(ug, len(ug))])
                if len(np.unique(y[j])) > 1:
                    bs.append(roc_auc_score(y[j], p[j]))
            pm = primary[pos]
            row = dict(protocol=proto, candidate=c, selected_by_lodo_rule=(c == fs.get('selected')), folds=len(np.unique(fold)), n=len(y),
                       auroc_pooled=a, delong_lo=lo, delong_hi=hi, cluster_lo=np.percentile(bs, 2.5), cluster_hi=np.percentile(bs, 97.5),
                       auroc_pooled_primary_subset=roc_auc_score(y[pm], p[pm]), n_primary=int(pm.sum()))
            fa = [roc_auc_score(y[fold == f], p[fold == f]) for f in np.unique(fold)]
            row.update(auroc_fold_mean=np.mean(fa), auroc_fold_sd=np.std(fa, ddof=1) if len(fa) > 1 else np.nan)
            for tag in ('acc', 'you'):
                h = np.concatenate(d[f'h_{tag}']).astype(int)
                per = [dict(accuracy=(h[fold == f] == y[fold == f]).mean(), sensitivity=h[(fold == f) & (y == 1)].mean(),
                            specificity=1 - h[(fold == f) & (y == 0)].mean(), f1=f1_score(y[fold == f], h[fold == f])) for f in np.unique(fold)]
                for k in ('accuracy', 'sensitivity', 'specificity', 'f1'):
                    v = [q[k] for q in per]
                    row[f'{tag}_{k}_mean'] = np.mean(v); row[f'{tag}_{k}_sd'] = np.std(v, ddof=1) if len(v) > 1 else np.nan
            row['published_comparator'] = COMPARATOR; rows.append(row)
    out = pd.DataFrame(rows); out.to_csv(os.path.join(S.RES, 'tables', 'lockbox_indomain_benchmarks.csv'), index=False)
    pd.set_option('display.width', 250)
    cols = ['protocol', 'candidate', 'selected_by_lodo_rule', 'n', 'auroc_pooled', 'cluster_lo', 'cluster_hi', 'auroc_fold_mean', 'auroc_fold_sd',
            'auroc_pooled_primary_subset', 'acc_accuracy_mean', 'acc_sensitivity_mean', 'acc_specificity_mean', 'acc_f1_mean']
    print(out[cols].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
