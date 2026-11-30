"""Breast study analysis (PREREGISTRATION_v3_breast.md sections 6-8). Reads results/breast/b*/**/preds_*.npz.

Run ids: BR_<split>_<arm>_<encoder>[_whole]_s<seed>[__<variant>]
  split   cv1..cv5 (BUS-BRA official folds) | full (BUS-BRA -> 4 external cohorts) | lodo_<cohort>
  arm     FMA (FM-Adapt; variants LP, LPFT, WISE) | FT (full fine-tuning baseline) | ablNoDR | ablNoCal | ablHybrid
Outputs results/breast/tables/*.csv. Nothing is typed by hand.
"""
import os, re, sys, glob, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from stats_utils import delong, delong_ci, holm, corrected_resampled_ttest, youden_threshold, ece_mce

ROOT = os.path.join(HERE, '..')
RES = os.environ.get('BREAST_RESULTS', os.path.join(ROOT, 'results', 'breast'))
TAB = os.path.join(RES, 'tables'); os.makedirs(TAB, exist_ok=True)
MAN = pd.read_csv(os.path.join(ROOT, 'breast_bundle', 'manifest.csv'), keep_default_na=False).set_index('idx')
BOOT = int(os.environ.get('BOOT', 2000))
EXT = ['breast', 'whu', 'busi', 'uclm']
EXT_NAME = {'breast': 'BrEaST (Poland)', 'whu': 'BUSI-WHU (China)', 'busi': 'BUSI (Egypt)', 'uclm': 'BUS-UCLM (Spain)',
            'busi_dedup': 'BUSI, one image per near-duplicate group'}
PAT = re.compile(r'^BR_(?P<split>cv\d|full|lodo_[a-z]+)_(?P<arm>FMA|FT|ablNoDR|ablNoCal|ablHybrid)_(?P<enc>.+?)(?P<whole>_whole)?_s(?P<seed>\d+)(?:__(?P<var>LP|LPFT|WISE))?$')
PRIMARY = 'FMA:dinov3_vitl16:WISE'


def load():
    runs = {}
    for f in glob.glob(os.path.join(RES, 'b*', '**', 'preds_BR_*.npz'), recursive=True):
        rid = os.path.basename(f)[6:-4]
        m = PAT.match(rid)
        if not m:
            continue
        d = m.groupdict()
        system = f"{d['arm']}:{d['enc']}" + (f":{d['var']}" if d['var'] else '') + (':whole' if d['whole'] else '')
        runs[rid] = dict(file=f, split=d['split'], system=system, seed=int(d['seed']))
    return pd.DataFrame.from_dict(runs, orient='index')


def probs(f, key):
    z = np.load(f)
    lg = z[f'{key}_logits_tta'][:, 0]
    return z[f'{key}_idx'], z[f'{key}_y'].astype(int), 1 / (1 + np.exp(-lg)), lg


def seed_ensemble(R, system, split, key):
    rs = R[(R.system == system) & (R.split == split)]
    if not len(rs):
        return None
    out, ps, lgs = None, [], []
    for f in rs.file:
        z = np.load(f)
        if f'{key}_idx' not in z.files:
            return None
        idx, y, p, lg = probs(f, key)
        if out is None:
            out = (idx, y)
        assert (idx == out[0]).all()
        ps.append(p); lgs.append(lg)
    return out[0], out[1], np.mean(ps, 0), np.mean(lgs, 0), len(rs), ps


def dedup_mask(idx):
    g = MAN.loc[idx, 'group'].values
    _, first = np.unique(g, return_index=True)
    m = np.zeros(len(idx), bool); m[first] = True
    return m


def cluster_boot_diff(y, pa, pb, groups, B=BOOT, seed=0):
    rng = np.random.RandomState(seed); ug = np.unique(groups); inv = {g: np.where(groups == g)[0] for g in ug}
    d = []
    for _ in range(B):
        i = np.concatenate([inv[g] for g in rng.choice(ug, len(ug))])
        if len(np.unique(y[i])) < 2:
            continue
        d.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def external(R):
    rows, store = [], {}
    for system in sorted(R[R.split == 'full'].system.unique()):
        ev = seed_ensemble(R, system, 'full', 'val')
        thr = youden_threshold(ev[1], ev[2]) if ev else 0.5
        T = 1.0
        if ev:  # temperature on BUS-BRA validation only
            from scipy.optimize import minimize_scalar
            lg, yv = ev[3], ev[1]
            T = float(minimize_scalar(lambda t: np.mean(np.log1p(np.exp(-(2 * yv - 1) * lg / t))), bounds=(0.2, 10), method='bounded').x)
        for key in EXT + ['busi_dedup']:
            k = 'busi' if key == 'busi_dedup' else key
            e = seed_ensemble(R, system, 'full', k)
            if e is None:
                continue
            idx, y, p, lg, ns, per = e
            m = dedup_mask(idx) if key == 'busi_dedup' else np.ones(len(idx), bool)
            idx, y, p, lg, per = idx[m], y[m], p[m], lg[m], [q[m] for q in per]
            a, lo, hi = delong_ci(y, p); pred = (p >= thr).astype(int)
            pt = 1 / (1 + np.exp(-lg / T)); ece_raw = ece_mce(np.maximum(p, 1 - p), (p >= 0.5) == y)[0]; ece_t = ece_mce(np.maximum(pt, 1 - pt), (pt >= 0.5) == y)[0]
            seed_aucs = [roc_auc_score(y, q) for q in per]
            rows.append(dict(system=system, cohort=EXT_NAME[key], n=len(y), n_malignant=int(y.sum()), n_seeds=ns, auroc=a, ci_lo=lo, ci_hi=hi,
                             auroc_seed_mean=np.mean(seed_aucs), auroc_seed_sd=np.std(seed_aucs), threshold_from_busbra_val=thr,
                             sensitivity=float(pred[y == 1].mean()), specificity=float(1 - pred[y == 0].mean()), bacc=balanced_accuracy_score(y, pred),
                             brier=float(np.mean((p - y) ** 2)), ece=ece_raw, ece_temp_scaled=ece_t, temperature=T))
            store[(system, key)] = (idx, y, p)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(TAB, 'external_auroc.csv'), index=False)
    if len(df):
        piv = df.pivot_table(index='system', columns='cohort', values='auroc')
        piv['mean_4_external'] = df[df.cohort.isin([EXT_NAME[k] for k in EXT])].groupby('system').auroc.mean()
        piv.sort_values('mean_4_external', ascending=False).to_csv(os.path.join(TAB, 'external_auroc_pivot.csv'))
        print(piv.sort_values('mean_4_external', ascending=False).round(4).to_string())
    return df, store


def paired_tests(store, ref=PRIMARY):
    rows = []
    systems = sorted({s for s, _ in store})
    if ref not in systems:
        return pd.DataFrame()
    for comp in systems:
        if comp == ref:
            continue
        for key in EXT + ['busi_dedup']:
            if (ref, key) not in store or (comp, key) not in store:
                continue
            ia, y, pa = store[(ref, key)]; ib, yb, pb = store[(comp, key)]
            assert (ia == ib).all()
            t = delong(y, pa, pb); lo, hi = cluster_boot_diff(y, pa, pb, MAN.loc[ia, 'group'].values)
            rows.append(dict(reference=ref, comparator=comp, cohort=EXT_NAME[key], auroc_ref=t['auc_a'], auroc_comp=t['auc_b'],
                             diff=t['auc_a'] - t['auc_b'], cluster_boot_ci_lo=lo, cluster_boot_ci_hi=hi, delong_p=t['p']))
    df = pd.DataFrame(rows)
    if len(df):  # Holm within each comparator over the four external cohorts (primary family)
        df['p_holm_4cohorts'] = np.nan
        for c, g in df[df.cohort != EXT_NAME['busi_dedup']].groupby('comparator'):
            df.loc[g.index, 'p_holm_4cohorts'] = holm(g.delong_p.values)
    df.to_csv(os.path.join(TAB, 'external_paired_tests.csv'), index=False)
    return df


def internal_cv(R):
    rows, per = [], {}
    for system in sorted(R[R.split.str.startswith('cv')].system.unique()):
        rs = R[(R.system == system) & R.split.str.startswith('cv')]
        for seed, g in rs.groupby('seed'):
            if len(g) < 5:
                continue
            ys, ps = [], []
            for f, sp in zip(g.file, g.split):
                idx, y, p, _ = probs(f, 'test'); ys.append(y); ps.append(p)
                per[(system, seed, sp)] = roc_auc_score(y, p)
            rows.append(dict(system=system, seed=seed, pooled_oof_auroc=roc_auc_score(np.concatenate(ys), np.concatenate(ps))))
    df = pd.DataFrame(rows)
    if len(df):
        s = df.groupby('system').pooled_oof_auroc.agg(['mean', 'std', 'count']).sort_values('mean', ascending=False)
        s.to_csv(os.path.join(TAB, 'busbra_cv_auroc.csv')); print(s.round(4).to_string())
        if PRIMARY in s.index:
            tests = []
            for comp in s.index:
                if comp == PRIMARY:
                    continue
                d = [per[(PRIMARY, se, sp)] - per[(comp, se, sp)] for (sy, se, sp) in per if sy == PRIMARY and (comp, se, sp) in per]
                r = corrected_resampled_ttest(d, n_train=1499, n_test=375); r.update(comparator=comp, k=len(d),
                                                                                    noninferior_margin_m002=bool(np.mean(d) > -0.02) if d else None)
                tests.append(r)
            pd.DataFrame(tests).to_csv(os.path.join(TAB, 'busbra_cv_tests.csv'), index=False)
    return df


def lodo(R):
    rows = []
    for system in sorted(R[R.split.str.startswith('lodo_')].system.unique()):
        for sp in sorted(R[(R.system == system) & R.split.str.startswith('lodo_')].split.unique()):
            e = seed_ensemble(R, system, sp, 'test')
            if e is None:
                continue
            idx, y, p, _, ns, per = e; a, lo, hi = delong_ci(y, p)
            rows.append(dict(system=system, held_out=sp[5:], n=len(y), n_seeds=ns, auroc=a, ci_lo=lo, ci_hi=hi))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(TAB, 'lodo_auroc.csv'), index=False)
    return df


def lr_choice():
    rows = []
    for f in glob.glob(os.path.join(RES, 'b*', '**', 'summary_BR_lrgrid_*.json'), recursive=True):
        s = json.load(open(f)); m = re.match(r'BR_lrgrid_FT_(.+)_lr(.+)$', s['run_id'])
        rows.append(dict(encoder=m.group(1), lr=float(m.group(2)), val_auc=s.get('val_auc'), best_epoch=s.get('best_epoch')))
    df = pd.DataFrame(rows)
    if len(df):
        df.to_csv(os.path.join(TAB, 'lr_grid.csv'), index=False)
        best = df.sort_values('val_auc', ascending=False).groupby('encoder').head(1).set_index('encoder').lr.to_dict()
        json.dump(best, open(os.path.join(TAB, 'lr_choice.json'), 'w'), indent=1); print('lr choice', best)
    return df


def published_comparison(df):
    if not len(df):
        return
    rows = []
    for system in df.system.unique():
        d = df[df.system == system].set_index('cohort').auroc
        rows.append(dict(system=system, BUSI=d.get(EXT_NAME['busi']), BUS_UCLM=d.get(EXT_NAME['uclm']),
                         mean_4_external=d[[EXT_NAME[k] for k in EXT if EXT_NAME[k] in d.index]].mean()))
    rows.append(dict(system='Wang 2026 (Diagnostics 16:1537), best ViT ROI, trained on BUS-BRA', BUSI=0.905, BUS_UCLM=0.893, mean_4_external=np.nan))
    pd.DataFrame(rows).to_csv(os.path.join(TAB, 'vs_published.csv'), index=False)


if __name__ == '__main__':
    R = load(); print(len(R), 'prediction files')
    lr_choice()
    ext, store = external(R)
    paired_tests(store)
    internal_cv(R)
    lodo(R)
    published_comparison(ext)
