"""Thesis tables: baseline models vs our final system F, and the component ablation of F (POST-HOC, computed after unblinding).

Baseline comparison (all numbers read from existing results, nothing retrained):
  1a external lock-box (GDPH&SYSUCC, primary set)   <- results/breast/lockbox/LOCKBOX_RESULTS.json
  1b leave-one-country-out (5 countries)             <- tables/final_lodo.csv
  1c in-domain, per dataset                           <- tables/indomain_benchmarks.csv, tables/lockbox_indomain_benchmarks.csv
  1d single-source screening (train BUS-BRA, test 4) <- tables/external_auroc_pivot.csv (F was not run under this protocol)
Ablation of F: one component removed at a time, with F's own recipe (same members, seeds, validation rows, stacker):
  LODO: every country, stacker refitted on that split's validation rows. Lock-box: all5 runs, stacker on all5 validation rows,
  primary set rebuilt from lockbox_labels.csv + manifest_blind.csv (no read of the sealed key); must reproduce the frozen F.
Writes tables/baseline_*.csv, tables/ablation_*.csv and tables/BASELINES_AND_ABLATIONS.md.
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import system_lib as S
from geometry_auto import load as load_geo
from stats_utils import delong, delong_ci
from lockbox_eval import cluster_boot, N_DEV

T = os.path.join(S.RES, 'tables')
HELDS = ['busbra', 'breast', 'whu', 'busi', 'uclm']
CNAME = {'busbra': 'BUS-BRA (Brazil)', 'breast': 'BrEaST (Poland)', 'whu': 'BUSI-WHU (China)', 'busi': 'BUSI (Egypt)', 'uclm': 'BUS-UCLM (Spain)'}
NAME = {'A': 'FM-Adapt v2: DINOv3 ViT-L/16, LP-FT, lesion crop', 'W': 'FM-Adapt v3.0: DINOv3 ViT-L/16, LP-FT + WiSE-FT, lesion crop',
        'B': 'DINOv3 ViT-L/16, full fine-tuning, lesion crop', 'C': 'ConvNeXt-T, full fine-tuning, lesion crop',
        'D': 'DenseNet-121, full fine-tuning, lesion crop', 'G': 'ConvNeXt-T, full fine-tuning, whole image',
        'E': 'Mean of the lesion-crop models', 'F': 'OURS (F): stacked lesion-crop ensemble + whole image + lesion geometry'}


# ---------------------------------------------------------------- generalised F stacker (feature subsets)
def fit(split, sq, feats, geo_dev, seeds):
    V = {m: S.val_rows(split, m) for m in sq + ['G']}
    X, Y = [], []
    for s in seeds:
        idx, y = V['G'][s][0], V['G'][s][1]
        cols = []
        if 'sq' in feats:
            for m in sq:
                assert np.array_equal(V[m][s][0], idx)
            cols.append(np.mean([V[m][s][2] for m in sq], 0)[:, None])
        if 'G' in feats:
            cols.append(V['G'][s][2][:, None])
        if 'geo' in feats:
            cols.append(geo_dev.loc[idx, S.GEO].to_numpy())
        X.append(np.hstack(cols)); Y.append(y)
    X, Y = np.concatenate(X), np.concatenate(Y)
    med = np.nanmedian(X, 0)
    st = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(np.where(np.isnan(X), med, X), Y)
    return st, med


def apply(st, med, M, sq, feats, geo):
    cols = []
    if 'sq' in feats:
        cols.append(np.mean([M[m]['logit'] for m in sq], 0)[:, None])
    if 'G' in feats:
        cols.append(M['G']['logit'][:, None])
    if 'geo' in feats:
        cols.append(geo)
    X = np.hstack(cols); return st.predict_proba(np.where(np.isnan(X), med, X))[:, 1]


def variants(full_sq):
    """(label, kind, sq members, features). kind 'stack' = logistic stacker; 'mean' = equal-weight mean probability."""
    v = [('F (full)', 'stack', full_sq, ('sq', 'G', 'geo')),
         ('F - lesion geometry', 'stack', full_sq, ('sq', 'G')),
         ('F - whole-image model G', 'stack', full_sq, ('sq', 'geo')),
         ('F - lesion-crop models', 'stack', full_sq, ('G', 'geo')),
         ('F - stacker (equal-weight mean of crop models + G)', 'mean', full_sq + ['G'], ()),
         ('E = F - G - geometry - stacker (mean of crop models)', 'mean', full_sq, ())]
    for m in full_sq:
        rest = [x for x in full_sq if x != m]
        v.append((f'F - member {m} ({NAME[m].split(",")[0]})', 'stack', rest, ('sq', 'G', 'geo')))
    return v


def scores(split, key, M, full_sq, geo_dev, geo_rows, seeds):
    out = {}
    for lab, kind, sq, feats in variants(full_sq):
        if kind == 'mean':
            out[lab] = np.mean([M[m]['prob'] for m in sq], 0)
        else:
            st, med = fit(split, sq, feats, geo_dev, seeds); out[lab] = apply(st, med, M, sq, feats, geo_rows)
    return out


# ---------------------------------------------------------------- ablation: LODO
def ablation_lodo(geo_dev):
    rows, ref = [], pd.read_csv(os.path.join(T, 'final_lodo.csv'))
    for h in HELDS:
        sp = f'lodo_{h}'; full_sq = ['B', 'C', 'D']
        M = {m: S.member(sp, m, 'test') for m in full_sq + ['G']}
        idx, y = M['C']['idx'], M['C']['y']
        _, seeds = S.fit_stacker(sp, full_sq, geo_dev)
        sc = scores(sp, 'test', M, full_sq, geo_dev, geo_dev.loc[idx, S.GEO].to_numpy(), seeds)
        fref = ref[(ref.held_out == h) & (ref.candidate == 'F')].auroc.item()
        assert abs(roc_auc_score(y, sc['F (full)']) - fref) < 1e-9, (h, roc_auc_score(y, sc['F (full)']), fref)
        for lab, p in sc.items():
            t = delong(y, p, sc['F (full)'])
            rows.append(dict(variant=lab, held_out=h, n=len(y), auroc=t['auc_a'], diff_vs_F=t['auc_a'] - t['auc_b'], delong_p=t['p'] if lab != 'F (full)' else np.nan))
    d = pd.DataFrame(rows); d.to_csv(os.path.join(T, 'ablation_lodo_long.csv'), index=False)
    w = d.pivot(index='variant', columns='held_out', values='auroc')[HELDS]
    w['mean'] = w.mean(1); w['diff_vs_F'] = w['mean'] - w.loc['F (full)', 'mean']
    w['countries_below_F'] = d[d.diff_vs_F < 0].groupby('variant').size().reindex(w.index).fillna(0).astype(int)
    w['countries_sig_below_F_p<0.05'] = d[(d.diff_vs_F < 0) & (d.delong_p < 0.05)].groupby('variant').size().reindex(w.index).fillna(0).astype(int)
    order = [v[0] for v in variants(['B', 'C', 'D'])]
    return w.loc[order]


# ---------------------------------------------------------------- ablation: lock-box (post-hoc)
def lockbox_primary_frame():
    lb_ids = np.load(os.path.join(S.ROOT, 'lockbox_crops', 'lockbox_crops.npz'))['lb_id'].astype(str)
    lab = pd.read_csv(os.path.join(S.ROOT, 'lockbox_labels', 'lockbox_labels.csv'))
    man = pd.read_csv(os.path.join(S.ROOT, 'lockbox_bundle', 'manifest_blind.csv'))[['lb_id', 'site', 'exact_group']]
    return lb_ids, lab.merge(man, on='lb_id')


def ablation_lockbox(geo_dev, geo_lb):
    lb_ids, meta = lockbox_primary_frame()
    full_sq = ['A', 'B', 'C', 'D']                                   # the frozen F used every available sq member (Amendment 2 s2)
    M = {m: S.member('all5', m, 'lockbox') for m in full_sq + ['G']}
    ids = lb_ids[M['B']['idx'] - N_DEV]
    _, seeds = S.fit_stacker('all5', full_sq, geo_dev)
    sc = scores('all5', 'lockbox', M, full_sq, geo_dev, geo_lb.loc[ids, S.GEO].to_numpy(), seeds)
    sc['F - member A = LODO member set (B, C, D)'] = sc.pop('F - member A (FM-Adapt v2: DINOv3 ViT-L/16)')
    d = pd.DataFrame({'lb_id': ids, **{k: v for k, v in sc.items()}}).merge(meta, on='lb_id')
    frozen = pd.read_csv(os.path.join(S.RES, 'lockbox', 'PREDICTIONS_FROZEN.csv'))
    chk = d[['lb_id', 'F (full)']].merge(frozen[['lb_id', 'prob_F']], on='lb_id')
    assert np.abs(chk['F (full)'] - chk.prob_F).max() < 2e-6, 'F not reproduced'
    conflict = d.groupby('exact_group').label.transform('nunique') > 1
    p = d[~conflict].drop_duplicates('exact_group', keep='first')
    y, g = p.label.to_numpy().astype(int), p.group.to_numpy()
    ps = {k: p[k].to_numpy() for k in sc}
    bs = cluster_boot(y, ps, g)
    rows = []
    for k in sc:
        a, lo, hi = delong_ci(y, ps[k]); t = delong(y, ps[k], ps['F (full)'])
        dd = bs[k] - bs['F (full)']
        rows.append(dict(variant=k, n=len(y), auroc=a, ci_lo=np.percentile(bs[k], 2.5), ci_hi=np.percentile(bs[k], 97.5),
                         diff_vs_F=a - t['auc_b'], diff_ci_lo=np.percentile(dd, 2.5) if k != 'F (full)' else np.nan,
                         diff_ci_hi=np.percentile(dd, 97.5) if k != 'F (full)' else np.nan, delong_p=t['p'] if k != 'F (full)' else np.nan))
    r = pd.DataFrame(rows)
    assert len(y) == 2301 and abs(r.loc[r.variant == 'F (full)', 'auroc'].item() - 0.9104096600348475) < 1e-9
    return r


# ---------------------------------------------------------------- baseline tables
def baseline_lockbox():
    R = json.load(open(os.path.join(S.RES, 'lockbox', 'LOCKBOX_RESULTS.json')))['primary']
    rows = []
    for c in ['A', 'W', 'B', 'C', 'D', 'G', 'E', 'F']:
        m = R['models'][c]; v = R['final_vs_each'].get(c)
        rows.append(dict(model=c, description=NAME[c], auroc=m['auroc'], ci_lo=m['cluster_boot_ci'][0], ci_hi=m['cluster_boot_ci'][1],
                         accuracy=m['accuracy'], sensitivity=m['sensitivity'], specificity=m['specificity'],
                         F_minus_model=None if v is None else v['auc_a'] - v['auc_b'], delong_p=None if v is None else v['p']))
    for r, x in R['radiologists'].items():
        rows.append(dict(model=r, description='Radiologist, BI-RADS (>= 4a = malignant)', auroc=x['auroc_ordinal'],
                         sensitivity=x['sensitivity_at_4a'], specificity=x['specificity_at_4a']))
    return pd.DataFrame(rows)


def baseline_lodo():
    d = pd.read_csv(os.path.join(T, 'final_lodo.csv'))
    w = d.pivot(index='candidate', columns='held_out', values='auroc')[HELDS]; w['mean'] = w.mean(1)
    w = w.loc[['B', 'C', 'D', 'G', 'E', 'F']]; w.insert(0, 'description', [NAME[c] for c in w.index])
    l = pd.read_csv(os.path.join(T, 'lodo_auroc.csv'))  # B9a: FM-Adapt trained on the v3.0 ROI crop (analyze_breast.lodo)
    for k, v, desc in (('A-roi', 'LPFT', 'FM-Adapt LP-FT, DINOv3 ViT-L/16, v3.0 ROI crop (B9a)'),
                       ('W-roi', 'WISE', 'FM-Adapt v3.0: LP-FT + WiSE-FT, DINOv3 ViT-L/16, v3.0 ROI crop (B9a)')):
        r = l[l.system == f'FMA:dinov3_vitl16:{v}'].set_index('held_out').auroc[HELDS]
        w.loc[k] = [desc] + list(r) + [r.mean()]
    return w.loc[['B', 'C', 'D', 'G', 'A-roi', 'W-roi', 'E', 'F']]


def baseline_indomain():
    a = pd.read_csv(os.path.join(T, 'indomain_benchmarks.csv'))
    w = a.pivot(index='candidate', columns='cohort', values='auroc')[HELDS]
    b = pd.read_csv(os.path.join(T, 'lockbox_indomain_benchmarks.csv'))
    w['gdph_authors_folds'] = b[b.protocol == 'lbcv'].set_index('candidate').auroc_pooled
    w['gdph_grouped_folds'] = b[b.protocol == 'lbgcv'].set_index('candidate').auroc_pooled
    w['mean'] = w[HELDS + ['gdph_grouped_folds']].mean(1)
    w = w.loc[['B', 'C', 'D', 'G', 'E', 'F']]; w.insert(0, 'description', [NAME[c] for c in w.index]); return w


def md_table(head, rows):
    return '\n'.join(['| ' + ' | '.join(head) + ' |', '|' + '|'.join(['---'] * len(head)) + '|'] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows])


def f3(x, bold=False):
    s = '–' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.3f}'
    return f'**{s}**' if bold and s != '–' else s


def pfmt(p):
    return '–' if p is None or np.isnan(p) else ('< 0.001' if p < 0.001 else f'{p:.3f}')


def write_md(b1, b2, b3, b4, a1, a2):
    L = ['# Baseline comparison and ablation study (breast ultrasound, benign vs malignant)', '',
         'Generated by `local_analysis/thesis_tables.py` from existing result files; nothing was retrained for these tables.',
         'AUROC is the primary metric. Bold = best in the column. "Lesion crop" = square window around the lesion box; "whole image" = full frame.', '']
    # 1a
    L += ['## Table 1a. Baselines vs ours on the external lock-box (GDPH&SYSUCC, China)', '',
          'Never used for training or model selection; predictions frozen (SHA-256 ff4b591f…) before the labels were opened once.',
          'Primary set: 2,301 images (1,450 malignant). Lesion boxes from our automatic lesion finder (no human input).',
          '95 % CI: cluster bootstrap over near-duplicate groups. Threshold: Youden point fixed on development validation rows.',
          'p: paired DeLong test, F vs that model.', '']
    best = b1[b1.model.isin(list('AWBCDGEF'))].auroc.max(); rows = []
    for _, r in b1.iterrows():
        if r.model in NAME:
            ci = f'{f3(r.auroc, r.auroc == best)} ({r.ci_lo:.3f}–{r.ci_hi:.3f})'
            rows.append([f'**{NAME[r.model]}**' if r.model == 'F' else f'{r.model}: {NAME[r.model]}', ci, f3(r.accuracy), f3(r.sensitivity), f3(r.specificity),
                         '–' if pd.isna(r.F_minus_model) else f'{r.F_minus_model:+.3f}', pfmt(r.delong_p if not pd.isna(r.delong_p) else np.nan)])
        else:
            rows.append([f'{r.model.replace("BIRADS-", "Radiologist ")} (BI-RADS ≥ 4a)', f3(r.auroc), '–', f3(r.sensitivity), f3(r.specificity), '–', '–'])
    L += [md_table(['Model', 'AUROC (95 % CI)', 'Accuracy', 'Sensitivity', 'Specificity', 'Δ AUROC (F − model)', 'p'], rows), '']
    # 1b
    L += ['## Table 1b. Baselines vs ours, leave-one-country-out (train on 4 countries, test on the 5th)', '',
          'Radiologist lesion boxes. Each model = mean of 3 seeds. This is the protocol on which F was selected (registered rule: best mean).',
          'A-roi / W-roi: the registered leave-one-cohort-out runs of FM-Adapt (B9a), on the v3.0 ROI crop instead of the square crop; same test images.', '']
    cols = HELDS + ['mean']; mx = b2[cols].max(); rows = []
    for c, r in b2.iterrows():
        rows.append([f'**{r.description}**' if c == 'F' else f'{c}: {r.description}'] + [f3(r[k], r[k] == mx[k]) for k in cols])
    L += [md_table(['Model'] + [CNAME[h] for h in HELDS] + ['Mean'], rows), '']
    # 1c
    L += ['## Table 1c. Baselines vs ours, in-domain (trained and tested inside each dataset, grouped k-fold)', '',
          'Each member fine-tuned inside the dataset from its leave-that-dataset-out checkpoint; pooled out-of-fold AUROC.',
          'Lesion boxes: radiologist boxes for the 5 development datasets, automatic boxes for GDPH&SYSUCC.',
          'GDPH&SYSUCC: authors\' 5 folds (as HoVer-Trans) and our near-duplicate-grouped 5 folds. Mean = 5 development datasets + GDPH grouped.', '']
    cols = HELDS + ['gdph_authors_folds', 'gdph_grouped_folds', 'mean']; mx = b3[cols].max(); rows = []
    for c, r in b3.iterrows():
        rows.append([f'**{r.description}**' if c == 'F' else f'{c}: {r.description}'] + [f3(r[k], r[k] == mx[k]) for k in cols])
    L += [md_table(['Model'] + [CNAME[h] for h in HELDS] + ['GDPH&SYSUCC authors\' folds', 'GDPH&SYSUCC grouped folds', 'Mean'], rows), '']
    # 1d
    L += ['## Table 1d. Stage-1 baseline screening (train on BUS-BRA only, test on 4 external datasets)', '',
          'All 8 fine-tuned architectures and the FM-Adapt variants, 5 seeds. This screen chose the members of F',
          '(ConvNeXt-T and DenseNet-121 by the registered BUS-BRA cross-validation rule, plus DINOv3 ViT-L). F itself was not run',
          'under this single-source protocol, so it has no row here; compare F with these architectures through Tables 1a–1c.', '']
    ext = ['BUS-UCLM (Spain)', 'BUSI (Egypt)', 'BUSI-WHU (China)', 'BrEaST (Poland)', 'mean_4_external']
    ft = b4[b4.system.str.startswith('FT:')].sort_values('mean_4_external', ascending=False); mx = ft[ext].max(); rows = []
    for _, r in ft.iterrows():
        rows.append([r.system.replace('FT:', '') + ', full fine-tuning, ROI'] + [f3(r[k], r[k] == mx[k]) for k in ext])
    L += [md_table(['Model', 'BUS-UCLM', 'BUSI', 'BUSI-WHU', 'BrEaST', 'Mean (4)'], rows), '']
    # 1e
    cv = pd.read_csv(os.path.join(T, 'busbra_cv_auroc.csv'))
    cv = cv[cv.system.str.startswith('FT:') | cv.system.isin(['FMA:dinov3_vitl16:LPFT', 'FMA:dinov3_vitl16:WISE'])]
    L += ['## Table 1e. All baselines vs ours on BUS-BRA, the same official 5 folds (cv1–cv5)', '',
          'Baselines: trained on BUS-BRA only, ROI input, pooled out-of-fold AUROC, mean ± SD over seeds (B10a/B10b).',
          'Ours / E: in-domain runs (Table 1c), seed 42; their members start from checkpoints trained on the other 4 countries,',
          'so they use more training data. That is part of the system design, but say it when comparing.', '']
    rows = [[r.system.replace('FT:', '').replace('FMA:dinov3_vitl16:LPFT', 'FM-Adapt LP-FT without WiSE (v3.0 runs), DINOv3 ViT-L').replace('FMA:dinov3_vitl16:WISE', 'FM-Adapt v3.0 (LP-FT + WiSE), DINOv3 ViT-L')
             + (', full fine-tuning' if r.system.startswith('FT:') else ''), f'{r["mean"]:.3f} ± {r["std"]:.3f}', int(r['count'])] for _, r in cv.iterrows()]
    rows += [[f'E: {NAME["E"]}', f3(b3.loc['E', 'busbra']), 1], [f'**{NAME["F"]}**', f3(b3.loc['F', 'busbra'], True), 1]]
    L += [md_table(['Model', 'AUROC', 'Seeds'], rows), '']
    # 2a
    L += ['## Table 2a. Ablation of our system F: remove one component at a time (POST-HOC)', '',
          'Same members, seeds, validation rows and logistic stacker as F; only the listed component is removed.',
          'Computed after the lock-box was unblinded, so these are explanatory analyses, not confirmatory tests.',
          'LODO members: B, C, D (+ G). Lock-box members: A, B, C, D (+ G), as frozen (Amendment 2 §2: "A, if available").',
          'p (LODO): number of countries where the variant is significantly below F (DeLong p < 0.05). Lock-box Δ CI: cluster bootstrap.', '']
    a2i = a2.set_index('variant'); rows = []
    for v, r in a1.iterrows():
        k = v if v in a2i.index else None
        lb = a2i.loc[k] if k else None
        rows.append([f'**{v}**' if v == 'F (full)' else v, f3(r['mean']), f'{r.diff_vs_F:+.4f}' if v != 'F (full)' else '–',
                     f"{int(r['countries_sig_below_F_p<0.05'])} / 5" if v != 'F (full)' else '–',
                     f3(lb.auroc) if lb is not None else '–',
                     (f'{lb.diff_vs_F:+.4f} ({lb.diff_ci_lo:+.4f} to {lb.diff_ci_hi:+.4f})' if v != 'F (full)' else '–') if lb is not None else '–',
                     pfmt(lb.delong_p) if lb is not None else '–'])
    r = a2i.loc['F - member A = LODO member set (B, C, D)']
    rows.append(['F - member A (lock-box only; = the LODO member set)', '–', '–', '–', f3(r.auroc), f'{r.diff_vs_F:+.4f} ({r.diff_ci_lo:+.4f} to {r.diff_ci_hi:+.4f})', pfmt(r.delong_p)])
    L += [md_table(['Variant', 'LODO mean AUROC', 'Δ vs F', 'Countries significantly worse', 'Lock-box AUROC', 'Δ vs F (95 % CI)', 'p'], rows), '']
    L += ['Per-country LODO AUROC of every variant: `ablation_lodo.csv`.', '']
    # 2b
    L += ['## Table 2b. Ablation of the training strategy (Stage-1 screen, mean AUROC over 4 external datasets)', '',
          'LP = linear probe; LP-FT = linear probe then fine-tuning (FM-Adapt); WiSE = LP-FT + weight-space ensembling (v3.0 recipe).', '']
    rows = []
    for bb, lab in (('dinov3_vitl16', 'DINOv3 ViT-L/16'), ('swin_tiny_in22k', 'Swin-T'), ('resnet50', 'ResNet-50'), ('convnext_tiny_in22k', 'ConvNeXt-T')):
        g = b4.set_index('system').mean_4_external
        ftk = 'FT:' + bb.replace('_in22k', '')
        vals = [g.get(f'FMA:{bb}:LP'), g.get(f'FMA:{bb}:LPFT'), g.get(f'FMA:{bb}:WISE'), g.get(ftk)]
        m = max(v for v in vals if v is not None)
        rows.append([lab] + [f3(v, v == m) for v in vals])
    L += [md_table(['Backbone', 'LP', 'LP-FT', 'LP-FT + WiSE', 'Full fine-tuning'], rows), '',
          'Lock-box, DINOv3 ViT-L/16 on lesion crops: full FT 0.889, LP-FT (A) 0.888, LP-FT + WiSE (W) 0.874; A vs B p = 0.76 (registered primary contrast).', '']
    # 2c
    c_, g_ = b2.loc['C'], b2.loc['G']; ci_, gi_ = b3.loc['C'], b3.loc['G']
    lbC = b1.set_index('model').loc['C', 'auroc']; lbG = b1.set_index('model').loc['G', 'auroc']
    L += ['## Table 2c. Ablation of the input: lesion crop vs whole image (same network, ConvNeXt-T, full fine-tuning)', '',
          md_table(['Input', 'LODO mean', 'In-domain mean', 'Lock-box'],
                   [['Lesion crop (C)', f3(c_['mean']), f3(ci_['mean']), f3(lbC)], ['Whole image (G)', f3(g_['mean']), f3(gi_['mean']), f3(lbG)]]), '']
    g = b4.set_index('system'); rows = []
    for v, lab in (('LPFT', 'LP-FT'), ('WISE', 'LP-FT + WiSE (v3.0)')):
        for suf, inp in (('', 'ROI crop'), (':whole', 'Whole image')):
            rows.append([f'{lab}, {inp}'] + [f3(g.loc[f'FMA:dinov3_vitl16:{v}{suf}', k]) for k in ext])
    L += ['FM-Adapt, DINOv3 ViT-L/16, Stage-1 protocol (train on BUS-BRA, test on 4 external datasets, 5 seeds; registered B9a whole-image arm):', '',
          md_table(['Model and input', 'BUS-UCLM', 'BUSI', 'BUSI-WHU', 'BrEaST', 'Mean (4)'], rows), '',
          'The v3.0 model (WiSE) loses 0.035 on average with the whole image (significantly worse on BrEaST, BUSI, BUS-UCLM; significantly better on BUSI-WHU;',
          'DeLong, Holm over 4 datasets). Same direction as Wang 2026 (ViT whole image 0.666 vs ROI 0.805).', '']
    # 2e
    au = pd.read_csv(os.path.join(T, 'wp6_auto_lodo.csv'))
    au = au.groupby('candidate')[['auroc_radiologist_box', 'auroc_automatic_box', 'diff_auto_minus_gt']].mean()
    nsig = pd.read_csv(os.path.join(T, 'wp6_auto_lodo.csv')).assign(s=lambda d: (d.delong_p < 0.05) & (d.diff_auto_minus_gt < 0)).groupby('candidate').s.sum()
    L += ['## Table 2e. Ablation of the lesion-box source: radiologist boxes vs our automatic lesion finder (leave-one-country-out, POST-HOC)', '',
          'Same checkpoints run inference-only on crops from the automatic boxes. One seed per member (B s789, C s456, D s456, G s456), so the',
          'radiologist-box column differs slightly from the 3-seed Table 1b. Control: re-running the checkpoints on radiologist boxes (WHU) reproduced B16 AUROCs to 4 decimals (logits within 0.02, GPU non-determinism).', '',
          md_table(['Model', 'Radiologist boxes (mean of 5)', 'Automatic boxes (mean of 5)', 'Δ', 'Countries significantly worse'],
                   [[f'{c}: {NAME[c]}' if c != 'F' else f'**{NAME[c]}**', f3(r.auroc_radiologist_box), f3(r.auroc_automatic_box),
                     f'{r.diff_auto_minus_gt:+.4f}', f'{int(nsig[c])} / 5'] for c, r in au.iterrows()]), '',
          'G (whole image, needs no box), same seed: mean 0.872. F with automatic boxes (0.890) stays above it. Per-country rows: `wp6_auto_lodo.csv`.', '']
    L += ['## Table 2d. Registered ablations of the FM-Adapt model (PREREGISTRATION_v3 §9)', '',
          md_table(['Ablation', 'Notebook', 'Status'],
                   [['No acquisition (dynamic-range) randomisation (standard augmentation instead)', 'B9b',
                     'done, no loss: v3.0 external mean 0.857 without vs 0.852 with (only BUSI-WHU significant, and better without); BUS-BRA CV 0.909 vs 0.909 (p = 0.90)'],
                    ['No synthetic-caliper randomisation', 'B9b',
                     'done, no loss: external mean 0.853 without vs 0.852 with (no dataset significant, Holm); BUS-BRA CV 0.909 vs 0.909 (p = 0.81)'],
                    ['CNN + transformer hybrid (DINOv3 ConvNeXt-B + ViT-L, concat) instead of single encoder', 'B9c',
                     'done, no gain: v3.0 recipe, hybrid vs single ViT-L: external mean 0.854 vs 0.852 (no dataset significant, Holm); '
                     'BUS-BRA CV 0.912 vs 0.909 (p = 0.11). Hybrid 3 seeds, single 5.'],
                    ['Whole image instead of ROI', 'B9a', 'done: v3.0 mean 0.852 (ROI) vs 0.817 (whole); Table 2c'],
                    ['Leave-one-country-out of FM-Adapt on ROI', 'B9a', 'done: LP-FT 0.888, WiSE 0.876, LP 0.845; below full FT B (0.897) and F (0.902); Table 1b'],
                    ['No WiSE-FT (α = 1)', 'B10a', 'done: LP-FT better than WiSE on 4/4 external sets (Amendment 1 §1.5; Table 2b)']]), '',
          'All B9 rows: Stage-1 protocol (train on BUS-BRA, test on 4 external datasets) and BUS-BRA 5-fold CV; matched comparison = same recipe (WiSE) with',
          'and without the component; ablation arms 3 seeds, reference 5. These ablate the FM-Adapt model, not F. F\'s members also use both augmentations,',
          'and B9b gives no evidence that either helps; they were not removed from F after the fact.', '']
    open(os.path.join(T, 'BASELINES_AND_ABLATIONS.md'), 'w', encoding='utf-8').write('\n'.join(L))


def main():
    geo_dev, geo_lb = load_geo()
    b1, b2, b3 = baseline_lockbox(), baseline_lodo(), baseline_indomain()
    b4 = pd.read_csv(os.path.join(T, 'external_auroc_pivot.csv'))
    a1, a2 = ablation_lodo(geo_dev), ablation_lockbox(geo_dev, geo_lb)
    b1.to_csv(os.path.join(T, 'baseline_lockbox.csv'), index=False); b2.to_csv(os.path.join(T, 'baseline_lodo.csv'))
    b3.to_csv(os.path.join(T, 'baseline_indomain.csv')); a1.to_csv(os.path.join(T, 'ablation_lodo.csv')); a2.to_csv(os.path.join(T, 'ablation_lockbox.csv'), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 70)
    for n, x in (('BASELINE lock-box', b1), ('BASELINE LODO', b2), ('BASELINE in-domain', b3), ('ABLATION LODO', a1), ('ABLATION lock-box', a2)):
        print(f'\n==== {n}\n', x.round(4).to_string())
    write_md(b1, b2, b3, b4, a1, a2)


if __name__ == '__main__':
    main()
