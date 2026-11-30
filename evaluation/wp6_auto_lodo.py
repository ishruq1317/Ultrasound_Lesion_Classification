"""PLAN_WIN WP6 item 2: what automatic lesion boxes cost in the leave-one-country-out (LODO) evaluation.

The B16 checkpoints of the sq members (B = ViT-L s789, C = ConvNeXt-T s456, D = DenseNet-121 s456) were run inference-only on two inputs:
  radiologist-box crops ('sq', from B16 itself) vs automatic-box crops ('sq_auto', arm AUTO, from the B13 LODO lesion finder).
Per held-out country: each member's AUROC with both inputs (paired DeLong), E (mean probability of B, C, D) and F (the registered
LODO stacker of final_system.py, fitted on radiologist-box validation rows, applied to [mean sq logit, G logit, automatic geometry]).
G (whole image, s456) does not depend on boxes. Control: the same checkpoints re-run on 'sq' (arm AUTOCTRL, WHU) must reproduce B16.
Single seed per member here (the checkpointed one), so the 'GT' columns are single-seed, not the registered 3-seed numbers.
Writes results/breast/tables/wp6_auto_lodo.csv.
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import system_lib as S
from geometry_auto import load as load_geo
from stats_utils import delong, delong_ci

HELDS = ['busbra', 'breast', 'whu', 'busi', 'uclm']
SEED = {'B': 789, 'C': 456, 'D': 456, 'G': 456}


def one(split, m, arm, key='test'):
    f = S.runs(split, m, arm).get(SEED[m])
    if f is None:
        return None
    z = np.load(f); return z[f'{key}_idx'], z[f'{key}_y'].astype(int), z[f'{key}_logits_tta'][:, 0].astype(float)


def main():
    geo_dev, _ = load_geo(); rows = []
    for m in ('B', 'C', 'D'):                               # control: AUTOCTRL on 'sq' must equal B16
        a, b = one('lodo_whu', m, 'AUTOCTRL'), one('lodo_whu', m, 'FT')
        if a is not None:
            print(f'control {m}: same idx {np.array_equal(a[0], b[0])}, max |dlogit| {np.abs(a[2] - b[2]).max():.4f}')
    for h in HELDS:
        sp = f'lodo_{h}'
        gt = {m: one(sp, m, 'FT') for m in ('B', 'C', 'D', 'G')}; au = {m: one(sp, m, 'AUTO') for m in ('B', 'C', 'D')}
        if any(v is None for v in list(gt.values()) + list(au.values())):
            print('missing runs for', h); continue
        idx, y = gt['C'][0], gt['C'][1]
        for d in (gt, au):
            for m, v in d.items():
                assert np.array_equal(v[0], idx), (h, m)
        st, _ = S.fit_stacker(sp, ['B', 'C', 'D'], geo_dev)            # the registered LODO stacker (radiologist-box validation rows)
        geo = geo_dev.loc[idx, S.GEO].to_numpy()
        def F(L):
            X = np.c_[np.mean([L[m] for m in ('B', 'C', 'D')], 0), gt['G'][2], geo]; return st.predict_proba(np.where(np.isnan(X), st.nan_fill_, X))[:, 1]
        Lg = {m: gt[m][2] for m in ('B', 'C', 'D')}; La = {m: au[m][2] for m in ('B', 'C', 'D')}
        sc = {('E', 'gt'): np.mean([S.sig(v) for v in Lg.values()], 0), ('E', 'auto'): np.mean([S.sig(v) for v in La.values()], 0),
              ('F', 'gt'): F(Lg), ('F', 'auto'): F(La)}
        for m in ('B', 'C', 'D'):
            sc[(m, 'gt')], sc[(m, 'auto')] = S.sig(Lg[m]), S.sig(La[m])
        for c in ('B', 'C', 'D', 'E', 'F'):
            t = delong(y, sc[(c, 'auto')], sc[(c, 'gt')]); lo, hi = delong_ci(y, sc[(c, 'auto')])[1:]
            rows.append(dict(held_out=h, candidate=c, n=len(y), auroc_radiologist_box=t['auc_b'], auroc_automatic_box=t['auc_a'],
                             auto_ci_lo=lo, auto_ci_hi=hi, diff_auto_minus_gt=t['auc_a'] - t['auc_b'], delong_p=t['p']))
    d = pd.DataFrame(rows); d.to_csv(os.path.join(S.RES, 'tables', 'wp6_auto_lodo.csv'), index=False)
    pd.set_option('display.width', 220); print(d.round(4).to_string(index=False))
    print('\nmean over 5 held-out countries:')
    print(d.groupby('candidate')[['auroc_radiologist_box', 'auroc_automatic_box', 'diff_auto_minus_gt']].mean().round(4).to_string())


if __name__ == '__main__':
    main()
