"""Shared logic for the final-system candidates (PREREGISTRATION_v3_breast_AMENDMENT2.md section 2).

Members (file patterns under results/breast/**/preds_BR_<split>_<arm>_<model>_s<seed>[__<variant>].npz):
  A = FMA dinov3_vitl16 sq, variant LPFT    B = FT dinov3_vitl16 sq    C = FT convnext_tiny sq    D = FT densenet121 sq
  G = FT convnext_tiny whole (size/context member; not a candidate by itself)
  (in-domain benchmarks use the same members with arm XFT; the lock-box also carries W = FMA sq variant WISE = v3.0 recipe)
Candidates: single models A-D, E = mean probability of the sq members, F = logistic stacker on
  [mean logit of E's members, logit of G, geo_area, geo_aspect, geo_depth], fitted on validation rows only (seeds shared by all
  members, rows pooled over seeds); at test time each member's logit / probability is the mean over all its seeds.
"""
import os, re, glob
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
RES = os.environ.get('BREAST_RESULTS', os.path.join(ROOT, 'results', 'breast'))
GEO = ['geo_area', 'geo_aspect', 'geo_depth']
MEMBERS = {'A': ('FMA', 'dinov3_vitl16_sq', 'LPFT'), 'B': ('FT', 'dinov3_vitl16_sq', None), 'C': ('FT', 'convnext_tiny_sq', None),
           'D': ('FT', 'densenet121_sq', None), 'G': ('FT', 'convnext_tiny_whole', None), 'W': ('FMA', 'dinov3_vitl16_sq', 'WISE')}
SQ = ['A', 'B', 'C', 'D']
SIMPLICITY = ['D', 'C', 'B', 'A', 'E', 'F']          # single models by parameter count, then E, then F (amendment 2, section 2)
sig = lambda x: 1 / (1 + np.exp(-x))


def runs(split, member, arm_override=None):
    """{seed: file} for one member and split; duplicates of the same run id (e.g. two downloads) are kept once."""
    arm, model, var = MEMBERS[member]; arm = arm_override or arm
    pat = re.compile(rf'^preds_BR_{re.escape(split)}_{arm}_{re.escape(model)}_s(\d+)' + (rf'__{var}' if var else '') + r'\.npz$')
    out = {}
    for f in sorted(glob.glob(os.path.join(RES, '**', f'preds_BR_{split}_{arm}_{model}_s*.npz'), recursive=True)):
        m = pat.match(os.path.basename(f))
        if m:
            out.setdefault(int(m.group(1)), f)
    return out


def member(split, m, key, arm_override=None):
    """Mean over seeds for set `key`: dict(idx, y, prob, logit, seeds, per_seed={seed: (idx, logit)}) or None."""
    rs = runs(split, m, arm_override)
    if not rs:
        return None
    per, idx, y = {}, None, None
    for s, f in rs.items():
        z = np.load(f)
        if f'{key}_idx' not in z.files:
            return None
        if idx is None:
            idx, y = z[f'{key}_idx'], z[f'{key}_y'].astype(int)
        assert np.array_equal(idx, z[f'{key}_idx']), (f, key)
        per[s] = (z[f'{key}_idx'], z[f'{key}_logits_tta'][:, 0].astype(float))
    L = np.array([v[1] for v in per.values()])
    return dict(idx=idx, y=y, prob=sig(L).mean(0), logit=L.mean(0), seeds=sorted(per), per_seed=per)


def val_rows(split, m, arm_override=None):
    """Per-seed validation rows {seed: (idx, y, logit)} of a member."""
    out = {}
    for s, f in runs(split, m, arm_override).items():
        z = np.load(f)
        if 'val_idx' in z.files:
            out[s] = (z['val_idx'], z['val_y'].astype(int), z['val_logits_tta'][:, 0].astype(float))
    return out


def fit_stacker(split, sq_members, geo_dev, arm_override=None):
    """F's stacker, fitted on the validation rows of every seed shared by all sq members and G (rows pooled over seeds)."""
    V = {m: val_rows(split, m, arm_override) for m in sq_members + ['G']}
    shared = sorted(set.intersection(*[set(v) for v in V.values()])) if all(V.values()) else []
    if not shared:
        return None, []
    X, Y = [], []
    for s in shared:
        idx, y = V['G'][s][0], V['G'][s][1]
        for m in sq_members:
            assert np.array_equal(V[m][s][0], idx), f'validation rows differ between members for seed {s} ({split})'
        X.append(np.c_[np.mean([V[m][s][2] for m in sq_members], 0), V['G'][s][2], geo_dev.loc[idx, GEO].to_numpy()]); Y.append(y)
    X, Y = np.concatenate(X), np.concatenate(Y)
    med = np.nanmedian(X, 0); X = np.where(np.isnan(X), med, X)
    st = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X, Y)
    st.nan_fill_ = med
    return st, shared


def candidates(split, key, geo_rows, geo_dev, arm_override=None, members=('A', 'B', 'C', 'D')):
    """Scores of every available candidate on set `key` of `split`. geo_rows: DataFrame with GEO columns indexed like the set's idx
    (bundle rows for development sets; lb_id for the lock-box, then pass key_ids). Returns (idx, y, {name: prob}, info)."""
    M = {m: member(split, m, key, arm_override) for m in list(members) + ['G']}
    have = [m for m in members if M[m] is not None]
    if not have:
        return None
    idx, y = M[have[0]]['idx'], M[have[0]]['y']
    for m in have + (['G'] if M['G'] is not None else []):
        assert np.array_equal(M[m]['idx'], idx), f'{m} test rows differ ({split})'
    out = {m: M[m]['prob'] for m in have}
    sq = [m for m in have if m in SQ]
    if len(sq) >= 2:
        out['E'] = np.mean([M[m]['prob'] for m in sq], 0)
    info = dict(seeds={m: M[m]['seeds'] for m in have + (['G'] if M['G'] is not None else [])})
    if len(sq) >= 2 and M['G'] is not None:
        st, shared = fit_stacker(split, sq, geo_dev, arm_override)
        if st is not None:
            X = np.c_[np.mean([M[m]['logit'] for m in sq], 0), M['G']['logit'], geo_rows.to_numpy()]
            X = np.where(np.isnan(X), st.nan_fill_, X)
            out['F'] = st.predict_proba(X)[:, 1]
            info.update(F_shared_seeds=shared, F_coef=st[-1].coef_.round(3).tolist())
    if M['G'] is not None:
        out['G'] = M['G']['prob']
    return idx, y, out, info


def choose(mean_auc):
    """Amendment 2 rule: best mean AUROC; within 0.002 the simplest candidate wins."""
    best = max(mean_auc.values())
    near = [c for c in SIMPLICITY if c in mean_auc and mean_auc[c] >= best - 0.002]
    return near[0]
