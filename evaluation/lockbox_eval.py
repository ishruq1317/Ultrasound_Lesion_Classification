"""Blinded lock-box evaluation of GDPH&SYSUCC (PREREGISTRATION_v3_breast_AMENDMENT1.md s4/4b, AMENDMENT2.md s4). Two separate steps:

  python lockbox_eval.py freeze    builds every candidate's lock-box probability from the B14 (split 'all5') predictions, plus
                                   validation-derived Youden thresholds, writes results/breast/lockbox/PREDICTIONS_FROZEN.csv and
                                   FROZEN.json (SHA-256 of the csv, UTC time, selected final system). Never opens lockbox_sealed/.
  python lockbox_eval.py unblind   verifies the frozen hash and the sealed-key hash (the one registered in Amendment 1 s4b), reads
                                   the key once and writes results/breast/lockbox/LOCKBOX_RESULTS.json + lockbox_*.csv.
Rules (fixed before unblinding):
  primary set   one image per byte-identical group; byte-identical groups whose images carry both labels are excluded
  secondary     all 2,405 images
  uncertainty   cluster bootstrap over near-duplicate groups (B = 2000) + DeLong CI
  primary contrast  A (v2 = FM-Adapt LP-FT on sq) vs B (full-FT DINOv3 ViT-L on sq): paired DeLong + cluster-bootstrap CI of the difference
  radiologists  ordinal BI-RADS 2 < 3 < 4a < 4b < 4c < 5 per reader: AUROC; sensitivity/specificity at >= 4a; every model's
                specificity at the reader's sensitivity and sensitivity at the reader's specificity
Environment overrides (for the synthetic test only): BREAST_RESULTS, LOCKBOX_OUT, LOCKBOX_SEALED_DIR, LOCKBOX_TEST=1.
"""
import os, sys, json, hashlib, datetime
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import system_lib as S
from geometry_auto import load as load_geo
from stats_utils import delong, delong_ci

ROOT = S.ROOT
OUT = os.environ.get('LOCKBOX_OUT', os.path.join(S.RES, 'lockbox'))
SEALED = os.environ.get('LOCKBOX_SEALED_DIR', os.path.join(ROOT, 'lockbox_sealed'))
REGISTERED_KEY_SHA = '1f3644864f368808a5994db0cc9b6043ad883bd7230257ed2994b4546448a10f'
N_DEV = 4521
BIRADS = {'2': 0, '3': 1, '4a': 2, '4b': 3, '4c': 4, '5': 5}
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()


def youden(y, p):
    f, t, th = roc_curve(y, p); return float(th[int(np.argmax(t - f))])


def val_scores(cand, geo_dev, st=None):
    """Pooled validation (y, score) of a candidate on the all5 runs (seed-matched), for its Youden threshold."""
    if cand in ('A', 'B', 'C', 'D', 'W', 'G'):
        V = S.val_rows('all5', cand); return np.concatenate([v[1] for v in V.values()]), S.sig(np.concatenate([v[2] for v in V.values()]))
    sq = [m for m in S.SQ if S.runs('all5', m)]
    V = {m: S.val_rows('all5', m) for m in sq + ['G']}; shared = sorted(set.intersection(*[set(v) for v in V.values()]))
    ys, ps = [], []
    for s in shared:
        idx, y = V['G'][s][0], V['G'][s][1]
        if cand == 'E':
            ps.append(np.mean([S.sig(V[m][s][2]) for m in sq], 0))
        else:
            X = np.c_[np.mean([V[m][s][2] for m in sq], 0), V['G'][s][2], geo_dev.loc[idx, S.GEO].to_numpy()]
            ps.append(st.predict_proba(np.where(np.isnan(X), st.nan_fill_, X))[:, 1])
        ys.append(y)
    return np.concatenate(ys), np.concatenate(ps)


def freeze():
    assert not os.environ.get('LOCKBOX_TEST') or 'synthetic' in OUT
    os.makedirs(OUT, exist_ok=True)
    geo_dev, geo_lb = load_geo()
    lb_ids = np.load(os.path.join(ROOT, 'lockbox_crops', 'lockbox_crops.npz'))['lb_id'].astype(str)
    anchor = S.member('all5', 'B', 'lockbox') or S.member('all5', 'C', 'lockbox')
    ids = lb_ids[anchor['idx'] - N_DEV]
    idx, y, cand, info = S.candidates('all5', 'lockbox', geo_lb.loc[ids, S.GEO], geo_dev)
    W = S.member('all5', 'W', 'lockbox')
    if W is not None:
        cand['W'] = W['prob']
    st, _ = S.fit_stacker('all5', [m for m in S.SQ if m in cand], geo_dev) if 'F' in cand else (None, None)
    thr = {c: youden(*val_scores(c, geo_dev, st)) for c in cand}
    fs = json.load(open(os.path.join(S.RES, 'tables', 'FINAL_SYSTEM.json')))
    if not fs.get('complete') and not os.environ.get('LOCKBOX_TEST'):
        sys.exit('FINAL_SYSTEM.json is not complete: finish the leave-one-country-out runs before freezing.')
    df = pd.DataFrame({'lb_id': ids, **{f'prob_{c}': p for c, p in cand.items()}})
    df['prob_final'] = df[f"prob_{fs['selected']}"]
    p = os.path.join(OUT, 'PREDICTIONS_FROZEN.csv'); df.to_csv(p, index=False, float_format='%.6f')
    meta = dict(sha256=sha(p), frozen_utc=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                final_system=fs['selected'], final_system_complete=fs.get('complete'), youden_thresholds_from_all5_validation=thr,
                seeds=info['seeds'], F_coef=info.get('F_coef'), n=len(df))
    json.dump(meta, open(os.path.join(OUT, 'FROZEN.json'), 'w'), indent=1)
    print(json.dumps({k: meta[k] for k in ('sha256', 'frozen_utc', 'final_system', 'n')}, indent=1))


def cluster_boot(y, ps, groups, B=2000, seed=0):
    """95 % CI of AUROC for each score in ps (dict) and of every pairwise difference, resampling near-duplicate groups."""
    r = np.random.RandomState(seed); ug = np.unique(groups); rows = {g: np.where(groups == g)[0] for g in ug}; out = {k: [] for k in ps}
    for _ in range(B):
        i = np.concatenate([rows[g] for g in r.choice(ug, len(ug))])
        if len(np.unique(y[i])) < 2:
            continue
        for k, p in ps.items():
            out[k].append(roc_auc_score(y[i], p[i]))
    return {k: np.array(v) for k, v in out.items()}


def matched(y, p, sens=None, spec=None):
    f, t, th = roc_curve(y, p)
    if sens is not None:
        return float(1 - f[np.argmax(t >= sens - 1e-12)])       # specificity at the first threshold reaching the reader's sensitivity
    ok = np.where(1 - f >= spec - 1e-12)[0]; return float(t[ok[-1]])   # sensitivity at the reader's specificity


def evaluate(d, cands, final, readers, thr):
    y, g = d.label.to_numpy().astype(int), d.group.to_numpy()
    ps = {c: d[f'prob_{c}'].to_numpy() for c in cands}
    bs = cluster_boot(y, ps, g)
    res = dict(n=len(d), malignant=int(y.sum()), benign=int((y == 0).sum()), clusters=int(len(np.unique(g))), models={})
    for c in cands:
        a, lo, hi = delong_ci(y, ps[c]); h = (ps[c] >= thr[c]).astype(int)
        res['models'][c] = dict(auroc=a, delong_ci=[lo, hi], cluster_boot_ci=np.percentile(bs[c], [2.5, 97.5]).tolist(),
                                youden_threshold=thr[c], accuracy=float((h == y).mean()), sensitivity=float(h[y == 1].mean()), specificity=float(1 - h[y == 0].mean()))
    if 'A' in ps and 'B' in ps:
        t = delong(y, ps['A'], ps['B']); diff = bs['A'] - bs['B']
        res['primary_contrast_A_v2_vs_B_FT_DINOv3'] = dict(**t, diff=t['auc_a'] - t['auc_b'], cluster_boot_ci_diff=np.percentile(diff, [2.5, 97.5]).tolist())
    res['final_system'] = dict(name=final, **res['models'][final])
    res['final_vs_each'] = {c: dict(**delong(y, ps[final], ps[c]), cluster_boot_ci_diff=np.percentile(bs[final] - bs[c], [2.5, 97.5]).tolist()) for c in cands if c != final}
    rd = {}
    for r in readers:
        o = d[r].map(lambda v: BIRADS.get(str(v).strip().lower().replace('.0', ''), np.nan)).to_numpy(float); ok = ~np.isnan(o)
        pos = (o >= 2).astype(int)
        se, sp = float(pos[ok & (y == 1)].mean()), float(1 - pos[ok & (y == 0)].mean())
        rd[r] = dict(n_rated=int(ok.sum()), unparsed_values=sorted(set(map(str, d.loc[~ok, r].unique()))), auroc_ordinal=float(roc_auc_score(y[ok], o[ok])),
                     sensitivity_at_4a=se, specificity_at_4a=sp,
                     models_at_reader_point={c: dict(specificity_at_reader_sensitivity=matched(y[ok], ps[c][ok], sens=se),
                                                     sensitivity_at_reader_specificity=matched(y[ok], ps[c][ok], spec=sp)) for c in cands})
    res['radiologists'] = rd
    return res


def unblind():
    meta = json.load(open(os.path.join(OUT, 'FROZEN.json'))); p = os.path.join(OUT, 'PREDICTIONS_FROZEN.csv')
    assert sha(p) == meta['sha256'], 'PREDICTIONS_FROZEN.csv was modified after freezing'
    kp = os.path.join(SEALED, 'SEALED_key.csv'); kh = sha(kp)
    assert kh == open(os.path.join(SEALED, 'SEALED_key.sha256')).read().split()[0], 'sealed key hash mismatch'
    if not os.environ.get('LOCKBOX_TEST'):
        assert kh == REGISTERED_KEY_SHA, 'sealed key differs from the registered hash'
    key = pd.read_csv(kp)                                                          # the only read of the sealed key
    man = pd.read_csv(os.path.join(ROOT, 'lockbox_bundle', 'manifest_blind.csv'))
    d = pd.read_csv(p).merge(key, on='lb_id').merge(man[['lb_id', 'site', 'exact_group', 'group']], on='lb_id')
    assert len(d) == meta['n']
    cands = [c[5:] for c in d.columns if c.startswith('prob_') and c != 'prob_final']
    readers = [c for c in key.columns if 'birads' in c.lower()]
    conflict = d.groupby('exact_group').label.transform('nunique') > 1
    prim = d[~conflict].drop_duplicates('exact_group', keep='first')
    res = dict(frozen=meta['sha256'], key_sha256=kh, unblinded_utc=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
               excluded_conflicting_images=int(conflict.sum()), primary=evaluate(prim, cands, meta['final_system'], readers, meta['youden_thresholds_from_all5_validation']),
               all_images=evaluate(d, cands, meta['final_system'], readers, meta['youden_thresholds_from_all5_validation']),
               by_site={s: evaluate(x, cands, meta['final_system'], readers, meta['youden_thresholds_from_all5_validation']) for s, x in prim.groupby('site')})
    json.dump(res, open(os.path.join(OUT, 'LOCKBOX_RESULTS.json'), 'w'), indent=1, default=float)
    for part in ('primary', 'all_images'):
        rows = [dict(set=part, model=c, **{k: v for k, v in m.items() if not isinstance(v, list)}, ci_lo=m['cluster_boot_ci'][0], ci_hi=m['cluster_boot_ci'][1])
                for c, m in res[part]['models'].items()]
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f'lockbox_{part}.csv'), index=False)
    print(json.dumps(dict(final=res['primary']['final_system'], primary_contrast=res['primary'].get('primary_contrast_A_v2_vs_B_FT_DINOv3'),
                          readers={r: {k: v for k, v in x.items() if k != 'models_at_reader_point'} for r, x in res['primary']['radiologists'].items()}), indent=1, default=float))


if __name__ == '__main__':
    {'freeze': freeze, 'unblind': unblind}[sys.argv[1]]()
